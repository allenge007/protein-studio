"""Official-scope novelty check derived from the recorded competition rule text.

This is an ADDITIONAL, separately versioned pre-upload check that runs alongside the
existing T0 exact-blacklist step. It never rewrites a T0 verdict, rejection reason,
candidate identity, ranking or recorded measurement: its results are written to a
separate ``official_novelty.json`` artifact, and a candidate it would newly exclude is
reported as a distinct, labelled finding with its own reason field.

Scope is parsed from the organiser's retrieved rule document recorded with provenance
(source URL, retrieval time, page update time, document digest), never from memory:

* duplicate: aligned region covers more than 90% of the sequence and identity is 100%;
  for antibodies only the CDR regions are compared;
* minibinder: identity must be <=70% when the aligned region covers at least 80% of the
  full length against the target's known minibinders;
* VHH: CDR identity must be <=70% when the aligned region covers at least 80% of the CDR
  regions against the target's known VHHs, with CDR1/2/3 defined by ANARCII in IMGT
  numbering.

The official reference libraries (published papers and patents per target) are not
published, so comparisons run against the run's recorded known-binder blacklist and the
artifact states that the result is bounded to that local reference set. Missing rule
text, a provenance digest mismatch, or missing official CDR numbering yields
NOT_EVALUATED, never a pass.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import pyarrow.parquet as pq
import yaml

from src.core.utils import atomic_json, timestamp
from src.science.target.context import dossier_directory
from src.science.target.msa import fasta_records
from .mmseqs_input import private_reference_fasta
from .protocol import file_digest

RULE_VERSION = "changjiang_official_novelty_v1"
ARTIFACT_NAME = "official_novelty.json"

RULE_AVAILABLE = "AVAILABLE"
RULE_UNAVAILABLE = "RULE_TEXT_UNAVAILABLE"
RULE_PROVENANCE_MISMATCH = "RULE_PROVENANCE_DIGEST_MISMATCH"
RULE_AMBIGUOUS = "RULE_TEXT_AMBIGUOUS"

NO_EXCLUSION = "NO_EXCLUSION_ON_LOCAL_REFERENCE_SET"
WOULD_EXCLUDE = "WOULD_EXCLUDE_ON_LOCAL_REFERENCE_SET"
NOT_EVALUATED = "NOT_EVALUATED"

MINIBINDER_COVERAGE = "minibinder_coverage"
VHH_CDR = "vhh_cdr_scope"
UNSUPPORTED_SCOPE = "molecule_type_not_covered_by_rule"

DEFAULT_RULE_INDEX = Path("src/science/scoring/rules/index.json")

# The operative rule text and its English parallel text. Every threshold is read from
# these clauses; the patterns fail closed when the retrieved text does not contain them.
CHINESE_CLAUSES = {
    "duplicate": re.compile(r"覆盖总长度\s*>\s*(?P<coverage>\d+(?:\.\d+)?)\s*%\s*且一致性\s*=\s*"
                            r"(?P<identity>\d+(?:\.\d+)?)\s*%"),
    "minibinder": re.compile(r"minibinder\s*[：:]\s*与每个靶点的已知\s*minibinder\s*进行比对[，,]\s*"
                             r"比对区域覆盖总长度的至少\s*(?P<coverage>\d+(?:\.\d+)?)\s*%\s*时[，,]\s*"
                             r"序列一致性须\s*≤\s*(?P<identity>\d+(?:\.\d+)?)\s*%"),
    "antibody_cdr": re.compile(r"VHH\s*[：:]\s*与每个靶点的已知\s*VHH\s*进行比对[，,]\s*"
                               r"比对区域覆盖\s*CDR\s*区域的至少\s*(?P<coverage>\d+(?:\.\d+)?)\s*%\s*时[，,]\s*"
                               r"CDR\s*序列一致性须\s*≤\s*(?P<identity>\d+(?:\.\d+)?)\s*%"),
    "cdr_definition": re.compile(r"VHH\s*的\s*CDR\s*界定[：:]\s*使用\s*(?P<tool>ANARCII)\s*按\s*"
                                 r"(?P<scheme>IMGT)\s*编号计算[，,]\s*确定\s*CDR1/CDR2/CDR3\s*区间"),
}
ENGLISH_CLAUSES = {
    "duplicate": re.compile(r"covers more than\s*(?P<coverage>\d+(?:\.\d+)?)\s*%\s*of an earlier sequence "
                            r"and is\s*(?P<identity>\d+(?:\.\d+)?)\s*%\s*identical"),
    "minibinder": re.compile(r"Minibinder:\s*compared with known minibinders for the same target, sequence "
                             r"identity must be\s*≤\s*(?P<identity>\d+(?:\.\d+)?)\s*%\s*when the aligned "
                             r"region covers at least\s*(?P<coverage>\d+(?:\.\d+)?)\s*%\s*of the full length"),
    "antibody_cdr": re.compile(r"VHH:\s*compared with known VHHs for the same target, CDR identity must be\s*"
                               r"≤\s*(?P<identity>\d+(?:\.\d+)?)\s*%\s*when the aligned region covers at "
                               r"least\s*(?P<coverage>\d+(?:\.\d+)?)\s*%\s*of the CDR regions"),
    "cdr_definition": re.compile(r"VHH CDRs are defined with\s*(?P<tool>ANARCII)\s*using\s*(?P<scheme>IMGT)\s*numbering"),
}


class RuleTextUnavailable(ValueError):
    """The recorded rule document cannot be used as the source of this check."""


def parse_novelty_clauses(document):
    """Extract the operative novelty clauses and thresholds from the retrieved text."""
    body = str(document.get("body") or "")
    body_en = str(document.get("body_en") or "")
    if not body:
        raise RuleTextUnavailable("rule document has no Chinese body text")
    clauses = {}
    for name, pattern in CHINESE_CLAUSES.items():
        match = pattern.search(body)
        if not match:
            raise RuleTextUnavailable(f"recorded rule text does not contain the {name} clause")
        clauses[name] = {"quoted": match.group(0).strip(), **match.groupdict()}
    # The English parallel text is a cross-check only; a mismatch is a provenance defect.
    for name, pattern in ENGLISH_CLAUSES.items():
        match = pattern.search(body_en)
        if not match:
            clauses[name]["quoted_en"] = None
            continue
        clauses[name]["quoted_en"] = match.group(0).strip()
        for field in ("coverage", "identity", "tool", "scheme"):
            if field in match.groupdict() and clauses[name].get(field) is not None:
                if str(match.group(field)).lower() != str(clauses[name][field]).lower():
                    raise RuleTextUnavailable(f"Chinese and English rule text disagree on {name}.{field}")
    thresholds = {
        "duplicate": {"min_coverage_fraction": float(clauses["duplicate"]["coverage"]) / 100,
                      "coverage_comparison": "greater_than",
                      "required_identity_fraction": float(clauses["duplicate"]["identity"]) / 100},
        "minibinder": {"min_coverage_fraction": float(clauses["minibinder"]["coverage"]) / 100,
                       "max_identity_fraction": float(clauses["minibinder"]["identity"]) / 100},
        "antibody_cdr": {"min_cdr_coverage_fraction": float(clauses["antibody_cdr"]["coverage"]) / 100,
                          "max_cdr_identity_fraction": float(clauses["antibody_cdr"]["identity"]) / 100},
    }
    cdr_definition = {"tool": clauses["cdr_definition"]["tool"],
                      "numbering": clauses["cdr_definition"]["scheme"],
                      "regions": ["CDR1", "CDR2", "CDR3"]}
    if thresholds["minibinder"]["max_identity_fraction"] >= 1 or \
            thresholds["antibody_cdr"]["max_cdr_identity_fraction"] >= 1:
        raise RuleTextUnavailable("parsed identity thresholds are not below 100%")
    return {"thresholds": thresholds, "cdr_definition": cdr_definition, "clauses": clauses}


def _digest_matches(path, expected):
    return bool(expected) and file_digest(path) == expected


def _provenance(document, entry):
    """Provenance of the document actually parsed: verified digest, URL, retrieval and page times."""
    return {"path": entry["relative"], "sha256": entry["sha256"],
            "source_url": document.get("source_url"), "retrieved_at": document.get("retrieved_at"),
            "page_updated_at": document.get("updated_at"),
            "dossier_claim_id": document.get("dossier_claim_id"),
            "resolved_from": entry["resolved_from"]}


def _dossier_rule_documents(run):
    """Official rule documents recorded in this run's dossier with digests and retrieval time."""
    dossier = run / "1_target_dossier"
    dossier_file = dossier / "target_dossier.json"
    if not dossier_file.is_file():
        return []
    claims = json.loads(dossier_file.read_text()).get("claims") or []
    documents = []
    for claim in claims:
        source = claim.get("source")
        entries = source if isinstance(source, list) else [source] if isinstance(source, dict) else []
        urls = " ".join(str(claim.get(key) or "") for key in ("source_url", "database_id"))
        for entry in entries:
            relative = entry.get("path")
            if not relative or "rule" not in Path(relative).name.lower() or "aiprotein" not in urls:
                continue
            path = run / relative
            if not path.is_file():
                documents.append({"status": RULE_UNAVAILABLE, "reason": f"recorded rule source {relative} is missing",
                                  "path": relative})
                continue
            if not _digest_matches(path, entry.get("sha256")):
                documents.append({"status": RULE_PROVENANCE_MISMATCH,
                                  "reason": f"recorded digest for {relative} does not match the file",
                                  "path": relative, "recorded_sha256": entry.get("sha256"),
                                  "actual_sha256": file_digest(path)})
                continue
            document = json.loads(path.read_text())
            if document.get("key") != "rules":
                continue
            if any(item.get("relative") == relative for item in documents if item["status"] == RULE_AVAILABLE):
                continue  # the same recorded document may be cited by several claims
            document.update({"source_url": claim.get("source_url"), "retrieved_at": entry.get("retrieved_at"),
                             "dossier_claim_id": claim.get("claim_id")})
            documents.append({"status": RULE_AVAILABLE, "document": document, "path": path,
                              "sha256": file_digest(path), "resolved_from": "run_dossier", "relative": relative})
    return documents


def _frozen_rule_documents(project):
    """Campaign-frozen byte-identical copy of the retrieved rule document."""
    index_path = project / DEFAULT_RULE_INDEX
    if not index_path.is_file():
        return []
    index = json.loads(index_path.read_text())
    documents = []
    for snapshot in index.get("snapshots") or []:
        path = index_path.parent / snapshot["document"]
        if not path.is_file():
            documents.append({"status": RULE_UNAVAILABLE, "reason": f"frozen rule snapshot {snapshot['document']} is missing",
                              "path": str(path)})
            continue
        if not _digest_matches(path, snapshot.get("sha256")):
            documents.append({"status": RULE_PROVENANCE_MISMATCH,
                              "reason": f"frozen rule snapshot {snapshot['document']} does not match its recorded digest",
                              "path": str(path), "recorded_sha256": snapshot.get("sha256"),
                              "actual_sha256": file_digest(path)})
            continue
        document = json.loads(path.read_text())
        document.update({"source_url": snapshot.get("source_url"), "retrieved_at": snapshot.get("retrieved_at")})
        documents.append({"status": RULE_AVAILABLE, "document": document, "path": path,
                          "sha256": file_digest(path), "resolved_from": "campaign_frozen_snapshot",
                          "relative": str(path.relative_to(project)), "origin": snapshot.get("origin")})
    return documents


def resolve_rule(project, run):
    """Resolve and parse the recorded rule text, failing closed on any provenance defect."""
    candidates = _dossier_rule_documents(run) + _frozen_rule_documents(project)
    if not candidates:
        return {"status": RULE_UNAVAILABLE,
                "reason": "no provenance-recorded official rule document is available for this campaign",
                "limitations": ["The official novelty thresholds could not be read, so no official-scope result "
                                "is reported and no candidate is re-classified."]}
    usable = [item for item in candidates if item["status"] == RULE_AVAILABLE]
    defects = [item for item in candidates if item["status"] != RULE_AVAILABLE]
    if not usable:
        defect = defects[0]
        return {"status": defect["status"], "reason": defect["reason"], "defects": defects,
                "limitations": ["The recorded rule document failed provenance verification, so no official-scope "
                                "result is reported and no candidate is re-classified."]}
    parsed = []
    for item in usable:
        try:
            clauses = parse_novelty_clauses(item["document"])
        except RuleTextUnavailable as exc:
            defects.append({"status": RULE_UNAVAILABLE, "reason": str(exc), "path": item.get("relative")})
            continue
        parsed.append({**item, **clauses})
    if not parsed:
        return {"status": RULE_UNAVAILABLE, "reason": defects[0]["reason"], "defects": defects,
                "limitations": ["The retrieved rule text does not contain the novelty clauses this check needs, "
                                "so no official-scope result is reported."]}
    identities = {(json.dumps(item["thresholds"], sort_keys=True), json.dumps(item["cdr_definition"], sort_keys=True))
                  for item in parsed}
    if len(identities) > 1:
        return {"status": RULE_AMBIGUOUS, "reason": "recorded rule documents disagree on the novelty thresholds",
                "documents": [item.get("relative") for item in parsed], "defects": defects,
                "limitations": ["Conflicting recorded rule versions are not silently resolved; no official-scope "
                                "result is reported."]}
    chosen = parsed[0]
    return {"status": RULE_AVAILABLE, "thresholds": chosen["thresholds"], "cdr_definition": chosen["cdr_definition"],
            "clauses": chosen["clauses"], "provenance": _provenance(chosen["document"], chosen),
            "origin": chosen.get("origin"),
            "other_recorded_documents": sorted({item["relative"] for item in parsed
                                                if item["relative"] != chosen["relative"]}),
            "defects": defects,
            "limitations": ["The organiser's reference libraries (published papers and patents per target) are not "
                            "published; comparisons are bounded to the run's recorded known-binder blacklist.",
                            "These thresholds are admission thresholds of the competition, not a patent-novelty "
                            "or ownership judgment."]}


def _executable(project):
    local_file = project / "configs/local/tools.yaml"
    local = yaml.safe_load(local_file.read_text()) if local_file.exists() else {}
    executable = local.get("mmseqs") or shutil.which("mmseqs")
    if not executable:
        raise ValueError("MMseqs2 is missing; set its executable in configs/local/tools.yaml")
    return executable


def _search(queries, references, work, label, executable, min_coverage):
    """Coverage-scoped local alignment (query coverage) at the rule's own coverage floor."""
    location = work / label
    if location.exists():
        shutil.rmtree(location)
    location.mkdir(parents=True)
    query = location / "queries.fasta"
    query.write_text("".join(f">{identity}\n{sequence}\n" for identity, sequence in queries.items()))
    reference = private_reference_fasta(references, location, "references.fasta")
    output = location / "hits.tsv"
    command = [executable, "easy-search", str(query), str(reference), str(output), str(location / "mmseqs-tmp"),
               "--format-output", "query,target,fident,alnlen,qcov,tcov,evalue,bits", "--threads", "2",
               "--max-seqs", "1000", "-s", "7.5", "--alignment-mode", "3", "-c", f"{min_coverage:g}",
               "--cov-mode", "0", "-e", "1000", "--prefilter-mode", "2", "--mask", "0", "--comp-bias-corr", "0"]
    with (location / "mmseqs.stdout.log").open("w") as stdout, (location / "mmseqs.stderr.log").open("w") as stderr:
        subprocess.run(command, check=True, stdout=stdout, stderr=stderr)
    hits = {}
    if output.exists():
        for line in output.read_text().splitlines():
            query_id, target, identity, length, qcov, tcov, evalue, bits = line.split("\t")
            hits.setdefault(query_id, []).append(
                {"target": target, "identity_fraction": float(identity), "alignment_length": int(length),
                 "query_coverage_fraction": float(qcov), "target_coverage_fraction": float(tcov),
                 "evalue": float(evalue), "bits": float(bits)})
    version = subprocess.run([executable, "version"], capture_output=True, text=True, check=True).stdout.strip()
    return command, version, hits


def _cdr_query(row):
    """CDR subsequence from a recorded ANARCII/IMGT annotation, or None when unavailable."""
    if row.get("official_cdr_numbering") != "anarcii_imgt" or str(row.get("official_cdr_tool", "ANARCII")).upper() != "ANARCII":
        return None
    spans = row.get("official_cdr_spans")
    if not spans or not isinstance(spans, list):
        return None
    sequence = str(row.get("sequence") or "")
    parts = []
    for span in spans:
        if not isinstance(span, (list, tuple)) or len(span) != 2:
            return None
        start, end = int(span[0]), int(span[1])
        if not 1 <= start <= end <= len(sequence):
            return None
        parts.append(sequence[start - 1:end])
    cdr = "".join(parts)
    return cdr if len(cdr) == sum(int(span[1]) - int(span[0]) + 1 for span in spans) else None


def _threshold_hit(hits, coverage_test, identity_key="identity_fraction"):
    qualifying = [hit for hit in hits
                  if coverage_test(hit["query_coverage_fraction"])]
    if not qualifying:
        return None
    return max(qualifying, key=lambda hit: (hit[identity_key], hit["query_coverage_fraction"], hit["bits"]))


def _evaluate_candidate(row, rule, references, hits_by_id, full_length_hits, local_hits):
    sequence = str(row.get("sequence") or "")
    molecule_type = str(row.get("molecule_type") or "")
    thresholds = rule["thresholds"]
    duplicate_threshold = thresholds["duplicate"]
    recorded = {"t0_pass": row.get("t0_pass"),
                "rejection_reasons": row.get("rejection_reasons"),
                "exact_blacklist_match": sequence in references}
    entry = {"candidate_id": row.get("candidate_id"), "display_id": row.get("display_id"),
             "molecule_type": molecule_type, "sequence_length": len(sequence),
             "recorded_t0": recorded, "findings": [], "status": NOT_EVALUATED,
             "reasons": [], "numbers": {}}
    full_length = full_length_hits.get(row.get("candidate_id"), [])
    entry["numbers"]["full_length_max_identity_at_or_above_80pct_coverage"] = (
        max((hit["identity_fraction"] for hit in full_length), default=None))
    entry["numbers"]["full_length_max_identity_target"] = (
        _threshold_hit(full_length, lambda coverage: coverage >= 0.8 - 1e-9) or {}).get("target")
    local_rows = local_hits.get(row.get("candidate_id"), [])
    local = max(local_rows, key=lambda hit: (hit["query_coverage_fraction"], hit["identity_fraction"]),
                default=None)
    entry["numbers"]["max_coverage_local_alignment_informational"] = (
        {"coverage_fraction": local["query_coverage_fraction"], "identity_fraction": local["identity_fraction"],
         "target": local["target"],
         "scope": "unconstrained local alignment chosen by coverage; below the rule's coverage floor it is "
                  "context only, never a verdict"} if local else None)

    def label(reason, detail):
        entry["findings"].append({"reason": reason, "label": f"official_scope_novelty:{reason}",
                                  "detail": detail,
                                  "effect": "distinct pre-upload finding; recorded T0 verdict is unchanged"})

    if molecule_type == "VHH":
        entry["scope"] = VHH_CDR
        cdr = _cdr_query(row)
        if cdr is None:
            entry["status"] = NOT_EVALUATED
            entry["reasons"] = ["OFFICIAL_CDR_NUMBERING_UNAVAILABLE"]
            entry["numbers"].update({"cdr_length": None, "cdr_identity_max": None, "cdr_coverage_max": None})
            entry["limitations"] = [
                "The rule defines VHH CDR1/2/3 with ANARCII in IMGT numbering; no recorded ANARCII/IMGT CDR "
                "annotation exists for this candidate, so the CDR-scoped identity and duplicate tests are "
                "NOT_EVALUATED. Full-length identity is informational and is never used as a CDR-scope verdict."]
            return entry
        cdr_hits = hits_by_id.get(row.get("candidate_id"), [])
        best = _threshold_hit(cdr_hits, lambda coverage: coverage >= thresholds["antibody_cdr"]["min_cdr_coverage_fraction"] - 1e-9)
        duplicate = _threshold_hit(cdr_hits, lambda coverage: coverage > duplicate_threshold["min_coverage_fraction"] + 1e-9)
        entry["numbers"].update({"cdr_length": len(cdr),
                                 "cdr_identity_max": best["identity_fraction"] if best else None,
                                 "cdr_coverage_max": best["query_coverage_fraction"] if best else None,
                                 "cdr_max_identity_target": best["target"] if best else None})
        if duplicate and duplicate["identity_fraction"] >= duplicate_threshold["required_identity_fraction"] - 1e-9:
            label("OFFICIAL_DUPLICATE", {"target": duplicate["target"],
                                         "cdr_coverage_fraction": duplicate["query_coverage_fraction"],
                                         "cdr_identity_fraction": duplicate["identity_fraction"]})
        elif best and best["identity_fraction"] > thresholds["antibody_cdr"]["max_cdr_identity_fraction"] + 1e-9:
            label("OFFICIAL_CDR_IDENTITY_CEILING_EXCEEDED",
                  {"target": best["target"], "cdr_identity_fraction": best["identity_fraction"],
                   "cdr_coverage_fraction": best["query_coverage_fraction"]})
    elif molecule_type == "minibinder":
        entry["scope"] = MINIBINDER_COVERAGE
        candidate_hits = hits_by_id.get(row.get("candidate_id"), [])
        best = _threshold_hit(candidate_hits,
                              lambda coverage: coverage >= thresholds["minibinder"]["min_coverage_fraction"] - 1e-9)
        duplicate = _threshold_hit(candidate_hits,
                                   lambda coverage: coverage > duplicate_threshold["min_coverage_fraction"] + 1e-9)
        entry["numbers"].update({"coverage_max": best["query_coverage_fraction"] if best else None,
                                 "identity_max_at_or_above_coverage_floor": best["identity_fraction"] if best else None,
                                 "max_identity_target": best["target"] if best else None,
                                 "max_identity_coverage_fraction": best["query_coverage_fraction"] if best else None})
        if duplicate and duplicate["identity_fraction"] >= duplicate_threshold["required_identity_fraction"] - 1e-9:
            label("OFFICIAL_DUPLICATE", {"target": duplicate["target"],
                                         "coverage_fraction": duplicate["query_coverage_fraction"],
                                         "identity_fraction": duplicate["identity_fraction"]})
        elif best and best["identity_fraction"] > thresholds["minibinder"]["max_identity_fraction"] + 1e-9:
            label("OFFICIAL_IDENTITY_CEILING_EXCEEDED",
                  {"target": best["target"], "identity_fraction": best["identity_fraction"],
                   "coverage_fraction": best["query_coverage_fraction"]})
    else:
        entry["scope"] = UNSUPPORTED_SCOPE
        entry["status"] = NOT_EVALUATED
        entry["reasons"] = ["MOLECULE_TYPE_NOT_IN_RULE_SCOPE"]
        entry["limitations"] = [f"the recorded rule text covers minibinder and VHH, not {molecule_type!r}"]
        return entry
    if entry["findings"]:
        entry["status"] = WOULD_EXCLUDE
        entry["reasons"] = [finding["reason"] for finding in entry["findings"]]
    else:
        entry["status"] = NO_EXCLUSION
    entry["disagrees_with_recorded_t0"] = bool(entry["status"] == WOULD_EXCLUDE and recorded["t0_pass"])
    return entry


def evaluate(project, run, rows, destination, executable=None):
    """Run the official-scope check over ``rows`` and write the versioned artifact."""
    started = time.monotonic()
    rule = resolve_rule(project, run)
    report = {"contract": RULE_VERSION, "check_kind": "additional_pre_upload_novelty_check",
              "created_at": timestamp(), "run_uid": rows[0].get("run_uid") if rows else None,
              "run_id": run.name, "campaign": None, "target_id": rows[0].get("target_id") if rows else None,
              "rule": rule, "reference_set": {}, "search": {}, "candidates": [], "findings": [],
              "summary": {}, "effect_on_recorded_results":
                  "No recorded verdict, rejection reason, candidate identity, ranking or scientific number is "
                  "modified; this artifact is written separately and T0 remains authoritative."}
    manifest = {}
    manifest_file = run / "manifest.json"
    if manifest_file.is_file():
        manifest = json.loads(manifest_file.read_text())
        report["campaign"] = manifest.get("campaign")
    if rule["status"] != RULE_AVAILABLE:
        report["summary"] = {"status": rule["status"], "candidates": len(rows), "evaluated": 0,
                             "would_exclude": 0, "not_evaluated": len(rows), "recorded_t0_pass": None,
                             "disagreements_with_recorded_t0": 0}
        atomic_json(destination, report)
        return report

    executable = executable or _executable(project)
    work = destination.parent / f"{destination.stem}_work"
    work.mkdir(parents=True, exist_ok=True)
    references_by_dossier = {}
    def candidate_dossier(row):
        version = manifest.get("strategy_version", 1) if row.get("binding_provenance") else row.get("strategy_version") or 1
        return dossier_directory(run, version, manifest=manifest or None)
    for row in rows:
        dossier = candidate_dossier(row)
        references_by_dossier.setdefault(dossier, None)
    evaluations = {}
    commands = {}
    reference_metadata = {}
    for dossier in references_by_dossier:
        blacklist = dossier / "known_binders_blacklist.fasta"
        if not blacklist.is_file():
            raise ValueError(f"missing recorded known-binder blacklist {blacklist}")
        references = {sequence for _, sequence in fasta_records(blacklist.read_text())}
        if not references:
            raise ValueError("No public control sequences available; record the evidence gap before claiming novelty")
        reference_metadata[str(blacklist.relative_to(run))] = {"path": str(blacklist.relative_to(run)),
                                                              "sha256": file_digest(blacklist),
                                                              "sequences": len(references)}
        group = [row for row in rows if candidate_dossier(row) == dossier]
        full_length_queries = {row["candidate_id"]: str(row.get("sequence") or "") for row in group
                               if row.get("sequence")}
        command, version, full_length_hits = _search(
            full_length_queries, blacklist, work, f"full_length_{dossier.name}", executable,
            min(rule["thresholds"]["minibinder"]["min_coverage_fraction"],
                rule["thresholds"]["duplicate"]["min_coverage_fraction"]))
        commands["full_length_covscope"] = {"command": command, "version": version,
                                            "min_coverage_fraction": min(
                                                rule["thresholds"]["minibinder"]["min_coverage_fraction"],
                                                rule["thresholds"]["duplicate"]["min_coverage_fraction"]),
                                            "cov_mode": "query_coverage",
                                            "prefilter": "exhaustive (prefilter-mode 2, mask and composition bias "
                                                         "correction off): the rule's coverage floor is measured, "
                                                         "not pre-filtered away"}
        command, version, local_hits = _search(
            full_length_queries, blacklist, work, f"local_alignment_{dossier.name}", executable, 0.0)
        commands["unconstrained_local_informational"] = {"command": command, "version": version,
                                                        "min_coverage_fraction": 0.0,
                                                        "cov_mode": "query_coverage",
                                                        "prefilter": "exhaustive (prefilter-mode 2, mask and "
                                                                     "composition bias correction off)",
                                                        "note": "context only: alignments below the rule's coverage "
                                                                "floor are never used as a verdict"}
        cdr_queries, cdr_rows = {}, []
        for row in group:
            cdr = _cdr_query(row) if str(row.get("molecule_type")) == "VHH" else None
            if cdr:
                cdr_queries[row["candidate_id"]] = cdr
                cdr_rows.append(row["candidate_id"])
        cdr_hits = {}
        if cdr_queries:
            command, version, cdr_hits = _search(
                cdr_queries, blacklist, work, f"cdr_{dossier.name}", executable,
                rule["thresholds"]["antibody_cdr"]["min_cdr_coverage_fraction"])
            commands["cdr_covscope"] = {"command": command, "version": version,
                                        "min_coverage_fraction": rule["thresholds"]["antibody_cdr"]["min_cdr_coverage_fraction"],
                                        "cov_mode": "query_coverage", "annotated_candidates": cdr_rows,
                                        "prefilter": "exhaustive (prefilter-mode 2, mask and composition bias "
                                                     "correction off)"}
        for row in group:
            in_scope_hits = cdr_hits if str(row.get("molecule_type")) == "VHH" else full_length_hits
            evaluations[row["candidate_id"]] = _evaluate_candidate(
                row, rule, references, in_scope_hits, full_length_hits, local_hits)
    for row in rows:
        entry = evaluations[row["candidate_id"]]
        report["candidates"].append(entry)
        report["findings"].extend({"candidate_id": entry["candidate_id"], **finding}
                                  for finding in entry["findings"])
    report["reference_set"] = {"documents": reference_metadata,
                               "scope": "local_known_binder_blacklist_only",
                               "official_reference_library_available": False,
                               "note": "the organiser library includes published papers and patents per target "
                                       "and is not published; no comparison here is proof of official novelty"}
    report["search"] = commands
    statuses = {}
    for entry in report["candidates"]:
        statuses[entry["status"]] = statuses.get(entry["status"], 0) + 1
    report["summary"] = {"status": RULE_AVAILABLE, "candidates": len(report["candidates"]),
                         "evaluated": sum(entry["status"] != NOT_EVALUATED for entry in report["candidates"]),
                         "would_exclude": statuses.get(WOULD_EXCLUDE, 0),
                         "not_evaluated": statuses.get(NOT_EVALUATED, 0),
                         "no_exclusion": statuses.get(NO_EXCLUSION, 0), "status_counts": statuses,
                         "recorded_t0_pass": sum(bool(row.get("t0_pass")) for row in rows),
                         "recorded_t0_rejected": sum(row.get("t0_pass") is False for row in rows),
                         "disagreements_with_recorded_t0": sum(
                             bool(entry.get("disagrees_with_recorded_t0")) for entry in report["candidates"]),
                         "recorded_verdicts_rewritten": False,
                         "elapsed_sec": time.monotonic() - started}
    atomic_json(destination, report)
    return report


def official_novelty_summary(report, artifact, run):
    """Compact additive pointer recorded beside T0; it does not restate or replace a T0 verdict."""
    path = Path(artifact)
    try:
        relative = str(path.relative_to(run))
    except ValueError:
        relative = str(path)
    return {"contract": RULE_VERSION, "artifact": relative,
            "rule_status": report["rule"]["status"], "rule_provenance": report["rule"].get("provenance"),
            "status_counts": report["summary"].get("status_counts", {}),
            "findings": [{"candidate_id": finding["candidate_id"], "reason": finding["reason"]}
                         for finding in report["findings"]],
            "note": "additional pre-upload check; t0_pass and t0_rejection_reasons are unchanged and remain "
                    "authoritative, and a finding here never re-classifies a candidate that passed the exact "
                    "blacklist step",
            "limitations": report["rule"].get("limitations", [])}


def candidate_rows(run, task_id=None):
    if task_id:
        directory = run / "2_subagent_tasks" / task_id
        table = directory / "part_metrics.parquet"
        rows = pq.read_table(table).to_pylist()
        task = json.loads((directory / "task_state.json").read_text())
        assigned = set(task.get("candidate_ids") or [])
        if assigned and {row["candidate_id"] for row in rows} != assigned:
            raise ValueError("Official-scope check must read the complete assigned candidate batch")
        return directory, rows
    rows = pq.read_table(run / "3_final_results/candidate_metrics.parquet").to_pylist()
    return run / "3_final_results", rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--task-id")
    parser.add_argument("--out", type=Path,
                        help=f"artifact path (default: <task or 3_final_results>/{ARTIFACT_NAME})")
    parser.add_argument("--executable", help="MMseqs2 executable (default: configs/local/tools.yaml or PATH)")
    args = parser.parse_args(argv)
    run = args.run.resolve()
    project = args.project.resolve()
    directory, rows = candidate_rows(run, args.task_id)
    destination = args.out or directory / ARTIFACT_NAME
    if not rows:
        raise SystemExit("official novelty check has no candidate rows to evaluate")
    report = evaluate(project, run, rows, destination, executable=args.executable)
    summary = {"rule_version": RULE_VERSION, "rule_status": report["rule"]["status"], **report["summary"],
               "artifact": str(destination), "findings": report["findings"]}
    print(json.dumps(summary, indent=1))
    if report["rule"]["status"] != RULE_AVAILABLE:
        return 2
    unevaluated = [entry["candidate_id"] for entry in report["candidates"] if entry["status"] == NOT_EVALUATED
                   and entry["scope"] == MINIBINDER_COVERAGE]
    if unevaluated:
        print(f"minibinder candidates without an official-scope result: {unevaluated}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
