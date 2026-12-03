"""T0: explicit track rules and measured sequence risks, without uncalibrated score cutoffs."""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import time

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from src.core.config import effective_profile_config, target_binder_length_range
from src.core.utils import atomic_json
from src.science.target.msa import fasta_records
from src.science.target.context import dossier_directory
from .mmseqs_input import private_reference_fasta
from .official_novelty import ARTIFACT_NAME, evaluate as evaluate_official_novelty, official_novelty_summary
from .protocol import file_digest


def search_blacklist(candidates, blacklist, directory, executable):
    query = directory / "queries.fasta"
    query.write_text("".join(f">{r['candidate_id']}\n{r['sequence']}\n" for r in candidates))
    reference = private_reference_fasta(blacklist, directory, "blacklist_reference.fasta")
    output = directory / "blacklist_hits.tsv"
    command = [executable, "easy-search", str(query), str(reference), str(output), str(directory / "mmseqs-tmp"),
               "--format-output", "query,target,fident,alnlen,qcov,tcov,evalue,bits", "--threads", "2",
               "--max-seqs", "1000", "-s", "7.5", "--alignment-mode", "3"]
    with (directory / "mmseqs.stdout.log").open("w") as stdout, (directory / "mmseqs.stderr.log").open("w") as stderr:
        subprocess.run(command, check=True, stdout=stdout, stderr=stderr)
    hits = {}
    for line in output.read_text().splitlines():
        query_id, target, identity, length, qcov, tcov, evalue, bits = line.split("\t")
        hits.setdefault(query_id, []).append(dict(target=target, identity=float(identity), alignment_length=int(length),
                            query_coverage=float(qcov), target_coverage=float(tcov), evalue=float(evalue), bits=float(bits)))
    version = subprocess.run([executable, "version"], capture_output=True, text=True, check=True).stdout.strip()
    return hits, {"version": version, "command": command, "no_hit_meaning": "No significant hit returned; not proof of novelty"}


def sequence_rules(row, length_range, exact_blacklist, duplicate=False):
    sequence = row["sequence"]
    reasons, risks = [], []
    if not set(sequence).issubset(set("ACDEFGHIKLMNPQRSTVWY")):
        reasons.append("NONCANONICAL_AA")
    if not length_range[0] <= len(sequence) <= length_range[1]:
        reasons.append("FORMAT_LENGTH")
    if row["molecule_type"] == "VHH" and not row["framework_valid"]:
        reasons.append("VHH_FRAMEWORK_INVALID")
    if sequence in exact_blacklist:
        reasons.append("BLACKLIST_HOMOLOGY")
    if duplicate:
        reasons.append("DUPLICATE_SEQUENCE")
    cysteines = sequence.count("C")
    if cysteines % 2:
        risks.append("ODD_CYSTEINE_COUNT")
    mpnn_score = row.get("mpnn_score")
    if mpnn_score is None:
        if row.get("sequence_design_method") not in {"RFD4-Proteina-codesign", "BindCraft2-codesign", "PointPolish-v1"}:
            raise ValueError("Missing/non-finite MPNN compatibility score; sequence-design handoff is incomplete")
    elif not math.isfinite(mpnn_score):
        raise ValueError("Missing/non-finite MPNN compatibility score; sequence-design handoff is incomplete")
    window = min(9, len(sequence))
    hydrophobic = max((sum(aa in "AILMFWVY" for aa in sequence[i:i + window]) / window
                       for i in range(len(sequence) - window + 1)), default=0)
    return {"rejection_reasons": reasons, "risk_flags": risks, "cysteine_count": cysteines,
            "max_hydrophobic_window_fraction": hydrophobic, "hydrophobic_window_length": window,
            "t0_pass": not reasons, "g0_status": "FAIL" if reasons else "PASS"}


def prefilter(project, run, task_id):
    started = time.monotonic()
    directory = run / "2_subagent_tasks" / task_id
    task = json.loads((directory / "task_state.json").read_text())
    manifest = json.loads((run / "manifest.json").read_text())
    campaign = effective_profile_config(manifest)
    length_range = target_binder_length_range(campaign, manifest["target_id"])
    all_rows = pq.read_table(run / "3_final_results/candidate_metrics.parquet").to_pylist()
    selected = [r for r in all_rows if r["candidate_id"] in task["candidate_ids"]]
    if len(selected) != len(set(task["candidate_ids"])):
        raise ValueError("T0 candidate identity is absent from the single-writer table")
    local_file = project / "configs/local/tools.yaml"
    local = yaml.safe_load(local_file.read_text()) if local_file.exists() else {}
    executable = local.get("mmseqs") or shutil.which("mmseqs")
    if not executable:
        raise ValueError("MMseqs2 is missing; set its executable in configs/local/tools.yaml")
    work = directory / f"attempt_{task['attempt']:02d}"
    work.mkdir(parents=True, exist_ok=True)
    groups = {}
    for row in selected:
        version = task["budget"].get("strategy_version", 1) if row.get("binding_provenance") else row.get("strategy_version", 1)
        dossier = dossier_directory(run, version, manifest=manifest)
        groups.setdefault(dossier, []).append(row)
    hits, searches, controls, identities = {}, {}, {}, {}
    for dossier, group in groups.items():
        blacklist = dossier / "known_binders_blacklist.fasta"
        references = fasta_records(blacklist.read_text())
        if not references:
            raise ValueError("No public control sequences available; record the evidence gap before claiming novelty")
        location = work / dossier.name
        location.mkdir(exist_ok=True)
        valid = [r for r in group if r["sequence"] and set(r["sequence"]).issubset(set("ACDEFGHIKLMNPQRSTVWY"))]
        found, search = search_blacklist(valid, blacklist, location, executable) if valid else ({}, {"status": "NO_VALID_QUERY"})
        hits.update(found)
        searches[str(dossier.relative_to(run))] = search
        for row in group:
            controls[row["candidate_id"]] = {s for _, s in references}
            identities[row["candidate_id"]] = {"path": str(blacklist.relative_to(run)), "sha256": file_digest(blacklist)}
    representatives = {}
    for row in sorted(all_rows, key=lambda r: (r["display_id"], r["candidate_id"])):
        representatives.setdefault(row["sequence"], row["candidate_id"])
    results = []
    for row in selected:
        checks = sequence_rules(row, length_range, controls[row["candidate_id"]], representatives[row["sequence"]] != row["candidate_id"])
        candidate_hits = hits.get(row["candidate_id"], [])
        identity = max((h["identity"] for h in candidate_hits), default=None)
        if candidate_hits:
            checks["risk_flags"].append("BLACKLIST_ALIGNMENT_REQUIRES_INTERPRETATION")
        results.append({**row, **checks, "t0_rejection_reasons": checks["rejection_reasons"], "max_blacklist_identity": identity,
                        "blacklist_hits": candidate_hits, "blacklist_ref": identities[row["candidate_id"]],
                        "evaluation_status": "T0_PASSED" if checks["t0_pass"] else "REJECTED_T0"})
    from .cdr_annotation import annotate
    annotation = annotate(project, results, work)
    if manifest.get("historical_review"):
        from .annotations import annotate_retained
        annotate_retained(run,manifest,results,directory)
    pq.write_table(pa.Table.from_pylist(results), directory / "part_metrics.parquet")
    # Additional, separately versioned pre-upload check. It is written beside T0 and never
    # rewrites t0_pass, rejection reasons, candidate identity or a recorded measurement.
    official = evaluate_official_novelty(project, run, results, directory / ARTIFACT_NAME,
                                         executable=executable)
    atomic_json(directory / "t0_summary.json", {"candidate_ids": task["candidate_ids"],
        "passed_ids": [r["candidate_id"] for r in results if r["t0_pass"]], "mmseqs": searches,
        "elapsed_sec": time.monotonic() - started, "blacklist_sequences": len(set().union(*controls.values())),
        "soft_thresholds": "None: MPNN compatibility, cysteine and hydrophobic statistics are not affinity gates",
        "official_novelty": official_novelty_summary(official, directory / ARTIFACT_NAME, run),
        "cdr_annotation": ({"status_counts": annotation.get("status_counts"),
                            "path": str((work / "anarcii_annotations.json").relative_to(run))} if annotation else None)})
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--task-id", required=True)
    args = parser.parse_args()
    rows = prefilter(args.project.resolve(), args.run.resolve(), args.task_id)
    print(json.dumps({"candidates": len(rows), "passed": sum(r["t0_pass"] for r in rows)}))
