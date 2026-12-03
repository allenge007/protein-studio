"""Tests for the additional official-scope novelty check (no recorded verdict is rewritten)."""
import json
from pathlib import Path

import pytest

from src.science.scoring import official_novelty as check

CHECKOUT = Path(__file__).resolve().parents[1]


def frozen_snapshot():
    index = json.loads((CHECKOUT / check.DEFAULT_RULE_INDEX).read_text())
    snapshot = index["snapshots"][0]
    return index, snapshot, CHECKOUT / check.DEFAULT_RULE_INDEX.parent / snapshot["document"]


def test_rule_thresholds_are_read_from_the_recorded_document_with_provenance():
    index, snapshot, path = frozen_snapshot()
    assert check.file_digest(path) == snapshot["sha256"] == snapshot["origin"]["recorded_sha256"]
    clauses = check.parse_novelty_clauses(json.loads(path.read_text()))
    assert clauses["thresholds"] == {
        "duplicate": {"min_coverage_fraction": 0.9, "coverage_comparison": "greater_than",
                      "required_identity_fraction": 1.0},
        "minibinder": {"min_coverage_fraction": 0.8, "max_identity_fraction": 0.7},
        "antibody_cdr": {"min_cdr_coverage_fraction": 0.8, "max_cdr_identity_fraction": 0.7},
    }
    assert clauses["cdr_definition"] == {"tool": "ANARCII", "numbering": "IMGT",
                                         "regions": ["CDR1", "CDR2", "CDR3"]}
    assert "90%" in clauses["clauses"]["duplicate"]["quoted"] and "ANARCII" in clauses["clauses"]["cdr_definition"]["quoted"]
    assert snapshot["source_url"] and snapshot["retrieved_at"] and snapshot["page_updated_at"]


def test_missing_novelty_clause_fails_closed():
    with pytest.raises(check.RuleTextUnavailable):
        check.parse_novelty_clauses({"body": "赛事细则没有新颖性条款", "body_en": ""})


def test_conflicting_parallel_rule_text_fails_closed():
    document = json.loads(frozen_snapshot()[2].read_text())
    document["body_en"] = document["body_en"].replace(
        "covers more than 90% of an earlier sequence", "covers more than 95% of an earlier sequence")
    with pytest.raises(check.RuleTextUnavailable):
        check.parse_novelty_clauses(document)


def test_tampered_frozen_snapshot_is_reported_and_not_used(tmp_path):
    source = frozen_snapshot()[2]
    rules = tmp_path / check.DEFAULT_RULE_INDEX.parent
    rules.mkdir(parents=True)
    (rules / "index.json").write_text((CHECKOUT / check.DEFAULT_RULE_INDEX).read_text())
    tampered = json.loads(source.read_text())
    tampered["body"] = tampered["body"].replace("≤70%", "≤99%")
    (rules / source.name).write_text(json.dumps(tampered))
    run = tmp_path / "run"
    run.mkdir()
    rule = check.resolve_rule(tmp_path, run)
    assert rule["status"] == check.RULE_PROVENANCE_MISMATCH
    assert "no candidate is re-classified" in rule["limitations"][0]


def test_missing_rule_document_is_not_evaluated_and_changes_nothing(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    rule = check.resolve_rule(tmp_path, run)
    assert rule["status"] == check.RULE_UNAVAILABLE
    report = check.evaluate(tmp_path, run, [{"candidate_id": "x", "sequence": "ACDE", "molecule_type": "minibinder",
                                             "strategy_version": 1, "t0_pass": True}],
                            tmp_path / "official_novelty.json")
    assert report["summary"]["status"] == check.RULE_UNAVAILABLE
    assert report["findings"] == [] and report["candidates"] == []


def test_coverage_and_cdr_scope_verdicts_are_distinct_findings(tmp_path, monkeypatch):
    run = tmp_path / "run"
    dossier = run / "1_target_dossier"
    dossier.mkdir(parents=True)
    (dossier / "known_binders_blacklist.fasta").write_text(">known\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ\n")
    rows = [
        {"candidate_id": "duplicate", "sequence": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ", "molecule_type": "minibinder",
         "strategy_version": 1, "t0_pass": True, "rejection_reasons": []},
        {"candidate_id": "ceiling", "sequence": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVA", "molecule_type": "minibinder",
         "strategy_version": 1, "t0_pass": True, "rejection_reasons": []},
        {"candidate_id": "boundary", "sequence": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVT", "molecule_type": "minibinder",
         "strategy_version": 1, "t0_pass": True, "rejection_reasons": []},
        {"candidate_id": "below_floor", "sequence": "MKTAYIAKQRQISFVKSHFSRQLEERLG", "molecule_type": "minibinder",
         "strategy_version": 1, "t0_pass": False, "rejection_reasons": ["FORMAT_LENGTH"]},
        {"candidate_id": "vhh_unannotated", "sequence": "QVQLVESGGGLVQPGGSLRLSCAASG", "molecule_type": "VHH",
         "strategy_version": 1, "t0_pass": True, "rejection_reasons": []},
        {"candidate_id": "vhh_annotated", "sequence": "QVQLVESGGGLVQPGGSLRLSCAASGAKLEWAAKGRFTISRDNAK",
         "molecule_type": "VHH", "strategy_version": 1, "t0_pass": True, "rejection_reasons": [],
         "official_cdr_numbering": "anarcii_imgt", "official_cdr_tool": "ANARCII",
         "official_cdr_spans": [[1, 5], [10, 14]]},
    ]
    hits = {
        "duplicate": [{"target": "known", "identity_fraction": 1.0, "alignment_length": 32, "query_coverage_fraction": 1.0,
                       "target_coverage_fraction": 1.0, "evalue": 1e-9, "bits": 100.0}],
        "ceiling": [{"target": "known", "identity_fraction": 0.95, "alignment_length": 31, "query_coverage_fraction": 0.9,
                     "target_coverage_fraction": 0.9, "evalue": 1e-9, "bits": 90.0}],
        "boundary": [{"target": "known", "identity_fraction": 0.7, "alignment_length": 30, "query_coverage_fraction": 0.8,
                      "target_coverage_fraction": 0.8, "evalue": 1e-9, "bits": 80.0}],
        "below_floor": [{"target": "known", "identity_fraction": 1.0, "alignment_length": 26, "query_coverage_fraction": 0.79,
                         "target_coverage_fraction": 0.9, "evalue": 1e-9, "bits": 70.0}],
        "vhh_annotated": [{"target": "known", "identity_fraction": 0.72, "alignment_length": 8, "query_coverage_fraction": 0.85,
                           "target_coverage_fraction": 0.25, "evalue": 1e-6, "bits": 30.0}],
    }

    def fake_search(queries, references, work, label, executable, min_coverage):
        selected = {identity: hits[identity] for identity in queries if identity in hits}
        if label.startswith("cdr_"):
            selected = {identity: value for identity, value in selected.items() if identity.startswith("vhh_")}
        else:
            selected = {identity: value for identity, value in selected.items()
                        if identity in {"duplicate", "ceiling", "boundary", "below_floor"}}
        return ["mmseqs", "easy-search"], "test-version", selected

    monkeypatch.setattr(check, "_search", fake_search)
    monkeypatch.setattr(check, "_executable", lambda project: "/test/mmseqs")
    destination = run / "3_final_results" / check.ARTIFACT_NAME
    report = check.evaluate(CHECKOUT, run, rows, destination)
    by_id = {entry["candidate_id"]: entry for entry in report["candidates"]}
    assert report["rule"]["status"] == check.RULE_AVAILABLE
    assert report["rule"]["provenance"]["sha256"]
    assert by_id["duplicate"]["status"] == check.WOULD_EXCLUDE
    assert by_id["duplicate"]["reasons"] == ["OFFICIAL_DUPLICATE"]
    assert by_id["ceiling"]["reasons"] == ["OFFICIAL_IDENTITY_CEILING_EXCEEDED"]
    # At exactly the 70% ceiling / 80% coverage the rule does not exclude.
    assert by_id["boundary"]["status"] == check.NO_EXCLUSION
    # Coverage below the rule's 80% floor is outside the comparison, exact match or not.
    assert by_id["below_floor"]["status"] == check.NO_EXCLUSION
    assert by_id["below_floor"]["disagrees_with_recorded_t0"] is False
    assert by_id["vhh_unannotated"]["status"] == check.NOT_EVALUATED
    assert by_id["vhh_unannotated"]["reasons"] == ["OFFICIAL_CDR_NUMBERING_UNAVAILABLE"]
    assert by_id["vhh_unannotated"]["numbers"]["cdr_identity_max"] is None
    assert by_id["vhh_annotated"]["reasons"] == ["OFFICIAL_CDR_IDENTITY_CEILING_EXCEEDED"]
    assert report["summary"]["would_exclude"] == 3 and report["summary"]["not_evaluated"] == 1
    assert report["summary"]["recorded_verdicts_rewritten"] is False
    # Findings are separately labelled and carry the recorded verdict untouched.
    assert {(finding["candidate_id"], finding["reason"]) for finding in report["findings"]} == {
        ("duplicate", "OFFICIAL_DUPLICATE"), ("ceiling", "OFFICIAL_IDENTITY_CEILING_EXCEEDED"),
        ("vhh_annotated", "OFFICIAL_CDR_IDENTITY_CEILING_EXCEEDED")}
    assert by_id["duplicate"]["recorded_t0"]["t0_pass"] is True
    assert by_id["duplicate"]["disagrees_with_recorded_t0"] is True
    written = json.loads(destination.read_text())
    assert written["summary"]["would_exclude"] == 3
    assert written["reference_set"]["official_reference_library_available"] is False
    assert written["search"]["full_length_covscope"]["cov_mode"] == "query_coverage"
    assert written["effect_on_recorded_results"].startswith("No recorded verdict")
