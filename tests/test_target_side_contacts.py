"""Regression tests for the additive ``s2_target_side_contact_v1`` contract (T1-T6).

These tests cover the R-006 handoff proposal items against the recorded S2-002 run
(read-only) and small synthetic fixtures.  They never edit production inputs; any
tampering is done on temporary copies.
"""
import json
from pathlib import Path

import pytest
import yaml

from src.science.target.epitope_contacts import measure_backbone
from src.science.target.target_side_contacts import (
    MEASUREMENT_VERSION,
    TargetSideMeasurementError,
    annotate_target_side_contacts,
    measure_target_side_backbone,
    target_side_admission_for,
    validate_target_side_policy,
)


PROJECT = Path(__file__).resolve().parents[1]
RUN = PROJECT / "runs/changjiang_2026/TNFA/2026-11-11_02"
TASK = RUN / "2_subagent_tasks/S2-002"
REFERENCE_SHA = "c0bbb0c003ee9d828905f035aea59337a2d814ffec45efec372a73de297c87ca"

REGRESSION = json.loads(
    (Path(__file__).parent / "data/target_side_regression_values.json").read_text())


@pytest.fixture(scope="module")
def s2_inputs():
    if not TASK.is_dir():
        pytest.skip("recorded S2-002 run is not present")
    epitope = {entry["epitope_id"]: entry
               for entry in yaml.safe_load((RUN / "1_target_dossier/epitopes.yaml").read_text())[
                   "epitopes"]}["TNFA-v1-E2a"]
    records = json.loads((TASK / "backbones.json").read_text())
    return epitope, records, TASK / "attempt_01/input/target.pdb"


def _hold_policy(epitope, *, action="hold", binder_scope="all_binder", cutoff=2.0):
    return {
        "policy_id": "r006-target-side-steric",
        "reason": "R-006 target-side sterile fail-closed admission for this contract.",
        "action": action,
        "strategy_version": 1,
        "epitope_ids": [epitope["epitope_id"]],
        "declared_residues": sorted(epitope["uniprot_residues"]),
        "residue_namespace": "uniprot",
        "binder_scope": binder_scope,
        "contact_definition": {"atoms": "heavy_atom", "distance_A": 4.5,
                               "comparison": "lt"},
        "steric": {"min_heavy_atom_distance_A": cutoff},
        "aggregation": "per_backbone",
    }


def test_t1_reproduces_r005_all_atom_values(s2_inputs):
    """T1: per-backbone all-binder x full-atom values match the R-005 contract."""
    epitope, records, reference = s2_inputs
    expected = REGRESSION["backbones"]
    for record in records:
        measurement = measure_target_side_backbone(
            RUN / record["mpnn_pdb"], reference, record, epitope,
            reference_sha256=REFERENCE_SHA)
        exp = expected[record["display_id"]]
        assert measurement["measurement_version"] == MEASUREMENT_VERSION
        assert measurement["status"] == "MEASURED"
        for protomer, values in exp["per_prototmer"].items():
            actual = measurement["per_prototmer"][protomer]
            assert actual["min_all_binder_A"] == pytest.approx(values["min_all_binder_A"], abs=1e-4)
            assert actual["min_design_positions_A"] == pytest.approx(
                values["min_design_positions_A"], abs=1e-4)
            if "pairs_lt_1.5A_all_binder" in values:
                assert actual["pairs_lt_1.5A_all_binder"] == values["pairs_lt_1.5A_all_binder"]
                assert actual["pairs_lt_2.0A_all_binder"] == values["pairs_lt_2.0A_all_binder"]
                assert actual["declared_contacts_lt_4.5A"] == values["declared_contacts_lt_4.5A"]
                assert actual["hotspot_contacts_lt_4.5A"] == values["hotspot_contacts_lt_4.5A"]
        for protomer in ("B", "C"):
            assert measurement["per_prototmer"][protomer]["declared_contacts_lt_4.5A"] == []
            assert measurement["per_prototmer"][protomer]["min_all_binder_A"] > 7.5
        assert measurement["inputs"]["reference_sha256"] == REFERENCE_SHA
        assert measurement["inputs"]["chain_map_digest"]
        assert measurement["placement"]["anchor_prototmer"] == "A"


def test_t2_no_coordinate_copy_without_per_protomer_placement(s2_inputs):
    """T2: the same pose without the per-protomer transform is not reportable."""
    epitope, records, reference = s2_inputs
    record = next(r for r in records if r["display_id"] == "TNFA-v1-E2a-b01")
    measurement = measure_target_side_backbone(
        RUN / record["mpnn_pdb"], reference, record, epitope,
        reference_sha256=REFERENCE_SHA)
    assert measurement["per_prototmer"]["A"]["min_all_binder_A"] == pytest.approx(1.9304, abs=1e-4)
    unplaced = REGRESSION["unplaced_min_all_binder_A"]["b01"]
    assert measurement["per_prototmer"]["A"]["min_all_binder_A"] < unplaced - 10.0
    assert measurement["placement"]["protomers"]["A"]["n_fit_atoms"] == 152
    assert measurement["placement"]["protomers"]["A"]["det"] > 0
    assert measurement["placement"]["transform_spread_A"]["A"] == 0.0


def test_t3_fail_closed_on_malformed_inputs(s2_inputs):
    """T3: malformed-input cases raise rather than report a coordinate copy."""
    epitope, records, reference = s2_inputs
    base = next(r for r in records if r["display_id"] == "TNFA-v1-E2a-b01")

    bad_chain = json.loads(json.dumps(base))
    bad_chain["chain_map"] = [dict(row, target_tool_chain="X") for row in base["chain_map"]]

    no_chain = json.loads(json.dumps(base))
    no_chain["chain_map"] = [{k: v for k, v in row.items() if k != "target_tool_chain"}
                              for row in no_chain["chain_map"]]

    mismatch = json.loads(json.dumps(base))
    mismatch["chain_map"] = [dict(row) for row in mismatch["chain_map"]]
    # Force an identity mismatch on a TARGET row (first binder row is not measured).
    for index, row in enumerate(mismatch["chain_map"]):
        if row.get("chain") != "H":
            mismatch["chain_map"][index]["amino_acid"] = "Z"
            break

    for name, record in (("reference chain", bad_chain), ("no target_tool_chain", no_chain),
                         ("identity mismatch", mismatch)):
        with pytest.raises(TargetSideMeasurementError):
            measure_target_side_backbone(
                RUN / record["mpnn_pdb"], reference, record, epitope,
                reference_sha256=REFERENCE_SHA)

    # The unmodified base measurement measures successfully (it is the valid control).
    measure_target_side_backbone(
        RUN / base["mpnn_pdb"], reference, base, epitope,
        reference_sha256=REFERENCE_SHA)

    # CA RMSD above tolerance fails closed.
    with pytest.raises(TargetSideMeasurementError):
        measure_target_side_backbone(
            RUN / base["mpnn_pdb"], reference, base, epitope,
            reference_sha256=REFERENCE_SHA, placement_tolerance_A=1e-9)


def test_t3_fail_closed_marks_backbone_unavailable_not_no_contact(s2_inputs):
    """T3: an unavailable backbone is HOLD under a hold policy, never NO_CONTACT/PASS."""
    epitope, _, _ = s2_inputs
    policy = _hold_policy(epitope)
    measurements = [{
        "status": "UNAVAILABLE",
        "backbone": {"display_id": "b02", "epitope_id": epitope["epitope_id"]},
        "reason": "above placement RMSD tolerance",
    }]
    admission = target_side_admission_for(measurements, policy, 1)
    assert admission["hold"] is True
    assert admission["status"] == "HOLD"
    assert admission["reason"] == "target_side_measurement_unavailable"
    assert admission["per_backbone"][0]["status"] == "ABOVE_RMSD_TOLERANCE"


def test_t4_mixed_contacting_and_unavailable_batch_does_not_pass(s2_inputs):
    """T4: one contacting + one UNAVAILABLE backbone must not PASS the batch."""
    epitope, _, _ = s2_inputs
    policy = _hold_policy(epitope)

    def contacting(display):
        return {
            "status": "MEASURED",
            "backbone": {"display_id": display, "epitope_id": epitope["epitope_id"]},
            "anchor_prototmer_only": {
                "min_all_binder_A": 3.5, "min_design_positions_A": 4.0,
                "declared_contacts_lt_4.5A": [96, 141],
            },
            "coverage": {"unmodelled_or_unmapped": []},
        }

    unavailable = {"status": "UNAVAILABLE",
                   "backbone": {"display_id": "b02", "epitope_id": epitope["epitope_id"]},
                   "reason": "reference chain missing"}

    admission = target_side_admission_for([contacting("b01"), unavailable], policy, 1)
    assert admission["status"] == "HOLD"
    assert admission["hold"] is True
    assert admission["reason"] == "target_side_measurement_unavailable"
    assert any(entry["status"] == "MEASUREMENT_UNAVAILABLE"
               for entry in admission["per_backbone"])

    clean = target_side_admission_for([contacting("b01"), contacting("b02")], policy, 1)
    assert clean["status"] == "PASS" and clean["hold"] is False


def test_t4_penetrating_sibling_cannot_be_admitted_by_contacting_backbone(s2_inputs):
    """T4: a < 2.0 A penetrating backbone holds even when a sibling contacts."""
    epitope, _, _ = s2_inputs
    policy = _hold_policy(epitope)
    contacting = {
        "status": "MEASURED",
        "backbone": {"display_id": "b01", "epitope_id": epitope["epitope_id"]},
        "anchor_prototmer_only": {"min_all_binder_A": 3.5, "min_design_positions_A": 4.0,
                                  "declared_contacts_lt_4.5A": [96, 141]},
        "coverage": {"unmodelled_or_unmapped": []},
    }
    penetrating = {
        "status": "MEASURED",
        "backbone": {"display_id": "b02", "epitope_id": epitope["epitope_id"]},
        "anchor_prototmer_only": {"min_all_binder_A": 1.5, "min_design_positions_A": 2.2,
                                  "declared_contacts_lt_4.5A": [96, 141]},
        "coverage": {"unmodelled_or_unmapped": []},
    }
    admission = target_side_admission_for([contacting, penetrating], policy, 1)
    assert admission["status"] == "HOLD"
    assert admission["reason"] == "target_side_steric_penetration_lt_2.0A"
    assert any(entry["steric_penetration"] for entry in admission["per_backbone"])


def test_t4_real_batch_holds_on_steric_penetration(s2_inputs):
    """T4: the real S2-002 batch holds because BOTH backbones penetrate < 2.0 A."""
    epitope, records, reference = s2_inputs
    policy = _hold_policy(epitope)
    measurements = [measure_target_side_backbone(
        RUN / record["mpnn_pdb"], reference, record, epitope,
        reference_sha256=REFERENCE_SHA) for record in records]
    admission = target_side_admission_for(measurements, policy, 1)
    assert admission["hold"] is True
    assert admission["reason"] == "target_side_steric_penetration_lt_2.0A"
    assert all(entry["steric_penetration"] for entry in admission["per_backbone"])


def test_t4_annotate_mode_does_not_hold(s2_inputs):
    """An annotate-only target-side policy reports the measurement without holding."""
    epitope, records, reference = s2_inputs
    policy = _hold_policy(epitope, action="annotate")
    measurements = [measure_target_side_backbone(
        RUN / record["mpnn_pdb"], reference, record, epitope,
        reference_sha256=REFERENCE_SHA) for record in records]
    admission = target_side_admission_for(measurements, policy, 1)
    assert admission["status"] == "ANNOTATED" and admission["hold"] is False


def test_t5_identity_and_history(s2_inputs):
    """T5: identity (shas + chain_map digest) recorded and the document is JSON-serialisable."""
    epitope, records, reference = s2_inputs
    base = next(r for r in records if r["display_id"] == "TNFA-v1-E2a-b01")
    measurement = measure_target_side_backbone(
        RUN / base["mpnn_pdb"], reference, base, epitope,
        reference_sha256=REFERENCE_SHA)
    assert measurement["inputs"]["pose_sha256"]
    assert measurement["inputs"]["reference_sha256"] == REFERENCE_SHA
    assert measurement["inputs"]["chain_map_digest"]
    assert measurement["inputs"]["epitope_declared_sets_digest"]
    json.dumps(measurement)  # smoke; serialisable, no candidate rows


def test_t5_versioned_document_is_additive_and_not_a_candidate_row(s2_inputs):
    """T5: the produced document introduces no candidate rows and keeps lineage fields."""
    epitope, records, reference = s2_inputs
    measurement = measure_target_side_backbone(
        RUN / records[0]["mpnn_pdb"], reference, records[0], epitope,
        reference_sha256=REFERENCE_SHA)
    assert "candidate_id" not in measurement
    assert measurement["backbone"]["parent_backbone_id"] == records[0]["parent_backbone_id"]
    assert measurement["backbone"]["display_id"] == records[0]["display_id"]


def test_t6_v2_document_is_byte_identical(s2_inputs):
    """T6: re-measuring with v2 reproduces the recorded v2 document exactly (additive)."""
    epitope, records, _ = s2_inputs
    recorded = json.loads((TASK / "epitope_contacts.json").read_text())
    assert recorded["measurement_version"] == "s2_epitope_contacts_v2"
    for index, record in enumerate(records):
        measured = measure_backbone(RUN / record["mpnn_pdb"], record, epitope)
        baseline = recorded["backbones"][index]
        assert measured["min_heavy_atom_distance_A"] == pytest.approx(
            baseline["min_heavy_atom_distance_A"], abs=1e-9)
        assert measured["contacts"] == baseline["contacts"]
        assert measured["declared_sets"] == baseline["declared_sets"]


def test_target_side_policy_vocabulary():
    """The new policy vocabulary is accepted; the frozen v2 aggregation is rejected."""
    validated = validate_target_side_policy({
        "policy_id": "p1", "reason": "reason", "action": "hold", "strategy_version": 1,
        "epitope_ids": ["E1"], "declared_residues": [96, 141],
        "residue_namespace": "uniprot", "binder_scope": "all_binder",
        "contact_definition": {"atoms": "heavy_atom", "distance_A": 4.5, "comparison": "lt"},
        "steric": {"min_heavy_atom_distance_A": 2.0}, "aggregation": "per_backbone",
    })
    assert validated["binder_scope"] == "all_binder"
    assert validated["steric"]["min_heavy_atom_distance_A"] == 2.0
    with pytest.raises(ValueError):
        validate_target_side_policy({"policy_id": "p", "reason": "r", "action": "hold",
                                     "declared_residues": [96], "residue_namespace": "uniprot",
                                     "binder_scope": "all_binder",
                                     "contact_definition": {"atoms": "heavy_atom",
                                                            "distance_A": 4.5,
                                                            "comparison": "lt"},
                                     "steric": {"min_heavy_atom_distance_A": 2.0},
                                     "aggregation": "any_backbone_contacts"})


def test_annotate_writes_versioned_file_beside_v2(tmp_path):
    """The target-side annotate writes an additive file without touching epitope_contacts.json."""
    if not TASK.is_dir():
        pytest.skip("recorded S2-002 run is not present")
    import shutil
    root = tmp_path
    (root / "2_subagent_tasks/S2-002/attempt_01/input").mkdir(parents=True, exist_ok=True)
    (root / "2_subagent_tasks/S2-002/mpnn_inputs").mkdir(parents=True, exist_ok=True)
    (root / "1_target_dossier").mkdir(parents=True, exist_ok=True)
    for source, target in [
        (RUN / "1_target_dossier/epitopes.yaml", root / "1_target_dossier/epitopes.yaml"),
        (TASK / "attempt_01/input/target.pdb", root / "2_subagent_tasks/S2-002/attempt_01/input/target.pdb"),
        (TASK / "attempt_01/input/generator_spec.json", root / "2_subagent_tasks/S2-002/attempt_01/input/generator_spec.json"),
        (TASK / "backbones.json", root / "2_subagent_tasks/S2-002/backbones.json"),
    ]:
        shutil.copy2(source, target)
    for pose in (TASK / "mpnn_inputs").glob("*.pdb"):
        shutil.copy2(pose, root / "2_subagent_tasks/S2-002/mpnn_inputs/" / pose.name)

    epitope = yaml.safe_load((root / "1_target_dossier/epitopes.yaml").read_text())["epitopes"][0]
    task = {"key": "S2-002", "task_id": "S2-002", "branch_id": "TNFA-v1-E2a-v1",
            "batch_id": "batch-1", "budget": {"strategy_version": 1},
            "output_artifacts": ["2_subagent_tasks/S2-002/backbones.json"]}
    run = {"run_uid": "82fbb7c2-aab1-4fcf-8dfa-331120958ab5", "path": str(root),
           "epitope_contact_measurement": {}, "target_side_contact_admission": {
               "policy_id": "r006", "reason": "r", "action": "hold", "strategy_version": 1,
               "epitope_ids": ["TNFA-v1-E2a"],
               "declared_residues": sorted(epitope["uniprot_residues"]),
               "residue_namespace": "uniprot", "binder_scope": "all_binder",
               "contact_definition": {"atoms": "heavy_atom", "distance_A": 4.5,
                                      "comparison": "lt"},
               "steric": {"min_heavy_atom_distance_A": 2.0},
               "aggregation": "per_backbone"}}
    manifest = {"strategy_version": 1}
    outcome = annotate_target_side_contacts(root, task, run, manifest)
    v2 = root / "2_subagent_tasks/S2-002/epitope_contacts.json"
    target = root / outcome["measurement_path"]
    assert target.name == "target_side_contacts.json"
    assert not v2.exists()
    assert target.is_file()
