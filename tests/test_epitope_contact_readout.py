"""Focused regressions for the protomer-resolved S2 contact *readout*.

The recorded readout defect, seen on the TNFA 2026-11-09_01 documents: the
measurement itself was protomer-aware, but a reader of the document could not see
that.  ``per_target_chain`` had the single key of the merged design-view PDB chain
with the protomers only nested below it, ``mapped_residue_count`` counted unique
UniProt positions so a homotrimer of 3 x 152 mapped residues read 152, the
aggregate and anchor scopes carried no identity of their own, and the only
declared-patch readout was the frozen v1 collapse of the last mapped protomer --
whose declared-set contact set was empty even where the anchor patch was contacted.

These tests pin the repaired readout: every scope names itself and counts the
residue rows it measured, each protomer is directly addressable, and the
declared-patch block reports the anchor protomer's contacts.  The frozen v1 fields
and the v1-driven admission verdict stay unchanged.
"""
import pytest

from src.science.target.epitope_contacts import (
    LEGACY_DECLARED_SCOPE,
    READOUT_VERSION,
    _admission_for,
    measure_backbone,
)

from test_epitope_contact_protomers import _epitope, _record, _structure


def _trimer_rows(anchor_x):
    """Three protomers of two positions each; the neighbour protomers are far away.

    The last protomer E is deliberately placed far away, which is what makes the
    frozen v1 collapse hide the anchor's contacts.
    """
    rows = [{"tool": "A", "uniprot": 101, "x": anchor_x},
            {"tool": "A", "uniprot": 102, "x": anchor_x + 0.5},
            {"tool": "D", "uniprot": 101, "x": 2.0},
            {"tool": "D", "uniprot": 102, "x": 75.0},
            {"tool": "E", "uniprot": 101, "x": 80.0},
            {"tool": "E", "uniprot": 102, "x": 85.0}]
    return rows


def _measured(tmp_path, rows, declared=(101, 102, 103)):
    path = _structure(tmp_path / "trimer.pdb", rows)
    return measure_backbone(path, _record(path, rows), _epitope(declared=declared))


def test_per_target_chain_reports_protomer_count_and_measured_rows(tmp_path):
    rows = _trimer_rows(2.0)
    measurement = _measured(tmp_path, rows)
    chain = measurement["protomer_measurement"]["per_target_chain"]["T"]

    # The merged design view has one PDB chain, but the readout names the protomers
    # and counts the residue rows measured instead of only the unique positions.
    assert chain["protomer_count"] == 3
    assert chain["protomer_labels"] == ["A", "D", "E"]
    assert chain["mapped_residue_count"] == chain["measured_residue_rows"] == 6
    assert chain["unique_uniprot_positions"] == 2

    protomer = measurement["protomer_measurement"]
    # Each protomer is directly addressable without knowing the PDB chain wrapper.
    assert sorted(protomer["per_prototmer"]) == ["T/A", "T/D", "T/E"]
    assert protomer["per_prototmer"]["T/A"]["protomer"] == "A"
    assert protomer["per_prototmer"]["T/A"]["target_chain"] == "T"
    for label in ("T/A", "T/D", "T/E"):
        assert protomer["per_prototmer"][label]["mapped_residue_count"] == 2
    assert sorted(protomer["per_prototmer"]) == sorted(
        key for key in protomer["declared_patch"]["scopes"]["per_prototmer"])


def test_aggregate_scope_is_never_identical_to_the_anchor_scope(tmp_path):
    rows = _trimer_rows(2.0)
    measurement = _measured(tmp_path, rows)
    protomer = measurement["protomer_measurement"]
    aggregate = protomer["aggregate_across_protomers"]
    anchor = protomer["anchor_prototmer_only"]

    # Identity: the aggregate names every chain it measured, the anchor names one.
    assert aggregate["scope"] == "aggregate_across_protomers"
    assert anchor["scope"] == "anchor_prototmer_only"
    assert aggregate["protomer"] is None and anchor["protomer"] == "A"
    assert aggregate["target_chains"] == ["T"] and anchor["target_chain"] == "T"

    # Counts: the aggregate counts the 6 residue rows it measured, the anchor 2.
    assert aggregate["mapped_residue_count"] == aggregate["measured_residue_rows"] == 6
    assert anchor["mapped_residue_count"] == anchor["measured_residue_rows"] == 2
    assert aggregate["unique_uniprot_positions"] == anchor["unique_uniprot_positions"] == 2
    assert aggregate["min_heavy_atom_distance_A"] == pytest.approx(2.0)
    assert anchor["min_heavy_atom_distance_A"] == pytest.approx(2.0)
    assert anchor["design_atom_pair_counts"]["min_distance_A"] == pytest.approx(2.0)
    assert aggregate != anchor


def test_aggregate_measures_a_neighbour_the_anchor_scope_does_not(tmp_path):
    # Anchor protomer A is 30 A away, while neighbour protomer D reaches position 101.
    measurement = _measured(tmp_path, _trimer_rows(30.0))
    protomer = measurement["protomer_measurement"]
    aggregate = protomer["aggregate_across_protomers"]
    anchor = protomer["anchor_prototmer_only"]

    assert anchor["contacts"]["design_positions_to_target_lt_4.5A"] == []
    assert aggregate["contacts"]["design_positions_to_target_lt_4.5A"] == [101]
    assert anchor["declared_sets"]["epitope_uniprot_residues"]["contacts_lt_4.5A"] == []
    assert aggregate["declared_sets"]["epitope_uniprot_residues"]["contacts_lt_4.5A"] == [101]
    assert aggregate["min_heavy_atom_distance_A"] == pytest.approx(2.0)
    assert anchor["min_heavy_atom_distance_A"] == pytest.approx(30.0)


def test_declared_patch_reports_the_anchor_not_the_collapsed_protomer(tmp_path):
    rows = _trimer_rows(2.0)
    measurement = _measured(tmp_path, rows)
    protomer = measurement["protomer_measurement"]

    # The frozen v1 field keeps its collapse: the last mapped protomer D is far, so
    # the recorded declared-set contact set is empty even though the anchor patch is
    # contacted.  That empty set is exactly the recorded readout defect.
    frozen_declared = measurement["declared_sets"]["epitope_uniprot_residues"]
    assert frozen_declared["contacts_lt_4.5A"] == []
    assert frozen_declared["min_distance_A"] == pytest.approx(80.0)

    declared_patch = protomer["declared_patch"]
    assert declared_patch["readout_version"] == READOUT_VERSION
    assert declared_patch["frozen_declared_sets_scope"] == LEGACY_DECLARED_SCOPE
    assert declared_patch["anchor_prototmer"] == "A"
    assert declared_patch["anchor_target_chain"] == "T"

    anchor = declared_patch["scopes"]["anchor_prototmer_only"]
    assert anchor["scope"] == "anchor_prototmer_only"
    assert anchor["protomer"] == "A"
    assert anchor["contact_counts"]["epitope_uniprot_residues"] == {"lt": 2, "le": 2}
    assert anchor["declared_sets"]["epitope_uniprot_residues"]["contacts_lt_4.5A"] == [101, 102]
    assert anchor["declared_sets"]["epitope_uniprot_residues"]["min_distance_A"] == pytest.approx(2.0)

    # The prototype's own declared-patch readout records the same numbers per protomer.
    per_prototmer = declared_patch["scopes"]["per_prototmer"]
    assert per_prototmer["T/A"]["contact_counts"]["epitope_uniprot_residues"]["lt"] == 2
    assert per_prototmer["T/D"]["contact_counts"]["epitope_uniprot_residues"]["lt"] == 1
    assert per_prototmer["T/D"]["declared_sets"]["epitope_uniprot_residues"][
        "min_distance_A"] == pytest.approx(2.0)
    assert per_prototmer["T/E"]["declared_sets"]["epitope_uniprot_residues"][
        "min_distance_A"] == pytest.approx(80.0)

    # The aggregate keeps the any-prototmer scope and the anchor stays anchor-only.
    aggregate = declared_patch["scopes"]["aggregate_across_protomers"]
    assert aggregate["contact_counts"]["epitope_uniprot_residues"]["lt"] == 2
    assert aggregate["mapped_residue_count"] == 6
    assert anchor["mapped_residue_count"] == 2


def test_declared_patch_is_empty_when_the_anchor_patch_is_not_contacted(tmp_path):
    rows = _trimer_rows(30.0)
    measurement = _measured(tmp_path, rows)
    anchor = measurement["protomer_measurement"]["declared_patch"][
        "scopes"]["anchor_prototmer_only"]
    assert anchor["contact_counts"]["epitope_uniprot_residues"] == {"lt": 0, "le": 0}
    per_prototmer = measurement["protomer_measurement"]["declared_patch"]["scopes"]["per_prototmer"]
    # The neighbour protomer D still reaches position 101; the aggregate records it,
    # the anchor-only scope does not.
    assert per_prototmer["T/D"]["contact_counts"]["epitope_uniprot_residues"]["lt"] == 1
    aggregate = measurement["protomer_measurement"]["declared_patch"][
        "scopes"]["aggregate_across_protomers"]
    assert aggregate["contact_counts"]["epitope_uniprot_residues"]["lt"] == 1


def test_frozen_fields_and_verdict_stay_unchanged_by_the_readout(tmp_path):
    rows = _trimer_rows(2.0)
    measurement = _measured(tmp_path, rows)
    protomer = measurement["protomer_measurement"]

    # Frozen v1 values keep the last-prototmer collapse, and the readout says so.
    assert measurement["min_heavy_atom_distance_A"] == pytest.approx(80.0)
    assert measurement["contacts"]["design_positions_to_target_lt_4.5A"] == []
    assert protomer["readout_version"] == READOUT_VERSION
    assert "frozen v1 single-prototmer collapse" in protomer["readout_note"]

    policy = {"policy_id": "p", "reason": "readout test", "action": "hold",
              "epitope_ids": ["E1"], "declared_residues": [101, 102],
              "residue_namespace": "uniprot",
              "contact_definition": {"atoms": "heavy_atom", "distance_A": 4.5,
                                     "comparison": "lt"},
              "aggregation": "any_backbone_contacts"}
    admission = _admission_for([measurement], policy, 1)
    # The gate still consumes the frozen fields: the collapsed empty declared set
    # holds the branch, exactly as recorded, and the repaired readout reports the
    # anchor evidence next to that unchanged verdict.
    assert admission["status"] == "HOLD"
    assert admission["reason"] == "epitope_not_contacted"
    evidence = admission["protomer_evidence"]
    assert evidence["verdict_scope"] == "frozen_s2_epitope_contacts_v1_fields"
    assert evidence["aggregate_across_protomers"]["contacted_declared_residues"] == [101, 102]
    assert evidence["anchor_prototmer_only"]["contacted_declared_residues"] == [101, 102]
    assert evidence["per_backbone"][0]["anchor_prototmer"] == "A"
