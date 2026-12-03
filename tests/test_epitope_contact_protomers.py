"""Focused regression tests for protomer-aware S2 epitope-contact measurement.

The recorded defect: S2 measured a homomeric design view that merges several
symmetry-equivalent protomers into one PDB chain, but grouped target atoms by
UniProt position alone.  Later protomer rows therefore overwrote earlier ones and
contacts made on the anchor protomer became invisible.  Contract
``s2_epitope_contacts_v2`` keeps the frozen v1 fields byte-identically and adds a
``protomer_measurement`` block with each protomer, the aggregate across protomers
and the anchor-prototmer-only result.  The admission verdict is unchanged.
"""
import pytest

from src.science.target.epitope_contacts import (
    LEGACY_MEASUREMENT_VERSION,
    MEASUREMENT_VERSION,
    _admission_for,
    measure_backbone,
)


def _write_pdb(path, atoms):
    lines = []
    for serial, (chain, resseq, resname, x) in enumerate(atoms, 1):
        lines.append(
            f"ATOM  {serial:5d}  CA  {resname} {chain}{resseq:4d}    "
            f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           C")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines + ["END", ""]))


def _record(mpnn_pdb, target_rows, *, design_positions=(1,), binder_positions=1):
    chain_map = [{"chain": "B", "author_residue": position, "insertion_code": "",
                  "mpnn_position": position, "amino_acid": "A"}
                 for position in range(1, binder_positions + 1)]
    for index, row in enumerate(target_rows, 1):
        entry = {"chain": "T", "author_residue": index, "insertion_code": "",
                 "mpnn_position": index, "amino_acid": "A",
                 "target_uniprot_position": row["uniprot"]}
        if "tool" in row:
            entry["target_tool_chain"] = row["tool"]
        chain_map.append(entry)
    return {
        "display_id": "homomer-b01",
        "parent_backbone_id": "homomer-parent",
        "branch_id": "E1-v1",
        "epitope_id": "E1",
        "strategy_version": 1,
        "binder_chain": "B",
        "design_positions": list(design_positions),
        "mpnn_pdb": str(mpnn_pdb),
        "source_pdb": str(mpnn_pdb),
        "execution": str(mpnn_pdb),
        "chain_map": chain_map,
    }


def _structure(path, target_rows, binder_x=0.0):
    atoms = [("B", 1, "ALA", binder_x)]
    atoms += [("T", index, "ALA", row["x"]) for index, row in enumerate(target_rows, 1)]
    _write_pdb(path, atoms)
    return path


def _epitope(declared=(101, 102, 103), tool_chain="A"):
    epitope = {"epitope_id": "E1", "uniprot_residues": list(declared),
               "hotspots_uniprot": [101]}
    if tool_chain is not None:
        epitope["tool_chain"] = tool_chain
    return epitope


def _policy(declared=(101,), action="hold", comparison="lt"):
    return {
        "policy_id": "p", "reason": "prospective test policy", "action": action,
        "epitope_ids": ["E1"], "declared_residues": list(declared), "residue_namespace": "uniprot",
        "contact_definition": {"atoms": "heavy_atom", "distance_A": 4.5, "comparison": comparison},
        "aggregation": "any_backbone_contacts",
    }


def test_homomer_keeps_anchor_and_neighbour_protomers_separate(tmp_path):
    rows = [
        {"tool": "A", "uniprot": 101, "x": 2.0},
        {"tool": "D", "uniprot": 101, "x": 30.0},
        {"tool": "A", "uniprot": 102, "x": 40.0},
        {"tool": "D", "uniprot": 102, "x": 41.0},
        {"tool": "E", "uniprot": 103, "x": 45.0},
    ]
    path = _structure(tmp_path / "homomer.pdb", rows)
    measurement = measure_backbone(path, _record(path, rows), _epitope())
    protomer = measurement["protomer_measurement"]

    assert measurement["measurement_version"] == MEASUREMENT_VERSION
    # The existing frozen v1 fields keep their recorded collapse (last protomer wins).
    assert measurement["contacts"]["design_positions_to_target_lt_4.5A"] == []
    assert measurement["min_heavy_atom_distance_A"] == pytest.approx(30.0)

    # The additive protomer-aware scope measures every protomer carrying a position.
    aggregate = protomer["aggregate_across_protomers"]
    assert aggregate["contacts"]["design_positions_to_target_lt_4.5A"] == [101]
    assert aggregate["min_heavy_atom_distance_A"] == pytest.approx(2.0)
    protomers = protomer["per_target_chain"]["T"]["protomers"]
    assert sorted(protomers) == ["A", "D", "E"]
    assert protomers["A"]["contacts_from_design_positions_lt_4.5A"] == [101]
    assert protomers["D"]["contacts_from_design_positions_lt_4.5A"] == []
    assert protomers["D"]["residue_min_distance_A"]["101"] == pytest.approx(30.0)
    assert protomers["E"]["contacts_from_design_positions_lt_4.5A"] == []

    anchor = protomer["anchor_prototmer_only"]
    assert protomer["anchor_resolution"]["anchor_prototmer"] == "A"
    assert anchor["contacts"]["design_positions_to_target_lt_4.5A"] == [101]
    assert anchor["min_heavy_atom_distance_A"] == pytest.approx(2.0)

    # The gate still consumes the frozen fields, so its verdict is unchanged; the
    # protomer-aware evidence is reported NEXT TO it for scientific-contract review.
    admission = _admission_for([measurement], _policy([101]), 1)
    assert admission["status"] == "HOLD"
    evidence = admission["protomer_evidence"]
    assert evidence["verdict_scope"] == "frozen_s2_epitope_contacts_v1_fields"
    assert evidence["aggregate_across_protomers"]["contacted_declared_residues"] == [101]
    assert evidence["anchor_prototmer_only"]["contacted_declared_residues"] == [101]


def test_neighbour_only_contact_is_reported_but_anchor_scope_is_empty(tmp_path):
    rows = [
        {"tool": "A", "uniprot": 101, "x": 30.0},
        {"tool": "D", "uniprot": 101, "x": 2.0},
    ]
    path = _structure(tmp_path / "neighbour.pdb", rows)
    measurement = measure_backbone(path, _record(path, rows), _epitope(declared=(101,)))
    anchor = measurement["protomer_measurement"]["anchor_prototmer_only"]
    assert anchor["contacts"]["design_positions_to_target_lt_4.5A"] == []
    assert anchor["declared_sets"]["epitope_uniprot_residues"]["contacts_lt_4.5A"] == []
    assert measurement["protomer_measurement"]["aggregate_across_protomers"][
        "contacts"]["design_positions_to_target_lt_4.5A"] == [101]

    admission = _admission_for([measurement], _policy([101]), 1)
    assert admission["protomer_evidence"]["aggregate_across_protomers"][
        "contacted_declared_residues"] == [101]
    assert admission["protomer_evidence"]["anchor_prototmer_only"][
        "contacted_declared_residues"] == []
    assert admission["protomer_evidence"]["per_backbone"][0]["anchor_prototmer"] == "A"


def test_single_protomer_target_is_identical_under_both_groupings(tmp_path):
    rows = [
        {"tool": "A", "uniprot": 101, "x": 2.0},
        {"tool": "A", "uniprot": 102, "x": 3.0},
        {"tool": "A", "uniprot": 103, "x": 40.0},
    ]
    path = _structure(tmp_path / "single.pdb", rows)
    measurement = measure_backbone(path, _record(path, rows), _epitope())
    aggregate = measurement["protomer_measurement"]["aggregate_across_protomers"]
    anchor = measurement["protomer_measurement"]["anchor_prototmer_only"]
    assert measurement["contacts"]["design_positions_to_target_lt_4.5A"] == [101, 102]
    for scope in (aggregate, anchor):
        for field in ("design_positions_to_target_lt_4.5A", "design_positions_to_target_le_4.5A",
                      "all_binder_to_target_lt_4.5A", "all_binder_to_target_le_4.5A"):
            assert scope["contacts"][field] == measurement["contacts"][field]
        assert scope["target_residue_min_distance_A"] == measurement["target_residue_min_distance_A"]
        assert scope["declared_sets"] == measurement["declared_sets"]
        assert scope["min_heavy_atom_distance_A"] == measurement["min_heavy_atom_distance_A"]
    chain = measurement["protomer_measurement"]["per_target_chain"]["T"]
    assert chain["protomer_identity_basis"] == "recorded_target_tool_chain"
    assert list(chain["protomers"]) == ["A"]


def test_missing_protomer_identity_never_overwrites_a_repeated_position(tmp_path):
    rows = [
        {"uniprot": 101, "x": 2.0},
        {"uniprot": 101, "x": 30.0},
    ]
    path = _structure(tmp_path / "unidentified.pdb", rows)
    measurement = measure_backbone(path, _record(path, rows), _epitope(declared=(101,)))
    chain = measurement["protomer_measurement"]["per_target_chain"]["T"]
    assert chain["protomer_identity_basis"] == "row_order_fallback"
    assert "protomer_identity_note" in chain
    assert len(chain["protomers"]) == 2
    # Both atoms of position 101 are measured additively instead of only the last row.
    aggregate = measurement["protomer_measurement"]["aggregate_across_protomers"]
    assert aggregate["min_heavy_atom_distance_A"] == pytest.approx(2.0)
    assert aggregate["contacts"]["design_positions_to_target_lt_4.5A"] == [101]
    # The frozen field keeps the recorded v1 collapse (last row).
    assert measurement["min_heavy_atom_distance_A"] == pytest.approx(30.0)
    assert measurement["protomer_measurement"]["anchor_prototmer_only"] is None
    resolution = measurement["protomer_measurement"]["anchor_resolution"]
    assert resolution["anchor_prototmer"] is None and resolution["reason"]


def test_anchor_is_named_from_the_frozen_epitope_without_guessing(tmp_path):
    rows = [
        {"tool": "A", "uniprot": 101, "x": 2.0},
        {"tool": "D", "uniprot": 101, "x": 30.0},
    ]
    path = _structure(tmp_path / "no_anchor.pdb", rows)
    measurement = measure_backbone(path, _record(path, rows), _epitope(tool_chain=None))
    resolution = measurement["protomer_measurement"]["anchor_resolution"]
    assert resolution["anchor_prototmer"] is None
    assert "no tool_chain" in resolution["reason"]
    assert measurement["protomer_measurement"]["anchor_prototmer_only"] is None
    # The aggregate measurement is still complete and correctly protomer-aware.
    assert measurement["protomer_measurement"]["aggregate_across_protomers"][
        "contacts"]["design_positions_to_target_lt_4.5A"] == [101]


def test_homomer_boundary_keeps_strict_and_inclusive_conventions(tmp_path):
    rows = [
        {"tool": "A", "uniprot": 101, "x": 4.5},
        {"tool": "D", "uniprot": 101, "x": 30.0},
    ]
    path = _structure(tmp_path / "boundary.pdb", rows)
    measurement = measure_backbone(path, _record(path, rows), _epitope(declared=(101,)))
    aggregate = measurement["protomer_measurement"]["aggregate_across_protomers"]
    assert aggregate["contacts"]["design_positions_to_target_lt_4.5A"] == []
    assert aggregate["contacts"]["design_positions_to_target_le_4.5A"] == [101]
    assert measurement["protomer_measurement"]["distance_A"] == 4.5
    assert measurement["measurement_version"] != LEGACY_MEASUREMENT_VERSION
