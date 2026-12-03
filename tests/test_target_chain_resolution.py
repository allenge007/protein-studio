"""S6 scoring must identify prediction target chains through the documented chain map.

The recorded defect: S6 selected the target chain by ``source_chain == epitope.tool_chain``.
A full-construct prediction records the campaign input (author) chain in ``source_chain``
while the same target is the S1 tool chain ``A``, so the lookup raised ``StopIteration`` for
GLP1R and, worse, would have compared the binder with itself for any target whose author and
tool chain ids coincide only by accident. These tests pin the documented resolution, the
explicit audit record, and the fail-closed behaviour on an unusable mapping.
"""
import json

import gemmi
import numpy as np
import pytest
import yaml

from src.science.scoring.geometry import assembly_backcheck
from src.science.scoring.metrics import design_dockq, resolve_target_chains

CHAIN_MAP_HEADER = ("auth_chain\tauth_seq_id\tinsertion_code\tlabel_seq_id\tuniprot_id\tuniprot_position\t"
                    "amino_acid\tpdb_residue_name\tauth_asym_id\tlabel_asym_id\tobserved\t"
                    "observed_amino_acid\tsequence_matches_uniprot\tconstruct_position\ttool_chain\t"
                    "tool_residue\tsource_pdb\n")
# Not collinear: a rigid fit needs three non-collinear C-alpha atoms, as in the real
# assembly view where the observable epitope spans a bent chain segment.
TARGET = [[i * 3.8, (i % 2) * 2.4, (i % 3) * 1.7] for i in range(6)]
BINDER = [[i * 3.8, 4 + (i % 2) * 0.3, 0] for i in range(4)]
POLICY = {"clash_heavy_atom_distance_A": 1.5, "max_alignment_rmsd_A_for_clash_rejection": 2,
          "glycan_coverage_default": "unknown", "ipsae_target_aggregation": "best_pair_min",
          "ipsae_pae_cutoff_A": 10}


def structure(chains, path):
    s, m = gemmi.Structure(), gemmi.Model("1")
    for name, sequence, points in chains:
        chain = gemmi.Chain(name)
        for i, (aa, point) in enumerate(zip(sequence, points), 1):
            r = gemmi.Residue()
            r.name = gemmi.expand_one_letter(aa, gemmi.ResidueKind.AA)
            r.seqid = gemmi.SeqId(i, " ")
            r.het_flag = "A"
            for atom_name, offset in [("N", [-1, 0, 0]), ("CA", [0, 0, 0]), ("C", [1, 0, 0]), ("O", [1, 1, 0])]:
                a = gemmi.Atom()
                a.name, a.element = atom_name, gemmi.Element(atom_name[0])
                a.pos = gemmi.Position(*(np.asarray(point) + offset))
                r.add_atom(a)
            chain.add_residue(r)
        m.add_chain(chain)
    s.add_model(m)
    s.write_pdb(str(path))


def write_chain_map(dossier, rows):
    """rows: (tool_chain, auth_chain, uniprot_positions) -- the S1 dossier mapping."""
    dossier.mkdir(parents=True, exist_ok=True)
    lines = [CHAIN_MAP_HEADER]
    for tool, auth, positions in rows:
        for index, position in enumerate(positions, 1):
            lines.append(f"{auth}\t{position}\t\t{index}\tTARGET\t{position}\tA\tALA\t{auth}\t{tool}\tTrue\tA\tTrue"
                         f"\t{index}\t{tool}\t{position}\ttarget.pdb\n")
    (dossier / "chain_map.tsv").write_text("".join(lines))


def backbone(mpnn_chain="X", positions=(10, 12, 14)):
    return {"mpnn_pdb": "backbone.pdb", "binder_chain": "Y",
            "chain_map": [{"target_tool_chain": "A", "target_uniprot_position": position,
                           "chain": mpnn_chain, "mpnn_position": index + 1}
                          for index, position in enumerate(positions)]}


def prediction(tmp_path, *, source_chain="R", positions=None, residues=6, dossier=None):
    positions = list(range(10, 16)) if positions is None else positions
    structure([("X", "AAA", TARGET[::2]), ("Y", "GGGG", BINDER)], tmp_path / "backbone.pdb")
    structure([("A", "AAAAAA"[:residues], TARGET[:residues]), ("B", "ACDE", BINDER)], tmp_path / "prediction.pdb")
    record = {"structure_path": "prediction.pdb", "input_chains": [
        {"id": "A", "role": "target", "source_chain": source_chain, "sequence": "AAAAAA"[:residues],
         "residue_positions": positions},
        {"id": "B", "role": "binder", "sequence": "ACDE"}]}
    if dossier is not None:
        # Only the observed residues are documented, as in the real S1 chain map.
        write_chain_map(dossier, [("A", "R", [10, 12, 14])])
    return record


def test_full_construct_author_chain_resolves_to_the_documented_tool_chain(tmp_path):
    pytest.importorskip("DockQ")
    duty = tmp_path / "1_target_dossier"
    record = prediction(tmp_path, source_chain="R", dossier=duty)
    result = design_dockq(record, backbone(), "ACDE", tmp_path, tmp_path / "dockq", dossier=duty)
    resolution = result["target_chain_resolution"]
    assert [(item["prediction_chain"], item["auth_chain"], item["tool_chain"], item["basis"]) for item in resolution] == [
        ("A", "R", "A", "auth_chain_map")]
    assert resolution[0]["matched_positions"] == [10, 12, 14]
    assert resolution[0]["unmatched_positions"] == [11, 13, 15]
    # The documented tool chain, not the recorded author chain, is what got mapped.
    assert result["sc_dockq_status"] == "EVALUATED"
    assert result["sc_dockq"] == pytest.approx(1)
    assert result["sc_dockq_coverage"]["matched_target_residues"] == 3
    assert {entry["prediction_chain"] for entry in result["sc_dockq_residue_map"]} == {"A", "B"}


def test_assembly_backcheck_aligns_the_epitope_through_the_author_chain_map(tmp_path):
    duty = tmp_path / "1_target_dossier"
    record = prediction(tmp_path, source_chain="R", dossier=duty)
    structure([("B", "AAAAAA", TARGET), ("L", "GGGGG", [[0, 40, 0]] * 5)], duty / "assembly.pdb")
    gemmi.read_structure(str(duty / "assembly.pdb")).make_mmcif_document().write_file(
        str(duty / "target_assembly_view.cif"))
    (duty / "assembly_chain_map.tsv").write_text(
        "auth_chain\tauth_seq_id\tinsertion_code\tuniprot_id\tuniprot_position\tauth_asym_id\tobserved\n"
        + "".join(f"B\t{i + 1}\t\tTARGET\t{i + 10}\tB\tTrue\n" for i in range(6)))
    (duty / "preparation_plan.json").write_text(json.dumps({
        "reference_chain": "B", "uniprot_id": "TARGET-1",
        "assembly": {"anchor_auth_chain": "B", "glycan_coverage": "unknown", "competing_partner_auth_chains": []}}))
    (duty / "epitopes.yaml").write_text(yaml.safe_dump({"epitopes": [
        {"epitope_id": "E1", "tool_chain": "A", "uniprot_residues": [10, 12, 14]}]}))
    (tmp_path / "manifest.json").write_text(json.dumps({"effective_scientific_configs": {
        "configs/scoring_funnel.yaml": {"content": {"metrics": POLICY}}}}))
    epitope = yaml.safe_load((duty / "epitopes.yaml").read_text())["epitopes"][0]
    result = assembly_backcheck(tmp_path, record, epitope, POLICY, tmp_path / "assembly", dossier=duty)
    assert result["alignment_primary_chain"] == "A"
    assert result["alignment_positions"] == [10, 12, 14]
    assert result["assembly_target_chain_resolution"]["tool_chain"] == "A"
    assert result["assembly_target_chain_resolution"]["basis"] == "auth_chain_map"
    # A measured status, not NOT_EVALUATED: the epitope interface is now actually aligned.
    assert result["assembly_check_status"] in {"PASS", "FAIL"}
    assert result["alignment_rmsd_A"] == pytest.approx(0)


def test_documented_name_without_position_overlap_fails_closed(tmp_path):
    pytest.importorskip("DockQ")
    duty = tmp_path / "1_target_dossier"
    record = prediction(tmp_path, source_chain="R", positions=list(range(200, 206)), dossier=duty)
    with pytest.raises(ValueError, match="do not overlap that documented mapping"):
        design_dockq(record, backbone(), "ACDE", tmp_path, tmp_path / "dockq", dossier=duty)


def test_target_chain_without_documented_identity_fails_closed(tmp_path):
    pytest.importorskip("DockQ")
    record = prediction(tmp_path, source_chain="Q", positions=list(range(200, 206)))
    with pytest.raises(ValueError, match="resolves to reference tool chain"):
        design_dockq(record, backbone(), "ACDE", tmp_path, tmp_path / "dockq")


def test_declared_positions_must_match_the_predicted_structure(tmp_path):
    record = prediction(tmp_path, residues=5)
    with pytest.raises(ValueError, match="declares 6 mapped positions but the predicted structure has 5"):
        resolve_target_chains(record, structure=gemmi.read_structure(str(tmp_path / "prediction.pdb")))


def test_undocumented_duplicate_protomer_stays_unresolved_and_keeps_every_reference_key(tmp_path):
    pytest.importorskip("DockQ")
    duty = tmp_path / "1_target_dossier"
    write_chain_map(duty, [("A", "A", [10, 11, 12, 13, 14, 15]), ("C", "C", [10, 11, 12, 13, 14, 15])])
    structure([("X", "AAA", TARGET[::2]), ("Z", "AAA", TARGET[::2]), ("Y", "GGGG", BINDER)],
              tmp_path / "backbone.pdb")
    structure([("A", "AAAAAA", TARGET), ("B", "AAAAAA", TARGET), ("C", "AAAAAA", TARGET), ("D", "ACDE", BINDER)],
              tmp_path / "prediction.pdb")
    reference = {"mpnn_pdb": "backbone.pdb", "binder_chain": "Y", "chain_map": [
        {"target_tool_chain": tool, "target_uniprot_position": position, "chain": chain, "mpnn_position": index + 1}
        for tool, chain in (("A", "X"), ("C", "Z"))
        for index, position in enumerate((10, 12, 14))]}
    record = {"structure_path": "prediction.pdb", "input_chains": [
        {"id": "A", "role": "target", "source_chain": "A", "sequence": "AAAAAA", "residue_positions": list(range(10, 16))},
        {"id": "B", "role": "target", "source_chain": "B", "sequence": "AAAAAA", "residue_positions": list(range(10, 16))},
        {"id": "C", "role": "target", "source_chain": "C", "sequence": "AAAAAA", "residue_positions": list(range(10, 16))},
        {"id": "D", "role": "binder", "sequence": "ACDE"}]}
    result = design_dockq(record, reference, "ACDE", tmp_path, tmp_path / "dockq", dossier=duty)
    resolution = {item["prediction_chain"]: item for item in result["target_chain_resolution"]}
    assert (resolution["A"]["tool_chain"], resolution["C"]["tool_chain"]) == ("A", "C")
    assert resolution["B"]["tool_chain"] is None
    assert resolution["B"]["basis"] == "no_documented_mapping"
    # Both reference tool chains are still covered, so no reference residue is dropped.
    assert result["sc_dockq_status"] == "EVALUATED"
    assert result["sc_dockq_coverage"]["reference_target_residues"] == 6
    assert result["sc_dockq_coverage"]["matched_target_residues"] == 6
    assert "B" not in {entry["prediction_chain"] for entry in result["sc_dockq_residue_map"]}
