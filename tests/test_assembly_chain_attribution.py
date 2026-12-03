"""Assembly back-check must attribute measured clashes to their auth chain.

The aggregate clash count stays the scientific quantity. These tests pin the added
attribution fields, including that a ligand-only collision is reported as
non-target and never silently folded into "the binder clashes with the target".
"""
import json

import gemmi
import numpy as np
import pytest
import yaml

from src.science.scoring.geometry import close_atoms
from src.science.scoring.geometry import assembly_backcheck


def structure(chains, path):
    s = gemmi.Structure()
    m = gemmi.Model("1")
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


def scenario(tmp_path, competing=()):
    target = [[i * 3.8, (i % 2) * 2.4, (i % 3) * 1.7] for i in range(6)]
    binder = [[i * 3.8, 20 + (i % 2) * 0.3, 0] for i in range(4)]
    # The ligand sits exactly where the placed binder sits: a pure ligand collision.
    ligand = [[i * 3.8, 20 + 0.1 * (i % 2), 0] for i in range(5)]
    structure([("A", "AAAAAA", target), ("B", "ACDE", binder)], tmp_path / "cofold.pdb")
    dossier = tmp_path / "1_target_dossier"
    dossier.mkdir()
    structure([("B", "AAAAAA", target), ("L", "GGGGG", ligand)], dossier / "assembly.pdb")
    gemmi.read_structure(str(dossier / "assembly.pdb")).make_mmcif_document().write_file(
        str(dossier / "target_assembly_view.cif"))
    # Only the target chain carries an observed UniProt map; the ligand does not.
    (dossier / "assembly_chain_map.tsv").write_text(
        "auth_chain\tauth_seq_id\tinsertion_code\tuniprot_id\tuniprot_position\tauth_asym_id\tobserved\n"
        + "".join(f"B\t{i + 1}\t\tTARGET\t{i + 10}\tB\tTrue\n" for i in range(6)))
    (dossier / "preparation_plan.json").write_text(json.dumps({
        "reference_chain": "B", "uniprot_id": "TARGET-1",
        "assembly": {"anchor_auth_chain": "B", "glycan_coverage": "unknown",
                     "competing_partner_auth_chains": list(competing)}}))
    (dossier / "epitopes.yaml").write_text(yaml.safe_dump({"epitopes": [
        {"epitope_id": "E1", "tool_chain": "A", "uniprot_residues": [10, 12, 14]}]}))
    (tmp_path / "manifest.json").write_text(json.dumps({"effective_scientific_configs": {
        "configs/scoring_funnel.yaml": {"content": {"metrics": {
            "ipsae_target_aggregation": "best_pair_min", "ipsae_pae_cutoff_A": 10,
            "clash_heavy_atom_distance_A": 1.5, "max_alignment_rmsd_A_for_clash_rejection": 2,
            "glycan_coverage_default": "unknown"}}}}}))
    prediction = {"structure_path": "cofold.pdb", "input_chains": [
        {"id": "A", "role": "target", "source_chain": "A", "sequence": "AAAAAA", "residue_positions": list(range(10, 16))},
        {"id": "B", "role": "binder", "sequence": "ACDE"}]}
    epitope = yaml.safe_load((dossier / "epitopes.yaml").read_text())["epitopes"][0]
    policy = {"clash_heavy_atom_distance_A": 1.5, "max_alignment_rmsd_A_for_clash_rejection": 2,
              "glycan_coverage_default": "unknown"}
    return prediction, epitope, policy


def test_ligand_collision_is_attributed_away_from_the_target_chain(tmp_path):
    prediction, epitope, policy = scenario(tmp_path)
    result = assembly_backcheck(tmp_path, prediction, epitope, policy, tmp_path / "out")
    by_chain = result["clash_atom_pairs_by_auth_chain"]
    assert result["assembly_check_status"] == "FAIL"
    assert by_chain["B"] == 0 and by_chain["L"] > 0
    assert result["assembly_clash_count"] == by_chain["B"] + by_chain["L"]
    assert result["target_auth_chains"] == ["B"]
    assert result["non_target_auth_chains"] == ["L"]
    assert result["target_chain_clash_atom_pairs"] == 0
    assert result["non_target_chain_clash_atom_pairs"] == by_chain["L"]
    assert result["min_distance_A_by_auth_chain"]["L"] < 1.5
    assert result["min_distance_A_by_auth_chain"]["B"] > 1.5
    assert result["clash_cutoff_A"] == 1.5


def test_competing_partner_is_kept_out_of_the_unchanged_aggregate(tmp_path):
    prediction, epitope, policy = scenario(tmp_path, competing=("L",))
    result = assembly_backcheck(tmp_path, prediction, epitope, policy, tmp_path / "out")
    # The ligand is still measured, but competition and assembly stay separate.
    assert result["clash_atom_pairs_by_auth_chain"]["L"] > 0
    assert result["assembly_clash_count"] == 0
    assert result["assembly_check_status"] == "PASS"
    assert result["target_chain_clash_atom_pairs"] == 0
    assert result["non_target_chain_clash_atom_pairs"] == 0
    assert result["competing_partner_geometry"]["atom_pairs_below_cutoff"] > 0


def test_unusable_alignment_reports_no_attribution_counts(tmp_path):
    prediction, epitope, policy = scenario(tmp_path)
    policy = {**policy, "max_alignment_rmsd_A_for_clash_rejection": -1}
    result = assembly_backcheck(tmp_path, prediction, epitope, policy, tmp_path / "out")
    assert result["assembly_check_status"] == "NOT_EVALUATED"
    assert result["assembly_clash_count"] is None
    assert result["target_chain_clash_atom_pairs"] is None
    assert result["non_target_chain_clash_atom_pairs"] is None
    # Raw per-chain measurements remain available for inspection.
    assert result["clash_atom_pairs_by_auth_chain"]["L"] > 0
    assert close_atoms(np.zeros((0, 3)), [], 1.5)["atom_pairs_below_cutoff"] is None
