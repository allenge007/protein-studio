"""Observed-but-unlisted sugars must be visible by identity without changing the gate.

The frozen status-bearing set is `assembly.glycan_residues`; a pyranose/ketose residue
that the preparation plan does not declare is still measured, and this test pins that
the new `observed_sugar_residues` / `glycan_provenance` record reports its identity,
per-residue geometry and preparation provenance while
`glycan_check_status`/`glycan_min_dist_A`/`glycan_atom_count` keep the frozen meaning.
A residue name alone never becomes a biological glycan classification and the
annotation is not a rejection rule.
"""
import json

import gemmi
import numpy as np
import yaml

from src.science.scoring.geometry import assembly_backcheck, close_atoms


def structure(chains, path, sugars=()):
    """Amino-acid chains plus HETATM sugar chains, written as mmCIF or PDB."""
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
    for name, residues in sugars:
        chain = gemmi.Chain(name)
        for seqid, residue_name, point in residues:
            r = gemmi.Residue()
            r.name = residue_name
            r.seqid = gemmi.SeqId(seqid, " ")
            r.het_flag = "H"
            for atom_name, offset in [("C1", [0, 0, 0]), ("C2", [1.4, 0, 0]), ("O1", [0, 1.4, 0])]:
                a = gemmi.Atom()
                a.name, a.element = atom_name, gemmi.Element(atom_name[0])
                a.pos = gemmi.Position(*(np.asarray(point) + offset))
                r.add_atom(a)
            chain.add_residue(r)
        m.add_chain(chain)
    s.add_model(m)
    if str(path).endswith(".cif"):
        s.make_mmcif_document().write_file(str(path))
    else:
        s.write_pdb(str(path))


TARGET = [[i * 3.8, (i % 2) * 2.4, (i % 3) * 1.7] for i in range(6)]
BINDER = [[i * 3.8, 20 + (i % 2) * 0.3, 0.0] for i in range(4)]
FAR = [0.0, 60.0, 0.0]


def scenario(tmp_path, plan_sugars, view_sugars, *, coverage="partial", evidence=True,
             epitope_positions=(10, 12, 14)):
    """A placed binder whose clash geometry against the assembly view is known exactly."""
    structure([("T", "AAAAAA", TARGET), ("B", "ACDE", BINDER)], tmp_path / "cofold.pdb")
    dossier = tmp_path / "1_target_dossier"
    dossier.mkdir()
    structure([("A", "AAAAAA", TARGET)], dossier / "assembly.pdb", sugars=view_sugars)
    gemmi.read_structure(str(dossier / "assembly.pdb")).make_mmcif_document().write_file(
        str(dossier / "target_assembly_view.cif"))
    (dossier / "chain_map.tsv").write_text(
        "tool_chain\tauth_chain\tauth_seq_id\tinsertion_code\tuniprot_position\tobserved\n"
        + "".join(f"T\tA\t{i + 1}\t\t{i + 10}\tTrue\n" for i in range(6)))
    (dossier / "assembly_chain_map.tsv").write_text(
        "auth_asym_id\tauth_seq_id\tinsertion_code\tuniprot_position\tobserved\n"
        + "".join(f"A\t{i + 1}\t\t{i + 10}\tTrue\n" for i in range(6)))
    (dossier / "preparation_plan.json").write_text(json.dumps({
        "reference_chain": "A", "uniprot_id": "TARGET-1",
        "assembly": {"anchor_auth_chain": "A", "glycan_coverage": coverage,
                     "glycan_coverage_evidence": "dossier glycosylation statement" if evidence else None,
                     "glycan_residues": plan_sugars, "competing_partner_auth_chains": []}}))
    (dossier / "epitopes.yaml").write_text(yaml.safe_dump({"epitopes": [
        {"epitope_id": "E1", "tool_chain": "T", "uniprot_residues": list(epitope_positions)}]}))
    prediction = {"structure_path": "cofold.pdb", "input_chains": [
        {"id": "T", "role": "target", "source_chain": "T", "sequence": "AAAAAA",
         "residue_positions": list(range(10, 16))},
        {"id": "B", "role": "binder", "sequence": "ACDE"}]}
    epitope = yaml.safe_load((dossier / "epitopes.yaml").read_text())["epitopes"][0]
    policy = {"clash_heavy_atom_distance_A": 1.5, "max_alignment_rmsd_A_for_clash_rejection": 2,
              "glycan_coverage_default": "unknown"}
    return prediction, epitope, policy, dossier


def plan_sugar(chain, seqid, icode="", attached=None, site=None):
    return {"auth_chain": chain, "auth_seq_id": seqid, "insertion_code": icode,
            "residue_name": "NAG", "attached_to_auth": attached, "uniprot_site": site}


def test_declared_and_unlisted_sugars_are_separated_with_individual_geometry(tmp_path):
    plan = [plan_sugar("C", 1, attached="ASN A 3", site=65)]
    view = [("C", [(1, "NAG", [3.8, 20.0, 0.0])]),                 # declared, clashes with the binder
            ("D", [(1, "NAG", [3.8, 20.0, 0.0]), (2, "NAG", FAR)])]  # undeclared, one clash and one far
    prediction, epitope, policy, dossier = scenario(tmp_path, plan, view)
    result = assembly_backcheck(tmp_path, prediction, epitope, policy, tmp_path / "out")

    # Frozen status-bearing semantics: unchanged by the annotation.
    assert result["glycan_check_status"] == "FAIL"
    assert result["glycan_atom_count"] == 3
    assert result["unidentified_sugar_atom_count"] == 6
    assert result["glycan_min_dist_A"] == result["observed_glycan_geometry"]["min_distance_A"]

    rows = result["observed_sugar_residues"]
    assert [(row["auth_chain"], row["auth_seq_id"], row["residue_name"]) for row in rows] == [
        ("C", 1, "NAG"), ("D", 1, "NAG"), ("D", 2, "NAG")]
    assert [row["declared_in_preparation_plan"] for row in rows] == [True, False, False]
    assert [row["classification_source"] for row in rows] == [
        "preparation_plan.assembly.glycan_residues", None, None]
    assert all(row["component_class"] == "pyranose" for row in rows)
    assert [row["heavy_atom_count"] for row in rows] == [3, 3, 3]
    assert rows[0]["clash_atom_pairs_below_cutoff"] > 0 and rows[0]["min_distance_A"] < 1.5
    assert rows[1]["clash_atom_pairs_below_cutoff"] > 0 and rows[1]["min_distance_A"] < 1.5
    assert rows[2]["clash_atom_pairs_below_cutoff"] == 0 and rows[2]["min_distance_A"] > 1.5

    # The per-residue values are an independent decomposition of the recorded aggregate
    # geometry: the raw predicted binder is re-placed with the recorded transform and
    # every observed sugar residue is measured on its own.
    actual = gemmi.read_structure(str(tmp_path / "cofold.pdb"))
    rotation = np.array(result["alignment_rotation"])
    shift = np.array(result["alignment_translation"])
    placed = np.array([np.array([a.pos.x, a.pos.y, a.pos.z]) @ rotation + shift
                       for r in actual[0]["B"] for a in r if a.element.name not in {"H", "D"}])
    view_structure = gemmi.read_structure(str(dossier / "target_assembly_view.cif"))
    expected = {}
    for chain in view_structure[0]:
        for residue in chain:
            if gemmi.find_tabulated_residue(residue.name).kind not in {
                    gemmi.ResidueKind.PYR, gemmi.ResidueKind.KET}:
                continue
            atoms = [np.array([a.pos.x, a.pos.y, a.pos.z]) for a in residue
                     if a.element.name not in {"H", "D"}]
            expected[(chain.name, residue.seqid.num)] = close_atoms(placed, atoms, 1.5)
    for row in rows:
        geometry = expected[(row["auth_chain"], row["auth_seq_id"])]
        assert row["clash_atom_pairs_below_cutoff"] == geometry["atom_pairs_below_cutoff"]
        assert row["binder_atoms_below_cutoff"] == geometry["binder_atoms_below_cutoff"]
        assert row["min_distance_A"] == geometry["min_distance_A"]
    assert sum(expected[("C", 1)]["atom_pairs_below_cutoff"] for _ in [0]) == \
        result["observed_glycan_geometry"]["atom_pairs_below_cutoff"]
    assert sum(expected[(chain, seqid)]["atom_pairs_below_cutoff"] for chain, seqid in
               [("D", 1), ("D", 2)]) == result["unidentified_sugar_geometry"]["atom_pairs_below_cutoff"]

    provenance = result["glycan_provenance"]
    assert provenance["declared_residues"] == [
        {"auth_chain": "C", "auth_seq_id": 1, "insertion_code": "", "residue_name": "NAG",
         "attached_to_auth": "ASN A 3", "uniprot_site": 65}]
    assert provenance["declared_residues_not_observed"] == []
    assert provenance["observed_residues_not_declared"] == [
        {"auth_chain": "D", "auth_seq_id": 1, "insertion_code": "", "residue_name": "NAG", "heavy_atom_count": 3},
        {"auth_chain": "D", "auth_seq_id": 2, "insertion_code": "", "residue_name": "NAG", "heavy_atom_count": 3}]
    assert provenance["status_bearing_source"] == "preparation_plan.assembly.glycan_residues"
    assert provenance["status_bearing_atom_count"] == 3 and provenance["unlisted_observed_atom_count"] == 6
    assert provenance["coverage"] == "partial" and provenance["coverage_evidence_present"] is True
    assert provenance["unlisted_sugars_status_bearing"] is False


def test_unlisted_clash_is_recorded_but_cannot_change_the_frozen_gate(tmp_path):
    view = [("C", [(1, "NAG", [3.8, 20.0, 0.0])])]
    prediction, epitope, policy, _ = scenario(tmp_path, [], view, coverage="partial", evidence=False)
    result = assembly_backcheck(tmp_path, prediction, epitope, policy, tmp_path / "out")

    # No declaration means no status-bearing evidence: exactly the frozen behaviour.
    assert result["glycan_check_status"] == "NOT_EVALUATED"
    assert result["glycan_min_dist_A"] is None
    assert result["glycan_atom_count"] == 0
    # The measured clash is no longer anonymous.
    assert result["unidentified_sugar_atom_count"] == 3
    assert result["unidentified_sugar_geometry"]["atom_pairs_below_cutoff"] > 0
    assert result["unidentified_sugar_geometry"]["min_distance_A"] < 1.5
    row = result["observed_sugar_residues"][0]
    assert (row["auth_chain"], row["auth_seq_id"], row["residue_name"]) == ("C", 1, "NAG")
    assert row["declared_in_preparation_plan"] is False
    assert row["classification_source"] is None
    assert row["clash_atom_pairs_below_cutoff"] == \
        result["unidentified_sugar_geometry"]["atom_pairs_below_cutoff"]
    assert row["min_distance_A"] == result["unidentified_sugar_geometry"]["min_distance_A"]
    provenance = result["glycan_provenance"]
    assert provenance["declared_residues"] == [] and provenance["declared_residues_not_observed"] == []
    assert provenance["observed_residues_not_declared"] == [
        {"auth_chain": "C", "auth_seq_id": 1, "insertion_code": "", "residue_name": "NAG", "heavy_atom_count": 3}]
    assert provenance["unlisted_sugars_status_bearing"] is False
    assert "not reclassified as a biological glycan" in provenance["scope"]


def test_declaration_that_does_not_match_the_view_is_reported_not_silently_repaired(tmp_path):
    # E 9 and X 1 are declared but absent; E 1 exists but is not the declared residue; and a
    # plan entry with a null insertion_code does not match the observed blank insertion code.
    plan = [plan_sugar("E", 9), plan_sugar("X", 1), plan_sugar("D", 1, icode=None)]
    view = [("E", [(1, "NAG", [3.8, 20.0, 0.0])]), ("D", [(1, "NAG", FAR)])]
    prediction, epitope, policy, _ = scenario(tmp_path, plan, view)
    result = assembly_backcheck(tmp_path, prediction, epitope, policy, tmp_path / "out")

    provenance = result["glycan_provenance"]
    assert [(row["auth_chain"], row["auth_seq_id"], row["insertion_code"])
            for row in provenance["declared_residues_not_observed"]] == [
        ("E", 9, ""), ("X", 1, ""), ("D", 1, None)]
    assert [(row["auth_chain"], row["auth_seq_id"]) for row in provenance["observed_residues_not_declared"]] == [
        ("E", 1), ("D", 1)]
    # Frozen matching is not normalised here: nothing becomes status-bearing and no status moves.
    assert result["glycan_check_status"] == "NOT_EVALUATED"
    assert result["glycan_min_dist_A"] is None
    assert result["glycan_atom_count"] == 0
    assert result["unidentified_sugar_atom_count"] == 6
    assert provenance["unlisted_sugars_status_bearing"] is False


def test_unusable_alignment_leaves_the_new_fields_explicitly_null(tmp_path):
    view = [("C", [(1, "NAG", FAR)])]
    prediction, epitope, policy, _ = scenario(tmp_path, [plan_sugar("C", 1)], view,
                                              epitope_positions=(10,))
    result = assembly_backcheck(tmp_path, prediction, epitope, policy, tmp_path / "out")
    assert result["assembly_check_status"] == "NOT_EVALUATED"
    assert result["glycan_check_status"] == "NOT_EVALUATED"
    assert result["observed_sugar_residues"] is None and result["glycan_provenance"] is None
    assert result["alignment_error"]
