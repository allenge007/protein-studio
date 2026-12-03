"""Steric-context declaration must separate design-view sterics from the evaluated construct.

The G3 assembly back-check measures every retained assembly chain.  A design view must
be able to carry atoms that matter for sterics (a second protomer, or the rest of the
same receptor chain) without putting them into target.fasta, target_input.json, the
cached target MSA or the evaluated construct.  An undeclared clash-set minus view
difference fails closed instead of hiding the missing geometry.
"""
import json

import gemmi
import numpy as np
import pytest

from src.science.target.steric_context import StericContextError, resolve, annotate_plan


def _chain(name, positions):
    chain = gemmi.Chain(name)
    for position in positions:
        residue = gemmi.Residue()
        residue.name = gemmi.expand_one_letter("A", gemmi.ResidueKind.AA)
        residue.seqid = gemmi.SeqId(position, " ")
        residue.het_flag = "A"
        for atom_name, offset in [("N", [-1, 0, 0]), ("CA", [0, 0, 0]), ("C", [1, 0, 0]), ("O", [1, 1, 0])]:
            atom = gemmi.Atom()
            atom.name, atom.element = atom_name, gemmi.Element(atom_name[0])
            atom.pos = gemmi.Position(*(np.asarray([0.0, 0.0, 0.0]) + offset + np.asarray([position * 3.8, 0.0, 0.0])))
            residue.add_atom(atom)
        chain.add_residue(residue)
    return chain


def _structure(*chains):
    structure = gemmi.Structure()
    model = gemmi.Model("1")
    for chain in chains:
        model.add_chain(chain)
    structure.add_model(model)
    return structure


def _rows(chain_name, positions, start):
    # Mapped, observed rows over the assembly chain: auth_seq_id == uniprot_position.
    rows = []
    for index, position in enumerate(positions):
        rows.append({"auth_chain": chain_name, "auth_seq_id": position, "insertion_code": "",
                     "label_seq_id": index + 1, "uniprot_id": "TARGET-1", "uniprot_position": position,
                     "amino_acid": "A", "pdb_residue_name": "ALA", "auth_asym_id": chain_name,
                     "label_asym_id": chain_name, "observed": True, "observed_amino_acid": "A",
                     "sequence_matches_uniprot": True})
    return rows


@pytest.fixture
def scenario():
    # Anchor chain R0 carries the evaluated positions 10-19; chain B carries a second
    # protomer at positions 10-19 (the same UniProt span) plus the rest of the receptor
    # at positions 20-25, which is absent from the evaluated construct (10-19).
    anchor = _chain("R0", list(range(10, 20)))
    other = _chain("B", list(range(10, 26)))
    full = _structure(anchor, other)
    assembly_rows = _rows("R0", list(range(10, 20)), 10) + _rows("B", list(range(10, 26)), 10)
    mapped = [{"auth_chain": "R0", "auth_seq_id": p, "insertion_code": "", "label_seq_id": p - 9,
               "uniprot_id": "TARGET-1", "uniprot_position": p, "amino_acid": "A", "pdb_residue_name": "ALA",
               "auth_asym_id": "R0", "label_asym_id": "R0", "observed": True, "observed_amino_acid": "A",
               "sequence_matches_uniprot": True, "construct_position": p - 9, "tool_chain": "A",
               "tool_residue": p, "source_pdb": "ref", "chain_role": "evaluated_target", "view_chain": "A"}
              for p in range(10, 20)]
    reference_residues = {p: next(r for r in anchor if r.seqid.num == p) for p in range(10, 20)}
    plan = {"evaluation_range": [10, 19], "evaluation_chains": ["A"], "epitopes": [
        {"epitope_id": "E1", "uniprot_residues": [12, 14, 16]}],
        "assembly": {"anchor_auth_chain": "R0", "competing_partner_auth_chains": [],
                      "exclude_auth_chains": []}}
    return plan, full, assembly_rows, mapped, reference_residues


def test_declared_context_enters_view_but_not_evaluated_input(scenario):
    plan, full, assembly_rows, mapped, reference_residues = scenario
    plan["assembly"]["steric_context_chains"] = ["B"]
    result = resolve(plan, full, assembly_rows, mapped, reference_residues, "R0", 10, 19, "asm")
    assert [chain.name for chain in result["chains"]] == ["B"]
    # The whole second protomer (10-25) becomes visible under its own view chain.
    assert len(result["placements"]) == 16
    assert all(item["auth_chain"] == "B" for item in result["placements"])
    assert all(item["view_chain"] == "B" for item in result["placements"])
    # The record reports a fully resolved clash set with no sterile gap.
    by_chain = {row["auth_chain"]: row for row in result["record"]["clash_set_minus_design_view"]}
    assert by_chain["R0"]["clash_set_minus_view_residues"] == 0
    assert by_chain["B"]["clash_set_minus_view_residues"] == 0
    assert by_chain["B"]["role"] == "steric_context"
    assert by_chain["B"]["clash_atom_residues"] == 16
    assert by_chain["B"]["declaration"] == "fully_visible"
    # Placements map to their own view chain and are never assigned tool_chain/tool_residue.
    assert all(map_row["chain_role"] == "steric_context" for map_row in result["chain_map_rows"])
    assert all(map_row["tool_chain"] == "" and map_row["tool_residue"] == ""
               for map_row in result["chain_map_rows"])
    # The evaluated construct rows keep their tool identity (the construct is untouched).
    annotated = annotate_plan({**plan}, result["record"])
    assert annotated["assembly"]["steric_context"]["contract"] == "s1_steric_context_v1"


def test_undeclared_asymmetry_fails_closed(scenario):
    plan, full, assembly_rows, mapped, reference_residues = scenario
    with pytest.raises(StericContextError, match="no design view represents"):
        resolve(plan, full, assembly_rows, mapped, reference_residues, "R0", 10, 19, "asm")


def test_explicit_justification_records_the_gap_instead_of_failing(scenario):
    plan, full, assembly_rows, mapped, reference_residues = scenario
    plan["assembly"]["steric_context_residues"] = [{"auth_chain": "B", "auth_seq_id": [10, 19]}]
    plan["assembly"]["steric_context_justification"] = {
        "B": "The B 20-25 tail is a disordered linker with no role in the interface; recorded for S7."}
    result = resolve(plan, full, assembly_rows, mapped, reference_residues, "R0", 10, 19, "asm")
    by_chain = {row["auth_chain"]: row for row in result["record"]["clash_set_minus_design_view"]}
    assert by_chain["B"]["declaration"] == "explicit_justification"
    assert "disordered linker" in by_chain["B"]["justification"]
    assert by_chain["B"]["clash_set_minus_view_residues"] > 0


def test_context_chain_must_not_be_competing_or_excluded(scenario):
    plan, full, assembly_rows, mapped, reference_residues = scenario
    plan["assembly"]["steric_context_chains"] = ["B"]
    plan["assembly"]["competing_partner_auth_chains"] = ["B"]
    with pytest.raises(StericContextError, match="competing partner"):
        resolve(plan, full, assembly_rows, mapped, reference_residues, "R0", 10, 19, "asm")
    plan["assembly"]["competition_partner_auth_chains"] = []
    plan["assembly"]["competing_partner_auth_chains"] = []
    plan["assembly"]["exclude_auth_chains"] = ["B"]
    with pytest.raises(StericContextError, match="exclude_auth_chains"):
        resolve(plan, full, assembly_rows, mapped, reference_residues, "R0", 10, 19, "asm")
