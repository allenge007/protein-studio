"""A campaign target-input id may name an assembly auth chain, not a design-view chain.

The recorded TL1A S6-T2 failure: prepare.py writes the target_input ids from
``evaluation_chains`` (assembly auth chains) while the design view is a transposition of
those letters because the anchor is auth chain B. The same letters therefore named
different protomers, and the resolver correctly refused to guess. S1 documents the
transposition in ``preparation_plan.chain_identity_map``; these tests pin that the
source-backed declaration takes priority over name lookup, while a declaration that
contradicts the documented auth chain still fails closed.
"""
import json

import pytest

from src.science.scoring.metrics import resolve_target_chains

HEADER = ("auth_chain\tauth_seq_id\tinsertion_code\tlabel_seq_id\tuniprot_id\tuniprot_position\t"
          "amino_acid\tpdb_residue_name\tauth_asym_id\tlabel_asym_id\tobserved\t"
          "observed_amino_acid\tsequence_matches_uniprot\tconstruct_position\ttool_chain\t"
          "tool_residue\tsource_pdb\tchain_role\tview_chain\n")
POSITIONS = list(range(10, 16))


def write_dossier(path, rows, declaration):
    path.mkdir(parents=True, exist_ok=True)
    lines = [HEADER]
    for tool, auth, positions, role, view in rows:
        for index, position in enumerate(positions, 1):
            lines.append(f"{auth}\t{position}\t\t{index}\tTARGET\t{position}\tA\tALA\t{auth}\t"
                         f"{tool or auth}\tTrue\tA\tTrue\t{index}\t{tool or ''}\t"
                         f"{position if tool else ''}\ttarget.pdb\t{role}\t{view}\n")
    (path / "chain_map.tsv").write_text("".join(lines))
    (path / "target_input.json").write_text(json.dumps({
        "uniprot_id": "TARGET", "residue_range": [POSITIONS[0], POSITIONS[-1]],
        "chains": [{"id": name, "sequence": "AAAAAA", "msa": "target_cached.a3m"}
                   for name in ("A", "B", "C")]}))
    (path / "preparation_plan.json").write_text(json.dumps({
        "evaluation_chains": ["A", "B", "C"], "chain_identity_map": declaration}))


def tl1a_rows():
    # auth B is the evaluated anchor (design view A); auth A is steric context (view B);
    # auth C is design context (view C). The campaign ids reuse the auth letters.
    return [("A", "B", POSITIONS, "evaluated_target", "A"),
            ("C", "C", POSITIONS, "design_context", "C"),
            (None, "A", POSITIONS, "steric_context", "B")]


def tl1a_declaration():
    return {
        "auth_chain_A": {"view_chain": "B", "role": "steric_context"},
        "auth_chain_B": {"view_chain": "A", "role": "evaluated_target"},
        "auth_chain_C": {"view_chain": "C", "role": "design_context"},
    }


def reference_map(order):
    return [{"target_tool_chain": tool, "target_uniprot_position": position,
             "chain": "T", "mpnn_position": index + 1}
            for index, position in enumerate(POSITIONS) for tool in order]


def prediction(ids):
    return {"prediction_id": "p", "target_scope": "campaign_full", "input_chains": [
        {"id": name, "role": "target", "source_chain": name, "sequence": "AAAAAA",
         "residue_positions": POSITIONS} for name in ids]}


def test_declared_auth_namespace_resolves_each_campaign_id_to_its_view(tmp_path):
    dossier = tmp_path / "1_target_dossier"
    write_dossier(dossier, tl1a_rows(), tl1a_declaration())
    records = resolve_target_chains(prediction(["A", "B", "C"]), dossier=dossier,
                                     reference_chain_map=reference_map(["A", "C", "B"]))
    assert [(item["prediction_chain"], item["tool_chain"], item["steric_context_view"])
            for item in records] == [("A", None, "B"), ("B", "A", None), ("C", "C", None)]
    assert [item["target_input_declared_view"] for item in records] == ["B", "A", "C"]
    assert all(item["target_input_chain"] == item["prediction_chain"] for item in records)


def test_declaration_contradicting_documented_auth_chain_fails_closed(tmp_path):
    dossier = tmp_path / "1_target_dossier"
    declaration = tl1a_declaration()
    declaration["auth_chain_A"] = {"view_chain": "A", "role": "evaluated_target"}
    write_dossier(dossier, tl1a_rows(), declaration)
    with pytest.raises(ValueError, match="chain_identity_map declares"):
        resolve_target_chains(prediction(["A", "B", "C"]), dossier=dossier,
                              reference_chain_map=reference_map(["A", "C", "B"]))


def test_incomplete_declaration_is_not_applied(tmp_path):
    dossier = tmp_path / "1_target_dossier"
    declaration = {"auth_chain_B": {"view_chain": "A", "role": "evaluated_target"}}
    write_dossier(dossier, tl1a_rows(), declaration)
    # A plan that documents the transposition but omits a protomer must not silently fall
    # back to name lookup; the missing identity is a contradiction and stays fail-closed.
    with pytest.raises(ValueError, match="does not declare a design-view chain"):
        resolve_target_chains(prediction(["A", "B", "C"]), dossier=dossier,
                              reference_chain_map=reference_map(["A", "C", "B"]))
