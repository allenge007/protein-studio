"""S6 cofold measurement must consume an S1 steric-context design view.

Recorded defect: the S6 cofold measurement aborted in ``measure.measure_prediction`` ->
``geometry.assembly_backcheck`` -> ``metrics.resolve_target_chains`` with
``ValueError: Prediction target chain B names documented tool chain(s) A but its residue
positions do not overlap that documented mapping`` before any ipSAE, sc-DockQ or assembly
value was written. The evaluated design-view chain (tool chain A, author chain R) and the
steric-context view (view chain R, intentionally no tool chain) both declare author chain R,
so the pre-repair resolver tested the steric chain against the evaluated tool chain.

These tests are end-to-end at the measurement boundary that failed: one cofold with two
target-role chains (the evaluated target plus its steric-context view) must produce both
directed ipSAE values, a complete sc-DockQ residue map, and an assembly fit anchored on the
evaluated tool chain only. They are additive; the frozen thresholds, gates and arithmetic are
not modified.
"""
import json

import gemmi
import numpy as np
import pytest
import yaml

from src.science.scoring.measure import measure_prediction

CHAIN_MAP_HEADER = ("auth_chain\tauth_seq_id\tinsertion_code\tlabel_seq_id\tuniprot_id\t"
                    "uniprot_position\tamino_acid\tpdb_residue_name\tauth_asym_id\tlabel_asym_id\t"
                    "observed\tobserved_amino_acid\tsequence_matches_uniprot\tconstruct_position\t"
                    "tool_chain\ttool_residue\tsource_pdb\tchain_role\tview_chain\n")
TARGET = [[i * 3.8, (i % 2) * 2.4, (i % 3) * 1.7] for i in range(3)]
CONTEXT = [[10 + i * 3.4, 12 + (i % 2) * 2.1, -6 + (i % 3) * 1.3] for i in range(4)]
BINDER = [[i * 3.8, 4 + (i % 2) * 0.3, 0] for i in range(4)]
POLICY = {"clash_heavy_atom_distance_A": 1.5, "max_alignment_rmsd_A_for_clash_rejection": 2,
          "glycan_coverage_default": "unknown", "ipsae_target_aggregation": "best_pair_min",
          "ipsae_pae_cutoff_A": 10}
EVALUATED_POSITIONS = [10, 12, 14]
STERIC_POSITIONS = [20, 21, 22, 23]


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


def dossier(root):
    """The prepared S1 dossier: evaluated tool chain A plus the steric-context view R."""
    duty = root / "1_target_dossier"
    duty.mkdir(parents=True, exist_ok=True)
    lines = [CHAIN_MAP_HEADER]
    for index, position in enumerate(EVALUATED_POSITIONS, 1):
        lines.append(f"R\t{position}\t\t{index}\tTARGET\t{position}\tA\tALA\tR\tA\tTrue\tA\tTrue"
                     f"\t{index}\tA\t{position}\ttarget.pdb\tevaluated_target\tA\n")
    for index, position in enumerate(STERIC_POSITIONS, 1):
        lines.append(f"R\t{position}\t\t{index}\tTARGET\t{position}\tA\tALA\tR\tR\tTrue\tA\tTrue"
                     f"\t{index}\t\t\ttarget.pdb\tsteric_context\tR\n")
    (duty / "chain_map.tsv").write_text("".join(lines))
    (duty / "assembly_chain_map.tsv").write_text(
        "auth_chain\tauth_seq_id\tinsertion_code\tuniprot_id\tuniprot_position\tauth_asym_id\tobserved\n"
        + "".join(f"E\t{i + 1}\t\tTARGET\t{position}\tE\tTrue\n"
                  for i, position in enumerate(EVALUATED_POSITIONS)))
    structure([("E", "AAA", TARGET)], duty / "assembly.pdb")
    gemmi.read_structure(str(duty / "assembly.pdb")).make_mmcif_document().write_file(
        str(duty / "target_assembly_view.cif"))
    (duty / "preparation_plan.json").write_text(json.dumps({
        "reference_chain": "E", "uniprot_id": "TARGET-1",
        "assembly": {"anchor_auth_chain": "E", "glycan_coverage": "unknown",
                     "competing_partner_auth_chains": [], "glycan_residues": []}}))
    (duty / "epitopes.yaml").write_text(yaml.safe_dump({"epitopes": [
        {"epitope_id": "E1", "tool_chain": "A", "uniprot_residues": EVALUATED_POSITIONS}]}))
    return duty, yaml.safe_load((duty / "epitopes.yaml").read_text())["epitopes"][0]


def run_inputs(root):
    """One cofold prediction plus the designed reference the measurement compares it with."""
    duty, epitope = dossier(root)
    structure([("A", "AAA", TARGET), ("B", "AAAA", CONTEXT), ("C", "ACDE", BINDER)],
              root / "prediction.pdb")
    reference_map = [{"target_tool_chain": "A", "target_uniprot_position": position,
                      "chain": "X", "mpnn_position": index + 1}
                     for index, position in enumerate(EVALUATED_POSITIONS)]
    reference_map += [{"target_tool_chain": "R", "target_uniprot_position": position,
                       "chain": "T", "mpnn_position": index + 1}
                      for index, position in enumerate(STERIC_POSITIONS)]
    structure([("X", "AAA", TARGET), ("T", "AAAA", CONTEXT), ("Y", "ACDE", BINDER)],
              root / "backbone.pdb")
    prediction = {"prediction_id": "steric-cofold", "structure_path": "prediction.pdb",
                  "input_chains": [
                      {"id": "A", "role": "target", "source_chain": "R", "sequence": "AAA",
                       "residue_positions": EVALUATED_POSITIONS},
                      {"id": "B", "role": "target", "source_chain": "R", "sequence": "AAAA",
                       "residue_positions": STERIC_POSITIONS},
                      {"id": "C", "role": "binder", "sequence": "ACDE"}]}
    tokens = ([{"token_index": i, "chain_id": "A"} for i in range(3)]
              + [{"token_index": 3 + i, "chain_id": "B"} for i in range(4)]
              + [{"token_index": 7 + i, "chain_id": "C"} for i in range(4)])
    pae = np.full((len(tokens), len(tokens)), 30.0)
    np.fill_diagonal(pae, 0.0)
    for left, right in [(0, 7), (3, 7)]:  # target<->binder blocks are inside the frozen cutoff
        pae[left:left + (3 if left == 0 else 4), right:right + 4] = 4.0
        pae[right:right + 4, left:left + (3 if left == 0 else 4)] = 4.0
    plddt = np.full(len(tokens), 80.0)
    backbone = {"mpnn_pdb": "backbone.pdb", "binder_chain": "Y", "chain_map": reference_map}
    return {"dossier": duty, "epitope": epitope, "prediction": prediction, "tokens": tokens,
            "pae": pae, "plddt": plddt, "reference": backbone}


def measure(tmp_path):
    inputs = run_inputs(tmp_path)
    return inputs, measure_prediction(
        tmp_path, inputs["prediction"], tokens=inputs["tokens"], pae=inputs["pae"],
        plddt=inputs["plddt"], metric_policy=POLICY, binder_sequence="ACDE",
        epitope=inputs["epitope"], destination=tmp_path / "measurement",
        dossier=inputs["dossier"], reference=inputs["reference"])


def test_cofold_with_a_steric_context_view_is_measured(tmp_path):
    pytest.importorskip("DockQ")
    inputs, result = measure(tmp_path)
    resolution = {item["prediction_chain"]: item for item in result["target_chain_resolution"]}
    # The evaluated chain keeps the documented tool chain; the context view has no tool chain.
    assert (resolution["A"]["tool_chain"], resolution["A"]["basis"]) == ("A", "auth_chain_map")
    assert resolution["B"]["tool_chain"] is None
    assert resolution["B"]["basis"] == "steric_context_view_positions"
    assert resolution["B"]["steric_context_view"] == "R"
    assert resolution["B"]["matched_positions"] == STERIC_POSITIONS
    assert resolution["B"]["unmatched_positions"] == []

    # Both target-role chains contribute both ipSAE directions and the frozen aggregation holds.
    pairs = {pair["target_chain"]: pair for pair in result["ipsae_directions"]}
    assert set(pairs) == {"A", "B"}
    for pair in pairs.values():
        assert pair["target_to_binder"] > 0 and pair["binder_to_target"] > 0
        assert pair["ipsae_min"] == min(pair["target_to_binder"], pair["binder_to_target"])
    assert result["ipsae_aggregation"] == "max over target chains of min(two directed ipSAE values)"
    assert result["ipsae_min"] == max(pair["ipsae_min"] for pair in pairs.values())
    assert result["ipsae_pae_cutoff_A"] == POLICY["ipsae_pae_cutoff_A"]

    # Every documented reference target residue (evaluated + steric) is measured.
    coverage = result["sc_dockq_coverage"]
    documented = len(EVALUATED_POSITIONS) + len(STERIC_POSITIONS)
    assert result["sc_dockq_status"] == "EVALUATED"
    assert coverage["reference_target_residues"] == documented
    assert coverage["matched_target_residues"] == documented
    mapped = result["sc_dockq_residue_map"]
    assert {(entry["prediction_chain"], entry["reference_chain"]) for entry in mapped} == {
        ("A", "X"), ("B", "T"), ("C", "Y")}
    assert {chain: sum(entry["prediction_chain"] == chain for entry in mapped)
            for chain in ("A", "B", "C")} == {"A": len(EVALUATED_POSITIONS),
                                              "B": len(STERIC_POSITIONS), "C": len(BINDER)}

    # The G3 assembly fit still anchors on the single evaluated tool-chain copy.
    anchor = result["assembly_target_chain_resolution"]
    assert (anchor["prediction_chain"], anchor["tool_chain"]) == ("A", "A")
    assert result["alignment_primary_chain"] == "A"
    assert result["alignment_positions"] == EVALUATED_POSITIONS
    assert result["assembly_check_status"] in {"PASS", "FAIL"}
    assert result["glycan_check_status"] == "NOT_EVALUATED"


def test_the_steric_view_never_becomes_a_tool_chain_or_anchor(tmp_path):
    pytest.importorskip("DockQ")
    _, result = measure(tmp_path)
    tool_chains = [item["tool_chain"] for item in result["target_chain_resolution"]]
    assert tool_chains.count("A") == 1
    assert all(chain in (None, "A") for chain in tool_chains)
    by_chain = result["clash_atom_pairs_by_auth_chain"]
    assert isinstance(by_chain, dict) and "E" in by_chain
    # Attribution keeps the measured aggregate decomposition unchanged.
    assert result["target_chain_clash_atom_pairs"] == sum(
        by_chain.get(name) or 0 for name in result["target_auth_chains"] or [])
