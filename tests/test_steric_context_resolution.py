"""S6 resolution must address an S1 steric-context design view without a tool chain.

Recorded defect: ``src/target/steric_context.py`` intentionally writes the steric-context
rows of ``chain_map.tsv`` with a blank ``tool_chain``/``tool_residue`` and only
``chain_role == 'steric_context'`` plus ``view_chain`` as identity. S5 emits one prediction
target chain per chain of the design view, so the resolver tested that chain against the
evaluated tool chain that shares its author-chain name, found no positional overlap and
failed closed before any S6 measurement existed.

These tests pin the repair: a prediction chain whose declared UniProt positions equal a
documented steric-context view's row set resolves to that view (``tool_chain`` None, explicit
basis), the evaluated target chain keeps resolving to its tool chain, the alignment anchor and
the tool-chain-keyed measurements are unchanged, and a view name with mismatched positions
still fails closed.
"""
import json

import gemmi
import numpy as np
import pytest
import yaml

from src.science.scoring.geometry import assembly_backcheck
from src.science.scoring.metrics import design_dockq, resolve_target_chains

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


def write_chain_map(dossier, steric_positions=(20, 21, 22, 23)):
    """The S1 dossier map: tool chain A over the observed target plus one steric-context view."""
    dossier.mkdir(parents=True, exist_ok=True)
    lines = [CHAIN_MAP_HEADER]
    for index, position in enumerate((10, 12, 14), 1):
        lines.append(f"R\t{position}\t\t{index}\tTARGET\t{position}\tA\tALA\tR\tA\tTrue\tA\tTrue"
                     f"\t{index}\tA\t{position}\ttarget.pdb\tevaluated_target\tA\n")
    for index, position in enumerate(steric_positions, 1):
        lines.append(f"R\t{position}\t\t{index}\tTARGET\t{position}\tA\tALA\tR\tR\tTrue\tA\tTrue"
                     f"\t{index}\t\t\ttarget.pdb\tsteric_context\tR\n")
    (dossier / "chain_map.tsv").write_text("".join(lines))


def backbone(context=False):
    """The S3 reference map. The steric-context rows keep their design-view chain name."""
    chain_map = [{"target_tool_chain": "A", "target_uniprot_position": position,
                  "chain": "T" if context else "X", "mpnn_position": index + 1}
                 for index, position in enumerate((10, 12, 14))]
    if context:
        chain_map += [{"target_tool_chain": "R", "target_uniprot_position": position,
                       "chain": "T", "mpnn_position": index + 4}
                      for index, position in enumerate((20, 21, 22, 23))]
    return {"mpnn_pdb": "backbone.pdb", "binder_chain": "Y", "chain_map": chain_map}


def prediction(tmp_path, *, steric_positions=(20, 21, 22, 23), context_residues=4):
    structure([("X", "AAA", TARGET), ("Y", "GGGG", BINDER)], tmp_path / "backbone.pdb")
    structure([("A", "AAA", TARGET), ("B", "AAAA"[:context_residues], CONTEXT[:context_residues]),
               ("C", "ACDE", BINDER)], tmp_path / "prediction.pdb")
    return {"prediction_id": "steric-record", "structure_path": "prediction.pdb", "input_chains": [
        {"id": "A", "role": "target", "source_chain": "R", "sequence": "AAA", "residue_positions": [10, 12, 14]},
        {"id": "B", "role": "target", "source_chain": "R", "sequence": "AAAA"[:context_residues],
         "residue_positions": list(steric_positions)},
        {"id": "C", "role": "binder", "sequence": "ACDE"}]}


def test_steric_context_view_resolves_without_a_tool_chain(tmp_path):
    duty = tmp_path / "1_target_dossier"
    write_chain_map(duty)
    record = prediction(tmp_path)
    resolution = resolve_target_chains(
        record, dossier=duty, structure=gemmi.read_structure(str(tmp_path / "prediction.pdb")))
    by_chain = {item["prediction_chain"]: item for item in resolution}
    # The evaluated target keeps its documented tool chain, so the alignment anchor is unique.
    assert (by_chain["A"]["tool_chain"], by_chain["A"]["basis"]) == ("A", "auth_chain_map")
    # The steric-context view is resolved explicitly and never promoted to a tool chain.
    assert by_chain["B"]["tool_chain"] is None
    assert by_chain["B"]["basis"] == "steric_context_view_positions"
    assert by_chain["B"]["steric_context_view"] == "R"
    assert by_chain["B"]["matched_positions"] == [20, 21, 22, 23]
    assert by_chain["B"]["unmatched_positions"] == []
    assert by_chain["B"]["documented_positions"] == 4


def test_steric_context_chain_does_not_displace_the_tool_chain_assignment(tmp_path):
    pytest.importorskip("DockQ")
    duty = tmp_path / "1_target_dossier"
    write_chain_map(duty)
    record = prediction(tmp_path)
    result = design_dockq(record, backbone(), "ACDE", tmp_path, tmp_path / "dockq", dossier=duty)
    resolution = {item["prediction_chain"]: item for item in result["target_chain_resolution"]}
    assert resolution["A"]["tool_chain"] == "A"
    assert resolution["B"]["tool_chain"] is None
    # sc-DockQ stays keyed by the documented tool chain; the steric view contributes no residue.
    assert result["sc_dockq_status"] == "EVALUATED"
    assert result["sc_dockq"] == pytest.approx(1)
    assert "B" not in {entry["prediction_chain"] for entry in result["sc_dockq_residue_map"]}
    assert result["sc_dockq_placement_group"]["primary_chain"] == "A"


def test_design_pose_reference_map_covers_the_documented_steric_view(tmp_path):
    pytest.importorskip("DockQ")
    duty = tmp_path / "1_target_dossier"
    write_chain_map(duty)
    record = prediction(tmp_path)
    # The S3 reference carries the design-view chains as separate reference entities.
    structure([("T", "AAAAAAA", TARGET + CONTEXT), ("Y", "GGGG", BINDER)], tmp_path / "backbone.pdb")
    result = design_dockq(record, backbone(context=True), "ACDE", tmp_path, tmp_path / "dockq", dossier=duty)
    resolution = {item["prediction_chain"]: item for item in result["target_chain_resolution"]}
    assert resolution["B"]["tool_chain"] is None
    assert resolution["B"]["steric_context_view"] == "R"
    # Every reference target residue is still measured: none of the steric view is dropped.
    assert result["sc_dockq_status"] == "EVALUATED"
    assert result["sc_dockq_coverage"]["reference_target_residues"] == 7
    assert result["sc_dockq_coverage"]["matched_target_residues"] == 7
    mapped = {(entry["prediction_chain"], entry["reference_chain"]) for entry in result["sc_dockq_residue_map"]}
    assert ("A", "T") in mapped and ("B", "T") in mapped


def test_assembly_anchor_is_the_single_tool_chain_with_the_steric_view_present(tmp_path):
    duty = tmp_path / "1_target_dossier"
    write_chain_map(duty)
    record = prediction(tmp_path)
    structure([("B", "AAA", TARGET), ("L", "GGGGG", [[0, 40, 0]] * 5)], duty / "assembly.pdb")
    gemmi.read_structure(str(duty / "assembly.pdb")).make_mmcif_document().write_file(
        str(duty / "target_assembly_view.cif"))
    (duty / "assembly_chain_map.tsv").write_text(
        "auth_chain\tauth_seq_id\tinsertion_code\tuniprot_id\tuniprot_position\tauth_asym_id\tobserved\n"
        + "".join(f"B\t{i + 1}\t\tTARGET\t{position}\tB\tTrue\n"
                  for i, position in enumerate((10, 12, 14))))
    (duty / "preparation_plan.json").write_text(json.dumps({
        "reference_chain": "B", "uniprot_id": "TARGET-1",
        "assembly": {"anchor_auth_chain": "B", "glycan_coverage": "unknown",
                     "competing_partner_auth_chains": []}}))
    (duty / "epitopes.yaml").write_text(yaml.safe_dump({"epitopes": [
        {"epitope_id": "E1", "tool_chain": "A", "uniprot_residues": [10, 12, 14]}]}))
    (tmp_path / "manifest.json").write_text(json.dumps({"effective_scientific_configs": {
        "configs/scoring_funnel.yaml": {"content": {"metrics": POLICY}}}}))
    epitope = yaml.safe_load((duty / "epitopes.yaml").read_text())["epitopes"][0]
    result = assembly_backcheck(tmp_path, record, epitope, POLICY, tmp_path / "assembly", dossier=duty)
    assert result["alignment_primary_chain"] == "A"
    assert result["assembly_target_chain_resolution"]["prediction_chain"] == "A"
    assert result["assembly_target_chain_resolution"]["tool_chain"] == "A"
    assert result["alignment_positions"] == [10, 12, 14]
    assert result["assembly_check_status"] in {"PASS", "FAIL"}


def test_named_steric_view_with_mismatched_positions_fails_closed(tmp_path):
    duty = tmp_path / "1_target_dossier"
    write_chain_map(duty)
    record = prediction(tmp_path, steric_positions=(20, 21, 22), context_residues=3)
    with pytest.raises(ValueError, match="names documented steric-context view 'R'"):
        resolve_target_chains(
            record, dossier=duty, structure=gemmi.read_structure(str(tmp_path / "prediction.pdb")))


def test_duplicate_steric_view_resolution_fails_closed(tmp_path):
    duty = tmp_path / "1_target_dossier"
    write_chain_map(duty)
    record = prediction(tmp_path)
    record["input_chains"].append({"id": "D", "role": "target", "source_chain": "R", "sequence": "AAAA",
                                   "residue_positions": [20, 21, 22, 23]})
    structure([("A", "AAA", TARGET), ("B", "AAAA", CONTEXT), ("D", "AAAA", CONTEXT),
               ("C", "ACDE", BINDER)], tmp_path / "prediction.pdb")
    with pytest.raises(ValueError, match="both resolve to steric-context view R"):
        resolve_target_chains(
            record, dossier=duty, structure=gemmi.read_structure(str(tmp_path / "prediction.pdb")))


def test_campaign_full_without_design_only_context_is_explicitly_partial(tmp_path):
    pytest.importorskip("DockQ")
    from src.science.gate.submit_gate import evaluate_gates
    duty = tmp_path / "1_target_dossier"
    write_chain_map(duty)
    record = prediction(tmp_path)
    record["input_chains"] = [c for c in record["input_chains"] if c["id"] != "B"]
    record["target_scope"] = "campaign_full"
    structure([("A", "AAA", TARGET), ("C", "ACDE", BINDER)], tmp_path / "prediction.pdb")
    structure([("T", "AAAAAAA", TARGET + CONTEXT), ("Y", "GGGG", BINDER)], tmp_path / "backbone.pdb")
    result = design_dockq(record, backbone(context=True), "ACDE", tmp_path, tmp_path / "dockq", dossier=duty)
    assert result["sc_dockq_status"] == "PARTIAL_REFERENCE_COVERAGE"
    assert result["sc_dockq_coverage"]["reference_target_residues"] == 7
    assert result["sc_dockq_coverage"]["matched_target_residues"] == 3
    assert result["sc_dockq_unpredicted_steric_context"] == {"R": [20, 21, 22, 23]}
    assert result["sc_dockq"] == pytest.approx(1)  # Common mapped atoms only, not a complete interface claim.
    gate = evaluate_gates({"contest_score": 1, "t2_sc_dockq": result["sc_dockq"],
                           "t2_sc_dockq_status": result["sc_dockq_status"]}, {"protocol": {"calibrated_thresholds": {}}})
    assert gate["gate_checks"]["G2"]["status"] == "NOT_EVALUATED"


def test_full_receptor_maps_same_author_context_by_disjoint_positions(tmp_path):
    pytest.importorskip("DockQ")
    duty = tmp_path / "1_target_dossier"
    write_chain_map(duty)
    record = prediction(tmp_path)
    target, _, binder = record["input_chains"]
    target.update(sequence="AAAAAAA", residue_positions=[10, 12, 14, 20, 21, 22, 23])
    record.update(target_scope="campaign_full", input_chains=[target, binder])
    structure([("A", "AAAAAAA", TARGET + CONTEXT), ("C", "ACDE", BINDER)], tmp_path / "prediction.pdb")
    structure([("T", "AAAAAAA", TARGET + CONTEXT), ("Y", "GGGG", BINDER)], tmp_path / "backbone.pdb")
    reference = backbone(context=True)
    legacy = design_dockq(record, reference, "ACDE", tmp_path, tmp_path / "legacy", dossier=duty)
    assert legacy["sc_dockq_status"] == "PARTIAL_REFERENCE_COVERAGE"
    result = design_dockq(record, reference, "ACDE", tmp_path, tmp_path / "joined", dossier=duty,
                          reference_mapping="same_author_context_v2")
    assert result["sc_dockq_status"] == "EVALUATED"
    assert result["sc_dockq_coverage"]["matched_target_residues"] == 7
    assert result["sc_dockq_joined_context"] == [
        {"prediction_chain": "A", "reference_view": "R", "uniprot_positions": [20, 21, 22, 23]}]
    assert result["sc_dockq"] == pytest.approx(1)
    # The same numbers on a different author chain are not evidence of identity.
    path = duty / "chain_map.tsv"
    path.write_text("\n".join(line.replace("R\t", "Q\t", 1) if "\tsteric_context\t" in line else line
                              for line in path.read_text().splitlines()) + "\n")
    different = design_dockq(record, reference, "ACDE", tmp_path, tmp_path / "different", dossier=duty,
                             reference_mapping="same_author_context_v2")
    assert different["sc_dockq_status"] == "PARTIAL_REFERENCE_COVERAGE"
    reference["chain_map"].append(dict(reference["chain_map"][0]))
    with pytest.raises(ValueError, match="Duplicate target identity"):
        design_dockq(record, reference, "ACDE", tmp_path, tmp_path / "invalid", dossier=duty,
                     reference_mapping="same_author_context_v2")


@pytest.mark.parametrize("scope,declared", [("design_crop", True), ("campaign_full", False)])
def test_missing_reference_group_without_matching_full_context_proof_still_fails(tmp_path, scope, declared):
    duty = tmp_path / "1_target_dossier"
    write_chain_map(duty)
    if not declared:
        mapping = duty / "chain_map.tsv"
        mapping.write_text(mapping.read_text().replace("steric_context", "unclassified"))
    record = prediction(tmp_path)
    record["input_chains"] = [c for c in record["input_chains"] if c["id"] != "B"]
    record["target_scope"] = scope
    structure([("A", "AAA", TARGET), ("C", "ACDE", BINDER)], tmp_path / "prediction.pdb")
    structure([("T", "AAAAAAA", TARGET + CONTEXT), ("Y", "GGGG", BINDER)], tmp_path / "backbone.pdb")
    with pytest.raises(ValueError, match="No prediction target chain resolves"):
        design_dockq(record, backbone(context=True), "ACDE", tmp_path, tmp_path / "dockq", dossier=duty)
