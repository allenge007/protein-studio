"""Placement enumeration for symmetry-equivalent protomers of a homomeric assembly.

The recorded defect: S6 compared the designed epitope protomer with the prediction target
chain chosen by protocol order. In a C3 homotrimer the other predicted copies are
symmetry-equivalent, so the frozen design-pose DockQ and assembly clash count depended on an
arbitrary label. These tests pin the add-only behaviour: the frozen fields stay the protocol
measurement, while a new placement group records every equivalent placement, the protocol
placement and the best placement. A heteromer or an undocumented assembly must not gain
invented correspondences.
"""
import json

import gemmi
import numpy as np
import pytest
import yaml

from src.science.scoring.geometry import assembly_backcheck
from src.science.scoring.metrics import design_dockq, equivalent_placements

POLICY = {"clash_heavy_atom_distance_A": 1.5, "max_alignment_rmsd_A_for_clash_rejection": 2,
          "glycan_coverage_default": "unknown", "ipsae_target_aggregation": "best_pair_min",
          "ipsae_pae_cutoff_A": 10}
TARGET = [[i * 3.8, (i % 2) * 2.4, (i % 3) * 1.7] for i in range(6)]
BINDER = [[i * 3.8, 3.0 + (i % 2) * 0.2, 0] for i in range(4)]
FAR = [0, 40, 0]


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


def dossier(tmp_path, *, equivalent_chains=("M", "N", "O"), heteromer=False):
    duty = tmp_path / "1_target_dossier"
    duty.mkdir()
    chain_map = ["tool_chain\tauth_chain\tauth_seq_id\tinsertion_code\tuniprot_position\tobserved"]
    for index, position in enumerate(range(10, 16), 1):
        chain_map.append(f"T\tR\t{position}\t\t{position}\tTrue")
    (duty / "chain_map.tsv").write_text("\n".join(chain_map) + "\n")
    header = ("auth_chain\tauth_seq_id\tinsertion_code\tuniprot_position\tauth_asym_id\tobserved\t"
              "observed_amino_acid\n")
    rows = [header]
    for chain in equivalent_chains:
        residues = "AAAAAA" if not (heteromer and chain == equivalent_chains[-1]) else "CCCCCC"
        for index, position in enumerate(range(10, 16)):
            rows.append(f"{chain}\t{index + 1}\t\t{position}\t{chain}\tTrue\t{residues[index]}\n")
    (duty / "assembly_chain_map.tsv").write_text("".join(rows))
    (duty / "preparation_plan.json").write_text(json.dumps({
        "reference_chain": equivalent_chains[0],
        "epitopes": [{"epitope_id": "E1", "hotspot_chain": "T", "uniprot_residues": [10, 12, 14]}],
        "assembly": {"anchor_auth_chain": equivalent_chains[0], "glycan_coverage": "unknown",
                     "competing_partner_auth_chains": []}}))
    (duty / "epitopes.yaml").write_text(yaml.safe_dump({"epitopes": [
        {"epitope_id": "E1", "tool_chain": "T", "uniprot_residues": [10, 12, 14]}]}))
    return duty


def prediction(tmp_path, *, binder_poses=None):
    """Three predicted target copies; only chain C is in the design pose by default."""
    binder_poses = binder_poses or {"A": [np.asarray(BINDER) + FAR], "B": [np.asarray(BINDER) + FAR],
                                    "C": [np.asarray(BINDER)]}
    chains = []
    for name in ("A", "B", "C"):
        offset = np.asarray(FAR) if name != "C" else np.zeros(3)
        chains.append((name, "AAAAAA", np.asarray(TARGET) + offset))
    binder_points = next(iter(binder_poses["C"]))
    chains.append(("D", "ACDE", binder_points))
    structure(chains, tmp_path / "prediction.pdb")
    return {
        "prediction_id": "p1", "structure_path": "prediction.pdb",
        "input_chains": [
            {"id": "A", "role": "target", "source_chain": "R", "sequence": "AAAAAA",
             "residue_positions": list(range(10, 16))},
            {"id": "B", "role": "target", "source_chain": "B", "sequence": "AAAAAA",
             "residue_positions": list(range(10, 16))},
            {"id": "C", "role": "target", "source_chain": "C", "sequence": "AAAAAA",
             "residue_positions": list(range(10, 16))},
            {"id": "D", "role": "binder", "sequence": "ACDE"},
        ]}


def backbone(tmp_path):
    structure([("X", "AAAAAA", TARGET), ("Y", "GGGG", BINDER)], tmp_path / "backbone.pdb")
    return {"mpnn_pdb": "backbone.pdb", "binder_chain": "Y", "epitope_id": "E1",
            "chain_map": [{"target_tool_chain": "T", "target_uniprot_position": position,
                           "chain": "X", "mpnn_position": index + 1}
                          for index, position in enumerate(range(10, 16))]}


def test_homomeric_placement_group_comes_from_the_declared_assembly_map(tmp_path):
    duty = dossier(tmp_path)
    group = equivalent_placements(prediction(tmp_path), duty, primary_chain="A")
    assert group["placement_chains"] == ["A", "B", "C"]
    assert group["declared_protomers"] == 3 and group["predicted_copies"] == 3
    assert group["assembly_equivalent_auth_chains"] == ["M", "N", "O"]
    assert group["basis"].startswith("preparation-plan assembly auth chains")


def test_heteromer_and_undocumented_inputs_collapse_to_the_protocol_placement(tmp_path):
    duty = dossier(tmp_path, heteromer=True)
    record = prediction(tmp_path)
    record["input_chains"][1] = {**record["input_chains"][1], "sequence": "BBBBBB"}
    record["input_chains"][2] = {**record["input_chains"][2], "sequence": "CCCCCC"}
    group = equivalent_placements(record, duty, primary_chain="A")
    assert group["placement_chains"] == ["A"]
    assert group["basis"] == "single_predicted_target_copy"
    assert equivalent_placements(record, None, primary_chain="A")["basis"] == "no_preparation_plan"


def test_design_pose_enumerates_placements_without_changing_the_frozen_value(tmp_path):
    pytest.importorskip("DockQ")
    duty = dossier(tmp_path)
    record = prediction(tmp_path)
    reference = backbone(tmp_path)
    result = design_dockq(record, reference, "ACDE", tmp_path, tmp_path / "dockq", dossier=duty)
    # The frozen protocol placement (prediction chain A) still misses the design pose.
    assert result["sc_dockq"] < 0.2
    assert result["sc_dockq_status"] == "EVALUATED"
    assert result["sc_dockq_placement_used"] == "A"
    assert result["sc_dockq_placement_group"]["placement_chains"] == ["A", "B", "C"]
    placements = {item["placement_chain"]: item for item in result["sc_dockq_placements"]}
    assert set(placements) == {"A", "B", "C"}
    # The existing measurement at the protocol placement is reproduced verbatim.
    assert placements["A"]["sc_dockq"] == pytest.approx(result["sc_dockq"], abs=1e-12)
    # The independently designed copy is recovered as the best placement, not the label order.
    assert result["sc_dockq_best_placement"] == "C"
    assert placements["C"]["sc_dockq"] > 0.9
    assert placements["C"]["sc_dockq_full_model"] > 0.9
    assert placements["B"]["sc_dockq"] < 0.2
    # Placement artifacts live beside, not on top of, the frozen reference files.
    assert (tmp_path / "dockq" / "dockq_reference.pdb").is_file()
    assert (tmp_path / "dockq" / "placements" / "placement_C" / "placement_C_reference.pdb").is_file()


def test_assembly_clash_count_is_measured_per_equivalent_placement(tmp_path):
    duty = dossier(tmp_path)
    record = prediction(tmp_path)
    # The assembly anchor is the protomer that the designed copy (prediction chain C) occupies.
    structure([("M", "AAAAAA", TARGET), ("N", "AAAAAA", np.asarray(TARGET) + FAR)], duty / "assembly.pdb")
    gemmi.read_structure(str(duty / "assembly.pdb")).make_mmcif_document().write_file(
        str(duty / "target_assembly_view.cif"))
    epitope = yaml.safe_load((duty / "epitopes.yaml").read_text())["epitopes"][0]
    result = assembly_backcheck(tmp_path, record, epitope, POLICY, tmp_path / "assembly", dossier=duty)
    # Frozen field keeps the protocol placement (chain A is translated away from the anchor).
    assert result["assembly_placement_used"] == "A"
    assert result["raw_assembly_clash_count"] == 0
    placements = {item["placement_chain"]: item for item in result["assembly_placements"]}
    assert set(placements) == {"A", "B", "C"}
    assert placements["A"]["raw_assembly_clash_count"] == 0
    assert placements["C"]["assembly_check_status"] == "FAIL"
    assert placements["C"]["raw_assembly_clash_count"] > 0
    assert placements["C"]["assembly_clash_count"] > placements["A"]["assembly_clash_count"]
    assert result["assembly_best_placement"] in {"A", "B"}
    # The recorded per-placement values are a measurement, not a relabel of the frozen count.
    assert placements["C"]["clash_atom_pairs_by_auth_chain"]["M"] > 0


def test_canonical_epitope_maps_a_plan_without_tool_or_hotspot_chain(tmp_path):
    pytest.importorskip("DockQ")
    duty = dossier(tmp_path)
    path = duty / "preparation_plan.json"
    plan = json.loads(path.read_text())
    plan["epitopes"][0].pop("hotspot_chain")
    plan["epitopes"][0]["target_chain"] = "R"
    path.write_text(json.dumps(plan))
    result = design_dockq(prediction(tmp_path), backbone(tmp_path), "ACDE", tmp_path,
                          tmp_path / "dockq", dossier=duty)
    assert result["sc_dockq_epitope_reference_basis"] == "epitopes.yaml.tool_chain"
    assert result["sc_dockq_placement_used"] == "A"
    assert len(result["sc_dockq_placements"]) == 3


def test_design_dockq_heteromer_uses_actual_holder_after_chain_reordering(tmp_path):
    pytest.importorskip("DockQ")
    duty = dossier(tmp_path)
    record = prediction(tmp_path)
    record["input_chains"][1]["sequence"] = "VVVVVV"
    record["input_chains"][2]["sequence"] = "CCCCCC"
    record["input_chains"] = [record["input_chains"][i] for i in (2, 0, 1, 3)]
    structure([("C", "CCCCCC", TARGET), ("A", "AAAAAA", np.asarray(TARGET) + FAR),
               ("B", "VVVVVV", np.asarray(TARGET) + FAR), ("D", "ACDE", BINDER)],
              tmp_path / "prediction.pdb")
    result = design_dockq(record, backbone(tmp_path), "ACDE", tmp_path, tmp_path / "dockq", dossier=duty)
    assert result["sc_dockq_placement_used"] == "A"
    assert result["sc_dockq_placement_group"]["primary_chain"] == "A"
    assert result["sc_dockq_placement_group"]["placement_chains"] == ["A"]
    assert len(result["sc_dockq_placements"]) == 1
    placement = result["sc_dockq_placements"][0]
    assert placement["is_protocol_placement"] is True
    assert placement["sc_dockq"] == pytest.approx(result["sc_dockq"], abs=1e-12)
