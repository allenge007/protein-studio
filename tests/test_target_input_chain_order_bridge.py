"""Full-tier campaign chain ids must resolve to the recorded design-pose protomer.

The recorded TNFA S6-T2 failure: S5 full-tier predictions record ``source_chain`` as the
campaign ``target_input.json`` chain id (A/B/C), while the S2 design pose and S1 chain map
name the same protomers A/B/S. Chain C then matched the auth-chain map of the evaluated
anchor (auth C -> tool A) and collided with prediction chain A. These tests pin the
source-backed bridge: full-tier order is the design-pose order, but an existing auth-chain
identity is never replaced.
"""
from src.science.scoring.metrics import resolve_target_chains

HEADER = ("auth_chain\tauth_seq_id\tinsertion_code\tlabel_seq_id\tuniprot_id\tuniprot_position\t"
          "amino_acid\tpdb_residue_name\tauth_asym_id\tlabel_asym_id\tobserved\t"
          "observed_amino_acid\tsequence_matches_uniprot\tconstruct_position\ttool_chain\t"
          "tool_residue\tsource_pdb\tchain_role\tview_chain\n")
POSITIONS = list(range(10, 16))


def write_dossier(path, rows):
    path.mkdir(parents=True, exist_ok=True)
    lines = [HEADER]
    for tool, auth, positions, role, view in rows:
        for index, position in enumerate(positions, 1):
            lines.append(f"{auth}\t{position}\t\t{index}\tTARGET\t{position}\tA\tALA\t{auth}\t"
                         f"{tool or auth}\tTrue\tA\tTrue\t{index}\t{tool or ''}\t{position if tool else ''}\ttarget.pdb\t"
                         f"{role}\t{view}\n")
    (path / "chain_map.tsv").write_text("".join(lines))


def write_target_input(path, ids):
    import json
    path.write_text(json.dumps({"uniprot_id": "TARGET", "residue_range": [POSITIONS[0], POSITIONS[-1]],
                                "chains": [{"id": name, "sequence": "AAAAAA", "msa": "target_cached.a3m"}
                                           for name in ids]}))


def reference_map(order):
    return [{"target_tool_chain": tool, "target_uniprot_position": position,
             "chain": "T", "mpnn_position": index + 1}
            for index, position in enumerate(POSITIONS) for tool in order]


def prediction(ids):
    return {"prediction_id": "p", "target_scope": "campaign_full", "input_chains": [
        {"id": name, "role": "target", "source_chain": name, "sequence": "AAAAAA",
         "residue_positions": POSITIONS} for name in ids]}


def test_full_tier_campaign_chain_c_resolves_to_documented_steric_view(tmp_path):
    dossier = tmp_path / "1_target_dossier"
    write_dossier(dossier, [("A", "C", POSITIONS, "evaluated_target", "A"),
                            ("B", "B", POSITIONS, "design_context", "B"),
                            (None, "A", POSITIONS, "steric_context", "S")])
    write_target_input(dossier / "target_input.json", ["A", "B", "C"])
    records = resolve_target_chains(prediction(["A", "B", "C"]), dossier=dossier,
                                     reference_chain_map=reference_map(["A", "B", "S"]))
    assert [(item["prediction_chain"], item["tool_chain"], item["steric_context_view"])
            for item in records] == [("A", "A", None), ("B", "B", None), ("C", None, "S")]
    bridge = records[2]
    assert bridge["auth_chain"] == "C"
    assert bridge["target_input_chain"] == "C"
    assert bridge["target_input_order_design_chain"] == "S"
    assert bridge["basis"] == "steric_context_view_positions"


def test_auth_chain_identity_is_not_replaced_by_positional_order(tmp_path):
    dossier = tmp_path / "1_target_dossier"
    write_dossier(dossier, [("A", "R", POSITIONS, "evaluated_target", "A")])
    write_target_input(dossier / "target_input.json", ["R"])
    records = resolve_target_chains(prediction(["R"]), dossier=dossier,
                                     reference_chain_map=reference_map(["A"]))
    assert records[0]["tool_chain"] == "A"
    assert records[0]["basis"] == "auth_chain_map"
    assert "target_input_chain" not in records[0]


def test_resolution_without_reference_map_uses_the_s1_view_order(tmp_path):
    # geometry.assembly_target_chain resolves with the dossier only; the bridge must not
    # depend on the design-pose reference map being passed in.
    dossier = tmp_path / "1_target_dossier"
    write_dossier(dossier, [("A", "C", POSITIONS, "evaluated_target", "A"),
                            ("B", "B", POSITIONS, "design_context", "B"),
                            (None, "A", POSITIONS, "steric_context", "S")])
    write_target_input(dossier / "target_input.json", ["A", "B", "C"])
    records = resolve_target_chains(prediction(["A", "B", "C"]), dossier=dossier)
    assert [(item["prediction_chain"], item["tool_chain"], item["steric_context_view"])
            for item in records] == [("A", "A", None), ("B", "B", None), ("C", None, "S")]
