"""A full-construct prediction chain may carry the documented steric view plus flanks.

Recorded defect: ``src/scoring/metrics.py::resolve_target_chains`` required the mapped
position set of a chain naming an S1 steric-context view to be *exactly* equal to that view's
documented UniProt rows. On the T2 / ``campaign_full`` tier S5 records the campaign
``target_input.json`` chain id as ``source_chain`` and carries the whole construct for every
protomer, so a chain whose source name collides with a steric view name was rejected with
``ValueError: ... 180 mapped positions do not equal that view's 164 documented UniProt
positions`` even though it fully contains the view.

These tests pin the containment rule and its fail-closed boundary: the documented view is
accepted when its positions are a subset of the prediction chain's mapped positions, the
surplus positions are recorded (never dropped silently), and a chain that only partially
covers or does not cover the documented view still raises. No threshold, gate, scoring
arithmetic or frozen input is involved.
"""
import gemmi
import numpy as np
import pytest

from src.science.scoring.metrics import resolve_target_chains

CHAIN_MAP_HEADER = ("auth_chain\tauth_seq_id\tinsertion_code\tlabel_seq_id\tuniprot_id\t"
                    "uniprot_position\tamino_acid\tpdb_residue_name\tauth_asym_id\tlabel_asym_id\t"
                    "observed\tobserved_amino_acid\tsequence_matches_uniprot\tconstruct_position\t"
                    "tool_chain\ttool_residue\tsource_pdb\tchain_role\tview_chain\n")
TARGET = [[i * 3.8, (i % 2) * 2.4, (i % 3) * 1.7] for i in range(3)]
CONTEXT = [[10 + i * 3.4, 12 + (i % 2) * 2.1, -6 + (i % 3) * 1.3] for i in range(6)]
BINDER = [[i * 3.8, 4 + (i % 2) * 0.3, 0] for i in range(4)]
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


def write_chain_map(dossier):
    dossier.mkdir(parents=True, exist_ok=True)
    lines = [CHAIN_MAP_HEADER]
    for index, position in enumerate(EVALUATED_POSITIONS, 1):
        lines.append(f"R\t{position}\t\t{index}\tTARGET\t{position}\tA\tALA\tR\tA\tTrue\tA\tTrue"
                     f"\t{index}\tA\t{position}\ttarget.pdb\tevaluated_target\tA\n")
    for index, position in enumerate(STERIC_POSITIONS, 1):
        lines.append(f"R\t{position}\t\t{index}\tTARGET\t{position}\tA\tALA\tR\tR\tTrue\tA\tTrue"
                     f"\t{index}\t\t\ttarget.pdb\tsteric_context\tR\n")
    (dossier / "chain_map.tsv").write_text("".join(lines))


def prediction(tmp_path, steric_positions, context_residues):
    write_chain_map(tmp_path / "1_target_dossier")
    structure([("A", "AAA", TARGET), ("B", "A" * context_residues, CONTEXT[:context_residues]),
               ("C", "ACDE", BINDER)], tmp_path / "prediction.pdb")
    record = {"prediction_id": "full-construct", "structure_path": "prediction.pdb", "input_chains": [
        {"id": "A", "role": "target", "source_chain": "R", "sequence": "AAA",
         "residue_positions": EVALUATED_POSITIONS},
        {"id": "B", "role": "target", "source_chain": "R", "sequence": "A" * context_residues,
         "residue_positions": list(steric_positions)},
        {"id": "C", "role": "binder", "sequence": "ACDE"}]}
    return record


def resolve(tmp_path, record):
    return resolve_target_chains(
        record, dossier=tmp_path / "1_target_dossier",
        structure=gemmi.read_structure(str(tmp_path / "prediction.pdb")))


def test_full_construct_chain_resolves_to_the_documented_view_with_a_recorded_surplus(tmp_path):
    # 18 and 19 are construct positions S1 never observed; 20-23 are the documented view.
    record = prediction(tmp_path, [18, 19, 20, 21, 22, 23], 6)
    by_chain = {item["prediction_chain"]: item for item in resolve(tmp_path, record)}
    record_b = by_chain["B"]
    assert record_b["tool_chain"] is None
    assert record_b["basis"] == "steric_context_view_positions"
    assert record_b["steric_context_view"] == "R"
    assert record_b["declared_positions"] == 6
    assert record_b["matched_positions"] == STERIC_POSITIONS
    assert record_b["unmatched_positions"] == [18, 19]
    assert record_b["documented_positions"] == 4
    # The evaluated target keeps its unique tool chain, so the alignment anchor is unchanged.
    assert (by_chain["A"]["tool_chain"], by_chain["A"]["basis"]) == ("A", "auth_chain_map")


def test_exact_view_positions_still_resolve_without_a_surplus(tmp_path):
    record = prediction(tmp_path, STERIC_POSITIONS, 4)
    by_chain = {item["prediction_chain"]: item for item in resolve(tmp_path, record)}
    assert by_chain["B"]["steric_context_view"] == "R"
    assert by_chain["B"]["unmatched_positions"] == []
    assert by_chain["B"]["matched_positions"] == STERIC_POSITIONS


def test_a_chain_that_does_not_cover_the_whole_view_still_fails_closed(tmp_path):
    record = prediction(tmp_path, [20, 21, 22], 3)
    with pytest.raises(ValueError, match="names documented steric-context view 'R'"):
        resolve(tmp_path, record)


def test_a_disjoint_chain_naming_the_view_still_fails_closed(tmp_path):
    record = prediction(tmp_path, [30, 31, 32], 3)
    with pytest.raises(ValueError, match="do not cover that view's 4 documented UniProt positions"):
        resolve(tmp_path, record)
