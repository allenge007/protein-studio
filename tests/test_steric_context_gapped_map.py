"""The documented S1 map of the recorded GLP1R batch has gaps and unobserved rows.

Recorded defect (S6-T1-002): ``resolve_target_chains`` failed with ``Prediction target chain B
names documented tool chain(s) A but its residue positions do not overlap that documented
mapping`` because the steric-context rows of ``chain_map.tsv`` carry no tool chain by design.
The accepted resolver repair resolves such a chain to its documented ``view_chain`` when its
declared positions equal that view's documented row set.

The existing steric-context regressions all use contiguous, fully observed mappings. The real
S1 map of this run does not look like that: the evaluated tool chain A is documented over
UniProt 24-139 with 116 rows of which only 105 are observed (the design view omits the
unmodelled positions), the steric-context view R skips the unmodelled span 339-343, and the
prediction therefore declares gapped position lists. A resolver that assumed contiguous spans
or that demanded every documented row in the prediction would re-break exactly this batch.
These tests pin the real mapping shape without changing any threshold, gate or metric.
"""
import csv

import gemmi
import numpy as np
import pytest

from src.science.scoring.metrics import resolve_target_chains

CHAIN_MAP_HEADER = ("auth_chain\tauth_seq_id\tinsertion_code\tlabel_seq_id\tuniprot_id\t"
                    "uniprot_position\tamino_acid\tpdb_residue_name\tauth_asym_id\tlabel_asym_id\t"
                    "observed\tobserved_amino_acid\tsequence_matches_uniprot\tconstruct_position\t"
                    "tool_chain\ttool_residue\tsource_pdb\tchain_role\tview_chain\n")
# Documented evaluated target: two unmodelled positions inside a gapped span.
DOCUMENTED_TARGET = [24, 25, 26, 27, 28, 29, 30]
OBSERVED_TARGET = [24, 25, 26, 29, 30]
UNOBSERVED_TARGET = [27, 28]
# Documented steric-context view: one unmodelled position inside its own span.
DOCUMENTED_STERIC = [140, 141, 142, 144, 145]
POINTS = {position: [index * 3.8, (index % 2) * 2.4, (index % 3) * 1.7]
          for index, position in enumerate(DOCUMENTED_TARGET + DOCUMENTED_STERIC)}


def structure(chains, path):
    s, m = gemmi.Structure(), gemmi.Model("1")
    for name, positions in chains:
        chain = gemmi.Chain(name)
        for position in positions:
            residue = gemmi.Residue()
            residue.name = gemmi.expand_one_letter("A", gemmi.ResidueKind.AA)
            residue.seqid = gemmi.SeqId(position, " ")
            residue.het_flag = "A"
            for atom_name, offset in [("N", [-1, 0, 0]), ("CA", [0, 0, 0]),
                                      ("C", [1, 0, 0]), ("O", [1, 1, 0])]:
                atom = gemmi.Atom()
                atom.name, atom.element = atom_name, gemmi.Element(atom_name[0])
                atom.pos = gemmi.Position(*(np.asarray(POINTS[position]) + offset))
                residue.add_atom(atom)
            chain.add_residue(residue)
        m.add_chain(chain)
    s.add_model(m)
    s.write_pdb(str(path))


def write_chain_map(dossier):
    """The recorded map shape: observed plus unobserved evaluated rows, blank steric tool chain."""
    dossier.mkdir(parents=True, exist_ok=True)
    lines = [CHAIN_MAP_HEADER]
    for index, position in enumerate(DOCUMENTED_TARGET, 1):
        observed = "False" if position in UNOBSERVED_TARGET else "True"
        lines.append(f"R\t{position}\t\t{position}\tTARGET\t{position}\tA\tALA\tR\tA\t{observed}\t"
                     f"A\tTrue\t{index}\tA\t{position}\ttarget.pdb\tevaluated_target\tA\n")
    for index, position in enumerate(DOCUMENTED_STERIC, 1):
        lines.append(f"R\t{position}\t\t{position}\tTARGET\t{position}\tA\tALA\tR\tR\tTrue\tA\tTrue"
                     f"\t{index}\t\t\ttarget.pdb\tsteric_context\tR\n")
    (dossier / "chain_map.tsv").write_text("".join(lines))


def backbone():
    """The S3 design-pose reference: tool chain A plus the steric view recorded as R."""
    chain_map = [{"target_tool_chain": "A", "target_uniprot_position": position,
                  "chain": "T", "mpnn_position": index + 1}
                 for index, position in enumerate(OBSERVED_TARGET)]
    chain_map += [{"target_tool_chain": "R", "target_uniprot_position": position,
                   "chain": "T", "mpnn_position": len(OBSERVED_TARGET) + index + 1}
                  for index, position in enumerate(DOCUMENTED_STERIC)]
    return chain_map


def prediction(tmp_path, *, steric_positions=None):
    steric_positions = list(DOCUMENTED_STERIC) if steric_positions is None else list(steric_positions)
    structure([("A", OBSERVED_TARGET), ("B", steric_positions), ("C", OBSERVED_TARGET[:4])],
              tmp_path / "prediction.pdb")
    return {"prediction_id": "gapped-record", "structure_path": "prediction.pdb", "input_chains": [
        {"id": "A", "role": "target", "source_chain": "A", "sequence": "A" * len(OBSERVED_TARGET),
         "residue_positions": list(OBSERVED_TARGET)},
        {"id": "B", "role": "target", "source_chain": "R", "sequence": "A" * len(steric_positions),
         "residue_positions": steric_positions},
        {"id": "C", "role": "binder", "sequence": "AAAA"}]}


def resolve(tmp_path):
    duty = tmp_path / "1_target_dossier"
    write_chain_map(duty)
    record = prediction(tmp_path)
    resolution = resolve_target_chains(
        record, dossier=duty, reference_chain_map=backbone(),
        structure=gemmi.read_structure(str(tmp_path / "prediction.pdb")))
    return {item["prediction_chain"]: item for item in resolution}


def test_gapped_documented_map_resolves_without_requiring_unobserved_rows(tmp_path):
    by_chain = resolve(tmp_path)
    # Unmodelled documented positions stay documented but are not demanded from the design view.
    assert by_chain["A"]["tool_chain"] == "A"
    assert by_chain["A"]["declared_positions"] == len(OBSERVED_TARGET)
    assert by_chain["A"]["documented_positions"] == len(DOCUMENTED_TARGET)
    assert by_chain["A"]["matched_positions"] == OBSERVED_TARGET
    assert by_chain["A"]["unmatched_positions"] == []
    # The steric-context view keeps its own identity, still without a tool chain.
    assert by_chain["B"]["tool_chain"] is None
    assert by_chain["B"]["basis"] == "steric_context_view_positions"
    assert by_chain["B"]["steric_context_view"] == "R"
    assert by_chain["B"]["declared_positions"] == len(DOCUMENTED_STERIC)
    assert by_chain["B"]["matched_positions"] == DOCUMENTED_STERIC
    assert by_chain["B"]["unmatched_positions"] == []
    # Documented spans are not assumed contiguous.
    with (tmp_path / "1_target_dossier" / "chain_map.tsv").open() as stream:
        documented = {int(row["uniprot_position"]) for row in csv.DictReader(stream, delimiter="\t")
                      if row["chain_role"] == "steric_context"}
    assert documented == set(DOCUMENTED_STERIC)


def test_gapped_steric_view_still_fails_closed_when_a_documented_position_is_missing(tmp_path):
    duty = tmp_path / "1_target_dossier"
    write_chain_map(duty)
    # Drop the gapped position 144: a partial view must not be accepted as the documented view.
    record = prediction(tmp_path, steric_positions=[140, 141, 142, 145])
    with pytest.raises(ValueError, match="names documented steric-context view 'R'"):
        resolve_target_chains(
            record, dossier=duty, reference_chain_map=backbone(),
            structure=gemmi.read_structure(str(tmp_path / "prediction.pdb")))
