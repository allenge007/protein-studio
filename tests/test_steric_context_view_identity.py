"""The documented steric-context identity must stay disjoint from the tool-chain identity.

Recorded defect (S6-T1-002): ``resolve_target_chains`` grouped identities only by
``tool_chain``/``tool_residue``, while ``src/target/steric_context.py`` intentionally writes
``chain_role='steric_context'`` rows with a blank ``tool_chain``. The prediction chain B
(source ``R``, UniProt 140-423) was therefore tested against tool chain ``A`` (whose
``auth_chain`` is also ``R``) and failed with
``ValueError: Prediction target chain B names documented tool chain(s) A but its residue
positions do not overlap that documented mapping``.

The accepted resolver repair resolves such a chain to its documented ``view_chain`` with
``tool_chain`` None. These tests pin the identity invariant that makes that resolution
unambiguous: a documented steric-context view is only accepted while every one of its rows
really is view-only (blank tool chain) and maps to a single physical auth chain. Contradictory
documentation fails closed instead of being silently preferred over the evaluated tool input.
No threshold, gate, scoring arithmetic, construct or frozen input is involved.
"""
import csv

import pytest

from src.science.scoring.metrics import documented_steric_context_views, resolve_target_chains

CHAIN_MAP_HEADER = ("auth_chain\tauth_seq_id\tinsertion_code\tlabel_seq_id\tuniprot_id\t"
                    "uniprot_position\tamino_acid\tpdb_residue_name\tauth_asym_id\tlabel_asym_id\t"
                    "observed\tobserved_amino_acid\tsequence_matches_uniprot\tconstruct_position\t"
                    "tool_chain\ttool_residue\tsource_pdb\tchain_role\tview_chain\n")
# Recorded S1 map shape: 116 evaluated rows are documented but only 105 are observed.
EVALUATED_DOCUMENTED = list(range(24, 140))
EVALUATED_OBSERVED = list(range(29, 130)) + list(range(136, 140))
# Recorded steric-context view: 279 rows with the unmodelled span 339-343 missing.
STERIC_DOCUMENTED = list(range(140, 339)) + list(range(344, 424))


def write_chain_map(dossier, *, steric_auth="R", steric_tool=""):
    dossier.mkdir(parents=True, exist_ok=True)
    lines = [CHAIN_MAP_HEADER]
    for index, position in enumerate(EVALUATED_DOCUMENTED, 1):
        observed = "True" if position in set(EVALUATED_OBSERVED) else "False"
        lines.append(f"R\t{position}\t\t{index}\tTARGET\t{position}\tA\tALA\tR\tA\t{observed}\t"
                     f"A\tTrue\t{index}\tA\t{position}\ttarget.pdb\tevaluated_target\tA\n")
    for index, position in enumerate(STERIC_DOCUMENTED, 1):
        lines.append(f"{steric_auth}\t{position}\t\t{index}\tTARGET\t{position}\tA\tALA\t"
                     f"{steric_auth}\tR\tTrue\tA\tTrue\t{index}\t{steric_tool}\t\t"
                     f"target.pdb\tsteric_context\tR\n")
    (dossier / "chain_map.tsv").write_text("".join(lines))


def prediction():
    """The recorded design_crop cofold: evaluated chain A plus the steric view chain B."""
    return {"prediction_id": "recorded-design-crop", "input_chains": [
        {"id": "A", "role": "target", "source_chain": "A",
         "residue_positions": list(EVALUATED_OBSERVED)},
        {"id": "B", "role": "target", "source_chain": "R",
         "residue_positions": list(STERIC_DOCUMENTED)},
        {"id": "C", "role": "binder"}]}


def test_recorded_batch_view_is_documented_view_only_with_one_auth_chain(tmp_path):
    dossier = tmp_path / "1_target_dossier"
    write_chain_map(dossier)
    views = documented_steric_context_views(dossier)
    assert set(views) == {"R"}
    assert views["R"]["auth"] == {"R"}
    assert views["R"]["uniprot"] == set(STERIC_DOCUMENTED)
    resolution = {item["prediction_chain"]: item
                  for item in resolve_target_chains(prediction(), dossier=dossier)}
    # The evaluated chain keeps tool chain A; the view chain keeps no tool chain at all.
    assert (resolution["A"]["tool_chain"], resolution["A"]["basis"]) == ("A", "tool_chain_name")
    assert resolution["B"]["tool_chain"] is None
    assert resolution["B"]["basis"] == "steric_context_view_positions"
    assert resolution["B"]["steric_context_view"] == "R"
    assert resolution["B"]["matched_positions"] == STERIC_DOCUMENTED
    assert [item["prediction_chain"] for item in resolution.values() if item["tool_chain"] == "A"] == ["A"]


def test_view_row_carrying_a_tool_chain_fails_closed(tmp_path):
    dossier = tmp_path / "1_target_dossier"
    write_chain_map(dossier, steric_tool="A")
    with pytest.raises(ValueError, match="carries tool-chain identity 'A'"):
        documented_steric_context_views(dossier)
    with pytest.raises(ValueError, match="carries tool-chain identity 'A'"):
        resolve_target_chains(prediction(), dossier=dossier)


def test_view_spanning_two_auth_chains_fails_closed(tmp_path):
    dossier = tmp_path / "1_target_dossier"
    write_chain_map(dossier)
    rows = list(csv.DictReader((dossier / "chain_map.tsv").open(), delimiter="\t"))
    rows[-1]["auth_chain"] = "S"
    with (dossier / "chain_map.tsv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="spans auth chains R, S"):
        documented_steric_context_views(dossier)


def test_non_steric_rows_do_not_create_a_view(tmp_path):
    dossier = tmp_path / "1_target_dossier"
    write_chain_map(dossier)
    rows = [row for row in csv.DictReader((dossier / "chain_map.tsv").open(), delimiter="\t")
            if row["chain_role"] == "evaluated_target"]
    with (dossier / "chain_map.tsv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    assert documented_steric_context_views(dossier) == {}
    with pytest.raises(ValueError, match="do not overlap that documented mapping"):
        resolve_target_chains(prediction(), dossier=dossier)


def test_missing_dossier_documents_no_view(tmp_path):
    assert documented_steric_context_views(tmp_path / "absent") == {}
    assert documented_steric_context_views(None) == {}
