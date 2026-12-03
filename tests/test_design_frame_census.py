"""Focused regressions for the target-view atom-scope declaration.

The recorded defect: the S2 design frame carries only N,CA,C,O per target
residue, but the s2 design-frame census and the ``s2_epitope_contacts_v2``
convention name their atom set ``heavy_atom (element not H or D)``, so
declared-patch minima on the frame are backbone-atom minima and understate
side-chain proximity (5.893/6.623/6.157 A vs 3.610/3.907/2.942 A on the frozen
full-atom view for A120/A122/A123 of c81f4eee).  These tests are additive:

* the emitted frame and the frozen view declare their actual atom set per
  chain (``target_view_atom_scope_v1``);
* the S0 design-frame census declares its ruling atom set per scope, preserves
  both recorded readings, and fails closed on identity/RMSD problems;
* the frozen ``s2_epitope_contacts_v2`` measurement declares the measured
  target atom set without changing any existing field or verdict.

No test here rewrites a frozen measurement or a scoring threshold.
"""
import hashlib
import json
from pathlib import Path

import gemmi
import numpy as np
import pytest

from src.science.target.design_frame_census import (
    CensusError,
    find_records,
    run_census,
)
from src.science.target.epitope_contacts import (
    chain_atom_scope,
    measure_backbone,
    residue_atom_names,
)
from src.science.target.prepare import write_atom_scope_declaration

WORKSPACE = Path(__file__).resolve().parents[1] / "workspaces/changjiang_2026/changjiang_2026"
RUN_2026_11_20 = WORKSPACE / "TL1A/2026-11-20_09"
TASK_S2_002 = RUN_2026_11_20 / "2_subagent_tasks/S2-002"
FROZEN_VIEW = WORKSPACE / "TL1A/2026-11-22_04/1_target_dossier/target_design_view.pdb"
BACKBONE_ID = "c81f4eee-973f-57fa-89bf-c793084ed420"
REFERENCE_VIEW_SHA = "1bff08716a87c27829b99af2c95dc8714d6ab193b7b0c74db81dd4fe655c515a"


def _resolve_epitope(run):
    import yaml
    entries = yaml.safe_load((run / "1_target_dossier/epitopes.yaml").read_text())["epitopes"]
    return {entry["epitope_id"]: entry for entry in entries}


def _one_residue_chain(names, position=1, amino_acid="GLY", atoms=("N", "CA", "C", "O")):
    chain = gemmi.Chain("A")
    residue = gemmi.Residue()
    residue.name = amino_acid
    residue.seqid = gemmi.SeqId(position, " ")
    residue.het_flag = "A"
    for index, name in enumerate(atoms):
        atom = gemmi.Atom()
        atom.name = name
        if name == "N":
            atom.element = gemmi.Element("N")
        elif name in ("H", "D") or name.startswith("H"):
            atom.element = gemmi.Element(name[:1])
        else:
            atom.element = gemmi.Element("C")
        atom.pos = gemmi.Position(index, 0, 0)
        residue.add_atom(atom)
    chain.add_residue(residue)
    return chain


def test_atom_scope_classifier_distinguishes_backbone_only_full_and_mixed():
    backbone = _one_residue_chain([], amino_acid="GLU", atoms=("N", "CA", "C", "O"))
    assert chain_atom_scope(backbone)["kind"] == "backbone_only_N_CA_C_O"

    full = _one_residue_chain([], amino_acid="GLU",
                              atoms=("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"))
    assert chain_atom_scope(full)["kind"] == "all_heavy_atoms"
    assert chain_atom_scope(full)["atom_names_per_residue"]["1"] == [
        "C", "CA", "CB", "CD", "CG", "N", "O", "OE1", "OE2"]

    # The empty-shell defect: two occurrences of the same residue name disagree.
    chain = gemmi.Chain("A")
    for position, atoms in ((1, ("N", "CA", "C", "O")),
                            (2, ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"))):
        residue = gemmi.Residue()
        residue.name = "GLU"
        residue.seqid = gemmi.SeqId(position, " ")
        residue.het_flag = "A"
        for index, name in enumerate(atoms):
            atom = gemmi.Atom()
            atom.name = name
            atom.element = gemmi.Element("C" if name != "N" else "N")
            atom.pos = gemmi.Position(index, position, 0)
            residue.add_atom(atom)
        chain.add_residue(residue)
    scope = chain_atom_scope(chain)
    assert scope["kind"] == "mixed_heavy_atom_sets"
    assert scope["incomplete_residues"] == ["1"]


def test_residue_atom_names_excludes_hydrogen_deuterium():
    chain = _one_residue_chain([], atoms=("N", "CA", "HA", "D"))
    assert list(residue_atom_names(chain[0])) == ["CA", "N"]


def test_atom_scope_declaration_pins_frozen_view_file(tmp_path):
    if not FROZEN_VIEW.exists():
        pytest.skip("frozen TL1A design view not available in this workspace")
    import shutil
    view_copy = tmp_path / "target_design_view.pdb"
    shutil.copyfile(FROZEN_VIEW, view_copy)
    chains = [(chain.name, chain) for chain in gemmi.read_structure(str(view_copy))[0]]
    declaration = write_atom_scope_declaration(view_copy, chains)
    assert declaration["contract"] == "design_view_atom_scope_v1"
    assert declaration["view_sha256"] == REFERENCE_VIEW_SHA
    assert declaration["chains"]["A"]["kind"] == "all_heavy_atoms"
    assert (tmp_path / "target_design_view.atom_scope.json").exists()


def test_census_reproduces_recorded_ridge_readings_on_real_frame():
    if not (TASK_S2_002 / "backbones.json").exists() or not FROZEN_VIEW.exists():
        pytest.skip("recorded TL1A S2 batch / frozen view not available in this workspace")
    records = [r for r in find_records(RUN_2026_11_20, TASK_S2_002)
               if r.get("parent_backbone_id") == BACKBONE_ID]
    assert len(records) == 1
    document = run_census(RUN_2026_11_20, TASK_S2_002, records, FROZEN_VIEW,
                          RUN_2026_11_20 / "1_target_dossier/epitopes.yaml",
                          direction_id="direction-b09936d0ee622779",
                          task_key="abf6e90a-dfb0-4bfa-b062-2dc10b620164:S0-001")
    assert document["status"] == "MEASURED"
    assert document["registered_target_view"]["sha256"] == REFERENCE_VIEW_SHA
    record = document["backbones"][0]

    assert record["atom_scope"]["posed_target"]["A"]["kind"] == "backbone_only_N_CA_C_O"
    assert record["atom_scope"]["reference_view"]["A"]["kind"] == "all_heavy_atoms"
    reconciliation = record["atom_scope"]["scope_reconciliation"]
    assert reconciliation["posed_kind"] == "backbone_only_N_CA_C_O"
    assert reconciliation["reference_kind"] == "all_heavy_atoms"

    registration = record["registration"]
    assert registration["per_copy"]["A"]["matched_ca"] == 164
    assert registration["per_copy"]["A"]["rmsd_A"] == pytest.approx(0.0808, abs=1e-3)
    assert registration["per_copy"]["A"]["det"] > 0
    assert registration["whole_trimer"]["matched_ca"] == 492
    assert registration["whole_trimer"]["rmsd_A"] == pytest.approx(0.0808, abs=1e-3)

    both = record["declared_patch"]["scopes"]
    expected_backbone = {"120": 5.893380523943792, "122": 6.622952438301215,
                         "123": 6.1573733036092575}
    for uni, value in expected_backbone.items():
        assert both["backbone_only"]["per_residue_minima_A"][uni] == pytest.approx(value, abs=1e-3)
    expected_heavy = {"120": 3.610274698648988, "122": 3.906569005601792,
                      "123": 2.941982834430687}
    for uni, value in expected_heavy.items():
        assert both["all_target_heavy_atom"]["per_residue_minima_A"][uni] == pytest.approx(value, abs=1e-3)

    assert both["backbone_only"]["contacts_lt_4.5A"] == []
    assert both["backbone_only"]["at_least_2_declared_hotspots_lt_4.5A"] is False
    assert both["all_target_heavy_atom"]["hotspot_contacts_lt_4.5A"] == [120, 122, 123]
    assert both["all_target_heavy_atom"]["at_least_2_declared_hotspots_lt_4.5A"] is True

    rulings = {ruling["scope"]: ruling for ruling in record["ruling"]}
    assert set(rulings) == {"backbone_only", "all_target_heavy_atom"}
    assert rulings["all_target_heavy_atom"]["reading"] == "fixed-view registration"
    assert rulings["backbone_only"]["reading"] == "raw-coordinate audit"
    assert "All heavy atoms (element not H or D)" in rulings["all_target_heavy_atom"]["declared_atom_set"]

    clearance = record["sibling_copy_clearance"]
    assert set(clearance) == {"B", "C"}
    assert clearance["B"]["all_binder_clearance_A"] > 0
    assert clearance["C"]["all_binder_clearance_A"] > 0
    assert clearance["B"]["all_binder_clearance_A"] < clearance["C"]["all_binder_clearance_A"]

    emitted = record["emitted_input"]
    assert emitted["contig"] == "A88-251/0 C88-251/0 B88-251/0 60-60"
    assert emitted["hotspots"] == ["A120", "A122", "A123"]
    assert emitted["seed"] == 558158764
    assert emitted["prepared_target_sha256"].startswith("de69ad6fb27bf0da0dae427e7ecba1")
    assert emitted["mask"]["mask_1d"]["length"] == 552


def test_census_fails_closed_when_reference_view_is_incomplete(tmp_path):
    if not FROZEN_VIEW.exists():
        pytest.skip("frozen TL1A design view not available in this workspace")
    model = gemmi.read_structure(str(FROZEN_VIEW))[0]
    chain_a = model["A"]
    for index, residue in enumerate(list(chain_a)):
        if int(residue.seqid.num) == 120:
            del chain_a[index]
            break
    broken = tmp_path / "broken_view.pdb"
    broken_structure = gemmi.Structure()
    broken_structure.add_model(model)
    broken_structure.write_pdb(str(broken))
    records = [r for r in find_records(RUN_2026_11_20, TASK_S2_002)
               if r.get("parent_backbone_id") == BACKBONE_ID]
    with pytest.raises(CensusError, match="missing from"):
        run_census(RUN_2026_11_20, TASK_S2_002, records, broken,
                   RUN_2026_11_20 / "1_target_dossier/epitopes.yaml")


def test_v2_measurement_declares_target_scope_and_keeps_frozen_fields():
    if not (TASK_S2_002 / "epitope_contacts.json").exists():
        pytest.skip("recorded s2 measurement not available in this workspace")
    frozen = json.loads((TASK_S2_002 / "epitope_contacts.json").read_text())
    frozen_doc = next(doc for doc in frozen["backbones"]
                      if doc["backbone"]["parent_backbone_id"] == BACKBONE_ID)
    records = [r for r in find_records(RUN_2026_11_20, TASK_S2_002)
               if r.get("parent_backbone_id") == BACKBONE_ID]
    epitope = _resolve_epitope(RUN_2026_11_20)[records[0]["epitope_id"]]
    measurement = measure_backbone(RUN_2026_11_20 / records[0]["mpnn_pdb"], records[0], epitope)
    assert measurement["status"] == "MEASURED"
    assert measurement["convention"]["target_atom_scope"]["A"]["kind"] == "backbone_only_N_CA_C_O"
    assert measurement["convention"]["binder_atom_scope"]["kind"] in (
        "backbone_only_N_CA_C_O", "mixed_heavy_atom_sets")
    assert measurement["inputs"] == frozen_doc["inputs"]
    assert measurement["backbone"] == frozen_doc["backbone"]
    assert measurement["mapping"] == frozen_doc["mapping"]
    assert measurement["contacts"] == frozen_doc["contacts"]
    assert measurement["min_heavy_atom_distance_A"] == frozen_doc["min_heavy_atom_distance_A"]
    assert measurement["convention"]["atoms"] == "heavy_atom (element not H or D)"
    assert "backbone-atom minimum" in measurement["limits"][-1]
    # The frozen document predates the declaration: it must stay untouched.
    assert "target_atom_scope" not in frozen_doc["convention"]