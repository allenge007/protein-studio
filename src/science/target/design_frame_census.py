"""S0 design-frame census: register a recorded S2 design frame against the frozen
full-atom target view and report declared-patch minima with their atom scope.

The S0 scientist accepts an epitope registration by reading two numbers off the
same design frame: the fixed-view all-atom registration and the raw-coordinate
distance audit.  For frame ``c81f4eee`` in the TL1A run ``2026-11-20_09`` those
two readings came back inconsistent (3/3 declared ridge residues < 4.5 A versus
5.893 / 6.623 / 6.157 A), until R-002 showed the difference is an atom-set
scope: the emitted design frame carries only N,CA,C,O per residue, so its
'heavy-atom' declared-patch minima are backbone-atom minima (3.610 / 3.907 /
2.942 A on the full-atom view after the 0.0808 A identity registration).

This census is the deterministic instrument for that acceptance step.  For each
backbone record it:

* records the emitted generator input (prepared-target sha256, contig naming
  every protomer, hotspot set, seed, design-mask pin) so the frame can never be
  read without knowing which target atoms it carries;
* declares the actual atom set of the emitted frame and of the frozen reference
  view per chain (``target_view_atom_scope_v1``);
* registers every protomer copy onto its same-lettered view chain by
  per-copy identity Kabsch fit and fails closed on mismatched identity,
  improper rotation or an over-tolerance RMSD;
* reports declared-patch minima on the anchor copy at *both* scopes -- the
  emitted backbone-only frame and the frozen full-atom view -- with per-residue
  values, contact counts and the ``at_least_2_declared_hotspots_lt_4.5A`` field
  for each, so the ruling is a declared field rather than a re-derived argument;
* reports per-copy clearance to every non-anchor copy (B, C) as separate
  numbers, under the copy's own fit and under the anchor fit.

The census never gates, never rewrites a frozen measurement and never adds a
contact-free or binding claim: it only measures and declares.  Its output is
additive evidence for the S0 dossier, separate from the recorded ``s2_epitope
_contacts_v2`` document and from any future policy window.

Usage::

    python -m src.target.design_frame_census \
        --run <run path> --task-id S2-002 \
        --target-view <frozen full-atom design view .pdb> \
        --out <report.json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import OrderedDict
from pathlib import Path

import gemmi
import numpy as np
import yaml

from .epitope_contacts import (
    CONTACT_CUTOFF_A,
    _heavy_atoms,
    _protein_residues,
    _residue_key,
    chain_atom_scope,
    file_sha256,
)
from ..scoring.metrics import rigid_fit

CONTRACT = "s0_design_frame_census_v1"
BACKBONE_ONLY_SCOPE = "backbone_only"
ALL_HEAVY_SCOPE = "all_target_heavy_atom"
DEFAULT_PLACEMENT_TOLERANCE_A = 0.5

STANDARD_LIMITS = [
    "A census registration is not a binding, affinity, specificity or experimental result.",
    "The census never gates: it does not accept or reject a backbone, and it does not rewrite any frozen measurement or verdict.",
    "Contacts are geometric minima on one generator pose; later cofold predictions can contact the same epitope even when this pose does not.",
    "Glycans are not evaluated by this census; assembly/glycan back-checks stay with the S1 preparation and S6 records.",
]


class CensusError(ValueError):
    """The census cannot be computed honestly: fail closed, never guess."""


def _residue_view_key(residue):
    return _residue_key(residue)


def _pose_residue_by_position(residues):
    return {int(r.seqid.num): r for r in residues}


def _view_residues_by_number(chain):
    return {int(r.seqid.num): r for r in chain}


def _atoms_xyz(atoms):
    return np.array([[atom.pos.x, atom.pos.y, atom.pos.z] for atom in atoms], dtype=float)


def _ca_xyz(residue):
    return _atoms_xyz([residue.find_atom("CA", "*")])


def _heavy_xyz(residue):
    return _atoms_xyz(_heavy_atoms(residue))


def _mask_summary(mask):
    if mask is None:
        return None
    values = np.asarray(mask)
    return {"length": int(values.size),
            "true_count": int(np.count_nonzero(values)),
            "digest": hashlib.sha256(values.tobytes()).hexdigest()}


def _load_epitopes(path):
    if path is None or not Path(path).exists():
        return {}
    with Path(path).open() as stream:
        data = yaml.safe_load(stream) or {}
    entries = data.get("epitopes", data)
    if isinstance(entries, dict):
        return entries
    return {entry["epitope_id"]: entry for entry in entries if entry.get("epitope_id")}

def _epitope_for(record, epitopes, declared_residues, hotspots, anchor_chain):
    entry = epitopes.get(record.get("epitope_id"))
    if entry is None:
        if not declared_residues:
            raise CensusError(
                f"No epitope entry {record.get('epitope_id')!r} in the dossier and no --declared-residues override")
        return {"uniprot_residues": declared_residues,
                "hotspots_uniprot": hotspots, "tool_chain": anchor_chain}
    residues = sorted(entry.get("uniprot_residues") or declared_residues or [])
    if not residues:
        raise CensusError(f"Epitope {record.get('epitope_id')!r} declares no uniprot_residues")
    chain = entry.get("hotspot_chain") or entry.get("tool_chain") or anchor_chain
    return {"uniprot_residues": residues,
            "hotspots_uniprot": sorted(entry.get("hotspots_uniprot") or hotspots or []),
            "tool_chain": chain}


def _target_rows(record, binder_chain):
    rows = [r for r in record.get("chain_map", []) if r.get("chain") != binder_chain]
    if not rows:
        raise CensusError("Backbone record has no target chain_map rows")
    by_label = OrderedDict()
    for row in rows:
        by_label.setdefault(row.get("target_tool_chain"), []).append(row)
    return by_label


def _rows_for_label(by_label, label):
    rows = by_label.get(label)
    if not rows:
        raise CensusError(f"No chain_map rows for protomer copy {label!r}")
    return rows


def _matched_coordinates(pose_chain, pose_residues, view_chain, view_by_number, rows):
    mobile, fixed, identity = [], [], []
    for row in rows:
        pos = int(row["mpnn_position"])
        uni = int(row["target_uniprot_position"])
        pose_res = next((r for r in pose_residues if int(r.seqid.num) == pos), None)
        view_res = view_by_number.get(uni)
        if pose_res is None or view_res is None:
            raise CensusError(
                f"Identity mismatch: mpnn position {pos} (UniProt {uni}) missing from "
                f"pose chain {pose_chain.name} or view chain {view_chain.name}")
        pose_ca = pose_res.find_atom("CA", "*")
        view_ca = view_res.find_atom("CA", "*")
        if not pose_ca or not view_ca:
            raise CensusError(f"Residue {uni} (pose {pos}) lacks a C-alpha for registration")
        if pose_res.name != view_res.name:
            raise CensusError(
                f"Identity mismatch at UniProt {uni}: pose {pose_res.name} vs view {view_res.name}")
        mobile.append([pose_ca.pos.x, pose_ca.pos.y, pose_ca.pos.z])
        fixed.append([view_ca.pos.x, view_ca.pos.y, view_ca.pos.z])
        identity.append((pos, uni, pose_res.name))
    return (np.array(mobile, dtype=float), np.array(fixed, dtype=float), identity)


def _register(mobile, fixed, tolerance):
    if len(mobile) < 3:
        raise CensusError("Fewer than three matched C-alpha atoms; census aborted")
    rotation, shift, rmsd = rigid_fit(mobile, fixed)
    det = float(np.linalg.det(rotation))
    if det <= 0:
        raise CensusError(f"Improper rotation (det {det:.4f}); census aborted")
    if rmsd > tolerance:
        raise CensusError(
            f"Registration RMSD {rmsd:.4f} A exceeds tolerance {tolerance:.2f} A; refusing to read a non-identity frame")
    max_dev = float(np.max(np.abs((mobile @ rotation + shift) - fixed)))
    return {"rotation": rotation, "shift": shift, "rmsd_A": rmsd,
            "det": det, "max_deviation_A": max_dev, "matched_ca": int(len(mobile))}


def _place(xyz, fit):
    return xyz @ fit["rotation"] + fit["shift"]


def _residue_minima(target_residues, binder_xyz, identities=None):
    """Per-residue minimum distances from each target residue's heavy atoms to the binder.

    ``identities`` names the reported key per residue (usually the UniProt
    position); otherwise the residue's own seqid number is used.
    """
    minima = {}
    for index, residue in enumerate(target_residues):
        target_xyz = _heavy_xyz(residue)
        if len(target_xyz) == 0:
            continue
        d = np.sqrt(np.sum((target_xyz[:, None, :] - binder_xyz[None, :, :]) ** 2, axis=2))
        key = str(identities[index]) if identities is not None else str(_residue_key(residue)[0])
        minima[key] = float(d.min())
    return minima


def _below_cutoff(minima, declared, cutoff):
    return [int(u) for u in declared if float(minima.get(str(u), np.inf)) < cutoff]


def _at_least_two_hotspots(minima, hotspots, cutoff):
    return len([u for u in hotspots if float(minima.get(str(u), np.inf)) < cutoff]) >= 2


def census_backbone(run, task_directory, record, target_view_path, epitopes,
                    declared_residues=None, hotspots=None, anchor_chain="A",
                    cutoff=CONTACT_CUTOFF_A, tolerance=DEFAULT_PLACEMENT_TOLERANCE_A):
    """One backbone's design-frame census.  Raises CensusError instead of guessing."""
    run = Path(run)
    task_directory = Path(task_directory)
    mpnn_pdb = run / record.get("mpnn_pdb", "")
    if not mpnn_pdb.exists():
        raise CensusError(f"Design frame missing: {mpnn_pdb}")
    pose = gemmi.read_structure(str(mpnn_pdb))[0]
    view = gemmi.read_structure(str(target_view_path))[0]
    pose_chains = {chain.name: chain for chain in pose}
    view_chains = {chain.name: chain for chain in view}

    binder_chain = record.get("binder_chain", "D")
    if binder_chain not in pose_chains:
        raise CensusError(f"Binder chain {binder_chain!r} missing from {mpnn_pdb}")

    epitope = _epitope_for(record, epitopes, declared_residues, hotspots, anchor_chain)
    declared = epitope["uniprot_residues"]
    hotspot_set = sorted(epitope.get("hotspots_uniprot") or [])
    anchor = epitope.get("tool_chain") or anchor_chain

    by_label = _target_rows(record, binder_chain)
    labels = list(by_label)
    if anchor not in labels:
        raise CensusError(f"Anchor protomer copy {anchor!r} not present in {labels}")

    # --- atom-scope declarations -------------------------------------------
    posed_target_scope = {name: chain_atom_scope(chain)
                          for name, chain in pose_chains.items() if name != binder_chain}
    posed_binder_scope = chain_atom_scope(pose_chains[binder_chain])
    reference_scope = {name: chain_atom_scope(chain) for name, chain in view_chains.items()
                       if name in labels or name == binder_chain}

    # --- emitted generator input ------------------------------------------
    emitted_input = _emitted_input(run, task_directory, record, mpnn_pdb)

    # --- registration ------------------------------------------------------
    registrations = OrderedDict()
    fits = OrderedDict()
    all_mobile, all_fixed = [], []
    for label in labels:
        rows = _rows_for_label(by_label, label)
        pose_chain = pose_chains.get(rows[0].get("chain"))
        if pose_chain is None:
            raise CensusError(f"Pose chain {rows[0].get('chain')!r} (copy {label}) missing")
        view_chain = view_chains.get(label)
        if view_chain is None:
            raise CensusError(f"View chain {label!r} missing from {target_view_path}")
        mobile, fixed, identity = _matched_coordinates(
            pose_chain, _protein_residues(pose_chain), view_chain,
            _view_residues_by_number(view_chain), rows)
        fit = _register(mobile, fixed, tolerance)
        fits[label] = fit
        registrations[label] = {
            "pose_chain": pose_chain.name, "view_chain": label,
            "matched_ca": fit["matched_ca"], "rmsd_A": fit["rmsd_A"],
            "det": fit["det"], "max_deviation_A": fit["max_deviation_A"],
            "amino_acid_mismatches": 0}
        all_mobile.append(mobile)
        all_fixed.append(fixed)
    trimer = _register(np.vstack(all_mobile), np.vstack(all_fixed), tolerance)

    # --- binder atom sets --------------------------------------------------
    binder_residues = _protein_residues(pose_chains[binder_chain])
    design_positions = sorted(set(int(p) for p in (record.get("design_positions") or [])))
    design_residues = [r for r in binder_residues
                       if int(r.seqid.num) in set(design_positions)]
    if not design_residues:
        raise CensusError("Backbone record declares no design positions")
    binder_all = _atoms_xyz([a for r in binder_residues for a in _heavy_atoms(r)])
    binder_design = _atoms_xyz([a for r in design_residues for a in _heavy_atoms(r)])

    # --- anchor declared-patch readings ------------------------------------
    anchor_rows = _rows_for_label(by_label, anchor)
    anchor_label_rows = anchor_rows
    anchor_pose_chain = pose_chains.get(anchor_rows[0].get("chain"))
    anchor_view_chain = view_chains[anchor]
    pose_residues = {int(r.seqid.num): r for r in _protein_residues(anchor_pose_chain)}
    view_residues = _view_residues_by_number(anchor_view_chain)
    mpnn_to_uniprot = {int(r["mpnn_position"]): int(r["target_uniprot_position"])
                       for r in anchor_label_rows}
    anchor_pose_residues = []
    anchor_view_residues = []
    for uni in declared:
        mpnn = [k for k, v in mpnn_to_uniprot.items() if v == uni]
        if not mpnn or mpnn[0] not in pose_residues:
            raise CensusError(f"Declared residue {uni} has no pose residue on the anchor copy")
        anchor_pose_residues.append(pose_residues[mpnn[0]])
        if uni not in view_residues:
            raise CensusError(f"Declared residue {uni} missing from the frozen view chain {anchor}")
        anchor_view_residues.append(view_residues[uni])

    backbone_scope = OrderedDict()
    # backbone-only scope: same emitted frame, no fit, the raw-coordinate audit reading.
    backbone_minima = _residue_minima(anchor_pose_residues, binder_design, identities=declared)
    backbone_scope[BACKBONE_ONLY_SCOPE] = _scope_reading(
        "Backbone atoms N,CA,C,O carried by the emitted design frame "
        "(anchor protomer copy, emitted coordinates, no fit applied)",
        declared, hotspots_set=hotspot_set, minima=backbone_minima, cutoff=cutoff)
    # all-target-heavy-atom scope: frozen full-atom view after the anchor identity placement.
    anchor_fit = fits[anchor]
    placed_design = _place(binder_design, anchor_fit)
    heavy_minima = _residue_minima(anchor_view_residues, placed_design, identities=declared)
    backbone_scope[ALL_HEAVY_SCOPE] = _scope_reading(
        "All heavy atoms (element not H or D) of the frozen full-atom design view, "
        "anchor protomer copy, after per-copy identity placement of the binder",
        declared, hotspots_set=hotspot_set, minima=heavy_minima, cutoff=cutoff)

    # --- per-copy clearance to non-anchor copies ---------------------------
    sibling_clearance = OrderedDict()
    for label in labels:
        if label == anchor:
            continue
        rows = _rows_for_label(by_label, label)
        pose_chain = pose_chains.get(rows[0].get("chain"))
        view_chain = view_chains[label]
        v_by = _view_residues_by_number(view_chain)
        # own-copy placement.
        own_fit = fits[label]
        placed_own = _place(binder_all, own_fit)
        placed_own_design = _place(binder_design, own_fit)
        copy_all = _atoms_xyz([a for r in chain_atomic(view_chain) for a in _heavy_atoms(r)])
        copy_min = _min_distance(placed_own, copy_all)
        copy_min_design = _min_distance(placed_own_design, copy_all)
        # anchor-frame placement (what the anchor reading would see).
        placed_anchor = _place(binder_all, anchor_fit)
        anchor_frame_min = _min_distance(placed_anchor, copy_all)
        # declared-patch minima on this copy under its own fit.
        copy_declared = []
        for uni in declared:
            view_res = v_by.get(uni)
            if view_res is None:
                raise CensusError(f"Declared residue {uni} missing from copy {label}")
            copy_declared.append(view_res)
        copy_minima = _residue_minima(copy_declared, placed_own_design, identities=declared)
        sibling_clearance[label] = {
            "view_chain": label, "copy_fit_rmsd_A": own_fit["rmsd_A"],
            "all_binder_clearance_A": copy_min,
            "design_positions_clearance_A": copy_min_design,
            "anchor_frame_all_binder_clearance_A": anchor_frame_min,
            "declared_patch_minima_A": copy_minima,
            "contacts_lt_4.5A": _below_cutoff(copy_minima, declared, cutoff),
        }

    # --- rulings: the declared fields the S0 scientist reads. ---------------
    rulings = []
    for scope_name, reading in backbone_scope.items():
        rulings.append({
            "scope": scope_name,
            "reading": ("fixed-view registration" if scope_name == ALL_HEAVY_SCOPE
                        else "raw-coordinate audit"),
            "declared_atom_set": reading["declared_atom_set"],
            "at_least_2_declared_hotspots_lt_4.5A": reading["at_least_2_declared_hotspots_lt_4.5A"],
            "hotspot_contacts_lt_4.5A": reading["hotspot_contacts_lt_4.5A"],
            "below_cutoff_count": reading["below_cutoff_count"],
        })

    return {
        "backbone": {
            "display_id": record.get("display_id"), "parent_backbone_id": record.get("parent_backbone_id"),
            "epitope_id": record.get("epitope_id"), "branch_id": record.get("branch_id"),
            "generator": record.get("generator"),
            "mpnn_pdb": record.get("mpnn_pdb"), "mpnn_pdb_sha256": file_sha256(mpnn_pdb)},
        "emitted_input": emitted_input,
        "atom_scope": {
            "posed_target": posed_target_scope,
            "posed_binder": posed_binder_scope,
            "reference_view": reference_scope,
            "scope_reconciliation": _scope_reconciliation(posed_target_scope, reference_scope, anchor),
        },
        "registration": {
            "method": "per_protomer_identity_kabsch_chainwise_order",
            "anchor_chain": anchor, "cutoff_A": cutoff,
            "per_copy": registrations,
            "whole_trimer": {"matched_ca": trimer["matched_ca"], "rmsd_A": trimer["rmsd_A"],
                             "det": trimer["det"], "max_deviation_A": trimer["max_deviation_A"]}},
        "declared_patch": {
            "anchor_chain": anchor, "declared_residues": declared, "hotspots": hotspot_set,
            "scopes": backbone_scope,
            "paradox_record": (
                "Both readings address the same file, the same target chain and the same "
                "residue identity; they differ only by the target atom set.  The "
                "backbone_only reading uses the atoms the frame carries and is therefore "
                "a backbone-atom minimum; the all_target_heavy_atom reading uses the "
                "frozen full-atom view after the per-copy identity placement.",)},
        "ruling": rulings,
        "sibling_copy_clearance": sibling_clearance,
        "scientific_limits": list(STANDARD_LIMITS),
    }


def chain_atomic(chain):
    """All residues of a view chain carrying heavy atoms (protein residues only)."""
    return [r for r in chain if gemmi.find_tabulated_residue(r.name).is_amino_acid()]


def _min_distance(moving_xyz, fixed_xyz):
    if len(moving_xyz) == 0 or len(fixed_xyz) == 0:
        raise CensusError("Empty atom set in clearance measurement")
    d = np.sqrt(np.sum((moving_xyz[:, None, :] - fixed_xyz[None, :, :]) ** 2, axis=2))
    return float(d.min())


def _scope_reading(declared_atom_set, declared_residues, hotspots_set, minima, cutoff):
    contacts = _below_cutoff(minima, declared_residues, cutoff)
    hotspots = _below_cutoff(minima, hotspots_set, cutoff)
    return {
        "declared_atom_set": declared_atom_set,
        "per_residue_minima_A": {str(u): minima.get(str(u)) for u in declared_residues},
        "min_distance_A": min((v for v in minima.values() if v is not None), default=None),
        "contacts_lt_4.5A": contacts,
        "contacts_le_4.5A": [int(u) for u in declared_residues
                             if float(minima.get(str(u), np.inf)) <= cutoff],
        "below_cutoff_count": len(contacts),
        "hotspot_contacts_lt_4.5A": hotspots,
        "at_least_2_declared_hotspots_lt_4.5A": _at_least_two_hotspots(minima, hotspots_set, cutoff),
    }


def _scope_reconciliation(posed_target, reference, anchor):
    """Declared versus measured atom set of the posed frame and the reference view."""
    posed = posed_target.get(anchor, {})
    ref = reference.get(anchor, {})
    return {
        "posed_kind": posed.get("kind"),
        "reference_kind": ref.get("kind"),
        "consistent": bool(posed and ref and posed.get("kind") == "backbone_only_N_CA_C_O"
                           and ref.get("kind") == "all_heavy_atoms"),
    }


def _emitted_input(run, task_directory, record, mpnn_pdb):
    """The recorded generator input, from the import record when present, else the
    recorded generator spec and the upstream TRB of a pre-fix run."""
    declared = record.get("emitted_input")
    if declared:
        return declared
    spec = _first_spec(task_directory)
    result = {"contract": "emitted_generator_input_v1",
              "source": "recorded_generator_spec"}
    if spec is not None:
        prepared = spec.get("target_preparation") or {}
        result.update({
            "generator": spec.get("adapter"),
            "prepared_target_sha256": prepared.get("prepared_sha256"),
            "prepared_target_source_sha256": prepared.get("source_sha256"),
            "prepared_target_path": prepared.get("prepared_path"),
            "prepared_target_source_path": prepared.get("source_path"),
            "contig": spec.get("contig"),
            "hotspots": spec.get("hotspots"),
            "seed": spec.get("seed"),
        })
    trb = _find_trb(run, task_directory, record)
    if trb is not None:
        config = trb.get("config") or {}
        inference = config.get("inference") or {}
        contigmap = config.get("contigmap") or {}
        ppi = config.get("ppi") or {}
        result["mask"] = {"contract": "generator_design_mask_v1",
                          "mask_1d": _mask_summary(trb.get("mask_1d")),
                          "sampled_mask": _mask_summary(trb.get("sampled_mask")),
                          "contigs": list(contigmap.get("contigs") or []),
                          "ppi_hotspot_res": list(ppi.get("hotspot_res") or []),
                          "design_startnum": inference.get("design_startnum"),
                          "source": "recorded backbone TRB"}
        result["source"] += " + upstream TRB"
    else:
        result["mask"] = {"source": "none_recorded"}
    return result


def _first_spec(task_directory):
    candidates = sorted(Path(task_directory).glob("attempt_*/input/generator_spec.json"))
    candidates += sorted(Path(task_directory).glob("input/generator_spec.json"))
    for candidate in candidates:
        try:
            return json.loads(candidate.read_text())
        except (OSError, ValueError):
            continue
    return None


def _find_trb(run, task_directory, record):
    source = record.get("source_pdb")
    if source:
        candidate = run / Path(str(source)).with_suffix(".trb")
        if candidate.exists():
            return _load_trb(candidate)
    for candidate in sorted(Path(task_directory).glob("upstream/output/*.trb")):
        return _load_trb(candidate)
    return None


def _load_trb(path):
    try:
        import pickle
        with Path(path).open("rb") as stream:
            return pickle.load(stream)
    except (OSError, ValueError, pickle.UnpicklingError):
        return None


def run_census(run, task_directory, records, target_view, epitopes_path=None, *,
               declared_residues=None, hotspots=None, anchor_chain="A", task_id=None,
               direction_id=None, task_key=None) -> dict:
    """Run the census over a list of backbone records; the document is MEASURED on success."""
    run, task_directory = Path(run), Path(task_directory)
    target_view = Path(target_view)
    if not target_view.exists():
        raise CensusError(f"Frozen target view missing: {target_view}")
    epitopes = _load_epitopes(epitopes_path)
    document = {
        "contract": CONTRACT,
        "direction_id": direction_id, "task_key": task_key,
        "run": str(run), "task_id": task_id,
        "registered_target_view": {"path": str(target_view),
                                   "sha256": file_sha256(target_view)},
        "placement_tolerance_A": DEFAULT_PLACEMENT_TOLERANCE_A,
        "cutoff_A": CONTACT_CUTOFF_A,
        "status": "MEASURED",
        "backbones": [],
        "limits": list(STANDARD_LIMITS),
    }
    for record in records:
        document["backbones"].append(census_backbone(
            run, task_directory, record, target_view, epitopes,
            declared_residues=declared_residues, hotspots=hotspots, anchor_chain=anchor_chain))
    return document


def find_records(run, task_directory):
    backbones_path = Path(task_directory) / "backbones.json"
    if not backbones_path.exists():
        raise CensusError(f"No backbones.json under {task_directory}")
    return json.loads(backbones_path.read_text())


def main(argv=None):
    parser = argparse.ArgumentParser(description="S0 design-frame census")
    parser.add_argument("--run", required=True)
    parser.add_argument("--task-id", default="S2-002")
    parser.add_argument("--backbones", default=None,
                        help="backbones.json path (default <run>/2_subagent_tasks/<task-id>/backbones.json)")
    parser.add_argument("--backbone-ids", default=None,
                        help="comma-separated parent_backbone_id filter (default: all)")
    parser.add_argument("--target-view", required=True)
    parser.add_argument("--epitopes", default=None, help="epitopes.yaml path (default: run/1_target_dossier/epitopes.yaml)")
    parser.add_argument("--declared-residues", default=None, help="comma-separated UniProt positions override")
    parser.add_argument("--hotspots", default=None, help="comma-separated UniProt positions override")
    parser.add_argument("--anchor-chain", default="A")
    parser.add_argument("--direction-id", default=None)
    parser.add_argument("--task-key", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    run = Path(args.run)
    task_directory = run / "2_subagent_tasks" / args.task_id
    records = find_records(run, task_directory)
    if args.backbone_ids:
        wanted = set(args.backbone_ids.split(","))
        records = [r for r in records if r.get("parent_backbone_id") in wanted]
        if not records:
            raise CensusError(f"No backbone records match {sorted(wanted)}")
    epitopes = args.epitopes or (run / "1_target_dossier" / "epitopes.yaml")
    declared = [int(p) for p in args.declared_residues.split(",")] if args.declared_residues else None
    hotspots = [int(p) for p in args.hotspots.split(",")] if args.hotspots else None
    document = run_census(run, task_directory, records, args.target_view, epitopes,
                          declared_residues=declared, hotspots=hotspots,
                          anchor_chain=args.anchor_chain, task_id=args.task_id,
                          direction_id=args.direction_id, task_key=args.task_key)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(document, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())