"""Deterministic target-side sterile-geometry measurement for an S2 backbone batch.

This module implements the additive, versioned contract ``s2_target_side_contact_v1``
(proposal from the R-006 handoff).  It measures the all-binder-backbone x full-atom-target
distance of an S2 design pose after a per-protomer proper-rotation Kabsch placement of
the pose onto the full-atom prepared target.  It is strictly additive: every existing
``s2_epitope_contacts_v2`` measurement, field and admission verdict is left untouched.

Why a new contract (R-005 / R-006): the existing v2 measurement reads the S2
``mpnn_pdb``, which carries only N/CA/C/O for the binder AND the merged target, so the
target side chains are structurally invisible.  A design pose that nominally contacts
the declared patch on backbone atoms is therefore measured against an empty-shell
target and reports anchor minima 2.727/2.605 A where the full-atom reference gives
1.930/0.851 A (R-005).  v2 also fixes the contact cutoff at 4.5 A, cannot express a
target-side steric policy (distance < 2 A) and aggregates with ``any_backbone_contacts``,
so a batch with one contacting backbone and one UNAVAILABLE backbone still reads PASS.

The new contract measures every binder-backbone atom against the full-atom target after
a per-protomer placement, reports the declared lt/le 4.5 A contact set and strict
2.0/1.5 A pair counts per binder scope, and reports every mapped protomer of the same
assembly item-by-item.  It fails closed: any unavailable mapping/placement or any mapped
protomer's distance below the declared steric cutoff drives a branch HOLD, and a
contacting protomer or backbone cannot admit a penetrating or unavailable sibling.

This module never scores, ranks or rejects a design by itself and never claims binder
side-chain clearance: the S2 pose carries no side chains, so adding them can only keep
or reduce the reported minimum distance.

This module does not declare, freeze or enforce any propagan policy.  It measures and
evaluates an explicit prospective policy exactly as the S2 contract already does.
The new contract is ``PROPOSAL_NOT_IN_FORCE`` until the scientific-contract and
official-rule review completes; the existing S2 -> S3 flow is unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .epitope_contacts import (
    CONTACT_CUTOFF_A,
    _coordinates,
    _heavy_atoms,
    _protein_residues,
    _declared_sets,
    _one_letter,
    file_sha256,
    value_digest,
)
from .context import dossier_directory
from ..scoring.metrics import rigid_fit

MEASUREMENT_VERSION = "s2_target_side_contact_v1"
READOUT_VERSION = "s2_target_side_contact_readout_v1"
MEASUREMENT_FILENAME = "target_side_contacts.json"
HEAVY_EXCLUDED_ELEMENTS = {"H", "D"}

PLACEMENT_TOLERANCE_A = 0.5
DEFAULT_STERIC_CUTOFF_A = 2.0
DEFAULT_HARD_CUTOFF_A = 1.5

PROTOMER_IDENTITY_FIELD = "target_tool_chain"
ANCHOR_TOOL_CHAIN_FIELD = "tool_chain"

BINDER_SCOPES = {"all_binder", "design_positions"}
COMPARISONS = {"lt", "le"}
POLICY_ACTIONS = {"hold", "annotate"}
POLICY_AGGREGATIONS = {"per_backbone"}

TARGET_POLICY_KEYS = {
    "policy_id", "reason", "action", "strategy_version", "epitope_ids",
    "declared_residues", "residue_namespace", "binder_scope", "contact_definition",
    "steric", "aggregation", "placement_tolerance_A", "resume_requires",
}
CONTACT_KEYS = {"atoms", "distance_A", "comparison"}


class TargetSideMeasurementError(ValueError):
    """A target-side measurement cannot be produced for this backbone."""


def validate_target_side_policy(policy):
    """Validate a prospective target-side admission policy without inventing defaults.

    The declared-residue contact convention keeps the frozen 4.5 A heavy-atom cutoff
    and the strict ``lt`` versus inclusive ``le`` distinction.  A target-side policy
    additionally names a binder scope and carries an explicit steric criterion
    (minimum heavy-atom distance) that fails the branch closed when a pose penetrates
    the full-atom target.  Aggregation is per_backbone so a contacting backbone cannot
    admit a penetrating or unavailable sibling.
    """
    if not isinstance(policy, dict):
        raise ValueError("target_side_contact_admission must be an object")
    unknown = set(policy) - TARGET_POLICY_KEYS
    if unknown:
        raise ValueError("Unknown target_side_contact_admission fields: "
                         + ", ".join(sorted(unknown)))
    if not isinstance(policy.get("policy_id"), str) or not policy["policy_id"].strip():
        raise ValueError("target_side_contact_admission needs a non-empty policy_id")
    if not isinstance(policy.get("reason"), str) or not policy["reason"].strip():
        raise ValueError("target_side_contact_admission needs a concrete reason")
    if policy.get("action") not in POLICY_ACTIONS:
        raise ValueError("target_side_contact_admission action must be hold or annotate")
    if policy.get("residue_namespace") != "uniprot":
        raise ValueError("target_side_contact_admission residue_namespace must be uniprot")
    if policy.get("aggregation") not in POLICY_AGGREGATIONS:
        raise ValueError("target_side_contact_admission aggregation must be per_backbone")
    scope = policy.get("binder_scope")
    if scope is None:
        raise ValueError("target_side_contact_admission needs a binder_scope")
    if scope not in BINDER_SCOPES:
        raise ValueError(f"target_side_contact_admission binder_scope must be one of "
                         f"{sorted(BINDER_SCOPES)}")
    epitope_ids = policy.get("epitope_ids")
    if epitope_ids is not None:
        if (not isinstance(epitope_ids, list) or not epitope_ids or any(
                not isinstance(value, str) or not value.strip() for value in epitope_ids)):
            raise ValueError("target_side_contact_admission epitope_ids must be a non-empty "
                             "list when present")
        if len(set(epitope_ids)) != len(epitope_ids):
            raise ValueError("target_side_contact_admission epitope_ids must be unique")
    declared = policy.get("declared_residues")
    if not isinstance(declared, list) or not declared:
        raise ValueError("target_side_contact_admission needs a non-empty declared_residues "
                         "list")
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0
           for value in declared):
        raise ValueError("target_side_contact_admission declared_residues must be positive "
                         "integers")
    if len(set(declared)) != len(declared):
        raise ValueError("target_side_contact_admission declared_residues must be unique")
    contact = policy.get("contact_definition")
    if not isinstance(contact, dict) or set(contact) - CONTACT_KEYS:
        raise ValueError("target_side_contact_admission contact_definition has unsupported "
                         "fields")
    if contact.get("atoms") != "heavy_atom":
        raise ValueError("target_side_contact_admission contact_definition atoms must be "
                         "heavy_atom")
    if contact.get("comparison") not in COMPARISONS:
        raise ValueError("target_side_contact_admission contact_definition comparison must be "
                         "lt or le")
    distance = contact.get("distance_A")
    if isinstance(distance, bool) or not isinstance(distance, (int, float)) or \
            float(distance) != CONTACT_CUTOFF_A:
        raise ValueError("target_side_contact_admission contact_definition distance_A must be "
                         f"the S2 {CONTACT_CUTOFF_A} A convention")
    steric = policy.get("steric")
    if not isinstance(steric, dict) or not steric:
        raise ValueError("target_side_contact_admission needs a non-empty steric criterion")
    if set(steric) - {"min_heavy_atom_distance_A"}:
        raise ValueError("target_side_contact_admission steric has unsupported fields; only "
                         "min_heavy_atom_distance_A is allowed")
    cutoff = steric.get("min_heavy_atom_distance_A")
    if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float)) or cutoff <= 0:
        raise ValueError("target_side_contact_admission steric min_heavy_atom_distance_A must be "
                         "a positive number")
    tolerance = policy.get("placement_tolerance_A")
    if tolerance is not None and (isinstance(tolerance, bool)
                                  or not isinstance(tolerance, (int, float))
                                  or tolerance <= 0):
        raise ValueError("target_side_contact_admission placement_tolerance_A must be positive")
    resume = policy.get("resume_requires")
    if resume is not None and (not isinstance(resume, str) or not resume.strip()):
        raise ValueError("target_side_contact_admission resume_requires must be a non-empty "
                         "string when present")
    return json.loads(json.dumps(policy))


def _fit_atoms(pose_target_residues, reference_residues_by_num, rows, protomer):
    """Return matched CA arrays and the per-row identity guard for one protomer."""
    mobile, fixed = [], []
    per_row = []
    for row in rows:
        mpnn_position = row.get("mpnn_position")
        uniprot_position = row.get("target_uniprot_position")
        if uniprot_position is None:
            raise TargetSideMeasurementError(
                f"chain_map row mpnn_position={mpnn_position} has no target_uniprot_position")
        if not isinstance(mpnn_position, int):
            try:
                mpnn_position = int(mpnn_position)
            except (TypeError, ValueError):
                raise TargetSideMeasurementError(
                    f"chain_map row for uniprot {uniprot_position} has no integer mpnn_position")\
                    from None
        try:
            pose_residue = pose_target_residues[mpnn_position - 1]
        except (IndexError, TypeError):
            raise TargetSideMeasurementError(
                f"mpnn_position {mpnn_position} is outside the target residue list; "
                "refusing a coordinate copy without a placement anchor")\
                from None
        reference_residue = reference_residues_by_num.get(int(uniprot_position))
        if reference_residue is None:
            raise TargetSideMeasurementError(
                f"protomer {protomer} reference is missing UniProt residue "
                f"{uniprot_position} (unmodelled or absent)")
        pose_ca = pose_residue.find_atom("CA", "*")
        reference_ca = reference_residue.find_atom("CA", "*")
        if pose_ca is None or reference_ca is None:
            raise TargetSideMeasurementError(
                f"protomer {protomer} residue {uniprot_position} lacks a CA atom")
        recorded = str(row.get("amino_acid") or "").strip().upper()
        observed = _one_letter(pose_residue)
        expected = _one_letter(reference_residue)
        if recorded and (observed != recorded or expected != recorded):
            raise TargetSideMeasurementError(
                f"protomer {protomer} residue {uniprot_position} amino-acid identity "
                f"mismatch: recorded={recorded} pose={observed} reference={expected}")
        mobile.append([pose_ca.pos.x, pose_ca.pos.y, pose_ca.pos.z])
        fixed.append([reference_ca.pos.x, reference_ca.pos.y, reference_ca.pos.z])
        per_row.append({"mpnn_position": mpnn_position,
                        "target_uniprot_position": int(uniprot_position)})
    if len(mobile) < 3:
        raise TargetSideMeasurementError(
            f"protomer {protomer} has only {len(mobile)} mapped CA atoms; "
            "a proper-rotation placement needs at least three")
    return np.array(mobile, dtype=float), np.array(fixed, dtype=float), per_row


def _place(binder_all_xyz, binder_design_xyz, rotation, shift):
    return binder_all_xyz @ rotation + shift, binder_design_xyz @ rotation + shift


def _contact_mask(distances, comparison):
    """Return the contact mask for the declared 4.5 A comparison (strict lt or inclusive le)."""
    if comparison == "lt":
        return distances < CONTACT_CUTOFF_A
    if comparison == "le":
        return distances <= CONTACT_CUTOFF_A
    raise TargetSideMeasurementError(
        f"unsupported contact comparison {comparison!r}; expected lt or le")


def _protomer_contact(placed_binder, target_xyz, reference_residue_nums, comparison):
    """Compute pair counts and the minimum heavy-atom distance for one protomer.

    The declared 4.5 A contact set honours the policy comparison exactly: ``lt`` is
    strict and ``le`` includes atoms at exactly the cutoff.  The 2.0 A and 1.5 A steric
    pair counts stay strict because they report penetration below those thresholds.
    """
    if not len(placed_binder) or not len(target_xyz):
        raise TargetSideMeasurementError("zero contact-relevant atoms measured")
    distances = np.linalg.norm(placed_binder[:, None] - target_xyz[None, :], axis=-1)
    contact_mask = _contact_mask(distances, comparison)
    pairs_4_5 = int(contact_mask.sum())
    pairs_2_0 = int((distances < DEFAULT_STERIC_CUTOFF_A).sum())
    pairs_1_5 = int((distances < DEFAULT_HARD_CUTOFF_A).sum())
    minimum = float(distances.min())
    near = sorted({reference_residue_nums[index]
                   for index in np.where(contact_mask.any(axis=0))[0]})
    return {f"pairs_{comparison}_4.5A": pairs_4_5, "pairs_lt_2.0A": pairs_2_0,
            "pairs_lt_1.5A": pairs_1_5, "min_heavy_atom_distance_A": minimum,
            f"contacted_residues_{comparison}_4.5A": near}


def _protomer_measurement(placed_all, placed_design, target_xyz, reference_residue_nums,
                          protomer, epitope, comparison):
    all_contact = _protomer_contact(placed_all, target_xyz, reference_residue_nums, comparison)
    design_contact = _protomer_contact(placed_design, target_xyz, reference_residue_nums,
                                       comparison)
    declared = _declared_sets(epitope)
    near = all_contact[f"contacted_residues_{comparison}_4.5A"]
    return {
        "protomer": protomer,
        "min_all_binder_A": round(all_contact["min_heavy_atom_distance_A"], 4),
        "min_design_positions_A": round(design_contact["min_heavy_atom_distance_A"], 4),
        "pairs_lt_1.5A_all_binder": all_contact["pairs_lt_1.5A"],
        "pairs_lt_2.0A_all_binder": all_contact["pairs_lt_2.0A"],
        f"pairs_{comparison}_4.5A_all_binder": all_contact[f"pairs_{comparison}_4.5A"],
        "pairs_lt_1.5A_design_positions": design_contact["pairs_lt_1.5A"],
        "pairs_lt_2.0A_design_positions": design_contact["pairs_lt_2.0A"],
        f"pairs_{comparison}_4.5A_design_positions": design_contact[f"pairs_{comparison}_4.5A"],
        f"declared_contacts_{comparison}_4.5A": sorted(
            set(declared["epitope_uniprot_residues"]) & set(near)),
        f"hotspot_contacts_{comparison}_4.5A": sorted(
            set(declared["hotspots_uniprot"]) & set(near)),
        f"secondary_hotspot_contacts_{comparison}_4.5A": sorted(
            set(declared["secondary_hotspots_uniprot"]) & set(near)),
    }


def _anchor_resolution(epitope, protomers):
    declared = epitope.get(ANCHOR_TOOL_CHAIN_FIELD)
    if not isinstance(declared, str) or not declared.strip():
        raise TargetSideMeasurementError(
            "the frozen epitope entry records no tool_chain, so no anchor protomer can be named")
    declared = declared.strip()
    matches = [label for label in protomers if label == declared]
    if len(matches) != 1:
        raise TargetSideMeasurementError(
            f"epitope tool_chain {declared!r} resolves to {len(matches)} measured protomer(s); "
            "refusing to guess the anchor")
    return declared


def measure_target_side_backbone(pose_path, reference_path, record, epitope, *,
                                 pose_sha256=None, reference_sha256=None,
                                 placement_tolerance_A=PLACEMENT_TOLERANCE_A,
                                 contact_comparison="lt"):
    """Measure all-binder-backbone x full-atom-target contacts after a per-protomer placement.

    Every protomer in ``record['chain_map']`` (identified by ``target_tool_chain``) is
    aligned on its mapped CA atoms onto the same-named full-atom reference chain; the
    transform is applied to the binder only and the full-atom target stays fixed.  If any
    mapping/placement is unavailable, ``identity`` mismatches, the rotation is improper or
    the CA RMSD exceeds ``placement_tolerance_A``, this raises rather than reporting a
    coordinate copy or an empty contact set.

    ``contact_comparison`` selects the declared 4.5 A contact semantics: ``lt`` (strict,
    the frozen convention) or ``le`` (inclusive).  The resulting contact field names and
    the per-backbone verdict use the same comparison, so a policy can never be echoed as
    ``le`` while being measured as strict ``lt``.
    """
    if contact_comparison not in COMPARISONS:
        raise TargetSideMeasurementError(
            f"unsupported contact comparison {contact_comparison!r}; expected lt or le")
    pose_path, reference_path = Path(pose_path), Path(reference_path)
    known_pose_sha = file_sha256(pose_path) if pose_sha256 is None else pose_sha256
    if known_pose_sha != file_sha256(pose_path):
        raise TargetSideMeasurementError(
            "pose mpnn_pdb sha256 does not match the recorded pose sha256")
    known_reference_sha = (reference_sha256 if reference_sha256 is not None
                           else file_sha256(reference_path))
    if known_reference_sha != file_sha256(reference_path):
        raise TargetSideMeasurementError(
            "full-atom reference sha256 does not match the recorded prepared_sha256")

    import gemmi
    from .epitope_contacts import _residue_key

    pose = gemmi.read_structure(str(pose_path))
    if not len(pose):
        raise TargetSideMeasurementError(f"{pose_path} has no coordinate model")
    pose = pose[0]
    pose_chains = {chain.name: chain for chain in pose}
    binder_chain = record.get("binder_chain")
    if binder_chain not in pose_chains:
        raise TargetSideMeasurementError(
            f"binder chain {binder_chain!r} is absent from {pose_path.name}")
    # The S2 pose target is the merged chain (the generator chain_map records it as chain != binder).
    rows = record.get("chain_map") or []
    if not rows:
        raise TargetSideMeasurementError("backbone record has no chain_map")
    target_rows = [row for row in rows if row.get("chain") != binder_chain]
    target_chains = sorted({str(row.get("chain")) for row in target_rows})
    if len(target_chains) != 1:
        raise TargetSideMeasurementError(
            f"S2 pose target must be one merged chain, found {target_chains}")
    pose_chain_name = target_chains[0]
    if pose_chain_name not in pose_chains:
        raise TargetSideMeasurementError(
            f"pose target chain {pose_chain_name!r} is absent from the mpnn_pdb")
    pose_target_residues = _protein_residues(pose_chains[pose_chain_name])

    reference = gemmi.read_structure(str(reference_path))
    if not len(reference):
        raise TargetSideMeasurementError(f"{reference_path} has no coordinate model")
    reference = reference[0]
    reference_chains = {chain.name: chain for chain in reference}

    design_positions = sorted({int(value) for value in record.get("design_positions") or []})
    binder_residues = _protein_residues(pose_chains[binder_chain])
    binder_all = _coordinates([atom for residue in binder_residues
                               for atom in _heavy_atoms(residue)])
    binder_design = _coordinates([atom for residue in binder_residues if residue.seqid.num in design_positions
                                  for atom in _heavy_atoms(residue)])
    if not len(binder_all):
        raise TargetSideMeasurementError("binder has no heavy atoms to measure")

    protomer_rows = {}
    for row in target_rows:
        label = row.get(PROTOMER_IDENTITY_FIELD)
        if not label:
            raise TargetSideMeasurementError(
                f"chain_map row mpnn_position={row.get('mpnn_position')} has no "
                f"{PROTOMER_IDENTITY_FIELD}; cannot assign a protomer")
        protomer_rows.setdefault(str(label), []).append(row)

    protomers = {}
    placements = {}
    reference_residues = {}
    for label, rows in protomer_rows.items():
        reference_chain = label
        if reference_chain not in reference_chains:
            raise TargetSideMeasurementError(
                f"full-atom reference has no chain {reference_chain!r} for protomer {label}")
        reference_chain_residues = _protein_residues(reference_chains[reference_chain])
        by_num = {_residue_key(residue)[0]: residue for residue in reference_chain_residues}
        mobile, fixed, matched = _fit_atoms(pose_target_residues, by_num, rows, label)
        rotation, shift, rmsd = rigid_fit(mobile, fixed)
        det = float(np.linalg.det(rotation))
        if det <= 0:
            raise TargetSideMeasurementError(
                f"protomer {label} placement rotation is improper (det={det:.4f} <= 0)")
        if rmsd > placement_tolerance_A:
            raise TargetSideMeasurementError(
                f"protomer {label} CA RMSD {rmsd:.4f} exceeds placement tolerance "
                f"{placement_tolerance_A} A")
        max_deviation = float(np.abs(mobile @ rotation + shift - fixed).max())
        placements[label] = {"rotation": rotation.tolist(), "shift": shift.tolist(),
                             "det": det, "n_fit_atoms": len(mobile),
                             "ca_rmsd_A": round(rmsd, 4),
                             "max_deviation_A": round(max_deviation, 4)}
        placed_all, placed_design = _place(binder_all, binder_design, rotation, shift)
        reference_xyz = _coordinates([atom for residue in reference_chain_residues
                                      for atom in _heavy_atoms(residue)])
        reference_nums = [int(residue.seqid.num) for residue in reference_chain_residues
                          for _ in _heavy_atoms(residue)]
        reference_residues[label] = set(int(residue.seqid.num)
                                        for residue in reference_chain_residues)
        protomers[label] = _protomer_measurement(placed_all, placed_design, reference_xyz,
                                                 reference_nums, label, epitope,
                                                 contact_comparison)

    anchor = _anchor_resolution(epitope, protomers)
    transform_spread = {}
    # Same pose; report how far the binder moves between the anchor placement and each sibling.
    anchor_place = placements[anchor]
    anchor_binder = binder_all @ np.array(anchor_place["rotation"]) + np.array(anchor_place["shift"])
    for label in placements:
        placed = binder_all @ np.array(placements[label]["rotation"]) + np.array(placements[label]["shift"])
        transform_spread[label] = round(float(np.abs(placed - anchor_binder).max()), 3)

    aggregate_contact_left = set()
    aggregate_contact_right = set()
    aggregate_min_all = float("inf")
    aggregate_min_design = float("inf")
    for label, entry in protomers.items():
        aggregate_contact_left.update(entry[f"declared_contacts_{contact_comparison}_4.5A"])
        aggregate_contact_right.update(
            entry[f"secondary_hotspot_contacts_{contact_comparison}_4.5A"])
        aggregate_min_all = min(aggregate_min_all, entry["min_all_binder_A"])
        aggregate_min_design = min(aggregate_min_design, entry["min_design_positions_A"])

    declared = _declared_sets(epitope)
    measured_reference = set()
    for residue_set in reference_residues.values():
        measured_reference |= residue_set
    unmodelled = sorted(set(declared["epitope_uniprot_residues"]) - measured_reference)

    return {
        "measurement_version": MEASUREMENT_VERSION,
        "readout_version": READOUT_VERSION,
        "status": "MEASURED",
        "backbone": {"display_id": record.get("display_id"),
                      "parent_backbone_id": record.get("parent_backbone_id"),
                      "epitope_id": record.get("epitope_id"),
                      "branch_id": record.get("branch_id"),
                      "binder_chain": binder_chain},
        "inputs": {"pose_path": str(pose_path), "pose_sha256": known_pose_sha,
                    "reference_path": str(reference_path), "reference_sha256": known_reference_sha,
                    "chain_map_digest": value_digest(rows),
                    "chain_map_source": "backbones.json chain_map (mpnn_position -> "
                                        "target_uniprot_position, target_tool_chain)",
                    "epitope_id": epitope.get("epitope_id"),
                    "epitope_declared_sets_digest": value_digest(declared)},
        "placement": {"method": "per-protomer proper-rotation Kabsch on the mapped CA atoms"
                                   " of pose protomer k onto full-atom chain k; applied to the "
                                   "binder only; the full-atom target stays fixed",
                       "tolerance_A": placement_tolerance_A,
                       "transform_spread_A": transform_spread,
                       "protomers": placements,
                       "anchor_prototmer": anchor},
        "per_prototmer": protomers,
        "anchor_prototmer": anchor,
        "anchor_prototmer_only": protomers[anchor],
        "aggregate_across_protomers": {
            "protomer_count": len(protomers),
            "min_all_binder_A": round(aggregate_min_all, 4),
            "min_design_positions_A": round(aggregate_min_design, 4),
            f"declared_contacts_{contact_comparison}_4.5A": sorted(aggregate_contact_left),
            f"secondary_hotspot_contacts_{contact_comparison}_4.5A": sorted(
                aggregate_contact_right),
        },
        "coverage": {"measured_reference_residues": len(measured_reference),
                      "unmodelled_or_unmapped": unmodelled,
                      "note": "unobserved is not clear: residues absent from the reference "
                              "are unmeasured, not contacted"},
        "limits": [
            "A measured pose contact is not a binding, affinity, specificity or experimental result.",
            "The S2 pose carries N/CA/C/O only; a target-side-clean pose does not mean all-atom "
            "clean, because adding binder side chains can only keep or reduce the minimum distance.",
            "Residues absent from the reference and the unmodelled glycan are unmeasured, not clear.",
            "This is an additive contract; it does not alter any s2_epitope_contacts_v2 field or verdict.",
        ],
    }


def _coverage_for(measurement, declared):
    unmodelled = set(measurement.get("coverage", {}).get("unmodelled_or_unmapped") or [])
    measured = sorted(set(declared) - unmodelled)
    status = "complete" if not unmodelled else ("partial" if measured else "none")
    return {"measured_declared_residues": measured,
            "unmeasured_declared_residues": sorted(unmodelled), "coverage_status": status}


def _protomer_report(entry, binder_scope, steric_cutoff, declared, comparison, coverage):
    """Report the policy result for one mapped protomer of the same assembly."""
    contact_field = f"declared_contacts_{comparison}_4.5A"
    value = entry.get(f"min_{binder_scope}_A")
    contacts = sorted(set(entry.get(contact_field) or []) & set(declared))
    steric = (value is not None and value < steric_cutoff)
    if steric:
        status = "STERIC_PENETRATION"
    elif contacts:
        status = "CONTACTED"
    elif not coverage["measured_declared_residues"]:
        status = "DECLARED_SET_UNMEASURABLE"
    else:
        status = "NO_DECLARED_CONTACT"
    return {"protomer": entry.get("protomer"),
            "status": status,
            "binder_scope": binder_scope,
            "min_heavy_atom_distance_A": value,
            "min_heavy_atom_distance_A_in": f"min_{binder_scope}_A",
            "steric_cutoff_A": steric_cutoff,
            "steric_penetration": steric,
            "declared_residue_contacts": contacts}


def _per_backbone(measurement, policy, binder_scope, steric_cutoff, declared, comparison):
    """Per-backbone contact, coverage and per-mapped-prototmer target-side status."""
    display_id = (measurement.get("backbone") or {}).get("display_id")
    parent_backbone_id = (measurement.get("backbone") or {}).get("parent_backbone_id")
    if measurement.get("status") != "MEASURED":
        reason = measurement.get("reason") or "measurement unavailable"
        status = ("ABOVE_RMSD_TOLERANCE" if "RMSD" in reason
                  else "MEASUREMENT_UNAVAILABLE")
        return {"display_id": display_id, "parent_backbone_id": parent_backbone_id,
                "status": status, "reason": reason,
                "measured_declared_residues": [],
                "unmeasured_declared_residues": sorted(declared),
                "coverage_status": "unavailable", "min_heavy_atom_distance_A": None,
                "steric_penetration": False, "per_prototmer": {}}
    anchor = measurement.get("anchor_prototmer_only") or {}
    coverage = _coverage_for(measurement, declared)
    # Report every mapped protomer of the same assembly.  A measurement carrying no
    # per_prototmer block (older/synthetic evidence) falls back to its anchor entry so
    # the existing anchor-only contract remains readable.
    raw_protomers = measurement.get("per_prototmer") or {}
    if not raw_protomers and anchor:
        label = measurement.get("anchor_prototmer") or "anchor"
        raw_protomers = {str(label): anchor}
    per_prototmer = {
        str(label): _protomer_report(entry, binder_scope, steric_cutoff, declared,
                                     comparison, coverage)
        for label, entry in sorted(raw_protomers.items())}
    reports = list(per_prototmer.values())
    any_steric = any(report["steric_penetration"] for report in reports)
    any_contact = any(report["status"] == "CONTACTED" for report in reports)
    values = [report["min_heavy_atom_distance_A"] for report in reports
              if report["min_heavy_atom_distance_A"] is not None]
    value = min(values) if values else anchor.get(f"min_{binder_scope}_A")
    declared_contacts = sorted({position for report in reports
                                for position in report["declared_residue_contacts"]})
    if any_steric:
        status = "STERIC_PENETRATION"
    elif any_contact:
        status = "CONTACTED"
    elif not coverage["measured_declared_residues"]:
        status = "DECLARED_SET_UNMEASURABLE"
    else:
        status = "NO_DECLARED_CONTACT"
    return {"display_id": display_id, "parent_backbone_id": parent_backbone_id,
            "status": status, "reason": None,
            "binder_scope": binder_scope,
            "min_heavy_atom_distance_A": value,
            "min_heavy_atom_distance_A_in": f"min_{binder_scope}_A",
            "anchor_min_heavy_atom_distance_A": anchor.get(f"min_{binder_scope}_A"),
            "steric_cutoff_A": steric_cutoff, "steric_penetration": any_steric,
            "declared_residue_contacts": declared_contacts,
            "measured_declared_residues": coverage["measured_declared_residues"],
            "unmeasured_declared_residues": coverage["unmeasured_declared_residues"],
            "coverage_status": coverage["coverage_status"],
            "mapped_prototmer_count": len(per_prototmer),
            "per_prototmer": per_prototmer}


def target_side_admission_for(measurements, policy, strategy_version):
    """Fail-closed per-backbone admission under the target-side contract.

    A branch is held whenever any backbone is unavailable or above the placement
    tolerance, any mapped protomer of a backbone penetrates the declared steric cutoff,
    or the declared set is only partially covered.  Each mapped protomer is reported
    separately; a contacting protomer cannot hide a penetrating protomer of the same
    assembly, and a contacting backbone cannot admit a penetrating or unavailable
    sibling, so a mixed ``contacted + UNAVAILABLE`` batch never passes.
    """
    if not policy:
        return {"status": "NOT_CONFIGURED", "hold": False,
                "reason": "no prospective target-side admission policy on this run"}
    if policy.get("strategy_version") not in {None, strategy_version}:
        return {"status": "NOT_APPLICABLE", "hold": False,
                "reason": "policy was frozen for a different strategy window",
                "policy_id": policy["policy_id"], "policy_digest": policy.get("policy_digest")}
    named = policy.get("epitope_ids") or []
    selected = [measurement for measurement in measurements
                if not named or (measurement.get("backbone") or {}).get("epitope_id") in named]
    if not selected and named:
        return {"status": "NOT_APPLICABLE", "hold": False,
                "reason": "batch has no backbone for the policy epitope_ids",
                "policy_id": policy["policy_id"], "policy_digest": policy.get("policy_digest")}
    declared = set(policy["declared_residues"])
    binder_scope = policy["binder_scope"]
    steric_cutoff = policy["steric"]["min_heavy_atom_distance_A"]
    comparison = policy["contact_definition"]["comparison"]
    per_backbone = [_per_backbone(measurement, policy, binder_scope, steric_cutoff, declared,
                                  comparison) for measurement in selected]
    any_unavailable = any(entry["status"] in {"MEASUREMENT_UNAVAILABLE", "ABOVE_RMSD_TOLERANCE"}
                          for entry in per_backbone)
    any_steric = any(entry["steric_penetration"] for entry in per_backbone)
    partial = any(entry["coverage_status"] in {"partial", "none"} for entry in per_backbone)
    any_contact = any(entry["status"] == "CONTACTED" for entry in per_backbone)
    if any_unavailable:
        reason = "target_side_measurement_unavailable"
    elif any_steric:
        reason = f"target_side_steric_penetration_lt_{steric_cutoff}A"
    elif partial:
        reason = "target_side_declared_residues_unmeasured"
    elif not any_contact:
        reason = "target_side_epitope_not_contacted"
    else:
        reason = None
    if policy["action"] == "annotate":
        reason, status = "annotate_only_policy", "ANNOTATED"
    elif any_unavailable or any_steric or (not partial and not any_contact):
        status = "HOLD"
    else:
        status = "HOLD" if partial else "PASS"
    hold = status == "HOLD"
    return {"status": status, "hold": hold, "reason": reason,
            "policy_id": policy["policy_id"], "policy_digest": policy.get("policy_digest"),
            "policy_frozen_at": policy.get("frozen_at"), "action": policy["action"],
            "epitope_ids": list(named),
            "epitope_scope": "named_epitopes" if named else "all_s2_backbones_in_window",
            "strategy_version": policy.get("strategy_version"),
            "declared_residues": sorted(declared),
            "declared_residue_namespace": policy["residue_namespace"],
            "binder_scope": binder_scope,
            "contact_definition": {**policy["contact_definition"],
                                    "target_residue_namespace": "uniprot"},
            "steric": {**policy["steric"], "binder_scope": binder_scope},
            "aggregation": policy["aggregation"],
            "coverage": {"measured_backbone_count": sum(
                entry["status"] not in {"MEASUREMENT_UNAVAILABLE", "ABOVE_RMSD_TOLERANCE"}
                for entry in per_backbone),
                          "contacted_backbone_count": sum(
                entry["status"] == "CONTACTED" for entry in per_backbone),
                          "penetrating_backbone_count": sum(
                bool(entry["steric_penetration"]) for entry in per_backbone),
                          "unavailable_backbone_count": sum(
                entry["status"] in {"MEASUREMENT_UNAVAILABLE", "ABOVE_RMSD_TOLERANCE"}
                for entry in per_backbone)},
            "per_backbone": per_backbone,
            "held_backbones": [entry["display_id"] for entry in per_backbone
                               if entry["status"] != "CONTACTED"],
            "resume_requires": policy.get("resume_requires") or (
                "Explicit operator resume (campaign-control resume --branch-id) or a new "
                "prospective policy; held backbones remain untested under this policy"),
            "review_path": "Inspect this measurement file and the retained S2 backbones before "
                            "resume",
            "protomer_evidence": _protomer_evidence(selected, policy),
            "fail_closed_note": (
                "A contacting backbone cannot admit a penetrating or unavailable sibling; "
                "the batch is held on any unavailable/above-tolerance placement, any steric "
                "penetration below " + str(steric_cutoff) + " A, or any partial declared coverage."),
        }


def _protomer_evidence(measurements, policy):
    """Record the per-protomer minima and pair counts next to the per-backbone verdict."""
    binder_scope = policy.get("binder_scope") if policy else None
    per_backbone = []
    for measurement in measurements:
        if measurement.get("status") != "MEASURED":
            continue
        per_backbone.append({
            "display_id": (measurement.get("backbone") or {}).get("display_id"),
            "per_prototmer": measurement.get("per_prototmer") or {},
        })
    return {"status": "REPORTED",
            "note": "per-protomer all-binder and design-position minima plus pair counts for "
                    "every mapped protomer; the verdict above aggregates each mapped protomer "
                    "per backbone and fails closed",
            "binder_scope": binder_scope, "per_backbone": per_backbone}


def _summary_from_document(document, measurement_path, run_path):
    admission = document.get("admission") or {}
    return {"measurement_path": str(measurement_path.relative_to(run_path))
            if measurement_path else None,
            "measurement_version": document.get("measurement_version"),
            "measurement_status": document.get("status"),
            "status": admission.get("status") or document.get("status") or "UNAVAILABLE",
            "reason": admission.get("reason") or document.get("reason"),
            "coverage": admission.get("coverage"),
            "admission": {key: admission[key] for key in
                           ("status", "hold", "reason", "policy_id", "policy_digest",
                            "declared_residues", "held_backbones", "coverage") if key in admission},
            "backbones": [{"display_id": measurement.get("backbone", {}).get("display_id"),
                            "status": measurement.get("status"),
                            "anchor_min_A": (measurement.get("anchor_prototmer_only") or {})
                            .get("min_all_binder_A")}
                           for measurement in document.get("backbones") or []],
            }


def _write_versioned_measurement(run_path, task_id, document, identity):
    folder = run_path / "2_subagent_tasks" / task_id
    base = folder / MEASUREMENT_FILENAME
    path = base if not base.exists() else folder / f"target_side_contacts.{identity[:16]}.json"
    if path.exists():
        try:
            candidate = json.loads(path.read_text())
        except json.JSONDecodeError:
            candidate = None
        if candidate and candidate.get("measurement_identity") != identity:
            path = folder / f"target_side_contacts.{identity}.json"
    document["measurement_path"] = str(path.relative_to(run_path))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    return path


def annotate_target_side_contacts(run_path, task, run, manifest):
    """Measure one completed S2 batch under the additive target-side contract.

    This entry point never rewrites the existing ``epitope_contacts.json``; it writes a
    versioned ``target_side_contacts.json`` beside it so the frozen v2 document stays
    byte-identical.  A local failure is a recorded UNAVAILABLE/HOLD outcome, never a
    valid measurement.
    """
    from .epitope_contacts import local_failure_outcome

    run_path = Path(run_path)
    try:
        outcome = _annotate_target_side_contacts(run_path, task, run, manifest)
    except Exception as exc:
        return local_failure_outcome(task, run,
                                     f"target-side annotation exception: "
                                     f"{type(exc).__name__}: {exc}")
    return outcome


def _annotate_target_side_contacts(run_path, task, run, manifest):
    from .epitope_contacts import local_failure_outcome
    import yaml

    backbones_path = next((value for value in task.get("output_artifacts") or []
                           if str(value).endswith("backbones.json")), None)
    if not backbones_path:
        return local_failure_outcome(task, run, "S2 task has no backbones.json artifact")
    backbones_file = run_path / backbones_path
    try:
        records = json.loads(backbones_file.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return local_failure_outcome(task, run, f"cannot read backbones.json: {exc}")
    strategy_version = (task.get("budget") or {}).get("strategy_version", 1)
    dossier = dossier_directory(run_path, strategy_version, manifest=manifest)
    epitopes_file = dossier / "epitopes.yaml"
    try:
        epitopes = {entry["epitope_id"]: entry
                    for entry in yaml.safe_load(epitopes_file.read_text())["epitopes"]}
    except (OSError, KeyError, TypeError, yaml.YAMLError) as exc:
        return local_failure_outcome(task, run, f"cannot read frozen epitopes.yaml: {exc}")

    # The full-atom reference and its recorded sha come from the generator spec prepared_target.
    spec_files = list((run_path / "2_subagent_tasks" / task["task_id"]).glob("*/input/generator_spec.json"))
    prepared_target = {}
    for spec_file in spec_files:
        try:
            spec = json.loads(spec_file.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(spec, dict) and "target_preparation" in spec:
            prepared_target = spec["target_preparation"]
            break
    reference_path = None
    reference_sha = None
    if prepared_target:
        prepared = prepared_target.get("prepared_path")
        if prepared:
            candidate = run_path / prepared
            if candidate.is_file():
                reference_path = candidate
                reference_sha = prepared_target.get("prepared_sha256")
    if reference_path is None:
        return local_failure_outcome(task, run,
                                     "target-side reference full-atom target.pdb is missing")

    policy = run.get("target_side_contact_admission")
    if policy:
        policy = validate_target_side_policy(policy)
    identity_inputs = {"measurement_version": MEASUREMENT_VERSION,
                       "task_key": task.get("key"), "task_id": task.get("task_id"),
                       "run_uid": run.get("run_uid"),
                       "reference_sha256": reference_sha,
                       "backbones_sha256": file_sha256(backbones_file),
                       # Commit to the validated policy content, not merely an optional
                       # caller-supplied digest, so two different policies cannot share an
                       # identity (steric cutoff, binder_scope, declared residues,
                       # comparison and action are all included).
                       "policy_digest": value_digest(policy) if policy else None}
    identity = value_digest(identity_inputs)

    measurements = []
    for record in records:
        epitope = epitopes.get(record.get("epitope_id"))
        if epitope is None:
            measurements.append({"status": "UNAVAILABLE",
                                 "backbone": {"display_id": record.get("display_id"),
                                              "epitope_id": record.get("epitope_id")},
                                 "reason": "backbone epitope_id is absent from frozen "
                                           "epitopes.yaml"})
            continue
        pose = record.get("mpnn_pdb")
        if not pose or not (run_path / pose).is_file():
            measurements.append({"status": "UNAVAILABLE",
                                 "backbone": {"display_id": record.get("display_id"),
                                              "epitope_id": record.get("epitope_id")},
                                 "reason": "mpnn_pdb is missing or not inside the run"})
            continue
        tolerance = (policy.get("placement_tolerance_A") if policy
                      else PLACEMENT_TOLERANCE_A) or PLACEMENT_TOLERANCE_A
        comparison = (policy.get("contact_definition", {}).get("comparison")
                      if policy else "lt") or "lt"
        try:
            measurement = measure_target_side_backbone(
                run_path / pose, reference_path, record, epitope,
                pose_sha256=None, reference_sha256=reference_sha,
                placement_tolerance_A=tolerance, contact_comparison=comparison)
        except (OSError, ValueError, RuntimeError) as exc:
            measurements.append({"status": "UNAVAILABLE",
                                 "backbone": {"display_id": record.get("display_id"),
                                              "epitope_id": record.get("epitope_id")},
                                 "reason": str(exc)})
            continue
        measurements.append(measurement)

    admission = target_side_admission_for(measurements, policy, strategy_version)
    document = {"measurement_version": MEASUREMENT_VERSION,
                "readout_version": READOUT_VERSION,
                "measurement_identity": identity,
                "status": ("MEASURED" if measurements and all(
                    m.get("status") == "MEASURED" for m in measurements)
                            else ("PARTIAL" if any(m.get("status") == "MEASURED"
                                                   for m in measurements) else "UNAVAILABLE")),
                "task_key": task.get("key"), "task_id": task.get("task_id"),
                "run_uid": run["run_uid"], "branch_id": task.get("branch_id"),
                "batch_id": task.get("batch_id"),
                "inputs": identity_inputs,
                "backbones": measurements,
                "admission": admission}
    path = _write_versioned_measurement(run_path, task["task_id"], document, identity)
    summary = _summary_from_document(document, path, run_path)
    return {"status": admission["status"], "hold": admission["hold"],
            "summary": summary, "admission": admission,
            "measurement_path": str(path.relative_to(run_path)), "path": path}
