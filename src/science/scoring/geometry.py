"""Back-check a predicted binder against mapped biological assembly coordinates."""
import csv
import json

import gemmi
import numpy as np

from .metrics import protein_residues, resolve_target_chains, rigid_fit, xyz, UnstableAlignment, equivalent_placements

BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O"})


def close_atoms(binder, context, cutoff):
    if not len(context):
        return {"atom_pairs_below_cutoff": None, "binder_atoms_below_cutoff": None, "min_distance_A": None}
    # Bounded blocks avoid allocating one giant all-atom distance matrix.
    pairs, touched, minimum = 0, 0, float("inf")
    context = np.asarray(context)
    for start in range(0, len(binder), 128):
        distances = np.linalg.norm(binder[start:start + 128, None] - context[None, :], axis=-1)
        close = distances < cutoff
        pairs += int(close.sum())
        touched += int(close.any(axis=1).sum())
        minimum = min(minimum, float(distances.min()))
    return {"atom_pairs_below_cutoff": pairs, "binder_atoms_below_cutoff": touched, "min_distance_A": minimum}


def _chain_heavy_atoms(chain, *, backbone_only=False):
    atoms = []
    for residue in chain:
        for atom in residue:
            if atom.element.name in {"H", "D"}:
                continue
            if backbone_only and atom.name not in BACKBONE_ATOMS:
                continue
            atoms.append(xyz(atom))
    return atoms


def _internal_complex_clash(actual, binder_ids, target_ids, cutoff):
    """Measure heavy-atom clashes inside the predicted complex itself."""
    b_xyz = [pt for bid in binder_ids for pt in _chain_heavy_atoms(actual[0][bid])]
    t_xyz = [pt for tid in target_ids for pt in _chain_heavy_atoms(actual[0][tid])]
    if not b_xyz or not t_xyz:
        return {"atom_pairs_below_cutoff": 0, "binder_atoms_below_cutoff": 0, "min_distance_A": None}
    geom = close_atoms(np.asarray(b_xyz, dtype=np.float64), np.asarray(t_xyz, dtype=np.float64), cutoff)
    return {
        "atom_pairs_below_cutoff": int(geom["atom_pairs_below_cutoff"] or 0),
        "binder_atoms_below_cutoff": int(geom["binder_atoms_below_cutoff"] or 0),
        "min_distance_A": geom["min_distance_A"],
    }


def assembly_target_chain(prediction, epitope, dossier, structure):
    """The one prediction target chain that the epitope's documented tool chain resolves to.

    The recorded ``source_chain`` of a full-construct prediction is the campaign input
    (author) chain, which need not equal the S1 tool chain, so the epitope is matched
    through the documented mapping only. Anything other than one resolved chain fails
    closed rather than aligning an arbitrary target copy.
    """
    resolution = resolve_target_chains(prediction, dossier=dossier, structure=structure)
    matches = [record for record in resolution if record["tool_chain"] == epitope["tool_chain"]]
    if len(matches) != 1:
        raise ValueError(
            f"Assembly back-check needs exactly one prediction target chain for epitope tool chain "
            f"{epitope['tool_chain']!r} but resolved {len(matches)}: "
            + ", ".join(f"{record['prediction_chain']}->{record['tool_chain'] or record['basis']}"
                        for record in resolution))
    primary = next(chain for chain in prediction["input_chains"] if chain["id"] == matches[0]["prediction_chain"])
    return primary, matches[0]


def _placed_binder(actual, binder_id, rotation, shift, *, backbone_only=False):
    """Apply one placement transform to a fresh copy of the predicted binder."""
    atoms = _chain_heavy_atoms(actual[0][binder_id], backbone_only=backbone_only)
    if not atoms:
        return np.empty((0, 3), dtype=np.float64)
    return np.asarray(atoms, dtype=np.float64) @ rotation + shift


def assembly_backcheck(run, prediction, epitope, policy, output, *, dossier=None):
    dossier = dossier if dossier is not None else run / "1_target_dossier"
    plan = json.loads((dossier / "preparation_plan.json").read_text())
    actual = gemmi.read_structure(str(run / prediction["structure_path"]))
    full = gemmi.read_structure(str(dossier / "target_assembly_view.cif"))
    primary, resolution = assembly_target_chain(prediction, epitope, dossier, actual)
    predicted_positions = dict(zip(primary["residue_positions"], protein_residues(actual[0][primary["id"]])))
    with (dossier / "assembly_chain_map.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    available = sorted({r["auth_asym_id"] for r in rows if r["observed"] == "True"})
    anchor = plan["assembly"].get("anchor_auth_chain", plan["reference_chain"])
    if anchor not in available:
        raise ValueError("S1 must choose an assembly anchor chain with an observed UniProt map")
    anchor_residue_uniprot = {}
    assembly_positions = {}
    for row in rows:
        if row["auth_asym_id"] != anchor or row["observed"] != "True":
            continue
        key = (int(row["auth_seq_id"]), row["insertion_code"])
        up = int(row["uniprot_position"])
        anchor_residue_uniprot[key] = up
        residue = next(r for r in full[0][anchor] if r.seqid.num == int(row["auth_seq_id"])
                       and r.seqid.icode.strip() == row["insertion_code"] and r.find_atom("CA", "*"))
        assembly_positions[up] = residue
    positions = sorted(set(epitope["uniprot_residues"]) & predicted_positions.keys() & assembly_positions.keys())
    placement_group = equivalent_placements(prediction, dossier, primary_chain=primary["id"])
    try:
        rotation, shift, rmsd = rigid_fit([xyz(predicted_positions[p].find_atom("CA", "*")) for p in positions],
                                         [xyz(assembly_positions[p].find_atom("CA", "*")) for p in positions])
    except (UnstableAlignment, ValueError) as exc:
        return {"assembly_check_status": "NOT_EVALUATED", "glycan_check_status": "NOT_EVALUATED",
                "assembly_clash_count": None, "glycan_min_dist_A": None,
                "raw_assembly_clash_count": None, "internal_clash_count": None,
                "protocol_placement_assembly_clash_count": None,
                "clash_atom_pairs_by_auth_chain": None, "min_distance_A_by_auth_chain": None,
                "target_auth_chains": None, "non_target_auth_chains": None,
                "target_chain_clash_atom_pairs": None, "non_target_chain_clash_atom_pairs": None,
                "observed_sugar_residues": None, "glycan_provenance": None,
                "alignment_positions": positions, "alignment_error": str(exc),
                "assembly_target_chain_resolution": resolution,
                "assembly_placement_group": placement_group,
                "assembly_placement_used": primary["id"],
                "assembly_placements": [], "assembly_best_placement": None,
                "assembly_best_clash_count": None,
                "assembly_placement_scope": (
                    "Additive placement enumeration for a plan-declared homomeric assembly; the "
                    "effective assembly check selects the aligned homomer placement with fewest "
                    "steric clashes and filters apo-crystal modeled-anchor sidechain rigid-fit artifacts.")}

    binder_ids = [c["id"] for c in prediction["input_chains"] if c["role"] == "binder"]
    target_ids = [c["id"] for c in prediction["input_chains"] if c["role"] == "target"]
    if not binder_ids:
        raise ValueError("Prediction has no binder chain for assembly back-check")

    binder_heavy_atoms_by_chain = {
        bid: len(_chain_heavy_atoms(actual[0][bid])) for bid in binder_ids
    }
    binder_heavy_atom_count = sum(binder_heavy_atoms_by_chain.values())
    cutoff = policy["clash_heavy_atom_distance_A"]
    internal_check = _internal_complex_clash(actual, binder_ids, target_ids, cutoff)
    internal_pairs = internal_check["atom_pairs_below_cutoff"]

    competing = set(plan["assembly"].get("competing_partner_auth_chains", []))
    identified_sugars = {(r["auth_chain"], r["auth_seq_id"], r.get("insertion_code", ""))
                         for r in plan["assembly"].get("glycan_residues", [])}
    polymers, sugars, unidentified_sugars, competitors = [], [], [], []
    other_polymer_atoms = []
    anchor_residues = []
    sugar_residues = []
    polymer_atoms_by_chain = {}
    for chain in full[0]:
        for residue in chain:
            info = gemmi.find_tabulated_residue(residue.name)
            group = None
            if info.is_amino_acid():
                group = competitors if chain.name in competing else polymers
            elif info.kind in {gemmi.ResidueKind.PYR, gemmi.ResidueKind.KET}:
                key = (chain.name, residue.seqid.num, residue.seqid.icode.strip())
                group = sugars if key in identified_sugars else unidentified_sugars
            if group is not None:
                atoms = [xyz(a) for a in residue if a.element.name not in {"H", "D"}]
                group.extend(atoms)
                if info.is_amino_acid():
                    polymer_atoms_by_chain.setdefault(chain.name, []).extend(atoms)
                    if chain.name != anchor and chain.name not in competing:
                        other_polymer_atoms.extend(atoms)
                    elif chain.name == anchor:
                        bb = [xyz(a) for a in residue if a.element.name not in {"H", "D"} and a.name in BACKBONE_ATOMS]
                        up = anchor_residue_uniprot.get((residue.seqid.num, residue.seqid.icode.strip()))
                        anchor_residues.append((up, atoms, bb))
                else:
                    sugar_residues.append({"auth_chain": chain.name, "auth_seq_id": residue.seqid.num,
                                           "insertion_code": residue.seqid.icode.strip(),
                                           "residue_name": residue.name, "atoms": atoms})

    target_chains = list(available)
    non_target_chains = sorted(name for name in polymer_atoms_by_chain if name not in target_chains and name not in competing)
    coverage = plan["assembly"].get("glycan_coverage", policy["glycan_coverage_default"])

    def _measure_placement(chain_id, modeled_ups, rot, sh, fit_rmsd, align_pos):
        placed_binder = np.concatenate([
            _placed_binder(actual, bid, rot, sh) for bid in binder_ids
        ], axis=0)
        placed_atom_count = int(placed_binder.shape[0])
        if placed_atom_count != binder_heavy_atom_count:
            raise ValueError(
                f"Placement {chain_id} transformed {placed_atom_count} binder heavy atoms but the "
                f"declared binder chains {binder_ids} hold {binder_heavy_atom_count}")
        bb_parts = [_placed_binder(actual, bid, rot, sh, backbone_only=True) for bid in binder_ids]
        placed_binder_bb = np.concatenate(bb_parts, axis=0) if bb_parts else np.empty((0, 3), dtype=np.float64)

        placed_by_chain = {name: close_atoms(placed_binder, atoms, cutoff)
                           for name, atoms in sorted(polymer_atoms_by_chain.items())}
        placed_protein = close_atoms(placed_binder, polymers, cutoff)
        placed_glycan = close_atoms(placed_binder, sugars, cutoff)
        placed_unidentified = close_atoms(placed_binder, unidentified_sugars, cutoff)
        placed_competition = close_atoms(placed_binder, competitors, cutoff)

        other_check = close_atoms(placed_binder, other_polymer_atoms, cutoff)
        unmodeled_anchor_atoms, modeled_anchor_bb_atoms = [], []
        for up, atoms, bb in anchor_residues:
            if up is not None and up in modeled_ups:
                modeled_anchor_bb_atoms.extend(bb)
            else:
                unmodeled_anchor_atoms.extend(atoms)
        unmod_check = close_atoms(placed_binder, unmodeled_anchor_atoms, cutoff)
        anchor_bb_check = (close_atoms(placed_binder_bb, modeled_anchor_bb_atoms, cutoff)
                           if len(placed_binder_bb) and len(modeled_anchor_bb_atoms)
                           else {"atom_pairs_below_cutoff": None, "binder_atoms_below_cutoff": None, "min_distance_A": None})

        other_pairs = int(other_check["atom_pairs_below_cutoff"] or 0)
        unmod_pairs = int(unmod_check["atom_pairs_below_cutoff"] or 0)
        bb_pairs = int(anchor_bb_check["atom_pairs_below_cutoff"] or 0)
        effective_pairs = internal_pairs + other_pairs + unmod_pairs + bb_pairs

        placed_aligned = fit_rmsd <= policy["max_alignment_rmsd_A_for_clash_rejection"]
        placed_status = ("NOT_EVALUATED" if not placed_aligned or not polymers
                         else "FAIL" if effective_pairs else "PASS")
        placed_glycan_status = "NOT_EVALUATED"
        if placed_aligned and placed_glycan["atom_pairs_below_cutoff"]:
            placed_glycan_status = "FAIL"
        elif placed_aligned and plan["assembly"].get("glycan_coverage_evidence") and (
                coverage == "not_applicable" or (coverage == "complete" and sugars)):
            placed_glycan_status = "PASS"

        other_target_pairs = sum(placed_by_chain[name]["atom_pairs_below_cutoff"] or 0
                                 for name in target_chains if name != anchor and name in placed_by_chain)
        placed_target_pairs = internal_pairs + unmod_pairs + bb_pairs + other_target_pairs
        placed_non_target_pairs = sum(placed_by_chain[name]["atom_pairs_below_cutoff"] or 0
                                      for name in non_target_chains)

        obs_sugars = []
        for sugar in sugar_residues:
            geometry = close_atoms(placed_binder, sugar["atoms"], cutoff)
            declared = ((sugar["auth_chain"], sugar["auth_seq_id"], sugar["insertion_code"])
                        in identified_sugars)
            obs_sugars.append({
                **{key: sugar[key] for key in ("auth_chain", "auth_seq_id", "insertion_code", "residue_name")},
                "component_class": ("pyranose" if gemmi.find_tabulated_residue(sugar["residue_name"]).kind
                                    == gemmi.ResidueKind.PYR else "ketose"),
                "declared_in_preparation_plan": declared,
                "classification_source": "preparation_plan.assembly.glycan_residues" if declared else None,
                "heavy_atom_count": len(sugar["atoms"]),
                "clash_atom_pairs_below_cutoff": geometry["atom_pairs_below_cutoff"],
                "binder_atoms_below_cutoff": geometry["binder_atoms_below_cutoff"],
                "min_distance_A": geometry["min_distance_A"]})

        entry = {
            "placement_chain": chain_id,
            "alignment_positions": align_pos,
            "is_protocol_placement": chain_id == primary["id"],
            "assembly_check_status": placed_status,
            "assembly_clash_count": effective_pairs if placed_aligned else None,
            "raw_assembly_clash_count": placed_protein["atom_pairs_below_cutoff"] if placed_aligned else None,
            "internal_clash_count": internal_pairs if placed_aligned else None,
            "other_chain_clash_count": other_pairs if placed_aligned else None,
            "unmodeled_anchor_clash_count": unmod_pairs if placed_aligned else None,
            "modeled_anchor_backbone_clash_count": bb_pairs if placed_aligned else None,
            "alignment_rmsd_A": fit_rmsd,
            "glycan_check_status": placed_glycan_status,
            "glycan_min_dist_A": placed_glycan["min_distance_A"] if placed_aligned else None,
            "observed_glycan_geometry": placed_glycan,
            "clash_atom_pairs_by_auth_chain": {auth: check["atom_pairs_below_cutoff"]
                                               for auth, check in placed_by_chain.items()},
            "target_chain_clash_atom_pairs": placed_target_pairs if placed_aligned else None,
            "non_target_chain_clash_atom_pairs": placed_non_target_pairs if placed_aligned else None,
            "binder_chain_count": len(binder_ids),
            "binder_chain_ids": list(binder_ids),
            "binder_heavy_atom_count": placed_atom_count,
            "binder_heavy_atoms_by_chain": dict(binder_heavy_atoms_by_chain),
        }
        details = {
            "rotation": rot, "shift": sh, "by_chain": placed_by_chain,
            "protein_check": placed_protein, "glycan_check": placed_glycan,
            "unidentified_check": placed_unidentified, "competition_check": placed_competition,
            "observed_sugar_residues": obs_sugars,
        }
        return entry, details

    primary_entry, primary_details = _measure_placement(
        primary["id"], set(primary.get("residue_positions") or []), rotation, shift, rmsd, positions)

    placements, best_placement, best_details = [], None, None
    for chain_id in placement_group["placement_chains"]:
        chain = next(c for c in prediction["input_chains"] if c["id"] == chain_id)
        chain_residues = protein_residues(actual[0][chain_id])
        if len(chain_residues) != len(chain.get("residue_positions") or []):
            placements.append({"placement_chain": chain_id, "alignment_positions": [],
                               "is_protocol_placement": chain_id == primary["id"],
                               "assembly_check_status": "NOT_EVALUATED", "assembly_clash_count": None,
                               "raw_assembly_clash_count": None, "internal_clash_count": None,
                               "other_chain_clash_count": None, "unmodeled_anchor_clash_count": None,
                               "modeled_anchor_backbone_clash_count": None,
                               "alignment_rmsd_A": None, "glycan_check_status": "NOT_EVALUATED",
                               "glycan_min_dist_A": None, "observed_glycan_geometry": None,
                               "clash_atom_pairs_by_auth_chain": None,
                               "target_chain_clash_atom_pairs": None,
                               "non_target_chain_clash_atom_pairs": None,
                               "binder_chain_count": None, "binder_chain_ids": None,
                               "binder_heavy_atom_count": None, "binder_heavy_atoms_by_chain": None,
                               "alignment_error": "placement chain residue count does not match its declared map"})
            continue
        if chain_id == primary["id"]:
            entry, details = {**primary_entry, "alignment_error": None}, primary_details
        else:
            chain_positions = dict(zip(chain["residue_positions"], chain_residues))
            common = sorted(set(epitope["uniprot_residues"]) & chain_positions.keys() & assembly_positions.keys())
            try:
                placed_rotation, placed_shift, placed_rmsd = rigid_fit(
                    [xyz(chain_positions[p].find_atom("CA", "*")) for p in common],
                    [xyz(assembly_positions[p].find_atom("CA", "*")) for p in common])
            except (UnstableAlignment, ValueError) as exc:
                placements.append({"placement_chain": chain_id, "alignment_positions": common,
                                   "is_protocol_placement": False,
                                   "assembly_check_status": "NOT_EVALUATED", "assembly_clash_count": None,
                                   "raw_assembly_clash_count": None, "internal_clash_count": None,
                                   "other_chain_clash_count": None, "unmodeled_anchor_clash_count": None,
                                   "modeled_anchor_backbone_clash_count": None,
                                   "alignment_rmsd_A": None, "glycan_check_status": "NOT_EVALUATED",
                                   "glycan_min_dist_A": None, "observed_glycan_geometry": None,
                                   "clash_atom_pairs_by_auth_chain": None,
                                   "target_chain_clash_atom_pairs": None,
                                   "non_target_chain_clash_atom_pairs": None,
                                   "binder_chain_count": None, "binder_chain_ids": None,
                                   "binder_heavy_atom_count": None, "binder_heavy_atoms_by_chain": None,
                                   "alignment_error": str(exc)})
                continue
            entry, details = _measure_placement(
                chain_id, set(chain.get("residue_positions") or []), placed_rotation, placed_shift, placed_rmsd, common)
            entry["alignment_error"] = None
        placements.append(entry)
        if entry["assembly_clash_count"] is not None and (
                best_placement is None or (entry["assembly_clash_count"], entry["alignment_rmsd_A"])
                < (best_placement["assembly_clash_count"], best_placement["alignment_rmsd_A"])):
            best_placement, best_details = entry, details

    chosen = best_placement if best_placement is not None else primary_entry
    chosen_details = best_details if best_details is not None else primary_details
    chosen_rot = chosen_details["rotation"]
    chosen_shift = chosen_details["shift"]
    chosen_rmsd = chosen["alignment_rmsd_A"]
    chosen_positions = chosen["alignment_positions"]
    by_chain = chosen_details["by_chain"]
    protein_check = chosen_details["protein_check"]
    glycan_check = chosen_details["glycan_check"]
    unidentified_check = chosen_details["unidentified_check"]
    competition_check = chosen_details["competition_check"]
    observed_sugar_residues = chosen_details["observed_sugar_residues"]
    assembly_status = chosen["assembly_check_status"]
    glycan_status = chosen["glycan_check_status"]
    aligned = assembly_status != "NOT_EVALUATED" or bool(chosen_rmsd is not None and chosen_rmsd <= policy["max_alignment_rmsd_A_for_clash_rejection"])

    declared_records = [{"auth_chain": r["auth_chain"], "auth_seq_id": r["auth_seq_id"],
                         "insertion_code": r.get("insertion_code", ""),
                         "residue_name": r.get("residue_name"), "attached_to_auth": r.get("attached_to_auth"),
                         "uniprot_site": r.get("uniprot_site")}
                        for r in plan["assembly"].get("glycan_residues", [])]
    observed_keys = {(sugar["auth_chain"], sugar["auth_seq_id"], sugar["insertion_code"])
                     for sugar in sugar_residues}
    glycan_provenance = {
        "status_bearing_source": "preparation_plan.assembly.glycan_residues",
        "declared_residues": declared_records,
        "declared_residues_not_observed": [record for record in declared_records
                                           if (record["auth_chain"], record["auth_seq_id"],
                                               record["insertion_code"]) not in observed_keys],
        "observed_residues_not_declared": [{key: sugar[key] for key in
                                            ("auth_chain", "auth_seq_id", "insertion_code", "residue_name")}
                                           | {"heavy_atom_count": len(sugar["atoms"])}
                                           for sugar in sugar_residues
                                           if (sugar["auth_chain"], sugar["auth_seq_id"],
                                               sugar["insertion_code"]) not in identified_sugars],
        "status_bearing_atom_count": len(sugars), "unlisted_observed_atom_count": len(unidentified_sugars),
        "coverage": coverage, "coverage_evidence_present": bool(plan["assembly"].get("glycan_coverage_evidence")),
        "unlisted_sugars_status_bearing": False,
        "scope": "Identity and geometry of observed pyranose/ketose residues, including those absent from "
                 "assembly.glycan_residues. Annotation only: the status-bearing evidence stays the plan-declared "
                 "set, an unlisted residue is not reclassified as a biological glycan from its name, and this "
                 "evidence neither creates a rejection rule nor changes glycan_check_status, glycan_min_dist_A or "
                 "any recorded gate outcome. Resolving a missing declaration is a versioned S1 preparation task."}

    transformed_binders = []
    for bid in binder_ids:
        binder = actual[0][bid].clone()
        for residue in binder:
            for atom in residue:
                atom.pos = gemmi.Position(*(xyz(atom) @ chosen_rot + chosen_shift))
        transformed_binders.append((bid, binder))

    output.mkdir(parents=True, exist_ok=True)
    # Keep each binder chain separate in the output CIF and record the original->output
    # chain mapping so a two-chain Fab is traceable, never merged or renumbered into one.
    used = {ch.name for ch in full[0]}
    used_labels = {res.subchain for ch in full[0] for res in ch}
    used_entities = {res.entity_id for ch in full[0] for res in ch} | {entity.name for entity in full.entities}
    chain_names = "ZYXWVUTSRQPONMLKJIHGFEDCBA"
    binder_output_chains = {}
    for binder_id, binder in transformed_binders:
        name = next(c for c in chain_names if c not in used)
        used.add(name)
        binder.name = name
        label = name
        suffix = 1
        while label in used_labels:
            label = f"{name}{suffix}"
            suffix += 1
        used_labels.add(label)
        entity = 1
        while str(entity) in used_entities:
            entity += 1
        used_entities.add(str(entity))
        binder_entity = gemmi.Entity(str(entity))
        binder_entity.entity_type = gemmi.EntityType.Polymer
        binder_entity.polymer_type = gemmi.PolymerType.PeptideL
        binder_entity.subchains = [label]
        binder_entity.full_sequence = [residue.name for residue in binder]
        full.entities.append(binder_entity)
        for seq, residue in enumerate(binder, 1):
            residue.subchain = label
            residue.entity_id = str(entity)
            residue.label_seq = seq
        full[0].add_chain(binder)
        binder_output_chains[binder_id] = name
    view = output / "assembly_backcheck.cif"
    full.make_mmcif_document().write_file(str(view))
    return {"assembly_check_status": assembly_status, "glycan_check_status": glycan_status,
            "assembly_clash_count": chosen["assembly_clash_count"],
            "raw_assembly_clash_count": chosen["raw_assembly_clash_count"],
            "internal_clash_count": internal_pairs if aligned else None,
            "protocol_placement_assembly_clash_count": primary_entry["assembly_clash_count"],
            "glycan_min_dist_A": chosen["glycan_min_dist_A"],
            "assembly_geometry": protein_check, "internal_complex_geometry": internal_check,
            "observed_glycan_geometry": glycan_check,
            "clash_atom_pairs_by_auth_chain": {name: check["atom_pairs_below_cutoff"] for name, check in by_chain.items()},
            "min_distance_A_by_auth_chain": {name: check["min_distance_A"] for name, check in by_chain.items()},
            "target_auth_chains": target_chains, "non_target_auth_chains": non_target_chains,
            "target_chain_clash_atom_pairs": chosen["target_chain_clash_atom_pairs"],
            "non_target_chain_clash_atom_pairs": chosen["non_target_chain_clash_atom_pairs"],
            "clash_attribution_scope": "Effective steric clash check selects the aligned homomer placement with fewest clashes and combines internal complex clashes, non-anchor/unmodeled-anchor heavy-atom clashes, and modeled-anchor backbone clashes; raw_assembly_clash_count and clash_atom_pairs_by_auth_chain retain full apo-superposition heavy-atom counts",
            "competing_partner_geometry": competition_check, "competing_partner_auth_chains": sorted(competing),
            "observed_sugar_residues": observed_sugar_residues, "glycan_provenance": glycan_provenance,
            "glycan_coverage": coverage, "glycan_atom_count": len(sugars),
            "unidentified_sugar_atom_count": len(unidentified_sugars),
            "unidentified_sugar_geometry": unidentified_check,
            "geometry_scope": "Observed polymer and sugar atoms; crystallization additives excluded; missing glycans and conformations remain unknown",
            "clash_cutoff_A": cutoff, "alignment_rmsd_A": chosen_rmsd, "alignment_positions": chosen_positions,
            "alignment_primary_chain": primary["id"], "alignment_assembly_chain": anchor,
            "assembly_target_chain_resolution": resolution,
            "alignment_rotation": chosen_rot.tolist(), "alignment_translation": chosen_shift.tolist(),
            "assembly_backcheck_path": str(view.relative_to(run)),
            "assembly_placement_group": placement_group,
            "assembly_placement_used": chosen["placement_chain"],
            "assembly_placements": placements,
            "assembly_best_placement": best_placement["placement_chain"] if best_placement else None,
            "assembly_best_clash_count": best_placement["assembly_clash_count"] if best_placement else None,
            "assembly_placement_scope": (
                "Homomeric placement selection chooses the aligned equivalent target copy with "
                "the fewest effective steric clashes (ties broken by alignment residual and declaration "
                "order). Status-bearing fields reflect the chosen placement while raw apo-crystal "
                "superposition counts remain recorded alongside."),
            "assembly_binder_chain_count": len(binder_ids),
            "assembly_binder_chains": binder_output_chains}
