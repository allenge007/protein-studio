"""Explicit steric-context declaration for the S1 design views.

The G3 assembly back-check measures every amino-acid atom of every retained
assembly chain except declared competing partners.  A design view that contains
only the frozen construct therefore hides atoms that can still produce a
measured clash (a second receptor protomer, or the membrane-proximal remainder
of the same receptor chain).

This module is the single deterministic place for that declaration:

* ``assembly.steric_context_chains`` / ``assembly.steric_context_residues``
  name assembly auth chains or author-numbered residue spans whose atoms belong
  in ``target_design_view.cif`` and every epitope crop.  The atoms are placed in
  the design-view frame but never enter ``target.fasta``, ``target_input.json``,
  the cached target MSA, the evaluated construct or the epitope
  ``uniprot_residues``/``hotspots``.
* ``assembly.steric_context_justification`` records an explicit, sourced reason
  when a measured clash atom set intentionally stays out of the design view.
* The per-chain difference between the clash atom set and the design view is
  measured and written back into the preparation plan so the S7 audit can report
  it.  A difference that is neither declared nor justified fails closed.

Thresholds, gates, G0-G3 semantics, the assembly/glycan measurements, the
evaluated construct and all cache keys are untouched by this module.
"""
from __future__ import annotations

import gemmi
import numpy as np

from src.science.scoring.metrics import UnstableAlignment, rigid_fit

STERIC_CONTEXT_CONTRACT = "s1_steric_context_v1"
# Below this maximum C-alpha deviation the assembly and the design reference are
# the same coordinate frame, so no superposition noise is introduced.
IDENTICAL_FRAME_TOLERANCE_A = 1e-3


class StericContextError(ValueError):
    """A steric-context declaration and the prepared views are inconsistent."""


def _name(entry, key):
    value = entry.get(key)
    return str(value).strip() if value not in (None, "") else None


def declarations(plan):
    """Normalise the three declaration fields without inventing any of them."""
    assembly = plan.get("assembly") or {}
    chains, spans = [], []
    for index, entry in enumerate(assembly.get("steric_context_chains") or []):
        if isinstance(entry, str) and entry.strip():
            chains.append({"auth_chain": entry.strip(), "view_chain": None})
            continue
        if not isinstance(entry, dict) or not _name(entry, "auth_chain"):
            raise StericContextError(
                f"assembly.steric_context_chains[{index}] must be an assembly auth chain id or an "
                "object with auth_chain (and optional view_chain)")
        chains.append({"auth_chain": _name(entry, "auth_chain"), "view_chain": _name(entry, "view_chain")})
    for index, entry in enumerate(assembly.get("steric_context_residues") or []):
        if not isinstance(entry, dict) or not _name(entry, "auth_chain"):
            raise StericContextError(
                f"assembly.steric_context_residues[{index}] must be an object with auth_chain and "
                "auth_seq_id [first, last] in assembly author numbering")
        span = entry.get("auth_seq_id")
        if (not isinstance(span, (list, tuple)) or len(span) != 2
                or not all(isinstance(value, int) and not isinstance(value, bool) for value in span)
                or span[0] > span[1]):
            raise StericContextError(
                f"assembly.steric_context_residues[{index}].auth_seq_id must be an inclusive "
                "[first, last] pair of assembly author residue numbers")
        spans.append({"auth_chain": _name(entry, "auth_chain"), "auth_seq_id": [span[0], span[1]],
                      "view_chain": _name(entry, "view_chain")})
    justifications = {}
    raw = assembly.get("steric_context_justification") or {}
    if not isinstance(raw, dict):
        raise StericContextError("assembly.steric_context_justification must map an auth chain id to a reason")
    for chain, reason in raw.items():
        if not isinstance(reason, str) or not reason.strip():
            raise StericContextError(
                f"assembly.steric_context_justification[{str(chain)!r}] needs a non-empty explicit reason")
        justifications[str(chain)] = reason.strip()
    return chains, spans, justifications


def _amino_acid_residues(chain):
    for residue in chain:
        if gemmi.find_tabulated_residue(residue.name).is_amino_acid() and any(True for _ in residue):
            yield residue


def _sifts_index(rows):
    index = {}
    for row in rows:
        if row.get("auth_seq_id") in (None, ""):
            continue
        index[(row["auth_chain"], int(row["auth_seq_id"]), row.get("insertion_code") or "")] = row
    return index


def _position(row):
    value = row.get("uniprot_position") if row is not None else None
    return int(value) if value not in (None, "") else None


def _ca(residue):
    atom = residue.find_atom("CA", "*")
    if atom is None:
        raise StericContextError(
            f"Steric context residue {residue.name} {residue.seqid.num} has no C-alpha coordinate")
    return np.array([atom.pos.x, atom.pos.y, atom.pos.z])


def _reference_frame(full, assembly_rows, reference_residues, anchor, focus_positions):
    """Rigid transform taking the assembly anchor onto the design reference frame.

    The transform is the inverse of the correspondence the G3 assembly back-check
    uses: the target's declared epitope residues are aligned from the assembly onto
    the design reference, so placed context atoms stay in the same local interface
    frame that the gate aligns a predicted pose into.  A whole-chain fit is only the
    fallback when the epitope region has fewer than three shared C-alpha atoms.
    """
    if anchor not in {chain.name for chain in full[0]}:
        raise StericContextError(
            f"Steric context cannot be placed: assembly anchor chain {anchor!r} is absent from the assembly view")
    index = _sifts_index(assembly_rows)
    mapped = {}
    for residue in _amino_acid_residues(full[0][anchor]):
        row = index.get((anchor, residue.seqid.num, residue.seqid.icode.strip()))
        position = _position(row)
        if position is None or position not in reference_residues:
            continue
        mapped.setdefault(position, residue)
    shared = sorted(mapped)
    if len(shared) < 3:
        raise StericContextError(
            f"Steric context cannot be placed: only {len(shared)} shared C-alpha atoms between assembly "
            f"anchor {anchor!r} and the design reference; at least three are required")
    moving = np.array([_ca(mapped[position]) for position in shared])
    fixed = np.array([_ca(reference_residues[position]) for position in shared])
    deviation = float(np.max(np.linalg.norm(moving - fixed, axis=1)))
    if deviation <= IDENTICAL_FRAME_TOLERANCE_A:
        return np.eye(3), np.zeros(3), {
            "basis": "identical_reference_frame", "matched_residues": len(shared),
            "max_coordinate_deviation_A": round(deviation, 6), "anchor_auth_chain": anchor}
    focus = sorted(set(focus_positions) & set(shared))
    if len(focus) >= 3:
        positions, basis = focus, "rigid_fit_epitope_region_to_reference"
    else:
        positions, basis = shared, "rigid_fit_all_shared_anchor_residues_to_reference"
    try:
        rotation, shift, rmsd = rigid_fit(np.array([_ca(mapped[position]) for position in positions]),
                                         np.array([_ca(reference_residues[position]) for position in positions]))
    except (UnstableAlignment, ValueError) as error:
        raise StericContextError(
            f"Steric context cannot be placed: assembly anchor {anchor!r} does not align to the design "
            f"reference ({error})") from error
    return rotation, shift, {
        "basis": basis, "anchor_auth_chain": anchor, "matched_residues": len(positions),
        "matched_uniprot_ranges": _ranges(positions), "rmsd_A": round(rmsd, 4),
        "shared_anchor_residues": len(shared)}


def _ranges(values):
    result = []
    for value in sorted(set(values)):
        if result and value == result[-1][1] + 1:
            result[-1][1] = value
        else:
            result.append([value, value])
    return result


def _row_for(assembly_rows, auth_chain, auth_seq_id, insertion_code, position):
    for row in assembly_rows:
        if row.get("auth_seq_id") in (None, ""):
            continue
        if (row["auth_chain"] == auth_chain and int(row["auth_seq_id"]) == int(auth_seq_id)
                and (row.get("insertion_code") or "") == (insertion_code or "")
                and _position(row) == position):
            return row
    return None


def resolve(plan, full, assembly_rows, mapped, reference_residues, reference_chain, start, end,
            source_pdb):
    """Place declared context, measure the clash-set difference and fail closed if undeclared.

    ``assembly_rows`` are the SIFTS rows of every retained assembly chain (not only the
    construct range); ``mapped`` are the already prepared chain-map rows of the evaluated
    target and design-context chains, whose ``chain_role``/``view_chain`` the caller has set.
    """
    assembly = plan.setdefault("assembly", {})
    excluded = {str(name) for name in assembly.get("exclude_auth_chains") or []}
    competing = {str(name) for name in assembly.get("competing_partner_auth_chains") or []}
    anchor = str(assembly.get("anchor_auth_chain") or reference_chain)
    chains, spans, justifications = declarations(plan)
    names = {chain.name for chain in full[0]}
    if anchor not in names:
        raise StericContextError(
            f"Steric context measurement needs assembly anchor chain {anchor!r}, absent from the assembly view")
    for chain in sorted(justifications):
        if chain not in names:
            raise StericContextError(
                f"assembly.steric_context_justification names {chain!r}, which is not a retained assembly chain")

    index = _sifts_index(assembly_rows)
    represented = set()
    for row in mapped:
        position = _position(row)
        if position is None or row.get("observed") not in (True, "True"):
            # An unobserved mapped position has no atom in the view, so it cannot
            # represent the measured clash atoms of the same assembly position.
            continue
        source = anchor if row.get("chain_role") != "design_context" else row.get("auth_chain")
        represented.add((str(source), position))
    used = {"A"} | {str(row["view_chain"]) for row in mapped if row.get("view_chain")}

    declaration_order = ([("chain", entry, None) for entry in chains]
                         + [("residues", entry, entry["auth_seq_id"]) for entry in spans])
    selected, unmapped, view_names = [], [], {}
    for _kind, entry, span in declaration_order:
        auth_chain = entry["auth_chain"]
        if auth_chain in excluded:
            raise StericContextError(
                f"Steric context chain {auth_chain!r} is listed in assembly.exclude_auth_chains; "
                "a chain cannot be both excluded and context")
        if auth_chain in competing:
            raise StericContextError(
                f"Steric context chain {auth_chain!r} is a declared competing partner; keep one role per chain")
        if auth_chain not in names:
            raise StericContextError(
                f"Steric context chain {auth_chain!r} is not present in the prepared assembly view")
        existing = view_names.get(auth_chain)
        view_chain = entry["view_chain"] or existing or auth_chain
        if existing is None and view_chain in used:
            raise StericContextError(
                f"Steric context chain {auth_chain!r} needs an explicit view_chain: {view_chain!r} "
                "already names the evaluated target or another design-context chain in the design view")
        used.add(view_chain)
        view_names.setdefault(auth_chain, view_chain)
        for residue in _amino_acid_residues(full[0][auth_chain]):
            if span is not None and not span[0] <= residue.seqid.num <= span[1]:
                continue
            row = index.get((auth_chain, residue.seqid.num, residue.seqid.icode.strip()))
            position = _position(row)
            if position is None:
                label = f"{auth_chain} {residue.seqid.num}{residue.seqid.icode.strip()}"
                if span is not None:
                    raise StericContextError(
                        f"Declared steric context residue {label} has no UniProt mapping in the frozen "
                        "assembly SIFTS map; narrow the declaration or record a justification")
                unmapped.append(label)
                continue
            if (auth_chain, position) in represented:
                continue
            if any(item[0] == auth_chain and item[3] == position for item in selected):
                continue
            selected.append((auth_chain, row, residue, position, view_chain))

    context_chains, placements = [], []
    view_frame = None
    if selected:
        focus = {int(position) for epitope in plan.get("epitopes") or []
                 for position in epitope.get("uniprot_residues") or []}
        rotation, shift, view_frame = _reference_frame(
            full, assembly_rows, reference_residues, anchor, focus)
        grouped = {}
        for auth_chain, row, residue, position, view_chain in selected:
            grouped.setdefault(view_chain, []).append((auth_chain, row, residue, position))
        for view_chain, items in grouped.items():
            chain = gemmi.Chain(view_chain)
            for auth_chain, row, residue, position in sorted(items, key=lambda item: item[3]):
                copied = residue.clone()
                copied.seqid = gemmi.SeqId(position, " ")
                copied.label_seq = position
                copied.subchain = view_chain
                copied.het_flag = "A"
                for atom in copied:
                    point = np.array([atom.pos.x, atom.pos.y, atom.pos.z]) @ rotation + shift
                    atom.pos = gemmi.Position(float(point[0]), float(point[1]), float(point[2]))
                chain.add_residue(copied)
                placements.append({"auth_chain": auth_chain, "view_chain": view_chain,
                                   "uniprot_position": position, "auth_seq_id": int(row["auth_seq_id"]),
                                   "insertion_code": row.get("insertion_code") or "",
                                   "residue_name": residue.name})
            context_chains.append(chain)

    placed_keys = {(item["auth_chain"], item["uniprot_position"]) for item in placements}
    view_keys = {("uniprot", chain, position) for chain, position in represented | placed_keys}

    census = []
    failing = []
    for chain in full[0]:
        if chain.name in competing:
            declaration = "competing_partner"
        else:
            declaration = None
        entries = []
        for residue in _amino_acid_residues(chain):
            row = index.get((chain.name, residue.seqid.num, residue.seqid.icode.strip()))
            position = _position(row)
            key = ("uniprot", chain.name, position) if position is not None else (
                "auth", f"{chain.name} {residue.seqid.num}{residue.seqid.icode.strip()}")
            entries.append((key, position, residue))
        missing = [item for item in entries if item[0] not in view_keys]
        present = len(entries) - len(missing)
        in_clash = chain.name not in competing
        if declaration is None:
            if not missing:
                declaration = "fully_visible"
            elif chain.name in justifications:
                declaration = "explicit_justification"
            elif chain.name in view_names:
                declaration = "steric_context_incomplete"
            else:
                declaration = "undeclared"
        if chain.name in competing:
            role = "competing_partner"
        elif chain.name == anchor and chain.name in view_names:
            role = "target_anchor_with_steric_context"
        elif chain.name == anchor:
            role = "target_anchor"
        elif chain.name in view_names:
            role = "steric_context"
        else:
            role = "assembly_context"
        record = {
            "auth_chain": chain.name,
            "role": role,
            "assembly_residues": len(entries),
            "assembly_heavy_atoms": sum(
                1 for _, _, residue in entries for atom in residue if atom.element.name not in {"H", "D"}),
            "in_clash_atom_set": in_clash,
            "clash_atom_residues": len(entries) if in_clash else 0,
            "design_view_residues": present if in_clash else 0,
            "clash_set_minus_view_residues": len(missing) if in_clash else 0,
            "clash_set_minus_view_atoms": (sum(
                1 for _, _, residue in missing for atom in residue if atom.element.name not in {"H", "D"})
                if in_clash else 0),
            "clash_set_minus_view_uniprot_ranges": (
                _ranges(position for _, position, _ in missing if position is not None) if in_clash else []),
            "clash_set_minus_view_auth_residues": (
                [key[1] for key, position, _ in missing if position is None] if in_clash else []),
            "declaration": declaration}
        if chain.name in justifications:
            record["justification"] = justifications[chain.name]
        census.append(record)
        if declaration in {"undeclared", "steric_context_incomplete"}:
            failing.append(record)
    if failing:
        detail = "; ".join(
            f"{record['auth_chain']}: {record['clash_set_minus_view_residues']} residues"
            + (f" {record['clash_set_minus_view_uniprot_ranges']}"
               if record["clash_set_minus_view_uniprot_ranges"] else "")
            + (f" (unmapped: {', '.join(record['clash_set_minus_view_auth_residues'])})"
               if record["clash_set_minus_view_auth_residues"] else "")
            for record in failing)
        raise StericContextError(
            "The G3 clash atom set contains atoms that no design view represents: " + detail
            + ". Declare them in assembly.steric_context_chains/steric_context_residues or record an "
            "explicit assembly.steric_context_justification per chain; a competing partner remains a "
            "separate declaration.")

    fieldnames = list(mapped[0]) if mapped else []
    map_rows = []
    for item in sorted(placements, key=lambda value: (value["view_chain"], value["uniprot_position"])):
        row = _row_for(assembly_rows, item["auth_chain"], item["auth_seq_id"],
                       item["insertion_code"], item["uniprot_position"])
        if row is None:
            raise StericContextError(
                f"Steric context residue {item['auth_chain']} {item['auth_seq_id']} lost its SIFTS record")
        values = {**{name: row.get(name, "") for name in fieldnames},
                  "construct_position": (item["uniprot_position"] - start + 1
                                         if start <= item["uniprot_position"] <= end else ""),
                  "chain_role": "steric_context", "view_chain": item["view_chain"], "source_pdb": source_pdb}
        # A steric-context atom is not part of the evaluated tool input.
        values["tool_chain"], values["tool_residue"] = "", ""
        map_rows.append({name: values.get(name, "") for name in fieldnames})

    placed_auth_keys = {(item["auth_chain"], item["auth_seq_id"], item["insertion_code"])
                        for item in placements}
    assembly_map = []
    for row in assembly_rows:
        position = _position(row)
        if position is None or not start <= position <= end:
            continue
        chain_name = row["auth_chain"]
        key = (chain_name, row["auth_seq_id"], row.get("insertion_code") or "")
        if chain_name == anchor:
            role = "target_anchor"
        elif chain_name in competing:
            role = "competing_partner"
        elif chain_name in view_names:
            role = "steric_context"
        else:
            role = "assembly_context"
        assembly_map.append({**{name: row.get(name, "") for name in assembly_rows[0]},
                             "chain_role": role,
                             "steric_context": "True" if key in placed_auth_keys else "False"})
    known = {(row["auth_chain"], row["auth_seq_id"], row.get("insertion_code") or "")
             for row in assembly_map}
    for item in sorted(placements, key=lambda value: (value["auth_chain"], value["auth_seq_id"])):
        key = (item["auth_chain"], item["auth_seq_id"], item["insertion_code"])
        if key in known:
            continue
        row = _row_for(assembly_rows, *key, item["uniprot_position"])
        if row is None:
            raise StericContextError(
                f"Steric context residue {item['auth_chain']} {item['auth_seq_id']} lost its SIFTS record")
        assembly_map.append({**{name: row.get(name, "") for name in assembly_rows[0]},
                             "chain_role": "steric_context", "steric_context": "True"})
        known.add(key)

    placed_summary = []
    for view_chain, auth_chain in sorted({(item["view_chain"], item["auth_chain"]) for item in placements}):
        positions = [item["uniprot_position"] for item in placements
                     if item["view_chain"] == view_chain and item["auth_chain"] == auth_chain]
        placed_summary.append({"view_chain": view_chain, "auth_chain": auth_chain,
                               "residue_count": len(positions), "uniprot_ranges": _ranges(positions)})

    record = {
        "contract": STERIC_CONTEXT_CONTRACT,
        "declaration": {"steric_context_chains": chains,
                        "steric_context_residues": spans,
                        "steric_context_justification": justifications},
        "view_frame": view_frame or {"basis": "no_context_atoms_placed"},
        "placed_context": placed_summary,
        "placed_but_unmapped_residues": sorted(unmapped),
        "clash_set_minus_design_view": census,
        "excluded_auth_chains": sorted(excluded),
        "competing_partner_auth_chains": sorted(competing),
        "assembly_anchor_auth_chain": anchor,
        "clash_set_definition": "Every amino-acid residue and heavy atom of each retained assembly "
                                "chain except declared competing partners, as measured by the G3 "
                                "assembly back-check.",
        "design_view_definition": "The evaluated construct chain plus design-context, declared "
                                  "steric-context and competing-partner chains represented by "
                                  "(auth chain, UniProt position).",
        "scope": "Declaration/view consistency only. This record does not change thresholds, gates, "
                 "G0-G3 semantics, the evaluated construct, the target MSA or any assembly/glycan "
                 "measurement; an undeclared difference fails preparation instead of being ignored."}
    return {"chains": context_chains, "chain_map_rows": map_rows,
            "assembly_map_rows": assembly_map, "record": record, "placements": placements}


def annotate_plan(plan, record):
    """Write the measured record back into the preparation plan for the S7 audit."""
    plan.setdefault("assembly", {})["steric_context"] = record
    return plan
