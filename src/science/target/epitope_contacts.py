"""Deterministic heavy-atom contact measurement for an S2 backbone batch.

This module measures only: it does not score, rank, reject or admit a design by
itself.  The measured convention is the one already recorded by S2 geometry QC
(heavy-atom distance to the target, 4.5 A), with the strict/<= distinction kept
explicit instead of being conflated.

An admission decision is a separate, explicit and prospective policy.  The
policy is frozen with the run before any S2 task exists and is applied by the
controller only to branches named in that policy.  A branch is held only when
none of its measured backbones contacts the policy's declared UniProt residue
set; every backbone, artifact and lineage record is retained.

Contract ``s2_epitope_contacts_v2`` keeps protomer identity when it groups target
atoms.  A homomeric S2 design view merges symmetry-equivalent protomers into one
PDB chain; v1 keyed atoms by UniProt position alone, so later protomer rows
overwrote earlier ones and contacts made on the anchor protomer became invisible.
v2 adds a protomer-aware measurement under ``protomer_measurement``: each
protomer, the aggregate across protomers and the anchor-prototmer-only result.
Every existing frozen s2_epitope_contacts_v1 field keeps its exact v1 value, and
the admission verdict it drives is unchanged.  v2 does not decide whether a
contact on a symmetry-equivalent protomer should admit a homomeric design: both
scopes are recorded for the independent scientific-contract review.

The protomer-resolved *readout* is ``s2_epitope_contacts_readout_v2``.  A recorded
v2 document could be measured correctly and still read as if it were not: the
protomer values were reachable only as ``per_target_chain/<pdb chain>/protomers``,
``mapped_residue_count`` counted unique UniProt positions (a homotrimer read 152
instead of the 456 measured residue rows), the aggregate and anchor scopes carried
no identity of their own, and the only declared-patch readout was the frozen v1
collapse of the last mapped protomer.  The readout therefore also publishes
``per_prototmer``, scope identity and measured-row counts on every scope, and a
``declared_patch`` block that reports the declared-set contacts per protomer, for
the aggregate and for the anchor protomer.  The frozen fields and the verdict they
drive are still unchanged.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import gemmi
import numpy as np
import yaml

from .context import dossier_directory

MEASUREMENT_VERSION = "s2_epitope_contacts_v2"
READOUT_VERSION = "s2_epitope_contacts_readout_v2"
LEGACY_MEASUREMENT_VERSION = "s2_epitope_contacts_v1"
LEGACY_DECLARED_SCOPE = "frozen_s2_epitope_contacts_v1_single_prototmer_collapse"
MEASUREMENT_FILENAME = "epitope_contacts.json"
HEAVY_EXCLUDED_ELEMENTS = {"H", "D"}
CONTACT_CUTOFF_A = 4.5
COMPARISONS = {"lt", "le"}

PROTOMER_IDENTITY_FIELD = "target_tool_chain"
ANCHOR_TOOL_CHAIN_FIELD = "tool_chain"
PROTOMER_BASIS_RECORDED = "recorded_target_tool_chain"
PROTOMER_BASIS_CHAIN = "target_chain_single_protomer"
PROTOMER_BASIS_ROW = "row_order_fallback"

POLICY_KEYS = {"policy_id", "reason", "action", "epitope_ids", "declared_residues",
               "residue_namespace", "contact_definition", "aggregation", "resume_requires"}
CONTACT_KEYS = {"atoms", "distance_A", "comparison"}
POLICY_ACTIONS = {"hold", "annotate"}
POLICY_AGGREGATIONS = {"any_backbone_contacts"}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def value_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def validate_admission_policy(policy):
    """Validate a prospective admission policy without inventing defaults.

    The contact cutoff is fixed to the 4.5 A heavy-atom convention already used by
    S2 geometry QC.  A policy chooses the declared UniProt residue set, strict
    ``lt`` versus inclusive ``le`` comparison and the branch aggregation rule, but
    cannot silently tune a scientific cutoff or add a scoring threshold.
    """
    if not isinstance(policy, dict):
        raise ValueError("epitope_contact_admission must be an object")
    unknown = set(policy) - POLICY_KEYS
    if unknown:
        raise ValueError("Unknown epitope_contact_admission fields: " + ", ".join(sorted(unknown)))
    if not isinstance(policy.get("policy_id"), str) or not policy["policy_id"].strip():
        raise ValueError("epitope_contact_admission needs a non-empty policy_id")
    if not isinstance(policy.get("reason"), str) or not policy["reason"].strip():
        raise ValueError("epitope_contact_admission needs a concrete reason")
    if policy.get("action") not in POLICY_ACTIONS:
        raise ValueError("epitope_contact_admission action must be hold or annotate")
    if policy.get("residue_namespace") != "uniprot":
        raise ValueError("epitope_contact_admission residue_namespace must be uniprot")
    if policy.get("aggregation") not in POLICY_AGGREGATIONS:
        raise ValueError("epitope_contact_admission aggregation must be any_backbone_contacts")
    epitope_ids = policy.get("epitope_ids")
    if epitope_ids is not None:
        if (not isinstance(epitope_ids, list) or not epitope_ids or any(
                not isinstance(value, str) or not value.strip() for value in epitope_ids)):
            raise ValueError("epitope_contact_admission epitope_ids must be a non-empty list when present")
        if len(set(epitope_ids)) != len(epitope_ids):
            raise ValueError("epitope_contact_admission epitope_ids must be unique")
    declared = policy.get("declared_residues")
    if not isinstance(declared, list) or not declared:
        raise ValueError("epitope_contact_admission needs a non-empty declared_residues list")
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in declared):
        raise ValueError("epitope_contact_admission declared_residues must be positive integers")
    if len(set(declared)) != len(declared):
        raise ValueError("epitope_contact_admission declared_residues must be unique")
    contact = policy.get("contact_definition")
    if not isinstance(contact, dict) or set(contact) - CONTACT_KEYS:
        raise ValueError("epitope_contact_admission contact_definition has unsupported fields")
    if contact.get("atoms") != "heavy_atom":
        raise ValueError("epitope_contact_admission contact_definition atoms must be heavy_atom")
    if contact.get("comparison") not in COMPARISONS:
        raise ValueError("epitope_contact_admission contact_definition comparison must be lt or le")
    distance = contact.get("distance_A")
    if isinstance(distance, bool) or not isinstance(distance, (int, float)) or float(distance) != CONTACT_CUTOFF_A:
        raise ValueError("epitope_contact_admission contact_definition distance_A must be the S2 4.5 A convention")
    resume = policy.get("resume_requires")
    if resume is not None and (not isinstance(resume, str) or not resume.strip()):
        raise ValueError("epitope_contact_admission resume_requires must be a non-empty string when present")
    return json.loads(json.dumps(policy))


def _one_letter(residue):
    value = gemmi.find_tabulated_residue(residue.name).one_letter_code.strip().upper()
    return value or None


def _protein_residues(chain):
    # Match src.generators.artifacts: only amino-acid residues carrying a CA
    # advance the ProteinMPNN position counter.
    return [residue for residue in chain
            if gemmi.find_tabulated_residue(residue.name).is_amino_acid()
            and residue.find_atom("CA", "*")]


def _residue_key(residue):
    return (int(residue.seqid.num), str(residue.seqid.icode).strip())


def _heavy_atoms(residue):
    return [atom for atom in residue
            if atom.element.name.upper() not in HEAVY_EXCLUDED_ELEMENTS]


ATOM_SCOPE_CONTRACT = "target_view_atom_scope_v1"
BACKBONE_ATOM_NAMES = {"C", "CA", "N", "O"}


def residue_atom_names(residue):
    """The declared heavy-atom name set one residue actually carries."""
    return tuple(sorted({atom.name for atom in _heavy_atoms(residue)}))


def chain_atom_scope(residue_chain):
    """Declare the atom set a chain actually carries, per residue.

    A measurement that names atoms ``heavy_atom (element not H or D)`` is only
    complete when the measured structure carries side chains: an S2 design frame
    passes per-residue N,CA,C,O for the target copies, so heavy-atom minima on
    that structure are backbone-atom minima.  This helper turns the observed
    per-residue atom sets into a declared, machine-readable scope so a census
    never has to re-derive which atom set a recorded minimum used.

    ``kind`` is ``backbone_only_N_CA_C_O`` when every residue carries exactly the
    backbone atoms, ``all_heavy_atoms`` when every occurrence of every residue
    name carries the same atom set (glycine and alanine legitimately carry only
    backbone plus CB, so the definition is per residue name), and
    ``mixed_heavy_atom_sets`` when some occurrence of a residue name is missing
    atoms that its siblings carry -- exactly the empty-shell defect signal.
    """
    residues = list(residue_chain)
    per_residue = {str(_residue_key(residue)[0]): list(residue_atom_names(residue))
                   for residue in residues}
    if not per_residue:
        kind = "no_atoms"
    elif all(set(names) == BACKBONE_ATOM_NAMES for names in per_residue.values()):
        kind = "backbone_only_N_CA_C_O"
    else:
        # Terminal oxygens legitimately vary per chain terminus; everything else
        # must agree across occurrences of the same residue name.
        def _comparable(names):
            return set(names) - {"OXT", "O1", "O2"}

        expected = {}
        incomplete = []
        for residue, names in zip(residues, per_residue.values()):
            expected[residue.name] = expected.get(residue.name, set()) | _comparable(names)
        for residue, names in zip(residues, per_residue.values()):
            if _comparable(names) != expected[residue.name]:
                incomplete.append(str(_residue_key(residue)[0]))
        kind = "mixed_heavy_atom_sets" if incomplete else "all_heavy_atoms"
        if incomplete:
            return {"atom_scope_contract": ATOM_SCOPE_CONTRACT, "kind": kind,
                    "residue_count": len(per_residue),
                    "incomplete_residues": incomplete,
                    "atom_names_per_residue": per_residue}
    return {"atom_scope_contract": ATOM_SCOPE_CONTRACT, "kind": kind,
            "residue_count": len(per_residue),
            "atom_names_per_residue": per_residue}


def _coordinates(atoms):
    if not atoms:
        return np.empty((0, 3), dtype=float)
    return np.array([[atom.pos.x, atom.pos.y, atom.pos.z] for atom in atoms], dtype=float)


def _close_atoms(first, second, cutoff):
    """Heavy-atom pair counts and per-first-atom closeness for one comparison."""
    if not len(first) or not len(second):
        return {"pairs_lt": 0, "pairs_le": 0, "first_atoms_lt": 0, "first_atoms_le": 0,
                "min_distance_A": None}
    pairs_lt = pairs_le = atoms_lt = atoms_le = 0
    minimum = float("inf")
    for start in range(0, len(first), 256):
        distances = np.linalg.norm(first[start:start + 256, None] - second[None, :], axis=-1)
        below = distances < cutoff
        inclusive = distances <= cutoff
        pairs_lt += int(below.sum())
        pairs_le += int(inclusive.sum())
        atoms_lt += int(below.any(axis=1).sum())
        atoms_le += int(inclusive.any(axis=1).sum())
        minimum = min(minimum, float(distances.min()))
    return {"pairs_lt": pairs_lt, "pairs_le": pairs_le,
            "first_atoms_lt": atoms_lt, "first_atoms_le": atoms_le,
            "min_distance_A": minimum}


NUMBERING_MPNN = "mpnn_position"
NUMBERING_AUTHOR = "author_residue"
NUMBERINGS = {NUMBERING_MPNN, NUMBERING_AUTHOR}


def _resolve_mapped_residue(chain_residues, by_key, row, numbering):
    """Resolve one chain_map row in the explicitly selected numbering namespace.

    S2 ``mpnn_pdb`` files are written by ``src.generators.artifacts`` after every
    chain residue is renumbered to its 1-based chain index (``residue.seqid =
    gemmi.SeqId(position)``), while ``chain_map`` keeps the source author numbers.
    The known S2 format therefore uses ``mpnn_position``.  A non-S2 reference
    complex can declare ``residue_numbering: author_residue`` explicitly.  There is
    no amino-acid-based fallback: repeated residues or a shifted numbering must not
    make the helper select a different residue silently.
    """
    amino_acid = str(row.get("amino_acid") or "").strip().upper()
    if numbering == NUMBERING_MPNN:
        try:
            index = int(row["mpnn_position"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"chain_map row {row.get('chain')}:{row.get('mpnn_position')} "
                             "has no integer mpnn_position") from None
        if not 1 <= index <= len(chain_residues):
            raise ValueError(f"chain_map row {row.get('chain')}:{index} is outside the "
                             f"{len(chain_residues)}-residue chain")
        residue = chain_residues[index - 1]
        basis = NUMBERING_MPNN
    elif numbering == NUMBERING_AUTHOR:
        try:
            key = (int(row["author_residue"]), str(row.get("insertion_code") or "").strip())
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"chain_map row {row.get('chain')}:{row.get('mpnn_position')} "
                             "has no integer author_residue") from None
        if key not in by_key:
            raise ValueError(f"chain_map row {row.get('chain')}:{row.get('mpnn_position')} "
                             f"author residue {key!r} is absent from the explicit author-numbered structure")
        residue = by_key[key]
        basis = NUMBERING_AUTHOR
    else:
        raise ValueError(f"unsupported residue numbering {numbering!r}; use {sorted(NUMBERINGS)}")
    observed = _one_letter(residue)
    if amino_acid and observed != amino_acid:
        raise ValueError(f"chain_map row {row.get('chain')}:{row.get('mpnn_position')} records "
                         f"{amino_acid} but the selected {basis} residue is {observed}; "
                         "refusing a silent numbering mismatch")
    return residue, basis

def _declared_sets(epitope):
    return {
        "epitope_uniprot_residues": sorted({int(value) for value in (epitope.get("uniprot_residues") or [])}),
        "hotspots_uniprot": sorted({int(value) for value in (epitope.get("hotspots_uniprot") or [])}),
        "secondary_hotspots_uniprot": sorted({int(value) for value in (epitope.get("secondary_hotspots_uniprot") or [])}),
    }


def _declared_record(epitope, minima, contacts_lt, contacts_le):
    declared = {}
    for label, residues in _declared_sets(epitope).items():
        present = sorted(set(residues) & set(minima))
        declared[label] = {
            "declared_uniprot_residues": residues,
            "residues_present_in_measured_target": present,
            "residues_absent_from_measured_target": sorted(set(residues) - set(present)),
            "contacts_lt_4.5A": sorted(set(residues) & set(contacts_lt)),
            "contacts_le_4.5A": sorted(set(residues) & set(contacts_le)),
            "min_distance_A": min((minima[value] for value in present), default=None),
        }
    return declared


def _protomer_groups(entries, chain):
    """Group one target chain's mapped rows by recorded protomer identity.

    A homomeric S2 design view merges symmetry-equivalent protomers into one PDB
    chain, so the same UniProt position occurs more than once in ``chain_map``.  The
    recorded ``target_tool_chain`` (the source auth chain) preserves that identity.
    Grouping never overwrites a mapped residue: when the identity is missing and the
    positions repeat, each chain_map row becomes its own identity and the fallback is
    recorded instead of silently keeping only the last row.
    """
    recorded = [str(entry[PROTOMER_IDENTITY_FIELD]) for entry in entries
                if entry.get(PROTOMER_IDENTITY_FIELD) not in (None, "")]
    if len(recorded) == len(entries):
        groups = {}
        for entry, label in zip(entries, recorded):
            groups.setdefault(label, []).append(entry)
        if all(len(items) == len({item["uniprot_position"] for item in items})
               for items in groups.values()):
            return groups, PROTOMER_BASIS_RECORDED, None
        note = ("a recorded protomer repeats a UniProt position; using one identity per "
                "chain_map row so no residue is overwritten")
    else:
        positions = [entry["uniprot_position"] for entry in entries]
        if len(positions) == len(set(positions)):
            return {chain: list(entries)}, PROTOMER_BASIS_CHAIN, None
        note = ("target_tool_chain is absent for some mapped rows and UniProt positions repeat "
                "inside the target chain; using one identity per chain_map row so no residue "
                "is overwritten")
    return ({f"row:{entry['mpnn_position']}": [entry] for entry in entries},
            PROTOMER_BASIS_ROW, note)


def _position_measurement(design_atoms, all_binder_atoms, entries):
    """Per-UniProt-position minima and contact sets without collapsing protomers."""
    by_position = {}
    for entry in entries:
        by_position.setdefault(entry["uniprot_position"], []).append(entry)
    minima, contacts_lt, contacts_le, contacts_lt_all, contacts_le_all = {}, set(), set(), set(), set()
    for position, items in by_position.items():
        arrays = [array for array in (_coordinates(_heavy_atoms(item["residue"])) for item in items)
                  if len(array)]
        if not arrays:
            continue
        coordinates = arrays[0] if len(arrays) == 1 else np.concatenate(arrays, axis=0)
        distances = np.linalg.norm(design_atoms[:, None] - coordinates[None, :], axis=-1)
        minima[position] = float(distances.min())
        if bool((distances < CONTACT_CUTOFF_A).any()):
            contacts_lt.add(position)
        if bool((distances <= CONTACT_CUTOFF_A).any()):
            contacts_le.add(position)
        all_distances = np.linalg.norm(all_binder_atoms[:, None] - coordinates[None, :], axis=-1)
        if bool((all_distances < CONTACT_CUTOFF_A).any()):
            contacts_lt_all.add(position)
        if bool((all_distances <= CONTACT_CUTOFF_A).any()):
            contacts_le_all.add(position)
    return {"mapped_residue_count": len(by_position), "minima": minima,
            "contacts_lt": contacts_lt, "contacts_le": contacts_le,
            "contacts_lt_all": contacts_lt_all, "contacts_le_all": contacts_le_all}


def _position_record(result, design_atoms, entries, *, epitope, target_chain, protomer):
    atoms = _coordinates([atom for entry in entries for atom in _heavy_atoms(entry["residue"])])
    return {
        "target_chain": target_chain,
        "protomer": protomer,
        "mapped_residue_count": len(entries),
        "measured_residue_rows": len(entries),
        "unique_uniprot_positions": result["mapped_residue_count"],
        "min_heavy_atom_distance_A": (min(result["minima"].values())
                                      if result["minima"] else None),
        "residue_min_distance_A": {str(key): value for key, value in sorted(result["minima"].items())},
        "contacts_from_design_positions_lt_4.5A": sorted(result["contacts_lt"]),
        "contacts_from_design_positions_le_4.5A": sorted(result["contacts_le"]),
        "contacts_from_all_binder_lt_4.5A": sorted(result["contacts_lt_all"]),
        "contacts_from_all_binder_le_4.5A": sorted(result["contacts_le_all"]),
        "declared_sets": _declared_record(epitope, result["minima"],
                                          result["contacts_lt"], result["contacts_le"]),
        "design_atom_pair_counts": _close_atoms(design_atoms, atoms, CONTACT_CUTOFF_A),
    }


def _chain_protomer_measurement(design_atoms, all_binder_atoms, entries, epitope):
    """Measure one target chain per protomer and aggregate across protomers."""
    chain = entries[0]["chain"]
    groups, basis, note = _protomer_groups(entries, chain)
    protomers = {}
    row_labels = {str(entry["mpnn_position"]): label
                  for label, group_entries in groups.items() for entry in group_entries}
    aggregate_minima = {}
    aggregate = {"lt": set(), "le": set(), "lt_all": set(), "le_all": set()}
    for label in sorted(groups):
        group_entries = groups[label]
        result = _position_measurement(design_atoms, all_binder_atoms, group_entries)
        protomers[label] = _position_record(result, design_atoms, group_entries, epitope=epitope,
                                            target_chain=chain, protomer=label)
        for position, value in result["minima"].items():
            aggregate_minima[position] = min(aggregate_minima.get(position, float("inf")), value)
        for key, source in (("lt", "contacts_lt"), ("le", "contacts_le"),
                            ("lt_all", "contacts_lt_all"), ("le_all", "contacts_le_all")):
            aggregate[key].update(result[source])
    chain_atoms = _coordinates([atom for entry in entries for atom in _heavy_atoms(entry["residue"])])
    block = {
        "target_chain": chain,
        "protomer_count": len(groups),
        "protomer_labels": sorted(groups),
        # Count what was measured, not how many UniProt positions exist: a merged
        # homomeric design view maps the same position once per protomer.
        "mapped_residue_count": len(entries),
        "measured_residue_rows": len(entries),
        "unique_uniprot_positions": len({entry["uniprot_position"] for entry in entries}),
        "residue_min_distance_A": {str(key): value for key, value in sorted(aggregate_minima.items())},
        "contacts_from_design_positions_lt_4.5A": sorted(aggregate["lt"]),
        "contacts_from_design_positions_le_4.5A": sorted(aggregate["le"]),
        "contacts_from_all_binder_lt_4.5A": sorted(aggregate["lt_all"]),
        "contacts_from_all_binder_le_4.5A": sorted(aggregate["le_all"]),
        "design_atom_pair_counts": _close_atoms(design_atoms, chain_atoms, CONTACT_CUTOFF_A),
        "protomer_identity_basis": basis,
        "protomers": protomers,
    }
    if note:
        block["protomer_identity_note"] = note
    return block, protomers, aggregate_minima, row_labels


def _anchor_resolution(epitope, chain_prototers):
    """Name the protomer the frozen epitope was declared on, never guessing."""
    declared = epitope.get(ANCHOR_TOOL_CHAIN_FIELD)
    if not isinstance(declared, str) or not declared.strip():
        return {"epitope_tool_chain": None, "anchor_prototmer": None,
                "target_chain": None, "basis": ANCHOR_TOOL_CHAIN_FIELD,
                "reason": "the frozen epitope entry records no tool_chain, so no anchor protomer can be named"}
    declared = declared.strip()
    matches = [chain for chain, protomers in chain_prototers.items() if declared in protomers]
    if len(matches) != 1:
        return {"epitope_tool_chain": declared, "anchor_prototmer": None,
                "target_chain": None, "basis": ANCHOR_TOOL_CHAIN_FIELD,
                "reason": (f"epitope tool_chain {declared!r} resolves to {len(matches)} target "
                           "chain(s) of measured protomers; refusing to guess the anchor")}
    return {"epitope_tool_chain": declared, "anchor_prototmer": declared,
            "target_chain": matches[0], "basis": ANCHOR_TOOL_CHAIN_FIELD, "reason": None}


def _scope_record(epitope, minima, contacts_lt, contacts_le, contacts_lt_all, contacts_le_all,
                  *, scope, measured_residue_rows, target_chains,
                  target_chain=None, protomer=None):
    """One comparable measurement scope (aggregate or anchor protomer).

    Each scope names itself and counts the residue rows it actually measured, so an
    anchor-prototmer scope can never be mistaken for the aggregate scope.
    """
    return {
        "scope": scope,
        "target_chains": sorted(target_chains),
        "target_chain": target_chain,
        "protomer": protomer,
        "mapped_residue_count": measured_residue_rows,
        "measured_residue_rows": measured_residue_rows,
        "unique_uniprot_positions": len(minima),
        "min_heavy_atom_distance_A": min(minima.values()) if minima else None,
        "target_residue_min_distance_A": {str(key): value for key, value in sorted(minima.items())},
        "contacts": {
            "design_positions_to_target_lt_4.5A": sorted(contacts_lt),
            "design_positions_to_target_le_4.5A": sorted(contacts_le),
            "all_binder_to_target_lt_4.5A": sorted(contacts_lt_all),
            "all_binder_to_target_le_4.5A": sorted(contacts_le_all),
        },
        "declared_sets": _declared_record(epitope, minima, contacts_lt, contacts_le),
    }


def _declared_patch_scope(scope_record):
    """A declared-patch readout that names its own protomer scope and counts contacts."""
    declared = scope_record["declared_sets"]
    return {
        "scope": scope_record["scope"],
        "target_chains": list(scope_record["target_chains"]),
        "target_chain": scope_record["target_chain"],
        "protomer": scope_record["protomer"],
        "mapped_residue_count": scope_record["mapped_residue_count"],
        "min_distance_A": scope_record["min_heavy_atom_distance_A"],
        "declared_sets": declared,
        "contact_counts": {label: {"lt": len(record["contacts_lt_4.5A"]),
                                   "le": len(record["contacts_le_4.5A"])}
                           for label, record in declared.items()},
    }


def _legacy_v1_measurement(design_atoms, all_binder_atoms, mapped, epitope, contacting_design_positions):
    """Reproduce the frozen s2_epitope_contacts_v1 values for the existing fields.

    v1 keyed target atoms by UniProt position alone, so on a homomeric target the
    last mapped protomer overwrote the earlier ones.  Those values remain the
    recorded, byte-identical meaning of the document's existing fields; the
    protomer-aware measurement is reported separately under ``protomer_measurement``.
    """
    by_chain = {}
    residue_minimum = {}
    for chain in sorted({entry["chain"] for entry in mapped}):
        entries = [entry for entry in mapped if entry["chain"] == chain]
        atoms_by_position = {entry["uniprot_position"]: _coordinates(_heavy_atoms(entry["residue"]))
                             for entry in entries}
        minima, contacts_lt, contacts_le, contacts_lt_all, contacts_le_all = {}, set(), set(), set(), set()
        for position, coordinates in atoms_by_position.items():
            if not len(coordinates):
                continue
            distances = np.linalg.norm(design_atoms[:, None] - coordinates[None, :], axis=-1)
            minima[position] = float(distances.min())
            if bool((distances < CONTACT_CUTOFF_A).any()):
                contacts_lt.add(position)
            if bool((distances <= CONTACT_CUTOFF_A).any()):
                contacts_le.add(position)
            all_distances = np.linalg.norm(all_binder_atoms[:, None] - coordinates[None, :], axis=-1)
            if bool((all_distances < CONTACT_CUTOFF_A).any()):
                contacts_lt_all.add(position)
            if bool((all_distances <= CONTACT_CUTOFF_A).any()):
                contacts_le_all.add(position)
        chain_atoms = _coordinates([atom for entry in entries for atom in _heavy_atoms(entry["residue"])])
        by_chain[chain] = {
            "mapped_residue_count": len(atoms_by_position),
            "residue_min_distance_A": {str(key): value for key, value in sorted(minima.items())},
            "contacts_from_design_positions_lt_4.5A": sorted(contacts_lt),
            "contacts_from_design_positions_le_4.5A": sorted(contacts_le),
            "contacts_from_all_binder_lt_4.5A": sorted(contacts_lt_all),
            "contacts_from_all_binder_le_4.5A": sorted(contacts_le_all),
            "design_atom_pair_counts": _close_atoms(design_atoms, chain_atoms, CONTACT_CUTOFF_A),
        }
        for position, value in minima.items():
            residue_minimum[position] = min(residue_minimum.get(position, float("inf")), value)
    design_contacts_lt = {position for chain in by_chain.values()
                          for position in chain["contacts_from_design_positions_lt_4.5A"]}
    design_contacts_le = {position for chain in by_chain.values()
                          for position in chain["contacts_from_design_positions_le_4.5A"]}
    all_contacts_lt = {position for chain in by_chain.values()
                       for position in chain["contacts_from_all_binder_lt_4.5A"]}
    all_contacts_le = {position for chain in by_chain.values()
                       for position in chain["contacts_from_all_binder_le_4.5A"]}
    return {
        "min_heavy_atom_distance_A": min(residue_minimum.values()) if residue_minimum else float("inf"),
        "target_residue_min_distance_A": {str(key): value for key, value in sorted(residue_minimum.items())},
        "contacts": {
            "design_positions_to_target_lt_4.5A": sorted(design_contacts_lt),
            "design_positions_to_target_le_4.5A": sorted(design_contacts_le),
            "all_binder_to_target_lt_4.5A": sorted(all_contacts_lt),
            "all_binder_to_target_le_4.5A": sorted(all_contacts_le),
            "design_positions_contacting_target_lt_4.5A": list(contacting_design_positions),
            "by_target_chain": by_chain,
        },
        "declared_sets": _declared_record(epitope, residue_minimum, design_contacts_lt, design_contacts_le),
    }


def measure_backbone(structure_path, record, epitope):
    """Measure design-position contacts to mapped target residues in one S2 pose.

    ``record`` is one row of ``backbones.json``; ``epitope`` is the frozen S2
    ``epitopes.yaml`` entry for that row.  The returned positions are always in
    the namespace named by the label (UniProt), never a mixture of author and
    construct numbering.
    """
    structure_path = Path(structure_path)
    structure = gemmi.read_structure(str(structure_path))
    if not len(structure):
        raise ValueError(f"{structure_path} has no coordinate model")
    model = structure[0]
    chains = {chain.name: chain for chain in model}
    binder_chain = record.get("binder_chain")
    if binder_chain not in chains:
        raise ValueError(f"binder chain {binder_chain!r} is absent from {structure_path.name}")
    rows = record.get("chain_map") or []
    if not rows:
        raise ValueError("backbone record has no chain_map")
    numbering = (record["residue_numbering"] if "residue_numbering" in record
                 else NUMBERING_MPNN)
    numbering_source = "explicit_record" if "residue_numbering" in record else "default_s2_mpnn_pdb_format"
    if numbering not in NUMBERINGS:
        raise ValueError(f"unsupported residue_numbering {numbering!r}; use {sorted(NUMBERINGS)}")
    chain_residues = {name: _protein_residues(chain) for name, chain in chains.items()}
    chain_by_key = {name: {_residue_key(residue): residue for residue in residues}
                    for name, residues in chain_residues.items()}

    binder_rows = [row for row in rows if row.get("chain") == binder_chain]
    target_rows = [row for row in rows if row.get("chain") != binder_chain]
    design_positions = sorted({int(value) for value in record.get("design_positions") or []})
    by_position = {int(row["mpnn_position"]): row for row in binder_rows}
    design_residues, design_resolution = [], {}
    for position in design_positions:
        row = by_position.get(position)
        if row is None:
            raise ValueError(f"design position {position} has no binder chain_map row")
        residue, basis = _resolve_mapped_residue(chain_residues[binder_chain],
                                                chain_by_key[binder_chain], row, numbering)
        design_residues.append(residue)
        design_resolution[str(position)] = {
            "mpnn_position": position,
            "source_author_residue": row.get("author_residue"),
            "source_insertion_code": row.get("insertion_code"),
            "loaded_author_residue": _residue_key(residue)[0],
            "loaded_insertion_code": _residue_key(residue)[1],
            "basis": basis,
        }

    mapped = []
    unmapped = []
    for row in target_rows:
        chain = row.get("chain")
        position = row.get("target_uniprot_position")
        if chain not in chains or position is None:
            unmapped.append({"chain": chain, "mpnn_position": row.get("mpnn_position"),
                             "reason": "missing chain or target_uniprot_position"})
            continue
        try:
            residue, basis = _resolve_mapped_residue(chain_residues[chain], chain_by_key[chain],
                                                    row, numbering)
        except ValueError as exc:
            unmapped.append({"chain": chain, "mpnn_position": row.get("mpnn_position"),
                             "target_uniprot_position": position, "reason": str(exc)})
            continue
        mapped.append({"chain": chain, "uniprot_position": int(position),
                       "residue": residue, "basis": basis,
                       "mpnn_position": row.get("mpnn_position"),
                       "target_tool_chain": row.get(PROTOMER_IDENTITY_FIELD),
                       "source_author_residue": row.get("author_residue"),
                       "source_insertion_code": row.get("insertion_code"),
                       "loaded_author_residue": _residue_key(residue)[0],
                       "loaded_insertion_code": _residue_key(residue)[1]})

    design_atoms = _coordinates([atom for residue in design_residues for atom in _heavy_atoms(residue)])
    all_binder_atoms = _coordinates([atom for residue in chain_residues[binder_chain]
                                     for atom in _heavy_atoms(residue)])
    target_atoms = _coordinates([atom for entry in mapped for atom in _heavy_atoms(entry["residue"])])
    if not len(design_atoms) or not len(target_atoms):
        raise ValueError("design or target heavy atoms are empty; cannot measure an interface")

    contacting_design_positions = []
    for position, residue in zip(design_positions, design_residues):
        residue_atoms = _coordinates(_heavy_atoms(residue))
        if len(residue_atoms) and bool((np.linalg.norm(
                residue_atoms[:, None] - target_atoms[None, :], axis=-1) < CONTACT_CUTOFF_A).any()):
            contacting_design_positions.append(position)
    legacy = _legacy_v1_measurement(design_atoms, all_binder_atoms, mapped, epitope,
                                    contacting_design_positions)

    chain_prototers = {}
    chain_protomer_blocks = {}
    per_prototmer = {}
    aggregate_minima = {}
    aggregate_sets = {"lt": set(), "le": set(), "lt_all": set(), "le_all": set()}
    for chain in sorted({entry["chain"] for entry in mapped}):
        entries = [entry for entry in mapped if entry["chain"] == chain]
        block, protomers, minima, row_labels = _chain_protomer_measurement(
            design_atoms, all_binder_atoms, entries, epitope)
        chain_prototers[chain] = protomers
        chain_protomer_blocks[chain] = {
            "target_chain": chain,
            "protomer_identity_basis": block["protomer_identity_basis"],
            "protomer_count": block["protomer_count"],
            "protomer_labels": block["protomer_labels"],
            "mapped_residue_count": block["mapped_residue_count"],
            "measured_residue_rows": block["measured_residue_rows"],
            "unique_uniprot_positions": block["unique_uniprot_positions"],
            "protomers": protomers,
            "row_prototmer_labels": row_labels,
        }
        if "protomer_identity_note" in block:
            chain_protomer_blocks[chain]["protomer_identity_note"] = block["protomer_identity_note"]
        for label in block["protomer_labels"]:
            protomer_record = protomers[label]
            per_prototmer[f"{chain}/{label}"] = {
                "target_chain": chain,
                "protomer": label,
                "protomer_identity_basis": block["protomer_identity_basis"],
                "mapped_residue_count": protomer_record["mapped_residue_count"],
                "unique_uniprot_positions": protomer_record["unique_uniprot_positions"],
                "min_heavy_atom_distance_A": protomer_record["min_heavy_atom_distance_A"],
                "contacts": {
                    "design_positions_to_target_lt_4.5A": protomer_record["contacts_from_design_positions_lt_4.5A"],
                    "design_positions_to_target_le_4.5A": protomer_record["contacts_from_design_positions_le_4.5A"],
                    "all_binder_to_target_lt_4.5A": protomer_record["contacts_from_all_binder_lt_4.5A"],
                    "all_binder_to_target_le_4.5A": protomer_record["contacts_from_all_binder_le_4.5A"],
                },
                "declared_sets": protomer_record["declared_sets"],
            }
        for position, value in minima.items():
            aggregate_minima[position] = min(aggregate_minima.get(position, float("inf")), value)
        for key, source in (("lt", "contacts_from_design_positions_lt_4.5A"),
                            ("le", "contacts_from_design_positions_le_4.5A"),
                            ("lt_all", "contacts_from_all_binder_lt_4.5A"),
                            ("le_all", "contacts_from_all_binder_le_4.5A")):
            aggregate_sets[key].update(block[source])

    anchor_resolution = _anchor_resolution(epitope, chain_prototers)
    target_chains = sorted({entry["chain"] for entry in mapped})
    protomer_measurement = {
        "scope": ("additive protomer-aware measurement; it does not replace or change any frozen "
                  "s2_epitope_contacts_v1 field in this document"),
        "readout_version": READOUT_VERSION,
        "readout_note": ("read protomer_measurement.per_prototmer, .anchor_prototmer_only and "
                          ".declared_patch for a protomer-scoped count; the top-level declared_sets "
                          "field is the frozen v1 single-prototmer collapse"),
        "grouping_rule": ("target atoms are grouped by (recorded protomer identity, UniProt position); "
                          "no protomer overwrites another"),
        "protomer_identity_field": ("chain_map target_tool_chain when recorded, else the target chain "
                                    "name, else one identity per chain_map row"),
        "binder_scope": "recorded design_positions only for the contact sets; all-binder sets reported separately",
        "atoms": "heavy_atom (element not H or D)",
        "distance_A": CONTACT_CUTOFF_A,
        "strict_contacts": "target residue has an atom with distance < 4.5 A",
        "inclusive_contacts": "target residue has an atom with distance <= 4.5 A",
        "epitope_tool_chain": anchor_resolution["epitope_tool_chain"],
        "anchor_resolution": anchor_resolution,
        "per_target_chain": chain_protomer_blocks,
        "per_prototmer": per_prototmer,
        "aggregate_across_protomers": _scope_record(
            epitope, aggregate_minima,
            aggregate_sets["lt"], aggregate_sets["le"],
            aggregate_sets["lt_all"], aggregate_sets["le_all"],
            scope="aggregate_across_protomers", measured_residue_rows=len(mapped),
            target_chains=target_chains),
        "anchor_prototmer_only": None,
    }
    if anchor_resolution["anchor_prototmer"]:
        anchor_chain = anchor_resolution["target_chain"]
        anchor_record = chain_prototers[anchor_chain][anchor_resolution["anchor_prototmer"]]
        anchor_minima = {int(key): value
                         for key, value in anchor_record["residue_min_distance_A"].items()}
        anchor_scope = _scope_record(
            epitope, anchor_minima,
            set(anchor_record["contacts_from_design_positions_lt_4.5A"]),
            set(anchor_record["contacts_from_design_positions_le_4.5A"]),
            set(anchor_record["contacts_from_all_binder_lt_4.5A"]),
            set(anchor_record["contacts_from_all_binder_le_4.5A"]),
            scope="anchor_prototmer_only",
            measured_residue_rows=anchor_record["mapped_residue_count"],
            target_chains=[anchor_chain], target_chain=anchor_chain,
            protomer=anchor_resolution["anchor_prototmer"])
        anchor_scope["design_atom_pair_counts"] = anchor_record["design_atom_pair_counts"]
        protomer_measurement["anchor_prototmer_only"] = anchor_scope
    protomer_measurement["declared_patch"] = {
        "readout_version": READOUT_VERSION,
        "declared_residues": _declared_sets(epitope),
        "frozen_declared_sets_scope": LEGACY_DECLARED_SCOPE,
        "note": ("the top-level declared_sets field is the frozen s2_epitope_contacts_v1 "
                 "single-prototmer collapse (atoms grouped by UniProt position alone, so the last "
                 "mapped protomer defines it); it is retained byte-identically and is not a "
                 "protomer-scoped declared-patch count.  Read this block instead."),
        "anchor_prototmer": anchor_resolution["anchor_prototmer"],
        "anchor_target_chain": anchor_resolution["target_chain"],
        "scopes": {
            "anchor_prototmer_only": (None if protomer_measurement["anchor_prototmer_only"] is None
                                      else _declared_patch_scope(
                                          protomer_measurement["anchor_prototmer_only"])),
            "aggregate_across_protomers": _declared_patch_scope(
                protomer_measurement["aggregate_across_protomers"]),
            "per_prototmer": {key: {
                "scope": "per_prototmer",
                "target_chains": [entry["target_chain"]],
                "target_chain": entry["target_chain"],
                "protomer": entry["protomer"],
                "mapped_residue_count": entry["mapped_residue_count"],
                "min_distance_A": entry["min_heavy_atom_distance_A"],
                "declared_sets": entry["declared_sets"],
                "contact_counts": {label: {"lt": len(decs["contacts_lt_4.5A"]),
                                           "le": len(decs["contacts_le_4.5A"])}
                                   for label, decs in entry["declared_sets"].items()},
            } for key, entry in per_prototmer.items()},
        },
    }
    return {
        "measurement_version": MEASUREMENT_VERSION,
        "readout_version": READOUT_VERSION,
        "status": "MEASURED",
        "backbone": {
            "display_id": record.get("display_id"),
            "parent_backbone_id": record.get("parent_backbone_id"),
            "epitope_id": record.get("epitope_id"),
            "branch_id": record.get("branch_id"),
            "binder_chain": binder_chain,
        },
        "inputs": {
            "structure_path": str(structure_path),
            "structure_sha256": file_sha256(structure_path),
            "chain_map_digest": value_digest(rows),
            "chain_map_source": "backbones.json chain_map (mpnn_position -> target_uniprot_position)",
            "residue_numbering": numbering,
            "residue_numbering_source": numbering_source,
            "epitope_id": epitope.get("epitope_id"),
            "epitope_declared_sets_digest": value_digest(_declared_sets(epitope)),
        },
        "convention": {
            "atoms": "heavy_atom (element not H or D)",
            "distance_A": CONTACT_CUTOFF_A,
            "strict_contacts": "target residue has an atom with distance < 4.5 A",
            "inclusive_contacts": "target residue has an atom with distance <= 4.5 A",
            "binder_scope": "recorded design_positions only for the admission set; all-binder contacts reported separately",
            "target_scope": "target chain residues with a recorded target_uniprot_position",
            "target_atom_scope": {name: chain_atom_scope(chain_residues[name])
                                   for name in sorted({entry["chain"] for entry in mapped})},
            "binder_atom_scope": chain_atom_scope(chain_residues[binder_chain]),
            "target_atom_scope_note": ("heavy_atom means the atoms present in the measured structure; "
                                        "when the declared target atom scope is backbone_only_N_CA_C_O, "
                                        "every heavy-atom minimum in this document is a backbone-atom "
                                        "minimum and target side chains are absent from this measurement"),
            "residue_identity": "target_uniprot_position; author/construct/tool numbering never mixed into these sets",
            "residue_numbering": numbering,
            "residue_numbering_source": numbering_source,
            "design_resolution_basis": design_resolution,
        },
        "mapping": {
            "target_chains": sorted({entry["chain"] for entry in mapped}),
            "mapped_target_residues": len(mapped),
            "unmapped_target_rows": unmapped,
            "residue_numbering": numbering,
            "target_chain_map_basis": sorted({entry["basis"] for entry in mapped}),
            "target_chain_rows": [{"chain": entry["chain"],
                                   "mpnn_position": entry["mpnn_position"],
                                   "target_uniprot_position": entry["uniprot_position"],
                                   "source_author_residue": entry["source_author_residue"],
                                   "source_insertion_code": entry["source_insertion_code"],
                                   "loaded_author_residue": entry["loaded_author_residue"],
                                   "loaded_insertion_code": entry["loaded_insertion_code"]}
                                  for entry in mapped],
        },
        "contacts": legacy["contacts"],
        "protomer_measurement": protomer_measurement,
        "min_heavy_atom_distance_A": legacy["min_heavy_atom_distance_A"],
        "target_residue_min_distance_A": legacy["target_residue_min_distance_A"],
        "declared_sets": legacy["declared_sets"],
        "limits": [
            "A measured pose contact is not a binding, affinity, specificity or experimental result.",
            "This measurement uses target chain residues with a recorded UniProt mapping; unmodelled or unmapped residues are absent, not contacted.",
            "The S2 pose is a generator model.  Later cofold predictions can contact the same epitope even when this pose does not, so a policy hold means untested under this policy, not a scientific negative.",
            "When the declared target atom scope is backbone_only_N_CA_C_O, the recorded heavy-atom minima are backbone-atom minima; side-chain proximity is outside this measurement and a backbone-atom minimum is not a heavy-atom contact-free claim.",
        ],
        "protomer_limits": [
            "The frozen s2_epitope_contacts_v1 fields in this document are retained byte-identically; protomer-aware values live only under protomer_measurement.",
            "The aggregate across protomers and the anchor-prototmer-only result are both recorded; whether a contact on a symmetry-equivalent protomer should admit a homomeric design is a scientific-contract question, not decided by this measurement.",
            "A recorded v1 homomeric hold or pass is of unknown correctness; re-measure through v2 instead of rewriting the old document.",
            "The top-level declared_sets field is the frozen v1 single-prototmer collapse; a declared-patch count must be read from protomer_measurement.declared_patch or protomer_measurement.per_prototmer, never from that field.",
        ],
    }


def _write_measurement(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _measurement_candidates(run_path, task_id):
    folder = run_path / "2_subagent_tasks" / task_id
    if not folder.is_dir():
        return []
    return sorted(folder.glob("epitope_contacts*.json"))


def _structure_identity_inputs(run_path, records):
    structures = []
    for record in records:
        relative = record.get("mpnn_pdb")
        path = run_path / relative if relative else None
        structures.append({
            "display_id": record.get("display_id"),
            "parent_backbone_id": record.get("parent_backbone_id"),
            "path": relative,
            "sha256": file_sha256(path) if path is not None and path.is_file() else None,
            "exists": bool(path is not None and path.is_file()),
            "chain_map_digest": value_digest(record.get("chain_map") or []),
            "residue_numbering": (record["residue_numbering"] if "residue_numbering" in record
                                  else NUMBERING_MPNN),
        })
    return structures


def _measurement_identity_inputs(run_path, task, run, records, backbones_file,
                                 epitopes_file, policy):
    return {
        "measurement_version": MEASUREMENT_VERSION,
        "readout_version": READOUT_VERSION,
        "task_key": task.get("key"),
        "task_id": task.get("task_id"),
        "run_uid": run.get("run_uid"),
        "branch_id": task.get("branch_id"),
        "batch_id": task.get("batch_id"),
        "strategy_version": (task.get("budget") or {}).get("strategy_version", 1),
        "backbones_json": {"path": str(backbones_file.relative_to(run_path)),
                           "sha256": file_sha256(backbones_file)},
        "epitopes_yaml": {"path": str(epitopes_file.relative_to(run_path)),
                          "sha256": file_sha256(epitopes_file)},
        "structures": _structure_identity_inputs(run_path, records),
        "policy_digest": (policy or {}).get("policy_digest"),
        "policy_id": (policy or {}).get("policy_id"),
        "policy_strategy_version": (policy or {}).get("strategy_version"),
        "policy_action": (policy or {}).get("action"),
    }


def _coverage_values(minimum, contacts, declared):
    measurable = sorted(set(declared) & {int(key) for key in minimum})
    unmeasured = sorted(set(declared) - set(measurable))
    contacted = sorted(set(declared) & set(contacts))
    return {
        "measured_declared_residues": measurable,
        "unmeasured_declared_residues": unmeasured,
        "contacted_declared_residues": contacted,
        "coverage_status": "complete" if not unmeasured else ("partial" if measurable else "none"),
        "min_distance_to_measured_declared_A": min(
            (minimum[str(value)] for value in measurable if str(value) in minimum), default=None),
    }


def _coverage_for(measurement, declared, comparison):
    return _coverage_values(
        measurement.get("target_residue_min_distance_A") or {},
        measurement.get("contacts", {}).get(
            f"design_positions_to_target_{comparison}_4.5A", []),
        declared)


def _admission_for(measurements, policy, strategy_version):
    if not policy:
        return {"status": "NOT_CONFIGURED", "hold": False,
                "reason": "no prospective epitope-contact admission policy on this run"}
    if policy.get("strategy_version") not in {None, strategy_version}:
        return {"status": "NOT_APPLICABLE", "hold": False,
                "reason": "policy was frozen for a different strategy window",
                "policy_id": policy["policy_id"], "policy_digest": policy.get("policy_digest")}
    named = policy.get("epitope_ids") or []

    def selected(measurement):
        epitope_id = (measurement.get("backbone") or {}).get("epitope_id")
        return not named or epitope_id in named

    selected_measurements = [measurement for measurement in measurements if selected(measurement)]
    if not selected_measurements:
        if named and any((measurement.get("backbone") or {}).get("epitope_id")
                         and (measurement.get("backbone") or {}).get("epitope_id") not in named
                         for measurement in measurements):
            return {"status": "NOT_APPLICABLE", "hold": False,
                    "reason": "S2 batch has no backbone for the policy epitope_ids",
                    "policy_id": policy["policy_id"], "policy_digest": policy.get("policy_digest")}
    applicable = [measurement for measurement in selected_measurements
                  if measurement.get("status") == "MEASURED"]
    unavailable = [measurement for measurement in selected_measurements
                   if measurement.get("status") != "MEASURED"]
    declared = set(policy["declared_residues"])
    any_contact = False
    declared_measured = set()
    declared_contacted = set()
    per_backbone = []
    comparison = policy["contact_definition"]["comparison"]
    for measurement in applicable:
        coverage = _coverage_for(measurement, declared, comparison)
        contacts = coverage["contacted_declared_residues"]
        any_contact = any_contact or bool(contacts)
        declared_measured.update(coverage["measured_declared_residues"])
        declared_contacted.update(contacts)
        per_backbone.append({
            "display_id": measurement["backbone"].get("display_id"),
            "parent_backbone_id": measurement["backbone"].get("parent_backbone_id"),
            "status": ("CONTACTED" if contacts else
                       ("DECLARED_SET_UNMEASURABLE" if not coverage["measured_declared_residues"]
                        else "NO_DECLARED_CONTACT")),
            "contacts_from_design_positions": sorted(measurement["contacts"][
                f"design_positions_to_target_{comparison}_4.5A"]),
            "declared_residue_contacts": contacts,
            "measured_declared_residues": coverage["measured_declared_residues"],
            "unmeasured_declared_residues": coverage["unmeasured_declared_residues"],
            "coverage_status": coverage["coverage_status"],
            "min_distance_to_measured_declared_A": coverage["min_distance_to_measured_declared_A"],
            "min_heavy_atom_distance_A": measurement["min_heavy_atom_distance_A"],
        })
    for measurement in unavailable:
        per_backbone.append({
            "display_id": (measurement.get("backbone") or {}).get("display_id"),
            "parent_backbone_id": (measurement.get("backbone") or {}).get("parent_backbone_id"),
            "status": "MEASUREMENT_UNAVAILABLE", "reason": measurement.get("reason"),
            "measured_declared_residues": [],
            "unmeasured_declared_residues": sorted(declared),
            "coverage_status": "unavailable",
        })
    unmeasured_declared = sorted(declared - declared_measured)
    coverage_status = ("unavailable" if not applicable else
                       ("complete" if not unmeasured_declared else "partial"))
    coverage = {
        "status": coverage_status,
        "declared_residues": sorted(declared),
        "measured_declared_residues": sorted(declared_measured),
        "unmeasured_declared_residues": unmeasured_declared,
        "contacted_declared_residues": sorted(declared_contacted),
        "measured_backbone_count": len(applicable),
        "unavailable_backbone_count": len(unavailable),
    }
    if policy["action"] == "annotate":
        reason = "annotate_only_policy"
    elif any_contact:
        reason = None
    elif unavailable or not applicable:
        reason = "epitope_contact_measurement_unavailable"
    elif unmeasured_declared:
        reason = "epitope_declared_residues_unmeasured"
    else:
        reason = "epitope_not_contacted"
    hold = policy["action"] == "hold" and not any_contact
    status = ("ANNOTATED" if policy["action"] == "annotate" else
              ("HOLD" if hold else ("PASS" if any_contact else "UNAVAILABLE")))
    return {
        "status": status,
        "hold": hold,
        "reason": reason,
        "policy_id": policy["policy_id"],
        "policy_digest": policy.get("policy_digest"),
        "policy_frozen_at": policy.get("frozen_at"),
        "action": policy["action"],
        "epitope_ids": list(named),
        "epitope_scope": "named_epitopes" if named else "all_s2_backbones_in_window",
        "strategy_version": policy.get("strategy_version"),
        "declared_residues": sorted(declared),
        "declared_residue_namespace": policy["residue_namespace"],
        "contact_definition": {**policy["contact_definition"],
                               "binder_scope": "design_positions",
                               "target_residue_namespace": "uniprot"},
        "aggregation": policy["aggregation"],
        "protomer_evidence": _protomer_evidence(measurements, policy, strategy_version),
        "coverage": coverage,
        "per_backbone": per_backbone,
        "held_backbones": [entry["display_id"] for entry in per_backbone
                           if entry["status"] != "CONTACTED"],
        "resume_requires": policy.get("resume_requires") or (
            "Explicit operator resume (campaign-control resume --branch-id) or a new prospective "
            "policy; held backbones remain untested under this policy"),
        "review_path": "Inspect this measurement file and the retained S2 backbones before resume",
    }


def _protomer_evidence(measurements, policy, strategy_version):
    """Report both protomer scopes next to the unchanged v1-driven verdict.

    The admission verdict continues to consume the frozen s2_epitope_contacts_v1
    fields.  This additive block records what the protomer-aware measurement shows
    under the aggregate and the anchor-prototmer-only scope, so the independent
    scientific-contract review, not this code, decides whether a symmetry-mate
    contact may drive a homomeric admission verdict.
    """
    if not policy:
        return None
    if policy.get("strategy_version") not in {None, strategy_version}:
        return None
    declared = set(policy["declared_residues"])
    comparison = policy["contact_definition"]["comparison"]
    named = policy.get("epitope_ids") or []
    aggregate_contacted = set()
    anchor_contacted = set()
    anchor_measured = set()
    per_backbone = []
    for measurement in measurements:
        if measurement.get("status") != "MEASURED":
            continue
        epitope_id = (measurement.get("backbone") or {}).get("epitope_id")
        if named and epitope_id not in named:
            continue
        block = measurement.get("protomer_measurement") or {}
        aggregate = block.get("aggregate_across_protomers")
        if aggregate is None:
            continue
        entry = {
            "display_id": (measurement.get("backbone") or {}).get("display_id"),
            "anchor_prototmer": (block.get("anchor_resolution") or {}).get("anchor_prototmer"),
        }
        aggregate_coverage = _coverage_values(
            aggregate.get("target_residue_min_distance_A") or {},
            (aggregate.get("contacts") or {}).get(
                f"design_positions_to_target_{comparison}_4.5A", []), declared)
        aggregate_contacted.update(aggregate_coverage["contacted_declared_residues"])
        entry["aggregate_across_protomers"] = {
            "contacted_declared_residues": aggregate_coverage["contacted_declared_residues"],
            "min_heavy_atom_distance_A": aggregate.get("min_heavy_atom_distance_A"),
            "contacts_from_design_positions": (aggregate.get("contacts") or {}).get(
                f"design_positions_to_target_{comparison}_4.5A", []),
        }
        anchor = block.get("anchor_prototmer_only")
        if anchor is None:
            entry["anchor_prototmer_only"] = None
        else:
            anchor_coverage = _coverage_values(
                anchor.get("target_residue_min_distance_A") or {},
                (anchor.get("contacts") or {}).get(
                    f"design_positions_to_target_{comparison}_4.5A", []), declared)
            anchor_contacted.update(anchor_coverage["contacted_declared_residues"])
            anchor_measured.update(anchor_coverage["measured_declared_residues"])
            entry["anchor_prototmer_only"] = {
                "contacted_declared_residues": anchor_coverage["contacted_declared_residues"],
                "min_heavy_atom_distance_A": anchor.get("min_heavy_atom_distance_A"),
                "contacts_from_design_positions": (anchor.get("contacts") or {}).get(
                    f"design_positions_to_target_{comparison}_4.5A", []),
            }
        per_backbone.append(entry)
    return {
        "status": "REPORTED",
        "verdict_scope": "frozen_s2_epitope_contacts_v1_fields",
        "note": ("the admission verdict above still consumes the frozen v1 fields; this block "
                 "reports the protomer-aware aggregate and anchor-only evidence without changing it"),
        "comparison": comparison,
        "declared_residues": sorted(declared),
        "aggregate_across_protomers": {
            "contacted_declared_residues": sorted(aggregate_contacted),
            "any_backbone_contacts": bool(aggregate_contacted),
        },
        "anchor_prototmer_only": {
            "contacted_declared_residues": sorted(anchor_contacted),
            "measured_declared_residues": sorted(anchor_measured),
            "any_backbone_contacts": bool(anchor_contacted),
        },
        "per_backbone": per_backbone,
    }


def _document_status(measurements):
    if not measurements:
        return "UNAVAILABLE"
    measured = sum(measurement.get("status") == "MEASURED" for measurement in measurements)
    if measured == len(measurements):
        return "MEASURED"
    return "PARTIAL" if measured else "UNAVAILABLE"


def _summary_from_document(document, measurement_path, run_path):
    admission = document.get("admission") or {}
    summary = {
        "measurement_path": str(measurement_path.relative_to(run_path)) if measurement_path else None,
        "measurement_version": document.get("measurement_version"),
        "measurement_identity": document.get("measurement_identity"),
        "measurement_status": document.get("status"),
        "status": admission.get("status") or document.get("status") or "UNAVAILABLE",
        "reason": admission.get("reason") or document.get("reason"),
        "coverage": admission.get("coverage"),
        "admission": {key: admission[key] for key in
                      ("status", "hold", "reason", "policy_id", "policy_digest", "declared_residues",
                       "held_backbones", "coverage") if key in admission},
        "backbones": [{"display_id": measurement.get("backbone", {}).get("display_id"),
                       "status": measurement.get("status"),
                       "contacts_le_4.5A": measurement.get("contacts", {}).get(
                           "design_positions_to_target_le_4.5A"),
                       "min_heavy_atom_distance_A": measurement.get("min_heavy_atom_distance_A")}
                      for measurement in document.get("backbones") or []],
    }
    return summary


def _outcome_from_document(document, path, run_path, *, status="EXISTING", hold=None):
    admission = document.get("admission") or {}
    summary = _summary_from_document(document, path, run_path)
    return {"status": status,
            "hold": bool(admission.get("hold")) if hold is None else hold,
            "summary": summary, "admission": admission,
            "measurement_path": summary["measurement_path"], "path": path}


def _unavailable_admission(policy, strategy_version, reason):
    if not policy:
        return {"status": "UNAVAILABLE", "hold": False, "reason": reason}
    if policy.get("strategy_version") not in {None, strategy_version}:
        return {"status": "NOT_APPLICABLE", "hold": False,
                "reason": "policy was frozen for a different strategy window",
                "policy_id": policy["policy_id"], "policy_digest": policy.get("policy_digest")}
    declared = set(policy.get("declared_residues") or [])
    hold = policy["action"] == "hold"
    return {
        "status": "HOLD" if hold else ("ANNOTATED" if policy["action"] == "annotate" else "UNAVAILABLE"),
        "hold": hold,
        "reason": "epitope_contact_measurement_unavailable",
        "policy_id": policy["policy_id"],
        "policy_digest": policy.get("policy_digest"),
        "policy_frozen_at": policy.get("frozen_at"),
        "action": policy["action"],
        "epitope_ids": list(policy.get("epitope_ids") or []),
        "epitope_scope": "named_epitopes" if policy.get("epitope_ids") else "all_s2_backbones_in_window",
        "strategy_version": policy.get("strategy_version"),
        "declared_residues": sorted(declared),
        "declared_residue_namespace": policy["residue_namespace"],
        "contact_definition": {**policy["contact_definition"],
                               "binder_scope": "design_positions",
                               "target_residue_namespace": "uniprot"},
        "aggregation": policy["aggregation"],
        "coverage": {"status": "unavailable", "declared_residues": sorted(declared),
                     "measured_declared_residues": [], "unmeasured_declared_residues": sorted(declared),
                     "contacted_declared_residues": [], "measured_backbone_count": 0,
                     "unavailable_backbone_count": 0},
        "per_backbone": [], "held_backbones": [],
        "resume_requires": policy.get("resume_requires") or (
            "Explicit operator resume (campaign-control resume --branch-id) or a new prospective "
            "policy; held backbones remain untested under this policy"),
        "review_path": "Inspect the recorded local failure before retrying or resuming",
    }


def local_failure_outcome(task, run, reason):
    """A recorded local measurement failure; never a silently valid measurement."""
    policy = run.get("epitope_contact_admission")
    strategy_version = (task.get("budget") or {}).get("strategy_version", 1)
    admission = _unavailable_admission(policy, strategy_version, reason)
    summary = {
        "measurement_path": None,
        "measurement_version": MEASUREMENT_VERSION,
        "measurement_identity": None,
        "measurement_status": "UNAVAILABLE",
        "status": admission["status"],
        "reason": admission["reason"],
        "coverage": admission.get("coverage"),
        "admission": {key: admission[key] for key in
                      ("status", "hold", "reason", "policy_id", "policy_digest", "declared_residues",
                       "held_backbones", "coverage") if key in admission},
        "backbones": [],
        "local_failure": reason,
    }
    return {"status": admission["status"], "hold": admission["hold"], "summary": summary,
            "admission": admission, "measurement_path": None, "path": None, "reason": reason}


def _write_versioned_measurement(run_path, task_id, document):
    """Write a new measurement without overwriting an earlier scientific record."""
    folder = run_path / "2_subagent_tasks" / task_id
    base = folder / MEASUREMENT_FILENAME
    if not base.exists():
        path = base
    else:
        path = folder / f"epitope_contacts.{document['measurement_identity'][:16]}.json"
        if path.exists():
            try:
                candidate = json.loads(path.read_text())
            except json.JSONDecodeError:
                candidate = None
            if candidate and candidate.get("measurement_identity") != document["measurement_identity"]:
                path = folder / f"epitope_contacts.{document['measurement_identity']}.json"
    document["measurement_path"] = str(path.relative_to(run_path))
    _write_measurement(path, document)
    return path


def annotate_s2_epitope_contacts(run_path, task, run, manifest):
    """Measure one completed S2 batch and evaluate its explicit frozen policy.

    Default (no policy) is annotation only: the existing S2 -> S3 flow is
    unchanged.  A policy can only be present on runs created after the policy
    contract existed, because ``StateStore.create_run`` freezes it in the run
    record before any stage task is materialized.  A local failure is returned as
    a recorded UNAVAILABLE/HOLD outcome, never as a valid contact measurement.
    """
    run_path = Path(run_path)
    if not run.get("epitope_contact_measurement"):
        return {"status": "SKIPPED", "reason": "legacy_run_without_prospective_measurement_contract"}
    try:
        result = _annotate_s2_epitope_contacts(run_path, task, run, manifest)
    except Exception as exc:  # local outcome must not abort independent tasks
        return local_failure_outcome(task, run, f"annotation exception: {type(exc).__name__}: {exc}")
    return result


def _annotate_s2_epitope_contacts(run_path, task, run, manifest):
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

    policy = run.get("epitope_contact_admission")
    identity_inputs = _measurement_identity_inputs(run_path, task, run, records,
                                                    backbones_file, epitopes_file, policy)
    identity = value_digest(identity_inputs)
    for candidate in _measurement_candidates(run_path, task["task_id"]):
        try:
            document = json.loads(candidate.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if (document.get("measurement_version") == MEASUREMENT_VERSION
                and document.get("measurement_identity") == identity):
            held = bool((document.get("admission") or {}).get("hold"))
            recorded = any(entry.get("task_key") == task["key"]
                           for entry in run.get("epitope_contact_admissions") or [])
            if held and recorded and (run.get("branch_controls") or {}).get(task.get("branch_id")) == "ACTIVE":
                return _outcome_from_document(document, candidate, run_path,
                                              status="RESUMED", hold=False)
            return _outcome_from_document(document, candidate, run_path)

    measurements = []
    for record in records:
        epitope = epitopes.get(record.get("epitope_id"))
        if epitope is None:
            measurements.append({"status": "UNAVAILABLE",
                                 "backbone": {"display_id": record.get("display_id"),
                                              "epitope_id": record.get("epitope_id")},
                                 "reason": "backbone epitope_id is absent from frozen epitopes.yaml"})
            continue
        structure = record.get("mpnn_pdb")
        if not structure or not (run_path / structure).is_file():
            measurements.append({"status": "UNAVAILABLE",
                                 "backbone": {"display_id": record.get("display_id"),
                                              "epitope_id": record.get("epitope_id")},
                                 "reason": "mpnn_pdb is missing or not inside the run"})
            continue
        try:
            measurement = measure_backbone(run_path / structure, record, epitope)
        except (OSError, ValueError, RuntimeError) as exc:
            measurements.append({"status": "UNAVAILABLE",
                                 "backbone": {"display_id": record.get("display_id"),
                                              "epitope_id": record.get("epitope_id")},
                                 "reason": str(exc)})
            continue
        measurements.append(measurement)

    admission = _admission_for(measurements, policy, strategy_version)
    document = {
        "measurement_version": MEASUREMENT_VERSION,
        "readout_version": READOUT_VERSION,
        "measurement_identity": identity,
        "status": _document_status(measurements),
        "change_record": {
            "from_measurement_version": LEGACY_MEASUREMENT_VERSION,
            "to_measurement_version": MEASUREMENT_VERSION,
            "defect": ("v1 grouped target atoms by UniProt position alone, so on a homomeric target "
                       "the last mapped protomer overwrote the earlier protomers and contacts on the "
                       "anchor protomer became invisible"),
            "repair": ("v2 groups by (recorded target_tool_chain, UniProt position) and measures every "
                       "mapped protomer; per-prototmer, aggregate across protomers and "
                       "anchor-prototmer-only values are all recorded"),
            "readout_defect": ("a recorded v2 document could be measured correctly and still read as if "
                               "it were not: the protomer records were reachable only as "
                               "per_target_chain/<pdb chain>/protomers (a homotrimer therefore showed the "
                               "single key T), mapped_residue_count counted unique UniProt positions so "
                               "the aggregate read 152 instead of the 456 measured residue rows, the "
                               "aggregate and anchor scopes carried no identity of their own, and the "
                               "only declared-patch readout was the frozen v1 single-prototmer collapse, "
                               "whose declared-set minima and contact set belonged to the last mapped "
                               "protomer and were empty even where the anchor patch was contacted"),
            "readout_repair": ("protomer_measurement now publishes per_prototmer, per_target_chain "
                               "protomer_count/labels and measured_residue_rows, scope identity "
                               "(scope/target_chain/protomer) with mapped_residue_count counting measured "
                               "residue rows, and a declared_patch block that reports the declared-set "
                               "contacts per protomer, for the aggregate and for the anchor protomer; "
                               "the frozen v1 fields and the v1-driven admission verdict are unchanged"),
            "resolved_self_contradiction": ("contacts.design_positions_contacting_target_lt_4.5A "
                                            "already used every target atom, so under v1 it could be "
                                            "non-empty while the collapsed per-position contact sets "
                                            "were empty; the protomer_measurement block now reports "
                                            "the uncollapsed values on the same atoms, while the "
                                            "existing fields keep their recorded v1 values"),
            "existing_fields": ("every frozen s2_epitope_contacts_v1 field keeps its exact v1 value; "
                                "the protomer-aware measurement is additive under protomer_measurement"),
            "admission": ("the admission verdict still consumes the frozen v1 fields; the additive "
                          "admission.protomer_evidence block reports the aggregate and anchor-only "
                          "outcomes without changing that verdict"),
            "scientific_judgement_not_taken": ("whether a contact on a symmetry-equivalent protomer "
                                               "should admit a homomeric design is left to the "
                                               "scientific-contract review; both scopes are recorded"),
            "unchanged": ["4.5 A heavy-atom cutoff", "lt versus le comparison",
                          "declared UniProt residue sets", "aggregation policy vocabulary",
                          "downstream gates G0-G3"],
        },
        "task_key": task["key"],
        "task_id": task["task_id"],
        "run_uid": run["run_uid"],
        "branch_id": task.get("branch_id"),
        "batch_id": task.get("batch_id"),
        "inputs": identity_inputs,
        "backbones": measurements,
        "admission": admission,
        "limits": [
            "Annotation is deterministic CPU geometry; it does not change T0-T3 thresholds, scoring, glyph rules or candidate lineage.",
            "Default behavior without an explicit prospective policy annotates only and preserves the existing S2 -> S3 flow.",
            "A policy HOLD records untested backbones under that exploratory policy; it does not assert nonbinding or a scientific negative.",
            "Unobserved or unmapped declared residues are missing evidence, not measured absence; the admission outcome records coverage.",
            "Later cofold predictions may contact the epitope even when the S2 design pose does not, so S2 pose geometry does not establish screening recall.",
        ],
        "protomer_limits": [
            "The protomer_measurement block is additive; the existing frozen v1 fields, the admission verdict it drives and every gate are unchanged.",
            "The aggregate across protomers and the anchor-prototmer-only result are both recorded so a homomeric scope decision can be reviewed rather than assumed by this measurement.",
            "Previously recorded v1 homomeric holds or passes are of unknown correctness; this contract adds evidence and does not rewrite them.",
        ],
    }
    path = _write_versioned_measurement(run_path, task["task_id"], document)
    summary = _summary_from_document(document, path, run_path)
    return {"status": admission["status"], "hold": admission["hold"],
            "summary": summary, "admission": admission,
            "measurement_path": str(path.relative_to(run_path)), "path": path}
