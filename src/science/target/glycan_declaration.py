"""Deterministic S1 glycan census and coverage declaration.

This module owns only the three fields the frozen G3 check reads from
``preparation_plan.assembly`` (``glycan_residues``, ``glycan_coverage`` and
``glycan_coverage_evidence``). It is deliberately separate from the structural view code in
``src/target/prepare.py`` so a preparation change and a declaration change can be reviewed
and rebased independently. No gate, scoring threshold or observed-coordinate behaviour is
defined here.
"""
from __future__ import annotations

import json

import gemmi
import numpy as np


GLYCAN_DECLARATION_CONTRACT = "s1_glycan_declaration_v1"
# Covalent bond detection for a sugar-to-protein/sugar link. An N-glycosidic C1-ND2
# bond measures 1.44-1.45 A in the deposited reference assemblies used here; 1.8 A
# stays below any non-bonded contact while tolerating deposition/refinement noise.
GLYCAN_COVALENT_BOND_MAX_A = 1.8


def _coordinates(residue):
    return np.array([[a.pos.x, a.pos.y, a.pos.z] for a in residue if a.element.name not in {"H", "D"}], dtype=float)


def sequon_positions(sequence, offset):
    """UniProt positions of N-X-S/T sequons (X != P) in a construct slice."""
    return [offset + index for index in range(len(sequence) - 2)
            if sequence[index] == "N" and sequence[index + 1] != "P" and sequence[index + 2] in "ST"]


def load_uniprot_record(output, run, accession):
    """The curated record already retrieved by S0, never a new network request."""
    candidates = [output / "sources/uniprot.json", run / "1_target_dossier/sources/uniprot.json"]
    base = accession.split("-")[0]
    for path in candidates:
        if not path.exists():
            continue
        try:
            record = json.loads(path.read_text())
        except ValueError:
            continue
        if str(record.get("primaryAccession", "")).split("-")[0] != base:
            continue
        return record, str(path.relative_to(run))
    return None, None


def uniprot_glycosylation_sites(record, start, end):
    """Annotated carbohydrate features, split by overlap with the frozen construct."""
    inside, outside = [], []
    for feature in (record or {}).get("features", []):
        if feature.get("type") != "Glycosylation":
            continue
        location = feature.get("location") or {}
        begin = (location.get("start") or {}).get("value")
        finish = (location.get("end") or {}).get("value", begin)
        if begin is None:
            continue
        if finish is None:
            finish = begin
        entry = {"begin": int(begin), "end": int(finish), "description": feature.get("description"),
                 "feature_id": feature.get("featureId")}
        (inside if begin <= end and finish >= start else outside).append(entry)
    return inside, outside


def _residue_label(residue, chain_name):
    return f"{residue.name} {chain_name} {residue.seqid.num}{residue.seqid.icode.strip()}"


def _nearest(atoms, candidates):
    best = (float("inf"), None)
    for candidate in candidates:
        distance = float(np.linalg.norm(atoms[:, None, :] - candidate["atoms"][None, :, :], axis=2).min())
        if distance < best[0]:
            best = (distance, candidate)
    return best


def glycan_census(structure, assembly_rows, glycan_chains, source):
    """Observed pyranose/ketose residues covalently attached to a mapped target residue.

    Identity comes from the measured covalent link to a polymer residue that the frozen
    assembly map places inside the construct, not from a residue name: a free sugar,
    a crystallization additive, or a sugar attached to a non-target chain is reported as
    unattributed and is never added to the status-bearing declaration.
    """
    positions = {}
    for row in assembly_rows:
        if str(row.get("observed")) != "True" or row.get("auth_seq_id") in {None, ""}:
            continue
        positions[(row["auth_chain"], int(row["auth_seq_id"]), row.get("insertion_code") or "")] = int(row["uniprot_position"])
    polymers, sugars = [], []
    for chain in structure[0]:
        for residue in chain:
            atoms = _coordinates(residue)
            if not len(atoms):
                continue
            info = gemmi.find_tabulated_residue(residue.name)
            item = {"chain": chain.name, "residue": residue, "atoms": atoms}
            if info.kind in {gemmi.ResidueKind.PYR, gemmi.ResidueKind.KET}:
                sugars.append(item)
            elif info.is_amino_acid():
                item["uniprot_position"] = positions.get(
                    (chain.name, residue.seqid.num, residue.seqid.icode.strip()))
                polymers.append(item)
    for sugar in sugars:
        distance, polymer = _nearest(sugar["atoms"], polymers)
        sugar.update(protein_distance=distance, protein=polymer)
    roots = [index for index, sugar in enumerate(sugars)
             if sugar["protein"] is not None and sugar["protein_distance"] <= GLYCAN_COVALENT_BOND_MAX_A
             and sugar["protein"]["uniprot_position"] is not None]
    adjacency = {}
    for first in range(len(sugars)):
        for second in range(first + 1, len(sugars)):
            if _nearest(sugars[first]["atoms"], [sugars[second]])[0] <= GLYCAN_COVALENT_BOND_MAX_A:
                adjacency.setdefault(first, set()).add(second)
                adjacency.setdefault(second, set()).add(first)
    rows, visited = [], set()
    for root_index in roots:
        if root_index in visited:
            continue
        root = sugars[root_index]
        queue = [(root_index, None)]
        visited.add(root_index)
        while queue:
            index, parent = queue.pop(0)
            sugar = sugars[index]
            rows.append({
                "auth_chain": sugar["chain"], "auth_seq_id": sugar["residue"].seqid.num,
                "insertion_code": sugar["residue"].seqid.icode.strip(), "residue_name": sugar["residue"].name,
                "attached_to_auth": _residue_label(root["protein"]["residue"], root["protein"]["chain"])
                if parent is None else None,
                "uniprot_site": root["protein"]["uniprot_position"],
                "attachment_kind": "protein" if parent is None else "glycan",
                "attachment_min_distance_A": round(root["protein_distance"] if parent is None
                                                  else _nearest(sugar["atoms"], [sugars[parent]])[0], 3),
                "attached_via": None if parent is None else {
                    "auth_chain": sugars[parent]["chain"], "auth_seq_id": sugars[parent]["residue"].seqid.num,
                    "insertion_code": sugars[parent]["residue"].seqid.icode.strip(),
                    "residue_name": sugars[parent]["residue"].name},
                "root_attached_to_auth": _residue_label(root["protein"]["residue"], root["protein"]["chain"]),
                "declared_glycan_auth_chain": sugar["chain"] in glycan_chains,
                "source": source})
            for neighbor in sorted(adjacency.get(index, ())):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, index))
    rows.sort(key=lambda row: (row["auth_chain"], row["auth_seq_id"], row["insertion_code"]))
    non_target_roots = sum(1 for sugar in sugars
                           if sugar["protein"] is not None and sugar["protein_distance"] <= GLYCAN_COVALENT_BOND_MAX_A
                           and sugar["protein"]["uniprot_position"] is None)
    return {"residues": rows, "observed_sugar_residue_count": len(sugars),
            "target_attached_residue_count": len(rows),
            "non_target_attached_root_count": non_target_roots,
            "unattributed_sugar_residue_count": len(sugars) - len(visited)}


def glycan_declaration(plan, structure, assembly_rows, canonical, start, end, *, accession,
                       assembly_pdb, assembly_id, uniprot_record, uniprot_source):
    """Derive the three gate-read glycan fields from recorded evidence only.

    An explicit authored coverage value and evidence are preserved verbatim; the census
    only fills a missing/empty residue list. A derived value is never 'complete' and a
    derived coverage is never 'not_applicable'. A recorded, source-backed not_applicable
    is only carried through when an explicit authored declaration already states it (for
    example a dossier-level evidence statement), because the unchanged G3 gate turns
    not_applicable with non-empty evidence into a glycan PASS and an empty annotations
    list cannot establish that a construct has no applicable glycan: unannotated
    O-linked, C-mannosylation, glycation, host-specific glycoforms and contest-material
    occupancy all remain unresolved. By default the derived coverage is 'partial' when
    observed target-attached sugars are declared and 'unknown' when applicability is
    unresolved, including when the retrieved UniProt record is present but has no
    feature in the construct, no N-X-S/T sequon, no modelled sugar and no declared glycan
    chain.
    """
    assembly = plan.setdefault("assembly", {})
    glycan_chains = set(plan.get("reference_glycan_auth_chains") or [])
    census = glycan_census(structure, assembly_rows, glycan_chains, {
        "pdb": assembly_pdb.upper(), "assembly_id": assembly_id, "view": "target_assembly_view.cif"})
    observed = census["residues"]
    existing_residues = assembly.get("glycan_residues")
    residue_marker = assembly.get("glycan_residues_source")
    residues_authored = bool(existing_residues) and not (
        isinstance(residue_marker, dict) and residue_marker.get("contract") == GLYCAN_DECLARATION_CONTRACT)
    if residues_authored:
        declared = existing_residues
        residue_action = "preserved_explicit_declaration"
    else:
        declared = observed
        residue_action = "derived_from_assembly_view" if observed else "empty_derived"
    evidence = assembly.get("glycan_coverage_evidence")
    derived_evidence = isinstance(evidence, dict) and evidence.get("declaration_basis") == GLYCAN_DECLARATION_CONTRACT
    authored_coverage = assembly.get("glycan_coverage")
    coverage_authored = authored_coverage not in (None, "") and not derived_evidence
    sequons = sequon_positions(canonical[start - 1:end], start)
    features, features_outside = uniprot_glycosylation_sites(uniprot_record, start, end)
    if coverage_authored:
        coverage = authored_coverage
        coverage_action = "preserved_explicit_declaration"
    elif declared:
        # Observed target-attached sugars are declared, but their deposited atoms are only
        # stubs and occupancy/coverage beyond those atoms stays unresolved.
        coverage = "partial"
        coverage_action = "derived"
    else:
        # No declared observed glycan. Applicability is unresolved unless an explicit
        # authored declaration already covers it: an empty UniProt feature list, no
        # N-X-S/T sequon, no modelled sugar and no declared glycan chain do NOT establish
        # not_applicable (unannotated O-linked/C-mannosylation/glycation/host glycoforms
        # and contest-material occupancy remain unknown), so the unchanged G3 gate must
        # not see a PASS from this record.
        coverage = "unknown"
        coverage_action = "derived"
    if coverage == "partial":
        reason = ("Observed target-attached sugar residues are modelled in the frozen assembly view, but only their deposited "
                  "atoms are known: truncated stubs, unmodelled sites, unmodelled construct residues and occupancy in the "
                  "contest material remain unresolved, so complete coverage is not inferred.")
    elif features:
        reason = ("UniProt annotates glycosylation inside the frozen construct at "
                  + ", ".join(str(feature["begin"]) for feature in features)
                  + "; the prepared view does not model it, so occupancy and conformation remain unresolved. N-X-S/T "
                  "sequon status is recorded separately and does not by itself decide applicability.")
    elif census["observed_sugar_residue_count"]:
        reason = ("The frozen assembly view contains pyranose/ketose residues that cannot be attributed to a mapped target "
                  "residue by a measured covalent link, so glycan applicability remains unresolved.")
    elif glycan_chains:
        reason = ("The plan declares glycan auth chains " + ", ".join(sorted(glycan_chains))
                  + " that are not observed attached in the frozen assembly view, so applicability remains unresolved.")
    elif sequons:
        reason = ("N-X-S/T sequons occur in the construct at " + ", ".join(str(site) for site in sequons)
                  + "; no sugar and no UniProt glycosylation annotation were recorded in range, so applicability remains unresolved.")
    else:
        if uniprot_record is None:
            reason = ("The retrieved UniProt feature record needed to exclude non-sequon glycosylation was unavailable; absent "
                      "modelled sugars and absent N-X-S/T sequons alone are not sufficient for not_applicable.")
        else:
            reason = ("The retrieved UniProt record is present but exposes no glycosylation feature overlapping the frozen "
                      "construct, and the view shows no target-attached sugar; unannotated O-linked, C-mannosylation, "
                      "glycation and host-specific glycoforms are not excluded, so glycan applicability stays unresolved "
                      "rather than not_applicable.")
    evidence_value = evidence if coverage_authored else {
        "declaration_basis": GLYCAN_DECLARATION_CONTRACT,
        "scope": f"Frozen construct {accession} {start}-{end} and the prepared assembly view "
                 f"{assembly_pdb.upper()} assembly {assembly_id}",
        "resulting_coverage_value": coverage,
        "why_coverage_value": reason,
        "n_linked_sequon_scan": {"pattern": "N-X-S/T with X != P", "sequence_range": [start, end],
                                 "sites": sequons, "count": len(sequons)},
        "uniprot_glycosylation_scan": {
            "record_available": uniprot_record is not None, "source": uniprot_source,
            "features_in_construct": features, "features_outside_construct": features_outside,
            "in_construct_count": len(features),
            "scope": "UniProt Glycosylation features overlapping the frozen construct; absence here does not cover "
                     "non-annotated or host-specific modification"},
        "observed_target_attached_sugars": {
            "view": "target_assembly_view.cif", "count": len(declared),
            "residues": [{key: row[key] for key in ("auth_chain", "auth_seq_id", "insertion_code", "residue_name",
                                                    "attached_to_auth", "uniprot_site")} for row in declared]},
        "observed_sugar_residues_in_view": census["observed_sugar_residue_count"],
        "declared_glycan_auth_chains": sorted(glycan_chains),
        "residue_declaration_source": residue_action,
        "not_covered": ["O-linked, C-mannosylation, glycation and other non-canonical modification that the retrieved "
                        "record does not annotate inside the construct",
                        "occupancy and glycan conformation in the contest material",
                        "glycan chain length/composition beyond observed atoms and residues outside the frozen construct"]}
    if existing_residues is None or declared != existing_residues:
        assembly["glycan_residues"] = declared
        if not residues_authored:
            assembly["glycan_residues_source"] = {
                "contract": GLYCAN_DECLARATION_CONTRACT,
                "basis": "measured covalent attachment to a mapped target residue in target_assembly_view.cif",
                "census_file": "sources/s1/glycan_declaration.json",
                "source": {"pdb": assembly_pdb.upper(), "assembly_id": assembly_id,
                           "view": "target_assembly_view.cif"}}
    if not coverage_authored:
        assembly["glycan_coverage"] = coverage
        assembly["glycan_coverage_evidence"] = evidence_value
    elif assembly.get("glycan_coverage") != coverage:
        assembly["glycan_coverage"] = authored_coverage
    return {"contract": GLYCAN_DECLARATION_CONTRACT, "accession": accession,
            "evaluation_range": [start, end],
            "assembly": {"pdb": assembly_pdb.upper(), "id": assembly_id, "view": "target_assembly_view.cif"},
            "coverage": coverage, "coverage_action": coverage_action,
            "residue_action": residue_action, "census": census,
            "n_linked_sequons": sequons,
            "uniprot_glycosylation": {"source": uniprot_source,
                                      "in_construct": features, "outside_construct": features_outside},
            "not_covered": evidence_value.get("not_covered") if isinstance(evidence_value, dict) else None}


def apply_glycan_declaration(plan, structure, assembly_rows, canonical, start, end, *, accession,
                             assembly_pdb, assembly_id, output, run):
    """Load the recorded UniProt features and apply the census to one preparation plan."""
    uniprot_record, uniprot_source = load_uniprot_record(output, run, accession)
    return glycan_declaration(
        plan, structure, assembly_rows, canonical, start, end, accession=accession,
        assembly_pdb=assembly_pdb, assembly_id=assembly_id,
        uniprot_record=uniprot_record, uniprot_source=uniprot_source)
