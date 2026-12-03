"""Protein interface confidence and explicitly mapped design-pose self-consistency."""
import csv
import json
from pathlib import Path

import gemmi
import numpy as np
import yaml


IPSAE_VERSION = "DunbrackLab/IPSAE@6174cf9e71cb1bd660cc805856a18c4871a6dec3"
DOCKQ_VERSION = "nrontsis/DockQ@ba4df5adaad7c77fd60851d0b7b05f2b77061ba2"
BACKBONE_ATOMS = {"N", "CA", "C", "O"}


class UnstableAlignment(ValueError):
    """Matched coordinates cannot determine a reliable three-dimensional pose."""


def directed_ipsae(block, cutoff):
    """Upstream ipSAE_d0res_asym: PAE rows align, columns are scored residues.

    Implements the published protein formula; geometry is a separate measurement.
    https://github.com/DunbrackLab/IPSAE/blob/6174cf9e71cb1bd660cc805856a18c4871a6dec3/ipsae.py
    """
    valid = block < cutoff
    counts = valid.sum(axis=1)
    d0 = np.maximum(1.0, 1.24 * np.cbrt(np.maximum(26, counts) - 15) - 1.8)
    values = np.where(valid, 1 / (1 + (block / d0[:, None]) ** 2), 0).sum(axis=1)
    rows = np.divide(values, counts, out=np.zeros_like(values, dtype=float), where=counts > 0)
    return float(rows.max(initial=0))


def interface_confidence(pae, tokens, chains, cutoff):
    if pae.shape != (len(tokens), len(tokens)) or not np.isfinite(pae).all() or (pae < 0).any():
        raise ValueError("PAE must match the verified token map")
    binders = [c["id"] for c in chains if c["role"] == "binder"]
    indices = {c["id"]: [t["token_index"] for t in tokens if t["chain_id"] == c["id"]] for c in chains}
    pairs = []
    for chain in chains:
        if chain["role"] != "target":
            continue
        target = chain["id"]
        for binder in binders:
            forward = directed_ipsae(pae[np.ix_(indices[target], indices[binder])], cutoff)
            reverse = directed_ipsae(pae[np.ix_(indices[binder], indices[target])], cutoff)
            pairs.append({"target_chain": target, "binder_chain": binder,
                          "target_to_binder": forward, "binder_to_target": reverse,
                          "ipsae_min": min(forward, reverse)})
    target_indices = [t["token_index"] for t in tokens if t["chain_id"] in {c["id"] for c in chains if c["role"] == "target"}]
    comparisons = []
    for threshold in sorted({float(cutoff), 10.0, 15.0}):
        per_pair = []
        for pair in pairs:
            ti, bi = indices[pair["target_chain"]], indices[pair["binder_chain"]]
            forward = directed_ipsae(pae[np.ix_(ti, bi)], threshold)
            reverse = directed_ipsae(pae[np.ix_(bi, ti)], threshold)
            per_pair.append({"target_chain": pair["target_chain"], "binder_chain": pair["binder_chain"],
                             "target_to_binder": forward, "binder_to_target": reverse,
                             "min": min(forward, reverse), "max": max(forward, reverse)})
        joint = []
        for binder in binders:
            forward = directed_ipsae(pae[np.ix_(target_indices, indices[binder])], threshold)
            reverse = directed_ipsae(pae[np.ix_(indices[binder], target_indices)], threshold)
            joint.append({"binder_chain": binder, "target_to_binder": forward, "binder_to_target": reverse,
                          "min": min(forward, reverse), "max": max(forward, reverse)})
        comparisons.append({"pae_cutoff_A": threshold, "pairs": per_pair, "joint_targets": joint})
    current = next(c for c in comparisons if c["pae_cutoff_A"] == cutoff)
    return {"ipsae_directions": pairs, "ipsae_min": max(p["ipsae_min"] for p in pairs),
            "ipsae_algorithm": IPSAE_VERSION, "ipsae_pae_cutoff_A": cutoff,
            "ipsae_aggregation": "max over target chains of min(two directed ipSAE values)",
            "ipsae_max": max(p["max"] for p in current["pairs"]),
            "ipsae_joint_min": max(p["min"] for p in current["joint_targets"]),
            "ipsae_joint_max": max(p["max"] for p in current["joint_targets"]),
            "ipsae_comparison": {"contract": "ipsae_comparison_v1", "cutoffs": comparisons,
                                 "joint_definition": "Concatenate all recorded target tokens; calculate both directions per binder. No distance mask; no change to frozen ipsae_min or contest_score."}}


def target_aligned_pose(pred_chains, ref_chains, binder_ids):
    """Mapped CA pose RMSD after fitting target only; never fit binder a second time."""
    groups = {"target": [], "binder": []}
    for name, residues in pred_chains.items():
        role = "binder" if name in binder_ids else "target"
        for (_, actual, _), (_, reference, _) in zip(residues, ref_chains[name], strict=True):
            groups[role].append((xyz(actual.find_atom("CA", "*")), xyz(reference.find_atom("CA", "*"))))
    record = {"definition": "Mapped binder CA RMSD after target-only CA rigid fit, without binder refit",
              "target_ca_count": len(groups["target"]), "binder_ca_count": len(groups["binder"]),
              "rmsd_A": None, "target_fit_rmsd_A": None, "status": "NOT_EVALUATED"}
    if not groups["binder"]:
        return {**record, "reason": "No mapped binder CA atoms"}
    try:
        moving, fixed = (np.array(x) for x in zip(*groups["target"])) if groups["target"] else ([], [])
        rotation, shift, residual = rigid_fit(moving, fixed)
    except ValueError as exc:
        return {**record, "reason": str(exc)}
    actual, reference = (np.array(x) for x in zip(*groups["binder"]))
    return {**record, "status": "EVALUATED", "rmsd_A": float(np.sqrt(np.mean(np.sum((actual @ rotation + shift - reference) ** 2, axis=1)))),
            "target_fit_rmsd_A": residual}


def protein_residues(chain):
    return [r for r in chain if gemmi.find_tabulated_residue(r.name).is_amino_acid() and r.find_atom("CA", "*")]


def xyz(atom):
    return np.array([atom.pos.x, atom.pos.y, atom.pos.z])


def _position(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def documented_target_chains(dossier=None, reference_chain_map=None):
    """Documented target-chain identities, keyed by the S1/S2 tool chain name.

    Two records exist and both are read: the S1 dossier ``chain_map.tsv`` (author chain and
    UniProt/construct positions) and the ``target_tool_chain`` rows of an S2 backbone or of a
    control reference complex. The UniProt position is the shared key, so a chain identity is
    never taken from a chain name alone.
    """
    groups = {}

    def entries(name):
        return groups.setdefault(str(name), {"auth": set(), "uniprot": set(), "tool": set(), "sources": set()})

    path = Path(dossier) / "chain_map.tsv" if dossier is not None else None
    if path is not None and path.exists():
        with path.open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                tool = (row.get("tool_chain") or "").strip()
                if not tool:
                    continue
                item = entries(tool)
                item["sources"].add("1_target_dossier/chain_map.tsv")
                auth = (row.get("auth_chain") or "").strip()
                if auth:
                    item["auth"].add(auth)
                for field, key in (("uniprot_position", "uniprot"), ("tool_residue", "tool")):
                    position = _position(row.get(field))
                    if position is not None:
                        item[key].add(position)
    for row in reference_chain_map or []:
        tool = row.get("target_tool_chain")
        position = _position(row.get("target_uniprot_position"))
        if not tool or position is None:
            continue
        item = entries(tool)
        item["sources"].add("reference_chain_map")
        item["uniprot"].add(position)
    return groups


def documented_steric_context_views(dossier=None):
    """Documented S1 steric-context design views, keyed by their design-view chain name.

    ``src/target/steric_context.py`` records these residues with a blank ``tool_chain`` and
    ``tool_residue`` because a steric-context atom is not part of the evaluated tool input;
    only ``chain_role == 'steric_context'`` and ``view_chain`` identify them. S5 emits one
    prediction target chain per chain of the design view, so such a chain must still resolve
    to its documented view without being given a tool-chain identity it does not have.

    The identity is rejected, not silently preferred, when a documented steric-context row
    also carries a tool-chain identity or when one view name spans several auth chains:
    either contradiction would make the view indistinguishable from the evaluated tool input
    that the recorded S6-T1-002 crash confused it with. Valid maps (blank tool chain, one auth
    chain per view) are unchanged.
    """
    views = {}
    path = Path(dossier) / "chain_map.tsv" if dossier is not None else None
    if path is None or not path.exists():
        return views
    with path.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if (row.get("chain_role") or "").strip() != "steric_context":
                continue
            view = (row.get("view_chain") or "").strip()
            position = _position(row.get("uniprot_position"))
            if not view or position is None:
                continue
            tool = (row.get("tool_chain") or "").strip()
            tool_residue = (row.get("tool_residue") or "").strip()
            if tool or tool_residue:
                raise ValueError(
                    f"Documented steric-context view {view!r} carries tool-chain identity "
                    f"{tool or tool_residue!r} on UniProt position {position}; a steric-context "
                    "atom is not part of the evaluated tool input and cannot be resolved as one")
            item = views.setdefault(view, {"auth": set(), "uniprot": set(), "sources": set()})
            item["sources"].add("1_target_dossier/chain_map.tsv")
            auth = (row.get("auth_chain") or "").strip()
            if auth:
                if item["auth"] and auth not in item["auth"]:
                    raise ValueError(
                        f"Documented steric-context view {view!r} spans auth chains "
                        + ", ".join(sorted(item["auth"] | {auth}))
                        + "; one design-view chain must map to one physical chain")
                item["auth"].add(auth)
            item["uniprot"].add(position)
    return views


def _documented_design_chain_order(dossier, reference_chain_map):
    """Design-view chain order, from the S2 reference chain map or the S1 view map."""
    order = []
    for row in reference_chain_map or []:
        tool = row.get("target_tool_chain")
        if tool and str(tool) not in order:
            order.append(str(tool))
    path = Path(dossier) / "chain_map.tsv" if dossier is not None else None
    if not order and path is not None and path.exists():
        with path.open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                view = (row.get("view_chain") or "").strip()
                if view and view not in order:
                    order.append(view)
    return order


def _target_input_design_order(prediction, dossier, reference_chain_map):
    """Bridge full-tier campaign chain ids to the recorded design-pose chain order.

    A full-tier prediction records ``input_chains[*].source_chain`` as the campaign
    ``target_input.json`` chain id, while the S2 design pose and the S1 chain map name the
    same protomers by design-view chain. The target-input chain order is the S2 design-pose
    chain order, so only that positional correspondence can recover a protomer whose
    campaign id is not itself a documented tool-chain or steric-view name (TNFA chain C =
    placed steric view S). The bridge is per-protomer and is only used by the resolver when
    the recorded id has no direct identity of its own; an auth-chain identity is kept.
    """
    if prediction.get("target_scope") != "campaign_full" or dossier is None:
        return {}
    path = Path(dossier) / "target_input.json"
    if not path.exists():
        return {}
    inputs = [str(chain["id"]) for chain in json.loads(path.read_text()).get("chains") or []
              if chain.get("id")]
    order = _documented_design_chain_order(dossier, reference_chain_map)
    if not inputs or len(inputs) != len(order) or len(set(inputs)) != len(inputs):
        return {}
    return dict(zip(inputs, order))


def _declared_target_input_views(prediction, dossier):
    """Per-protomer design-view identity declared by the S1 preparation plan.

    ``src/target/prepare.py`` writes ``target_input.json`` chain ids verbatim from
    ``plan['evaluation_chains']``, which name assembly auth chains. When the evaluated
    anchor is not auth chain A the design view is a transposition of those names, so the
    same letters can name different protomers (TL1A: auth B -> view A, auth A -> view B,
    auth C -> view C). A plan that documents that transposition in
    ``chain_identity_map.auth_chain_<id>.view_chain`` gives the resolver a source-backed
    identity for each target-input id, which must take priority over name lookup.

    The declaration is used only when it covers the complete target-input chain set with
    unique view names; an incomplete, duplicate or inconsistently ordered declaration is
    not applied. Callers keep every duplicate and unknown identity fail-closed.
    """
    if prediction.get("target_scope") != "campaign_full" or dossier is None:
        return {}
    plan_path = Path(dossier) / "preparation_plan.json"
    if not plan_path.exists():
        return {}
    plan = json.loads(plan_path.read_text())
    declaration = plan.get("chain_identity_map")
    if not isinstance(declaration, dict):
        return {}
    order = [str(item) for item in plan.get("evaluation_chains") or []]
    input_path = Path(dossier) / "target_input.json"
    if not order or not input_path.exists():
        return {}
    inputs = [str(chain["id"]) for chain in json.loads(input_path.read_text()).get("chains") or []
              if chain.get("id")]
    if inputs != order or len(set(inputs)) != len(inputs):
        return {}
    declared = {}
    for key, value in declaration.items():
        name = str(key)
        if not name.startswith("auth_chain_") or not isinstance(value, dict):
            continue
        auth = name[len("auth_chain_"):]
        view = str(value.get("view_chain") or "")
        if auth in order and view:
            declared[auth] = view
    if set(declared) != set(order):
        raise ValueError(
            "S1 chain_identity_map does not declare a design-view chain for every "
            "target_input protomer: " + json.dumps(declared, sort_keys=True))
    if len(set(declared.values())) != len(declared):
        raise ValueError(
            "S1 chain_identity_map declares the same design-view chain for more than one "
            "target_input protomer: " + json.dumps(declared, sort_keys=True))
    return declared


def resolve_target_chains(prediction, *, dossier=None, reference_chain_map=None, structure=None):
    """Resolve every prediction target chain to its documented design chain identity.

    S5 records ``input_chains[*].source_chain`` as the design-view tool chain on the fast tier
    but as the campaign ``target_input.json`` chain id on the full tier, so the two can differ
    (an auth-chain-namespaced target such as GLP1R records 'R' against tool chain 'A'). A name
    is therefore only accepted together with documented UniProt/construct position overlap;
    a chain without any documented identity stays explicitly unresolved instead of being
    matched by name, and the callers fail closed when a required identity is missing.

    A steric-context design view has no tool chain by construction. Such a chain resolves to
    its documented ``view_chain`` (explicit basis, ``tool_chain`` None) when its declared
    UniProt positions equal that view's documented row set, or when that row set is a subset of
    them: a full-construct prediction can legitimately carry flanking positions that S1 never
    observed. The resolved view, the matched positions and the surplus positions are all
    recorded, and a chain that does not contain the whole documented view still fails closed.
    The evaluated target chain keeps resolving to its tool chain, so the alignment anchor and
    every tool-chain-keyed measurement are unchanged. A chain that names a documented
    steric-context view is never promoted to that view through the design-pose reference map
    merely because the reference records the view as an ordinary ``target_tool_chain`` row; it
    may still resolve through an S1-documented tool chain when its positions overlap that chain,
    otherwise it resolves to the documented view only by the containment rule above and fails
    closed when even that rule does not hold.
    """
    groups = documented_target_chains(dossier, reference_chain_map)
    s1_groups = documented_target_chains(dossier)
    s1_tools = set(s1_groups)
    views = documented_steric_context_views(dossier)
    declared_views = _declared_target_input_views(prediction, dossier)
    target_input_order = _target_input_design_order(prediction, dossier, reference_chain_map)
    reference_tools = {str(row["target_tool_chain"]) for row in reference_chain_map or []
                       if row.get("target_tool_chain")}
    records = []
    for chain in prediction["input_chains"]:
        if chain["role"] != "target":
            continue
        positions = [_position(item) for item in chain.get("residue_positions") or []]
        if any(item is None for item in positions):
            raise ValueError(f"Prediction target chain {chain['id']} has non-numeric mapped positions")
        if len(set(positions)) != len(positions):
            raise ValueError(f"Prediction target chain {chain['id']} maps a residue position twice")
        record = {"prediction_id": prediction.get("prediction_id"), "prediction_chain": chain["id"],
                  "auth_chain": chain.get("source_chain"), "tool_chain": None, "basis": None,
                  "steric_context_view": None,
                  "declared_positions": len(positions), "structure_residues": None,
                  "named_candidates": [], "matched_positions": [], "unmatched_positions": []}
        if structure is not None:
            residues = protein_residues(structure[0][chain["id"]])
            record["structure_residues"] = len(residues)
            if len(residues) != len(positions):
                raise ValueError(
                    f"Prediction target chain {chain['id']} declares {len(positions)} mapped positions "
                    f"but the predicted structure has {len(residues)} residues; a partial or shifted "
                    "target mapping cannot be scored")
        source = str(chain.get("source_chain") or "")
        if source in declared_views:
            # The S1 plan declares this target-input id's design-view protomer. The plan's
            # evaluation chains are assembly auth chains, so this identity has priority over
            # the same letter being a documented tool or view name. A declaration that
            # disagrees with the documented auth chain of the declared view is a real
            # contradiction and must fail closed rather than measure the wrong protomer.
            declared = declared_views[source]
            documented_auth = (s1_groups.get(declared) or views.get(declared) or {}).get("auth") or set()
            if documented_auth != {source}:
                raise ValueError(
                    f"Prediction target chain {chain['id']} records target_input id {source!r}, "
                    f"which the S1 chain_identity_map declares as design-view {declared!r}, but "
                    f"that view's documented auth chain is "
                    + (", ".join(sorted(documented_auth)) or "undocumented")
                    + "; the declared protomer identity is ambiguous")
            record.update(target_input_chain=source, target_input_declared_view=declared,
                          target_input_declaration_basis=(
                              "S1 preparation_plan.chain_identity_map: target_input id is the assembly "
                              "auth chain and maps to the declared design-view chain"))
            if declared in views:
                documented = views[declared]["uniprot"]
                if not documented or not documented <= set(positions):
                    raise ValueError(
                        f"Prediction target chain {chain['id']} is declared design-view {declared!r} "
                        f"but its {len(positions)} mapped positions do not cover that view's "
                        f"{len(documented)} documented UniProt positions")
                record.update(basis="declared_design_view_identity", steric_context_view=declared)
            elif declared in groups:
                documented = groups[declared]["uniprot"] | groups[declared]["tool"]
                if not documented or not documented & set(positions):
                    raise ValueError(
                        f"Prediction target chain {chain['id']} is declared design-view {declared!r} "
                        "but its residue positions do not overlap that documented mapping")
                record.update(basis="declared_design_view_identity", tool_chain=declared)
            else:
                raise ValueError(
                    f"Prediction target chain {chain['id']} is declared design-view {declared!r} "
                    "but no documented tool chain or steric-context view carries that identity")
            records.append(record)
            continue
        if source in target_input_order and source not in groups and source not in views:
            # The recorded campaign chain id is not a documented tool/view name. Use the
            # S2 design-pose protomer at the same target-input position, unless that would
            # contradict the only auth-chain identity the map already gives this chain.
            positional = target_input_order[source]
            auth_matches = sorted(tool for tool, item in groups.items() if source in item["auth"])
            if positional != source and auth_matches != [positional]:
                record.update(target_input_chain=source, target_input_order_design_chain=positional,
                              target_input_order_basis=(
                                  "full-tier target_input chain order is the S2 design-pose chain order; "
                                  "the recorded campaign chain id is not itself a documented tool/view name"))
                source = positional
        view = views.get(source)
        if view is not None and view["uniprot"] and set(positions) == view["uniprot"]:
            record.update(basis="steric_context_view_positions", steric_context_view=source)
            records.append(record)
            continue
        overlaps = {tool: max(len(set(positions) & item["uniprot"]), len(set(positions) & item["tool"]))
                    for tool, item in groups.items()}
        named = []
        if source in reference_tools:
            named.append((source, "reference_tool_chain_name"))
        named += [(tool, "auth_chain_map") for tool, item in sorted(groups.items()) if source in item["auth"]]
        if source in groups:
            named.append((source, "tool_chain_name"))
        named = [(tool, basis) for index, (tool, basis) in enumerate(named) if (tool, basis) not in named[:index]]
        record["named_candidates"] = [tool for tool, _ in named]
        supported = [(tool, basis) for tool, basis in named if overlaps.get(tool)]
        if source in views and source not in s1_tools:
            # The design-pose reference map names the steric-context view as an ordinary target
            # tool chain, so an incomplete view would otherwise be promoted to a tool chain and
            # its partial residue set measured as that target. Only an exact documented view set
            # carries that identity; a real S1 tool chain keeps resolving through its own rows.
            supported = [(tool, basis) for tool, basis in supported if tool != source]
        if not groups and source not in views:
            # A minimal dossier documents no mapping at all; the recorded source chain name is
            # the only identity that exists, and it is recorded as such rather than implied.
            record.update(tool_chain=source or None, basis="undocumented_name_identity")
        elif len(supported) > 1 and supported[0][1] == supported[1][1]:
            raise ValueError(
                f"Prediction target chain {chain['id']} resolves to more than one documented tool "
                f"chain through {supported[0][1]}: " + ", ".join(tool for tool, _ in supported))
        elif supported:
            record.update(tool_chain=supported[0][0], basis=supported[0][1])
        elif source in views:
            documented = views[source]["uniprot"]
            if documented and documented <= set(positions):
                # A full-construct prediction carries the whole target_input chain, while the S1
                # view documents only the residues observed in the reference structure. The view
                # is still the documented identity; its surplus mapped positions stay explicit in
                # unmatched_positions, and a chain that does not contain the whole view still
                # fails closed below instead of silently dropping documented steric residues.
                record.update(basis="steric_context_view_positions", steric_context_view=source)
            else:
                raise ValueError(
                    f"Prediction target chain {chain['id']} names documented steric-context view "
                    f"{source!r} but its {len(positions)} mapped positions do not cover that view's "
                    f"{len(documented)} documented UniProt positions")
        elif named:
            raise ValueError(
                f"Prediction target chain {chain['id']} names documented tool chain(s) "
                + ", ".join(tool for tool, _ in named)
                + " but its residue positions do not overlap that documented mapping")
        records.append(record)
    assigned = {}
    for record in records:
        if record["tool_chain"] is None:
            continue
        other = assigned.get(record["tool_chain"])
        if other is not None:
            raise ValueError(
                f"Prediction target chains {other['prediction_chain']} and {record['prediction_chain']} "
                f"both resolve to tool chain {record['tool_chain']}; the reference mapping is ambiguous")
        assigned[record["tool_chain"]] = record
    assigned_views = {}
    for record in records:
        view = record["steric_context_view"]
        if view is None:
            continue
        other = assigned_views.get(view)
        if other is not None:
            raise ValueError(
                f"Prediction target chains {other['prediction_chain']} and {record['prediction_chain']} "
                f"both resolve to steric-context view {view}; the documented view is ambiguous")
        assigned_views[view] = record
    for record in records:
        if record["tool_chain"] is not None or record["basis"] is not None or not groups:
            continue
        positions = set(_position(item) for item in
                        next(chain for chain in prediction["input_chains"]
                             if chain["id"] == record["prediction_chain"])["residue_positions"])
        candidates = [tool for tool, item in sorted(groups.items())
                      if tool not in assigned and (positions & (item["uniprot"] | item["tool"]))]
        record["position_candidates"] = candidates
        if len(candidates) == 1:
            record.update(tool_chain=candidates[0], basis="position_overlap")
            assigned[candidates[0]] = record
        else:
            record.update(basis="ambiguous_position_overlap" if candidates else "no_documented_mapping")
    for record in records:
        chain = next(chain for chain in prediction["input_chains"] if chain["id"] == record["prediction_chain"])
        positions = [_position(item) for item in chain.get("residue_positions") or []]
        item = groups.get(record["tool_chain"]) if record["tool_chain"] else None
        documented = (item["uniprot"] | item["tool"]) if item else set()
        if record["steric_context_view"] is not None:
            documented = views[record["steric_context_view"]]["uniprot"]
        record["matched_positions"] = sorted(set(positions) & documented)
        record["unmatched_positions"] = sorted(set(positions) - documented)
        record["documented_positions"] = len(documented)
    return records


def rigid_fit(moving, fixed):
    moving, fixed = np.asarray(moving), np.asarray(fixed)
    if moving.shape != fixed.shape or len(moving) < 3:
        raise ValueError("A structural alignment requires at least three matched C-alpha atoms")
    center_a, center_b = moving.mean(axis=0), fixed.mean(axis=0)
    for centered in (moving - center_a, fixed - center_b):
        singular = np.linalg.svd(centered, compute_uv=False)
        if singular[0] == 0 or singular[1] / singular[0] < 1e-3:
            raise UnstableAlignment("Matched C-alpha atoms are collinear or nearly collinear")
    u, _, vt = np.linalg.svd((moving - center_a).T @ (fixed - center_b))
    correction = np.eye(3)
    correction[2, 2] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ correction @ vt
    shift = center_b - center_a @ rotation
    rmsd = float(np.sqrt(np.mean(np.sum((moving @ rotation + shift - fixed) ** 2, axis=1))))
    return rotation, shift, rmsd


def _trim_slice(terminal_trim):
    tag = str(terminal_trim or "").strip()
    return {
        "dN1": (1, 0),
        "dN2": (2, 0),
        "dC1": (0, 1),
        "dC2": (0, 2),
    }.get(tag, (0, 0))


def monomer_self_consistency(predicted, reference, binder_chain, terminal_trim=None):
    actual = protein_residues(predicted[0][0])
    designed = protein_residues(reference[0][binder_chain])
    start_offset, end_trim = _trim_slice(terminal_trim)
    if start_offset or end_trim:
        designed = designed[start_offset:(len(designed) - end_trim if end_trim else None)]
    if len(actual) != len(designed):
        raise ValueError("Monomer prediction does not cover the complete designed binder")
    return rigid_fit([xyz(r.find_atom("CA", "*")) for r in actual],
                     [xyz(r.find_atom("CA", "*")) for r in designed])[2]


def write_backbone_structure(chains, path):
    structure = gemmi.Structure()
    model = gemmi.Model("1")
    for name, records in chains.items():
        chain = gemmi.Chain(name)
        for position, residue, amino_acid in records:
            copied = residue.clone()
            copied.seqid = gemmi.SeqId(position, " ")
            copied.name = gemmi.expand_one_letter(amino_acid, gemmi.ResidueKind.AA)
            copied.het_flag = "A"
            for i in reversed(range(len(copied))):
                if copied[i].name not in BACKBONE_ATOMS:
                    del copied[i]
            chain.add_residue(copied)
        model.add_chain(chain)
    structure.add_model(model)
    structure.write_pdb(str(path))


def _placement_sources(dossier):
    """The S1 preparation plan and its assembly auth-chain map, when they are readable."""
    if dossier is None:
        return None, []
    root = Path(dossier)
    plan_path, map_path = root / "preparation_plan.json", root / "assembly_chain_map.tsv"
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else None
    rows = []
    if map_path.exists():
        with map_path.open() as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
    return plan, rows


def equivalent_placements(prediction, dossier=None, *, primary_chain=None):
    """Symmetry-equivalent predicted target copies declared by the S1 preparation plan.

    A homomeric biological assembly contains several copies of the same target protomer,
    so the frozen protocol's chain-name order must not be the only correspondence that is
    ever measured. This is an add-only enumeration: it never replaces the protocol
    placement and it never invents a correspondence that the plan does not declare.

    The group is taken from the documented preparation records only. Assembly auth chains
    whose observed target UniProt map is exactly the anchor's observed map are copies of
    one protomer; a plan-level ``assembly.equivalent_placement_auth_chains`` declaration is
    accepted only when it is consistent with that observed map. A predicted target chain
    joins the group only when it carries the identical sequence and the identical mapped
    positions as the protocol's primary target chain. A heteromer, an undocumented
    assembly, a competing partner or an inconsistent declaration therefore collapses to the
    single recorded placement with an explicit basis instead of guessing.
    """
    targets = [chain for chain in prediction.get("input_chains", []) if chain.get("role") == "target"]
    primary = primary_chain or (targets[0]["id"] if targets else None)
    record = {"primary_chain": primary, "placement_chains": [primary] if primary else [],
              "declared_protomers": 1, "predicted_copies": 1,
              "assembly_equivalent_auth_chains": [], "basis": "no_target_chain"}
    if primary is None:
        return record
    reference = next((chain for chain in targets if chain["id"] == primary), None)
    if reference is None:
        record["basis"] = "primary_chain_is_not_a_prediction_target"
        return record
    copies = [reference["id"]] + [
        chain["id"] for chain in targets
        if chain["id"] != reference["id"] and chain.get("sequence") == reference.get("sequence")
        and list(chain.get("residue_positions") or []) == list(reference.get("residue_positions") or [])]
    record["predicted_copies"] = len(copies)
    plan, rows = _placement_sources(dossier)
    if not plan:
        record["basis"] = "no_preparation_plan"
        return record
    assembly = plan.get("assembly") or {}
    anchor = assembly.get("anchor_auth_chain") or plan.get("reference_chain")
    observed = {}
    for row in rows:
        if row.get("observed") != "True":
            continue
        name = str(row.get("auth_asym_id") or row.get("auth_chain") or "")
        position = _position(row.get("uniprot_position"))
        if not name or position is None:
            continue
        observed.setdefault(name, {})[position] = row.get("observed_amino_acid") or row.get("amino_acid") or ""
    anchor = str(anchor) if anchor is not None else None
    if anchor not in observed:
        record["basis"] = "anchor_chain_not_in_observed_assembly_map"
        return record
    competing = {str(item) for item in assembly.get("competing_partner_auth_chains") or []}
    equivalent = sorted(name for name, mapping in observed.items()
                        if mapping == observed[anchor] and name not in competing)
    if anchor in equivalent:
        equivalent = [anchor] + [name for name in equivalent if name != anchor]
    record["assembly_equivalent_auth_chains"] = equivalent
    declared = assembly.get("equivalent_placement_auth_chains")
    if declared is not None:
        declared = [str(item) for item in declared]
        if anchor not in declared:
            record["basis"] = "declared_placement_group_excludes_anchor"
            return record
        if not set(declared).issubset(set(equivalent)):
            record["basis"] = "declared_placement_group_conflicts_with_observed_assembly_map"
            return record
        equivalent = [anchor] + [name for name in declared if name != anchor]
        record["assembly_equivalent_auth_chains"] = equivalent
    record["declared_protomers"] = len(equivalent)
    if len(equivalent) < 2:
        record["basis"] = "single_declared_placement"
        return record
    if len(copies) < 2:
        record["basis"] = "single_predicted_target_copy"
        return record
    if len(copies) > len(equivalent):
        record["basis"] = (f"{len(copies)} predicted target copies exceed the {len(equivalent)} "
                           "declared equivalent assembly protomers")
        return record
    record["placement_chains"] = copies
    record["basis"] = ("preparation-plan assembly auth chains with an identical observed target "
                       "UniProt map, matched to predicted target chains with identical sequence "
                       "and mapped positions")
    return record


def _epitope_reference_chain(backbone, dossier, ref_lookup):
    """The design-view reference chain that carries the declared epitope, when documented."""
    tools = {str(tool) for tool, _ in ref_lookup}
    plan, _ = _placement_sources(dossier)
    canonical = Path(dossier) / "epitopes.yaml" if dossier is not None else None
    epitopes = yaml.safe_load(canonical.read_text()).get("epitopes", []) if canonical and canonical.exists() else []
    epitope_id = backbone.get("epitope_id")
    for source, records in (("epitopes.yaml", epitopes), ("preparation_plan.epitopes", (plan or {}).get("epitopes") or [])):
        for epitope in records:
            if epitope.get("epitope_id") != epitope_id:
                continue
            field = "tool_chain" if epitope.get("tool_chain") else "hotspot_chain"
            declared = str(epitope.get(field) or "")
            if not declared:
                continue
            if declared in tools:
                return declared, source + "." + field
            groups = documented_target_chains(dossier)
            matches = sorted(tool for tool, item in groups.items() if declared in item["auth"] and tool in tools)
            if len(matches) == 1:
                return matches[0], source + "." + field + " via chain_map author chain"
            # A conflicting canonical declaration must not be replaced by a legacy guess.
            return None, source + "." + field + " does not resolve to a reference tool chain"
    return None, None


def _design_pose_measurement(prediction, backbone, sequence, actual, ref_lookup, ref_residues,
                             assignment, run, directory, stem=None, interface_chain=None,
                             full_model=False, joined_context=None, terminal_trim=None):
    """The existing sc-DockQ arithmetic under an explicit predicted-chain to tool-chain map.

    ``assignment`` records which reference tool chain each prediction target chain is
    compared with. The default caller passes the frozen resolver result unchanged; a
    placement passes a permutation of the same map. Binder relabelling, backbone-only atom
    sets, reference-contacting interface weighting and DockQ are identical in both cases.

    ``full_model`` keeps the prediction's own heavy atoms on the model side of the same
    reference interface. It is a descriptive reconciliation with independently measured
    all-atom values only; the frozen metric always uses N/CA/C/O on both sides.
    """
    from DockQ.DockQ import load_PDB, run_on_all_native_interfaces
    # A two-chain Fab keeps VH and VL as separate chains; the reference honours the source
    # entity chain names (VH in the heavy chain, VL in the light chain), so each prediction
    # binder chain id is bridged to its reference chain by binder role/name. For a single
    # binder the reference chain name is the recorded backbone['binder_chain'].
    multibinder = bool(backbone.get("binder_chains"))
    def binder_ref_chain(name):
        if multibinder:
            return backbone["binder_chains"][name]["chain"]
        return backbone["binder_chain"]
    start_offset, _ = _trim_slice(terminal_trim)
    pred_chains, ref_chains, mapping, matched_targets = {}, {}, [], set()
    for chain in prediction["input_chains"]:
        name = chain["id"]
        residues = protein_residues(actual[0][name])
        tool_chain = assignment.get(name) if chain["role"] == "target" else None
        pred_chains[name], ref_chains[name] = [], []
        for index, residue in enumerate(residues):
            if chain["role"] == "binder":
                key = (binder_ref_chain(chain.get("name")), index + 1 + start_offset)
                aa = chain["sequence"][index] if chain.get("sequence") else sequence[index]
            else:
                uniprot = chain["residue_positions"][index]
                identity = (joined_context or {}).get(name, {}).get(uniprot, tool_chain)
                position_key = (identity, uniprot) if identity else None
                key = ref_lookup.get(position_key)
                aa = chain["sequence"][index]
            if key not in ref_residues:
                continue
            if chain["role"] == "target":
                matched_targets.add(position_key)
            position = index + 1
            pred_chains[name].append((position, residue, aa))
            ref_chains[name].append((position, ref_residues[key], aa))
            mapping.append({"prediction_chain": name, "prediction_position": position,
                            "reference_chain": key[0], "reference_position": key[1]})
    pred_chains = {k: v for k, v in pred_chains.items() if v}
    ref_chains = {k: v for k, v in ref_chains.items() if v}
    directory.mkdir(parents=True, exist_ok=True)
    pred_file = directory / (f"{stem}_prediction.pdb" if stem else "dockq_prediction.pdb")
    ref_file = directory / (f"{stem}_reference.pdb" if stem else "dockq_reference.pdb")
    write_backbone_structure(pred_chains, pred_file)
    write_backbone_structure(ref_chains, ref_file)
    model_file = run / prediction["structure_path"] if full_model else pred_file
    scores, _ = run_on_all_native_interfaces(load_PDB(str(model_file)), load_PDB(str(ref_file)),
                                            chain_map={k: k for k in ref_chains}, no_align=True)
    binder_ids = [c["id"] for c in prediction["input_chains"] if c["role"] == "binder"]
    interfaces = [r for r in scores.values()
                  if any(binder in {r["chain1"], r["chain2"]} for binder in binder_ids)
                  and (interface_chain is None or interface_chain in {r["chain1"], r["chain2"]})]
    total = sum(r["nat_total"] for r in interfaces)
    value = sum(r["DockQ"] * r["nat_total"] for r in interfaces) / total if total else None
    fields = ("DockQ", "iRMSD", "LRMSD", "fnat", "nat_total", "nat_correct", "chain1", "chain2")
    expected_binder = {binder: len(next(c for c in prediction["input_chains"]
                                        if c["id"] == binder and c["role"] == "binder")["sequence"])
                       for binder in binder_ids}
    matched_binder = {binder: len(ref_chains.get(binder, [])) for binder in binder_ids}
    coverage = {"reference_target_residues": len(ref_lookup), "matched_target_residues": len(matched_targets),
                "expected_binder_residues": sum(expected_binder.values()),
                "matched_binder_residues": sum(matched_binder.values())}
    if multibinder:
        coverage["binder_chains"] = {binder: {"expected": expected_binder[binder], "matched": matched_binder[binder]}
                                     for binder in binder_ids}
    complete = len(matched_targets) == len(ref_lookup) and coverage["matched_binder_residues"] == coverage["expected_binder_residues"]
    return {"value": value,
            "status": "NO_REFERENCE_INTERFACE" if not total else "EVALUATED" if complete else "PARTIAL_REFERENCE_COVERAGE",
            "coverage": coverage, "residue_map": mapping,
            "target_aligned_pose": target_aligned_pose(pred_chains, ref_chains, binder_ids),
            "interfaces": [{k: r[k] for k in fields} for r in interfaces],
            "reference": str(ref_file.relative_to(run)), "prediction": str(pred_file.relative_to(run))}


def design_dockq(prediction, backbone, sequence, run, output, *, dossier=None,
                 reference_mapping=None, reference_run=None, terminal_trim=None):
    """Use common mapped residues and backbone atoms on both sides of comparison.

    Generated scaffolds have no designed side chains. Relabel the reference with
    the actual candidate sequence; never align a poly-Gly scaffold by sequence.
    Target residues are looked up through the documented design identity of each prediction
    chain, never through the recorded ``source_chain`` name. For an evaluated target that
    identity is its tool chain; an S1 steric-context view has no tool chain, so the same
    documented ``view_chain`` that names its reference residues is used instead (never a
    bare chain name).

    ``sc_dockq`` and every other pre-existing field keep the frozen protocol placement
    unchanged. For a declared homomeric assembly the same measurement is additionally
    computed with each symmetry-equivalent predicted copy of the target placed on the
    declared epitope reference chain; those values, the best placement and the protocol
    placement that the frozen field used are recorded in new ``sc_dockq_*`` fields.
    """
    actual = gemmi.read_structure(str(run / prediction["structure_path"]))
    reference = gemmi.read_structure(str((reference_run or run) / backbone["mpnn_pdb"]))
    reference_rows = [r for r in backbone["chain_map"] if "target_tool_chain" in r]
    ref_lookup = {(r["target_tool_chain"], r["target_uniprot_position"]):
                  (r["chain"], r["mpnn_position"]) for r in reference_rows}
    mapping_v2 = reference_mapping == "same_author_context_v2"
    if mapping_v2 and (len(ref_lookup) != len(reference_rows) or len(set(ref_lookup.values())) != len(ref_lookup)):
        raise ValueError("Duplicate target identity or reference position in the backbone chain map")
    resolution = resolve_target_chains(prediction, dossier=dossier, structure=actual,
                                       reference_chain_map=backbone["chain_map"])
    identities = {record["prediction_chain"]: (record["tool_chain"] or record["steric_context_view"])
                  for record in resolution}
    covered = {identity for identity in identities.values() if identity}
    views = documented_steric_context_views(dossier)
    s1_tools = documented_target_chains(dossier)
    joined_context = {}
    # A single full receptor can span two design-view groups of the same physical chain.
    # Bridge only documented, disjoint UniProt positions; never join homomeric copies.
    if mapping_v2 and prediction.get("target_scope") == "campaign_full" and len(resolution) == 1:
        record = resolution[0]
        name, tool = record["prediction_chain"], record["tool_chain"]
        auth = {record["auth_chain"]}
        primary = s1_tools.get(tool)
        if primary and primary["auth"] == auth:
            chain = next(c for c in prediction["input_chains"] if c["id"] == name)
            positions = set(chain["residue_positions"])
            primary_positions = {pos for identity, pos in ref_lookup if identity == tool}
            joined = {}
            for view, item in sorted(views.items()):
                expected = {pos for identity, pos in ref_lookup if identity == view}
                if (view not in covered and view not in s1_tools and item["auth"] == auth
                        and expected and expected <= positions & item["uniprot"]
                        and not expected & (primary_positions | set(joined))):
                    joined.update({pos: view for pos in expected})
                    covered.add(view)
            if joined:
                joined_context[name] = joined
    unmatched_chains = sorted({tool for tool, _ in ref_lookup} - covered)
    # A full campaign input may intentionally exclude design-only steric context.
    # Keep it in the reference denominator and explicitly report partial coverage.
    missing_context = {name: sorted(position for tool, position in ref_lookup if tool == name)
                       for name in unmatched_chains if prediction.get("target_scope") == "campaign_full"
                       and name in views and name not in s1_tools
                       and {position for tool, position in ref_lookup if tool == name} <= views[name]["uniprot"]}
    required_missing = [name for name in unmatched_chains if name not in missing_context]
    if required_missing:
        raise ValueError("No prediction target chain resolves to reference tool chain(s) "
                         + ", ".join(required_missing)
                         + "; scoring would silently drop every target residue of that interface")
    ref_residues = {(c.name, r.seqid.num): r for c in reference[0] for r in protein_residues(c)}
    assignment = identities
    measured = _design_pose_measurement(prediction, backbone, sequence, actual, ref_lookup,
                                        ref_residues, assignment, run, output, joined_context=joined_context,
                                        terminal_trim=terminal_trim)
    result = {"sc_dockq": measured["value"], "sc_dockq_algorithm": DOCKQ_VERSION,
              "sc_dockq_definition": "common mapped residues; N/CA/C/O on both structures; reference-contact-weighted binder interfaces",
              "target_chain_resolution": resolution,
              "sc_dockq_status": measured["status"],
              "sc_dockq_coverage": measured["coverage"],
              "sc_dockq_reference": measured["reference"],
              "sc_dockq_prediction": measured["prediction"], "sc_dockq_residue_map": measured["residue_map"],
              "sc_dockq_interfaces": measured["interfaces"],
              "design_pose_rmsd": {**measured["target_aligned_pose"], "coverage": measured["coverage"],
                                   "reference": measured["reference"], "prediction": measured["prediction"]}}
    if joined_context:
        result["sc_dockq_joined_context"] = [
            {"prediction_chain": name, "reference_view": view,
             "uniprot_positions": sorted(pos for pos, identity in positions.items() if identity == view)}
            for name, positions in joined_context.items() for view in sorted(set(positions.values()))]
    if missing_context:
        result["sc_dockq_unpredicted_steric_context"] = missing_context
        result["sc_dockq_coverage_limit"] = "Full prediction excludes S1-documented design-only context; score covers common mapped residues only. Complete design-reference evidence is unavailable."
    epitope_chain, epitope_basis = _epitope_reference_chain(backbone, dossier, ref_lookup)
    holder = next((name for name, tool in assignment.items() if tool == epitope_chain), None) if epitope_chain else None
    group = equivalent_placements(prediction, dossier, primary_chain=holder)
    placements, best = [], None
    if holder is not None:
        for chain_id in group["placement_chains"]:
            placement_assignment = dict(assignment)
            displaced = placement_assignment.get(chain_id)
            placement_assignment[chain_id] = epitope_chain
            if chain_id != holder:
                placement_assignment[holder] = displaced
            directory = output / "placements" / f"placement_{chain_id}"
            item = _design_pose_measurement(prediction, backbone, sequence, actual, ref_lookup,
                                            ref_residues, placement_assignment, run, directory,
                                            f"placement_{chain_id}", joined_context=joined_context,
                                            terminal_trim=terminal_trim)
            full_item = _design_pose_measurement(prediction, backbone, sequence, actual, ref_lookup,
                                                 ref_residues, placement_assignment, run, directory,
                                                 f"placement_{chain_id}",
                                                 full_model=True, joined_context=joined_context,
                                                 terminal_trim=terminal_trim)
            entry = {"placement_chain": chain_id,
                     "design_epitope_reference_chain": epitope_chain,
                     "reference_chain_assignment": [
                         {"prediction_chain": name, "reference_tool_chain": tool}
                         for name, tool in placement_assignment.items() if tool],
                     "is_protocol_placement": chain_id == holder,
                     "sc_dockq": item["value"], "sc_dockq_status": item["status"],
                     "sc_dockq_coverage": item["coverage"],
                     "sc_dockq_interfaces": item["interfaces"],
                     "sc_dockq_full_model": full_item["value"],
                     "sc_dockq_full_model_status": full_item["status"],
                     "sc_dockq_full_model_interfaces": full_item["interfaces"],
                     "sc_dockq_reference": item["reference"],
                     "sc_dockq_prediction": item["prediction"]}
            placements.append(entry)
            if item["value"] is not None and (
                    best is None or (item["status"] == "EVALUATED", item["value"])
                    > (best["sc_dockq_status"] == "EVALUATED", best["sc_dockq"])):
                best = entry
    result.update({
        "sc_dockq_placement_group": group,
        "sc_dockq_epitope_reference_chain": epitope_chain,
        "sc_dockq_epitope_reference_basis": epitope_basis,
        "sc_dockq_placement_used": holder,
        "sc_dockq_placements": placements,
        "sc_dockq_best_placement": best["placement_chain"] if best else None,
        "sc_dockq_best_value": best["sc_dockq"] if best else None,
        "sc_dockq_placement_scope": (
            "Additive placement enumeration for a plan-declared homomeric assembly. Every pre-existing "
            "field keeps the frozen protocol placement, threshold, gate and contact definition; a "
            "placement only re-uses the same sc-DockQ arithmetic with another predicted copy of the "
            "same target chain mapped onto the declared epitope reference chain. "
            "All binder interfaces retain the reference-contact-weighted aggregation. "
            "sc_dockq_full_model repeats that aggregation with the prediction's own heavy atoms; it is a "
            "descriptive reconciliation with independently measured all-atom values, not a gate or "
            "threshold, and sc_dockq remains the frozen N/CA/C/O measurement.")})
    return result
