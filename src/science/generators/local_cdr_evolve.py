"""PAE/contact-guided 6-site CDR local evolution loop for unconverged coarse scaffolds."""
from __future__ import annotations

import hashlib
from pathlib import Path
import random
import re
from typing import Any

import gemmi
import numpy as np

from .point_polish import SUBSTITUTIONS, _infer_binder_and_target_chains
from .rfd4 import resolve_vhh_cdr_positions

AA20 = "ACDEFGHIKLMNPQRSTVWY"
_NGLYC_RE = re.compile(r"N[^P][ST]")


def is_eligible_for_local_cdr_evolve(
    parent_ipsae: float,
    *,
    is_converged: bool = False,
    min_ipsae: float = 0.35,
    max_ipsae: float = 0.65,
) -> tuple[bool, str]:
    """Gate local CDR evolution to unconverged scaffolds with an established interface."""
    if is_converged:
        return False, "CONVERGED_USE_PARTIAL_DIFFUSION"
    if parent_ipsae < min_ipsae:
        return False, "INTERFACE_TOO_WEAK"
    if parent_ipsae >= max_ipsae:
        return False, "NEAR_CONVERGED_USE_PARTIAL_DIFFUSION"
    return True, "ELIGIBLE"


def _heavy_coords(residue: gemmi.Residue) -> np.ndarray:
    pts = [
        [atom.pos.x, atom.pos.y, atom.pos.z]
        for atom in residue
        if atom.element.name not in {"H", "D"}
    ]
    return np.asarray(pts, dtype=np.float64) if pts else np.empty((0, 3), dtype=np.float64)


def _cdr_and_fr_positions(sequence: str, molecule_type: str) -> tuple[set[int], set[int]]:
    """Return 1-based (cdr_positions, locked_framework_positions)."""
    n = len(sequence)
    if molecule_type != "VHH":
        return set(range(1, n + 1)), set()
    cdr_pos = resolve_vhh_cdr_positions(sequence)
    fr_pos = {i for i in range(1, n + 1) if i not in cdr_pos}
    return cdr_pos, fr_pos


def select_editable_cdr_sites(
    cif_path: Path,
    pae: np.ndarray,
    plddt: np.ndarray,
    tokens: list[dict[str, Any]],
    input_chains: list[dict[str, Any]],
    sequence: str,
    *,
    molecule_type: str = "VHH",
    n_sites: int = 6,
) -> dict[str, Any]:
    """Select 6 weak editable CDR positions while protecting FR, Cys, and strong contacts."""
    seq = sequence.strip().upper()
    n = len(seq)
    if pae.shape != (len(tokens), len(tokens)) or plddt.shape != (len(tokens),):
        raise ValueError("PAE/pLDDT shape must match token_map length")

    binder_ids = [c["id"] for c in input_chains if c.get("role") == "binder"]
    target_ids = [c["id"] for c in input_chains if c.get("role") == "target"]
    binder_tokens = [t["token_index"] for t in tokens if t["chain_id"] in binder_ids]
    target_tokens = [t["token_index"] for t in tokens if t["chain_id"] in target_ids]
    if len(binder_tokens) != n or not target_tokens:
        raise ValueError(f"Binder token count {len(binder_tokens)} != sequence length {n} or no target tokens")

    structure = gemmi.read_structure(str(cif_path))
    binder_res, target_res = _infer_binder_and_target_chains(
        structure, input_chains, seq, binder_ids[0] if binder_ids else None
    )
    if len(binder_res) != n:
        raise ValueError(f"Structure binder residue count {len(binder_res)} != sequence length {n}")

    t_coords_list = [_heavy_coords(r) for r in target_res]
    t_res_names = [r.name for r in target_res]
    t_all = np.vstack([c for c in t_coords_list if len(c)]) if any(len(c) for c in t_coords_list) else np.empty((0, 3))

    cdr_pos, fr_pos = _cdr_and_fr_positions(seq, molecule_type)
    plddt_100 = plddt * 100.0 if float(np.max(plddt)) <= 1.05 else plddt

    protected_cys = {i for i, aa in enumerate(seq, 1) if aa == "C"}
    protected_anchors: set[int] = set()
    site_records = []

    for pos1 in range(1, n + 1):
        b_tok = binder_tokens[pos1 - 1]
        aa = seq[pos1 - 1]
        b_pts = _heavy_coords(binder_res[pos1 - 1])
        if len(b_pts) and len(t_all):
            dists = np.linalg.norm(b_pts[:, None, :] - t_all[None, :, :], axis=-1)
            min_dist = float(dists.min())
        else:
            min_dist = 99.0

        # Bidirectional PAE between this binder residue and target chains
        pae_bt = pae[b_tok, target_tokens]
        pae_tb = pae[target_tokens, b_tok]
        cross_pae = float(0.5 * (np.min(pae_bt) + np.min(pae_tb)))
        top5_k = min(5, len(target_tokens))
        top5_pae = float(0.5 * (np.mean(np.sort(pae_bt)[:top5_k]) + np.mean(np.sort(pae_tb)[:top5_k])))
        res_plddt = float(plddt_100[b_tok])

        # Protect strong anchor contacts and interfacial salt-bridge/H-bond partners
        is_salt_bridge_partner = False
        if aa in {"D", "E", "K", "R", "H"} and min_dist < 3.5 and top5_pae < 6.0:
            is_salt_bridge_partner = True
        is_strong_anchor = (min_dist < 4.0 and top5_pae < 5.0 and res_plddt >= 85.0)
        if is_strong_anchor or is_salt_bridge_partner:
            protected_anchors.add(pos1)

        in_cdr = pos1 in cdr_pos
        locked = (pos1 in fr_pos) or (pos1 in protected_cys) or (pos1 in protected_anchors) or not in_cdr

        # Weakness priority: near interface (<9 A) or clash (<2 A), high PAE, lower local pLDDT
        near_bonus = 6.0 if min_dist <= 9.0 else max(0.0, 4.0 - 0.25 * (min_dist - 9.0))
        clash_bonus = 8.0 if min_dist < 2.0 else 0.0
        weakness = top5_pae + max(0.0, (90.0 - res_plddt) * 0.25) + near_bonus + clash_bonus
        site_records.append({
            "position": pos1,
            "aa": aa,
            "in_cdr": in_cdr,
            "locked": locked,
            "min_target_dist_A": round(min_dist, 2),
            "min_cross_pae": round(cross_pae, 2),
            "top5_cross_pae": round(top5_pae, 2),
            "plddt": round(res_plddt, 2),
            "weakness_score": round(weakness, 3),
        })

    editable_pool = [r for r in site_records if not r["locked"]]
    editable_pool.sort(key=lambda r: (-r["weakness_score"], r["min_target_dist_A"], r["position"]))
    targeted_sites = [r["position"] for r in editable_pool[:n_sites]]

    return {
        "molecule_type": molecule_type,
        "sequence_length": n,
        "framework_positions": sorted(fr_pos),
        "protected_cys_positions": sorted(protected_cys),
        "protected_anchor_positions": sorted(protected_anchors),
        "editable_pool_positions": [r["position"] for r in editable_pool],
        "targeted_sites": targeted_sites,
        "site_metrics": site_records,
    }


def _creates_forbidden_motif(seq: str, pos1: int, new_aa: str) -> bool:
    if new_aa == "C":
        return True
    idx = pos1 - 1
    candidate = seq[:idx] + new_aa + seq[idx + 1:]
    lo = max(0, idx - 2)
    hi = min(len(candidate), idx + 3)
    return bool(_NGLYC_RE.search(candidate[lo:hi]))


def _mutate_positions(seq: str, positions: list[int], rng: random.Random) -> tuple[str, list[dict]]:
    chars = list(seq)
    mutations = []
    for pos1 in positions:
        old = chars[pos1 - 1]
        if old == "C":
            continue
        choices = [aa for aa in SUBSTITUTIONS.get(old, tuple("ASTVDERKQ")) if aa != old]
        rng.shuffle(choices)
        chosen = None
        for cand_aa in choices:
            if not _creates_forbidden_motif("".join(chars), pos1, cand_aa):
                chosen = cand_aa
                break
        if chosen is None:
            for cand_aa in AA20:
                if cand_aa != old and not _creates_forbidden_motif("".join(chars), pos1, cand_aa):
                    chosen = cand_aa
                    break
        if chosen and chosen != old:
            chars[pos1 - 1] = chosen
            mutations.append({"position": pos1, "from": old, "to": chosen})
    return "".join(chars), mutations


def generate_round_variants(
    parent_seq: str,
    site_plan: dict[str, Any],
    *,
    n_targeted: int = 3,
    n_explore: int = 1,
    seed: int = 42,
    existing_sequences: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Generate 3 weak-region targeted variants + 1 equal-size random CDR exploration variant."""
    seq = parent_seq.strip().upper()
    targeted_sites = list(site_plan.get("targeted_sites") or [])
    pool = list(site_plan.get("editable_pool_positions") or targeted_sites)
    if not pool:
        return []

    seen = {seq} | set(existing_sequences or set())
    rng = random.Random(seed)
    variants: list[dict[str, Any]] = []
    k = max(1, min(len(pool), len(targeted_sites) or 6))

    # 3 targeted variants perturbing subsets/full set of weak sites
    for idx in range(n_targeted):
        # Mix 2-site to full k-site targeted edits across the 3 variants for stepped exploration
        sub_k = k if idx == 0 else max(2, min(k, k - idx))
        sub_sites = targeted_sites[:sub_k] if targeted_sites else pool[:sub_k]
        for attempt in range(12):
            mutated, muts = _mutate_positions(seq, sub_sites, rng)
            if mutated not in seen and muts:
                seen.add(mutated)
                variants.append({
                    "variant_id": f"cdr-targeted-{idx + 1}",
                    "kind": "TARGETED_WEAK_CDR",
                    "sequence": mutated,
                    "seq_sha256": hashlib.sha256(mutated.encode()).hexdigest(),
                    "mutations": muts,
                })
                break

    # 1 exploration variant picking k sites randomly from editable CDR pool
    for idx in range(n_explore):
        for attempt in range(12):
            explore_sites = sorted(rng.sample(pool, min(k, len(pool))))
            mutated, muts = _mutate_positions(seq, explore_sites, rng)
            if mutated not in seen and muts:
                seen.add(mutated)
                variants.append({
                    "variant_id": f"cdr-explore-{idx + 1}",
                    "kind": "RANDOM_CDR_EXPLORE",
                    "sequence": mutated,
                    "seq_sha256": hashlib.sha256(mutated.encode()).hexdigest(),
                    "mutations": muts,
                })
                break

    return variants


def advance_evolution_round(
    parents: list[dict[str, Any]],
    variants: list[dict[str, Any]],
    *,
    keep_top: int = 2,
    noise_band: float = 0.008,
    max_rounds: int = 3,
    round_idx: int = 1,
    stagnant_rounds: int = 0,
    stagnant_limit: int = 1,
) -> dict[str, Any]:
    """Compete parents and evaluated variants on identical ipSAE_min, keeping global Top-K."""
    prev_best = max((float(p["ipsae_min"]) for p in parents), default=0.0)
    by_seq: dict[str, dict[str, Any]] = {}
    for item in list(parents) + list(variants):
        seq = str(item["sequence"]).strip().upper()
        score = float(item["ipsae_min"])
        prev = by_seq.get(seq)
        if prev is None or score > float(prev["ipsae_min"]):
            by_seq[seq] = {**item, "sequence": seq}

    ranked = sorted(by_seq.values(), key=lambda r: float(r["ipsae_min"]), reverse=True)
    survivors = ranked[:keep_top]
    new_best = float(survivors[0]["ipsae_min"]) if survivors else 0.0
    delta_best = new_best - prev_best
    new_stagnant = 0 if delta_best >= noise_band else (int(stagnant_rounds) + 1)
    eff_stag_limit = max(1, int(stagnant_limit))

    early_stop = False
    stop_reason = None
    if round_idx >= max_rounds:
        early_stop = True
        stop_reason = "MAX_ROUNDS_REACHED"
    elif new_stagnant >= eff_stag_limit:
        early_stop = True
        stop_reason = "BELOW_NOISE_BAND_HANDOFF_PARTIAL_DIFFUSION"

    return {
        "round_idx": round_idx,
        "prev_best_ipsae": round(prev_best, 4),
        "new_best_ipsae": round(new_best, 4),
        "delta_best_ipsae": round(delta_best, 4),
        "stagnant_rounds": new_stagnant,
        "survivors": survivors,
        "early_stop": early_stop,
        "stop_reason": stop_reason,
    }
