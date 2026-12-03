"""Zero-GPU independent ipSAE recomputation, failure diagnosis signatures, and PAE uint8 quantization."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import gemmi
import numpy as np

from .metrics import directed_ipsae


def independent_recompute_ipsae_min(
    pae: np.ndarray,
    tokens: list[dict[str, Any]],
    input_chains: list[dict[str, Any]],
    pae_cutoff: float = 10.0,
) -> dict[str, Any]:
    """Independent zero-GPU Type==asym d0res ipSAE verification matching DunbrackLab/IPSAE."""
    if pae.shape != (len(tokens), len(tokens)) or not np.isfinite(pae).all():
        raise ValueError("PAE matrix shape/values mismatch token map")

    binders = [c["id"] for c in input_chains if c.get("role") == "binder"]
    targets = [c["id"] for c in input_chains if c.get("role") == "target"]
    idx_by_chain = {
        c["id"]: [t["token_index"] for t in tokens if t["chain_id"] == c["id"]]
        for c in input_chains
    }
    pairs = []
    for t_id in targets:
        ti = idx_by_chain[t_id]
        for b_id in binders:
            bi = idx_by_chain[b_id]
            t_to_b = directed_ipsae(pae[np.ix_(ti, bi)], pae_cutoff)
            b_to_t = directed_ipsae(pae[np.ix_(bi, ti)], pae_cutoff)
            pairs.append({
                "target_chain": t_id,
                "binder_chain": b_id,
                "t_to_b": float(t_to_b),
                "b_to_t": float(b_to_t),
                "ipsae_min": float(min(t_to_b, b_to_t)),
                "ipsae_max": float(max(t_to_b, b_to_t)),
            })
    if not pairs:
        raise ValueError("No target-binder chain pairs to score")
    best = max(pairs, key=lambda p: p["ipsae_min"])
    return {
        "ipsae_min": best["ipsae_min"],
        "ipsae_max": max(p["ipsae_max"] for p in pairs),
        "t_to_b": best["t_to_b"],
        "b_to_t": best["b_to_t"],
        "pairs": pairs,
    }


def _chain_coords(structure: gemmi.Structure, chain_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    ca_pts, heavy_pts = [], []
    model = structure[0]
    for cid in chain_ids:
        if cid not in {ch.name for ch in model}:
            continue
        for res in model[cid]:
            if res.het_flag != "A":
                continue
            ca = res.find_atom("CA", "*")
            if ca is not None:
                ca_pts.append([ca.pos.x, ca.pos.y, ca.pos.z])
            for atom in res:
                if atom.element.name not in {"H", "D"}:
                    heavy_pts.append([atom.pos.x, atom.pos.y, atom.pos.z])
    ca_arr = np.asarray(ca_pts, dtype=np.float64) if ca_pts else np.empty((0, 3), dtype=np.float64)
    hv_arr = np.asarray(heavy_pts, dtype=np.float64) if heavy_pts else np.empty((0, 3), dtype=np.float64)
    return ca_arr, hv_arr


def classify_failure_signature(
    cif_path: Path,
    pae: np.ndarray,
    plddt: np.ndarray,
    tokens: list[dict[str, Any]],
    input_chains: list[dict[str, Any]],
    ipsae_min: float,
    *,
    reference_cif: Path | None = None,
    seed_scores: list[float] | None = None,
) -> dict[str, Any]:
    """Extract lightweight diagnostic signature before heavy structure artifacts are pruned."""
    binders = [c["id"] for c in input_chains if c.get("role") == "binder"]
    targets = [c["id"] for c in input_chains if c.get("role") == "target"]
    b_toks = [t["token_index"] for t in tokens if t["chain_id"] in binders]
    t_toks = [t["token_index"] for t in tokens if t["chain_id"] in targets]

    plddt_100 = plddt * 100.0 if plddt.size and float(np.max(plddt)) <= 1.05 else plddt
    binder_plddt = float(np.mean(plddt_100[b_toks])) if b_toks else 0.0

    # Seed spike check takes precedence when multi-seed evidence collapses
    if seed_scores and len(seed_scores) >= 3:
        spread = max(seed_scores) - min(seed_scores)
        if spread > 0.15 or min(seed_scores) < 0.25 <= max(seed_scores):
            return {
                "signature": "SEED_SPIKE",
                "binder_plddt": round(binder_plddt, 2),
                "seed_spread": round(float(spread), 4),
            }

    st = gemmi.read_structure(str(cif_path))
    b_ca, b_heavy = _chain_coords(st, binders)
    t_ca, t_heavy = _chain_coords(st, targets)

    centroid_dist = float(np.linalg.norm(b_ca.mean(axis=0) - t_ca.mean(axis=0))) if len(b_ca) and len(t_ca) else 999.0
    min_heavy_dist = 999.0
    pairs_4_5 = 0
    if len(b_heavy) and len(t_heavy):
        for s in range(0, len(b_heavy), 128):
            d = np.linalg.norm(b_heavy[s:s + 128, None, :] - t_heavy[None, :, :], axis=-1)
            min_heavy_dist = min(min_heavy_dist, float(d.min()))
            pairs_4_5 += int((d < 4.5).sum())

    n0res = int((pae[np.ix_(b_toks, t_toks)] < 10.0).any(axis=1).sum()) if b_toks and t_toks else 0

    sig = "OK"
    if binder_plddt < 72.0:
        sig = "UNFOLDED_DOMAIN"
    elif ipsae_min < 0.10 and (centroid_dist > 40.0 or pairs_4_5 < 5):
        sig = "NO_CONTACT"
    elif ipsae_min < 0.10 and min_heavy_dist < 1.8 and n0res == 0:
        sig = "CLASH_LOW_CONF"
    elif ipsae_min < 0.25 and pairs_4_5 >= 5:
        sig = "INTERFACE_SLIP"

    return {
        "signature": sig,
        "binder_plddt": round(binder_plddt, 2),
        "centroid_dist_A": round(centroid_dist, 2),
        "min_heavy_dist_A": round(min_heavy_dist, 2),
        "pairs_below_4_5A": pairs_4_5,
        "n0res": n0res,
    }


def quantize_pae_u8(pae: np.ndarray, plddt: np.ndarray, out_path: Path, *, step: float = 0.25) -> dict[str, Any]:
    """Quantize PAE to uint8 (0..63.75 A at 0.25 A resolution) and pLDDT to uint8 (~10x smaller)."""
    pae_q = np.clip(np.rint(np.asarray(pae, dtype=np.float32) / step), 0, 255).astype(np.uint8)
    plddt_arr = np.asarray(plddt, dtype=np.float32)
    plddt_100 = plddt_arr * 100.0 if plddt_arr.size and float(np.max(plddt_arr)) <= 1.05 else plddt_arr
    plddt_q = np.clip(np.rint(plddt_100 * 2.5), 0, 255).astype(np.uint8)  # 0.4 pLDDT unit step
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        pae_q=pae_q,
        plddt_q=plddt_q,
        pae_step=np.asarray([step], dtype=np.float32),
        plddt_step=np.asarray([0.4], dtype=np.float32),
    )
    return {
        "path": str(out_path),
        "bytes": out_path.stat().st_size,
        "shape": list(pae_q.shape),
        "step_A": step,
    }


def dequantize_pae_u8(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Restore quantized PAE (in Angstrom) and pLDDT (0..100 scale) from pae_u8.npz."""
    with np.load(path, allow_pickle=False) as data:
        pae_step = float(data["pae_step"][0])
        plddt_step = float(data["plddt_step"][0])
        pae = data["pae_q"].astype(np.float32) * pae_step
        plddt = data["plddt_q"].astype(np.float32) * plddt_step
    return pae, plddt
