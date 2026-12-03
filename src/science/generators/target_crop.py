"""Deterministic hotspot-centered target cropping for GPU-bounded backbone generation."""
from __future__ import annotations

import math
from pathlib import Path
import re
import shutil

import gemmi


def _parse_hotspot(token: str) -> tuple[str, int, str]:
    text = str(token).strip()
    m = re.fullmatch(r"([A-Za-z0-9]+?)(-?\d+)([A-Za-z]?)", text)
    if not m:
        raise ValueError(f"Invalid hotspot identifier: {token!r}")
    return m.group(1), int(m.group(2)), m.group(3)


def _residue_key(chain_name: str, res: gemmi.Residue) -> tuple[str, int, str]:
    return (chain_name, int(res.seqid.num), res.seqid.icode.strip())


def crop_target_around_hotspots(
    source_pdb: Path,
    hotspots: list[str] | tuple[str, ...] | None,
    out_pdb: Path,
    *,
    max_residues: int,
    flank: int = 12,
    gap_bridge: int = 4,
) -> dict:
    """Keep hotspot neighborhoods and nearest interface chains within ``max_residues``.

    Original chain IDs, author residue sequence numbers, and insertion codes are preserved so
    downstream target maps and full-assembly back-checks stay aligned with UniProt coordinates.
    """
    src = Path(source_pdb)
    dst = Path(out_pdb)
    dst.parent.mkdir(parents=True, exist_ok=True)

    st = gemmi.read_structure(str(src))
    if not st or not st[0]:
        raise ValueError(f"Empty target structure: {src}")
    model = st[0]

    ordered: list[tuple[str, int, gemmi.Residue, tuple[float, float, float]]] = []
    by_chain: dict[str, list[tuple[int, gemmi.Residue]]] = {}
    key_to_idx: dict[tuple[str, int, str], int] = {}
    for chain in model:
        chain_list: list[tuple[int, gemmi.Residue]] = []
        for res in chain:
            if res.het_flag != "A":
                continue
            ca = res.find_atom("CA", "*")
            if ca is None:
                continue
            idx = len(ordered)
            key = _residue_key(chain.name, res)
            ordered.append((chain.name, len(chain_list), res, (ca.pos.x, ca.pos.y, ca.pos.z)))
            chain_list.append((idx, res))
            key_to_idx[key] = idx
        if chain_list:
            by_chain[chain.name] = chain_list

    total = len(ordered)
    if total == 0:
        raise ValueError(f"Target contains no polymer CA residues: {src}")

    if max_residues <= 0 or total <= max_residues:
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)
        return {
            "cropped": False,
            "original_residues": total,
            "kept_residues": total,
            "max_residues": int(max_residues),
            "out_pdb": str(dst),
            "chains": list(by_chain.keys()),
        }

    if not hotspots:
        raise ValueError(f"Target exceeds max_residues={max_residues} ({total} aa) and has no hotspots to center crop")

    hotspot_indices: list[int] = []
    missing: list[str] = []
    for item in hotspots:
        ch, num, icode = _parse_hotspot(str(item))
        idx = key_to_idx.get((ch, num, icode))
        if idx is None and not icode:
            # Fallback if crystal structure carries an insertion code on matching chain/seqid
            idx = next((v for (kch, knum, _), v in key_to_idx.items() if kch == ch and knum == num), None)
        if idx is None:
            missing.append(str(item))
        elif idx not in hotspot_indices:
            hotspot_indices.append(idx)

    if not hotspot_indices or missing:
        raise ValueError(f"Hotspot(s) missing from target structure {src}: missing={missing!r}")

    selected: set[int] = set()
    # 1. Seed every hotspot residue plus sequence-local flanking neighbors on the same chain.
    effective_flank = min(max(0, int(flank)), 6) if len(by_chain) > 1 else max(0, int(flank))
    flank_candidates: list[tuple[int, int]] = []
    hotspot_set_seed = set(hotspot_indices)
    for h_idx in hotspot_indices:
        selected.add(h_idx)
        ch_name, pos_in_chain, _, _ = ordered[h_idx]
        chain_list = by_chain[ch_name]
        lo = max(0, pos_in_chain - effective_flank)
        hi = min(len(chain_list), pos_in_chain + effective_flank + 1)
        for j in range(lo, hi):
            g_idx = chain_list[j][0]
            if g_idx not in hotspot_set_seed:
                flank_candidates.append((abs(j - pos_in_chain), g_idx))

    if len(by_chain) > 1:
        seed_budget = int(max_residues * 0.60)
        best_dist: dict[int, int] = {}
        for dist_seq, g_idx in flank_candidates:
            if g_idx not in best_dist or dist_seq < best_dist[g_idx]:
                best_dist[g_idx] = dist_seq
        ordered_flanks = sorted(best_dist.items(), key=lambda item: (item[1], item[0]))
        for g_idx, _ in ordered_flanks:
            if len(selected) >= seed_budget:
                break
            selected.add(g_idx)
    else:
        for _, g_idx in flank_candidates:
            selected.add(g_idx)

    # 2. Expand spatially by minimum Euclidean CA distance to any hotspot across ALL chains.
    hotspot_coords = [ordered[h][3] for h in hotspot_indices]
    if len(selected) < max_residues:
        remaining = []
        for idx, (_, _, _, coord) in enumerate(ordered):
            if idx in selected:
                continue
            cx, cy, cz = coord
            d2 = min((cx - hx) ** 2 + (cy - hy) ** 2 + (cz - hz) ** 2 for hx, hy, hz in hotspot_coords)
            remaining.append((d2, idx))
        remaining.sort(key=lambda item: (item[0], item[1]))
        need = max_residues - len(selected)
        for _, idx in remaining[:need]:
            selected.add(idx)

    # 3. Bridge small interior sequence gaps along each chain to avoid jagged fragment splits.
    soft_cap = max_residues + 12
    if gap_bridge > 0:
        for ch_name, chain_list in by_chain.items():
            chosen_pos = [p for p, (g_idx, _) in enumerate(chain_list) if g_idx in selected]
            for a, b in zip(chosen_pos, chosen_pos[1:]):
                gap = b - a - 1
                if 0 < gap <= gap_bridge and len(selected) + gap <= soft_cap:
                    for p in range(a + 1, b):
                        selected.add(chain_list[p][0])

    # 3b. Drop tiny orphan fragments (<5 residues) without hotspots so RFD4 fragment splitting stays bounded.
    hotspot_set = set(hotspot_indices)
    min_fragment = 5
    for ch_name, chain_list in by_chain.items():
        run_pos: list[int] = []
        for p, (g_idx, _) in enumerate(chain_list):
            if g_idx in selected:
                run_pos.append(p)
            else:
                if run_pos and len(run_pos) < min_fragment and not any(chain_list[k][0] in hotspot_set for k in run_pos):
                    for k in run_pos:
                        selected.discard(chain_list[k][0])
                run_pos = []
        if run_pos and len(run_pos) < min_fragment and not any(chain_list[k][0] in hotspot_set for k in run_pos):
            for k in run_pos:
                selected.discard(chain_list[k][0])

    # 3c. Ensure contiguous fragments remain well within RFD4's single-character chain limit (<= 24).
    def _segments():
        segs = []
        for ch_name, chain_list in by_chain.items():
            cur = []
            for p, (g_idx, res) in enumerate(chain_list):
                prev_num = int(chain_list[p - 1][1].seqid.num) if p > 0 else None
                if g_idx in selected and (not cur or p == cur[-1] + 1 and int(res.seqid.num) == prev_num + 1):
                    cur.append(p)
                else:
                    if cur:
                        segs.append((ch_name, cur))
                    cur = [p] if g_idx in selected else []
            if cur:
                segs.append((ch_name, cur))
        return segs

    segs = _segments()
    while len(segs) > 24:
        removable = [
            (len(cur), ch_name, cur)
            for ch_name, cur in segs
            if not any(by_chain[ch_name][k][0] in hotspot_set for k in cur)
        ]
        if not removable:
            break
        removable.sort(key=lambda item: (item[0], item[1]))
        _, ch_name, cur = removable[0]
        for k in cur:
            selected.discard(by_chain[ch_name][k][0])
        segs = _segments()

    # 4. Write clean structure preserving original chain IDs and residue numbering.
    out = gemmi.Structure()
    out_model = out.add_model(gemmi.Model(1))
    kept_keys: list[dict] = []
    kept_chains: list[str] = []
    for ch_name, chain_list in by_chain.items():
        ch_indices = [g_idx for g_idx, _ in chain_list if g_idx in selected]
        if not ch_indices:
            continue
        kept_chains.append(ch_name)
        out_ch = out_model.add_chain(gemmi.Chain(ch_name))
        for g_idx in ch_indices:
            res = ordered[g_idx][2]
            clone = res.clone()
            for i in range(len(clone) - 1, -1, -1):
                if clone[i].element.name in {"H", "D"}:
                    del clone[i]
            out_ch.add_residue(clone)
            kept_keys.append({
                "chain": ch_name,
                "res_num": int(res.seqid.num),
                "icode": res.seqid.icode.strip(),
            })

    out.write_pdb(str(dst))
    return {
        "cropped": True,
        "original_residues": total,
        "kept_residues": len(kept_keys),
        "max_residues": int(max_residues),
        "out_pdb": str(dst),
        "chains": kept_chains,
        "kept_keys": kept_keys,
    }
