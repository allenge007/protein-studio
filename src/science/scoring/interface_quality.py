"""Lightweight CPU auxiliary interface-packing scorer for high-scoring candidates only."""
from pathlib import Path

import gemmi
import numpy as np


_POSITIVE_RES = {"ARG", "LYS"}
_NEGATIVE_RES = {"ASP", "GLU"}
_POSITIVE_ATOMS = {"NH1", "NH2", "NE", "NZ"}
_NEGATIVE_ATOMS = {"OD1", "OD2", "OE1", "OE2"}


def compute_interface_packing(
    structure_path: Path | str,
    binder_chain_ids: list[str],
    target_chain_ids: list[str],
    *,
    plddt: np.ndarray | None = None,
    tokens: list[dict] | None = None,
) -> dict:
    """Measure interface heavy-atom packing, H-bonds, salt bridges, hydrophobic contacts, and soft clashes."""
    structure = gemmi.read_structure(str(structure_path))
    model = structure[0]
    chains_by_id = {c.name: c for c in model}

    b_coords, b_elem, b_res_idx, b_res_name, b_atom_name = [], [], [], [], []
    binder_tokens_by_chain = {}
    if tokens is not None:
        for cid in binder_chain_ids:
            binder_tokens_by_chain[cid] = [t["token_index"] for t in tokens if t["chain_id"] == cid]

    binder_token_list = []
    res_cursor = 0
    for cid in binder_chain_ids:
        ch = chains_by_id.get(cid)
        if ch is None:
            continue
        residues = [r for r in ch if r.het_flag == "A" and r.find_atom("CA", "*") is not None]
        cid_toks = binder_tokens_by_chain.get(cid, [])
        for idx, res in enumerate(residues):
            tok_i = cid_toks[idx] if idx < len(cid_toks) else None
            binder_token_list.append(tok_i)
            for atom in res:
                if atom.element.name in {"H", "D"}:
                    continue
                b_coords.append([atom.pos.x, atom.pos.y, atom.pos.z])
                b_elem.append(atom.element.name.upper())
                b_res_idx.append(res_cursor)
                b_res_name.append(res.name.upper())
                b_atom_name.append(atom.name.strip().upper())
            res_cursor += 1

    t_coords, t_elem, t_res_name, t_atom_name = [], [], [], []
    for cid in target_chain_ids:
        ch = chains_by_id.get(cid)
        if ch is None:
            continue
        for res in ch:
            if res.het_flag != "A" or res.find_atom("CA", "*") is None:
                continue
            for atom in res:
                if atom.element.name in {"H", "D"}:
                    continue
                t_coords.append([atom.pos.x, atom.pos.y, atom.pos.z])
                t_elem.append(atom.element.name.upper())
                t_res_name.append(res.name.upper())
                t_atom_name.append(atom.name.strip().upper())

    if not b_coords or not t_coords:
        return {
            "interface_residue_count": 0,
            "interface_buried_contacts": 0,
            "interface_contacts_per_res": 0.0,
            "interface_hbond_count": 0,
            "interface_saltbridge_count": 0,
            "interface_hydrophobic_contacts": 0,
            "interface_soft_clashes": 0,
            "interface_mean_plddt": None,
            "aux_packing_score": 0.0,
        }

    b_xyz = np.asarray(b_coords, dtype=np.float64)
    t_xyz = np.asarray(t_coords, dtype=np.float64)
    b_res_arr = np.asarray(b_res_idx, dtype=np.int64)
    b_polar = np.asarray([e in {"N", "O"} for e in b_elem], dtype=bool)
    t_polar = np.asarray([e in {"N", "O"} for e in t_elem], dtype=bool)
    b_carbon = np.asarray([e == "C" for e in b_elem], dtype=bool)
    t_carbon = np.asarray([e == "C" for e in t_elem], dtype=bool)
    b_pos_chg = np.asarray([r in _POSITIVE_RES and a in _POSITIVE_ATOMS for r, a in zip(b_res_name, b_atom_name)], dtype=bool)
    b_neg_chg = np.asarray([r in _NEGATIVE_RES and a in _NEGATIVE_ATOMS for r, a in zip(b_res_name, b_atom_name)], dtype=bool)
    t_pos_chg = np.asarray([r in _POSITIVE_RES and a in _POSITIVE_ATOMS for r, a in zip(t_res_name, t_atom_name)], dtype=bool)
    t_neg_chg = np.asarray([r in _NEGATIVE_RES and a in _NEGATIVE_ATOMS for r, a in zip(t_res_name, t_atom_name)], dtype=bool)

    contact_res_set = set()
    buried = 0
    hbonds = 0
    saltbridges = 0
    hydrophobic = 0
    soft_clashes = 0

    for start in range(0, len(b_xyz), 128):
        end = min(len(b_xyz), start + 128)
        d = np.linalg.norm(b_xyz[start:end, None, :] - t_xyz[None, :, :], axis=-1)
        iface = (d <= 5.0).any(axis=1)
        for r_idx in np.unique(b_res_arr[start:end][iface]):
            contact_res_set.add(int(r_idx))
        buried += int(((d >= 2.4) & (d <= 4.5)).sum())
        soft_clashes += int(((d >= 1.5) & (d < 2.2)).sum())
        hb_mask = b_polar[start:end, None] & t_polar[None, :]
        hbonds += int((hb_mask & (d >= 2.4) & (d <= 3.5)).sum())
        sb_mask = (b_pos_chg[start:end, None] & t_neg_chg[None, :]) | (b_neg_chg[start:end, None] & t_pos_chg[None, :])
        saltbridges += int((sb_mask & (d <= 4.0)).sum())
        hc_mask = b_carbon[start:end, None] & t_carbon[None, :]
        hydrophobic += int((hc_mask & (d <= 4.5)).sum())

    n_iface_res = len(contact_res_set)
    contacts_per_res = buried / max(1, n_iface_res)

    iface_plddt = None
    if plddt is not None and contact_res_set:
        vals = [
            float(plddt[binder_token_list[r_i]])
            for r_i in sorted(contact_res_set)
            if binder_token_list[r_i] is not None and binder_token_list[r_i] < len(plddt)
        ]
        if vals:
            iface_plddt = float(np.mean(vals))

    plddt_term = (iface_plddt / 100.0) if iface_plddt is not None else 0.70
    score = (
        0.35 * min(1.0, contacts_per_res / 10.0)
        + 0.30 * min(1.0, (hbonds + 1.5 * saltbridges) / 10.0)
        + 0.20 * min(1.0, hydrophobic / 40.0)
        + 0.15 * plddt_term
        - min(0.30, 0.03 * soft_clashes)
    )
    score = float(max(0.0, min(1.0, score)))
    return {
        "interface_residue_count": int(n_iface_res),
        "interface_buried_contacts": int(buried),
        "interface_contacts_per_res": round(float(contacts_per_res), 3),
        "interface_hbond_count": int(hbonds),
        "interface_saltbridge_count": int(saltbridges),
        "interface_hydrophobic_contacts": int(hydrophobic),
        "interface_soft_clashes": int(soft_clashes),
        "interface_mean_plddt": round(iface_plddt, 2) if iface_plddt is not None else None,
        "aux_packing_score": round(score, 4),
    }
