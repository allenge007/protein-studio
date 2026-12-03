"""Helpers for PacesaLab/BindCraft2 target preparation, campaign config, and VHH parsing."""
from __future__ import annotations

from pathlib import Path
import re

import gemmi
import yaml

from .target_crop import crop_target_around_hotspots

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MAX_TARGET_RESIDUES = 300


def _aa1(residue: gemmi.Residue) -> str:
    return gemmi.find_tabulated_residue(residue.name).one_letter_code or "X"


def _is_standard_aa(residue: gemmi.Residue) -> bool:
    return residue.het_flag == "A" and residue.find_atom("CA", "*") is not None


def _parse_hotspot_token(item) -> tuple[str, int, str]:
    if isinstance(item, (tuple, list)) and len(item) == 2:
        return str(item[0]).strip(), int(item[1]), ""
    text = str(item).strip()
    m = re.fullmatch(r"([A-Za-z0-9]+?)(-?\d+)([A-Za-z]?)", text)
    if not m:
        raise ValueError(f"Unsupported hotspot token format for BindCraft2: {item!r}")
    return m.group(1), int(m.group(2)), m.group(3)


def load_bindcraft2_generator_defaults(manifest_defaults: dict, project: Path | None = None) -> dict:
    """Merge manifest generator config with live repo defaults for BindCraft2."""
    repo_file = (project or REPO_ROOT) / "configs/generators.yaml"
    repo_cfg = {}
    if repo_file.is_file():
        repo_cfg = (yaml.safe_load(repo_file.read_text()) or {}).get("bindcraft2") or {}
    frozen_cfg = (manifest_defaults or {}).get("bindcraft2") or {}
    return {**frozen_cfg, **repo_cfg}


def prepare_bindcraft2_target(
    source_pdb: Path,
    hotspots: list[str] | tuple[str, ...] | None,
    out_pdb: Path,
    *,
    max_residues: int = DEFAULT_MAX_TARGET_RESIDUES,
) -> dict:
    """Crop a prepared target around hotspots and emit BindCraft2 chain/hotspot strings."""
    crop_info = crop_target_around_hotspots(
        Path(source_pdb),
        hotspots,
        Path(out_pdb),
        max_residues=int(max_residues),
    )
    st = gemmi.read_structure(str(out_pdb))
    if not st or not st[0]:
        raise ValueError(f"Prepared BindCraft2 target is empty: {out_pdb}")

    chains: list[str] = []
    target_map: list[dict] = []
    available: set[tuple[str, int]] = set()
    for chain in st[0]:
        res_list = [r for r in chain if _is_standard_aa(r)]
        if not res_list:
            continue
        chains.append(chain.name)
        for pos, res in enumerate(res_list, 1):
            num = int(res.seqid.num)
            available.add((chain.name, num))
            target_map.append({
                "chain": chain.name,
                "resnum": num,
                "chain_pos": pos,
                "source_chain": chain.name,
                "source_resnum": num,
                "aa": _aa1(res),
            })

    if not target_map:
        raise ValueError(f"Prepared BindCraft2 target contains no polymer CA residues: {out_pdb}")

    formatted_hotspots: list[str] = []
    for item in hotspots or []:
        ch, num, _ = _parse_hotspot_token(item)
        if (ch, num) not in available:
            raise ValueError(f"Hotspot {ch}{num} missing from BindCraft2 cropped target {out_pdb}")
        token = f"{ch}{num}"
        if token not in formatted_hotspots:
            formatted_hotspots.append(token)

    return {
        "target_pdb": str(out_pdb),
        "chains": ",".join(chains),
        "chain_list": chains,
        "hotspots": ",".join(formatted_hotspots) if formatted_hotspots else None,
        "target_map": target_map,
        "crop_info": crop_info,
    }


def build_bindcraft2_campaign_config(
    *,
    target_pdb: str,
    chains: str,
    hotspots: str | None,
    molecule_type: str,
    count: int,
    seed: int,
    cfg: dict | None = None,
    binder_length: int | None = None,
    project_folder: str = "bindcraft_out",
) -> dict:
    """Build a bounded BindCraft2 design configuration dict for VHH or minibinder tracks."""
    opts = dict(cfg or {})
    n_designs = max(1, int(count))
    min_traj = int(opts.get("min_trajectories", 6))
    max_traj_cap = int(opts.get("max_trajectories", 10))
    max_trajectories = max(min_traj, min(max_traj_cap, n_designs * 2 + 2))

    target_entry = {
        "name": "target",
        "target_path": target_pdb,
        "chains": chains,
    }
    if hotspots:
        target_entry["hotspots"] = hotspots

    is_vhh = str(molecule_type).upper() == "VHH"
    config = {
        "targets": [target_entry],
        "modality": "VHH" if is_vhh else "binder",
        "number_of_final_designs": n_designs,
        "max_trajectories": max_trajectories,
        "sequence_candidates": int(opts.get("sequence_candidates", 8)),
        "kept_sequences": int(opts.get("kept_sequences", 2)),
        "enough_passing_sequences": int(opts.get("enough_passing_sequences", 2)),
        "campaign_seed": int(seed),
        "use_remat": bool(opts.get("use_remat", True)),
        "subbatch_size": opts.get("subbatch_size", "auto"),
        "autotune": bool(opts.get("autotune", True)),
        "use_cueq": bool(opts.get("use_cueq", False)),
        "relax_accepted_designs": bool(opts.get("relax_accepted_designs", False)),
        "save_design_trajectory": bool(opts.get("save_design_trajectory", True)),
        "save_failed_refolds": bool(opts.get("save_failed_refolds", True)),
        "save_failed_trajectories": bool(opts.get("save_failed_trajectories", True)),
        "save_binder_monomers": bool(opts.get("save_binder_monomers", False)),
        "min_iptm_final": float(opts.get("min_iptm_final", 0.50)),
        "resume": False,
        "project_folder": project_folder,
    }
    if not is_vhh:
        length = int(binder_length or opts.get("binder_length", 70))
        config["binder_lengths"] = [length, length]
    return config


def identify_vhh_cdr_and_framework(binder_seq: str) -> tuple[list[int], dict[str, str]]:
    """Separate variable CDR loops from conserved VHH framework positions (1-based)."""
    seq = str(binder_seq or "").strip().upper()
    n = len(seq)
    if n < 95:
        raise ValueError(f"BindCraft2 VHH sequence too short to map framework ({n} aa)")

    # BindCraft2 scaffolds/VHH.cif keeps FR1 (1..25), FR2 (36..49, allowing mutable A37*/A45*/A47*), FR3 (~60..96), FR4 (last 11 aa).
    fr2_match = re.search(r"W[A-Z]RQAPGKG[A-Z]E[A-Z]V[A-Z]", seq[28:58])
    fr2_start = (28 + fr2_match.start()) if fr2_match else 35
    fr2_end = (28 + fr2_match.end()) if fr2_match else 49

    fr3_match = re.search(r"YADSVKGRFTIS[A-Z]{2}NSKNTLYLQMNSLRAEDTAVY[A-Z]C", seq[fr2_end + 3:])
    if fr3_match:
        fr3_start = fr2_end + 3 + fr3_match.start()
        fr3_end = fr2_end + 3 + fr3_match.end()
    else:
        cys_match = re.search(r"EDTAVYYC", seq[fr2_end + 20:])
        if not cys_match:
            raise ValueError(f"Could not locate conserved FR3 motif in BindCraft2 VHH sequence: {seq!r}")
        fr3_end = fr2_end + 20 + cys_match.end()
        fr3_start = max(fr2_end + 8, fr3_end - 37)

    fr4_match = re.search(r"WGQGT[A-Z]VTVSS$", seq[fr3_end + 3:])
    if fr4_match:
        fr4_start = fr3_end + 3 + fr4_match.start()
    else:
        wgqg = seq.rfind("WGQG", fr3_end + 3)
        if wgqg < 0 or n - wgqg < 8:
            raise ValueError(f"Could not locate conserved FR4 WGQG motif in BindCraft2 VHH sequence: {seq!r}")
        fr4_start = wgqg

    fixed_idxs = set()
    fixed_idxs.update(range(1, 26))                        # FR1 (1..25)
    fixed_idxs.update(range(fr2_start + 1, fr2_end + 1))   # FR2 (36..49)
    fixed_idxs.update(range(fr3_start + 1, fr3_end + 1))   # FR3 (~60..96)
    fixed_idxs.update(range(fr4_start + 1, n + 1))         # FR4 (last ~11 aa)

    design_positions = [i for i in range(1, n + 1) if i not in fixed_idxs]
    fixed_framework = {str(i): seq[i - 1] for i in sorted(fixed_idxs)}
    if len(design_positions) < 15 or len(fixed_framework) < 60:
        raise ValueError(
            f"Unexpected BindCraft2 VHH partition: design={len(design_positions)}, framework={len(fixed_framework)}"
        )
    return design_positions, fixed_framework
