"""Deterministic CPU 1-2 point interface scan and minibinder terminal-trim generator."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gemmi
import pyarrow.parquet as pq

from src.core.tables import records_table
from src.science.generators.artifacts import _build_candidate_row, resolve_length_contract
from src.core.config import effective_profile_config, target_binder_length_range
from src.core.utils import atomic_json

AA20 = set("ACDEFGHIKLMNPQRSTVWY")

# Deterministic conservative + interface-tuning substitutions, never introducing Cys ('C').
SUBSTITUTIONS: dict[str, tuple[str, ...]] = {
    "A": ("S", "T", "V", "E"),
    "C": ("S", "A", "V"),
    "D": ("E", "N", "S", "Q"),
    "E": ("D", "Q", "K", "S"),
    "F": ("Y", "W", "L", "I"),
    "G": ("A", "S", "D", "N"),
    "H": ("Y", "N", "Q", "R"),
    "I": ("L", "V", "M", "F"),
    "K": ("R", "Q", "E", "N"),
    "L": ("I", "V", "M", "F"),
    "M": ("L", "I", "V", "Q"),
    "N": ("D", "S", "Q", "T"),
    "P": ("A", "S", "T", "E"),
    "Q": ("E", "K", "N", "R"),
    "R": ("K", "Q", "E", "H"),
    "S": ("T", "N", "A", "D"),
    "T": ("S", "N", "V", "A"),
    "V": ("I", "L", "A", "T"),
    "W": ("Y", "F", "L", "H"),
    "Y": ("F", "W", "H", "S"),
}


def _evenly_spaced(positions: list[int], max_positions: int) -> list[int]:
    if len(positions) <= max_positions:
        return list(positions)
    step = (len(positions) - 1) / max(1, max_positions - 1)
    idxs = sorted({round(i * step) for i in range(max_positions)})
    return [positions[i] for i in idxs][:max_positions]


def _infer_binder_and_target_chains(
    structure: gemmi.Structure,
    input_chains: list[dict[str, Any]] | None,
    parent_sequence: str,
    recorded_binder_chain: str | None,
) -> tuple[list[gemmi.Residue], list[gemmi.Residue]]:
    model = structure[0]
    chains_with_res: list[tuple[str, list[gemmi.Residue]]] = []
    for chain in model:
        res = [r for r in chain if r.het_flag == "A" and any(a.name != "H" for a in r)]
        if res:
            chains_with_res.append((chain.name, res))
    if not chains_with_res:
        return [], []

    binder_ids: set[str] = set()
    target_ids: set[str] = set()
    if isinstance(input_chains, list) and input_chains:
        for item in input_chains:
            cid = item.get("id")
            if not cid:
                continue
            if item.get("role") == "binder":
                binder_ids.add(str(cid))
            elif item.get("role") == "target":
                target_ids.add(str(cid))

    if not binder_ids:
        if recorded_binder_chain and any(name == recorded_binder_chain for name, _ in chains_with_res):
            binder_ids.add(recorded_binder_chain)
        else:
            # Prefer a chain matching parent_sequence length, else chain B, else last chain.
            by_len = [name for name, res in chains_with_res if len(res) == len(parent_sequence)]
            if by_len:
                binder_ids.add(by_len[-1])
            elif any(name == "B" for name, _ in chains_with_res):
                binder_ids.add("B")
            else:
                binder_ids.add(chains_with_res[-1][0])

    binder_res: list[gemmi.Residue] = []
    target_res: list[gemmi.Residue] = []
    for name, res in chains_with_res:
        if name in binder_ids:
            if not binder_res:
                binder_res = res
        elif not target_ids or name in target_ids:
            target_res.extend(res)
    return binder_res, target_res


def select_polish_positions(
    run_path: Path,
    prediction_row: dict[str, Any] | None,
    backbone: dict[str, Any],
    parent_sequence: str,
    max_positions: int = 8,
) -> list[int]:
    """Select mutable design positions prioritizing peripheral/sub-optimal interface contacts."""
    fixed_fw = {int(k) for k in (backbone.get("fixed_framework") or {}).keys()}
    raw_design = backbone.get("design_positions") or list(range(1, len(parent_sequence) + 1))
    mutable = sorted({
        int(p)
        for p in raw_design
        if 1 <= int(p) <= len(parent_sequence) and int(p) not in fixed_fw and parent_sequence[int(p) - 1] != "C"
    })
    if not mutable:
        return []
    if not prediction_row:
        return _evenly_spaced(mutable, max_positions)

    spath = prediction_row.get("structure_path") or backbone.get("parent_prediction_path")
    if not spath:
        return _evenly_spaced(mutable, max_positions)
    struct_file = Path(spath) if Path(spath).is_absolute() else (run_path / spath)
    if not struct_file.is_file():
        return _evenly_spaced(mutable, max_positions)

    try:
        structure = gemmi.read_structure(str(struct_file))
        input_chains = prediction_row.get("input_chains") or backbone.get("parent_input_chains")
        if isinstance(input_chains, str):
            input_chains = json.loads(input_chains)
        binder_res, target_res = _infer_binder_and_target_chains(
            structure, input_chains, parent_sequence, backbone.get("binder_chain")
        )
        if len(binder_res) != len(parent_sequence) or not target_res:
            return _evenly_spaced(mutable, max_positions)

        ns = gemmi.NeighborSearch(structure[0], 11.0).populate()
        target_res_keys = {id(r) for r in target_res}
        # Map atom serial/pointer identity is awkward; track target chain IDs instead.
        binder_chain_names = set()
        for chain in structure[0]:
            res = [r for r in chain if r.het_flag == "A" and any(a.name != "H" for a in r)]
            if res and res[0] is binder_res[0]:
                binder_chain_names.add(chain.name)
                break
        if isinstance(input_chains, list) and input_chains:
            for item in input_chains:
                if item.get("role") == "binder" and item.get("id"):
                    binder_chain_names.add(str(item["id"]))
        target_chain_names = {
            c.name for c in structure[0] if c.name not in binder_chain_names
        }
        if isinstance(input_chains, list) and input_chains:
            t_explicit = {str(item["id"]) for item in input_chains if item.get("role") == "target" and item.get("id")}
            if t_explicit:
                target_chain_names = t_explicit

        peripheral: list[tuple[float, float, int]] = []
        near: list[tuple[float, int]] = []
        rest: list[int] = []
        for pos in mutable:
            res = binder_res[pos - 1]
            heavy = [a for a in res if not a.is_hydrogen()]
            if not heavy:
                rest.append(pos)
                continue
            mean_bf = sum(float(a.b_iso) for a in heavy) / len(heavy)
            min_dist = 999.0
            for atom in heavy:
                for mark in ns.find_atoms(atom.pos, "\0", radius=10.5):
                    cra = mark.to_cra(structure[0])
                    if cra.chain.name not in target_chain_names or cra.atom.is_hydrogen():
                        continue
                    if cra.residue.het_flag != "A":
                        continue
                    d = atom.pos.dist(cra.atom.pos)
                    if d < min_dist:
                        min_dist = d
            if 3.5 <= min_dist <= 7.5:
                peripheral.append((mean_bf, abs(min_dist - 4.5), pos))
            elif min_dist < 10.0:
                near.append((min_dist, pos))
            else:
                rest.append(pos)

        peripheral.sort()
        near.sort()
        ranked = [p for _, _, p in peripheral] + [p for _, p in near] + rest
        return ranked[:max_positions]
    except Exception:
        return _evenly_spaced(mutable, max_positions)


def generate_point_polish_variants(
    parent_sequence: str,
    mutable_positions: list[int],
    *,
    molecule_type: str,
    length_range: tuple[int, int] | list[int],
    fixed_framework: dict[str, str] | None = None,
    count: int = 20,
    allow_terminal_trim: bool = True,
    beneficial_mutations: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Generate deterministic 1-2 point mutations, beneficial stacks, and (for minibinders) terminal trims."""
    parent = parent_sequence.strip().upper()
    lo, hi = int(length_range[0]), int(length_range[1])
    fw_map = {int(k): v for k, v in (fixed_framework or {}).items()}
    is_vhh = molecule_type == "VHH"

    valid_positions = [
        int(p)
        for p in mutable_positions
        if 1 <= int(p) <= len(parent) and int(p) not in fw_map and parent[int(p) - 1] != "C"
    ]
    if not valid_positions:
        valid_positions = [
            i for i in range(1, len(parent) + 1) if i not in fw_map and parent[i - 1] != "C"
        ]

    variants: list[dict[str, Any]] = []
    seen_seqs: set[str] = {parent}

    def _valid_candidate(seq: str, trimmed: bool) -> bool:
        if seq in seen_seqs or not seq or not set(seq).issubset(AA20):
            return False
        if not (lo <= len(seq) <= hi):
            return False
        if is_vhh and (trimmed or len(seq) != len(parent)):
            return False
        if not trimmed and fw_map:
            if not all(p <= len(seq) and seq[p - 1] == aa for p, aa in fw_map.items()):
                return False
        return True

    # 1. Optional minibinder N/C-terminal trims (never applied to VHH)
    trim_variants: list[dict[str, Any]] = []
    if not is_vhh and allow_terminal_trim:
        trim_specs = [
            ("dN1", parent[1:], "dN1"),
            ("dC1", parent[:-1], "dC1"),
            ("dN2", parent[2:], "dN2"),
            ("dC2", parent[:-2], "dC2"),
        ]
        for label, seq, trim_tag in trim_specs:
            if _valid_candidate(seq, trimmed=True):
                trim_variants.append({
                    "sequence": seq,
                    "label": label,
                    "mutated_positions": [],
                    "terminal_trim": trim_tag,
                })

    # 1b. Beneficial mutation stacking for Round 2+ hill climbing
    combo_variants: list[dict[str, Any]] = []
    clean_muts: list[tuple[int, str]] = []
    seen_mut_pos: set[int] = set()
    for item in beneficial_mutations or []:
        if not isinstance(item, dict):
            continue
        pos = item.get("position")
        aa = str(item.get("aa") or "").strip().upper()
        if (
            isinstance(pos, int)
            and not isinstance(pos, bool)
            and 1 <= pos <= len(parent)
            and pos not in fw_map
            and pos not in seen_mut_pos
            and aa in AA20
            and aa != "C"
            and aa != parent[pos - 1]
        ):
            seen_mut_pos.add(pos)
            clean_muts.append((pos, aa))
    for p1, aa1 in clean_muts:
        chars = list(parent)
        chars[p1 - 1] = aa1
        combo_variants.append({
            "sequence": "".join(chars),
            "label": f"stack-{p1}{parent[p1 - 1]}{aa1}",
            "mutated_positions": [p1],
            "terminal_trim": None,
        })
    for idx_a in range(len(clean_muts)):
        for idx_b in range(idx_a + 1, len(clean_muts)):
            (p1, aa1), (p2, aa2) = clean_muts[idx_a], clean_muts[idx_b]
            chars = list(parent)
            chars[p1 - 1] = aa1
            chars[p2 - 1] = aa2
            combo_variants.append({
                "sequence": "".join(chars),
                "label": f"stack-{p1}{parent[p1 - 1]}{aa1}+{p2}{parent[p2 - 1]}{aa2}",
                "mutated_positions": sorted([p1, p2]),
                "terminal_trim": None,
            })
    top_triple = clean_muts[:4]
    for i in range(len(top_triple)):
        for j in range(i + 1, len(top_triple)):
            for k in range(j + 1, len(top_triple)):
                (p1, a1), (p2, a2), (p3, a3) = top_triple[i], top_triple[j], top_triple[k]
                chars = list(parent)
                chars[p1 - 1], chars[p2 - 1], chars[p3 - 1] = a1, a2, a3
                combo_variants.append({
                    "sequence": "".join(chars),
                    "label": f"stack-{p1}{parent[p1 - 1]}{a1}+{p2}{parent[p2 - 1]}{a2}+{p3}{parent[p3 - 1]}{a3}",
                    "mutated_positions": sorted([p1, p2, p3]),
                    "terminal_trim": None,
                })

    # 2. Double-point combinations from top peripheral position pairs
    double_variants: list[dict[str, Any]] = []
    pair_indices = [(0, 1), (0, 2), (1, 2)]
    for i, j in pair_indices:
        if i >= len(valid_positions) or j >= len(valid_positions):
            continue
        p1, p2 = valid_positions[i], valid_positions[j]
        if p1 == p2:
            continue
        aa1, aa2 = parent[p1 - 1], parent[p2 - 1]
        sub1 = next((s for s in SUBSTITUTIONS.get(aa1, ()) if s != aa1 and s != "C"), None)
        sub2 = next((s for s in SUBSTITUTIONS.get(aa2, ()) if s != aa2 and s != "C"), None)
        if not sub1 or not sub2:
            continue
        chars = list(parent)
        chars[p1 - 1] = sub1
        chars[p2 - 1] = sub2
        seq = "".join(chars)
        double_variants.append({
            "sequence": seq,
            "label": f"{p1}{aa1}{sub1}+{p2}{aa2}{sub2}",
            "mutated_positions": sorted([p1, p2]),
            "terminal_trim": None,
        })

    # 3. Round-robin single-point scans across ranked mutable positions
    single_variants: list[dict[str, Any]] = []
    max_depth = max((len(SUBSTITUTIONS.get(parent[p - 1], ())) for p in valid_positions), default=0)
    for depth in range(max_depth):
        for pos in valid_positions:
            orig = parent[pos - 1]
            subs = [s for s in SUBSTITUTIONS.get(orig, ()) if s != orig and s != "C"]
            if depth >= len(subs):
                continue
            new_aa = subs[depth]
            seq = parent[: pos - 1] + new_aa + parent[pos:]
            single_variants.append({
                "sequence": seq,
                "label": f"{pos}{orig}{new_aa}",
                "mutated_positions": [pos],
                "terminal_trim": None,
            })

    # Budget allocation: beneficial stacks (R2+), up to ~4 trims (minibinder), up to 3 double-point, remainder single-point, then backfill.
    combo_cap = min(len(combo_variants), max(6, (count * 2) // 3)) if combo_variants else 0
    trim_cap = min(len(trim_variants), max(1, count // 5)) if trim_variants and count >= 4 else 0
    dbl_cap = min(len(double_variants), max(1, count // 6)) if double_variants and count >= 5 else 0
    single_cap = max(0, count - combo_cap - trim_cap - dbl_cap)

    chosen: list[dict[str, Any]] = []

    def _add_from(pool: list[dict[str, Any]], cap: int) -> None:
        added = 0
        for item in pool:
            if len(chosen) >= count or added >= cap:
                break
            trimmed = bool(item["terminal_trim"])
            if _valid_candidate(item["sequence"], trimmed=trimmed):
                seen_seqs.add(item["sequence"])
                chosen.append(item)
                added += 1

    _add_from(combo_variants, combo_cap)
    _add_from(single_variants, single_cap)
    _add_from(double_variants, dbl_cap)
    _add_from(trim_variants, trim_cap)
    # Backfill if any pool had fewer valid unique items
    _add_from(combo_variants, count)
    _add_from(single_variants, count)
    _add_from(double_variants, count)
    _add_from(trim_variants, count)
    return chosen


def run_point_polish_task(run_path: Path, task_id: str) -> list[dict[str, Any]]:
    """Execute a CPU PointPolish S3 task and emit standard S3 artifacts."""
    task_dir = run_path / "2_subagent_tasks" / task_id
    task = json.loads((task_dir / "task_state.json").read_text())
    manifest = json.loads((run_path / "manifest.json").read_text())
    campaign = effective_profile_config(manifest)
    mol_type = manifest.get("molecule_type") or "minibinder"
    try:
        length_range = target_binder_length_range(campaign, manifest["target_id"])
    except Exception:
        length_range = (100, 150) if mol_type == "VHH" else (40, 100)

    input_art = next((p for p in (task.get("input_artifacts") or []) if str(p).endswith("backbones.json")), None)
    if not input_art:
        raise ValueError("PointPolish task is missing a backbones.json input artifact")
    bb_file = run_path / input_art
    backbones = json.loads(bb_file.read_text())
    if not backbones:
        raise ValueError("PointPolish backbones.json is empty")

    budget = task.get("budget") or {}
    count_per_bb = max(1, int(budget.get("count") or 20))
    polish_round = int(budget.get("point_polish_round") or 1)
    allow_trim = bool(budget.get("allow_terminal_trim", True))

    rows: list[dict[str, Any]] = []
    fasta_lines: list[str] = []
    for backbone in backbones:
        parent_seq = str(backbone.get("parent_sequence") or "").strip().upper()
        if not parent_seq:
            raise ValueError("PointPolish backbone record requires parent_sequence")
        pred_row = None
        if backbone.get("parent_prediction_path") or backbone.get("parent_input_chains"):
            pred_row = {
                "structure_path": backbone.get("parent_prediction_path"),
                "input_chains": backbone.get("parent_input_chains"),
            }
        positions = select_polish_positions(run_path, pred_row, backbone, parent_seq, max_positions=8)
        variants = generate_point_polish_variants(
            parent_seq,
            positions,
            molecule_type=mol_type,
            length_range=length_range,
            fixed_framework=backbone.get("fixed_framework") or {},
            count=count_per_bb,
            allow_terminal_trim=allow_trim,
            beneficial_mutations=backbone.get("beneficial_mutations"),
        )
        if not variants:
            raise ValueError("PointPolish generated 0 valid variants")

        contract = resolve_length_contract(run_path, backbone, manifest)
        base_bb = dict(backbone)
        base_bb.pop("optimization_contract", None)
        tag = f"pp-r{polish_round}"
        for idx, variant in enumerate(variants, 1):
            is_trim = bool(variant["terminal_trim"])
            bb_for_row = {**base_bb, "fixed_framework": {}} if is_trim else base_bb
            row_contract = {**contract, "declared": None} if is_trim else contract
            id_scope = f"{backbone['parent_backbone_id']}:{tag}:{idx}:{variant['label']}:{variant['sequence']}"
            display_id = f"{backbone['display_id']}-{tag}-{variant['label']}"
            row = _build_candidate_row(
                manifest,
                bb_file,
                run_path,
                bb_for_row,
                row_contract,
                sequence=variant["sequence"],
                design_method="PointPolish-v1",
                mpnn_score=None,
                mpnn_header=variant["label"],
                id_scope=id_scope,
                display_id=display_id,
            )
            row.update({
                "parent_candidate_id": backbone.get("parent_candidate_id"),
                "parent_run_uid": backbone.get("parent_run_uid"),
                "point_polish_contract": "point_polish_v1",
                "point_polish_round": polish_round,
                "optimization_positions": positions,
                "mutated_positions": variant["mutated_positions"],
                "terminal_trim": variant["terminal_trim"],
            })
            rows.append(row)
            fasta_lines.append(f">{row['candidate_id']} {display_id} {variant['label']}\n{variant['sequence']}\n")

    task_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(records_table(rows), task_dir / "part_metrics.parquet")
    atomic_json(task_dir / "candidates.json", rows)
    (task_dir / "sequences.fasta").write_text("".join(fasta_lines), encoding="utf-8")
    return rows
