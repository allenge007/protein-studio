"""Helpers for RFD4-Proteina target fragment preparation, conditioning, and CIF import."""
from pathlib import Path
import re

import gemmi
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

# Verified offline against h-NbBCII10.pdb (127 aa, Chothia/HLT CDR labels H1=26-35, H2=55-60, H3=102-117).
H_NBBCII10_DEFAULTS = {
    "framework_name": "h-NbBCII10.pdb",
    "framework_chain": "H",
    "total_residues": 127,
    "framework_segments": [[1, 25], [36, 54], [61, 101], [118, 127]],
    "cdr_order": ["H1", "H2", "H3"],
    "expected_framework_seq": (
        "QVQLVESGGGLVQPGGSLRLSCAAS"
        "SLGWFRQAPGQGLEAVAAI"
        "TYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAA"
        "WGQGTLVTVS"
    ),
}

_ALLOWED_CHAIN_IDS = [
    ch for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
]


def load_rfd4_generator_defaults(manifest_defaults: dict, project: Path | None = None) -> dict:
    """Merge manifest generator config with repo defaults for pre-Phase-B live runs."""
    repo_file = (project or REPO_ROOT) / "configs/generators.yaml"
    repo_cfg = {}
    if repo_file.is_file():
        repo_cfg = (yaml.safe_load(repo_file.read_text()) or {}).get("rfd4_proteina") or {}
    merged = {**repo_cfg, **((manifest_defaults or {}).get("rfd4_proteina") or {})}
    return merged


def split_target_fragments(
    source_pdb: Path,
    out_pdb: Path,
    exclude_chains: set[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Split each protein chain at sequence/peptide discontinuities into RFD4 chains."""
    excluded = set(exclude_chains or set())
    allowed = iter([ch for ch in _ALLOWED_CHAIN_IDS if ch not in excluded])

    structure = gemmi.read_structure(str(source_pdb))
    model = structure[0]
    out = gemmi.Structure()
    out_model = out.add_model(gemmi.Model(1))

    fragments = []
    target_map = []
    cur_chain = None
    cur_frag = None
    prev_res = None
    prev_src_chain = None

    for chain in model:
        for res in chain:
            if res.het_flag != "A" or res.find_atom("CA", "*") is None:
                continue
            new_frag = False
            if cur_chain is None or chain.name != prev_src_chain or res.seqid.num != prev_res.seqid.num + 1:
                new_frag = True
            else:
                c_prev = prev_res.find_atom("C", "*")
                n_cur = res.find_atom("N", "*")
                if c_prev is not None and n_cur is not None and c_prev.pos.dist(n_cur.pos) > 2.2:
                    new_frag = True
            if new_frag:
                cid = next(allowed, None)
                if cid is None:
                    raise ValueError("Target exceeded maximum single-character chain IDs after fragment splitting")
                cur_chain = out_model.add_chain(gemmi.Chain(cid))
                cur_frag = {"rfd4_chain": cid, "source_chain": chain.name, "length": 0}
                fragments.append(cur_frag)
            seq_idx = cur_frag["length"] + 1
            res_copy = res.clone()
            res_copy.seqid = gemmi.SeqId(seq_idx, " ")
            cur_chain.add_residue(res_copy)
            cur_frag["length"] = seq_idx
            target_map.append({
                "rfd4_chain": cur_frag["rfd4_chain"],
                "rfd4_res_id": seq_idx,
                "source_chain": chain.name,
                "source_res_id": int(res.seqid.num),
                "res_name": res.name,
            })
            prev_res = res
            prev_src_chain = chain.name

    if not fragments:
        raise ValueError(f"Prepared target contains no polymer CA residues: {source_pdb}")
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out.write_pdb(str(out_pdb))
    return fragments, target_map


def map_hotspots_to_rfd4(hotspots: list[str], target_map: list[dict]) -> list[str]:
    """Translate chain+residue hotspot identifiers into 1-based RFD4 fragment selectors."""
    lookup = {(row["source_chain"], int(row["source_res_id"])): f"{row['rfd4_chain']}/{row['rfd4_res_id']}"
              for row in target_map}
    mapped = []
    missing = []
    for item in hotspots or []:
        match = re.match(r"^([A-Za-z]+)(-?\d+)$", str(item).strip())
        if not match:
            missing.append(str(item))
            continue
        key = (match[1], int(match[2]))
        if key not in lookup:
            missing.append(str(item))
            continue
        selector = lookup[key]
        if selector not in mapped:
            mapped.append(selector)
    if hotspots and not mapped:
        raise ValueError(f"None of the declared hotspots {hotspots!r} mapped onto RFD4 target fragments")
    if missing:
        raise ValueError(f"Declared hotspots missing from RFD4 target map: {missing!r}")
    return mapped


def resolve_vhh_framework_metadata(framework_pdb: str) -> dict:
    """Resolve framework segment bounds and expected AA sequence from PDB or pinned defaults."""
    path = Path(framework_pdb)
    if path.is_file():
        st = gemmi.read_structure(str(path))
        cdr_seq_idxs = {"H1": [], "H2": [], "H3": []}
        for line in path.read_text().splitlines():
            m = re.search(r"PDBinfo-LABEL:\s*(\d+)\s+(H[123])\b", line)
            if m:
                cdr_seq_idxs[m[2]].append(int(m[1]))
        h_chain = next((c for c in st[0] if c.name == "H"), None)
        if h_chain is None:
            raise ValueError(f"VHH framework PDB missing chain H: {framework_pdb}")
        ca_res = [r for r in h_chain if r.het_flag == "A" and r.find_atom("CA", "*") is not None]
        if not all(cdr_seq_idxs[k] for k in ("H1", "H2", "H3")):
            raise ValueError(f"VHH framework PDB missing H1/H2/H3 PDBinfo-LABEL annotations: {framework_pdb}")
        h1_lo, h1_hi = min(cdr_seq_idxs["H1"]), max(cdr_seq_idxs["H1"])
        h2_lo, h2_hi = min(cdr_seq_idxs["H2"]), max(cdr_seq_idxs["H2"])
        h3_lo, h3_hi = min(cdr_seq_idxs["H3"]), max(cdr_seq_idxs["H3"])
        n_res = len(ca_res)
        fw_segments = [[1, h1_lo - 1], [h1_hi + 1, h2_lo - 1], [h2_hi + 1, h3_lo - 1], [h3_hi + 1, n_res]]
        fw_positions = {pos for a, b in fw_segments for pos in range(a, b + 1)}
        fw_seq = "".join(
            gemmi.find_tabulated_residue(res.name).one_letter_code
            for res in ca_res
            if int(res.seqid.num) in fw_positions
        )
        return {
            "framework_name": path.name,
            "framework_chain": "H",
            "total_residues": n_res,
            "framework_segments": fw_segments,
            "cdr_order": ["H1", "H2", "H3"],
            "expected_framework_seq": fw_seq,
        }
    if path.name == H_NBBCII10_DEFAULTS["framework_name"]:
        return dict(H_NBBCII10_DEFAULTS)
    raise ValueError(f"Unrecognized non-local VHH framework PDB: {framework_pdb}")


def parse_vhh_design_loops(design_loops: list[str]) -> dict[str, tuple[int, int]]:
    """Parse ['H1:7', 'H2:6', 'H3:12'] (or 'lo-hi') into validated loop length bounds."""
    parsed = {}
    for entry in design_loops:
        m = re.match(r"^(H[123]):(\d+)(?:-(\d+))?$", str(entry).strip())
        if not m:
            raise ValueError(f"Invalid VHH design loop specification {entry!r}; expected 'H1:N' or 'H3:A-B'")
        lo = int(m[2])
        hi = int(m[3]) if m[3] is not None else lo
        if lo < 1 or hi < lo:
            raise ValueError(f"Invalid VHH design loop bounds in {entry!r}")
        parsed[m[1]] = (lo, hi)
    if set(parsed) != {"H1", "H2", "H3"}:
        raise ValueError(f"VHH design loops must specify H1, H2, and H3; got {design_loops!r}")
    return parsed


def build_vhh_contig_and_layout(fragments: list[dict], loops: list[str], fw_meta: dict) -> tuple[str, dict]:
    """Construct comma-delimited RFD4 contig and fixed-framework metadata for a VHH run."""
    parsed_loops = parse_vhh_design_loops(loops)
    target_prefix = ",/0,".join(f"{f['rfd4_chain']}1-{f['length']}" for f in fragments)
    segs = fw_meta["framework_segments"]
    ch = fw_meta["framework_chain"]

    vhh_tokens = [f"{ch}{segs[0][0]}-{segs[0][1]}"]
    fixed_lens = []
    for idx, cdr in enumerate(("H1", "H2", "H3")):
        lo, hi = parsed_loops[cdr]
        vhh_tokens.append(f"{cdr}:{lo}-{hi}")
        vhh_tokens.append(f"{ch}{segs[idx + 1][0]}-{segs[idx + 1][1]}")
        fixed_lens.append(lo if lo == hi else None)

    contig = f"{target_prefix},/0," + ",".join(vhh_tokens)

    # Precompute 1-based output framework/design positions when CDR lengths are fixed.
    design_positions = None
    framework_positions = None
    if all(x is not None for x in fixed_lens):
        cursor = 1
        fw_pos, cdr_pos = [], []
        for idx, cdr in enumerate(("H1", "H2", "H3")):
            fr_len = segs[idx][1] - segs[idx][0] + 1
            fw_pos.extend(range(cursor, cursor + fr_len))
            cursor += fr_len
            cdr_len = fixed_lens[idx]
            cdr_pos.extend(range(cursor, cursor + cdr_len))
            cursor += cdr_len
        fr4_len = segs[3][1] - segs[3][0] + 1
        fw_pos.extend(range(cursor, cursor + fr4_len))
        framework_positions = fw_pos
        design_positions = cdr_pos

    return contig, {
        "framework_chain": ch,
        "framework_segments": segs,
        "design_loops": list(loops),
        "cdr_lengths": {cdr: (parsed_loops[cdr][0] if parsed_loops[cdr][0] == parsed_loops[cdr][1] else list(parsed_loops[cdr]))
                        for cdr in ("H1", "H2", "H3")},
        "fixed_framework_count": sum(b - a + 1 for a, b in segs),
        "expected_framework_seq": fw_meta["expected_framework_seq"],
        "framework_positions": framework_positions,
        "design_positions": design_positions,
    }


def extract_cif_sequence_masks(cif_path: Path, binder_chain: str) -> tuple[list[int], list[int]] | None:
    """Read RFD4 condition_sequence_1_residue column on binder_chain to find CDR vs fixed residues."""
    doc = gemmi.cif.read(str(cif_path))
    block = doc.sole_block()
    cat = block.get_mmcif_category("_atom_site.")
    cond_seq = cat.get("condition_sequence_1_residue")
    if not cond_seq:
        return None
    asym = cat.get("label_asym_id") or cat.get("auth_asym_id")
    atom = cat.get("label_atom_id") or cat.get("auth_atom_id")
    pos = 0
    design_pos, fixed_pos = [], []
    for ch, at, cond in zip(asym, atom, cond_seq):
        if ch != binder_chain or at != "CA":
            continue
        pos += 1
        if str(cond) == "<M>":
            design_pos.append(pos)
        else:
            fixed_pos.append(pos)
    if not design_pos and not fixed_pos:
        return None
    return design_pos, fixed_pos


def validate_partial_fraction(fraction: float, nsteps: int = 60) -> float:
    """Validate partial_trajectory_fraction_steps so at least 1 denoising step runs."""
    val = float(fraction)
    if not (0.02 <= val <= 1.0):
        raise ValueError(f"partial_trajectory_fraction_steps must be in [0.02, 1.0], got {fraction!r}")
    if round(val * nsteps) < 1:
        raise ValueError(
            f"partial_trajectory_fraction_steps={val} with nsteps={nsteps} rounds to zero denoising steps"
        )
    return val


def resolve_vhh_cdr_positions(sequence: str, project: Path | None = None) -> set[int]:
    """Resolve 1-based VHH CDR residue positions via ANARCII (local or configured) with motif fallback."""
    seq = sequence.strip().upper()
    n = len(seq)
    if not seq:
        return set()

    def _spans_to_set(record: dict) -> set[int]:
        spans = record.get("official_cdr_spans") or record.get("spans") or ()
        out: set[int] = set()
        if isinstance(spans, dict):
            vals = spans.values()
        else:
            vals = spans
        for item in vals:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                out.update(range(max(1, int(item[0])), min(n, int(item[1])) + 1))
        return out

    from src.science.scoring.anarcii_cdr_bridge import bridge

    rec = bridge({"parent": seq}, seq_type="antibody")["records"].get("parent", {})
    if rec.get("status") == "ANNOTATED":
        found = _spans_to_set(rec)
        if found:
            return found

    # Try isolated anarcii_python from configs/local/tools.yaml if configured
    proj = project or REPO_ROOT
    tools_cfg = proj / "configs/local/tools.yaml"
    if tools_cfg.is_file():
        import json as _json
        import os as _os
        import subprocess as _sub
        import tempfile as _tmp

        cfg = yaml.safe_load(tools_cfg.read_text()) or {}
        interp = cfg.get("anarcii_python")
        if interp and Path(interp).is_file():
            with _tmp.TemporaryDirectory() as td:
                td_p = Path(td)
                in_p = td_p / "in.json"
                out_p = td_p / "out.json"
                in_p.write_text(_json.dumps({"parent": seq}))
                env = {**_os.environ, "PYTHONPATH": str(proj)}
                proc = _sub.run(
                    [interp, "-m", "src.scoring.anarcii_cdr_bridge", "--input", str(in_p), "--output", str(out_p), "--seq-type", "antibody"],
                    cwd=proj,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if proc.returncode == 0 and out_p.is_file():
                    rep = _json.loads(out_p.read_text())
                    rec2 = (rep.get("records") or {}).get("parent") or {}
                    if rec2.get("status") == "ANNOTATED":
                        found2 = _spans_to_set(rec2)
                        if found2:
                            return found2

    # Conservative offline IMGT-like motif heuristic for VHH when ANARCII runtime is absent
    cdr: set[int] = set(range(26, min(36, n + 1))) | set(range(50, min(61, n + 1)))
    m_fr4 = re.search(r"WG.[GR]", seq[max(0, n - 20):])
    if m_fr4:
        h3_end = max(0, n - 20) + m_fr4.start()
        h3_start = max(94, h3_end - 22)
        m_cys = re.search(r"C[A-Z]{1,4}$", seq[:h3_start + 5])
        if m_cys:
            h3_start = m_cys.start() + 3
        if h3_start <= h3_end:
            cdr.update(range(h3_start, h3_end + 1))
    else:
        cdr.update(range(96, max(96, n - 10)))
    return cdr


def prepare_rfd4_partial_complex(
    parent_cif: Path,
    out_pdb: Path,
    *,
    binder_chain: str | None = None,
    molecule_type: str = "VHH",
    framework_positions: list[int] | None = None,
    diffuse_whole_vhh: bool = False,
    target_chains: list[str] | None = None,
) -> dict:
    """Prepare a target+binder complex PDB and RFD4 partial-diffusion conditioning metadata.

    Target chains are split into contiguous peptide fragments and locked in both structure
    and sequence. For VHH, framework residues (via ``framework_positions`` or ANARCII
    CDR annotation) are locked while CDR loops remain free to partially diffuse and redesign.
    """
    structure = gemmi.read_structure(str(parent_cif))
    model = structure[0]
    chains_res: list[tuple[str, list[gemmi.Residue]]] = []
    for chain in model:
        res = [r for r in chain if r.het_flag == "A" and r.find_atom("CA", "*") is not None]
        if res:
            chains_res.append((chain.name, res))
    if len(chains_res) < 2:
        raise ValueError(f"Partial diffusion complex requires target + binder chains: {parent_cif}")

    chosen_binder = binder_chain
    if chosen_binder is None:
        if target_chains:
            non_t = [name for name, _ in chains_res if name not in set(target_chains)]
            if len(non_t) != 1:
                raise ValueError(f"Expected 1 binder chain outside target_chains={target_chains}, got {non_t}")
            chosen_binder = non_t[0]
        else:
            chosen_binder = chains_res[-1][0]

    binder_entry = next(((n, rs) for n, rs in chains_res if n == chosen_binder), None)
    if binder_entry is None:
        raise ValueError(f"Binder chain {chosen_binder!r} not found in {parent_cif}")
    binder_residues = binder_entry[1]
    binder_seq = "".join(gemmi.find_tabulated_residue(r.name).one_letter_code or "X" for r in binder_residues)

    # Extract target-only chains into a clean structure before calling split_target_fragments
    # so the binder chain is never mixed into target fragments.
    out_binder_chain = "H" if molecule_type == "VHH" else "Z"
    target_only_st = gemmi.Structure()
    t_model = target_only_st.add_model(gemmi.Model(1))
    allowed_t_names = {str(c) for c in target_chains} if target_chains else None
    for chain in model:
        if chain.name == chosen_binder:
            continue
        if allowed_t_names is not None and chain.name not in allowed_t_names:
            continue
        t_model.add_chain(chain.clone())
    target_only_tmp = out_pdb.with_suffix(".target_only.pdb")
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    target_only_st.write_pdb(str(target_only_tmp))
    try:
        fragments, target_map = split_target_fragments(
            target_only_tmp,
            out_pdb,
            exclude_chains={out_binder_chain},
        )
    finally:
        target_only_tmp.unlink(missing_ok=True)

    if out_binder_chain in {f["rfd4_chain"] for f in fragments}:
        out_binder_chain = next(c for c in _ALLOWED_CHAIN_IDS if c not in {f["rfd4_chain"] for f in fragments})

    # Re-write PDB appending cleanly numbered binder chain.
    out_struct = gemmi.read_structure(str(out_pdb))
    out_model = out_struct[0]
    b_chain_obj = out_model.add_chain(gemmi.Chain(out_binder_chain))
    for idx1, res in enumerate(binder_residues, 1):
        rcopy = res.clone()
        rcopy.seqid = gemmi.SeqId(idx1, " ")
        b_chain_obj.add_residue(rcopy)
    out_struct.write_pdb(str(out_pdb))

    binder_len = len(binder_residues)
    target_prefix = ",/0,".join(f"{f['rfd4_chain']}1-{f['length']}" for f in fragments)
    contig = f"{target_prefix},/0,{out_binder_chain}1-{binder_len}"

    sel_target = [{"select": f"sel('{f['rfd4_chain']}/*/*/[N,CA,C,O]') and not has_nan_coord()"} for f in fragments]
    seq_target = ",".join(f["rfd4_chain"] for f in fragments)
    conditions: dict = {
        "C_CRDGRP": {"1": sel_target},
        "C_SEQ": {"true": [{"select": f"sel('{seq_target}')"}]},
    }

    vhh_design = None
    design_positions = list(range(1, binder_len + 1))
    fw_pos_list: list[int] = []
    if molecule_type == "VHH":
        if framework_positions is not None:
            fw_pos_list = sorted({int(p) for p in framework_positions if 1 <= int(p) <= binder_len})
        else:
            cdr_idxs = resolve_vhh_cdr_positions(binder_seq)
            fw_pos_list = [i for i in range(1, binder_len + 1) if i not in cdr_idxs]

        design_positions = [i for i in range(1, binder_len + 1) if i not in set(fw_pos_list)]
        fw_ranges = []
        for p in fw_pos_list:
            if fw_ranges and fw_ranges[-1][1] + 1 == p:
                fw_ranges[-1][1] = p
            else:
                fw_ranges.append([p, p])
        res_id_expr = ",".join(f"{a}-{b}" if a != b else str(a) for a, b in fw_ranges)
        if not diffuse_whole_vhh and res_id_expr:
            conditions["C_CRDGRP"]["2"] = [
                {"select": f"sel('{out_binder_chain}/*/[{res_id_expr}]/[N,CA,C,O]') and not has_nan_coord()"}
            ]
            conditions["C_SEQ"]["true"] = [
                {"select": f"sel('{seq_target}')"},
                {"select": f"sel('{out_binder_chain}/*/[{res_id_expr}]')"},
            ]
        vhh_design = {
            "framework_chain": out_binder_chain,
            "framework_positions": fw_pos_list,
            "design_positions": design_positions,
            "expected_framework_seq": "".join(binder_seq[i - 1] for i in fw_pos_list),
            "partial_mode": True,
        }

    return {
        "rfd4_target_map": target_map,
        "rfd4_fragments": fragments,
        "binder_chain": out_binder_chain,
        "binder_length": binder_len,
        "parent_sequence": binder_seq,
        "rfd4_contig": contig,
        "rfd4_conditions": conditions,
        "framework_positions": fw_pos_list,
        "design_positions": design_positions,
        "vhh_design": vhh_design,
    }
