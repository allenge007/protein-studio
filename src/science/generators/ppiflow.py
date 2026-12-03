"""Prepare inputs, VHH stripped frameworks, and Partial Flow specs for PPIFlow."""
from pathlib import Path
import re

import gemmi


def _aa1(residue) -> str:
    return gemmi.find_tabulated_residue(residue.name).one_letter_code


def _is_standard_aa(residue) -> bool:
    return residue.het_flag == "A" and residue.find_atom("CA", "*") is not None


def _ranges_str(chain_id: str, positions: list[int]) -> str:
    segs = []
    for pos in sorted(set(int(p) for p in positions)):
        if not segs or pos != segs[-1][1] + 1:
            segs.append([pos, pos])
        else:
            segs[-1][1] = pos
    parts = [f"{chain_id}{a}" if a == b else f"{chain_id}{a}-{b}" for a, b in segs]
    return ",".join(parts)


def _parse_hotspot_token(item) -> tuple[str, int]:
    if isinstance(item, (tuple, list)) and len(item) == 2:
        return str(item[0]).strip(), int(item[1])
    text = str(item).strip()
    m = re.fullmatch(r"([A-Za-z0-9])(-?\d+)", text)
    if not m:
        raise ValueError(f"Unsupported hotspot token format for PPIFlow: {item!r}")
    return m.group(1), int(m.group(2))


def strip_vhh_cdrs_for_ppiflow(framework_pdb: Path, out_pdb: Path, *, chain_id: str = "A") -> dict:
    """Strip H1/H2/H3 CDR residues from an HLT VHH framework PDB while preserving 3 gaps.

    PPIFlow's ``sample_antibody_nanobody.py`` identifies CDR insertion points solely from
    gaps between consecutive residue numbers in ``framework_pdb``.
    """
    src = Path(framework_pdb)
    st = gemmi.read_structure(str(src))
    if not st or not st[0]:
        raise ValueError(f"Empty VHH framework structure: {src}")
    chains = [c for c in st[0] if any(_is_standard_aa(r) for r in c)]
    chain = next((c for c in chains if c.name == "H"), chains[0] if len(chains) == 1 else None)
    if chain is None:
        raise ValueError(f"Ambiguous VHH chains in {src}: {[c.name for c in chains]}")

    residues = [r for r in chain if _is_standard_aa(r)]
    cdr_by_tag: dict[str, list[int]] = {}
    for line in src.read_text().splitlines():
        m = re.search(r"PDBinfo-LABEL:\s*(\d+)\s+(H[123])\b", line)
        if m:
            cdr_by_tag.setdefault(m.group(2), []).append(int(m.group(1)))

    if set(cdr_by_tag) != {"H1", "H2", "H3"}:
        raise ValueError(f"Expected H1, H2, and H3 REMARK PDBinfo-LABELs in {src}, found {sorted(cdr_by_tag)}")

    cdr_positions = {pos for positions in cdr_by_tag.values() for pos in positions}
    out = gemmi.Structure()
    model = out.add_model(gemmi.Model(1))
    out_chain = model.add_chain(gemmi.Chain(chain_id))

    kept_nums = []
    for idx1, res in enumerate(residues, 1):
        if idx1 in cdr_positions:
            continue
        clone = res.clone()
        clone.seqid = gemmi.SeqId(idx1, " ")
        out_chain.add_residue(clone)
        kept_nums.append(idx1)

    gaps = [
        (kept_nums[i], kept_nums[i + 1])
        for i in range(len(kept_nums) - 1)
        if kept_nums[i + 1] != kept_nums[i] + 1
    ]
    if len(gaps) != 3:
        raise ValueError(f"Expected 3 CDR gaps after stripping {src}, found {len(gaps)}: {gaps}")

    out_pdb = Path(out_pdb)
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out.write_pdb(str(out_pdb))
    return {
        "framework_pdb": str(out_pdb),
        "chain_id": chain_id,
        "framework_residue_count": len(kept_nums),
        "full_length": len(residues),
        "cdr_ranges": {k: [min(v), max(v)] for k, v in sorted(cdr_by_tag.items())},
        "gaps": gaps,
    }


def format_ppiflow_cdr_length(design_loops: str | None) -> str:
    """Convert ``H1:6-8,H2:5-7,H3:10-18`` (or ``H1:7``) to PPIFlow ``--cdr_length`` format."""
    raw = str(design_loops or "H1:6-8,H2:5-7,H3:10-18").strip()
    by_cdr: dict[str, str] = {}
    for token in raw.split(","):
        tok = token.strip()
        if not tok:
            continue
        m = re.fullmatch(r"(?:CDR)?(H[123]):(\d+)(?:-(\d+))?", tok, re.IGNORECASE)
        if not m:
            raise ValueError(f"Unsupported CDR loop specification for PPIFlow: {tok!r}")
        name = f"CDR{m.group(1).upper()}"
        lo = int(m.group(2))
        hi = int(m.group(3) or m.group(2))
        if lo < 1 or hi < lo:
            raise ValueError(f"Invalid CDR length range {tok!r}")
        by_cdr[name] = f"{lo}-{hi}"
    if set(by_cdr) != {"CDRH1", "CDRH2", "CDRH3"}:
        raise ValueError(f"PPIFlow VHH requires CDRH1, CDRH2, and CDRH3 lengths; got {raw!r}")
    return f"CDRH1,{by_cdr['CDRH1']},CDRH2,{by_cdr['CDRH2']},CDRH3,{by_cdr['CDRH3']}"


def prepare_ppiflow_target(
    design_pdb: Path,
    hotspots: list[str] | list[tuple[str, int]] | None,
    out_pdb: Path,
    *,
    target_chain: str = "A",
) -> dict:
    """Flatten single- or multi-chain target PDB onto one chain for PPIFlow sampling."""
    st = gemmi.read_structure(str(design_pdb))
    if not st or not st[0]:
        raise ValueError(f"Empty target structure: {design_pdb}")

    out = gemmi.Structure()
    model = out.add_model(gemmi.Model(1))
    out_ch = model.add_chain(gemmi.Chain(target_chain))

    target_map = []
    source_to_ppiflow: dict[tuple[str, int], int] = {}
    seq_chars = []
    idx = 0
    for chain in st[0]:
        for res in chain:
            if not _is_standard_aa(res):
                continue
            idx += 1
            src_num = int(res.seqid.num)
            clone = res.clone()
            clone.seqid = gemmi.SeqId(idx, " ")
            out_ch.add_residue(clone)
            aa = _aa1(res)
            seq_chars.append(aa)
            source_to_ppiflow[(chain.name, src_num)] = idx
            target_map.append(
                {
                    "ppiflow_chain": target_chain,
                    "ppiflow_resnum": idx,
                    "source_chain": chain.name,
                    "source_resnum": src_num,
                    "aa": aa,
                }
            )
    if not target_map:
        raise ValueError(f"No standard amino acid residues found in {design_pdb}")

    mapped_hotspots = []
    for item in hotspots or []:
        sch, snum = _parse_hotspot_token(item)
        pnum = source_to_ppiflow.get((sch, snum))
        if pnum is None:
            raise ValueError(f"Hotspot {sch}{snum} could not be mapped into PPIFlow target {design_pdb}")
        mapped_hotspots.append(f"{target_chain}{pnum}")

    out_pdb = Path(out_pdb)
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out.write_pdb(str(out_pdb))
    return {
        "target_pdb": str(out_pdb),
        "target_chain": target_chain,
        "specified_hotspots": ",".join(mapped_hotspots) if mapped_hotspots else None,
        "target_map": target_map,
        "target_sequence": "".join(seq_chars),
    }


def prepare_ppiflow_partial_input(
    complex_pdb: Path,
    *,
    binder_chain: str,
    fixed_binder_positions: list[int],
    molecule_type: str,
    hotspots: list[str] | list[tuple[str, int]] | None,
    out_pdb: Path,
    target_source_map: dict[tuple[str, int], tuple[str, int]] | None = None,
    cdr_positions: list[int] | None = None,
) -> dict:
    """Prepare a clean 2-chain complex PDB & CLI strings for PPIFlow Partial Flow maturation."""
    st = gemmi.read_structure(str(complex_pdb))
    if not st or not st[0]:
        raise ValueError(f"Empty complex structure: {complex_pdb}")

    is_vhh = str(molecule_type).upper() == "VHH"
    binder_out_chain = "H" if is_vhh else "L"
    target_out_chain = "A" if is_vhh else "R"

    binder_residues = []
    target_residues = []
    for chain in st[0]:
        for res in chain:
            if not _is_standard_aa(res):
                continue
            if chain.name == binder_chain:
                binder_residues.append((chain.name, int(res.seqid.num), res))
            else:
                target_residues.append((chain.name, int(res.seqid.num), res))

    if not binder_residues or not target_residues:
        raise ValueError(
            f"Complex {complex_pdb} must contain both target and binder {binder_chain!r} residues"
        )

    out = gemmi.Structure()
    model = out.add_model(gemmi.Model(1))

    # sample_antibody_nanobody_partial.py requires antibody chain(s) BEFORE antigen chain
    # because it fixes structure coordinates via `fix_structure_mask[ab_length:] = 1`.
    out_binder = gemmi.Chain(binder_out_chain)
    binder_seq = []
    for i, (_, _, res) in enumerate(binder_residues, 1):
        clone = res.clone()
        clone.seqid = gemmi.SeqId(i, " ")
        out_binder.add_residue(clone)
        binder_seq.append(_aa1(res))

    out_target = gemmi.Chain(target_out_chain)
    target_map = []
    source_to_ppiflow: dict[tuple[str, int], int] = {}
    target_seq = []
    for i, (sch, snum, res) in enumerate(target_residues, 1):
        clone = res.clone()
        clone.seqid = gemmi.SeqId(i, " ")
        out_target.add_residue(clone)
        aa = _aa1(res)
        target_seq.append(aa)
        canonical_chain, canonical_num = (
            target_source_map[(sch, snum)]
            if target_source_map and (sch, snum) in target_source_map
            else (sch, snum)
        )
        source_to_ppiflow[(canonical_chain, canonical_num)] = i
        source_to_ppiflow.setdefault((sch, snum), i)
        target_map.append(
            {
                "ppiflow_chain": target_out_chain,
                "ppiflow_resnum": i,
                "source_chain": canonical_chain,
                "source_resnum": canonical_num,
                "aa": aa,
            }
        )

    if is_vhh:
        model.add_chain(out_binder)
        model.add_chain(out_target)
    else:
        model.add_chain(out_target)
        model.add_chain(out_binder)

    valid_fixed = [int(p) for p in fixed_binder_positions if 1 <= int(p) <= len(binder_residues)]
    if not valid_fixed:
        raise ValueError("Partial Flow requires at least one fixed binder position")

    mapped_hotspots = []
    for item in hotspots or []:
        sch, snum = _parse_hotspot_token(item)
        pnum = source_to_ppiflow.get((sch, snum))
        if pnum is not None:
            mapped_hotspots.append(f"{target_out_chain}{pnum}")

    cdr_str = None
    if is_vhh:
        inferred_cdr = cdr_positions or [i for i in range(1, len(binder_residues) + 1) if i not in set(valid_fixed)]
        if not inferred_cdr:
            raise ValueError("Partial Flow VHH requires CDR positions")
        cdr_str = _ranges_str(binder_out_chain, inferred_cdr)

    out_pdb = Path(out_pdb)
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out.write_pdb(str(out_pdb))
    return {
        "complex_pdb": str(out_pdb),
        "target_chain": target_out_chain,
        "binder_chain": binder_out_chain,
        "fixed_positions": _ranges_str(binder_out_chain, valid_fixed),
        "fixed_binder_positions": sorted(set(valid_fixed)),
        "cdr_position": cdr_str,
        "specified_hotspots": ",".join(mapped_hotspots) if mapped_hotspots else None,
        "target_map": target_map,
        "target_sequence": "".join(target_seq),
        "binder_length": len(binder_residues),
        "binder_sequence": "".join(binder_seq),
    }
