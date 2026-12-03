"""Prepare and validate HLT-formatted VHH framework PDBs for multi-framework generation."""
from pathlib import Path
import re

import gemmi

from .rfd4 import resolve_vhh_framework_metadata

VHH_FRAMEWORK_DIR = Path(__file__).resolve().parents[2] / "configs" / "frameworks" / "vhh"


def resolve_framework_path(requested: str, project: Path | None = None, weight_dir: Path | str | None = None) -> Path:
    """Resolve a VHH framework PDB filename or path against the curated library first."""
    text = str(requested or "").strip()
    if not text:
        raise ValueError("VHH framework path cannot be empty")
    candidate = Path(text)
    if candidate.is_file():
        return candidate
    base = project / "configs/frameworks/vhh" if project else VHH_FRAMEWORK_DIR
    library = base / candidate.name
    if library.is_file():
        return library
    if project is not None and (project / text).is_file():
        return project / text
    if weight_dir is not None:
        weighted = Path(weight_dir) / candidate.name
        return weighted
    return candidate


def extract_chothia_hlt_vhh(source_pdb: Path, chain_id: str, out_pdb: Path, *, trim_after_motif: str | None = "WGQGTQVTVSS") -> dict:
    """Extract one clean backbone+sidechain VHH chain H with contiguous 1..N numbering and H1/H2/H3 PDBinfo-LABELs."""
    st = gemmi.read_structure(str(source_pdb))
    if chain_id not in {c.name for c in st[0]}:
        raise ValueError(f"Chain {chain_id!r} not found in {source_pdb}")
    raw_res = [r for r in st[0][chain_id] if r.het_flag == "A" and r.find_atom("CA", "*") is not None]
    seq = "".join(gemmi.find_tabulated_residue(r.name).one_letter_code for r in raw_res)
    if trim_after_motif and trim_after_motif in seq:
        end_idx = seq.index(trim_after_motif) + len(trim_after_motif)
        raw_res = raw_res[:end_idx]
        seq = seq[:end_idx]

    # Locate conserved VHH framework landmarks (1-based indices).
    m_fr1 = re.search(r"C[A-Z]{2}S", seq[:32])
    if not m_fr1:
        raise ValueError(f"Could not find conserved FR1 CxxS motif in {source_pdb}:{chain_id}")
    h1_start = m_fr1.end() + 1

    m_w = re.search(r"W[FYV]RQ[A-Z]{5,7}E[A-Z]{4}[ILVM]", seq[h1_start - 1 :])
    if not m_w:
        raise ValueError(f"Could not find conserved FR2 W[FYV]RQ... motif in {source_pdb}:{chain_id}")
    w_pos = h1_start + m_w.start()  # 1-based position of conserved W36
    h1_end = w_pos - 4
    h2_start = w_pos + 16  # 1-based residue right after conserved I51/V51

    m_ds = re.search(r"[TSY][YFS][YFS][AP]?DSV[KE]GRFTIS", seq[h2_start - 1 :])
    if not m_ds:
        raise ValueError(f"Could not find conserved FR3 TYYADSV motif in {source_pdb}:{chain_id}")
    fr3_start = h2_start + m_ds.start()
    h2_end = fr3_start - 1

    m_c2 = re.search(r"YYC[A-Z]{2}", seq[fr3_start - 1 :])
    if not m_c2:
        raise ValueError(f"Could not find conserved FR3 YYCxx motif in {source_pdb}:{chain_id}")
    h3_start = fr3_start + m_c2.end()

    m_fr4 = re.search(r"WG[QK]GT", seq[h3_start - 1 :])
    if not m_fr4:
        raise ValueError(f"Could not find conserved FR4 WGxGT motif in {source_pdb}:{chain_id}")
    fr4_start = h3_start + m_fr4.start()
    h3_end = fr4_start - 1

    out = gemmi.Structure()
    model = out.add_model(gemmi.Model(1))
    chain = model.add_chain(gemmi.Chain("H"))
    for idx1, res in enumerate(raw_res, 1):
        for an in ("N", "CA", "C", "O"):
            if res.find_atom(an, "*") is None:
                raise ValueError(f"Missing backbone atom {an} at {source_pdb}:{chain_id} res {idx1}")
        clone = res.clone()
        clone.seqid = gemmi.SeqId(idx1, " ")
        chain.add_residue(clone)

    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out.write_pdb(str(out_pdb))
    lines = [line for line in out_pdb.read_text().splitlines() if line != "END"]
    for idx in range(h1_start, h1_end + 1):
        lines.append(f"REMARK PDBinfo-LABEL: {idx:4d} H1")
    for idx in range(h2_start, h2_end + 1):
        lines.append(f"REMARK PDBinfo-LABEL: {idx:4d} H2")
    for idx in range(h3_start, h3_end + 1):
        lines.append(f"REMARK PDBinfo-LABEL: {idx:4d} H3")
    lines.append("END")
    out_pdb.write_text("\n".join(lines) + "\n")
    return resolve_vhh_framework_metadata(str(out_pdb))
