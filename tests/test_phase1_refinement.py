"""Tests for Phase 1 dual-engine refinement: RFD4 partial diffusion, 6-site CDR evolve, diagnostics."""
from __future__ import annotations

from pathlib import Path

import gemmi
import numpy as np
import pytest

from src.science.generators.local_cdr_evolve import (
    advance_evolution_round,
    generate_round_variants,
    is_eligible_for_local_cdr_evolve,
    select_editable_cdr_sites,
)
from src.science.generators.rfd4 import prepare_rfd4_partial_complex, validate_partial_fraction
from src.science.scoring.diagnostics import (
    classify_failure_signature,
    dequantize_pae_u8,
    independent_recompute_ipsae_min,
    quantize_pae_u8,
)
from src.science.scoring.metrics import interface_confidence


def _make_dummy_complex_cif(path: Path, *, target_len: int = 30, binder_seq: str | None = None, shift_x: float = 5.0) -> tuple[str, Path]:
    if binder_seq is None:
        # 117-aa VHH-like sequence with C22 and C96 disulfides
        binder_seq = (
            "QVQLVESGGGLVQPGGSLRLSCAAS"
            "GGTFSSY"  # H1 (26-32)
            "AMGWFRQAPGQGLEFVAA"  # FR2
            "ISWSGGST"  # H2
            "YYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAA"
            "DRGDYYYY"  # H3
            "WGQGTLVTVSS"
        )
    aa3_map = {
        "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
        "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
        "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
        "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
    }
    st = gemmi.Structure()
    st.name = "test"
    model = st.add_model(gemmi.Model(1))
    ch_a = model.add_chain(gemmi.Chain("A"))
    for i in range(1, target_len + 1):
        res = gemmi.Residue()
        res.name = "ALA"
        res.seqid = gemmi.SeqId(i, " ")
        res.het_flag = "A"
        for aname, dx in (("N", -0.5), ("CA", 0.0), ("C", 0.8), ("O", 1.2)):
            atom = gemmi.Atom()
            atom.name = aname
            atom.element = gemmi.Element(aname[0])
            atom.pos = gemmi.Position(0.0 + dx, i * 3.8, 0.0)
            res.add_atom(atom)
        ch_a.add_residue(res)

    ch_b = model.add_chain(gemmi.Chain("B"))
    for i, aa in enumerate(binder_seq, 1):
        res = gemmi.Residue()
        res.name = aa3_map[aa]
        res.seqid = gemmi.SeqId(i, " ")
        res.het_flag = "A"
        for aname, dx in (("N", -0.4), ("CA", 0.0), ("C", 0.7), ("O", 1.1)):
            atom = gemmi.Atom()
            atom.name = aname
            atom.element = gemmi.Element(aname[0])
            atom.pos = gemmi.Position(shift_x + dx, i * 1.1, 0.0)
            res.add_atom(atom)
        ch_b.add_residue(res)

    st.make_mmcif_document().write_file(str(path))
    return binder_seq, path


def test_rfd4_partial_fraction_and_complex_prep(tmp_path: Path):
    assert validate_partial_fraction(0.03) == pytest.approx(0.03)
    with pytest.raises(ValueError):
        validate_partial_fraction(0.005)

    bseq, cif_p = _make_dummy_complex_cif(tmp_path / "complex.cif")
    out_pdb = tmp_path / "partial.pdb"
    fw_pos = list(range(1, 26)) + list(range(33, 51)) + list(range(59, 99)) + list(range(107, len(bseq) + 1))
    prep = prepare_rfd4_partial_complex(
        cif_p,
        out_pdb,
        binder_chain="B",
        molecule_type="VHH",
        framework_positions=fw_pos,
    )
    assert out_pdb.is_file()
    assert prep["binder_chain"] == "H"
    assert prep["binder_length"] == len(bseq)
    assert ",/0,H1-" in prep["rfd4_contig"]
    assert "2" in prep["rfd4_conditions"]["C_CRDGRP"]
    assert prep["vhh_design"]["expected_framework_seq"] == "".join(bseq[i - 1] for i in fw_pos)


def test_local_cdr_evolve_protects_fr_cys_anchors_and_early_stops(tmp_path: Path):
    assert is_eligible_for_local_cdr_evolve(0.50) == (True, "ELIGIBLE")
    assert is_eligible_for_local_cdr_evolve(0.75)[0] is False
    assert is_eligible_for_local_cdr_evolve(0.50, is_converged=True)[0] is False

    bseq, cif_p = _make_dummy_complex_cif(tmp_path / "parent.cif", target_len=20, shift_x=2.8)
    n_tot = 20 + len(bseq)
    tokens = (
        [{"token_index": i, "chain_id": "A"} for i in range(20)]
        + [{"token_index": 20 + i, "chain_id": "B"} for i in range(len(bseq))]
    )
    chains = [{"id": "A", "role": "target"}, {"id": "B", "role": "binder"}]
    pae = np.full((n_tot, n_tot), 18.0, dtype=np.float32)
    # Give H1 first residues ultra-strong anchor PAE (< 3.5 A), weaken H3 residues (> 12 A)
    pae[20 + 25:20 + 28, :10] = 3.0
    pae[:10, 20 + 25:20 + 28] = 3.0
    plddt = np.full(n_tot, 92.0, dtype=np.float32)
    plddt[20 + 98:20 + 106] = 74.0

    plan = select_editable_cdr_sites(cif_p, pae, plddt, tokens, chains, bseq, molecule_type="VHH", n_sites=6)
    assert len(plan["targeted_sites"]) == 6
    locked_cys = set(plan["protected_cys_positions"])
    locked_fr = set(plan["framework_positions"])
    locked_anchors = set(plan["protected_anchor_positions"])
    assert not (set(plan["editable_pool_positions"]) & locked_cys)
    assert not (set(plan["editable_pool_positions"]) & locked_fr)
    assert not (set(plan["editable_pool_positions"]) & locked_anchors)

    variants = generate_round_variants(bseq, plan, n_targeted=3, n_explore=1, seed=42)
    assert len(variants) == 4
    kinds = [v["kind"] for v in variants]
    assert kinds.count("TARGETED_WEAK_CDR") == 3
    assert kinds.count("RANDOM_CDR_EXPLORE") == 1
    for v in variants:
        vseq = v["sequence"]
        assert len(vseq) == len(bseq)
        for p in locked_fr | locked_cys | locked_anchors:
            assert vseq[p - 1] == bseq[p - 1]

    # Early-stop when gain < 0.008 noise band
    parents = [{"sequence": bseq, "ipsae_min": 0.520}]
    eval_vars = [{**v, "ipsae_min": 0.524} for v in variants]
    r1 = advance_evolution_round(parents, eval_vars, keep_top=2, noise_band=0.008, max_rounds=3, round_idx=1)
    assert r1["early_stop"] is True
    assert r1["stop_reason"] == "BELOW_NOISE_BAND_HANDOFF_PARTIAL_DIFFUSION"
    assert len(r1["survivors"]) == 2


def test_diagnostics_independent_ipsae_signatures_and_u8_quantization(tmp_path: Path):
    bseq = "M" + "A" * 59
    _, cif_contact = _make_dummy_complex_cif(tmp_path / "c.cif", target_len=20, binder_seq=bseq, shift_x=2.5)
    _, cif_far = _make_dummy_complex_cif(tmp_path / "far.cif", target_len=20, binder_seq=bseq, shift_x=65.0)
    n_tot = 20 + len(bseq)
    tokens = (
        [{"token_index": i, "chain_id": "A"} for i in range(20)]
        + [{"token_index": 20 + i, "chain_id": "B"} for i in range(len(bseq))]
    )
    chains = [{"id": "A", "role": "target"}, {"id": "B", "role": "binder"}]

    rng = np.random.default_rng(7)
    pae = rng.uniform(1.0, 28.0, size=(n_tot, n_tot)).astype(np.float32)
    pae[20:35, :15] = 4.0
    pae[:15, 20:35] = 4.5
    plddt = np.full(n_tot, 88.0, dtype=np.float32)

    ref = interface_confidence(pae, tokens, chains, cutoff=10.0)
    indep = independent_recompute_ipsae_min(pae, tokens, chains, pae_cutoff=10.0)
    assert abs(indep["ipsae_min"] - ref["ipsae_min"]) < 1e-6
    assert abs(indep["ipsae_max"] - ref["ipsae_max"]) < 1e-6

    sig_far = classify_failure_signature(cif_far, pae, plddt, tokens, chains, ipsae_min=0.0)
    assert sig_far["signature"] == "NO_CONTACT"

    sig_unfold = classify_failure_signature(cif_contact, pae, np.full(n_tot, 60.0), tokens, chains, ipsae_min=0.0)
    assert sig_unfold["signature"] == "UNFOLDED_DOMAIN"

    sig_spike = classify_failure_signature(
        cif_contact, pae, plddt, tokens, chains, ipsae_min=0.5, seed_scores=[0.62, 0.05, 0.45]
    )
    assert sig_spike["signature"] == "SEED_SPIKE"

    raw_npz = tmp_path / "raw_confidence.npz"
    np.savez_compressed(raw_npz, pae=pae, plddt=plddt)
    u8_npz = tmp_path / "pae_u8.npz"
    qmeta = quantize_pae_u8(pae, plddt, u8_npz)
    pae_r, plddt_r = dequantize_pae_u8(u8_npz)
    assert float(np.max(np.abs(pae - pae_r))) <= 0.13
    assert float(np.max(np.abs(plddt - plddt_r))) <= 0.25
    assert qmeta["bytes"] < raw_npz.stat().st_size
