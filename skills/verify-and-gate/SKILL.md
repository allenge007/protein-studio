---
name: verify-and-gate
description: Execute locked official ESMFold2 co-folding, zero-GPU independent ipSAE_min recomputation, failure signature extraction, G0-G3 deterministic hard gates, and diverse Top-20 export.
---

# Locked Verification & Fail-Closed Gate Protocol

All acceptance, promotion, and leaderboard claims must pass deterministic Python verification in `src/science/scoring/` and `src/science/gate/`.

## Locked Official Scoring Protocol

- **Model**: `Biohub/ESMFold2` (`full_msa` for target chains, `msa="empty"` for binder, `templates=false`), folding precision `float32` + `ESMC-6B` `bfloat16`.
- **Large Systems (`TFR1` dimer, 1467 aa)**: Enable `esmc_offload + triangle_early_release + caller_release + lm_pair_offload` with VRAM budget `>= 21.5 GB` (protected by Horon `guard_tfr1_oom_offload`).
- **Metric**: Directional `Type == asym` `ipSAE` at `PAE cutoff = 10.0 Å`, reporting `ipSAE_min = min(T→B, B→T)`.
- **Zero-GPU Independent Recomputation**: Every scored prediction is independently recomputed from `confidence.npz` / `pae_u8.npz` + `chain_token_map.json`; any discrepancy `|recomputed - reported| > 1e-5` appends `RECOMPUTE_MISMATCH`.
- **Noise Band**: `0.008` `ipSAE_min`. Internal champion replacement requires 5-seed `mean` and `worst` non-regression.

## Fail-Closed G0–G3 Gates (`verify_candidate`)

- **G0 (Track & Novelty)**: Canonical 20 AAs, track length (`VHH: 100–150`, `minibinder: 40–100`), VHH FR1/FR4/`Cys >= 2`, blacklist novelty check; soft sequence risks (`NGLYC_MOTIF`) are annotated rather than silently dropped.
- **G1 (Fold Integrity)**: Binder `pLDDT` sanity (`< 72` tagged `UNFOLDED_DOMAIN`).
- **G2 (Interface Confidence)**: Verified `ipSAE_min` + zero-GPU recomputation delta `< 1e-5`.
- **G3 (Assembly & Glycan Back-Check)**: Heavy-atom clash check (`< 1.5 Å` rejected; `1.5–2.0 Å` audited) against full target oligomer and declared glycans.

## Artifact Lifecycle (4-Tier GC)

- Extract `diagnostic_sig` (`NO_CONTACT | CLASH_LOW_CONF | UNFOLDED_DOMAIN | INTERFACE_SLIP | SEED_SPIKE`) **before** purging any rejected structure.
- Promote only L0 winners (`ipsae_min >= 0.45`, Top-50/target, or cluster reps) to `runs/_flywheel/assets/` with `0.25 Å` `uint8`-quantized `pae_u8.npz`; unlink `outputs.tar.gz` and dense `confidence.npz` immediately after DB commit.
