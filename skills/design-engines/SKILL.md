---
name: design-engines
description: Execute protein binder generation and dual-track refinement — breadth de novo screening (6-9 MPNN/backbone), Track A RFD4 Partial Diffusion (t=0.03-0.05), and Track B PAE-guided 6-site Local CDR Evolution.
---

# Dual-Engine Design & Refinement Protocol

All design engines operate strictly through deterministic adapters under `src/science/generators/` and enqueue GPU work via `src/worker/` or MCP `submit_batch`.

## Engine 1: Breadth Screening (`BREADTH_DE_NOVO`)

- **Grouped MPNN Evaluation**: Sample **6–9 ProteinMPNN/AbMPNN sequences per new backbone** (strictly locking VHH FR1–FR4 and conserved Cys; omitting free `C` in designed regions) and evaluate as a group. Never reject a backbone from 1 sequence.
- **No Uncalibrated Proxy Pruning**: Do not discard candidates using `bf16` coarse scores, MPNN NLL, or static design-pose geometry. After deterministic T0 format checks, send directly to official `ESMFold2 fp32 seed=42` (early-stop an arm if the first 4 designs all fail folding with `plddt_binder < 72`).
- **5-Seed Promotion**: Promote top cluster-diverse `seed=42` hits (`ipsae_min >= 0.55`) to seeds `[43, 44, 45, 46]` to establish a true 5-seed floor.

## Engine 2: Dual-Track Refinement

### Track A (Primary): `PARTIAL_DIFFUSION` (RFD4 Partial Diffusion)
- **Input**: Always start from the **ESMFold2-refolded complex `.cif`** of a confirmed elite parent (not an unverified raw backbone).
- **Recipe**: Small partial trajectory fractions `t ∈ {0.03, 0.05}`, `recycle_strategy="thinking_medium"`, locking VHH framework positions (`diffuse_whole_vhh=false`), followed by 6–9 MPNN sequences per diffused backbone.
- **Stop Rule**: Retire arm as `CONVERGED` after 2 rounds with `delta_floor <= 0.008`.

### Track B (Auxiliary): `LOCAL_CDR_EVOLVE` (PAE-Guided 6-Site CDR Evolution)
- **Eligibility**: VHH tracks with unconverged parents in `0.35 <= ipsae_min < 0.65` that have both `cif_relpath` and quantized `pae_u8_relpath`.
- **4-Step Loop**:
  1. Lock all FR residues, all Cys, and strong interface anchors (`min_heavy_dist < 4.0 Å` & `cross_pae < 5.0 Å` & `pLDDT >= 85`).
  2. Select 6 exposed CDR sites maximizing `proximity × local_PAE_error`.
  3. Generate **4 variants/parent**: 3 targeted mutations on weak CDR sites + 1 random 6-site CDR exploration (no free Cys).
  4. Check global `(target_id, seq_sha256, protocol_digest, seed)` cache first (0 GPU on hits), evaluate novel variants under the exact official protocol, compete parent + children keeping Top-2 for at most 3 rounds, and early-stop if `delta < 0.008`.
