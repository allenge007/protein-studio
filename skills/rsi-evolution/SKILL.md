---
name: rsi-evolution
description: Multi-metric Recursive Self-Improvement (RSI) SOP — L3a 0-token online calibration, Horon executable memory & guardrail distillation (with SAG2-JEV recall), and L3b sandboxed git-worktree Pareto A/B evolution.
---

# Recursive Self-Improvement (RSI) & Horon Memory Protocol

This system achieves self-improvement **without heavy production tracing (no Langfuse)** by combining deterministic multi-metric ledgers (`flywheel.sqlite`), Horon executable memory (`memory.sqlite` + SAG2-JEV recall), and sandboxed A/B verification.

## Layer 3a: 0-Token Online Self-Optimization (`rsi_online_step`)

Runs automatically on a cadence inside `src/worker/` (and via MCP `rsi_online_step`):
1. **Empirical VRAM Self-Calibration**: After `>= 3` observed `peak_vram_mb` samples per target, update `calibrated_vram_gb = ceil((max_peak_gb + 1.5) * 2) / 2`.
2. **MAP-Elites UCB1 Allocation**: Allocate 20% baseline exploration + 80% UCB1 weighted by `Δ(floor / ctrl_ipsae) / gpu_hours`, with a diversity guard when any single cluster holds `> 40%` of good designs.
3. **Convergence Retirement**: Auto-mark refinement arms `CONVERGED` after 2 rounds with `delta_floor <= 0.008`.
4. **ACE Memory Evidence Feedback**: Update `help_count` / `evidence_json` on concepts linked to productive arms and auto-retire (`status='retired'`) recipes that yield zero gain across repeated rounds.

## Horon Executable Memory Discipline (`memory_recall` / `memory_read` / `memory_upsert`)

- **Incremental Delta Only (No Full Rewrites)**: Never overwrite a giant summary file. Add or patch individual concise Concept nodes (`< 500` chars) with:
  - A sharp 1-sentence `when_to_read` blurb (used by SAG2 **JEV Decisions API** for situational recall).
  - Quantitative `evidence_json` (e.g., `{"delta_ipsae": 0.024, "target": "GLP1R", "gpu_hours": 1.2}`).
- **Compile Repeated Failures into Guards**: If a mistake costs GPU or breaks invariants more than once, promote it from `role='plain'` to `role='guard'` with a `tool_guards` regex (`action='block'` or `'warn'`) + optional `sensor_hooks` / `inhibitions` so Pi's `tool_call` hook prevents recurrence automatically.
- **Co-Reading Graph**: Pass related concept names together to `memory_read` when intentionally inspecting a bundle so `concept_transitions` builds clean `[YOU MAY ALSO NEED]` links.

## Layer 3b: Sandboxed Offline Code/Recipe Evolution (`rsi_sandbox_eval`)

Trigger only on sustained structural degradation (`gpu_useful_ratio < 0.50`, OOM rate `> 15%`, disk hard hold, or explicit experiment) with 24h cooldown:
1. Propose a minimal patch to `src/worker/`, `src/rsi/`, `src/science/generators/`, or `configs/engines.yaml`.
2. **Immutable Referee Check**: Reject any patch touching `esmfold2_runner.py`, `metrics.py`, or `submit_gate.py`.
3. **Gate A (`pytest`)**: All targeted unit tests must pass inside an isolated `git worktree`.
4. **Gate B (Pareto A/B)**: Small-batch benchmark must strictly improve at least one metric (`ipsae_min`, `gpu_useful_ratio`, `tokens_per_eval`, or `wall_sec`) with zero regression on the others.
5. **Commit or Rollback**: Keep only verified improvements; always destroy temporary worktree and record a Horon `principle` (on pass) or `failure_sig` (on fail).
