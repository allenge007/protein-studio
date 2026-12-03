---
name: rsi-evolution
description: Frontier multi-level Recursive Self-Improvement (E0-E3) SOP — Horon neuro-symbolic reflex circuits (Sensor -> Logic -> Guard/Trigger), Human Review Commit & Rollback, Obsidian SAG2-Wiki knowledge distillation, dynamic multi-engine & gen:eval policy adaptation, and DGM-style L3b sandboxed evolution archive.
---

# Recursive Self-Improvement (RSI) · Horon Circuits · Obsidian SAG2-Wiki Protocol

This system achieves genuine self-evolution **without heavy trace pipelines (no Langfuse)** and **without vector databases (no embeddings)** by uniting four orthogonal evolution layers under human Review Commit supervision:

## 4-Layer Self-Evolution Architecture (E0–E3)

| Layer | Mechanism | Evolvable Objects | Governance |
| :--- | :--- | :--- | :--- |
| **E0 · Reflex & Guards** | Horon `Sensor → Logic (AND/OR/Inhibit) → Guard / Trigger` (`< 20 ms`) | Engineering safety guards + physiological RSI triggers (`eval_backlog`, `gen_starvation`, `ceiling_hit`, `failure_burst`) | High-leverage `guard` / `trigger` staged as `pre_approval` in Review Commit |
| **E1 · Adaptive Policy (0-Token)** | `rsi_online_step` + `strategy_policy` + `EngineRegistry` | `gen_eval_slot_ratio`, `explore_share`, multi-engine UCB weights (`RFD4` / `LocalCDR` / `BindCraft2` / `PPIFlow` / `PointPolish`), empirical VRAM & `0.008` noise-band stopping | Bounded online tweaks auto-apply with `post_commit` reversible snapshots; major shifts stage for `pre_approval` |
| **E2 · Cognitive Research & Model Trials** | Horon `research_agendas` wake Pi → `wiki_query` (SAG2-Wiki) + literature survey → `wiki_write` → new generator arms | Target epitope hypotheses, generator model selection (`BindCraft2` / `PPIFlow` / new recipes), Obsidian Vault dossiers | All candidates judged solely by locked `ESMFold2 + G0–G3`; reports archived in Obsidian Vault (`runs/vault/`) |
| **E3 · Structural Evolution Archive (DGM)** | `rsi_sandbox_eval` (`git worktree`) + `evolution_archive` | Generator adapters, scheduler logic, `configs/engines.yaml`, `skills/*.md`, Horon circuit templates | Immutable Referee Guard → Gate A (`pytest`) → Gate B (Pareto A/B) → **Pending Review Commit** (human approves merge or rejects/rolls back) |

## Human-in-the-Loop Review Commit Discipline (`evolution_review`)

- **Inspect queue**: `evolution_review(action="list_reviews")` or CLI `python -m src.cli review list` or Protein Studio → **Horon → 待审与提交**.
- **Low-risk (`post_commit`)**: Applied immediately with a pre-mutation baseline snapshot; human can **Approve & Commit** (clear snapshot) or **Rollback** atomically.
- **High-leverage (`pre_approval`)**: New/modified `guard` or `trigger` neurons, major `strategy_policy` shifts, and verified L3b patches remain staged until the human clicks **Approve & Commit** (or runs `review approve <id>`).

## Dual-Brain Memory Discipline (Horon + Obsidian SAG2-Wiki)

- **Obsidian Vault (`wiki_query` / `wiki_write`)**: Store long-form literature reviews (`02_literature/`), target dossiers (`01_targets/`), experiment analyses (`03_experiments/`), model profiles (`04_models_and_recipes/`), and RSI proposals (`05_rsi_proposals/`) using standard YAML frontmatter and `[[wikilinks]]`.
  - Retrieval uses **SAG2-Wiki** (zero embeddings: FTS5 BM25 implicit hypergraph + explicit `[[wikilinks]]` traversal + JEV multi-hop scoring, with offline BM25 fallback).
  - Prefer `section` append updates over full rewrites to preserve human Obsidian annotations.
- **Horon (`memory_recall` / `memory_read` / `memory_upsert`)**: Store crisp `< 500` char falsifiable rules, `when_to_read` blurbs, executable `Sensor/Guard/Trigger` circuits, and `kb_path` pointers linking back to the long-form Obsidian note.
