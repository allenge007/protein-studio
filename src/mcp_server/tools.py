"""Ten high-cohesion MCP tool definitions and deterministic handlers for Pi / agent hosts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import uuid

from src.cli import build_status_summary
from src.core import DEFAULT_TARGET_RULES, FlywheelStore
from src.core.store import utc_now
from src.memory import (
    MemoryStore,
    evaluate_tool_guard,
    load_jev_config,
    process_sensor_event,
    recall_sag2,
)
from src.rsi import (
    apply_or_stage_policy_shift,
    evaluate_pareto_ab,
    list_archive,
    load_strategy_policy,
    resolve_review_approve,
    resolve_review_rollback,
    run_online_rsi_cycle,
    run_sandboxed_rsi_experiment,
)
from src.science.scoring.diagnostics import dequantize_pae_u8, independent_recompute_ipsae_min
from src.wiki import (
    WikiIndex,
    ensure_vault_initialized,
    list_vault_notes,
    read_vault_note,
    resolve_wiki_index_db,
    search_sag_wiki,
    write_or_append_note,
)
from src.worker.engine_registry import (
    VALID_ENGINE_MODES,
    compute_engine_scorecards,
    normalize_engine_mode,
)
from src.worker.engines import _load_pae_plddt_and_tokens, run_t0_checks

MAX_ACTIVE_ARMS = 14


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "research_status",
        "description": "Return compact 7-target research progress, MAP-Elites summary, active arms, GPU queue, live cluster GPU/pool/READY-env summary, disk quota, Horon memory stats, and offline RSI trigger status.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "top_elites",
        "description": "Return MAP-Elites cluster-diverse leaders for a target (best candidate per sequence-identity cluster with 5-seed floor, ctrl ratio, CIF/PAE availability).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_id": {"type": "string", "description": "Target identifier (e.g. EGFR, TNFA, GLP1R, TFR1, TL1A, TNFR1, IL7RA)"},
                "limit": {"type": "integer", "default": 20},
            },
            "required": ["target_id"],
        },
    },
    {
        "name": "open_or_update_arm",
        "description": "Create or update an exploration/refinement ArmSpec in flywheel.sqlite (enforces Horon guardrails and active-arm caps).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "arm_id": {"type": "string"},
                "target_id": {"type": "string"},
                "engine_mode": {
                    "type": "string",
                    "enum": [
                        "PARTIAL_DIFFUSION",
                        "LOCAL_CDR_EVOLVE",
                        "BREADTH_DE_NOVO",
                        "BINDCRAFT2_DESIGN",
                        "PPIFLOW_GEN",
                        "POINT_POLISH",
                    ],
                },
                "epitope_id": {"type": "string", "default": "E1"},
                "status": {"type": "string", "enum": ["ACTIVE", "PARKED", "CONVERGED", "PAUSED"], "default": "ACTIVE"},
                "priority_ucb": {"type": "number", "default": 1.2},
                "recipe": {"type": "object", "default": {}},
            },
            "required": ["arm_id", "target_id"],
        },
    },
    {
        "name": "submit_batch",
        "description": "Enqueue a deterministic GPU job (ESMFOLD2_SCORE, STABILITY_5SEED, RFD4_PARTIAL_GEN) into gpu_jobs (protected by Horon OOM guards).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_id": {"type": "string"},
                "arm_id": {"type": "string"},
                "kind": {
                    "type": "string",
                    "enum": [
                        "ESMFOLD2_SCORE",
                        "STABILITY_5SEED",
                        "RFD4_PARTIAL_GEN",
                        "RFD4_DENOVO_GEN",
                        "BINDCRAFT2_GEN",
                        "PPIFLOW_GEN",
                    ],
                },
                "candidates": {"type": "array", "items": {"type": ["string", "object"]}, "default": []},
                "seeds": {"type": "array", "items": {"type": "integer"}, "default": [42]},
                "requested_vram_gb": {"type": "number"},
                "esmc_offload": {"type": "boolean", "default": False},
                "extra_payload": {"type": "object", "default": {}},
            },
            "required": ["target_id", "arm_id", "kind"],
        },
    },
    {
        "name": "verify_candidate",
        "description": "Run deterministic T0 compliance checks and zero-GPU independent ipSAE_min recomputation (when CIF + quantized PAE exist).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_id": {"type": "string"},
                "candidate_id": {"type": "string"},
                "sequence": {"type": "string"},
            },
            "required": ["target_id"],
        },
    },
    {
        "name": "memory_recall",
        "description": "Two-hop SAG2 situational recall over Horon cognitive memory (uses JEV Decisions API by default with automatic FTS5 BM25 offline fallback).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "tag": {"type": "string"},
                "target_id": {"type": "string"},
                "limit": {"type": "integer", "default": 6},
                "offline": {"type": "boolean", "default": False},
            },
            "required": ["query"],
        },
    },
    {
        "name": "memory_read",
        "description": "Read full Horon concept(s) by name or ID, increment hit counts, record co-reading transition edges, and return [YOU MAY ALSO NEED] suggestions.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "names": {"type": "array", "items": {"type": ["string", "integer"]}},
            },
            "required": ["names"],
        },
    },
    {
        "name": "memory_upsert",
        "description": "Incrementally create or update a Horon concept/circuit node (plain/sensor/logic/guard/trigger) with tiered Review Commit snapshots, optional kb_path pointer to Obsidian Vault, tool_guard, sensor_hook, and policy_trigger.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "kind": {"type": "string", "enum": ["principle", "recipe", "guardrail", "failure_sig", "target_card"], "default": "principle"},
                "role": {"type": "string", "enum": ["plain", "sensor", "logic", "guard", "trigger"], "default": "plain"},
                "when_to_read": {"type": "string"},
                "content": {"type": "string"},
                "kb_path": {"type": "string", "description": "Optional relative path to a long-form note in the Obsidian Vault"},
                "target_id": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "evidence": {"type": "object"},
                "append_content": {"type": "boolean", "default": False},
                "require_approval": {"type": "boolean"},
                "rationale": {"type": "string"},
                "tool_guard": {
                    "type": "object",
                    "properties": {
                        "tool": {"type": "string"},
                        "args_pattern": {"type": "string"},
                        "action": {"type": "string", "enum": ["block", "warn"], "default": "block"},
                    },
                },
                "sensor_hook": {
                    "type": "object",
                    "properties": {
                        "event_type": {
                            "type": "string",
                            "enum": ["user_message", "tool_call", "tool_result", "eval_settled", "rsi_tick", "failure_burst", "arm_stagnant"],
                        },
                        "tool": {"type": "string"},
                        "match_pattern": {"type": "string"},
                        "jev_question": {"type": "string"},
                    },
                },
                "policy_trigger": {
                    "type": "object",
                    "properties": {
                        "action_type": {
                            "type": "string",
                            "enum": [
                                "ADJUST_GEN_EVAL_RATIO",
                                "PROPOSE_ENGINE_SWITCH",
                                "WAKE_RESEARCH_SURVEY",
                                "TRIGGER_L3B_SANDBOX",
                                "PROMOTE_EXPLORE_SHARE",
                            ],
                        },
                        "action_payload": {"type": "object"},
                        "cooldown_hours": {"type": "number", "default": 6.0},
                        "requires_approval": {"type": "boolean", "default": True},
                    },
                },
            },
            "required": ["name", "when_to_read", "content"],
        },
    },
    {
        "name": "rsi_online_step",
        "description": "Run one 0-token L3a online RSI cycle (empirical VRAM self-calibration, multi-engine UCB1, Horon neuro-symbolic reflex triggers, convergence retirement).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tokens_total": {"type": "integer", "default": 0},
            },
        },
    },
    {
        "name": "rsi_sandbox_eval",
        "description": "Run L3b offline RSI verification in an isolated git worktree behind Immutable Referee Guard + Gate A (pytest) + Gate B (Pareto A/B); archives proposal and stages Review Commit snapshot + Obsidian proposal note.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "trigger_metric": {"type": "string"},
                "hypothesis": {"type": "string"},
                "category": {"type": "string", "enum": ["code_patch", "engine_trial", "policy_shift", "skill_update"], "default": "code_patch"},
                "target_id": {"type": "string"},
                "parent_proposal_id": {"type": "string"},
                "pytest_targets": {"type": "array", "items": {"type": "string"}},
                "patch_files": {
                    "type": "object",
                    "description": "Map of repo-relative file path -> full replacement file content (referee files are strictly blocked).",
                },
                "before_metrics": {"type": "object"},
                "after_metrics": {"type": "object"},
                "apply_merge": {"type": "boolean", "default": False},
            },
            "required": ["trigger_metric", "pytest_targets", "before_metrics", "after_metrics"],
        },
    },
    {
        "name": "wiki_query",
        "description": "Query the Obsidian-compatible research knowledge vault without embeddings via SAG2-Wiki multi-hop retrieval (BM25 implicit hypergraph + [[wikilinks]] + JEV), or browse tree/read/links.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["search", "tree", "read", "links"], "default": "search"},
                "query": {"type": "string"},
                "path": {"type": "string"},
                "folder": {"type": "string"},
                "target_id": {"type": "string"},
                "note_type": {"type": "string"},
                "tag": {"type": "string"},
                "max_hops": {"type": "integer", "default": 2},
                "limit": {"type": "integer", "default": 8},
                "start_line": {"type": "integer"},
                "end_line": {"type": "integer"},
                "offline": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "wiki_write",
        "description": "Write or incrementally section-append an Obsidian-compliant Markdown research report (literature survey, experiment analysis, model profile, RSI proposal), syncing SAG2-Wiki index and log.md.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "title": {"type": "string"},
                "content": {"type": "string"},
                "section": {"type": "string", "description": "Optional ## section heading to append under without overwriting other sections"},
                "append": {"type": "boolean", "default": False},
                "frontmatter": {"type": "object"},
                "log_entry": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "evolution_review",
        "description": "Inspect or act on Horon Review Commit queue, open RSI Research Agendas, dynamic strategy_policy, multi-engine scorecards, and DGM evolution_archive.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "list_reviews",
                        "list_agendas",
                        "engine_scorecards",
                        "list_archive",
                        "propose_policy_shift",
                        "update_agenda",
                        "approve",
                        "rollback",
                    ],
                },
                "status": {"type": "string", "default": "pending"},
                "snapshot_id": {"type": "integer"},
                "approve_all": {"type": "boolean", "default": False},
                "agenda_id": {"type": "string"},
                "agenda_status": {"type": "string", "enum": ["OPEN", "IN_PROGRESS", "DONE", "DISMISSED"]},
                "wiki_ref": {"type": "string"},
                "policy_patch": {"type": "object"},
                "rationale": {"type": "string"},
                "require_approval": {"type": "boolean"},
            },
            "required": ["action"],
        },
    },
]


class ProteinToolRegistry:
    """Executes the 10 MCP tools against flywheel.sqlite + memory.sqlite with built-in Horon guards."""

    def __init__(self, project_root: Path):
        self.project_root = Path(project_root).resolve()
        self.root = self.project_root / "runs/_flywheel"
        self.store = FlywheelStore(self.root / "flywheel.sqlite")
        self.memory = MemoryStore(self.root / "memory.sqlite")

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = dict(arguments or {})
        args_json = json.dumps(args, ensure_ascii=False)

        # Defense-in-depth: run Horon sensor_hooks & tool_guards directly on mutating MCP calls
        if name in {"submit_batch", "open_or_update_arm", "rsi_sandbox_eval"}:
            process_sensor_event(self.memory, "tool_call", args_json, tool_name=name, use_jev=False)
            guard_res = evaluate_tool_guard(self.memory, name, args)
            if guard_res["decision"] == "block":
                return {"blocked_by_horon_guard": True, **guard_res}
            warnings = guard_res["guards"] if guard_res["decision"] == "warn" else []
        else:
            warnings = []

        handler = getattr(self, f"_tool_{name}", None)
        if handler is None:
            raise ValueError(f"Unknown tool: {name}")
        result = handler(args)
        if warnings and isinstance(result, dict):
            result = {**result, "horon_warnings": warnings}
        return result

    def _tool_research_status(self, _args: dict[str, Any]) -> dict[str, Any]:
        return build_status_summary(self.project_root, self.store, self.memory)

    def _tool_top_elites(self, args: dict[str, Any]) -> dict[str, Any]:
        tid = str(args["target_id"]).strip().upper()
        limit = int(args.get("limit") or 20)
        return {
            "target_id": tid,
            "elites": self.store.map_elites_grid(tid, limit_clusters=limit),
        }

    def _tool_open_or_update_arm(self, args: dict[str, Any]) -> dict[str, Any]:
        arm_id = str(args["arm_id"]).strip()
        tid = str(args["target_id"]).strip().upper()
        status = str(args.get("status") or "ACTIVE").upper()
        prio = round(max(0.2, min(5.0, float(args.get("priority_ucb", 1.2)))), 4)
        with self.store.transaction() as db:
            existing = db.execute("SELECT * FROM arms WHERE arm_id=?", (arm_id,)).fetchall()
            active_cnt = int(db.execute("SELECT COUNT(*) AS n FROM arms WHERE status='ACTIVE'").fetchone()["n"])

            if existing:
                cur = dict(existing[0])
                if cur["status"] == "ACTIVE" and status != "ACTIVE" and active_cnt <= 1:
                    return {"ok": False, "error": "Cannot park/pause the last ACTIVE arm"}
                updates: dict[str, Any] = {"status": status, "priority_ucb": prio}
                if args.get("recipe"):
                    merged = json.loads(cur["recipe_json"] or "{}")
                    merged.update(args["recipe"])
                    updates["recipe_json"] = json.dumps(merged, ensure_ascii=False)
                self.store.update_arm_locked(db, arm_id, **updates)
                if status == "CONVERGED" and cur["status"] != "CONVERGED":
                    self.store.record_rsi_event(
                        layer="L2",
                        target_id=str(cur.get("target_id") or tid),
                        trigger_metric="mcp_arm_retired",
                        before={"arm_id": arm_id, "status": cur["status"]},
                        after={"arm_id": arm_id, "status": "CONVERGED", "source": "mcp_open_or_update_arm"},
                        verification_status="PASSED",
                        db=db,
                    )
                return {"ok": True, "action": "updated", "arm_id": arm_id, **updates}

            if status == "ACTIVE" and active_cnt >= MAX_ACTIVE_ARMS:
                return {"ok": False, "error": f"Active arm cap reached ({MAX_ACTIVE_ARMS})"}
            mode = normalize_engine_mode(str(args.get("engine_mode") or "PARTIAL_DIFFUSION"))
            if mode not in VALID_ENGINE_MODES:
                return {"ok": False, "error": f"Unsupported engine_mode: {mode}"}
            epitope_id = str(args.get("epitope_id") or "E1")
            recipe = dict(args.get("recipe") or {})
            db.execute(
                """
                INSERT INTO arms(arm_id, target_id, parent_arm_id, epitope_id, engine_mode, recipe_json, status, priority_ucb, updated_at)
                VALUES (?,?,?,?,?,?,?,?,?)
                ON CONFLICT(arm_id) DO UPDATE SET
                    recipe_json=excluded.recipe_json,
                    status=excluded.status,
                    updated_at=excluded.updated_at
                """,
                (arm_id, tid, None, epitope_id, mode, json.dumps(recipe), status, prio, utc_now()),
            )
            if status == "CONVERGED":
                self.store.record_rsi_event(
                    layer="L2",
                    target_id=tid,
                    trigger_metric="mcp_arm_retired",
                    before={"arm_id": arm_id, "status": None},
                    after={"arm_id": arm_id, "status": "CONVERGED", "source": "mcp_open_or_update_arm"},
                    verification_status="PASSED",
                    db=db,
                )
        return {"ok": True, "action": "created", "arm_id": arm_id, "target_id": tid, "engine_mode": mode, "priority_ucb": prio}

    def _tool_submit_batch(self, args: dict[str, Any]) -> dict[str, Any]:
        tid = str(args["target_id"]).strip().upper()
        arm_id = str(args["arm_id"]).strip()
        kind = str(args["kind"]).strip().upper()
        from src.worker.runner import _arm_allows_dispatch

        arm_rows = self.store.query_all("SELECT * FROM arms WHERE arm_id=?", (arm_id,))
        if arm_rows and not _arm_allows_dispatch(arm_rows[0], kind):
            return {
                "ok": False,
                "error": f"Arm {arm_id} is halted/inactive ({arm_rows[0].get('status')}) and blocks {kind} enqueue",
            }
        trows = self.store.query_all("SELECT calibrated_vram_gb FROM targets WHERE target_id=?", (tid,))
        default_vram = float(trows[0]["calibrated_vram_gb"]) if trows and trows[0]["calibrated_vram_gb"] else DEFAULT_TARGET_RULES.get(tid, ("VHH", 40, 150, None, 18.0))[4]
        vram = float(args.get("requested_vram_gb") or (5.5 if kind == "RFD4_PARTIAL_GEN" else default_vram))
        cands = list(args.get("candidates") or [])
        seeds = [int(s) for s in (args.get("seeds") or [42])]
        env_map = {
            "ESMFOLD2_SCORE": "env_esmfold2_full",
            "STABILITY_5SEED": "env_esmfold2_full",
            "RFD4_PARTIAL_GEN": "env_rfd4",
            "RFD4_DENOVO_GEN": "env_rfd4",
            "BINDCRAFT2_GEN": "env_bindcraft2",
            "PPIFLOW_GEN": "env_ppiflow",
        }
        payload = {
            "kind": kind,
            "environment": env_map.get(kind, "env_esmfold2_full"),
            "candidates": cands,
            "seeds": seeds,
            "esmc_offload": bool(args.get("esmc_offload", False)),
            **dict(args.get("extra_payload") or {}),
        }
        jid = f"job-{tid}-{uuid.uuid4().hex[:8]}"
        n_preds = max(1, len(cands) * len(seeds)) if cands else int(payload.get("count", 2))
        self.store.enqueue_job(
            jid,
            arm_id=arm_id,
            target_id=tid,
            requested_vram_gb=vram,
            n_preds_planned=n_preds,
            payload=payload,
        )
        return {"ok": True, "job_id": jid, "target_id": tid, "arm_id": arm_id, "kind": kind, "requested_vram_gb": vram, "n_preds_planned": n_preds}

    def _tool_verify_candidate(self, args: dict[str, Any]) -> dict[str, Any]:
        tid = str(args["target_id"]).strip().upper()
        cid = args.get("candidate_id")
        seq = args.get("sequence")
        cand_row = None
        if cid:
            rows = self.store.query_all("SELECT * FROM candidates WHERE candidate_id=?", (str(cid),))
            if rows:
                cand_row = rows[0]
                seq = seq or cand_row["sequence"]
        if not seq:
            return {"ok": False, "error": "Provide candidate_id (present in DB) or sequence"}
        mtype, lo, hi, _, _ = DEFAULT_TARGET_RULES.get(tid, ("VHH", 40, 150, None, 18.0))
        ok_t0, t0_flags = run_t0_checks(str(seq), molecule_type=mtype, len_min=lo, len_max=hi)
        hard_flags = [f for f in t0_flags if f != "NGLYC_MOTIF"]
        soft_flags = [f for f in t0_flags if f == "NGLYC_MOTIF"]
        out: dict[str, Any] = {
            "ok": True,
            "target_id": tid,
            "candidate_id": cid,
            "seq_len": len(str(seq).strip()),
            "g0_hard_pass": len(hard_flags) == 0,
            "g0_strict_pass": ok_t0,
            "hard_flags": hard_flags,
            "soft_flags": soft_flags,
            "recomputed_ipsae": None,
        }
        if cand_row and cand_row.get("cif_relpath") and cand_row.get("pae_u8_relpath"):
            cif_p = Path(cand_row["cif_relpath"])
            pae_p = Path(cand_row["pae_u8_relpath"])
            if not cif_p.is_absolute():
                cif_p = self.project_root / cif_p
            if not pae_p.is_absolute():
                pae_p = self.project_root / pae_p
            if cif_p.is_file() and pae_p.is_file():
                pae, _plddt, tokens, chains = _load_pae_plddt_and_tokens(cif_p, pae_p)
                recomp = independent_recompute_ipsae_min(pae, tokens, chains, pae_cutoff=10.0)
                out["recomputed_ipsae"] = {
                    "ipsae_min": round(float(recomp["ipsae_min"]), 6),
                    "t_to_b": round(float(recomp["t_to_b"]), 6),
                    "b_to_t": round(float(recomp["b_to_t"]), 6),
                    "ipsae_max": round(float(recomp["ipsae_max"]), 6),
                }
        return out

    def _tool_memory_recall(self, args: dict[str, Any]) -> dict[str, Any]:
        jcfg = load_jev_config(self.project_root)
        return recall_sag2(
            self.memory,
            str(args["query"]),
            tag=args.get("tag"),
            target_id=str(args["target_id"]).upper() if args.get("target_id") else None,
            limit=int(args.get("limit") or 6),
            offline=bool(args.get("offline", False)),
            jev_cfg=jcfg,
        )

    def _tool_memory_read(self, args: dict[str, Any]) -> dict[str, Any]:
        return self.memory.read_concepts(list(args.get("names") or []))

    def _tool_memory_upsert(self, args: dict[str, Any]) -> dict[str, Any]:
        res = self.memory.stage_or_apply_concept(
            str(args["name"]),
            kind=str(args.get("kind") or "principle"),
            role=str(args.get("role") or "plain"),
            when_to_read=str(args.get("when_to_read") or ""),
            content=str(args.get("content") or ""),
            kb_path=str(args.get("kb_path") or "") if args.get("kb_path") is not None else None,
            target_id=str(args["target_id"]).upper() if args.get("target_id") else None,
            tags=args.get("tags"),
            evidence=args.get("evidence"),
            append_content=bool(args.get("append_content", False)),
            tool_guard=args.get("tool_guard") if isinstance(args.get("tool_guard"), dict) else None,
            sensor_hook=args.get("sensor_hook") if isinstance(args.get("sensor_hook"), dict) else None,
            policy_trigger=args.get("policy_trigger") if isinstance(args.get("policy_trigger"), dict) else None,
            require_approval=args.get("require_approval"),
            rationale=str(args.get("rationale") or ""),
        )
        return {"ok": True, **res}

    def _tool_rsi_online_step(self, args: dict[str, Any]) -> dict[str, Any]:
        return run_online_rsi_cycle(
            self.store,
            root_dir=self.root,
            memory_store=self.memory,
            tokens_total=int(args.get("tokens_total") or 0),
        )

    def _tool_rsi_sandbox_eval(self, args: dict[str, Any]) -> dict[str, Any]:
        patch_files = dict(args.get("patch_files") or {})
        before_m = {str(k): float(v) for k, v in (args.get("before_metrics") or {}).items()}
        after_m = {str(k): float(v) for k, v in (args.get("after_metrics") or {}).items()}

        def _apply_patch(wt: Path) -> dict[str, Any]:
            written = []
            for rel, content in patch_files.items():
                dst = (wt / rel).resolve()
                if not dst.is_relative_to(wt.resolve()):
                    raise ValueError(f"Unsafe patch path outside worktree: {rel}")
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(str(content), encoding="utf-8")
                written.append(rel)
            return {"files": written}

        vdir = ensure_vault_initialized(self.project_root)
        return run_sandboxed_rsi_experiment(
            self.project_root,
            self.store,
            patch_fn=_apply_patch,
            pytest_targets=[str(t) for t in (args.get("pytest_targets") or [])],
            ab_eval_fn=lambda _wt: {**evaluate_pareto_ab(before_m, after_m), "before": before_m, "after": after_m},
            trigger_metric=str(args["trigger_metric"]),
            hypothesis=str(args.get("hypothesis") or ""),
            category=str(args.get("category") or "code_patch"),
            parent_proposal_id=args.get("parent_proposal_id"),
            target_id=str(args["target_id"]).upper() if args.get("target_id") else None,
            apply_merge=bool(args.get("apply_merge", False)),
            stage_for_review=True,
            memory_store=self.memory,
            vault_dir=vdir,
        )

    def _tool_wiki_query(self, args: dict[str, Any]) -> dict[str, Any]:
        vdir = ensure_vault_initialized(self.project_root)
        idx_db = resolve_wiki_index_db(self.project_root)
        action = str(args.get("action") or "search").lower()
        if action == "tree":
            idx = WikiIndex(idx_db)
            sync = idx.sync(vdir)
            notes = list_vault_notes(vdir, folder=args.get("folder"))
            return {"ok": True, "vault_dir": str(vdir), "sync": sync, "notes": notes}
        if action == "read":
            note = read_vault_note(
                vdir,
                str(args.get("path") or "index.md"),
                start_line=args.get("start_line"),
                end_line=args.get("end_line"),
            )
            idx = WikiIndex(idx_db)
            idx.sync(vdir)
            return {"ok": True, "note": note, "links": idx.get_links(note["path"])}
        if action == "links":
            idx = WikiIndex(idx_db)
            idx.sync(vdir)
            return {"ok": True, **idx.get_links(str(args.get("path") or "index.md"))}
        jcfg = load_jev_config(self.project_root)
        return search_sag_wiki(
            vdir,
            idx_db,
            str(args.get("query") or ""),
            target_id=str(args["target_id"]).upper() if args.get("target_id") else None,
            note_type=args.get("note_type"),
            tag=args.get("tag"),
            max_hops=int(args.get("max_hops") or 2),
            limit=int(args.get("limit") or 8),
            offline=bool(args.get("offline", False)),
            jev_cfg=jcfg,
        )

    def _tool_wiki_write(self, args: dict[str, Any]) -> dict[str, Any]:
        vdir = ensure_vault_initialized(self.project_root)
        idx_db = resolve_wiki_index_db(self.project_root)
        note = write_or_append_note(
            vdir,
            str(args["path"]),
            title=args.get("title"),
            content=str(args.get("content") or ""),
            frontmatter=args.get("frontmatter") if isinstance(args.get("frontmatter"), dict) else None,
            section=args.get("section"),
            append=bool(args.get("append", False)),
            log_entry=args.get("log_entry"),
        )
        sync = WikiIndex(idx_db).sync(vdir)
        return {"ok": True, "note": note, "sync": sync}

    def _tool_evolution_review(self, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args["action"]).lower()
        if action == "list_reviews":
            return {"ok": True, "reviews": self.memory.list_reviews(status=str(args.get("status") or "pending"))}
        if action == "list_agendas":
            return {"ok": True, "agendas": self.memory.list_agendas(status=str(args.get("agenda_status") or "OPEN"))}
        if action == "engine_scorecards":
            return {
                "ok": True,
                "policy": load_strategy_policy(self.store),
                "engines": compute_engine_scorecards(self.store),
            }
        if action == "list_archive":
            return {"ok": True, "archive": list_archive(self.store, status=args.get("status"))}
        if action == "propose_policy_shift":
            return apply_or_stage_policy_shift(
                self.store,
                dict(args.get("policy_patch") or {}),
                memory_store=self.memory,
                rationale=str(args.get("rationale") or ""),
                require_approval=args.get("require_approval"),
                wiki_ref=args.get("wiki_ref"),
            )
        if action == "update_agenda":
            updated = self.memory.update_agenda(
                str(args["agenda_id"]),
                status=args.get("agenda_status"),
                wiki_ref=args.get("wiki_ref"),
            )
            return {"ok": updated is not None, "agenda": updated}
        if action == "approve":
            return resolve_review_approve(
                self.project_root,
                self.store,
                self.memory,
                snapshot_id=int(args["snapshot_id"]) if args.get("snapshot_id") is not None else None,
                approve_all=bool(args.get("approve_all", False)),
            )
        if action == "rollback":
            return resolve_review_rollback(self.store, self.memory, int(args["snapshot_id"]))
        raise ValueError(f"Unsupported evolution_review action: {action}")
