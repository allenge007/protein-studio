"""Unified CLI entrypoint (`pdesign` / `python -m src.cli`) for the Pi-native protein design agent."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import time
from typing import Any

from src.compute import build_compute_backend
from src.core import FlywheelStore, configure_ring_logger, enforce_disk_quota, load_local_settings
from src.memory import (
    MemoryStore,
    bootstrap_protein_memory,
    evaluate_tool_guard,
    load_jev_config,
    process_sensor_event,
    recall_sag2,
)
from src.rsi import (
    apply_or_stage_policy_shift,
    evaluate_offline_rsi_triggers,
    list_archive,
    load_strategy_policy,
    resolve_review_approve,
    resolve_review_rollback,
    run_online_rsi_cycle,
)
from src.wiki import (
    WikiIndex,
    ensure_vault_initialized,
    list_vault_notes,
    read_vault_note,
    resolve_wiki_index_db,
    search_sag_wiki,
    write_or_append_note,
)
from src.worker import DualEngineWorkGenerator, FlywheelRunner, RunnerConfig, make_official_esmfold2_digest_fn
from src.worker.engine_registry import compute_engine_scorecards


def _probe_compact_cluster_status(project: Path) -> dict[str, Any]:
    """Fast, read-only, non-blocking compute-hub summary for CLI & Pi `research_status`."""
    try:
        from src.compute.hub_client import ComputeHubClient

        local_cfg = load_local_settings(project)
        client = ComputeHubClient(
            base_url=local_cfg["compute_hub_url"],
            token_file=local_cfg.get("compute_hub_token_file") or None,
            timeout=2.5,
        )
        if not client.is_reachable():
            return {"hub_reachable": False, "total_gpus": 0, "free_eligible_gpus": 0, "ready_envs": [], "pools": []}

        gpus: list[dict[str, Any]] = []
        try:
            gpus = client.list_gpus(refresh=False)
        except Exception:
            gpus = []
        if not gpus:
            try:
                gpus = client.list_gpus(provider_id="rtai", refresh=False)
            except Exception:
                gpus = []

        real_gpus = [g for g in gpus if isinstance(g, dict) and float(g.get("total_vram_gb") or 0.0) > 0.0]
        free_elig = 0
        for g in real_gpus:
            if g.get("eligible") is False or g.get("disk_hold"):
                continue
            status = str(g.get("status") or "").upper()
            avail = float(g.get("available_vram_gb") or g.get("free_vram_gb") or 0.0)
            if status in {"FREE", "PARTIAL"} and avail >= 17.0:
                free_elig += 1

        pools_out: list[dict[str, Any]] = []
        try:
            raw_pools = client.list_pools()
            pool_list = raw_pools if isinstance(raw_pools, list) else list(raw_pools.get("pools") or [])
            for p in pool_list:
                if isinstance(p, dict):
                    pools_out.append({
                        "provider_id": p.get("provider_id"),
                        "pool_kind": p.get("pool_kind"),
                        "mode": p.get("mode"),
                        "connected": bool(p.get("connected")),
                    })
        except Exception:
            pools_out = []

        ready_envs: list[str] = []
        try:
            envs_doc = client.list_envs()
            ready_envs = sorted(
                {
                    str(h.get("env_id"))
                    for h in (envs_doc.get("health") or [])
                    if isinstance(h, dict) and str(h.get("status") or "").upper() == "READY" and h.get("env_id")
                }
            )
        except Exception:
            ready_envs = []

        return {
            "hub_reachable": True,
            "total_gpus": len(real_gpus),
            "free_eligible_gpus": free_elig,
            "ready_envs": ready_envs,
            "pools": pools_out,
        }
    except Exception:
        return {"hub_reachable": False, "total_gpus": 0, "free_eligible_gpus": 0, "ready_envs": [], "pools": []}


def build_status_summary(
    project: Path,
    store: FlywheelStore,
    mem: MemoryStore,
    *,
    include_cluster: bool = True,
) -> dict[str, Any]:
    targets = store.query_all(
        """
        SELECT t.target_id, t.molecule_type, t.calibrated_vram_gb, t.ctrl_ipsae_min,
               (SELECT MAX(p.ipsae_min) FROM predictions p JOIN candidates c ON p.candidate_id=c.candidate_id WHERE c.target_id=t.target_id AND c.t0_pass=1) AS best_single,
               (SELECT MAX(mn) FROM (
                    SELECT MIN(seed_val) AS mn, COUNT(*) AS ns
                    FROM (
                        SELECT c.seq_sha256, p.seed, MAX(p.ipsae_min) AS seed_val
                        FROM predictions p
                        JOIN candidates c ON p.candidate_id=c.candidate_id
                        WHERE c.target_id=t.target_id AND c.t0_pass=1
                          AND p.ipsae_min IS NOT NULL AND p.seed IN (42, 43, 44, 45, 46)
                        GROUP BY c.seq_sha256, p.seed
                    )
                    GROUP BY seq_sha256
                    HAVING ns >= 5
               )) AS best_floor,
               (SELECT MAX(mn) FROM (
                    SELECT MIN(seed_val) AS mn, COUNT(*) AS ns
                    FROM (
                        SELECT c.seq_sha256, p.seed, MAX(p.ipsae_min) AS seed_val
                        FROM predictions p
                        JOIN candidates c ON p.candidate_id=c.candidate_id
                        WHERE c.target_id=t.target_id AND c.t0_pass=1
                          AND p.ipsae_min IS NOT NULL AND p.seed IN (42, 43, 44, 45, 46)
                        GROUP BY c.seq_sha256, p.seed
                    )
                    GROUP BY seq_sha256
                    HAVING ns >= 2 AND ns < 5
               )) AS best_partial_floor,
               (SELECT COUNT(*) FROM arms a WHERE a.target_id=t.target_id AND a.status='ACTIVE') AS active_arms,
               (SELECT COUNT(*) FROM candidates c WHERE c.target_id=t.target_id) AS candidates,
               (SELECT COUNT(DISTINCT c.seq_sha256) FROM candidates c WHERE c.target_id=t.target_id AND c.t0_pass=1) AS unique_sequences
        FROM targets t ORDER BY COALESCE(best_floor, best_partial_floor, best_single, 0.0) DESC, t.target_id
        """
    )
    for t in targets:
        best = t.get("best_floor") or t.get("best_partial_floor") or t.get("best_single")
        ctrl = t.get("ctrl_ipsae_min")
        t["best_single"] = round(float(t["best_single"]), 4) if t.get("best_single") is not None else None
        t["best_floor"] = round(float(t["best_floor"]), 4) if t.get("best_floor") is not None else None
        t["best_partial_floor"] = round(float(t["best_partial_floor"]), 4) if t.get("best_partial_floor") is not None else None
        t["ctrl_ratio"] = round(float(best) / float(ctrl), 3) if (best and ctrl) else None
    counts = {
        "candidates": store.query_all("SELECT COUNT(*) AS n FROM candidates")[0]["n"],
        "unique_sequences": store.query_all("SELECT COUNT(*) AS n FROM (SELECT DISTINCT target_id, seq_sha256 FROM candidates WHERE t0_pass=1)")[0]["n"],
        "l0_keep": store.query_all("SELECT COUNT(*) AS n FROM candidates WHERE retention_tier='L0_KEEP'")[0]["n"],
        "predictions": store.query_all("SELECT COUNT(*) AS n FROM predictions")[0]["n"],
        "active_arms": store.query_all("SELECT COUNT(*) AS n FROM arms WHERE status='ACTIVE'")[0]["n"],
        "queued_jobs": store.query_all("SELECT COUNT(*) AS n FROM gpu_jobs WHERE status='QUEUED'")[0]["n"],
        "running_jobs": store.query_all("SELECT COUNT(*) AS n FROM gpu_jobs WHERE status='RUNNING'")[0]["n"],
        "succeeded_jobs": store.query_all("SELECT COUNT(*) AS n FROM gpu_jobs WHERE status='SUCCEEDED'")[0]["n"],
        "failed_jobs": store.query_all("SELECT COUNT(*) AS n FROM gpu_jobs WHERE status='FAILED'")[0]["n"],
    }
    res: dict[str, Any] = {
        "project": str(project),
        "counts": counts,
        "disk_hold": store.get_flag("disk_hold", {"active": False}),
        "targets": targets,
        "memory": mem.overview()["counts"],
        "strategy_policy": load_strategy_policy(store),
        "offline_rsi_triggers": evaluate_offline_rsi_triggers(store),
    }
    if include_cluster:
        res["cluster"] = _probe_compact_cluster_status(project)
    return res


def _sync_worker_runtime_settings(
    project: Path,
    runner: FlywheelRunner,
    *,
    cli_max_concurrent: int | None,
    cli_interval_sec: float | None,
    cur_interval_sec: float,
) -> tuple[float, dict[str, Any] | None]:
    """Hot-reload worker.max_concurrent and worker.interval_sec from configs/local/settings.yaml."""
    if cli_max_concurrent is not None and cli_interval_sec is not None:
        return cur_interval_sec, None
    try:
        live_cfg = load_local_settings(project)
    except Exception:
        return cur_interval_sec, None
    changes: dict[str, Any] = {}
    if cli_max_concurrent is None:
        new_mc = int(live_cfg["worker"]["max_concurrent"])
        if int(runner.config.max_concurrent) != new_mc:
            changes["max_concurrent"] = {"old": int(runner.config.max_concurrent), "new": new_mc}
            runner.config.max_concurrent = new_mc
    new_iv = cur_interval_sec
    if cli_interval_sec is None:
        cand_iv = float(live_cfg["worker"]["interval_sec"])
        if abs(cand_iv - cur_interval_sec) > 1e-6:
            changes["interval_sec"] = {"old": cur_interval_sec, "new": cand_iv}
            new_iv = cand_iv
    return new_iv, (changes or None)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="pdesign", description="Pi-native Protein Design Autonomous Research CLI")
    p.add_argument("--project", type=Path, default=Path.cwd())
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show compact 7-target research, queue, and Horon memory status")

    el = sub.add_parser("elites", help="Show MAP-Elites cluster leaders for a target")
    el.add_argument("target_id")
    el.add_argument("--limit", type=int, default=20)

    imps = sub.add_parser("import-seeds", help="Import standardized seed catalog into flywheel.sqlite")
    imps.add_argument("--csv", type=Path, required=True)
    imps.add_argument("--predictions-json", type=Path, default=None)
    imps.add_argument("--no-enqueue-unscored", action="store_true")
    imps.add_argument("--batch-size", type=int, default=6)
    imps.add_argument("--reset", action="store_true")

    wk = sub.add_parser("worker", help="Run zero-LLM background GPU flywheel worker")
    wk.add_argument("--dry-run", action="store_true")
    wk.add_argument("--max-cycles", type=int, default=1)
    wk.add_argument("--interval-sec", type=float, default=None)
    wk.add_argument("--max-concurrent", type=int, default=None)
    wk.add_argument("--rsi-every", type=int, default=8)
    wk.add_argument("--daemon", action="store_true")

    dr = sub.add_parser("director", help="Event-driven, budget-bounded Pi Research Director autopilot")
    dr.add_argument("--status", action="store_true", help="Show 0-Token watermark gate status and recent director runs")
    dr.add_argument("--dry-run", action="store_true", help="Evaluate gate and preview delta brief without invoking Pi")
    dr.add_argument("--once", action="store_true", help="Run at most one bounded Pi turn if gate opens")
    dr.add_argument("--force", action="store_true", help="Bypass cooldown/delta gate for a single manual director turn")
    dr.add_argument("--daemon", action="store_true", help="Run background 0-Token watermark watcher loop")
    dr.add_argument("--interval-sec", type=float, default=120.0, help="Seconds between 0-Token watermark checks in daemon mode")
    dr.add_argument("--max-cycles", type=int, default=0)

    rs = sub.add_parser("rsi", help="Run online RSI step or check offline RSI triggers")
    rs.add_argument("action", choices=["online", "triggers"])

    mem_p = sub.add_parser("memory", help="Operate Horon executable memory & SAG2(JEV) recall")
    mem_sub = mem_p.add_subparsers(dest="mem_cmd", required=True)
    mem_sub.add_parser("bootstrap")
    mem_sub.add_parser("status")
    mem_rec = mem_sub.add_parser("recall")
    mem_rec.add_argument("query")
    mem_rec.add_argument("--tag", default=None)
    mem_rec.add_argument("--target", default=None)
    mem_rec.add_argument("--limit", type=int, default=6)
    mem_rec.add_argument("--offline", action="store_true")
    mem_rd = mem_sub.add_parser("read")
    mem_rd.add_argument("names", nargs="+")
    mem_gd = mem_sub.add_parser("guard")
    mem_gd.add_argument("tool")
    mem_gd.add_argument("args_json")
    mem_sn = mem_sub.add_parser("sense")
    mem_sn.add_argument("event_type", choices=["user_message", "tool_call", "tool_result", "eval_settled", "rsi_tick", "failure_burst", "arm_stagnant"])
    mem_sn.add_argument("payload")
    mem_sn.add_argument("--tool", default=None)
    mem_sn.add_argument("--offline", action="store_true")

    rev_p = sub.add_parser("review", help="Human-in-the-loop Review Commit queue, RSI agendas, dynamic policy, and engine scorecards")
    rev_sub = rev_p.add_subparsers(dest="rev_cmd", required=True)
    rev_ls = rev_sub.add_parser("list")
    rev_ls.add_argument("--status", default="pending")
    rev_ap = rev_sub.add_parser("approve")
    rev_ap.add_argument("snapshot_id", nargs="?", type=int, default=None)
    rev_ap.add_argument("--all", dest="approve_all", action="store_true")
    rev_ap.add_argument("--git-commit", action="store_true")
    rev_rb = rev_sub.add_parser("rollback")
    rev_rb.add_argument("snapshot_id", type=int)
    rev_ag = rev_sub.add_parser("agendas")
    rev_ag.add_argument("--status", default="OPEN")
    rev_sub.add_parser("policy")
    rev_sub.add_parser("engines")
    rev_sub.add_parser("archive")

    wiki_p = sub.add_parser("wiki", help="Operate Obsidian-compatible Markdown research vault & SAG2-Wiki multi-hop search")
    wiki_sub = wiki_p.add_subparsers(dest="wiki_cmd", required=True)
    wiki_sub.add_parser("init")
    wiki_tr = wiki_sub.add_parser("tree")
    wiki_tr.add_argument("--folder", default=None)
    wiki_sc = wiki_sub.add_parser("search")
    wiki_sc.add_argument("query")
    wiki_sc.add_argument("--target", default=None)
    wiki_sc.add_argument("--type", dest="note_type", default=None)
    wiki_sc.add_argument("--hops", type=int, default=2)
    wiki_sc.add_argument("--limit", type=int, default=8)
    wiki_sc.add_argument("--offline", action="store_true")
    wiki_rd = wiki_sub.add_parser("read")
    wiki_rd.add_argument("path")
    wiki_rd.add_argument("--start", type=int, default=None)
    wiki_rd.add_argument("--end", type=int, default=None)
    wiki_lk = wiki_sub.add_parser("links")
    wiki_lk.add_argument("path")

    sub.add_parser("gc", help="Enforce 4-tier disk quota (10 GB soft / 20 GB hard)")

    bf = sub.add_parser("backfill-clusters", help="Idempotently backfill NULL cluster_id labels without erasing existing labels")
    bf.add_argument("--batch-size", type=int, default=200)

    ha = sub.add_parser("halt-arm", help="Safely halt new generation on an arm (optionally draining in-flight eval jobs)")
    ha.add_argument("arm_id")
    ha.add_argument("--drain", action="store_true", help="Keep arm ACTIVE with generation_halted=true until in-flight evals finish")
    ha.add_argument("--reason", default="MANUAL_GENERATION_HALT")

    dash = sub.add_parser("dashboard", help="Serve lightweight read-only Flywheel + Memory dashboard")
    dash.add_argument("--host", default="127.0.0.1")
    dash.add_argument("--port", type=int, default=8765)

    sub.add_parser("mcp", help="Run stdlib JSON-RPC 2.0 MCP stdio server for Pi / agents")

    args = p.parse_args(argv)
    project = args.project.resolve()
    root = project / "runs/_flywheel"
    db_path = root / "flywheel.sqlite"
    mem_path = root / "memory.sqlite"

    if args.cmd == "import-seeds" and args.reset:
        for suffix in ("", "-wal", "-shm"):
            fp = Path(str(db_path) + suffix)
            if fp.exists():
                fp.unlink()

    if args.cmd == "mcp":
        from src.mcp_server import run_stdio_server
        run_stdio_server(project)
        return

    if args.cmd == "worker" and args.dry_run:
        ro_store = FlywheelStore(db_path, read_only=True) if db_path.is_file() else None
        if ro_store is None:
            print(json.dumps({"dry_run": True, "error": f"Database not found: {db_path}"}, indent=2, ensure_ascii=False))
            return
        local_cfg = load_local_settings(project)
        eff_max_concurrent = (
            int(args.max_concurrent)
            if args.max_concurrent is not None
            else int(local_cfg["worker"]["max_concurrent"])
        )
        backend = build_compute_backend(project, ro_store)
        runner = FlywheelRunner(
            ro_store,
            backend,
            generator=None,
            config=RunnerConfig(root_dir=root, max_concurrent=eff_max_concurrent),
        )
        res = runner.tick(dry_run=True)
        print(json.dumps({"reconcile": {"skipped": True, "reason": "dry_run"}, "tick": res}, indent=2, ensure_ascii=False))
        return

    store = FlywheelStore(db_path)
    mem = MemoryStore(mem_path)

    if args.cmd == "status":
        print(json.dumps(build_status_summary(project, store, mem), indent=2, ensure_ascii=False))
    elif args.cmd == "elites":
        print(json.dumps(store.map_elites_grid(args.target_id.upper(), limit_clusters=args.limit), indent=2, ensure_ascii=False))
    elif args.cmd == "import-seeds":
        shared_root = project / "runs/_shared_targets"
        preds = json.loads(args.predictions_json.read_text(encoding="utf-8")) if args.predictions_json and args.predictions_json.is_file() else None
        digest_fn = make_official_esmfold2_digest_fn(project, shared_root)
        res = store.import_seed_catalog(
            args.csv.resolve(),
            shared_root=shared_root,
            predictions_by_seed_id=preds,
            protocol_digest_fn=digest_fn,
            enqueue_unscored=not args.no_enqueue_unscored,
            batch_size=args.batch_size,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "gc":
        print(json.dumps(enforce_disk_quota(root, store), indent=2, ensure_ascii=False))
    elif args.cmd == "backfill-clusters":
        from src.core.clustering import backfill_missing_cluster_ids

        print(json.dumps(backfill_missing_cluster_ids(store, batch_size=args.batch_size), indent=2, ensure_ascii=False))
    elif args.cmd == "halt-arm":
        rows = store.query_all("SELECT * FROM arms WHERE arm_id=?", (args.arm_id,))
        if not rows:
            print(json.dumps({"ok": False, "error": f"Arm not found: {args.arm_id}"}, ensure_ascii=False))
            return
        arm = rows[0]
        try:
            recipe = json.loads(arm.get("recipe_json") or "{}")
        except json.JSONDecodeError:
            recipe = {}
        recipe["generation_halted"] = True
        recipe["halt_reason"] = str(args.reason)
        updates: dict[str, Any] = {"recipe_json": json.dumps(recipe, ensure_ascii=False)}
        if not args.drain:
            recipe["converged_reason"] = str(args.reason)
            updates["recipe_json"] = json.dumps(recipe, ensure_ascii=False)
            updates["status"] = "CONVERGED"
        with store.transaction() as db:
            cur_a = db.execute("SELECT status, round_idx, target_id FROM arms WHERE arm_id=?", (args.arm_id,)).fetchone()
            store.update_arm_locked(db, args.arm_id, **updates)
            if not args.drain and cur_a is not None and str(cur_a["status"]).upper() == "ACTIVE":
                store.record_rsi_event(
                    layer="L3A_ONLINE",
                    target_id=cur_a["target_id"],
                    trigger_metric="manual_halt_arm",
                    before={"arm_id": args.arm_id, "status": "ACTIVE", "round_idx": cur_a["round_idx"]},
                    after={"arm_id": args.arm_id, "status": "CONVERGED", "reason": str(args.reason)},
                    verification_status="APPLIED",
                    db=db,
                )
        print(json.dumps({"ok": True, "arm_id": args.arm_id, "drain": bool(args.drain), "status": updates.get("status", arm["status"]), "reason": args.reason}, indent=2, ensure_ascii=False))
    elif args.cmd == "rsi":
        if args.action == "online":
            print(json.dumps(run_online_rsi_cycle(store, root_dir=root, memory_store=mem), indent=2, ensure_ascii=False))
        else:
            print(json.dumps(evaluate_offline_rsi_triggers(store), indent=2, ensure_ascii=False))
    elif args.cmd == "memory":
        if args.mem_cmd == "bootstrap":
            print(json.dumps(bootstrap_protein_memory(mem), indent=2, ensure_ascii=False))
        elif args.mem_cmd == "status":
            print(json.dumps(mem.overview(), indent=2, ensure_ascii=False))
        elif args.mem_cmd == "recall":
            jcfg = load_jev_config(project)
            res = recall_sag2(
                mem,
                args.query,
                tag=args.tag,
                target_id=args.target.upper() if args.target else None,
                limit=args.limit,
                offline=args.offline,
                jev_cfg=jcfg,
            )
            print(json.dumps(res, indent=2, ensure_ascii=False))
        elif args.mem_cmd == "read":
            print(json.dumps(mem.read_concepts(args.names), indent=2, ensure_ascii=False))
        elif args.mem_cmd == "guard":
            try:
                parsed = json.loads(args.args_json)
            except json.JSONDecodeError:
                parsed = args.args_json
            print(json.dumps(evaluate_tool_guard(mem, args.tool, parsed), indent=2, ensure_ascii=False))
        elif args.mem_cmd == "sense":
            jcfg = load_jev_config(project)
            lit = process_sensor_event(mem, args.event_type, args.payload, tool_name=args.tool, jev_cfg=jcfg, use_jev=not args.offline)
            print(json.dumps({"lit": lit}, indent=2, ensure_ascii=False))
    elif args.cmd == "review":
        if args.rev_cmd == "list":
            print(json.dumps({"reviews": mem.list_reviews(status=args.status)}, indent=2, ensure_ascii=False))
        elif args.rev_cmd == "approve":
            res = resolve_review_approve(
                project, store, mem,
                snapshot_id=args.snapshot_id,
                approve_all=bool(args.approve_all),
                git_commit_l3b=bool(args.git_commit),
            )
            print(json.dumps(res, indent=2, ensure_ascii=False))
        elif args.rev_cmd == "rollback":
            print(json.dumps(resolve_review_rollback(store, mem, int(args.snapshot_id)), indent=2, ensure_ascii=False))
        elif args.rev_cmd == "agendas":
            print(json.dumps({"agendas": mem.list_agendas(status=args.status)}, indent=2, ensure_ascii=False))
        elif args.rev_cmd == "policy":
            print(json.dumps(load_strategy_policy(store), indent=2, ensure_ascii=False))
        elif args.rev_cmd == "engines":
            print(json.dumps({"engines": compute_engine_scorecards(store)}, indent=2, ensure_ascii=False))
        elif args.rev_cmd == "archive":
            print(json.dumps({"archive": list_archive(store)}, indent=2, ensure_ascii=False))
    elif args.cmd == "wiki":
        vdir = ensure_vault_initialized(project)
        idx_db = resolve_wiki_index_db(project)
        if args.wiki_cmd == "init":
            sync = WikiIndex(idx_db).sync(vdir)
            print(json.dumps({"vault_dir": str(vdir), "sync": sync}, indent=2, ensure_ascii=False))
        elif args.wiki_cmd == "tree":
            sync = WikiIndex(idx_db).sync(vdir)
            print(json.dumps({"vault_dir": str(vdir), "sync": sync, "notes": list_vault_notes(vdir, folder=args.folder)}, indent=2, ensure_ascii=False))
        elif args.wiki_cmd == "search":
            jcfg = load_jev_config(project)
            res = search_sag_wiki(
                vdir, idx_db, args.query,
                target_id=args.target.upper() if args.target else None,
                note_type=args.note_type,
                max_hops=int(args.hops),
                limit=int(args.limit),
                offline=bool(args.offline),
                jev_cfg=jcfg,
            )
            print(json.dumps(res, indent=2, ensure_ascii=False))
        elif args.wiki_cmd == "read":
            note = read_vault_note(vdir, args.path, start_line=args.start, end_line=args.end)
            idx = WikiIndex(idx_db)
            idx.sync(vdir)
            print(json.dumps({"note": note, "links": idx.get_links(note["path"])}, indent=2, ensure_ascii=False))
        elif args.wiki_cmd == "links":
            idx = WikiIndex(idx_db)
            idx.sync(vdir)
            print(json.dumps(idx.get_links(args.path), indent=2, ensure_ascii=False))
    elif args.cmd == "dashboard":
        from src.dashboard import create_dashboard_server
        srv = create_dashboard_server(project, host=args.host, port=args.port)
        print(f"Serving Protein Design Dashboard on http://{args.host}:{args.port} (lite: /lite)", flush=True)
        srv.serve_forever()
    elif args.cmd == "director":
        from src.director import evaluate_wake_gate, run_director_daemon, run_director_once

        if args.daemon:
            run_director_daemon(
                project,
                check_interval_sec=float(args.interval_sec),
                max_cycles=int(args.max_cycles),
            )
            return
        if args.status:
            gate = evaluate_wake_gate(project, store, mem)
            print(
                json.dumps(
                    {"gate": gate, "runs": store.list_director_runs(limit=12)},
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return
        res = run_director_once(
            project,
            store,
            mem,
            force=bool(args.force),
            dry_run=bool(args.dry_run or not (args.once or args.force)),
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "worker":
        logger = configure_ring_logger(root / "logs", "worker")
        local_cfg = load_local_settings(project)
        eff_max_concurrent = (
            int(args.max_concurrent)
            if args.max_concurrent is not None
            else int(local_cfg["worker"]["max_concurrent"])
        )
        eff_interval_sec = (
            float(args.interval_sec)
            if args.interval_sec is not None
            else float(local_cfg["worker"]["interval_sec"])
        )
        backend = build_compute_backend(project, store)
        generator = DualEngineWorkGenerator(project_root=project)
        runner = FlywheelRunner(
            store,
            backend,
            generator=generator,
            config=RunnerConfig(root_dir=root, max_concurrent=eff_max_concurrent),
        )
        reconcile = runner.reconcile_on_startup()
        stop_flag = False

        def _stop(_sig, _frame):
            nonlocal stop_flag
            stop_flag = True

        signal.signal(signal.SIGTERM, _stop)
        signal.signal(signal.SIGINT, _stop)

        cycle = 0
        max_cycles = 0 if args.daemon else int(args.max_cycles)
        print(json.dumps({"startup_reconcile": reconcile}, ensure_ascii=False), flush=True)
        while not stop_flag:
            cycle += 1
            eff_interval_sec, reloaded_cfg = _sync_worker_runtime_settings(
                project,
                runner,
                cli_max_concurrent=args.max_concurrent,
                cli_interval_sec=args.interval_sec,
                cur_interval_sec=eff_interval_sec,
            )
            if reloaded_cfg:
                print(json.dumps({"cycle": cycle, "settings_reloaded": reloaded_cfg}, ensure_ascii=False), flush=True)
            try:
                tick_res = runner.tick()
                print(json.dumps({"cycle": cycle, **tick_res}, ensure_ascii=False), flush=True)
                if args.rsi_every > 0 and (cycle % args.rsi_every == 0 or tick_res.get("settled", 0) > 0):
                    rsi_res = run_online_rsi_cycle(store, root_dir=root, memory_store=mem)
                    print(json.dumps({"cycle": cycle, "rsi": rsi_res}, ensure_ascii=False), flush=True)
            except Exception as exc:
                logger.error("worker cycle %d failed: %s", cycle, exc, exc_info=True)
                print(json.dumps({"cycle": cycle, "error": str(exc)}, ensure_ascii=False), flush=True)
            if max_cycles > 0 and cycle >= max_cycles:
                break
            if not args.daemon:
                rem_arms = store.query_all("SELECT 1 FROM arms WHERE status='ACTIVE' LIMIT 1")
                rem_jobs = store.query_all("SELECT 1 FROM gpu_jobs WHERE status IN ('QUEUED','DISPATCHING','RUNNING') LIMIT 1")
                if not rem_arms and not rem_jobs:
                    break
            sleep_left = max(1.0, float(eff_interval_sec))
            while sleep_left > 0.0 and not stop_flag:
                time.sleep(min(1.0, sleep_left))
                sleep_left -= 1.0


if __name__ == "__main__":
    main()
