"""Lightweight zero-orchestration read-only HTTP server for Flywheel + Horon Memory + Studio vNext UI."""
from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

from src.cli import build_status_summary
from src.core import (
    FlywheelStore,
    dir_bytes,
    load_local_settings,
    public_local_settings,
    save_local_settings,
)
from src.memory import MemoryStore, load_jev_config, recall_sag2
from src.rsi import (
    apply_or_stage_policy_shift,
    evaluate_offline_rsi_triggers,
    list_archive,
    load_strategy_policy,
    resolve_review_approve,
    resolve_review_rollback,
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
from src.worker.engine_registry import compute_engine_scorecards

_LITE_HTML = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>Protein Design vNext · Lite</title>
<style>
:root{--bg:#fafafa;--card:#fff;--fg:#111827;--muted:#6b7280;--line:#e5e7eb;--accent:#111827}
*{box-sizing:border-box} body{font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text",sans-serif;max-width:1180px;margin:24px auto;padding:0 18px;color:var(--fg);background:var(--bg);font-size:13px;line-height:1.5}
header{display:flex;justify-content:space-between;align-items:baseline;border-bottom:1px solid var(--line);padding-bottom:10px;margin-bottom:18px}
h1{font-size:18px;font-weight:600;margin:0} h2{font-size:14px;font-weight:600;margin:20px 0 8px}
.muted{color:var(--muted)} .grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:18px}
.card{background:var(--card);border:1px solid var(--line);padding:12px 14px;border-radius:8px}
.num{font-size:20px;font-weight:700;margin-top:4px}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);margin-bottom:16px}
th,td{border-bottom:1px solid var(--line);padding:7px 10px;text-align:left;vertical-align:top}
th{background:#f3f4f6;font-weight:600;font-size:12px;color:#374151}
.pill{display:inline-block;padding:1px 7px;border-radius:999px;font-size:11px;border:1px solid var(--line);background:#f9fafb}
.bar{display:flex;gap:8px;margin-bottom:10px} input{flex:1;padding:7px 10px;border:1px solid var(--line);border-radius:6px;font-size:13px}
button{padding:7px 14px;border:1px solid var(--accent);background:var(--accent);color:#fff;border-radius:6px;cursor:pointer;font-size:12px}
a{color:#2563eb;text-decoration:none}
</style></head><body>
<header><h1>Protein Design Agent · Lite</h1><span class="muted"><a href="/">返回完整 Studio 工作台 →</a></span></header>
<div id="cards" class="grid"></div>
<h2>七赛道基线与 MAP-Elites 进度</h2><table id="targets"></table>
<h2>研究臂（Arms）</h2><table id="arms"></table>
<h2>Horon 可执行记忆与 SAG2(JEV) 召回测试</h2>
<div class="bar"><input id="q" placeholder="输入情境查询，例如：TFR1 OOM 显存 或 GLP1R 精修配方"/><button onclick="doRecall(false)">SAG2-JEV 召回</button><button style="background:#fff;color:#111" onclick="doRecall(true)">离线 BM25</button></div>
<div id="recall_out" class="muted" style="margin-bottom:10px"></div>
<table id="mem"></table>
<h2>最近 RSI 事件</h2><table id="rsi"></table>
<script>
const fmt=(v,d=4)=>typeof v==='number'&&Number.isFinite(v)?v.toFixed(d):'—';
async function refresh(){
  const [ov,arms,mem,rsi]=await Promise.all([
    fetch('/api/flywheel/overview').then(r=>r.json()),
    fetch('/api/flywheel/arms').then(r=>r.json()),
    fetch('/api/memory/overview').then(r=>r.json()),
    fetch('/api/flywheel/telemetry').then(r=>r.json())
  ]);
  const c=ov.counts, mc=mem.counts;
  document.getElementById('cards').innerHTML=`
    <div class="card"><div class="muted">种子/候选 · L0保留</div><div class="num">${c.candidates} / ${c.l0_keep}</div></div>
    <div class="card"><div class="muted">官方预测 · GPU队列</div><div class="num">${c.predictions} · ${c.queued_jobs}Q/${c.running_jobs}R</div></div>
    <div class="card"><div class="muted">Horon 概念 · 活跃守卫</div><div class="num">${mc.active}c · ${mc.active_guards}g (${mc.total_blocks}拦截)</div></div>
    <div class="card"><div class="muted">存储占用 · 熔断</div><div class="num">${ov.storage_mb} MB · ${ov.disk_hold.active?'HOLD':'OK'}</div></div>`;
  document.getElementById('targets').innerHTML='<tr><th>靶点</th><th>类型</th><th>候选</th><th>校准VRAM</th><th>天然对照</th><th>最佳单seed</th><th>最佳Floor</th><th>对照倍数</th></tr>'+
    ov.targets.map(t=>`<tr><td><b>${t.target_id}</b></td><td>${t.molecule_type}</td><td>${t.candidates}</td><td>${t.calibrated_vram_gb??'—'}G</td><td>${fmt(t.ctrl_ipsae_min)}</td><td>${fmt(t.best_single)}</td><td><b>${fmt(t.best_floor)}</b></td><td>${t.ctrl_ratio?t.ctrl_ratio+'x':'—'}</td></tr>`).join('');
  document.getElementById('arms').innerHTML='<tr><th>Arm ID</th><th>靶点</th><th>引擎</th><th>状态</th><th>轮次</th><th>Floor</th><th>GPU·h</th><th>UCB</th></tr>'+
    arms.arms.map(a=>`<tr><td>${a.arm_id}</td><td>${a.target_id}</td><td><span class="pill">${a.engine_mode}</span></td><td>${a.status}</td><td>${a.round_idx}</td><td>${fmt(a.best_floor_score)}</td><td>${fmt(a.gpu_hours_spent,2)}</td><td>${fmt(a.priority_ucb,2)}</td></tr>`).join('');
  document.getElementById('mem').innerHTML='<tr><th>概念名</th><th>角色/类型</th><th>触发书腰 (when_to_read)</th><th>命中/增益/拦截</th></tr>'+
    mem.concepts.map(x=>`<tr><td><b>${x.name}</b></td><td><span class="pill">${x.role}/${x.kind}</span></td><td>${x.when_to_read}</td><td>${x.hit_count} / ${x.help_count} / ${x.block_count}</td></tr>`).join('');
  document.getElementById('rsi').innerHTML='<tr><th>层</th><th>靶点</th><th>指标</th><th>状态</th><th>时间</th></tr>'+
    (rsi.events.length?rsi.events.map(e=>`<tr><td>${e.layer}</td><td>${e.target_id??'—'}</td><td>${e.trigger_metric}</td><td>${e.verification_status}</td><td>${e.created_at}</td></tr>`).join(''):'<tr><td colspan="5" class="muted">尚无 RSI 事件</td></tr>');
}
async function doRecall(offline){
  const q=document.getElementById('q').value.trim()||'TFR1 OOM';
  const r=await fetch('/api/memory/recall?q='+encodeURIComponent(q)+'&offline='+(offline?'1':'0')).then(x=>x.json());
  document.getElementById('recall_out').innerHTML=`引擎：<b>${r.engine}</b>${r.model?' ('+r.model+')':''} · 跳数：${r.hops} · 命中 ${r.hits.length} 条`+(r.fallback_reason?` · 回退原因：${r.fallback_reason}`:'')+
    '<br>'+r.hits.map(h=>`[${h.score} H${h.hop}] <b>${h.name}</b>: ${h.when_to_read}`).join('<br>');
}
refresh(); setInterval(refresh, 15000);
</script></body></html>"""


def _mb(n_bytes: int) -> float:
    return round(n_bytes / (1024 * 1024), 2)


def _storage_tiers(project_root: Path) -> dict[str, Any]:
    fw_root = project_root / "runs/_flywheel"
    shared_root = project_root / "runs/_shared_targets"
    db_bytes = sum(
        (fw_root / name).stat().st_size
        for name in ("flywheel.sqlite", "flywheel.sqlite-wal", "memory.sqlite", "memory.sqlite-wal")
        if (fw_root / name).is_file()
    )
    l0_bytes = dir_bytes(fw_root / "assets")
    scratch_bytes = dir_bytes(fw_root / "scratch")
    logs_bytes = dir_bytes(fw_root / "logs")
    shared_bytes = dir_bytes(shared_root)
    total_bytes = dir_bytes(fw_root)
    return {
        "total_root_mb": _mb(total_bytes),
        "db_mb": _mb(db_bytes),
        "l0_assets_mb": _mb(l0_bytes),
        "scratch_mb": _mb(scratch_bytes),
        "logs_mb": _mb(logs_bytes),
        "shared_targets_mb": _mb(shared_bytes),
        "soft_gb": 10.0,
        "hard_gb": 20.0,
    }


def build_overview_payload(project_root: Path, store: FlywheelStore, mem: MemoryStore) -> dict[str, Any]:
    summary = build_status_summary(project_root, store, mem, include_cluster=False)
    tiers = _storage_tiers(project_root)
    cif_counts = {
        r["target_id"]: {"with_cif": int(r["with_cif"]), "with_pae": int(r["with_pae"]), "l0_count": int(r["l0_count"])}
        for r in store.query_all(
            """
            SELECT target_id,
                   SUM(CASE WHEN cif_relpath IS NOT NULL AND cif_relpath != '' THEN 1 ELSE 0 END) AS with_cif,
                   SUM(CASE WHEN pae_u8_relpath IS NOT NULL AND pae_u8_relpath != '' THEN 1 ELSE 0 END) AS with_pae,
                   SUM(CASE WHEN retention_tier='L0_KEEP' THEN 1 ELSE 0 END) AS l0_count
            FROM candidates GROUP BY target_id
            """
        )
    }
    target_meta = {
        r["target_id"]: {"len_min": int(r["len_min"]), "len_max": int(r["len_max"])}
        for r in store.query_all("SELECT target_id, len_min, len_max FROM targets")
    }
    enriched_targets = []
    for t in summary["targets"]:
        extra = cif_counts.get(t["target_id"], {"with_cif": 0, "with_pae": 0, "l0_count": 0})
        meta = target_meta.get(t["target_id"], {"len_min": 40, "len_max": 150})
        enriched_targets.append({**t, **extra, **meta})
    recent_jobs = store.query_all(
        "SELECT job_id, arm_id, target_id, host, gpu_index, requested_vram_gb, observed_peak_mb, "
        "n_preds_planned, n_preds_done, status, error_summary, started_at, finished_at, payload_json "
        "FROM gpu_jobs ORDER BY rowid DESC LIMIT 30"
    )
    for j in recent_jobs:
        try:
            payload = json.loads(j.pop("payload_json", "{}") or "{}")
        except json.JSONDecodeError:
            payload = {}
        j["kind"] = payload.get("kind") or "GPU_JOB"
        j["environment"] = payload.get("environment") or ""
    return {
        **summary,
        "targets": enriched_targets,
        "storage_mb": tiers["total_root_mb"],
        "storage_tiers": tiers,
        "recent_jobs": recent_jobs,
    }


def build_candidates_payload(store: FlywheelStore, target_id: str | None, limit: int = 100) -> list[dict[str, Any]]:
    where = "WHERE c.target_id = ?" if target_id else ""
    params: tuple[Any, ...] = (target_id, limit) if target_id else (limit,)
    rows = store.query_all(
        f"""
        SELECT c.candidate_id, c.target_id, c.arm_id, c.parent_cid, c.parent_backbone_id,
               c.cluster_id, c.sequence, LENGTH(c.sequence) AS seq_len,
               c.generation_round, c.t0_pass, c.rejection_reasons, c.diagnostic_sig,
               c.retention_tier, c.cif_relpath, c.pae_u8_relpath, c.created_at,
               COUNT(p.prediction_id) AS n_seeds,
               ROUND(MIN(p.ipsae_min), 4) AS ipsae_worst,
               ROUND(AVG(p.ipsae_min), 4) AS ipsae_mean,
               ROUND(MAX(p.ipsae_min), 4) AS ipsae_best,
               ROUND(AVG(p.plddt_binder), 2) AS plddt_mean,
               ROUND(MAX(p.peak_vram_mb), 1) AS max_peak_vram_mb,
               ROUND(AVG(p.inference_sec), 1) AS avg_inference_sec
        FROM candidates c
        LEFT JOIN predictions p ON p.candidate_id = c.candidate_id AND p.ipsae_min IS NOT NULL
        {where}
        GROUP BY c.candidate_id
        ORDER BY COALESCE(MIN(p.ipsae_min), -1) DESC, COALESCE(MAX(p.ipsae_min), -1) DESC, c.candidate_id ASC
        LIMIT ?
        """,
        params,
    )
    for r in rows:
        try:
            r["rejection_reasons_list"] = json.loads(r.get("rejection_reasons") or "[]")
        except json.JSONDecodeError:
            r["rejection_reasons_list"] = []
        r["has_cif"] = bool(r.get("cif_relpath"))
        r["has_pae"] = bool(r.get("pae_u8_relpath"))
    return rows


def build_candidate_detail(store: FlywheelStore, candidate_id: str) -> dict[str, Any] | None:
    cand_rows = store.query_all("SELECT * FROM candidates WHERE candidate_id=?", (candidate_id,))
    if not cand_rows:
        return None
    cand = cand_rows[0]
    preds = store.query_all(
        """
        SELECT prediction_id, seed, tier, ipsae_min, ipsae_t_to_b, ipsae_b_to_t, ipsae_max,
               plddt_binder, plddt_complex, assembly_status, glycan_min_dist_a, clash_pairs,
               independent_delta, peak_vram_mb, inference_sec, created_at
        FROM predictions WHERE candidate_id=? ORDER BY seed ASC, created_at DESC
        """,
        (candidate_id,),
    )
    children = store.query_all(
        "SELECT candidate_id, arm_id, generation_round, retention_tier FROM candidates WHERE parent_cid=? LIMIT 20",
        (candidate_id,),
    )
    t_rows = store.query_all("SELECT * FROM targets WHERE target_id=?", (cand["target_id"],))
    target = t_rows[0] if t_rows else None
    try:
        cand["rejection_reasons_list"] = json.loads(cand.get("rejection_reasons") or "[]")
    except json.JSONDecodeError:
        cand["rejection_reasons_list"] = []
    return {
        "candidate": cand,
        "target": target,
        "predictions": preds,
        "children": children,
    }


def build_memory_overview(project_root: Path, mem: MemoryStore) -> dict[str, Any]:
    ov = mem.overview()
    concepts = mem.list_concepts(status="all", limit=150)
    with mem._connect() as db:
        transitions = [
            dict(r)
            for r in db.execute(
                """
                SELECT ct.from_concept_id, cf.name AS from_name,
                       ct.to_concept_id, ct2.name AS to_name,
                       ROUND(ct.weight, 2) AS weight
                FROM concept_transitions ct
                JOIN concepts cf ON cf.id = ct.from_concept_id
                JOIN concepts ct2 ON ct2.id = ct.to_concept_id
                ORDER BY ct.weight DESC, cf.id ASC LIMIT 120
                """
            ).fetchall()
        ]
        inhibitions = [
            dict(r)
            for r in db.execute(
                """
                SELECT i.inhibitor_concept_id AS sensor_concept_id, cs.name AS sensor_name, cs.is_active AS sensor_active,
                       i.target_concept_id AS guard_concept_id, cg.name AS guard_name
                FROM inhibitions i
                JOIN concepts cs ON cs.id = i.inhibitor_concept_id
                JOIN concepts cg ON cg.id = i.target_concept_id
                ORDER BY cg.id ASC
                """
            ).fetchall()
        ]
        composes = [
            dict(r)
            for r in db.execute(
                """
                SELECT cm.member_concept_id AS sensor_concept_id, cs.name AS sensor_name,
                       cm.parent_concept_id AS target_concept_id, ct.name AS target_name, cm.order_index
                FROM compose_members cm
                JOIN concepts cs ON cs.id = cm.member_concept_id
                JOIN concepts ct ON ct.id = cm.parent_concept_id
                ORDER BY cm.parent_concept_id ASC, cm.order_index ASC
                """
            ).fetchall()
        ]
    jcfg = load_jev_config(project_root)
    return {
        **ov,
        "concepts": concepts,
        "transitions": transitions,
        "inhibitions": inhibitions,
        "composes": composes,
        "reviews": mem.list_reviews(status="pending", limit=60),
        "agendas": mem.list_agendas(status="OPEN", limit=40),
        "jev": {
            "enabled": jcfg.enabled,
            "base_url": jcfg.base_url,
            "model": jcfg.model,
            "protocol": jcfg.protocol,
            "source": jcfg.source,
        },
    }


_CLUSTER_CACHE_LOCK = threading.Lock()
_CLUSTER_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_CLUSTER_CACHE_TTL_SEC = 10.0
_CLUSTER_STALE_FALLBACK_SEC = 120.0


def build_cluster_snapshot(project_root: Path, *, force_refresh: bool = False) -> dict[str, Any]:
    """Read-only fast snapshot of Compute-Hub / cached cluster GPUs (never executes SSH)."""
    local_cfg = load_local_settings(project_root)
    hub_url = local_cfg["compute_hub_url"]
    hub_token_file = local_cfg.get("compute_hub_token_file") or None
    cache_key = (str(Path(project_root).resolve()), str(hub_url))
    now_mono = time.monotonic()

    with _CLUSTER_CACHE_LOCK:
        cached_entry = _CLUSTER_CACHE.get(cache_key)
        if (
            not force_refresh
            and cached_entry is not None
            and (now_mono - float(cached_entry["ts"])) < _CLUSTER_CACHE_TTL_SEC
        ):
            return dict(cached_entry["payload"])

    gpus: list[dict[str, Any]] = []
    pools: list[dict[str, Any]] = []
    ready_envs: list[str] = []
    source = "offline"
    hub_reachable = False
    hub_errors: list[str] = []

    # 1. Try local compute-hub using non-blocking cached telemetry (refresh=False) and resilient timeout
    try:
        from src.compute.hub_client import ComputeHubClient

        client = ComputeHubClient(base_url=hub_url, token_file=hub_token_file, timeout=6.0)
        try:
            health_ok = bool(client.health().get("ok"))
        except Exception as exc:
            health_ok = False
            hub_errors.append(f"health: {str(exc)[-150:]}")

        if health_ok:
            hub_reachable = True
            source = "compute_hub"
            try:
                gpus = client.list_gpus(refresh=False)
            except Exception as exc:
                gpus = []
                hub_errors.append(f"list_gpus: {str(exc)[-150:]}")
            if not gpus:
                try:
                    gpus = client.list_gpus(provider_id="rtai", refresh=False)
                except Exception as exc:
                    gpus = []
                    hub_errors.append(f"list_gpus(rtai): {str(exc)[-150:]}")
            try:
                raw_pools = client.list_pools()
                pools = raw_pools if isinstance(raw_pools, list) else list(raw_pools.get("pools") or [])
            except Exception as exc:
                pools = []
                hub_errors.append(f"list_pools: {str(exc)[-150:]}")
            try:
                envs_doc = client.list_envs()
                ready_envs = sorted(
                    {
                        str(h.get("env_id"))
                        for h in (envs_doc.get("health") or [])
                        if isinstance(h, dict) and str(h.get("status") or "").upper() == "READY" and h.get("env_id")
                    }
                )
            except Exception as exc:
                ready_envs = []
                hub_errors.append(f"list_envs: {str(exc)[-150:]}")
    except Exception as exc:
        hub_errors.append(str(exc)[-200:])

    hub_error = "; ".join(hub_errors) if hub_errors else None

    # 2. If compute-hub briefly returned no real GPUs (e.g. only local 0-GB CPU during an RTAI/Colab probe),
    # reuse recent non-empty snapshot so Dashboard GPU matrix never flickers blank.
    real_gpus = [g for g in gpus if isinstance(g, dict) and float(g.get("total_vram_gb") or 0.0) > 0.0]
    if not real_gpus and cached_entry is not None:
        prev_payload = cached_entry["payload"]
        prev_real = [
            g for g in (prev_payload.get("gpus") or [])
            if isinstance(g, dict) and float(g.get("total_vram_gb") or 0.0) > 0.0
        ]
        if prev_real and (now_mono - float(cached_entry["ts"])) < _CLUSTER_STALE_FALLBACK_SEC:
            merged = dict(prev_payload)
            merged["hub_reachable"] = hub_reachable
            merged["source"] = "compute_hub_cached" if hub_reachable else "cached_snapshot"
            merged["hub_error"] = hub_error
            if pools:
                merged["pools"] = pools
            if ready_envs:
                merged["ready_envs"] = ready_envs
            return merged

    # 3. Fallback to on-disk cluster_state.json if compute-hub returned no real GPUs
    if not real_gpus:
        disk_gpus: list[dict[str, Any]] = []
        for cand_path in (
            project_root / "runs/_flywheel/cluster_state.json",
            project_root / "runs/_flywheel/state/cluster_state.json",
        ):
            if cand_path.is_file():
                try:
                    cached = json.loads(cand_path.read_text(encoding="utf-8"))
                    for node in cached.get("nodes") or []:
                        for g in node.get("gpus") or []:
                            disk_gpus.append({"node": node.get("name"), **g})
                    if disk_gpus:
                        gpus = disk_gpus
                        source = "compute_hub_cached" if hub_reachable else "cached_snapshot"
                        break
                except Exception:
                    pass

    payload = {
        "source": source,
        "hub_url": hub_url,
        "hub_reachable": hub_reachable,
        "hub_error": hub_error,
        "gpus": gpus,
        "pools": pools,
        "ready_envs": ready_envs,
    }
    if real_gpus:
        with _CLUSTER_CACHE_LOCK:
            _CLUSTER_CACHE[cache_key] = {"ts": now_mono, "payload": dict(payload)}
    return payload


def _resolve_under_runs(project_root: Path, raw_path: str | None) -> Path | None:
    if not raw_path:
        return None
    p = Path(raw_path)
    resolved = p.resolve() if p.is_absolute() else (project_root / p).resolve()
    runs_root = (project_root / "runs").resolve()
    if not resolved.is_relative_to(runs_root) or not resolved.is_file():
        return None
    return resolved


def create_dashboard_server(
    project_root: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    project_root = Path(project_root).resolve()
    fw_root = project_root / "runs/_flywheel"
    dash_dir = Path(__file__).resolve().parent
    studio_dist = dash_dir / "studio/dist"
    vendor_dir = dash_dir / "vendor"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, status: int, body: bytes, ctype: str = "application/json; charset=utf-8", cache: str = "no-store") -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", cache)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            store = FlywheelStore(fw_root / "flywheel.sqlite")
            mem = MemoryStore(fw_root / "memory.sqlite")

            if path == "/api/health":
                return self._json({"ok": True, "vnext": True, "project": str(project_root)})
            if path == "/api/settings":
                return self._json(public_local_settings(project_root))
            if path in {"/api/flywheel/overview", "/api/overview"}:
                return self._json(build_overview_payload(project_root, store, mem))
            if path in {"/api/flywheel/arms", "/api/arms"}:
                arms = store.query_all("SELECT * FROM arms ORDER BY priority_ucb DESC, arm_id")
                for a in arms:
                    try:
                        a["recipe"] = json.loads(a.get("recipe_json") or "{}")
                    except json.JSONDecodeError:
                        a["recipe"] = {}
                return self._json({"arms": arms})
            if path in {"/api/flywheel/telemetry", "/api/telemetry"}:
                return self._json({
                    "snapshots": store.query_all("SELECT * FROM telemetry_snapshots ORDER BY snap_id DESC LIMIT 48"),
                    "events": store.query_all("SELECT * FROM rsi_events ORDER BY event_id DESC LIMIT 50"),
                    "offline_triggers": evaluate_offline_rsi_triggers(store),
                })
            if path == "/api/flywheel/elites":
                tid = (qs.get("target") or ["EGFR"])[0].upper()
                if tid == "ALL":
                    all_targets = [r["target_id"] for r in store.query_all("SELECT target_id FROM targets ORDER BY target_id")]
                    return self._json({"by_target": {t: store.map_elites_grid(t) for t in all_targets}})
                return self._json({"target_id": tid, "elites": store.map_elites_grid(tid)})
            if path == "/api/flywheel/candidates":
                tid = (qs.get("target") or [""])[0].upper() or None
                limit = min(300, max(1, int((qs.get("limit") or ["120"])[0])))
                return self._json({"target_id": tid, "candidates": build_candidates_payload(store, tid, limit=limit)})
            if path == "/api/flywheel/candidate":
                cid = (qs.get("id") or [""])[0].strip()
                detail = build_candidate_detail(store, cid) if cid else None
                if detail is None:
                    return self._json({"error": f"Candidate not found: {cid}"}, status=HTTPStatus.NOT_FOUND)
                return self._json(detail)
            if path == "/api/flywheel/cluster":
                return self._json(build_cluster_snapshot(project_root))
            if path == "/api/flywheel/asset":
                rel = (qs.get("path") or [""])[0]
                fp = _resolve_under_runs(project_root, rel)
                if fp is None:
                    return self._json({"error": "Asset not found or outside runs/"}, status=HTTPStatus.NOT_FOUND)
                ctype = mimetypes.guess_type(fp.name)[0] or "application/octet-stream"
                return self._send(HTTPStatus.OK, fp.read_bytes(), ctype)
            if path == "/api/memory/overview":
                return self._json(build_memory_overview(project_root, mem))
            if path == "/api/memory/recall":
                q = (qs.get("q") or [""])[0]
                offline = (qs.get("offline") or ["0"])[0] in {"1", "true", "yes"}
                tag = (qs.get("tag") or [None])[0]
                jcfg = load_jev_config(project_root)
                return self._json(recall_sag2(mem, q, tag=tag, offline=offline, jev_cfg=jcfg))
            if path == "/api/evolution/reviews":
                st = (qs.get("status") or ["pending"])[0]
                return self._json({"reviews": mem.list_reviews(status=st, limit=100)})
            if path == "/api/evolution/agendas":
                st = (qs.get("status") or ["OPEN"])[0]
                return self._json({"agendas": mem.list_agendas(status=st, limit=80)})
            if path == "/api/evolution/policy":
                return self._json({
                    "policy": load_strategy_policy(store),
                    "engines": compute_engine_scorecards(store),
                })
            if path == "/api/evolution/archive":
                st = (qs.get("status") or [None])[0]
                return self._json({"archive": list_archive(store, status=st, limit=60)})
            if path == "/api/director/status":
                from src.director import evaluate_wake_gate

                return self._json({
                    "gate": evaluate_wake_gate(project_root, store, mem),
                    "runs": store.list_director_runs(limit=15),
                })
            if path == "/api/wiki/tree":
                vdir = ensure_vault_initialized(project_root)
                idx = WikiIndex(resolve_wiki_index_db(project_root))
                sync = idx.sync(vdir)
                folder = (qs.get("folder") or [None])[0]
                return self._json({
                    "vault_dir": str(vdir),
                    "sync": sync,
                    "stats": idx.stats(),
                    "notes": list_vault_notes(vdir, folder=folder),
                })
            if path == "/api/wiki/note":
                vdir = ensure_vault_initialized(project_root)
                rel = (qs.get("path") or ["index.md"])[0]
                try:
                    note = read_vault_note(vdir, rel)
                    idx = WikiIndex(resolve_wiki_index_db(project_root))
                    idx.sync(vdir)
                    return self._json({"note": note, "links": idx.get_links(note["path"])})
                except (FileNotFoundError, ValueError) as exc:
                    return self._json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
            if path == "/api/wiki/search":
                vdir = ensure_vault_initialized(project_root)
                q = (qs.get("q") or [""])[0]
                offline = (qs.get("offline") or ["0"])[0] in {"1", "true", "yes"}
                hops = min(3, max(1, int((qs.get("hops") or ["2"])[0])))
                limit = min(20, max(1, int((qs.get("limit") or ["8"])[0])))
                target_id = (qs.get("target") or [None])[0]
                note_type = (qs.get("type") or [None])[0]
                jcfg = load_jev_config(project_root)
                return self._json(
                    search_sag_wiki(
                        vdir,
                        resolve_wiki_index_db(project_root),
                        q,
                        target_id=target_id.upper() if target_id else None,
                        note_type=note_type,
                        max_hops=hops,
                        limit=limit,
                        offline=offline,
                        jev_cfg=jcfg,
                    )
                )
            if path == "/lite":
                return self._send(HTTPStatus.OK, _LITE_HTML.encode("utf-8"), "text/html; charset=utf-8")

            # Serve offline local Mol* vendor assets (/vendor/* and legacy /ui/vendor/*)
            for prefix in ("/vendor/", "/ui/vendor/"):
                if path.startswith(prefix) and vendor_dir.is_dir():
                    rel_v = path.removeprefix(prefix).lstrip("/")
                    cand_v = (vendor_dir / rel_v).resolve()
                    if cand_v.is_relative_to(vendor_dir.resolve()) and cand_v.is_file():
                        ctype = mimetypes.guess_type(cand_v.name)[0] or "application/octet-stream"
                        return self._send(HTTPStatus.OK, cand_v.read_bytes(), ctype, cache="public, max-age=86400")

            # Serve prebuilt React Studio assets from / and /studio/
            if studio_dist.is_dir():
                clean_path = path.removeprefix("/studio") if path.startswith("/studio") else path
                rel_p = "index.html" if clean_path in ("", "/") else clean_path.lstrip("/")
                cand = (studio_dist / rel_p).resolve()
                if cand.is_relative_to(studio_dist.resolve()) and cand.is_file():
                    ctype = mimetypes.guess_type(cand.name)[0] or "application/octet-stream"
                    cache_hdr = "public, max-age=3600" if rel_p.startswith("assets/") else "no-store"
                    return self._send(HTTPStatus.OK, cand.read_bytes(), ctype, cache=cache_hdr)
                # SPA route fallback for non-API paths
                if not path.startswith("/api/") and "." not in Path(rel_p).name:
                    idx = studio_dist / "index.html"
                    if idx.is_file():
                        return self._send(HTTPStatus.OK, idx.read_bytes(), "text/html; charset=utf-8")

            if path == "/":
                return self._send(HTTPStatus.OK, _LITE_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return self._json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            allowed_post = {
                "/api/settings",
                "/api/evolution/reviews/approve",
                "/api/evolution/reviews/rollback",
                "/api/evolution/policy",
                "/api/evolution/agendas/update",
                "/api/wiki/write",
                "/api/director/trigger",
            }
            if path not in allowed_post:
                return self._json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._json({"error": "Invalid Content-Length"}, status=HTTPStatus.BAD_REQUEST)
            max_bytes = 65536 if path == "/api/wiki/write" else 16384
            if length <= 0 or length > max_bytes:
                return self._json({"error": f"Payload must be 1..{max_bytes} bytes"}, status=HTTPStatus.BAD_REQUEST)
            try:
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                if path == "/api/settings":
                    return self._json(save_local_settings(project_root, payload), status=HTTPStatus.OK)

                store = FlywheelStore(fw_root / "flywheel.sqlite")
                mem = MemoryStore(fw_root / "memory.sqlite")
                if path == "/api/evolution/reviews/approve":
                    res = resolve_review_approve(
                        project_root,
                        store,
                        mem,
                        snapshot_id=int(payload["snapshot_id"]) if payload.get("snapshot_id") is not None else None,
                        approve_all=bool(payload.get("approve_all", False)),
                        git_commit_l3b=bool(payload.get("git_commit", False)),
                    )
                    return self._json(res, status=HTTPStatus.OK)
                if path == "/api/evolution/reviews/rollback":
                    res = resolve_review_rollback(store, mem, int(payload["snapshot_id"]))
                    return self._json(res, status=HTTPStatus.OK)
                if path == "/api/evolution/policy":
                    res = apply_or_stage_policy_shift(
                        store,
                        dict(payload.get("policy_patch") or payload),
                        memory_store=mem,
                        rationale=str(payload.get("rationale") or "Manual policy update from Studio UI"),
                        require_approval=payload.get("require_approval"),
                    )
                    return self._json(res, status=HTTPStatus.OK)
                if path == "/api/evolution/agendas/update":
                    updated = mem.update_agenda(
                        str(payload["agenda_id"]),
                        status=payload.get("status"),
                        wiki_ref=payload.get("wiki_ref"),
                    )
                    return self._json({"ok": updated is not None, "agenda": updated}, status=HTTPStatus.OK)
                if path == "/api/wiki/write":
                    vdir = ensure_vault_initialized(project_root)
                    note = write_or_append_note(
                        vdir,
                        str(payload["path"]),
                        title=payload.get("title"),
                        content=str(payload.get("content") or ""),
                        frontmatter=payload.get("frontmatter") if isinstance(payload.get("frontmatter"), dict) else None,
                        section=payload.get("section"),
                        append=bool(payload.get("append", False)),
                        log_entry=payload.get("log_entry"),
                    )
                    sync = WikiIndex(resolve_wiki_index_db(project_root)).sync(vdir)
                    return self._json({"ok": True, "note": note, "sync": sync}, status=HTTPStatus.OK)
                if path == "/api/director/trigger":
                    from src.director import evaluate_wake_gate, run_director_once

                    force = bool(payload.get("force", True))
                    gate = evaluate_wake_gate(project_root, store, mem, force=force)
                    if gate.get("block_reason") == "ALREADY_RUNNING":
                        return self._json({"started": False, "reason": "ALREADY_RUNNING", "gate": gate}, status=HTTPStatus.OK)

                    def _bg_turn() -> None:
                        try:
                            run_director_once(
                                project_root,
                                FlywheelStore(fw_root / "flywheel.sqlite"),
                                MemoryStore(fw_root / "memory.sqlite"),
                                force=force,
                            )
                        except Exception:
                            pass

                    threading.Thread(target=_bg_turn, daemon=True, name="director-manual-turn").start()
                    return self._json({"started": True, "gate": gate}, status=HTTPStatus.OK)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError, KeyError) as exc:
                return self._json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return ThreadingHTTPServer((host, int(port)), Handler)
