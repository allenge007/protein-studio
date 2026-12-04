"""Event-driven Research Director autopilot: 0-Token watermark gate, hard budget rails, and single-flight Pi turns."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time
from typing import Any, Callable
import uuid

from src.compute.hub_client import ComputeHubClient
from src.core.config import load_local_settings
from src.core.store import FlywheelStore, utc_now
from src.memory import MemoryStore
from src.rsi.policy import load_strategy_policy
from src.wiki.vault import ensure_vault_initialized, list_vault_notes

WATERMARK_FLAG_KEY = "director_watermark"


def _parse_iso(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _resolve_pi_binary(configured: str = "pi") -> str | None:
    cand = str(configured or "pi").strip() or "pi"
    found = shutil.which(cand)
    if found:
        return found
    for fallback in (Path.home() / ".local/bin/pi", Path.home() / ".pi/agent/bin/pi"):
        if fallback.is_file():
            return str(fallback)
    return None


def probe_free_eligible_gpus(project_root: Path, *, min_vram_gb: float = 17.0) -> int:
    """Best-effort 0-Token check of free/partial eligible GPUs on compute-hub."""
    try:
        cfg = load_local_settings(project_root)
        client = ComputeHubClient(
            cfg["compute_hub_url"],
            token_file=cfg.get("compute_hub_token_file") or None,
            timeout=3.5,
        )
        gpus: list[dict[str, Any]] = []
        try:
            res = client.list_gpus(min_vram_gb=min_vram_gb, refresh=False)
            gpus = res.get("gpus", []) if isinstance(res, dict) else (res if isinstance(res, list) else [])
        except Exception:
            gpus = []
        if not gpus:
            # Fallback to static RTAI pool if an elastic pool probe transiently times out
            try:
                res_rtai = client.list_gpus(min_vram_gb=min_vram_gb, provider_id="rtai", refresh=False)
                gpus = (
                    res_rtai.get("gpus", [])
                    if isinstance(res_rtai, dict)
                    else (res_rtai if isinstance(res_rtai, list) else [])
                )
            except Exception:
                gpus = []
        cnt = 0
        for g in gpus:
            if not isinstance(g, dict):
                continue
            if g.get("eligible") is False or g.get("disk_hold"):
                continue
            status = str(g.get("status") or "").upper()
            avail = float(g.get("available_vram_gb") or g.get("free_vram_gb") or 0.0)
            if status in {"FREE", "PARTIAL"} and avail >= min_vram_gb:
                cnt += 1
        return cnt
    except Exception:
        return 0


def probe_ready_envs(project_root: Path) -> list[str]:
    """Return sorted list of compute-hub env_ids that currently have >=1 READY node."""
    try:
        cfg = load_local_settings(project_root)
        client = ComputeHubClient(
            cfg["compute_hub_url"],
            token_file=cfg.get("compute_hub_token_file") or None,
            timeout=5.0,
        )
        envs = client.list_envs()
        ready = {
            str(h.get("env_id"))
            for h in (envs.get("health") or [])
            if isinstance(h, dict) and str(h.get("status") or "").upper() == "READY" and h.get("env_id")
        }
        return sorted(ready)
    except Exception:
        return []


@contextmanager
def _director_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fp = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fp.close()
        yield False
        return
    try:
        fp.seek(0)
        fp.truncate()
        fp.write(f"{utc_now()}\n")
        fp.flush()
        yield True
    finally:
        try:
            fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
        finally:
            fp.close()


def _reap_stale_running(store: FlywheelStore, timeout_sec: int) -> None:
    stats = store.director_stats_24h()
    running = stats.get("running_run")
    if not running:
        return
    started = _parse_iso(running.get("started_at"))
    if started is None:
        return
    age = (datetime.now(timezone.utc) - started).total_seconds()
    if age > max(120, int(timeout_sec) + 120):
        store.finish_director_run(
            str(running["run_id"]),
            status="TIMEOUT",
            conclusion="Stale RUNNING director turn reaped after exceeding wall-clock timeout",
            duration_sec=age,
            exit_code=-1,
        )


def evaluate_wake_gate(
    project_root: Path,
    store: FlywheelStore,
    mem: MemoryStore,
    *,
    director_cfg: dict[str, Any] | None = None,
    force: bool = False,
    free_gpus: int | None = None,
) -> dict[str, Any]:
    """Deterministic 0-Token watermark gate deciding whether to wake the Pi Research Director."""
    cfg = dict(director_cfg or load_local_settings(project_root).get("director") or {})
    enabled = bool(cfg.get("enabled", False))
    cooldown_min = max(10, int(cfg.get("cooldown_minutes", 45)))
    max_runs_day = max(1, int(cfg.get("max_runs_per_day", 8)))
    min_new_evals = max(1, int(cfg.get("min_new_evals", 16)))
    min_idle_gpus = max(1, int(cfg.get("min_idle_gpus", 2)))
    timeout_sec = max(60, int(cfg.get("turn_timeout_sec", 480)))
    max_tok_per_eval = max(1000, int(cfg.get("max_tokens_per_eval", 50000)))

    _reap_stale_running(store, timeout_sec)
    stats = store.director_stats_24h()
    watermark = store.get_flag(WATERMARK_FLAG_KEY) or {}
    last_pred_count = int(watermark.get("last_pred_count", 0))
    last_run_iso = watermark.get("last_run_at") or (stats.get("last_run") or {}).get("finished_at")

    pred_rows = store.query_all("SELECT COUNT(*) AS n FROM predictions")
    total_preds = int(pred_rows[0]["n"] or 0) if pred_rows else 0
    new_evals = max(0, total_preds - last_pred_count)

    targets = store.query_all("SELECT target_id, ctrl_ipsae_min FROM targets ORDER BY target_id")
    active_by_target = Counter(
        str(r["target_id"]) for r in store.query_all("SELECT target_id FROM arms WHERE status='ACTIVE'")
    )
    idle_targets = [str(t["target_id"]) for t in targets if active_by_target.get(str(t["target_id"]), 0) == 0]

    new_converged = 0
    if last_run_iso:
        conv_rows = store.query_all(
            "SELECT COUNT(*) AS n FROM arms WHERE status='CONVERGED' AND updated_at > ?",
            (str(last_run_iso),),
        )
        new_converged = int(conv_rows[0]["n"] or 0) if conv_rows else 0

    open_agendas = mem.list_agendas(status="OPEN", limit=20)
    eff_free_gpus = int(free_gpus) if free_gpus is not None else probe_free_eligible_gpus(project_root)

    triggers: list[str] = []
    if open_agendas:
        triggers.append("OPEN_AGENDA")
    if eff_free_gpus >= min_idle_gpus and len(idle_targets) >= 2:
        triggers.append("IDLE_GPU_STARVATION")
    if new_evals >= min_new_evals:
        triggers.append("NEW_EVAL_DELTA")
    if new_converged > 0:
        triggers.append("NEW_CONVERGED_ARM")

    now = datetime.now(timezone.utc)
    last_dt = _parse_iso(last_run_iso)
    elapsed_min = ((now - last_dt).total_seconds() / 60.0) if last_dt else None
    # Enforce the full steady cooldown so daily Director budget spreads evenly across 24h
    # instead of burning all daily runs in a short burst during idle-GPU periods.
    eff_cooldown = float(cooldown_min)
    cooldown_remaining = (
        max(0.0, round(eff_cooldown - elapsed_min, 1)) if elapsed_min is not None else 0.0
    )

    tokens_24h = int(stats["tokens_24h"])
    evals_24h = int(stats["evals_24h"])
    runs_24h = int(stats["runs_24h"])
    rolling_tpe = round(tokens_24h / max(1, evals_24h), 1) if tokens_24h > 0 else 0.0

    should_wake = True
    block_reason: str | None = None

    if stats.get("running_run") is not None:
        should_wake = False
        block_reason = "ALREADY_RUNNING"
    elif not enabled and not force:
        should_wake = False
        block_reason = "DISABLED"
    elif not force and runs_24h >= max_runs_day:
        should_wake = False
        block_reason = "DAILY_CAP_REACHED"
    elif not force and runs_24h >= 2 and tokens_24h > 0 and rolling_tpe > max_tok_per_eval:
        should_wake = False
        block_reason = "TOKEN_BUDGET_BREAKER"
    elif not force and elapsed_min is not None and elapsed_min < eff_cooldown:
        should_wake = False
        block_reason = "IN_COOLDOWN"
    elif not force and not triggers:
        should_wake = False
        block_reason = "NO_SCIENTIFIC_DELTA"

    if force and not triggers:
        triggers = ["MANUAL_FORCE"]

    return {
        "should_wake": should_wake,
        "block_reason": block_reason,
        "triggers": triggers,
        "trigger_reason": "+".join(triggers) if triggers else (block_reason or "IDLE"),
        "enabled": enabled,
        "metrics": {
            "total_predictions": total_preds,
            "new_evals_since_watermark": new_evals,
            "min_new_evals": min_new_evals,
            "open_agendas": len(open_agendas),
            "idle_targets": idle_targets,
            "free_eligible_gpus": eff_free_gpus,
            "min_idle_gpus": min_idle_gpus,
            "new_converged_arms": new_converged,
            "runs_24h": runs_24h,
            "max_runs_per_day": max_runs_day,
            "tokens_24h": tokens_24h,
            "rolling_tokens_per_eval": rolling_tpe,
            "max_tokens_per_eval": max_tok_per_eval,
            "cooldown_minutes": cooldown_min,
            "cooldown_remaining_min": cooldown_remaining,
        },
    }


def build_delta_brief(
    project_root: Path,
    store: FlywheelStore,
    mem: MemoryStore,
    gate: dict[str, Any],
) -> str:
    """Build a compact (< 2.5 KB) scientific delta brief + bounded mission contract for Pi."""
    targets = store.query_all(
        "SELECT target_id, molecule_type, ctrl_ipsae_min, calibrated_vram_gb FROM targets ORDER BY target_id"
    )
    policy = load_strategy_policy(store)
    open_agendas = mem.list_agendas(status="OPEN", limit=10)

    target_lines: list[tuple[float, str]] = []
    for t in targets:
        tid = str(t["target_id"])
        ctrl = float(t["ctrl_ipsae_min"] or 0.0)
        arms = store.query_all(
            "SELECT arm_id, engine_mode, status, round_idx, best_floor_score, best_single_score FROM arms WHERE target_id=?",
            (tid,),
        )
        active = [a for a in arms if a["status"] == "ACTIVE"]
        conv = [a for a in arms if a["status"] == "CONVERGED"]
        best_floor = max((float(a["best_floor_score"]) for a in arms if a["best_floor_score"] is not None), default=0.0)
        best_single = max((float(a["best_single_score"]) for a in arms if a["best_single_score"] is not None), default=0.0)
        sig_rows = store.query_all(
            "SELECT diagnostic_sig, COUNT(*) AS n FROM candidates WHERE target_id=? AND diagnostic_sig IS NOT NULL GROUP BY diagnostic_sig ORDER BY n DESC LIMIT 3",
            (tid,),
        )
        sigs = ", ".join(f"{r['diagnostic_sig']}:{r['n']}" for r in sig_rows) or "none"
        deficit = best_floor - ctrl
        urgency = (deficit if len(active) == 0 else deficit + 0.25)
        line = (
            f"- {tid} ({t['molecule_type']}): ctrl={ctrl:.4f}, best_floor={best_floor:.4f} (Δ={deficit:+.4f}), "
            f"best_single={best_single:.4f}, active_arms={len(active)}, converged={len(conv)}, top_sigs=[{sigs}]"
        )
        target_lines.append((urgency, line))
    target_lines.sort(key=lambda x: x[0])

    agenda_lines = [
        f"- [{a['agenda_id']}] target={a.get('target_id') or 'GLOBAL'} type={a['agenda_type']} "
        f"prio={a['priority']}: {a['summary']}"
        + (f" (wiki: {a['wiki_ref']})" if a.get("wiki_ref") else "")
        for a in open_agendas[:6]
    ] or ["- (none)"]

    m = gate.get("metrics") or {}
    ready_envs = probe_ready_envs(project_root)
    ready_line = ", ".join(ready_envs) if ready_envs else "protein.rfd4.v1, protein.mpnn.v1, protein.esmfold2.v1"
    free_gpus_cnt = int(m.get("free_eligible_gpus", 0))
    idle_cnt = len(m.get("idle_targets") or [])
    arm_quota_hint = (
        "2–3 条覆盖不同空置/短板靶点、带差异化假设的新臂（`open_or_update_arm`，建议 `max_rounds=2..3`），充分喂饱当前空闲 GPU 队列"
        if (free_gpus_cnt >= 4 and idle_cnt >= 3)
        else "1–2 条有差异化假设的新探索或精修臂（`open_or_update_arm`，建议 `max_rounds=2..3`），让空闲 GPU 立刻高效运转"
    )
    brief = "\n".join(
        [
            "你是 Protein Studio 的自主科研主脑（Research Director）。你的长期核心目标：在锁定官方评测协议（ESMFold2 fp32 + full_msa + asym ipSAE_min）下持续提升 7 靶点 Worst-Floor 得分与结构多样性。",
            f"本次唤醒触发原因: {gate.get('trigger_reason')} | 空闲可用 GPU: {free_gpus_cnt} | 空置靶点数: {idle_cnt} | 新增官方评价: {m.get('new_evals_since_watermark', 0)} | 当前 gen:eval={policy['gen_eval_slot_ratio']:.2f}",
            f"当前集群已就绪环境 (READY): {ready_line}（端到端可执行引擎：`BREADTH_DE_NOVO` [RFD4 De Novo + MPNN + ESMFold2]、`PARTIAL_DIFFUSION`、`LOCAL_CDR_EVOLVE`、`POINT_POLISH`；请避免派发到未就绪环境）",
            "",
            "## 七靶点实时态势（按紧迫度排序）",
            *[ln for _, ln in target_lines],
            "",
            "## 待处理 Horon 研究议程 (OPEN)",
            *agenda_lines,
            "",
            "## 本轮收敛交付契约（严格防 Token 浪费与垃圾输出）",
            "1. 聚焦最紧迫的短板或空置靶点（优先低于 ctrl 对照线、挂有 OPEN 议程或 0 活跃臂的靶点）。",
            "2. 先调用只读 MCP 工具（`research_status` / `top_elites` / `wiki_query` / `memory_recall`）核对实证数据、集群算力与历史教训，绝不凭空臆造结论。",
            "3. 所有 Horon 记忆与策略变更均遵循原生 Post-Commit + Rollback（直接生效并留基线快照，不阻塞）：",
            "   - 将可证伪的实验复盘、表位/失败签名诊断或模型选择结论增量追加到 Obsidian Vault（`wiki_write`，最多 1–2 篇，必须带真实数值证据与 `[[wikilinks]]`）；",
            "   - 如有值得沉淀的跨轮次规律，写入 ≤ 2 条精炼 Horon 概念（`memory_upsert`，在 `evidence.display_title` 中附 4–10 字中文标题与 `kb_path` 指向对应笔记）；",
            f"   - 为当前瓶颈/空置靶点开启 {arm_quota_hint}；",
            "   - 处理完毕的议程通过 `evolution_review(action=\"update_agenda\", ...)` 标记为 `IN_PROGRESS` 或 `DONE`。",
            "4. 绝对红线：严禁修改锁定裁判文件（`esmfold2_runner.py`、`metrics.py`、`submit_gate.py`）。",
            "5. 完成后立即结束本轮，并在回复末尾输出一行紧凑 JSON 总结：",
            '```json\n{"conclusion": "<一句简明中文科研结论>", "actions": ["<动作1>", "<动作2>"]}\n```',
        ]
    )
    return brief


def _extract_conclusion_json(text: str) -> tuple[str, list[str]]:
    if not text:
        return "", []
    # 1) Prefer fenced ```json ... ``` block near the end
    blocks = re.findall(r"```json\s*(\{[\s\S]*?\})\s*```", text)
    for raw in reversed(blocks):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and obj.get("conclusion"):
                acts = obj.get("actions")
                return str(obj["conclusion"]).strip(), [str(a) for a in acts] if isinstance(acts, list) else []
        except json.JSONDecodeError:
            continue
    # 2) Also unwrap bare JSON object lines (when model omits markdown code fences)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in reversed(lines[-5:]):
        if ln.startswith("{") and ln.endswith("}"):
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict) and obj.get("conclusion"):
                    acts = obj.get("actions")
                    return str(obj["conclusion"]).strip(), [str(a) for a in acts] if isinstance(acts, list) else []
            except json.JSONDecodeError:
                continue
    return (lines[-1][:240] if lines else ""), []


def parse_pi_json_output(raw_stdout: str) -> dict[str, Any]:
    """Parse Pi `--mode json` NDJSON stream (with graceful plain-text fallback)."""
    tokens_in = 0
    tokens_out = 0
    tokens_total = 0
    tool_calls: list[str] = []
    assistant_chunks: list[str] = []
    parsed_any_json = False

    for line in (raw_stdout or "").splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        parsed_any_json = True

        # Extract usage from message_end / turn_end / top-level usage objects
        msg = ev.get("message") if isinstance(ev.get("message"), dict) else None
        usage = None
        if msg and isinstance(msg.get("usage"), dict):
            usage = msg["usage"]
        elif isinstance(ev.get("usage"), dict):
            usage = ev["usage"]

        ev_type = str(ev.get("type") or "")
        if usage and ev_type in {"message_end", "turn_end", "result", ""}:
            inp = int(usage.get("input") or usage.get("input_tokens") or 0)
            inp += int(usage.get("cacheRead") or usage.get("cache_read_input_tokens") or 0)
            inp += int(usage.get("cacheWrite") or usage.get("cache_creation_input_tokens") or 0)
            out = int(usage.get("output") or usage.get("output_tokens") or 0)
            tot = int(usage.get("totalTokens") or usage.get("total_tokens") or (inp + out))
            tokens_in += inp
            tokens_out += out
            tokens_total += tot

        if msg and msg.get("role") == "assistant" and ev_type in {"message_end", ""}:
            content = msg.get("content")
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = str(block.get("type") or "")
                    if btype == "text" and block.get("text"):
                        assistant_chunks.append(str(block["text"]))
                    elif btype in {"toolCall", "tool_use"} and block.get("name"):
                        tool_calls.append(str(block["name"]))
            elif isinstance(content, str) and content.strip():
                assistant_chunks.append(content)

    final_text = "\n".join(assistant_chunks).strip() if parsed_any_json else (raw_stdout or "").strip()
    conclusion, structured_actions = _extract_conclusion_json(final_text)
    if tokens_total == 0 and (tokens_in + tokens_out) > 0:
        tokens_total = tokens_in + tokens_out

    return {
        "tokens_input": tokens_in,
        "tokens_output": tokens_out,
        "tokens_total": tokens_total,
        "tool_calls": tool_calls,
        "final_text": final_text,
        "conclusion": conclusion,
        "structured_actions": structured_actions,
    }


def _default_pi_executor(
    project_root: Path,
    prompt: str,
    *,
    pi_bin: str,
    model: str = "",
    timeout_sec: int = 480,
) -> dict[str, Any]:
    resolved = _resolve_pi_binary(pi_bin)
    if not resolved:
        return {
            "exit_code": 127,
            "stdout": "",
            "stderr": f"Pi executable not found: {pi_bin}",
            "timed_out": False,
        }
    cmd = [resolved, "-p", "--mode", "json", "--no-session", "--approve"]
    if model:
        cmd.extend(["--model", model])
    cmd.extend(["--", prompt])
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
            start_new_session=True,
        )
        return {
            "exit_code": int(proc.returncode),
            "stdout": proc.stdout or "",
            "stderr": proc.stderr or "",
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "exit_code": -1,
            "stdout": (exc.stdout.decode("utf-8", errors="ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or "")),
            "stderr": f"Pi turn exceeded timeout ({timeout_sec}s)",
            "timed_out": True,
        }


def run_director_once(
    project_root: Path,
    store: FlywheelStore,
    mem: MemoryStore,
    *,
    force: bool = False,
    dry_run: bool = False,
    free_gpus: int | None = None,
    executor: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate 0-Token watermark gate and execute at most one single-flight bounded Pi turn."""
    root = Path(project_root).resolve()
    local_cfg = load_local_settings(root)
    dcfg = dict(local_cfg.get("director") or {})
    gate = evaluate_wake_gate(root, store, mem, director_cfg=dcfg, force=force, free_gpus=free_gpus)

    if dry_run or not gate["should_wake"]:
        return {
            "woke": False,
            "gate": gate,
            "brief_preview": build_delta_brief(root, store, mem, gate) if dry_run else None,
            "run": None,
        }

    lock_path = root / "runs/_flywheel/director.lock"
    with _director_lock(lock_path) as acquired:
        if not acquired:
            gate["should_wake"] = False
            gate["block_reason"] = "ALREADY_RUNNING"
            return {"woke": False, "gate": gate, "run": None}

        run_id = f"dir-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        brief = build_delta_brief(root, store, mem, gate)
        log_dir = root / "runs/_flywheel/logs/director"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / f"{run_id}.jsonl"
        log_rel = str(log_file.relative_to(root))

        # Deterministic pre-turn snapshot for exact post-turn delta auditing
        pre_arms = {str(r["arm_id"]) for r in store.query_all("SELECT arm_id FROM arms")}
        pre_concepts = len(mem.list_concepts(limit=500))
        pre_open_agendas = len(mem.list_agendas(status="OPEN", limit=100))
        vdir = ensure_vault_initialized(root)
        pre_vault_notes = {n["path"]: n["line_count"] for n in list_vault_notes(vdir)}

        store.start_director_run(
            run_id,
            trigger_reason=str(gate["trigger_reason"]),
            trigger_info=gate["metrics"],
            brief_summary=brief[:1200],
            log_relpath=log_rel,
        )

        t0 = time.monotonic()
        exec_fn = executor or _default_pi_executor
        raw = exec_fn(
            root,
            brief,
            pi_bin=str(dcfg.get("pi_bin") or "pi"),
            model=str(dcfg.get("model") or ""),
            timeout_sec=int(dcfg.get("turn_timeout_sec", 480)),
        )
        duration_sec = time.monotonic() - t0

        stdout = str(raw.get("stdout") or "")
        stderr = str(raw.get("stderr") or "")
        exit_code = int(raw.get("exit_code", 0))
        timed_out = bool(raw.get("timed_out", False))

        log_payload = stdout
        if stderr.strip():
            log_payload = f"{stdout}\n--- STDERR ---\n{stderr}\n"
        log_file.write_text(log_payload, encoding="utf-8")

        parsed = parse_pi_json_output(stdout)

        # Deterministic post-turn DB/Vault deltas
        post_arms = {str(r["arm_id"]) for r in store.query_all("SELECT arm_id FROM arms")}
        new_arms = sorted(post_arms - pre_arms)
        post_concepts = len(mem.list_concepts(limit=500))
        post_open_agendas = len(mem.list_agendas(status="OPEN", limit=100))
        post_vault_notes = {n["path"]: n["line_count"] for n in list_vault_notes(vdir)}
        touched_notes = sorted(
            p for p, lines in post_vault_notes.items() if pre_vault_notes.get(p) != lines
        )

        status = "TIMEOUT" if timed_out else ("SUCCEEDED" if exit_code == 0 else "FAILED")
        conclusion = parsed["conclusion"]
        if not conclusion:
            if timed_out:
                conclusion = f"Director 回合超时 ({int(dcfg.get('turn_timeout_sec', 480))}s)"
            elif exit_code != 0:
                conclusion = (stderr.strip() or f"Pi 退出码 {exit_code}")[:240]
            else:
                conclusion = f"完成本轮巡检：新增 {len(new_arms)} 臂，更新 {len(touched_notes)} 篇知识库"

        actions = {
            "new_arms": new_arms,
            "touched_wiki": touched_notes,
            "concepts_delta": post_concepts - pre_concepts,
            "agendas_closed": max(0, pre_open_agendas - post_open_agendas),
            "tool_calls": parsed["tool_calls"][:40],
            "reported_actions": parsed["structured_actions"][:10],
        }

        run_row = store.finish_director_run(
            run_id,
            status=status,
            conclusion=conclusion,
            actions=actions,
            tokens_input=parsed["tokens_input"],
            tokens_output=parsed["tokens_output"],
            tokens_total=parsed["tokens_total"],
            duration_sec=duration_sec,
            exit_code=exit_code,
        )

        # Advance watermark so identical state will not immediately re-trigger
        pred_rows = store.query_all("SELECT COUNT(*) AS n FROM predictions")
        cur_preds = int(pred_rows[0]["n"] or 0) if pred_rows else 0
        store.set_flag(
            WATERMARK_FLAG_KEY,
            {
                "last_pred_count": cur_preds,
                "last_run_at": utc_now(),
                "last_run_id": run_id,
                "last_status": status,
            },
        )

        return {"woke": True, "gate": gate, "run": run_row}


def run_director_daemon(
    project_root: Path,
    *,
    check_interval_sec: float = 120.0,
    max_cycles: int = 0,
) -> None:
    """Zero-token event watcher daemon that hot-reloads settings.yaml and wakes Pi only on real deltas."""
    root = Path(project_root).resolve()
    fly_root = root / "runs/_flywheel"
    store = FlywheelStore(fly_root / "flywheel.sqlite")
    mem = MemoryStore(fly_root / "memory.sqlite")

    stop_flag = False

    def _stop(_sig, _frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    cycle = 0
    while not stop_flag:
        cycle += 1
        try:
            res = run_director_once(root, store, mem)
            summary = {
                "cycle": cycle,
                "ts": utc_now(),
                "woke": res["woke"],
                "reason": res["gate"].get("trigger_reason"),
                "block": res["gate"].get("block_reason"),
                "run_id": (res.get("run") or {}).get("run_id"),
                "status": (res.get("run") or {}).get("status"),
                "tokens": (res.get("run") or {}).get("tokens_total"),
            }
            print(json.dumps(summary, ensure_ascii=False), flush=True)
        except Exception as exc:
            print(json.dumps({"cycle": cycle, "ts": utc_now(), "error": str(exc)}, ensure_ascii=False), flush=True)

        if max_cycles > 0 and cycle >= max_cycles:
            break
        sleep_left = max(5.0, float(check_interval_sec))
        while sleep_left > 0.0 and not stop_flag:
            time.sleep(min(1.0, sleep_left))
            sleep_left -= 1.0
