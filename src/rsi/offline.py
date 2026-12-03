"""L3b low-frequency sandboxed offline RSI: immutable referee guard, Gate A (pytest), and Gate B (Pareto A/B)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Callable
import uuid

from src.core.config import immutable_referee_paths
from src.core.store import FlywheelStore
from src.rsi.archive import record_evolution_proposal, update_proposal


def evaluate_pareto_ab(
    before: dict[str, float],
    after: dict[str, float],
    *,
    ipsae_noise: float = 0.008,
    rel_tol: float = 0.02,
) -> dict[str, Any]:
    """Check strict Pareto improvement across verifiable research KPIs with zero regression."""
    directions = {
        "ipsae_min": ("higher", ipsae_noise),
        "gpu_useful_ratio": ("higher", rel_tol),
        "tokens_per_eval": ("lower", rel_tol),
        "wall_sec": ("lower", rel_tol),
    }
    improved: list[str] = []
    regressed: list[str] = []
    deltas: dict[str, float] = {}

    for metric, (direction, tol) in directions.items():
        if metric not in before or metric not in after:
            continue
        b_val, a_val = float(before[metric]), float(after[metric])
        diff = round(a_val - b_val, 6)
        deltas[metric] = diff
        if direction == "higher":
            if diff > tol:
                improved.append(metric)
            elif diff < -tol:
                regressed.append(metric)
        else:
            scale = max(abs(b_val) * tol, 1e-6)
            if (b_val - a_val) > scale:
                improved.append(metric)
            elif (a_val - b_val) > scale:
                regressed.append(metric)

    passed = bool(improved) and not regressed
    return {
        "passed": passed,
        "improved": improved,
        "regressed": regressed,
        "deltas": deltas,
    }


def evaluate_offline_rsi_triggers(
    store: FlywheelStore,
    *,
    cooldown_hours: float = 24.0,
    min_gpu_useful_ratio: float = 0.50,
    max_oom_rate: float = 0.15,
) -> dict[str, Any]:
    """Trigger offline code/recipe RSI only on sustained structural bottlenecks (max 1 per cooldown)."""
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=cooldown_hours)).isoformat()
    recent_l3b = store.query_all(
        "SELECT event_id FROM rsi_events WHERE layer='L3B_OFFLINE' AND created_at >= ?",
        (cutoff,),
    )
    if recent_l3b:
        return {"should_trigger": False, "reason": "COOLDOWN_ACTIVE", "triggers": []}

    snaps = store.query_all("SELECT * FROM telemetry_snapshots ORDER BY snap_id DESC LIMIT 2")
    triggers = []
    if len(snaps) >= 2 and all(float(s["gpu_useful_ratio"]) < min_gpu_useful_ratio for s in snaps):
        triggers.append("SUSTAINED_LOW_GPU_USEFUL_RATIO")

    disk_hold = store.get_flag("disk_hold") or {}
    if disk_hold.get("active"):
        triggers.append("DISK_HARD_HOLD")

    jobs = store.query_all("SELECT status, error_summary FROM gpu_jobs ORDER BY rowid DESC LIMIT 20")
    if len(jobs) >= 6:
        oom_cnt = sum(1 for j in jobs if j["status"] == "FAILED" and "oom" in str(j.get("error_summary") or "").lower())
        if oom_cnt / len(jobs) > max_oom_rate:
            triggers.append("HIGH_OOM_FAILURE_RATE")

    return {"should_trigger": bool(triggers), "reason": triggers[0] if triggers else "HEALTHY", "triggers": triggers}


def _changed_files_in_worktree(wt_dir: Path) -> list[str]:
    proc = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=wt_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    changed: list[str] = []
    for line in proc.stdout.splitlines():
        if len(line) >= 4:
            changed.append(line[3:].strip().split(" -> ")[-1])
    return changed


def run_sandboxed_rsi_experiment(
    repo_root: Path,
    store: FlywheelStore,
    *,
    patch_fn: Callable[[Path], dict[str, Any]],
    pytest_targets: list[str],
    ab_eval_fn: Callable[[Path], dict[str, Any]],
    trigger_metric: str,
    sandbox_parent: Path | None = None,
    apply_merge: bool = False,
    stage_for_review: bool = True,
    hypothesis: str = "",
    category: str = "code_patch",
    parent_proposal_id: str | None = None,
    target_id: str | None = None,
    memory_store: Any | None = None,
    vault_dir: Path | None = None,
) -> dict[str, Any]:
    """Run offline RSI candidate patch in an isolated git worktree behind Referee Guard + Gate A + Gate B.

    When Gate A + Gate B pass and apply_merge=False, records the verified patch into
    evolution_archive and stages a human-in-the-loop pre_approval Review Commit snapshot
    (plus an optional Obsidian Vault proposal note under 05_rsi_proposals/).
    """
    repo_root = Path(repo_root).resolve()
    base_tmp = Path(sandbox_parent) if sandbox_parent else (repo_root / "runs/_flywheel/sandbox")
    base_tmp.mkdir(parents=True, exist_ok=True)
    wt_dir = base_tmp / f"rsi-{uuid.uuid4().hex[:8]}"
    branch = f"rsi-sandbox-{uuid.uuid4().hex[:8]}"
    python_bin = repo_root / ".venv/bin/python"
    py = str(python_bin if python_bin.is_file() else sys.executable)
    protected_referees = set(immutable_referee_paths(repo_root))

    created_wt = False
    try:
        subprocess.run(
            ["git", "worktree", "add", "-b", branch, str(wt_dir), "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )
        created_wt = True
        patch_meta = patch_fn(wt_dir)

        # Hermetic Referee Guard: reject any patch touching locked evaluation files
        changed = _changed_files_in_worktree(wt_dir)
        tampered = sorted(p for p in changed if p in protected_referees)
        if tampered:
            res = {
                "verification_status": "ROLLED_BACK",
                "failed_gate": "IMMUTABLE_REFEREE_VIOLATION",
                "tampered_files": tampered,
            }
            store.record_rsi_event(
                layer="L3B_OFFLINE",
                target_id=None,
                trigger_metric=trigger_metric,
                before={"patch": patch_meta},
                after=res,
                verification_status="ROLLED_BACK",
            )
            return res

        # Gate A: pytest regression & unit suite inside isolated worktree
        env = {**os.environ, "PYTHONPATH": str(wt_dir)}
        pytest_proc = subprocess.run(
            [py, "-m", "pytest", "-q", *pytest_targets],
            cwd=wt_dir,
            env=env,
            capture_output=True,
            text=True,
        )
        if pytest_proc.returncode != 0:
            res = {
                "verification_status": "ROLLED_BACK",
                "failed_gate": "GATE_A_PYTEST",
                "stderr": (pytest_proc.stdout + "\n" + pytest_proc.stderr)[-1200:],
            }
            store.record_rsi_event(
                layer="L3B_OFFLINE",
                target_id=None,
                trigger_metric=trigger_metric,
                before={"patch": patch_meta},
                after=res,
                verification_status="ROLLED_BACK",
            )
            return res

        # Gate B: real A/B metric evaluation (must report passed=True)
        ab_result = ab_eval_fn(wt_dir)
        if not ab_result.get("passed"):
            res = {"verification_status": "ROLLED_BACK", "failed_gate": "GATE_B_AB", "ab": ab_result}
            store.record_rsi_event(
                layer="L3B_OFFLINE",
                target_id=None,
                trigger_metric=trigger_metric,
                before={"patch": patch_meta},
                after=res,
                verification_status="ROLLED_BACK",
            )
            if memory_store is not None:
                memory_store.upsert_concept(
                    f"rsi_fail_{trigger_metric}_{uuid.uuid4().hex[:6]}",
                    kind="failure_sig",
                    role="plain",
                    when_to_read=f"尝试针对 {trigger_metric} 做离线代码/配方 RSI 修改前阅读",
                    content=f"沙盒 A/B 未通过：{ab_result}",
                    tags=["rsi", "ab_failed", trigger_metric],
                    evidence={"patch": patch_meta, "ab": ab_result},
                )
            return res

        commit_sha = None
        patch_contents: dict[str, str] = {}
        for rel in changed:
            fp = wt_dir / rel
            if fp.is_file():
                try:
                    patch_contents[rel] = fp.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    pass

        if apply_merge:
            subprocess.run(["git", "add", "-A"], cwd=wt_dir, check=True, capture_output=True)
            subprocess.run(
                ["git", "commit", "-m", f"rsi(offline): {trigger_metric}"],
                cwd=wt_dir,
                check=True,
                capture_output=True,
            )
            commit_sha = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=wt_dir, check=True, capture_output=True, text=True
            ).stdout.strip()
            subprocess.run(["git", "merge", "--ff-only", branch], cwd=repo_root, check=True, capture_output=True)

        prop_id = f"prop-{uuid.uuid4().hex[:8]}"
        wiki_ref: str | None = None
        if vault_dir is not None:
            try:
                from src.wiki.vault import write_or_append_note

                wiki_rel = f"05_rsi_proposals/{prop_id}.md"
                note_body = (
                    f"## 触发指标与研究假设\n\n"
                    f"- 触发指标：`{trigger_metric}`\n"
                    f"- 类别：`{category}`\n"
                    f"- 假设：{hypothesis or '经隔离沙盒验证的结构/配方改进'}\n\n"
                    f"## 变更文件\n\n"
                    + ("\n".join(f"- `{p}`" for p in changed) if changed else "- （无文件变更）")
                    + f"\n\n## Gate A / Gate B 帕累托验证\n\n"
                    f"- Gate A (`pytest`): PASS\n"
                    f"- Gate B Pareto: `{ab_result}`\n"
                    f"- 关联指南：[[04_models_and_recipes/Multi_Engine_Selection]] · [[03_experiments/Evaluation_and_Noise_Band]]\n"
                )
                write_or_append_note(
                    vault_dir,
                    wiki_rel,
                    title=f"RSI Proposal {prop_id}: {trigger_metric}",
                    content=note_body,
                    frontmatter={
                        "id": prop_id,
                        "type": "rsi_proposal",
                        "targets": [target_id] if target_id else [],
                        "tags": ["rsi", "proposal", trigger_metric],
                        "status": "verified" if apply_merge else "draft",
                    },
                    log_entry=f"L3b 沙盒提案 [[05_rsi_proposals/{prop_id}]] 通过 Gate A+B（`{trigger_metric}`）",
                )
                wiki_ref = wiki_rel
            except Exception:
                wiki_ref = None

        prop_status = "COMMITTED" if apply_merge else ("PENDING_REVIEW" if stage_for_review else "COMMITTED")
        proposal = record_evolution_proposal(
            store,
            proposal_id=prop_id,
            parent_proposal_id=parent_proposal_id,
            category=category,
            target_id=target_id,
            trigger_metric=trigger_metric,
            hypothesis=hypothesis or f"Sandboxed RSI optimization for {trigger_metric}",
            changed_files=changed,
            patch_files=patch_contents,
            before_metrics=ab_result.get("before") or {},
            after_metrics=ab_result.get("after") or {},
            pareto=ab_result,
            gate_a_pass=True,
            gate_b_pass=True,
            wiki_ref=wiki_ref,
            commit_sha=commit_sha,
            status=prop_status,
        )

        review_snap = None
        if memory_store is not None and stage_for_review and not apply_merge:
            before_files = {}
            for rel in changed:
                orig_fp = repo_root / rel
                before_files[rel] = orig_fp.read_text(encoding="utf-8")[:2000] if orig_fp.is_file() else None
            review_snap = memory_store.record_review_snapshot(
                entity_type="l3b_patch",
                entity_key=prop_id,
                action_kind="merge",
                review_mode="pre_approval",
                title=f"[L3b] {trigger_metric} ({', '.join(changed[:2]) or 'config'})",
                before={"files": before_files},
                after={"proposal_id": prop_id, "changed_files": changed, "pareto": ab_result, "hypothesis": hypothesis},
                rationale=hypothesis or f"Gate A+B Pareto verified L3b patch for {trigger_metric}",
                evidence={"patch": patch_meta, "ab": ab_result, "proposal_id": prop_id},
                wiki_ref=wiki_ref,
                coalesce_pending=False,
            )
            if review_snap is not None:
                update_proposal(store, prop_id, review_snapshot_id=int(review_snap["id"]))

        res = {
            "verification_status": "AB_PASSED",
            "proposal_id": prop_id,
            "commit": commit_sha,
            "merged": apply_merge,
            "review_snapshot": review_snap,
            "wiki_ref": wiki_ref,
            "changed_files": changed,
            "ab": ab_result,
        }
        store.record_rsi_event(
            layer="L3B_OFFLINE",
            target_id=target_id,
            trigger_metric=trigger_metric,
            before={"patch": patch_meta},
            after=res,
            verification_status="AB_PASSED",
        )
        if memory_store is not None:
            memory_store.upsert_concept(
                f"rsi_win_{trigger_metric}_{uuid.uuid4().hex[:6]}",
                kind="principle",
                role="plain",
                kb_path=wiki_ref or "",
                when_to_read=f"复盘 {trigger_metric} 优化或策划下一轮 RSI 改进时阅读",
                content=f"沙盒 A/B 验证通过（改动：{', '.join(changed) or 'config'}；状态：{prop_status}）：{ab_result}",
                tags=["rsi", "ab_passed", trigger_metric],
                evidence={"patch": patch_meta, "ab": ab_result, "commit": commit_sha, "proposal_id": prop_id},
            )
        return res
    finally:
        if created_wt:
            subprocess.run(["git", "worktree", "remove", "--force", str(wt_dir)], cwd=repo_root, capture_output=True)
            subprocess.run(["git", "branch", "-D", branch], cwd=repo_root, capture_output=True)
        if wt_dir.exists():
            shutil.rmtree(wt_dir, ignore_errors=True)
