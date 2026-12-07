"""DGM / AlphaEvolve-inspired Evolutionary Archive for verifiable L3b strategy, skill, and code proposals."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any
import uuid

from src.core.config import immutable_referee_paths
from src.core.store import FlywheelStore, utc_now

ARCHIVE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS evolution_archive (
    proposal_id         TEXT PRIMARY KEY,
    parent_proposal_id  TEXT,
    category            TEXT NOT NULL DEFAULT 'code_patch'
                        CHECK(category IN ('code_patch','engine_trial','policy_shift','skill_update')),
    target_id           TEXT,
    trigger_metric      TEXT NOT NULL,
    hypothesis          TEXT NOT NULL DEFAULT '',
    changed_files_json  TEXT NOT NULL DEFAULT '[]',
    patch_files_json    TEXT NOT NULL DEFAULT '{}',
    before_metrics_json TEXT NOT NULL DEFAULT '{}',
    after_metrics_json  TEXT NOT NULL DEFAULT '{}',
    pareto_json         TEXT NOT NULL DEFAULT '{}',
    gate_a_pass         INTEGER NOT NULL DEFAULT 0,
    gate_b_pass         INTEGER NOT NULL DEFAULT 0,
    wiki_ref            TEXT,
    review_snapshot_id  INTEGER,
    commit_sha          TEXT,
    status              TEXT NOT NULL DEFAULT 'PENDING_REVIEW'
                        CHECK(status IN ('PENDING_REVIEW','COMMITTED','ROLLED_BACK','REJECTED','FAILED')),
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_archive_status ON evolution_archive(status, created_at DESC);
"""


def ensure_archive_schema(store: FlywheelStore) -> None:
    with store.transaction() as db:
        db.executescript(ARCHIVE_SCHEMA_SQL)


def _hydrate_row(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out["changed_files"] = json.loads(out.pop("changed_files_json", "[]") or "[]")
    out["patch_files"] = json.loads(out.pop("patch_files_json", "{}") or "{}")
    out["before_metrics"] = json.loads(out.pop("before_metrics_json", "{}") or "{}")
    out["after_metrics"] = json.loads(out.pop("after_metrics_json", "{}") or "{}")
    out["pareto"] = json.loads(out.pop("pareto_json", "{}") or "{}")
    return out


def record_evolution_proposal(
    store: FlywheelStore,
    *,
    category: str,
    trigger_metric: str,
    hypothesis: str,
    changed_files: list[str],
    patch_files: dict[str, str] | None = None,
    before_metrics: dict[str, Any] | None = None,
    after_metrics: dict[str, Any] | None = None,
    pareto: dict[str, Any] | None = None,
    gate_a_pass: bool = False,
    gate_b_pass: bool = False,
    parent_proposal_id: str | None = None,
    target_id: str | None = None,
    wiki_ref: str | None = None,
    review_snapshot_id: int | None = None,
    commit_sha: str | None = None,
    status: str = "PENDING_REVIEW",
    proposal_id: str | None = None,
) -> dict[str, Any]:
    ensure_archive_schema(store)
    pid = proposal_id or f"prop-{uuid.uuid4().hex[:8]}"
    now = utc_now()
    with store.transaction() as db:
        db.execute(
            """
            INSERT INTO evolution_archive(
                proposal_id, parent_proposal_id, category, target_id, trigger_metric, hypothesis,
                changed_files_json, patch_files_json, before_metrics_json, after_metrics_json, pareto_json,
                gate_a_pass, gate_b_pass, wiki_ref, review_snapshot_id, commit_sha, status, created_at, updated_at
            )
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                pid,
                parent_proposal_id,
                category,
                target_id,
                trigger_metric,
                hypothesis,
                json.dumps(list(changed_files), ensure_ascii=False),
                json.dumps(dict(patch_files or {}), ensure_ascii=False),
                json.dumps(dict(before_metrics or {}), ensure_ascii=False),
                json.dumps(dict(after_metrics or {}), ensure_ascii=False),
                json.dumps(dict(pareto or {}), ensure_ascii=False),
                1 if gate_a_pass else 0,
                1 if gate_b_pass else 0,
                wiki_ref,
                review_snapshot_id,
                commit_sha,
                status,
                now,
                now,
            ),
        )
    return get_proposal(store, pid)  # type: ignore[return-value]


def _archive_table_exists(store: FlywheelStore) -> bool:
    rows = store.query_all("SELECT 1 FROM sqlite_master WHERE type='table' AND name='evolution_archive' LIMIT 1")
    return bool(rows)


def get_proposal(store: FlywheelStore, proposal_id: str) -> dict[str, Any] | None:
    if getattr(store, "read_only", False):
        if not _archive_table_exists(store):
            return None
    else:
        ensure_archive_schema(store)
    rows = store.query_all("SELECT * FROM evolution_archive WHERE proposal_id=?", (proposal_id,))
    return _hydrate_row(rows[0]) if rows else None


def list_archive(store: FlywheelStore, *, status: str | None = None, limit: int = 40) -> list[dict[str, Any]]:
    if getattr(store, "read_only", False):
        if not _archive_table_exists(store):
            return []
    else:
        ensure_archive_schema(store)
    if status and status != "all":
        rows = store.query_all(
            "SELECT * FROM evolution_archive WHERE status=? ORDER BY created_at DESC LIMIT ?",
            (status, int(limit)),
        )
    else:
        rows = store.query_all("SELECT * FROM evolution_archive ORDER BY created_at DESC LIMIT ?", (int(limit),))
    return [_hydrate_row(r) for r in rows]


def update_proposal(
    store: FlywheelStore,
    proposal_id: str,
    *,
    status: str | None = None,
    review_snapshot_id: int | None = None,
    commit_sha: str | None = None,
    wiki_ref: str | None = None,
) -> dict[str, Any] | None:
    ensure_archive_schema(store)
    sets = ["updated_at=?"]
    vals: list[Any] = [utc_now()]
    if status is not None:
        sets.append("status=?")
        vals.append(status)
    if review_snapshot_id is not None:
        sets.append("review_snapshot_id=?")
        vals.append(int(review_snapshot_id))
    if commit_sha is not None:
        sets.append("commit_sha=?")
        vals.append(commit_sha)
    if wiki_ref is not None:
        sets.append("wiki_ref=?")
        vals.append(wiki_ref)
    vals.append(proposal_id)
    with store.transaction() as db:
        db.execute(f"UPDATE evolution_archive SET {', '.join(sets)} WHERE proposal_id=?", vals)
    return get_proposal(store, proposal_id)


def apply_archived_patch(repo_root: Path, store: FlywheelStore, proposal_id: str, *, git_commit: bool = False) -> dict[str, Any]:
    """Apply a Gate-A/B verified patch bundle from evolution_archive upon human Review Commit approval."""
    prop = get_proposal(store, proposal_id)
    if not prop:
        raise ValueError(f"Evolution proposal not found: {proposal_id}")
    if not (prop["gate_a_pass"] and prop["gate_b_pass"]):
        raise ValueError(f"Refusing to apply unverified proposal {proposal_id} (Gate A/B not both passed)")

    root = Path(repo_root).resolve()
    protected = set(immutable_referee_paths(root))
    patch_files: dict[str, str] = dict(prop.get("patch_files") or {})
    tampered = sorted(rel for rel in patch_files if rel.lstrip("./") in protected)
    if tampered:
        raise ValueError(f"Hermetic Referee Guard blocked patch to immutable files: {tampered}")

    written: list[str] = []
    for rel, content in patch_files.items():
        clean = str(rel).lstrip("/")
        dst = (root / clean).resolve()
        if not str(dst).startswith(str(root) + "/"):
            raise ValueError(f"Patch path escapes repository root: {rel}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(str(content), encoding="utf-8")
        written.append(clean)

    commit_sha = None
    if git_commit and written:
        subprocess.run(["git", "add", "--", *written], cwd=root, check=True, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", f"rsi(approved): {prop['trigger_metric']} [{proposal_id}]"],
            cwd=root,
            check=True,
            capture_output=True,
        )
        commit_sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
        ).stdout.strip()

    updated = update_proposal(store, proposal_id, status="COMMITTED", commit_sha=commit_sha)
    return {"ok": True, "proposal_id": proposal_id, "written_files": written, "commit_sha": commit_sha, "proposal": updated}
