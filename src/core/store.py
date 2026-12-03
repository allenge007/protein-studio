"""Single-writer SQLite WAL authoritative store for the v8 autonomous flywheel."""
from __future__ import annotations

from contextlib import closing, contextmanager
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import time
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS targets (
    target_id         TEXT PRIMARY KEY,
    molecule_type     TEXT NOT NULL,
    len_min           INTEGER NOT NULL,
    len_max           INTEGER NOT NULL,
    construct_sha256  TEXT NOT NULL,
    shared_dir        TEXT NOT NULL,
    ctrl_ipsae_min    REAL,
    calibrated_vram_gb REAL,
    target_state      TEXT NOT NULL DEFAULT 'ACTIVE',
    updated_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS arms (
    arm_id            TEXT PRIMARY KEY,
    target_id         TEXT NOT NULL REFERENCES targets(target_id),
    parent_arm_id     TEXT,
    epitope_id        TEXT NOT NULL,
    engine_mode       TEXT NOT NULL,
    recipe_json       TEXT NOT NULL,
    status            TEXT NOT NULL DEFAULT 'ACTIVE',
    round_idx         INTEGER NOT NULL DEFAULT 0,
    best_floor_score  REAL,
    best_single_score REAL,
    stagnant_rounds   INTEGER NOT NULL DEFAULT 0,
    gpu_hours_spent   REAL NOT NULL DEFAULT 0.0,
    priority_ucb      REAL NOT NULL DEFAULT 1.0,
    updated_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS candidates (
    candidate_id       TEXT PRIMARY KEY,
    target_id          TEXT NOT NULL REFERENCES targets(target_id),
    arm_id             TEXT NOT NULL REFERENCES arms(arm_id),
    parent_cid         TEXT,
    parent_backbone_id TEXT NOT NULL,
    cluster_id         TEXT,
    seq_sha256         TEXT NOT NULL,
    sequence           TEXT NOT NULL,
    cdr1               TEXT,
    cdr2               TEXT,
    cdr3               TEXT,
    generation_round   INTEGER NOT NULL DEFAULT 0,
    t0_pass            INTEGER NOT NULL,
    rejection_reasons  TEXT NOT NULL DEFAULT '[]',
    diagnostic_sig     TEXT,
    retention_tier     TEXT NOT NULL DEFAULT 'AUDIT_ONLY',
    cif_relpath        TEXT,
    pae_u8_relpath     TEXT,
    created_at         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cand_target_seq ON candidates(target_id, seq_sha256);
CREATE INDEX IF NOT EXISTS idx_cand_arm_tier   ON candidates(arm_id, retention_tier);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id     TEXT PRIMARY KEY,
    candidate_id      TEXT NOT NULL REFERENCES candidates(candidate_id),
    protocol_digest   TEXT NOT NULL,
    seed              INTEGER NOT NULL,
    tier              TEXT NOT NULL,
    ipsae_min         REAL,
    ipsae_t_to_b      REAL,
    ipsae_b_to_t      REAL,
    ipsae_max         REAL,
    plddt_binder      REAL,
    plddt_complex     REAL,
    assembly_status   TEXT,
    glycan_min_dist_a REAL,
    clash_pairs       INTEGER,
    independent_delta REAL,
    peak_vram_mb      REAL,
    inference_sec     REAL,
    created_at        TEXT NOT NULL,
    UNIQUE(candidate_id, protocol_digest, seed)
);
CREATE INDEX IF NOT EXISTS idx_pred_proto ON predictions(protocol_digest, ipsae_min);

CREATE TABLE IF NOT EXISTS gpu_jobs (
    job_id            TEXT PRIMARY KEY,
    arm_id            TEXT NOT NULL REFERENCES arms(arm_id),
    target_id         TEXT NOT NULL,
    host              TEXT,
    gpu_index         INTEGER,
    pid               INTEGER,
    requested_vram_gb REAL NOT NULL,
    observed_peak_mb  REAL,
    n_preds_planned   INTEGER NOT NULL,
    n_preds_done      INTEGER NOT NULL DEFAULT 0,
    status            TEXT NOT NULL,
    remote_workdir    TEXT,
    error_summary     TEXT,
    payload_json      TEXT NOT NULL DEFAULT '{}',
    started_at        TEXT,
    finished_at       TEXT
);

CREATE TABLE IF NOT EXISTS telemetry_snapshots (
    snap_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    window_start      TEXT NOT NULL,
    window_end        TEXT NOT NULL,
    gpu_useful_ratio  REAL NOT NULL,
    queue_starve_sec  REAL NOT NULL,
    tokens_total      INTEGER NOT NULL,
    valid_eval_count  INTEGER NOT NULL,
    tokens_per_eval   REAL NOT NULL,
    disk_used_gb      REAL NOT NULL,
    db_write_p99_ms   REAL NOT NULL,
    notes_json        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rsi_events (
    event_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    layer               TEXT NOT NULL,
    target_id           TEXT,
    trigger_metric      TEXT NOT NULL,
    before_json         TEXT NOT NULL,
    after_json          TEXT NOT NULL,
    verification_status TEXT NOT NULL,
    created_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS system_flags (
    key        TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS director_runs (
    run_id          TEXT PRIMARY KEY,
    status          TEXT NOT NULL,
    trigger_reason  TEXT NOT NULL,
    trigger_json    TEXT NOT NULL DEFAULT '{}',
    brief_summary   TEXT NOT NULL DEFAULT '',
    conclusion      TEXT NOT NULL DEFAULT '',
    actions_json    TEXT NOT NULL DEFAULT '{}',
    tokens_input    INTEGER NOT NULL DEFAULT 0,
    tokens_output   INTEGER NOT NULL DEFAULT 0,
    tokens_total    INTEGER NOT NULL DEFAULT 0,
    duration_sec    REAL NOT NULL DEFAULT 0.0,
    exit_code       INTEGER,
    log_relpath     TEXT,
    started_at      TEXT NOT NULL,
    finished_at     TEXT
);
CREATE INDEX IF NOT EXISTS idx_director_started ON director_runs(started_at DESC);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class FlywheelStore:
    """SQLite WAL backing store with O(1) writes, global protocol caching, and cold archival."""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=10.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        con.execute("PRAGMA busy_timeout=5000")
        con.execute("PRAGMA foreign_keys=ON")
        con.execute("PRAGMA temp_store=MEMORY")
        return con

    @contextmanager
    def transaction(self):
        with closing(self._connect()) as con:
            try:
                con.execute("BEGIN IMMEDIATE")
                yield con
                con.commit()
            except Exception:
                con.rollback()
                raise

    def init_schema(self) -> None:
        with closing(self._connect()) as con:
            con.executescript(SCHEMA_SQL)
            con.commit()

    def set_flag(self, key: str, value: Any) -> None:
        with self.transaction() as db:
            db.execute(
                "INSERT INTO system_flags(key, value_json, updated_at) VALUES (?,?,?) "
                "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_at=excluded.updated_at",
                (key, json.dumps(value, ensure_ascii=False), utc_now()),
            )

    def get_flag(self, key: str, default: Any = None) -> Any:
        with closing(self._connect()) as db:
            row = db.execute("SELECT value_json FROM system_flags WHERE key=?", (key,)).fetchone()
            return json.loads(row["value_json"]) if row else default

    def upsert_target(
        self,
        target_id: str,
        *,
        molecule_type: str,
        len_min: int,
        len_max: int,
        construct_sha256: str,
        shared_dir: str,
        ctrl_ipsae_min: float | None = None,
        calibrated_vram_gb: float | None = None,
        target_state: str = "ACTIVE",
    ) -> None:
        with self.transaction() as db:
            db.execute(
                """
                INSERT INTO targets(target_id, molecule_type, len_min, len_max, construct_sha256, shared_dir,
                                    ctrl_ipsae_min, calibrated_vram_gb, target_state, updated_at)
                VALUES (?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(target_id) DO UPDATE SET
                    molecule_type=excluded.molecule_type,
                    len_min=excluded.len_min,
                    len_max=excluded.len_max,
                    construct_sha256=excluded.construct_sha256,
                    shared_dir=excluded.shared_dir,
                    ctrl_ipsae_min=COALESCE(excluded.ctrl_ipsae_min, targets.ctrl_ipsae_min),
                    calibrated_vram_gb=COALESCE(excluded.calibrated_vram_gb, targets.calibrated_vram_gb),
                    target_state=excluded.target_state,
                    updated_at=excluded.updated_at
                """,
                (
                    target_id, molecule_type, int(len_min), int(len_max), construct_sha256, shared_dir,
                    ctrl_ipsae_min, calibrated_vram_gb, target_state, utc_now(),
                ),
            )

    def create_arm(
        self,
        arm_id: str,
        *,
        target_id: str,
        epitope_id: str,
        engine_mode: str,
        recipe: dict[str, Any],
        parent_arm_id: str | None = None,
        status: str = "ACTIVE",
        priority_ucb: float = 1.0,
    ) -> None:
        with self.transaction() as db:
            db.execute(
                """
                INSERT INTO arms(arm_id, target_id, parent_arm_id, epitope_id, engine_mode, recipe_json, status, priority_ucb, updated_at)
                VALUES (?,?,?,?,?,?,?,?,?)
                ON CONFLICT(arm_id) DO UPDATE SET
                    recipe_json=excluded.recipe_json,
                    status=excluded.status,
                    updated_at=excluded.updated_at
                """,
                (arm_id, target_id, parent_arm_id, epitope_id, engine_mode, json.dumps(recipe), status, priority_ucb, utc_now()),
            )

    def update_arm(self, arm_id: str, **fields: Any) -> None:
        if not fields:
            return
        allowed = {
            "status", "round_idx", "best_floor_score", "best_single_score",
            "stagnant_rounds", "gpu_hours_spent", "priority_ucb", "recipe_json",
        }
        bad = set(fields) - allowed
        if bad:
            raise ValueError(f"Disallowed arm fields: {sorted(bad)}")
        fields["updated_at"] = utc_now()
        cols = ", ".join(f"{k}=?" for k in fields)
        with self.transaction() as db:
            db.execute(f"UPDATE arms SET {cols} WHERE arm_id=?", (*fields.values(), arm_id))

    def record_candidate(
        self,
        candidate_id: str,
        *,
        target_id: str,
        arm_id: str,
        parent_backbone_id: str,
        sequence: str,
        t0_pass: bool,
        parent_cid: str | None = None,
        cluster_id: str | None = None,
        cdr1: str | None = None,
        cdr2: str | None = None,
        cdr3: str | None = None,
        generation_round: int = 0,
        rejection_reasons: list[str] | None = None,
        diagnostic_sig: str | None = None,
        retention_tier: str = "AUDIT_ONLY",
        cif_relpath: str | None = None,
        pae_u8_relpath: str | None = None,
    ) -> None:
        seq = sequence.strip().upper()
        seq_sha = hashlib.sha256(seq.encode()).hexdigest()
        with self.transaction() as db:
            db.execute(
                """
                INSERT INTO candidates(candidate_id, target_id, arm_id, parent_cid, parent_backbone_id, cluster_id,
                                       seq_sha256, sequence, cdr1, cdr2, cdr3, generation_round, t0_pass,
                                       rejection_reasons, diagnostic_sig, retention_tier, cif_relpath, pae_u8_relpath, created_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(candidate_id) DO UPDATE SET
                    cluster_id=COALESCE(excluded.cluster_id, candidates.cluster_id),
                    t0_pass=excluded.t0_pass,
                    rejection_reasons=excluded.rejection_reasons,
                    diagnostic_sig=COALESCE(excluded.diagnostic_sig, candidates.diagnostic_sig),
                    retention_tier=CASE
                        WHEN excluded.retention_tier='L0_KEEP' THEN 'L0_KEEP'
                        ELSE candidates.retention_tier
                    END,
                    cif_relpath=COALESCE(excluded.cif_relpath, candidates.cif_relpath),
                    pae_u8_relpath=COALESCE(excluded.pae_u8_relpath, candidates.pae_u8_relpath)
                """,
                (
                    candidate_id, target_id, arm_id, parent_cid, parent_backbone_id, cluster_id,
                    seq_sha, seq, cdr1, cdr2, cdr3, int(generation_round), 1 if t0_pass else 0,
                    json.dumps(rejection_reasons or []), diagnostic_sig, retention_tier,
                    cif_relpath, pae_u8_relpath, utc_now(),
                ),
            )

    def record_prediction(
        self,
        prediction_id: str,
        *,
        candidate_id: str,
        protocol_digest: str,
        seed: int,
        tier: str,
        ipsae_min: float | None,
        ipsae_t_to_b: float | None = None,
        ipsae_b_to_t: float | None = None,
        ipsae_max: float | None = None,
        plddt_binder: float | None = None,
        plddt_complex: float | None = None,
        assembly_status: str | None = None,
        glycan_min_dist_a: float | None = None,
        clash_pairs: int | None = None,
        independent_delta: float | None = None,
        peak_vram_mb: float | None = None,
        inference_sec: float | None = None,
    ) -> None:
        with self.transaction() as db:
            db.execute(
                """
                INSERT INTO predictions(prediction_id, candidate_id, protocol_digest, seed, tier,
                                        ipsae_min, ipsae_t_to_b, ipsae_b_to_t, ipsae_max, plddt_binder,
                                        plddt_complex, assembly_status, glycan_min_dist_a, clash_pairs,
                                        independent_delta, peak_vram_mb, inference_sec, created_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(candidate_id, protocol_digest, seed) DO UPDATE SET
                    ipsae_min=excluded.ipsae_min,
                    ipsae_t_to_b=COALESCE(excluded.ipsae_t_to_b, predictions.ipsae_t_to_b),
                    ipsae_b_to_t=COALESCE(excluded.ipsae_b_to_t, predictions.ipsae_b_to_t),
                    ipsae_max=COALESCE(excluded.ipsae_max, predictions.ipsae_max),
                    plddt_binder=COALESCE(excluded.plddt_binder, predictions.plddt_binder),
                    assembly_status=COALESCE(excluded.assembly_status, predictions.assembly_status),
                    glycan_min_dist_a=COALESCE(excluded.glycan_min_dist_a, predictions.glycan_min_dist_a),
                    clash_pairs=COALESCE(excluded.clash_pairs, predictions.clash_pairs),
                    independent_delta=COALESCE(excluded.independent_delta, predictions.independent_delta),
                    peak_vram_mb=COALESCE(excluded.peak_vram_mb, predictions.peak_vram_mb),
                    inference_sec=COALESCE(excluded.inference_sec, predictions.inference_sec)
                """,
                (
                    prediction_id, candidate_id, protocol_digest, int(seed), tier,
                    ipsae_min, ipsae_t_to_b, ipsae_b_to_t, ipsae_max, plddt_binder,
                    plddt_complex, assembly_status, glycan_min_dist_a, clash_pairs,
                    independent_delta, peak_vram_mb, inference_sec, utc_now(),
                ),
            )

    def lookup_cached_prediction(
        self, target_id: str, sequence: str, protocol_digest: str, seed: int
    ) -> dict[str, Any] | None:
        seq_sha = hashlib.sha256(sequence.strip().upper().encode()).hexdigest()
        with closing(self._connect()) as db:
            row = db.execute(
                """
                SELECT p.* FROM predictions p
                JOIN candidates c ON p.candidate_id = c.candidate_id
                WHERE c.target_id=? AND c.seq_sha256=? AND p.protocol_digest=? AND p.seed=?
                LIMIT 1
                """,
                (target_id, seq_sha, protocol_digest, int(seed)),
            ).fetchone()
            return dict(row) if row else None

    def enqueue_job(
        self,
        job_id: str,
        *,
        arm_id: str,
        target_id: str,
        requested_vram_gb: float,
        n_preds_planned: int,
        payload: dict[str, Any] | None = None,
        status: str = "QUEUED",
    ) -> None:
        with self.transaction() as db:
            db.execute(
                """
                INSERT INTO gpu_jobs(job_id, arm_id, target_id, requested_vram_gb, n_preds_planned, status, payload_json, started_at)
                VALUES (?,?,?,?,?,?,?,?)
                """,
                (
                    job_id, arm_id, target_id, float(requested_vram_gb), int(n_preds_planned),
                    status, json.dumps(payload or {}, ensure_ascii=False), utc_now(),
                ),
            )

    def update_job(self, job_id: str, **fields: Any) -> None:
        if not fields:
            return
        allowed = {
            "host", "gpu_index", "pid", "requested_vram_gb", "observed_peak_mb",
            "n_preds_done", "status", "remote_workdir", "error_summary", "started_at", "finished_at", "payload_json",
        }
        bad = set(fields) - allowed
        if bad:
            raise ValueError(f"Disallowed gpu_jobs fields: {sorted(bad)}")
        if "error_summary" in fields and fields["error_summary"] is not None:
            fields["error_summary"] = str(fields["error_summary"])[:512]
        cols = ", ".join(f"{k}=?" for k in fields)
        with self.transaction() as db:
            db.execute(f"UPDATE gpu_jobs SET {cols} WHERE job_id=?", (*fields.values(), job_id))

    def record_telemetry(self, snap: dict[str, Any]) -> int:
        with self.transaction() as db:
            cur = db.execute(
                """
                INSERT INTO telemetry_snapshots(window_start, window_end, gpu_useful_ratio, queue_starve_sec,
                                                tokens_total, valid_eval_count, tokens_per_eval,
                                                disk_used_gb, db_write_p99_ms, notes_json)
                VALUES (?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    snap["window_start"], snap["window_end"], float(snap["gpu_useful_ratio"]),
                    float(snap["queue_starve_sec"]), int(snap["tokens_total"]), int(snap["valid_eval_count"]),
                    float(snap["tokens_per_eval"]), float(snap["disk_used_gb"]), float(snap["db_write_p99_ms"]),
                    json.dumps(snap.get("notes") or {}, ensure_ascii=False),
                ),
            )
            return int(cur.lastrowid)

    def record_rsi_event(
        self,
        *,
        layer: str,
        target_id: str | None,
        trigger_metric: str,
        before: dict[str, Any],
        after: dict[str, Any],
        verification_status: str,
    ) -> int:
        with self.transaction() as db:
            cur = db.execute(
                """
                INSERT INTO rsi_events(layer, target_id, trigger_metric, before_json, after_json, verification_status, created_at)
                VALUES (?,?,?,?,?,?,?)
                """,
                (
                    layer, target_id, trigger_metric,
                    json.dumps(before, ensure_ascii=False),
                    json.dumps(after, ensure_ascii=False),
                    verification_status, utc_now(),
                ),
            )
            return int(cur.lastrowid)

    def top_candidates(self, target_id: str, *, limit: int = 50) -> list[dict[str, Any]]:
        with closing(self._connect()) as db:
            rows = db.execute(
                """
                SELECT c.*, COUNT(p.prediction_id) AS n_seeds,
                       AVG(p.ipsae_min) AS ipsae_mean,
                       MIN(p.ipsae_min) AS ipsae_worst,
                       MAX(p.ipsae_min) AS ipsae_best
                FROM candidates c
                JOIN predictions p ON c.candidate_id = p.candidate_id
                WHERE c.target_id=? AND c.t0_pass=1 AND p.ipsae_min IS NOT NULL
                GROUP BY c.candidate_id
                ORDER BY ipsae_worst DESC, ipsae_mean DESC
                LIMIT ?
                """,
                (target_id, int(limit)),
            ).fetchall()
            return [dict(r) for r in rows]

    def map_elites_grid(self, target_id: str, *, limit_clusters: int = 20) -> list[dict[str, Any]]:
        """Return MAP-Elites Pareto leaders: best candidate per sequence-identity cluster niche."""
        with closing(self._connect()) as db:
            trow = db.execute("SELECT ctrl_ipsae_min FROM targets WHERE target_id=?", (target_id,)).fetchone()
            ctrl = float(trow["ctrl_ipsae_min"]) if trow and trow["ctrl_ipsae_min"] else None
            rows = db.execute(
                """
                SELECT c.candidate_id, c.target_id, c.arm_id, c.cluster_id, c.parent_cid,
                       c.parent_backbone_id, c.generation_round, c.retention_tier,
                       c.cif_relpath, c.pae_u8_relpath, c.cdr3, LENGTH(c.sequence) AS seq_len,
                       a.engine_mode,
                       COUNT(p.prediction_id) AS n_seeds,
                       AVG(p.ipsae_min) AS ipsae_mean,
                       MIN(p.ipsae_min) AS ipsae_worst,
                       MAX(p.ipsae_min) AS ipsae_best,
                       AVG(p.plddt_binder) AS plddt_mean
                FROM candidates c
                LEFT JOIN arms a ON c.arm_id = a.arm_id
                JOIN predictions p ON c.candidate_id = p.candidate_id
                WHERE c.target_id=? AND c.t0_pass=1 AND p.ipsae_min IS NOT NULL
                GROUP BY c.candidate_id
                ORDER BY ipsae_worst DESC, ipsae_mean DESC
                """,
                (target_id,),
            ).fetchall()
        by_cluster: dict[str, dict[str, Any]] = {}
        cluster_counts: dict[str, int] = {}
        for r in rows:
            d = dict(r)
            cl = str(d.get("cluster_id") or d["candidate_id"])
            cluster_counts[cl] = cluster_counts.get(cl, 0) + 1
            if cl not in by_cluster:
                worst = float(d["ipsae_worst"])
                by_cluster[cl] = {
                    "cluster_id": cl,
                    "candidate_id": d["candidate_id"],
                    "arm_id": d["arm_id"],
                    "engine_mode": d.get("engine_mode") or "SEED",
                    "seq_len": int(d["seq_len"]),
                    "n_seeds": int(d["n_seeds"]),
                    "ipsae_worst": round(worst, 4),
                    "ipsae_mean": round(float(d["ipsae_mean"]), 4),
                    "ipsae_best": round(float(d["ipsae_best"]), 4),
                    "plddt_mean": round(float(d["plddt_mean"]), 2) if d.get("plddt_mean") is not None else None,
                    "ctrl_ratio": round(worst / ctrl, 3) if ctrl else None,
                    "has_cif": bool(d.get("cif_relpath")),
                    "has_pae": bool(d.get("pae_u8_relpath")),
                    "cif_relpath": d.get("cif_relpath"),
                    "pae_u8_relpath": d.get("pae_u8_relpath"),
                }
        elites = []
        for cl, item in by_cluster.items():
            item["cluster_members"] = cluster_counts[cl]
            elites.append(item)
        elites.sort(key=lambda x: (-x["ipsae_worst"], -x["ipsae_mean"], x["cluster_id"]))
        return elites[: int(limit_clusters)]

    def query_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with closing(self._connect()) as db:
            return [dict(r) for r in db.execute(sql, params).fetchall()]

    def archive_cold_records(self, archive_dir: Path, *, older_than_days: int = 7) -> dict[str, Any]:
        """Archive terminal AUDIT_ONLY rows older than N days to compressed Parquet and VACUUM."""
        archive_dir.mkdir(parents=True, exist_ok=True)
        cutoff = (datetime.now(timezone.utc) - timedelta(days=older_than_days)).isoformat()
        with closing(self._connect()) as db:
            rows = [
                dict(r) for r in db.execute(
                    """
                    SELECT c.* FROM candidates c
                    JOIN arms a ON c.arm_id = a.arm_id
                    WHERE a.status IN ('CONVERGED', 'STOPPED')
                      AND c.retention_tier = 'AUDIT_ONLY'
                      AND c.created_at < ?
                    """,
                    (cutoff,),
                ).fetchall()
            ]
        if not rows:
            return {"archived": 0, "parquet": None}
        tag = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
        pq_path = archive_dir / f"cold_audit_{tag}.parquet"
        table = pa.Table.from_pylist(rows)
        pq.write_table(table, pq_path, compression="zstd")
        cids = [r["candidate_id"] for r in rows]
        with self.transaction() as db:
            db.executemany("DELETE FROM predictions WHERE candidate_id=?", [(cid,) for cid in cids])
            db.executemany("DELETE FROM candidates WHERE candidate_id=?", [(cid,) for cid in cids])
        with closing(self._connect()) as db:
            db.execute("VACUUM")
        return {"archived": len(rows), "parquet": str(pq_path)}

    def import_from_final_export(self, summary_csv: Path, shared_root: Path | None = None) -> dict[str, int]:
        """Bootstrap the 7 tracks + verified Top-20 L0 assets from a submission final_export CSV."""
        rules = {
            "EGFR": ("VHH", 100, 150, 0.3588, 19.0),
            "TNFA": ("VHH", 100, 150, 0.5368, 17.0),
            "GLP1R": ("VHH", 100, 150, 0.3490, 20.5),
            "TFR1": ("VHH", 100, 150, 0.1489, 21.5),
            "TNFR1": ("VHH", 100, 150, 0.6761, 17.0),
            "TL1A": ("minibinder", 40, 100, 0.5238, 17.5),
            "IL7RA": ("minibinder", 40, 100, 0.5000, 17.0),
        }
        rows = list(csv.DictReader(summary_csv.open()))
        for tid, (mtype, lo, hi, ctrl, vram) in rules.items():
            sdir = str((shared_root / tid) if shared_root else f"runs/_shared_targets/{tid}")
            self.upsert_target(
                tid,
                molecule_type=mtype,
                len_min=lo,
                len_max=hi,
                construct_sha256="changjiang_2026_official",
                shared_dir=sdir,
                ctrl_ipsae_min=ctrl,
                calibrated_vram_gb=vram,
            )
            self.create_arm(
                f"{tid}-seed-export-v8",
                target_id=tid,
                epitope_id="E1",
                engine_mode="PARTIAL_DIFFUSION",
                recipe={"source": "final_export_bootstrap", "t_steps": [0.03, 0.05], "mpnn_per_bb": 9},
            )

        c_cnt, p_cnt = 0, 0
        for r in rows:
            tid = r["target_id"]
            cid = r["candidate_id"]
            arm_id = f"{tid}-seed-export-v8"
            self.record_candidate(
                cid,
                target_id=tid,
                arm_id=arm_id,
                parent_backbone_id=r.get("source_id") or cid,
                sequence=r["sequence"],
                t0_pass=True,
                cluster_id=r.get("cluster_id"),
                cdr1=r.get("cdr1_seq") or None,
                cdr2=r.get("cdr2_seq") or None,
                cdr3=r.get("cdr3_seq") or None,
                diagnostic_sig="OK",
                retention_tier="L0_KEEP",
                cif_relpath=r.get("cif_relpath") or None,
            )
            c_cnt += 1
            for s_str in (r.get("verified_seeds") or "42").split(","):
                s_str = s_str.strip()
                if not s_str:
                    continue
                seed = int(s_str)
                score = float(r.get("ipsae_min_mean") or 0.0)
                if seed != int(r.get("primary_cif_seed") or 42) and r.get("ipsae_min_worst"):
                    score = float(r["ipsae_min_worst"])
                self.record_prediction(
                    f"{cid}:export:{seed}",
                    candidate_id=cid,
                    protocol_digest="esmfold2_full_official_v1",
                    seed=seed,
                    tier="T2",
                    ipsae_min=score,
                    plddt_binder=float(r["plddt_mean"]) if r.get("plddt_mean") else None,
                    assembly_status=r.get("assembly_status") or "PASS",
                    glycan_min_dist_a=float(r["glycan_min_dist_A"]) if r.get("glycan_min_dist_A") else None,
                    independent_delta=0.0,
                )
                p_cnt += 1
        return {"targets": len(rules), "candidates": c_cnt, "predictions": p_cnt}

    def import_seed_catalog(
        self,
        catalog_csv: Path,
        *,
        shared_root: Path | None = None,
        predictions_by_seed_id: dict[str, list[dict[str, Any]]] | None = None,
        protocol_digest_fn: Any | None = None,
        enqueue_unscored: bool = True,
        batch_size: int = 6,
    ) -> dict[str, Any]:
        """Bootstrap clean RSI tracks, standardized seed candidates, verified scores, and baseline jobs.

        Accepts either the canonical catalog (`seed_id,target_id,...,sequence`) or a minimal 3-column CSV
        (`target_id`/`靶点`, `name`, `sequence`/`序列`), automatically deduplicating exact `(target, sequence)`
        pairs and assigning canonical `{TARGET}-seed-{NN}` IDs when missing.
        """
        rules = {
            "EGFR": ("VHH", 100, 150, 0.3588, 19.0),
            "TNFA": ("VHH", 100, 150, 0.5368, 17.0),
            "GLP1R": ("VHH", 100, 150, 0.3490, 20.5),
            "TFR1": ("VHH", 100, 150, 0.1489, 21.5),
            "TNFR1": ("VHH", 100, 150, 0.6761, 17.0),
            "TL1A": ("minibinder", 40, 100, 0.5238, 17.5),
            "IL7RA": ("minibinder", 40, 100, 0.5000, 17.0),
        }
        with catalog_csv.open(encoding="utf-8", newline="") as fh:
            raw_rows = list(csv.DictReader(fh))

        seen_targets: list[str] = []
        for r in raw_rows:
            tid = (r.get("target_id") or r.get("靶点") or "").strip().upper()
            if tid and tid not in seen_targets:
                seen_targets.append(tid)
        for tid in rules:
            if tid not in seen_targets:
                seen_targets.append(tid)

        arms_created = 0
        for tid in seen_targets:
            mtype, lo, hi, ctrl, vram = rules.get(tid, ("VHH", 40, 150, None, 18.0))
            sdir = str((shared_root / tid) if shared_root else f"runs/_shared_targets/{tid}")
            self.upsert_target(
                tid,
                molecule_type=mtype,
                len_min=lo,
                len_max=hi,
                construct_sha256="changjiang_2026_official",
                shared_dir=sdir,
                ctrl_ipsae_min=ctrl,
                calibrated_vram_gb=vram,
            )
            self.create_arm(
                f"{tid}-partial-v8",
                target_id=tid,
                epitope_id="E1",
                engine_mode="PARTIAL_DIFFUSION",
                recipe={
                    "source": "rsi_seed_baseline",
                    "partial_fraction": 0.05,
                    "count": 2,
                    "mpnn_count": 6,
                    "temperature": 0.15,
                    "max_esmfold_candidates": 6,
                },
                status="ACTIVE",
                priority_ucb=1.5,
            )
            arms_created += 1
            if mtype == "VHH":
                self.create_arm(
                    f"{tid}-cdr-v8",
                    target_id=tid,
                    epitope_id="E1",
                    engine_mode="LOCAL_CDR_EVOLVE",
                    recipe={
                        "source": "rsi_seed_baseline",
                        "n_sites": 6,
                        "n_targeted": 3,
                        "n_explore": 1,
                        "keep_top": 2,
                        "max_rounds": 3,
                        "min_ipsae": 0.35,
                        "max_ipsae": 0.65,
                    },
                    status="ACTIVE",
                    priority_ucb=1.2,
                )
                arms_created += 1

        dedup_seen: set[tuple[str, str]] = set()
        per_target_seq_idx: dict[str, int] = {}
        unscored_by_target: dict[str, list[dict[str, Any]]] = {}
        c_cnt, p_cnt, dup_skipped = 0, 0, 0

        for r in raw_rows:
            tid = (r.get("target_id") or r.get("靶点") or "").strip().upper()
            seq = (r.get("sequence") or r.get("序列") or "").strip().upper()
            if not tid or not seq:
                continue
            if (tid, seq) in dedup_seen:
                dup_skipped += 1
                continue
            dedup_seen.add((tid, seq))
            per_target_seq_idx[tid] = per_target_seq_idx.get(tid, 0) + 1
            cid = (r.get("seed_id") or "").strip() or f"{tid}-seed-{per_target_seq_idx[tid]:02d}"
            arm_id = f"{tid}-partial-v8"
            cif_rel = (r.get("cif_relpath") or "").strip() or None
            pae_rel = (r.get("pae_u8_relpath") or "").strip() or None
            cluster_id = (r.get("cluster_id") or "").strip() or f"{tid}-C{per_target_seq_idx[tid]:02d}"

            self.record_candidate(
                cid,
                target_id=tid,
                arm_id=arm_id,
                parent_backbone_id=cid,
                cluster_id=cluster_id,
                sequence=seq,
                cdr1=(r.get("cdr1") or r.get("cdr1_seq") or "").strip() or None,
                cdr2=(r.get("cdr2") or r.get("cdr2_seq") or "").strip() or None,
                cdr3=(r.get("cdr3") or r.get("cdr3_seq") or "").strip() or None,
                generation_round=0,
                t0_pass=True,
                rejection_reasons=[],
                diagnostic_sig="OK" if cif_rel else None,
                retention_tier="L0_KEEP",
                cif_relpath=cif_rel,
                pae_u8_relpath=pae_rel,
            )
            c_cnt += 1

            pred_records: list[dict[str, Any]] = []
            if predictions_by_seed_id and cid in predictions_by_seed_id:
                pred_records = list(predictions_by_seed_id[cid])
            elif (r.get("init_ipsae_mean") or "").strip():
                mean_v = float(r["init_ipsae_mean"])
                worst_v = float(r["init_ipsae_worst"]) if (r.get("init_ipsae_worst") or "").strip() else mean_v
                plddt_v = float(r["init_plddt_binder"]) if (r.get("init_plddt_binder") or "").strip() else None
                seeds_list = [int(s.strip()) for s in (r.get("verified_seeds") or "42").split(",") if s.strip()]
                for idx_s, sd in enumerate(seeds_list):
                    pred_records.append({
                        "seed": sd,
                        "tier": "T2" if sd == 42 else "T2_STABILITY",
                        "ipsae_min": mean_v if idx_s == 0 else worst_v,
                        "plddt_binder": plddt_v,
                        "assembly_status": "PASS",
                        "independent_delta": 0.0,
                    })

            if pred_records:
                for pr in pred_records:
                    sd = int(pr["seed"])
                    digest = (
                        protocol_digest_fn(tid, seq, sd)
                        if protocol_digest_fn is not None
                        else "esmfold2_full_official_v1"
                    )
                    self.record_prediction(
                        f"{cid}:seed:{sd}",
                        candidate_id=cid,
                        protocol_digest=digest,
                        seed=sd,
                        tier=str(pr.get("tier") or ("T2" if sd == 42 else "T2_STABILITY")),
                        ipsae_min=float(pr["ipsae_min"]) if pr.get("ipsae_min") is not None else None,
                        ipsae_t_to_b=float(pr["ipsae_t_to_b"]) if pr.get("ipsae_t_to_b") is not None else None,
                        ipsae_b_to_t=float(pr["ipsae_b_to_t"]) if pr.get("ipsae_b_to_t") is not None else None,
                        ipsae_max=float(pr["ipsae_max"]) if pr.get("ipsae_max") is not None else None,
                        plddt_binder=float(pr["plddt_binder"]) if pr.get("plddt_binder") is not None else None,
                        plddt_complex=float(pr["plddt_complex"]) if pr.get("plddt_complex") is not None else None,
                        assembly_status=pr.get("assembly_status") or "PASS",
                        glycan_min_dist_a=float(pr["glycan_min_dist_a"]) if pr.get("glycan_min_dist_a") is not None else None,
                        clash_pairs=int(pr["clash_pairs"]) if pr.get("clash_pairs") is not None else None,
                        independent_delta=float(pr["independent_delta"]) if pr.get("independent_delta") is not None else 0.0,
                        peak_vram_mb=float(pr["peak_vram_mb"]) if pr.get("peak_vram_mb") is not None else None,
                        inference_sec=float(pr["inference_sec"]) if pr.get("inference_sec") is not None else None,
                    )
                    p_cnt += 1
            elif enqueue_unscored:
                unscored_by_target.setdefault(tid, []).append({
                    "candidate_id": cid,
                    "sequence": seq,
                    "parent_backbone_id": cid,
                })

        # Update each target's primary arm with its imported seed baseline scores
        for tid in seen_targets:
            arm_id = f"{tid}-partial-v8"
            single_row = self.query_all(
                "SELECT MAX(p.ipsae_min) AS best FROM predictions p JOIN candidates c ON p.candidate_id=c.candidate_id WHERE c.target_id=?",
                (tid,),
            )
            floor_row = self.query_all(
                """
                SELECT MIN(p.ipsae_min) AS floor_v, COUNT(*) AS ns
                FROM predictions p JOIN candidates c ON p.candidate_id=c.candidate_id
                WHERE c.target_id=? AND p.ipsae_min IS NOT NULL
                GROUP BY c.candidate_id HAVING ns >= 3
                ORDER BY floor_v DESC LIMIT 1
                """,
                (tid,),
            )
            best_s = round(float(single_row[0]["best"]), 4) if single_row and single_row[0]["best"] is not None else None
            best_f = round(float(floor_row[0]["floor_v"]), 4) if floor_row and floor_row[0]["floor_v"] is not None else None
            if best_s is not None or best_f is not None:
                self.update_arm(arm_id, best_single_score=best_s, best_floor_score=best_f)

        jobs_queued = 0
        if enqueue_unscored:
            bs = max(1, int(batch_size))
            for tid, items in sorted(unscored_by_target.items()):
                vram = rules.get(tid, ("VHH", 40, 150, None, 18.0))[4]
                for idx_b in range(0, len(items), bs):
                    chunk = items[idx_b : idx_b + bs]
                    jid = f"job-seedbase-{tid}-{idx_b // bs + 1:02d}"
                    self.enqueue_job(
                        jid,
                        arm_id=f"{tid}-partial-v8",
                        target_id=tid,
                        requested_vram_gb=vram,
                        n_preds_planned=len(chunk),
                        payload={
                            "kind": "ESMFOLD2_SCORE",
                            "environment": "env_esmfold2_full",
                            "seed_baseline": True,
                            "candidates": chunk,
                            "seeds": [42],
                        },
                    )
                    jobs_queued += 1

        return {
            "targets": len(seen_targets),
            "arms": arms_created,
            "candidates": c_cnt,
            "duplicates_skipped": dup_skipped,
            "predictions": p_cnt,
            "unscored_seeds": sum(len(v) for v in unscored_by_target.values()),
            "baseline_jobs_queued": jobs_queued,
        }

    # --- Event-Driven Research Director audit trail --------------------------

    def start_director_run(
        self,
        run_id: str,
        *,
        trigger_reason: str,
        trigger_info: dict[str, Any] | None = None,
        brief_summary: str = "",
        log_relpath: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        with self.transaction() as db:
            db.execute(
                """
                INSERT INTO director_runs(
                    run_id, status, trigger_reason, trigger_json, brief_summary, log_relpath, started_at
                )
                VALUES (?, 'RUNNING', ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    str(trigger_reason),
                    json.dumps(trigger_info or {}, ensure_ascii=False),
                    str(brief_summary or ""),
                    log_relpath,
                    now,
                ),
            )
        return self.get_director_run(run_id)  # type: ignore[return-value]

    def finish_director_run(
        self,
        run_id: str,
        *,
        status: str,
        conclusion: str = "",
        actions: dict[str, Any] | None = None,
        tokens_input: int = 0,
        tokens_output: int = 0,
        tokens_total: int = 0,
        duration_sec: float = 0.0,
        exit_code: int | None = None,
    ) -> dict[str, Any] | None:
        now = utc_now()
        eff_total = int(tokens_total) if int(tokens_total) > 0 else int(tokens_input) + int(tokens_output)
        with self.transaction() as db:
            db.execute(
                """
                UPDATE director_runs
                SET status=?, conclusion=?, actions_json=?,
                    tokens_input=?, tokens_output=?, tokens_total=?,
                    duration_sec=?, exit_code=?, finished_at=?
                WHERE run_id=?
                """,
                (
                    str(status),
                    str(conclusion or ""),
                    json.dumps(actions or {}, ensure_ascii=False),
                    int(tokens_input),
                    int(tokens_output),
                    eff_total,
                    round(float(duration_sec), 2),
                    exit_code,
                    now,
                    run_id,
                ),
            )
        return self.get_director_run(run_id)

    def _hydrate_director_run(self, row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        d = dict(row)
        d["trigger"] = json.loads(d.get("trigger_json") or "{}")
        d["actions"] = json.loads(d.get("actions_json") or "{}")
        return d

    def get_director_run(self, run_id: str) -> dict[str, Any] | None:
        rows = self.query_all("SELECT * FROM director_runs WHERE run_id=?", (run_id,))
        return self._hydrate_director_run(rows[0]) if rows else None

    def list_director_runs(self, *, limit: int = 25) -> list[dict[str, Any]]:
        rows = self.query_all(
            "SELECT * FROM director_runs ORDER BY started_at DESC LIMIT ?",
            (max(1, int(limit)),),
        )
        return [self._hydrate_director_run(r) for r in rows if r is not None]  # type: ignore[misc]

    def director_tokens_since(self, since_iso: str) -> int:
        rows = self.query_all(
            "SELECT COALESCE(SUM(tokens_total), 0) AS tok FROM director_runs WHERE started_at >= ?",
            (since_iso,),
        )
        return int(rows[0]["tok"] or 0) if rows else 0

    def director_stats_24h(self) -> dict[str, Any]:
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
        rows = self.query_all(
            """
            SELECT COUNT(*) AS n, COALESCE(SUM(tokens_total), 0) AS tok
            FROM director_runs
            WHERE started_at >= ? AND status IN ('RUNNING', 'SUCCEEDED', 'FAILED', 'TIMEOUT')
            """,
            (cutoff,),
        )
        runs_24h = int(rows[0]["n"] or 0) if rows else 0
        tokens_24h = int(rows[0]["tok"] or 0) if rows else 0
        last_rows = self.query_all(
            """
            SELECT * FROM director_runs
            WHERE status IN ('SUCCEEDED', 'FAILED', 'TIMEOUT')
            ORDER BY COALESCE(finished_at, started_at) DESC LIMIT 1
            """
        )
        running_rows = self.query_all(
            "SELECT * FROM director_runs WHERE status='RUNNING' ORDER BY started_at DESC LIMIT 1"
        )
        eval_rows = self.query_all("SELECT COUNT(*) AS n FROM predictions WHERE created_at >= ?", (cutoff,))
        evals_24h = int(eval_rows[0]["n"] or 0) if eval_rows else 0
        return {
            "runs_24h": runs_24h,
            "tokens_24h": tokens_24h,
            "evals_24h": evals_24h,
            "last_run": self._hydrate_director_run(last_rows[0]) if last_rows else None,
            "running_run": self._hydrate_director_run(running_rows[0]) if running_rows else None,
        }
