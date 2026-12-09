"""Dashboard & worker reliability regression tests (Rounds 18-22)."""
from __future__ import annotations

import json
from pathlib import Path
import threading
import urllib.error
import urllib.request

from src.core import FlywheelStore
from src.dashboard import build_overview_payload, create_dashboard_server
from src.dashboard.server import (
    _resolve_under_runs,
    build_candidate_detail,
    build_candidates_payload,
    build_memory_overview,
)
from src.memory import MemoryStore, bootstrap_protein_memory
from tests._dashboard_helpers import _post_json


def test_round18_codex_r17_findings_closed(tmp_path: Path, monkeypatch):
    import sqlite3
    import threading as _threading
    import time as _time
    from src.compute import hub_client
    from src.core.store import FlywheelStore
    from src.dashboard import server as dash_server
    from src.worker.runner import FlywheelRunner

    # 1. R17 #3: Non-1:1 gen-to-eval histories preserve exact round_idx while still repairing explicit empty rounds
    db_path = tmp_path / "fw_r18.sqlite"
    store = FlywheelStore(db_path)
    store.upsert_target(
        "MUC1",
        molecule_type="VHH",
        len_min=100,
        len_max=140,
        construct_sha256="r18sha",
        shared_dir=str(tmp_path / "shared"),
    )
    store.create_arm("arm-non11-a", target_id="MUC1", epitope_id="ep1", engine_mode="RFD4", recipe={"max_rounds": 10}, status="ACTIVE")
    store.update_arm("arm-non11-a", round_idx=1)
    with store.transaction() as db:
        for gjid in ("g18-a1", "g18-a2"):
            db.execute(
                "INSERT INTO gpu_jobs(job_id, arm_id, target_id, requested_vram_gb, n_preds_planned, n_preds_done, status, payload_json, started_at, finished_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (gjid, "arm-non11-a", "MUC1", 22.0, 4, 4, "SUCCEEDED", json.dumps({"kind": "PROTEINMPNN_DESIGN", "next_jobs_enqueued": 1}), "2026-01-01T00:01:00Z", "2026-01-01T00:02:00Z"),
            )
        db.execute(
            "INSERT INTO gpu_jobs(job_id, arm_id, target_id, requested_vram_gb, n_preds_planned, n_preds_done, status, payload_json, started_at, finished_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("e18-a1", "arm-non11-a", "MUC1", 22.0, 1, 1, "SUCCEEDED", json.dumps({"kind": "ESMFOLD2_SCORE", "shard_group_id": "sg-a1"}), "2026-01-01T00:03:00Z", "2026-01-01T00:04:00Z"),
        )
        store.record_shard_group_finalized_locked(db, "arm-non11-a", "sg-a1")

    store.create_arm("arm-non11-b", target_id="MUC1", epitope_id="ep2", engine_mode="RFD4", recipe={"max_rounds": 10}, status="ACTIVE")
    store.update_arm("arm-non11-b", round_idx=2)
    with store.transaction() as db:
        db.execute(
            "INSERT INTO gpu_jobs(job_id, arm_id, target_id, requested_vram_gb, n_preds_planned, n_preds_done, status, payload_json, started_at, finished_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("g18-b1", "arm-non11-b", "MUC1", 22.0, 4, 4, "SUCCEEDED", json.dumps({"kind": "PROTEINMPNN_DESIGN", "next_jobs_enqueued": 2}), "2026-01-01T00:01:00Z", "2026-01-01T00:02:00Z"),
        )
        for ejid, sgid in (("e18-b1", "sg-b1"), ("e18-b2", "sg-b2")):
            db.execute(
                "INSERT INTO gpu_jobs(job_id, arm_id, target_id, requested_vram_gb, n_preds_planned, n_preds_done, status, payload_json, started_at, finished_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (ejid, "arm-non11-b", "MUC1", 22.0, 1, 1, "SUCCEEDED", json.dumps({"kind": "ESMFOLD2_SCORE", "shard_group_id": sgid}), "2026-01-01T00:03:00Z", "2026-01-01T00:04:00Z"),
            )
            store.record_shard_group_finalized_locked(db, "arm-non11-b", sgid)
        db.execute(
            "INSERT INTO gpu_jobs(job_id, arm_id, target_id, requested_vram_gb, n_preds_planned, n_preds_done, status, payload_json, started_at, finished_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("g18-b-empty", "arm-non11-b", "MUC1", 22.0, 4, 0, "SUCCEEDED", json.dumps({"kind": "PROTEINMPNN_DESIGN", "empty_round_closed": True}), "2026-01-01T00:05:00Z", "2026-01-01T00:06:00Z"),
        )

    class _R18Backend:
        def __init__(self):
            self.collect_calls = 0
            self.cleanup_calls: list[str] = []
            self.in_collect = _threading.Event()
            self.release_collect = _threading.Event()
            self.inspect_fn = lambda job: {"status": "RUNNING", "n_preds_done": 0}
            self.dispatch_fn = lambda _job, _gpu: {"status": "BLOCKED"}

        def probe_gpus(self):
            return []

        def inspect_job(self, job):
            return self.inspect_fn(job)

        def dispatch_job(self, job, gpu):
            return self.dispatch_fn(job, gpu)

        def collect_and_score(self, _job, _scratch):
            self.collect_calls += 1
            self.in_collect.set()
            assert self.release_collect.wait(timeout=5.0)
            return [
                {
                    "prediction_id": "pred-r18-cross",
                    "protocol_digest": "proto-r18",
                    "candidate_id": "cand-r18-cross",
                    "arm_id": "arm-cross18",
                    "parent_backbone_id": "bb-18",
                    "sequence": "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGVYGMDVWGQGTTVTVSS",
                    "t0_pass": True,
                    "seed": 42,
                    "ipsae_min": 0.45,
                    "inference_sec": 360.0,
                    "peak_vram_mb": 12000.0,
                }
            ]

        def cleanup_remote(self, job):
            self.cleanup_calls.append(str(job.get("job_id") or ""))

    backend = _R18Backend()
    runner_a = FlywheelRunner(store, backend)  # type: ignore[arg-type]
    runner_b = FlywheelRunner(FlywheelStore(db_path), backend)  # type: ignore[arg-type]

    runner_a.reconcile_on_startup()
    assert store.query_all("SELECT round_idx FROM arms WHERE arm_id='arm-non11-a'")[0]["round_idx"] == 1
    assert store.query_all("SELECT round_idx FROM arms WHERE arm_id='arm-non11-b'")[0]["round_idx"] == 3
    runner_a.reconcile_on_startup()
    assert store.query_all("SELECT round_idx FROM arms WHERE arm_id='arm-non11-b'")[0]["round_idx"] == 3

    # 2. R17 #4: Two separate FlywheelRunner instances sharing same DB serialize _settle_one (1 collect_and_score call)
    store.create_arm("arm-cross18", target_id="MUC1", epitope_id="ep3", engine_mode="RFD4", recipe={"max_rounds": 10})
    store.enqueue_job(
        "job-cross18",
        arm_id="arm-cross18",
        target_id="MUC1",
        requested_vram_gb=22.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "shard_group_id": "sh-cross18"},
        status="RUNNING",
    )
    j_cross = store.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-cross18'")[0]
    res_cross: list[dict[str, Any]] = []
    err_cross: list[BaseException] = []

    def _settle_with(r_inst):
        try:
            res_cross.append(r_inst._settle_one(j_cross))
        except BaseException as exc:
            err_cross.append(exc)

    ts_a = _threading.Thread(target=_settle_with, args=(runner_a,))
    ts_a.start()
    assert backend.in_collect.wait(timeout=5.0)
    ts_b = _threading.Thread(target=_settle_with, args=(runner_b,))
    ts_b.start()
    _time.sleep(0.05)
    backend.release_collect.set()
    ts_a.join(timeout=5.0)
    ts_b.join(timeout=5.0)
    assert not err_cross and len(res_cross) == 2
    assert backend.collect_calls == 1
    assert any(r.get("already_settled") is True for r in res_cross)
    arm_cross = store.query_all("SELECT round_idx, gpu_hours_spent FROM arms WHERE arm_id='arm-cross18'")[0]
    assert arm_cross["round_idx"] == 1 and abs(float(arm_cross["gpu_hours_spent"]) - 0.1) < 1e-6

    # 3. R17 #9a: Two-runner retry CAS — stale OOM FAILED observation never resets already-dispatched attempt 2
    store.create_arm("arm-cas18", target_id="MUC1", epitope_id="ep4", engine_mode="RFD4", recipe={"max_rounds": 10})
    attempt1_payload = {"kind": "ESMFOLD2_SCORE", "retry_count": 0, "dispatch_attempt": 1, "hub_job_id": "hub-a1"}
    attempt2_payload = {"kind": "ESMFOLD2_SCORE", "retry_count": 1, "dispatch_attempt": 2, "hub_job_id": "hub-a2"}
    with store.transaction() as db:
        db.execute(
            "INSERT INTO gpu_jobs(job_id, arm_id, target_id, requested_vram_gb, n_preds_planned, n_preds_done, status, host, gpu_index, pid, remote_workdir, payload_json, started_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("job-cas18", "arm-cas18", "MUC1", 22.0, 1, 0, "RUNNING", "n1", 0, 101, "/rw/j18", json.dumps(attempt1_payload), "2026-01-01T00:00:00Z"),
        )
    b_in_inspect = _threading.Event()
    allow_b_proceed = _threading.Event()

    def _raced_inspect(job):
        if str(job.get("job_id")) == "job-cas18":
            b_in_inspect.set()
            assert allow_b_proceed.wait(timeout=5.0)
            return {"status": "FAILED", "n_preds_done": 0, "error": "CUDA out of memory"}
        return {"status": "RUNNING", "n_preds_done": 0}

    backend.inspect_fn = _raced_inspect
    backend.cleanup_calls.clear()
    tick_b_err: list[BaseException] = []

    def _run_tick_b():
        try:
            runner_b.tick(dry_run=False)
        except BaseException as exc:
            tick_b_err.append(exc)

    tb_tick = _threading.Thread(target=_run_tick_b)
    tb_tick.start()
    assert b_in_inspect.wait(timeout=5.0)
    # Runner A already requeued & dispatched attempt 2 before Runner B returns from inspect_job
    store.update_job(
        "job-cas18",
        status="RUNNING",
        host="n2",
        gpu_index=1,
        pid=202,
        remote_workdir="/rw/j18-a2",
        payload_json=json.dumps(attempt2_payload),
        started_at="2026-01-01T00:05:00Z",
    )
    allow_b_proceed.set()
    tb_tick.join(timeout=5.0)
    assert not tick_b_err
    cas_after = store.query_all("SELECT status, pid, remote_workdir, payload_json FROM gpu_jobs WHERE job_id='job-cas18'")[0]
    assert cas_after["status"] == "RUNNING"
    assert cas_after["pid"] == 202
    assert cas_after["remote_workdir"] == "/rw/j18-a2"
    assert json.loads(cas_after["payload_json"])["retry_count"] == 1
    assert "job-cas18" not in backend.cleanup_calls

    # 4. R17 #9b: Corrupt pending_job_cleanups snapshots fail closed without cleanup_remote or deleting rows
    backend.cleanup_calls.clear()
    with store.transaction() as db:
        db.execute(
            "INSERT INTO pending_job_cleanups(job_id, scratch_dir, tar_path, job_snapshot_json, created_at) VALUES (?,?,?,?,?)",
            ("bad-json-18", None, None, "{corrupt", "2026-01-01T00:00:00Z"),
        )
        db.execute(
            "INSERT INTO pending_job_cleanups(job_id, scratch_dir, tar_path, job_snapshot_json, created_at) VALUES (?,?,?,?,?)",
            ("empty-doc-18", None, None, "{}", "2026-01-01T00:00:00Z"),
        )
    cleared18 = runner_a._drain_pending_job_cleanups()
    assert cleared18 == 0
    assert backend.cleanup_calls == []
    assert len(store.list_pending_job_cleanups()) == 2

    # 5. R17 #9c: Concurrent legacy init_schema() migration succeeds without duplicate column error
    con_mig_path = tmp_path / "legacy_conc_r18.sqlite"
    con_m = sqlite3.connect(con_mig_path)
    con_m.execute("CREATE TABLE pending_job_cleanups (job_id TEXT PRIMARY KEY, scratch_dir TEXT, tar_path TEXT, created_at TEXT NOT NULL)")
    con_m.execute(
        "INSERT INTO pending_job_cleanups(job_id, scratch_dir, tar_path, created_at) VALUES (?,?,?,?)",
        ("j-mig18", None, None, "2026-01-01T00:00:00Z"),
    )
    con_m.commit()
    con_m.close()

    mig_errors: list[BaseException] = []
    mig_barrier = _threading.Barrier(2)
    orig_alter = "ALTER TABLE pending_job_cleanups ADD COLUMN job_snapshot_json TEXT"
    real_init = FlywheelStore.init_schema

    def _synced_init(self_s):
        mig_barrier.wait(timeout=5.0)
        return real_init(self_s)

    with monkeypatch.context() as mp:
        mp.setattr(FlywheelStore, "init_schema", _synced_init)

        def _open_store():
            try:
                FlywheelStore(con_mig_path)
            except BaseException as exc:
                mig_errors.append(exc)

        tm1 = _threading.Thread(target=_open_store)
        tm2 = _threading.Thread(target=_open_store)
        tm1.start()
        tm2.start()
        tm1.join(timeout=5.0)
        tm2.join(timeout=5.0)
    assert not mig_errors and orig_alter
    mig_rows = FlywheelStore(con_mig_path).list_pending_job_cleanups()
    assert len(mig_rows) == 1 and mig_rows[0]["job_id"] == "j-mig18"

    # 6. R17 #10: Cold-cache zero-GPU reverse race advances watermark without populating cache with older GPUs
    with dash_server._CLUSTER_CACHE_LOCK:
        dash_server._CLUSTER_CACHE.clear()
        dash_server._CLUSTER_CACHE_WATERMARK.clear()
    cold_state = {"mode": "older_gpu"}
    cold_older_started = _threading.Event()
    cold_zero_done = _threading.Event()

    class _ColdZeroRaceClient:
        def __init__(self, **_kw):
            pass
        def health(self):
            return {"ok": True}
        def list_gpus(self, **_kw):
            m = cold_state["mode"]
            if m == "older_gpu":
                cold_older_started.set()
                assert cold_zero_done.wait(timeout=5.0)
                return [{"provider_id": "rtai", "node": "older", "gpu_index": 0, "total_vram_gb": 24.0, "free_vram_gb": 20.0, "status": "FREE"}]
            if m == "newer_zero":
                return []
            raise RuntimeError("hub down")
        def list_pools(self):
            if cold_state["mode"] == "hub_fail":
                raise RuntimeError("hub down")
            return [{"provider_id": "rtai", "mode": "auto", "probe_error": None}]
        def list_envs(self):
            if cold_state["mode"] == "hub_fail":
                raise RuntimeError("hub down")
            return {"health": [{"env_id": "binder-eval-v1", "status": "READY"}]}

    with monkeypatch.context() as mp:
        mp.setattr(hub_client, "ComputeHubClient", _ColdZeroRaceClient)
        cold_older_box: dict[str, Any] = {}
        tc_old = _threading.Thread(target=lambda: cold_older_box.setdefault("res", dash_server.build_cluster_snapshot(tmp_path, force_refresh=True)))
        tc_old.start()
        assert cold_older_started.wait(timeout=5.0)

        cold_state["mode"] = "newer_zero"
        newer_zero = dash_server.build_cluster_snapshot(tmp_path, force_refresh=True)
        assert newer_zero["stale"] is False and newer_zero["gpus"] == []
        cold_zero_done.set()
        tc_old.join(timeout=5.0)

        with dash_server._CLUSTER_CACHE_LOCK:
            assert dash_server._CLUSTER_CACHE == {}
        cold_state["mode"] = "hub_fail"
        next_ord = dash_server.build_cluster_snapshot(tmp_path, force_refresh=False)
        assert all(g.get("node") != "older" for g in next_ord.get("gpus") or [])


def test_round19_codex_r18_findings_closed(tmp_path: Path, monkeypatch):
    import sqlite3
    import subprocess as _subprocess
    import sys as _sys
    import threading as _threading
    import time as _time
    from src.core.store import FlywheelStore
    from src.worker.runner import FlywheelRunner

    db_path = tmp_path / "fw_r19.sqlite"
    store = FlywheelStore(db_path)
    store.upsert_target(
        "MUC1",
        molecule_type="VHH",
        len_min=100,
        len_max=140,
        construct_sha256="r19sha",
        shared_dir=str(tmp_path / "shared"),
    )

    # 1. R18 #3: Mixed tagged + legacy M:N history does NOT invent false empty rounds or prematurely converge
    store.create_arm("arm-mixed19", target_id="MUC1", epitope_id="ep1", engine_mode="RFD4", recipe={"max_rounds": 3}, status="ACTIVE")
    store.update_arm("arm-mixed19", round_idx=2)
    with store.transaction() as db:
        for gjid in ("g19-tag1", "g19-tag2"):
            db.execute(
                "INSERT INTO gpu_jobs(job_id, arm_id, target_id, requested_vram_gb, n_preds_planned, n_preds_done, status, payload_json, started_at, finished_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (gjid, "arm-mixed19", "MUC1", 22.0, 4, 4, "SUCCEEDED", json.dumps({"kind": "PROTEINMPNN_DESIGN", "next_jobs_enqueued": 1}), "2026-01-01T00:01:00Z", "2026-01-01T00:02:00Z"),
            )
        db.execute(
            "INSERT INTO gpu_jobs(job_id, arm_id, target_id, requested_vram_gb, n_preds_planned, n_preds_done, status, payload_json, started_at, finished_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("g19-leg1", "arm-mixed19", "MUC1", 22.0, 4, 4, "SUCCEEDED", json.dumps({"kind": "PROTEINMPNN_DESIGN"}), "2026-01-01T00:03:00Z", "2026-01-01T00:04:00Z"),
        )
        for ejid, sgid in (("e19-1", "sg19-1"), ("e19-2", "sg19-2")):
            db.execute(
                "INSERT INTO gpu_jobs(job_id, arm_id, target_id, requested_vram_gb, n_preds_planned, n_preds_done, status, payload_json, started_at, finished_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (ejid, "arm-mixed19", "MUC1", 22.0, 1, 1, "SUCCEEDED", json.dumps({"kind": "ESMFOLD2_SCORE", "shard_group_id": sgid}), "2026-01-01T00:05:00Z", "2026-01-01T00:06:00Z"),
            )
            store.record_shard_group_finalized_locked(db, "arm-mixed19", sgid)

    class _R19Backend:
        def __init__(self):
            self.collect_calls = 0
            self.dispatch_calls = 0
            self.cleanup_calls: list[dict[str, Any]] = []
            self.in_collect = _threading.Event()
            self.release_collect = _threading.Event()
            self.dispatch_barrier: _threading.Barrier | None = None

        def probe_gpus(self):
            return [{
                "provider_id": "fake19",
                "host": "n19",
                "gpu_index": 0,
                "gpu_uuid": "GPU-19",
                "gpu_name": "RTX4090",
                "status": "FREE",
                "total_vram_gb": 24.0,
                "free_vram_gb": 24.0,
            }]

        def inspect_job(self, _j):
            return {"status": "RUNNING", "n_preds_done": 0}

        def dispatch_job(self, job, gpu):
            self.dispatch_calls += 1
            if self.dispatch_barrier is not None:
                self.dispatch_barrier.wait(timeout=3.0)
            return {
                "status": "RUNNING",
                "host": gpu["host"],
                "gpu_index": gpu["gpu_index"],
                "pid": 9001,
                "remote_workdir": f"/rw/{job['job_id']}",
            }

        def collect_and_score(self, job, _scratch):
            self.collect_calls += 1
            self.in_collect.set()
            assert self.release_collect.wait(timeout=5.0)
            pj = json.loads(job.get("payload_json") or "{}")
            if pj.get("kind") == "PROTEINMPNN_DESIGN":
                return {
                    "wall_time_sec": 360.0,
                    "peak_vram_mb": 1000.0,
                    "summary": {"produced": 2},
                    "next_jobs": [{
                        "kind": "ESMFOLD2_SCORE",
                        "candidates": [{"candidate_id": "c19g", "sequence": "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGVYGMDVWGQGTTVTVSS"}],
                        "seeds": [42],
                    }],
                }
            return [{
                "prediction_id": f"pred-{job['job_id']}",
                "protocol_digest": "proto-19",
                "candidate_id": f"cand-{job['job_id']}",
                "arm_id": job["arm_id"],
                "parent_backbone_id": "bb-19",
                "sequence": "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGVYGMDVWGQGTTVTVSS",
                "t0_pass": True,
                "seed": 42,
                "ipsae_min": 0.44,
                "inference_sec": 360.0,
                "peak_vram_mb": 12000.0,
            }]

        def cleanup_remote(self, job):
            self.cleanup_calls.append(dict(job))

    backend = _R19Backend()
    runner = FlywheelRunner(store, backend)  # type: ignore[arg-type]
    runner.reconcile_on_startup()
    arm_m19 = store.query_all("SELECT round_idx, status FROM arms WHERE arm_id='arm-mixed19'")[0]
    assert arm_m19["round_idx"] == 2 and arm_m19["status"] == "ACTIVE"

    # 2. R18 #4(a): Stale attempt-1 settlement interleaved with attempt-2 dispatch never marks attempt-2 SUCCEEDED
    for kind_tag, kind_name in (("eval", "ESMFOLD2_SCORE"), ("gen", "PROTEINMPNN_DESIGN")):
        arm_i = f"arm-inter19-{kind_tag}"
        jid_i = f"job-inter19-{kind_tag}"
        store.create_arm(arm_i, target_id="MUC1", epitope_id=f"ep-i-{kind_tag}", engine_mode="RFD4", recipe={"max_rounds": 10})
        a1_p = {"kind": kind_name, "retry_count": 0, "dispatch_attempt": 1, "hub_job_id": f"h-{kind_tag}-1", "shard_group_id": f"sg-{kind_tag}"}
        a2_p = {"kind": kind_name, "retry_count": 1, "dispatch_attempt": 2, "hub_job_id": f"h-{kind_tag}-2", "shard_group_id": f"sg-{kind_tag}"}
        with store.transaction() as db:
            db.execute(
                "INSERT INTO gpu_jobs(job_id, arm_id, target_id, requested_vram_gb, n_preds_planned, n_preds_done, status, host, gpu_index, pid, remote_workdir, payload_json, started_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (jid_i, arm_i, "MUC1", 22.0, 1, 0, "RUNNING", "n1", 0, 101, f"/rw/{kind_tag}-a1", json.dumps(a1_p), "2026-01-01T00:00:00Z"),
            )
        j_a1 = store.query_all("SELECT * FROM gpu_jobs WHERE job_id=?", (jid_i,))[0]
        backend.in_collect.clear()
        backend.release_collect.clear()
        backend.cleanup_calls.clear()
        res_i: list[dict[str, Any]] = []
        err_i: list[BaseException] = []

        def _t_settle_old():
            try:
                res_i.append(runner._settle_one(j_a1))
            except BaseException as exc:
                err_i.append(exc)

        th_old = _threading.Thread(target=_t_settle_old)
        th_old.start()
        assert backend.in_collect.wait(timeout=5.0)
        store.update_job(
            jid_i,
            status="RUNNING",
            host="n2",
            gpu_index=1,
            pid=202,
            remote_workdir=f"/rw/{kind_tag}-a2",
            payload_json=json.dumps(a2_p),
            started_at="2026-01-01T00:05:00Z",
        )
        backend.release_collect.set()
        th_old.join(timeout=5.0)
        assert not err_i and len(res_i) == 1 and res_i[0].get("superseded") is True
        j_cur = store.query_all("SELECT status, pid, remote_workdir FROM gpu_jobs WHERE job_id=?", (jid_i,))[0]
        assert j_cur["status"] == "RUNNING" and j_cur["pid"] == 202 and j_cur["remote_workdir"] == f"/rw/{kind_tag}-a2"
        arm_cur = store.query_all("SELECT round_idx, gpu_hours_spent FROM arms WHERE arm_id=?", (arm_i,))[0]
        assert arm_cur["round_idx"] == 0 and float(arm_cur["gpu_hours_spent"]) == 0.0
        assert backend.cleanup_calls == []

    # (b) Real cross-process settlement lock serializes separate OS processes on the same SQLite DB
    store.create_arm("arm-xproc19", target_id="MUC1", epitope_id="ep-xp", engine_mode="RFD4", recipe={"max_rounds": 10})
    store.enqueue_job(
        "job-xproc19",
        arm_id="arm-xproc19",
        target_id="MUC1",
        requested_vram_gb=22.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "shard_group_id": "sg-xp"},
        status="RUNNING",
    )
    j_xp = store.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-xproc19'")[0]
    child_code = (
        "import sys; from pathlib import Path\n"
        "from src.core.store import FlywheelStore\n"
        "from src.worker.runner import FlywheelRunner\n"
        "st = FlywheelStore(Path(sys.argv[1]))\n"
        "r = FlywheelRunner(st, None)\n"
        "with r._job_settle_lock('job-xproc19'):\n"
        "    print('LOCKED', flush=True)\n"
        "    sys.stdin.read()\n"
        "    st.update_job('job-xproc19', status='SUCCEEDED', n_preds_done=1)\n"
    )
    proc_xp = _subprocess.Popen(
        [_sys.executable, "-c", child_code, str(db_path)],
        cwd=str(Path(__file__).resolve().parents[1]),
        stdin=_subprocess.PIPE,
        stdout=_subprocess.PIPE,
        text=True,
    )
    try:
        assert proc_xp.stdout is not None and proc_xp.stdout.readline().strip() == "LOCKED"
        backend.collect_calls = 0
        backend.release_collect.set()
        xp_res: list[dict[str, Any]] = []
        th_p = _threading.Thread(target=lambda: xp_res.append(runner._settle_one(j_xp)))
        th_p.start()
        _time.sleep(0.2)
        assert backend.collect_calls == 0  # Blocked on cross-process flock
        assert proc_xp.stdin is not None
        proc_xp.stdin.close()
        assert proc_xp.wait(timeout=5.0) == 0
        th_p.join(timeout=5.0)
        assert len(xp_res) == 1 and xp_res[0].get("already_settled") is True
        assert backend.collect_calls == 0
    finally:
        if proc_xp.poll() is None:
            proc_xp.kill()
            proc_xp.wait(timeout=3.0)

    # 3. R18 #9(a): Two runners calling tick() concurrently claim QUEUED job atomically -> exactly 1 dispatch_job call
    store_disp = FlywheelStore(tmp_path / "disp_claim_r19.sqlite")
    store_disp.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s", shared_dir=str(tmp_path / "sh_d"))
    store_disp.create_arm("arm-disp19", target_id="MUC1", epitope_id="ep-d", engine_mode="RFD4", recipe={"max_rounds": 10})
    store_disp.enqueue_job(
        "job-disp19",
        arm_id="arm-disp19",
        target_id="MUC1",
        requested_vram_gb=12.0,
        n_preds_planned=1,
        payload={"kind": "RFD4_DENOVO_GEN"},
        status="QUEUED",
    )
    r_disp_a = FlywheelRunner(store_disp, backend)  # type: ignore[arg-type]
    r_disp_b = FlywheelRunner(FlywheelStore(tmp_path / "disp_claim_r19.sqlite"), backend)  # type: ignore[arg-type]
    orig_sel_a = r_disp_a._select_gpu
    orig_sel_b = r_disp_b._select_gpu
    sel_bar = _threading.Barrier(2)
    once_a = {"done": False}
    once_b = {"done": False}

    def _sync_sel_a(*a, **kw):
        if not once_a["done"]:
            once_a["done"] = True
            sel_bar.wait(timeout=5.0)
        return orig_sel_a(*a, **kw)

    def _sync_sel_b(*a, **kw):
        if not once_b["done"]:
            once_b["done"] = True
            sel_bar.wait(timeout=5.0)
        return orig_sel_b(*a, **kw)

    r_disp_a._select_gpu = _sync_sel_a  # type: ignore[assignment]
    r_disp_b._select_gpu = _sync_sel_b  # type: ignore[assignment]
    backend.dispatch_calls = 0
    td1 = _threading.Thread(target=lambda: r_disp_a.tick(dry_run=False))
    td2 = _threading.Thread(target=lambda: r_disp_b.tick(dry_run=False))
    td1.start()
    td2.start()
    td1.join(timeout=5.0)
    td2.join(timeout=5.0)
    assert backend.dispatch_calls == 1
    assert store_disp.query_all("SELECT status FROM gpu_jobs WHERE job_id='job-disp19'")[0]["status"] == "RUNNING"

    # 4. R18 #9(b)&(c): Incomplete/orphaned outbox fail-closed AND CAS token prevents stale deletion
    backend.cleanup_calls.clear()
    with store.transaction() as db:
        db.execute("PRAGMA foreign_keys=OFF")
        db.execute("DELETE FROM pending_job_cleanups")
        db.execute(
            "INSERT INTO pending_job_cleanups(job_id, scratch_dir, tar_path, job_snapshot_json, cleanup_token, created_at) VALUES (?,?,?,?,?,?)",
            ("j-only-id19", None, None, json.dumps({"job_id": "j-only-id19"}), "tok-a", "2026-01-01T00:00:00Z"),
        )
        db.execute(
            "INSERT INTO pending_job_cleanups(job_id, scratch_dir, tar_path, job_snapshot_json, cleanup_token, created_at) VALUES (?,?,?,?,?,?)",
            ("j-incomplete19", None, None, json.dumps({"job_id": "j-incomplete19", "payload_json": "{}"}), "tok-b", "2026-01-01T00:00:00Z"),
        )
        db.execute(
            "INSERT INTO pending_job_cleanups(job_id, scratch_dir, tar_path, job_snapshot_json, cleanup_token, created_at) VALUES (?,?,?,?,?,?)",
            ("j-orphan-leg19", None, None, None, None, "2026-01-01T00:00:00Z"),
        )
    assert runner._drain_pending_job_cleanups() == 0
    assert backend.cleanup_calls == []
    assert len(store.list_pending_job_cleanups()) == 3

    # CAS delete test
    with store.transaction() as db:
        t_old = store.enqueue_pending_job_cleanup_locked(db, "j-cas-del19", job_snapshot={"job_id": "j-cas-del19", "payload_json": "{}", "local_only": True})
    with store.transaction() as db:
        t_new = store.enqueue_pending_job_cleanup_locked(db, "j-cas-del19", job_snapshot={"job_id": "j-cas-del19", "payload_json": "{}", "local_only": True})
    assert t_old != t_new
    assert store.mark_pending_job_cleanup_done("j-cas-del19", cleanup_token=t_old) is False
    assert any(r["job_id"] == "j-cas-del19" for r in store.list_pending_job_cleanups())
    assert store.mark_pending_job_cleanup_done("j-cas-del19", cleanup_token=t_new) is True

    # 5. R18 #9(d): Real cross-process concurrent legacy DB migration succeeds cleanly
    xp_mig_path = tmp_path / "legacy_xproc_r19.sqlite"
    con_xp = sqlite3.connect(xp_mig_path)
    con_xp.execute("CREATE TABLE pending_job_cleanups (job_id TEXT PRIMARY KEY, scratch_dir TEXT, tar_path TEXT, created_at TEXT NOT NULL)")
    con_xp.execute("INSERT INTO pending_job_cleanups(job_id, scratch_dir, tar_path, created_at) VALUES (?,?,?,?)", ("j-xmig19", None, None, "2026-01-01T00:00:00Z"))
    con_xp.commit()
    con_xp.close()

    go_flag = tmp_path / "go_xmig19"
    mig_proc_code = (
        "import sys, time; from pathlib import Path\n"
        "from src.core.store import FlywheelStore\n"
        "go = Path(sys.argv[2])\n"
        "while not go.exists(): time.sleep(0.01)\n"
        "st = FlywheelStore(Path(sys.argv[1]))\n"
        "rows = st.list_pending_job_cleanups()\n"
        "assert len(rows) == 1 and rows[0]['job_id'] == 'j-xmig19'\n"
    )
    _repo_cwd = str(Path(__file__).resolve().parents[1])
    mp1 = _subprocess.Popen([_sys.executable, "-c", mig_proc_code, str(xp_mig_path), str(go_flag)], cwd=_repo_cwd)
    mp2 = _subprocess.Popen([_sys.executable, "-c", mig_proc_code, str(xp_mig_path), str(go_flag)], cwd=_repo_cwd)
    try:
        _time.sleep(0.1)
        go_flag.write_text("go\n", encoding="utf-8")
        assert mp1.wait(timeout=10.0) == 0 and mp2.wait(timeout=10.0) == 0
    finally:
        for mp in (mp1, mp2):
            if mp.poll() is None:
                mp.kill()
                mp.wait(timeout=3.0)
    rows_after_xp = FlywheelStore(xp_mig_path).list_pending_job_cleanups()
    assert len(rows_after_xp) == 1 and rows_after_xp[0]["job_snapshot_json"] is None and rows_after_xp[0]["cleanup_token"] is None


def test_round20_codex_r19_findings_closed(tmp_path: Path, monkeypatch):
    import subprocess as _subprocess
    import sys as _sys
    import threading as _threading
    from unittest.mock import patch as _patch
    from src.core.store import FlywheelStore
    from src.worker import runner as runner_mod
    from src.worker.runner import FlywheelRunner

    gpu20 = {"host": "n20", "gpu_index": 0, "status": "FREE", "free_vram_gb": 24.0, "total_vram_gb": 24.0}

    class _BaseBackend20:
        def __init__(self):
            self.cleanup_calls: list[dict[str, Any]] = []

        def probe_gpus(self):
            return [gpu20]

        def inspect_job(self, _j):
            return {"status": "RUNNING", "n_preds_done": 0}

        def dispatch_job(self, job, gpu):
            return {"status": "RUNNING", "host": gpu["host"], "gpu_index": gpu["gpu_index"], "pid": 2001}

        def collect_and_score(self, _j, _scratch):
            return []

        def cleanup_remote(self, job):
            self.cleanup_calls.append(dict(job))

    # 1. R19 #4: stale-evaluation leaves ZERO candidates, ZERO predictions, and ZERO L0 assets
    st1 = FlywheelStore(tmp_path / "r20_stale_eval.sqlite")
    st1.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s20", shared_dir=str(tmp_path / "sh1"))
    st1.create_arm("arm-stale20", target_id="MUC1", epitope_id="ep1", engine_mode="RFD4", recipe={"max_rounds": 10})
    st1.enqueue_job(
        "job-stale20",
        arm_id="arm-stale20",
        target_id="MUC1",
        requested_vram_gb=20.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "hub_job_id": "old-h20", "retry_count": 0},
        status="RUNNING",
    )
    old_job20 = st1.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-stale20'")[0]
    b1 = _BaseBackend20()
    cif_src20 = tmp_path / "mock20.cif"
    cif_src20.write_text("data_test\n", encoding="utf-8")

    def _collect_then_retry(_j, _scratch):
        st1.update_job(
            "job-stale20",
            status="RUNNING",
            payload_json=json.dumps({"kind": "ESMFOLD2_SCORE", "hub_job_id": "new-h20", "retry_count": 1}),
        )
        return [{
            "prediction_id": "pred-stale20",
            "protocol_digest": "proto20",
            "candidate_id": "cand-stale20",
            "arm_id": "arm-stale20",
            "sequence": "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGVYGMDVWGQGTTVTVSS",
            "structure_path": str(cif_src20),
            "seed": 42,
            "ipsae_min": 0.65,
            "inference_sec": 60.0,
        }]

    b1.collect_and_score = _collect_then_retry  # type: ignore[method-assign]
    r1 = FlywheelRunner(st1, b1)  # type: ignore[arg-type]
    out1 = r1._settle_one(old_job20)
    assert out1["superseded"] is True
    assert st1.query_all("SELECT status FROM gpu_jobs WHERE job_id='job-stale20'")[0]["status"] == "RUNNING"
    assert st1.query_all("SELECT prediction_id FROM predictions") == []
    assert st1.query_all("SELECT candidate_id FROM candidates") == []
    assert not (r1.assets_root / "MUC1").exists()
    assert b1.cleanup_calls == []

    # 2. R19 #5: startup-duplicate — live in-flight dispatch (in-process & cross-process) protected from reconcile_on_startup()
    db_dup = tmp_path / "r20_startup_dup.sqlite"
    st2a = FlywheelStore(db_dup)
    st2b = FlywheelStore(db_dup)
    st2a.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s20", shared_dir=str(tmp_path / "sh2"))
    st2a.create_arm("arm-dup20", target_id="MUC1", epitope_id="ep2", engine_mode="RFD4", recipe={"max_rounds": 10})
    st2a.enqueue_job(
        "job-dup20",
        arm_id="arm-dup20",
        target_id="MUC1",
        requested_vram_gb=12.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE"},
        status="QUEUED",
    )
    b2a, b2b = _BaseBackend20(), _BaseBackend20()
    runner2a = FlywheelRunner(st2a, b2a)  # type: ignore[arg-type]
    runner2b = FlywheelRunner(st2b, b2b)  # type: ignore[arg-type]
    dispatched_seq: list[str] = []

    def _launch_b(_j, _g):
        dispatched_seq.append("second")
        return {"status": "RUNNING", "pid": 202, "payload_json": json.dumps({"kind": "ESMFOLD2_SCORE", "hub_job_id": "second"})}

    def _launch_a(_j, _g):
        dispatched_seq.append("first")
        runner2b.reconcile_on_startup()
        runner2b.tick()
        return {"status": "RUNNING", "pid": 101, "payload_json": json.dumps({"kind": "ESMFOLD2_SCORE", "hub_job_id": "first"})}

    b2a.dispatch_job = _launch_a  # type: ignore[method-assign]
    b2b.dispatch_job = _launch_b  # type: ignore[method-assign]
    with _patch.object(runner_mod, "enforce_disk_quota", return_value={"disk_hold": False}):
        runner2a.tick()
    assert dispatched_seq == ["first"]
    row_dup = st2a.query_all("SELECT status, pid, payload_json FROM gpu_jobs WHERE job_id='job-dup20'")[0]
    assert row_dup["status"] == "RUNNING" and row_dup["pid"] == 101
    assert json.loads(row_dup["payload_json"])["hub_job_id"] == "first"

    # Orphaned DISPATCHING row without an active lock IS still recovered to QUEUED
    st2a.enqueue_job(
        "job-orphan-disp20",
        arm_id="arm-dup20",
        target_id="MUC1",
        requested_vram_gb=12.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "_dispatch_claim": "dead-crash-tok"},
        status="DISPATCHING",
    )
    # Also test cross-process dispatch flock keeps another process's live DISPATCHING row protected
    st2a.enqueue_job(
        "job-xproc-disp20",
        arm_id="arm-dup20",
        target_id="MUC1",
        requested_vram_gb=12.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "_dispatch_claim": "live-xproc-tok"},
        status="DISPATCHING",
    )
    child_disp_code = (
        "import sys; from pathlib import Path\n"
        "from src.core.store import FlywheelStore\n"
        "from src.worker.runner import FlywheelRunner\n"
        "st = FlywheelStore(Path(sys.argv[1]))\n"
        "r = FlywheelRunner(st, None)\n"
        "with r._job_dispatch_lock('job-xproc-disp20', blocking=True) as got:\n"
        "    assert got is True\n"
        "    print('DISP_LOCKED', flush=True)\n"
        "    sys.stdin.read()\n"
    )
    proc_dp = _subprocess.Popen(
        [_sys.executable, "-c", child_disp_code, str(db_dup)],
        cwd=str(Path(__file__).resolve().parents[1]),
        stdin=_subprocess.PIPE,
        stdout=_subprocess.PIPE,
        text=True,
    )
    try:
        assert proc_dp.stdout is not None and proc_dp.stdout.readline().strip() == "DISP_LOCKED"
        runner2b.reconcile_on_startup()
        assert st2a.query_all("SELECT status FROM gpu_jobs WHERE job_id='job-orphan-disp20'")[0]["status"] == "QUEUED"
        assert st2a.query_all("SELECT status FROM gpu_jobs WHERE job_id='job-xproc-disp20'")[0]["status"] == "DISPATCHING"
    finally:
        if proc_dp.stdin is not None:
            proc_dp.stdin.close()
        if proc_dp.poll() is None:
            proc_dp.wait(timeout=5.0)

    # 3. R19 #6: legacy-live-outbox skips live RUNNING row
    st3 = FlywheelStore(tmp_path / "r20_leg_live.sqlite")
    st3.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s20", shared_dir=str(tmp_path / "sh3"))
    st3.create_arm("arm-leg20", target_id="MUC1", epitope_id="ep3", engine_mode="RFD4", recipe={"max_rounds": 10})
    st3.enqueue_job(
        "job-leglive20",
        arm_id="arm-leg20",
        target_id="MUC1",
        requested_vram_gb=12.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "hub_job_id": "live-retry", "retry_count": 1},
        status="RUNNING",
    )
    with st3.transaction() as db:
        db.execute("INSERT INTO pending_job_cleanups(job_id, created_at) VALUES ('job-leglive20', '2026-01-01T00:00:00Z')")
    b3 = _BaseBackend20()
    r3 = FlywheelRunner(st3, b3)  # type: ignore[arg-type]
    assert r3._drain_pending_job_cleanups() == 0
    assert b3.cleanup_calls == []
    assert st3.query_all("SELECT status FROM gpu_jobs WHERE job_id='job-leglive20'")[0]["status"] == "RUNNING"

    # 4. R19 #7: failed-dispatch-outbox retains launch remote_workdir & hub_job_id in cleanup snapshot
    st4 = FlywheelStore(tmp_path / "r20_fail_outbox.sqlite")
    st4.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s20", shared_dir=str(tmp_path / "sh4"))
    st4.create_arm("arm-fail20", target_id="MUC1", epitope_id="ep4", engine_mode="RFD4", recipe={"max_rounds": 10})
    st4.enqueue_job(
        "job-fail20",
        arm_id="arm-fail20",
        target_id="MUC1",
        requested_vram_gb=12.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE"},
        status="QUEUED",
    )
    b4 = _BaseBackend20()
    cleanup_attempt4 = {"n": 0}

    def _fail_first_cleanup(jdoc):
        cleanup_attempt4["n"] += 1
        if cleanup_attempt4["n"] == 1:
            raise RuntimeError("transient cleanup failure")
        b4.cleanup_calls.append(dict(jdoc))

    b4.cleanup_remote = _fail_first_cleanup  # type: ignore[method-assign]
    b4.dispatch_job = lambda *_a: {  # type: ignore[method-assign]
        "status": "FAILED",
        "payload_json": json.dumps({"kind": "ESMFOLD2_SCORE", "hub_job_id": "failed-submit"}),
        "remote_workdir": "/remote/result20",
    }
    r4 = FlywheelRunner(st4, b4)  # type: ignore[arg-type]
    with _patch.object(runner_mod, "enforce_disk_quota", return_value={"disk_hold": False}):
        r4.tick()
    jrow4 = st4.query_all("SELECT status, host, gpu_index, remote_workdir, payload_json FROM gpu_jobs WHERE job_id='job-fail20'")[0]
    assert jrow4["status"] == "FAILED" and jrow4["remote_workdir"] == "/remote/result20"
    assert json.loads(jrow4["payload_json"])["hub_job_id"] == "failed-submit"
    outbox4 = st4.list_pending_job_cleanups()
    assert len(outbox4) == 1
    snap4 = json.loads(outbox4[0]["job_snapshot_json"])
    assert snap4["remote_workdir"] == "/remote/result20"
    assert json.loads(snap4["payload_json"])["hub_job_id"] == "failed-submit"
    assert snap4["local_only"] is False
    # Retry drain succeeds cleanly with preserved hub_job_id and remote_workdir
    assert r4._drain_pending_job_cleanups() == 1
    assert len(b4.cleanup_calls) == 1 and b4.cleanup_calls[0]["remote_workdir"] == "/remote/result20"
    assert json.loads(b4.cleanup_calls[0]["payload_json"])["hub_job_id"] == "failed-submit"
    assert st4.list_pending_job_cleanups() == []

    # 5. R19 #8: history-missing-job-times falls back to shard_group_finalizations.finalized_at
    st5 = FlywheelStore(tmp_path / "r20_hist_times.sqlite")
    st5.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s20", shared_dir=str(tmp_path / "sh5"))
    st5.create_arm(
        "arm-hist20",
        target_id="MUC1",
        epitope_id="ep5",
        engine_mode="RFD4",
        recipe={
            "max_rounds": 3,
            "empty_rounds_counted": 1,
            "empty_round_job_ids": ["job-empty20"],
            "last_empty_round": {"round_idx": 2, "job_id": "job-empty20", "at": "2026-02-01T00:00:00Z"},
        },
        status="ACTIVE",
    )
    st5.update_arm("arm-hist20", round_idx=2)
    st5.enqueue_job(
        "job-eval20",
        arm_id="arm-hist20",
        target_id="MUC1",
        requested_vram_gb=12.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "shard_group_id": "eval-sg20"},
        status="SUCCEEDED",
    )
    st5.update_job("job-eval20", started_at=None, finished_at=None)
    st5.enqueue_job(
        "job-empty20",
        arm_id="arm-hist20",
        target_id="MUC1",
        requested_vram_gb=12.0,
        n_preds_planned=1,
        payload={"kind": "PROTEINMPNN_DESIGN", "empty_round_closed": True},
        status="SUCCEEDED",
    )
    st5.update_job("job-empty20", finished_at="2026-02-01T00:00:01Z")
    with st5.transaction() as db:
        db.execute(
            "INSERT INTO shard_group_finalizations(arm_id, shard_group_id, finalized_at) VALUES (?,?,?)",
            ("arm-hist20", "eval-sg20", "2026-01-01T00:00:00Z"),
        )
    r5 = FlywheelRunner(st5, _BaseBackend20())  # type: ignore[arg-type]
    r5._reconcile_unfinalized_arms()
    arm5 = st5.query_all("SELECT round_idx, status FROM arms WHERE arm_id='arm-hist20'")[0]
    assert arm5["round_idx"] == 2 and arm5["status"] == "ACTIVE"

    # 6. R19 #9: stale-dispatch-payload reads fresh claimed row before backend.dispatch_job
    st6 = FlywheelStore(tmp_path / "r20_fresh_disp.sqlite")
    st6.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s20", shared_dir=str(tmp_path / "sh6"))
    st6.create_arm("arm-fresh20", target_id="MUC1", epitope_id="ep6", engine_mode="RFD4", recipe={"max_rounds": 10})
    st6.enqueue_job(
        "job-fresh20",
        arm_id="arm-fresh20",
        target_id="MUC1",
        requested_vram_gb=12.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "retry_count": 0},
        status="QUEUED",
    )
    b6 = _BaseBackend20()
    r6 = FlywheelRunner(st6, b6)  # type: ignore[arg-type]
    orig_sel6 = r6._select_gpu
    seen_retries6: list[int] = []
    mutated6 = {"done": False}

    def _sel_then_mutate(*a, **kw):
        if not mutated6["done"]:
            mutated6["done"] = True
            st6.update_job("job-fresh20", status="QUEUED", payload_json=json.dumps({"kind": "ESMFOLD2_SCORE", "retry_count": 1}))
        return orig_sel6(*a, **kw)

    def _launch_fresh6(job, gpu):
        pj = json.loads(job["payload_json"])
        seen_retries6.append(int(pj["retry_count"]))
        return {"status": "RUNNING", "pid": 1006, "payload_json": json.dumps(pj)}

    r6._select_gpu = _sel_then_mutate  # type: ignore[method-assign]
    b6.dispatch_job = _launch_fresh6  # type: ignore[method-assign]
    with _patch.object(runner_mod, "enforce_disk_quota", return_value={"disk_hold": False}):
        r6.tick()
    assert seen_retries6 == [1]
    assert json.loads(st6.query_all("SELECT payload_json FROM gpu_jobs WHERE job_id='job-fresh20'")[0]["payload_json"])["retry_count"] == 1


def test_round22_codex_r21_findings_closed(tmp_path: Path, monkeypatch):
    import os as _os
    import time as _time
    from unittest.mock import patch as _patch
    from src.compute.hub_provider import ComputeHubProvider
    from src.core.gc import enforce_disk_quota
    from src.core.store import FlywheelStore
    from src.worker import runner as runner_mod
    from src.worker.runner import FlywheelRunner

    # 1. R21 #2: Crash after ComputeHubClient.submit_job and before finalize_dispatch_claim_locked
    # reuses persisted pending_dispatch_key on startup recovery -> exact single hub job created.
    db_crash = tmp_path / "r22_crash_idemp.sqlite"
    st_a = FlywheelStore(db_crash)
    st_b = FlywheelStore(db_crash)
    st_a.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s22", shared_dir=str(tmp_path / "sh_c"))
    st_a.create_arm("arm-c22", target_id="MUC1", epitope_id="epc", engine_mode="RFD4", recipe={"max_rounds": 10})
    st_a.enqueue_job(
        "job-crash22",
        arm_id="arm-c22",
        target_id="MUC1",
        requested_vram_gb=12.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE"},
        status="QUEUED",
    )

    hub_jobs_by_ikey: dict[str, dict[str, Any]] = {}
    hub_submit_keys: list[str] = []

    class _FakeHubClient22:
        def submit_job(self, *, tenant, project_id, command, env_id=None, requested_vram_gb=0.0, preferred_provider=None, workdir_path=None, workdir_tar_b64=None, auto_cleanup_on_fetch=True, meta=None, idempotency_key=None):
            assert idempotency_key is not None
            hub_submit_keys.append(idempotency_key)
            if idempotency_key not in hub_jobs_by_ikey:
                hub_jobs_by_ikey[idempotency_key] = {
                    "job_id": f"chj-id-{len(hub_jobs_by_ikey) + 1}",
                    "provider_id": "rtai",
                    "node": "n22",
                    "gpu_index": 0,
                    "status": "RUNNING",
                    "remote_workdir": "/remote/r22/1",
                }
            return dict(hub_jobs_by_ikey[idempotency_key])

    gpu22 = {
        "provider_id": "compute_hub",
        "hub_provider_id": "rtai",
        "pool_kind": "static",
        "host": "n22",
        "node": "n22",
        "gpu_index": 0,
        "status": "FREE",
        "free_vram_gb": 24.0,
        "total_vram_gb": 24.0,
    }
    prov_a = ComputeHubProvider(tmp_path / "proj22", st_a, client=_FakeHubClient22())  # type: ignore[arg-type]
    prov_b = ComputeHubProvider(tmp_path / "proj22", st_b, client=_FakeHubClient22())  # type: ignore[arg-type]
    prov_a.probe_gpus = lambda: [gpu22]  # type: ignore[method-assign]
    prov_b.probe_gpus = lambda: [gpu22]  # type: ignore[method-assign]
    prov_a.inspect_job = lambda _j: {"status": "RUNNING", "n_preds_done": 0}  # type: ignore[method-assign]
    prov_b.inspect_job = lambda _j: {"status": "RUNNING", "n_preds_done": 0}  # type: ignore[method-assign]
    prov_a._helper._stage_esmfold2 = lambda *_a, **_kw: ("echo run", {"pred_meta": [{"design_id": "d1"}]})  # type: ignore[method-assign]
    prov_b._helper._stage_esmfold2 = lambda *_a, **_kw: ("echo run", {"pred_meta": [{"design_id": "d1"}]})  # type: ignore[method-assign]

    # Runner A claims job, submits to Compute Hub (creating chj-id-1), then "crashes" via BaseException before DB commit
    r_crash_a = FlywheelRunner(st_a, prov_a)  # type: ignore[arg-type]
    r_crash_b = FlywheelRunner(st_b, prov_b)  # type: ignore[arg-type]

    class _SimulatedCrash(BaseException):
        pass

    orig_fin_a = st_a.finalize_dispatch_claim_locked

    def _crash_before_commit(*_a, **_kw):
        raise _SimulatedCrash("simulated crash before commit")

    with monkeypatch.context() as mp:
        mp.setattr(st_a, "finalize_dispatch_claim_locked", _crash_before_commit)
        mp.setattr(runner_mod, "enforce_disk_quota", lambda *_a, **_kw: {"disk_hold": False})
        try:
            r_crash_a.tick()
            raise AssertionError("Expected _SimulatedCrash")
        except _SimulatedCrash:
            pass

    st_a.finalize_dispatch_claim_locked = orig_fin_a  # type: ignore[method-assign]
    assert len(hub_jobs_by_ikey) == 1
    mid_crash_row = st_b.query_all("SELECT status, payload_json FROM gpu_jobs WHERE job_id='job-crash22'")[0]
    assert mid_crash_row["status"] == "DISPATCHING"
    saved_p = json.loads(mid_crash_row["payload_json"])
    assert saved_p.get("pending_dispatch_key") and saved_p.get("hub_job_id") is None

    # Runner B starts up, recovers DISPATCHING -> QUEUED preserving pending_dispatch_key, and dispatches idempotently
    r_crash_b.reconcile_on_startup()
    with _patch.object(runner_mod, "enforce_disk_quota", return_value={"disk_hold": False}):
        r_crash_b.tick()
    assert len(hub_jobs_by_ikey) == 1
    assert len(hub_submit_keys) == 2 and hub_submit_keys[0] == hub_submit_keys[1]
    final_crash_row = st_b.query_all("SELECT status, payload_json FROM gpu_jobs WHERE job_id='job-crash22'")[0]
    assert final_crash_row["status"] == "RUNNING"
    final_p = json.loads(final_crash_row["payload_json"])
    assert final_p["hub_job_id"] == "chj-id-1"
    assert "pending_dispatch_key" not in final_p and "_dispatch_claim" not in final_p

    # 2. R21 #4: Quota GC protects handoff/backbone dirs of DISPATCHING jobs
    root_gc22 = tmp_path / "fw_gc22"
    st_gc = FlywheelStore(root_gc22 / "flywheel.sqlite")
    st_gc.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s22", shared_dir=str(tmp_path / "sh_g"))
    st_gc.create_arm("arm-gc22", target_id="MUC1", epitope_id="epg", engine_mode="RFD4", recipe={"max_rounds": 10})
    handoff_dir22 = root_gc22 / "scratch" / "handoff_old22"
    bb_dir22 = root_gc22 / "scratch" / "bb_old22"
    handoff_dir22.mkdir(parents=True)
    bb_dir22.mkdir(parents=True)
    (handoff_dir22 / "input.json").write_text("{}\n", encoding="utf-8")
    (bb_dir22 / "b0.pdb").write_text("ATOM\n", encoding="utf-8")
    old_ts22 = _time.time() - 7200.0
    for dp in (handoff_dir22, bb_dir22):
        _os.utime(dp, (old_ts22, old_ts22))
    st_gc.enqueue_job(
        "job-disp-gc22",
        arm_id="arm-gc22",
        target_id="MUC1",
        requested_vram_gb=12.0,
        n_preds_planned=1,
        payload={
            "kind": "PROTEINMPNN_DESIGN",
            "handoff_dir": str(handoff_dir22),
            "backbones": [{"pdb_path": str(bb_dir22 / "b0.pdb"), "binder_chain": "A", "design_positions": [1]}],
        },
        status="DISPATCHING",
    )
    enforce_disk_quota(root_gc22, st_gc, soft_gb=0.0, hard_gb=100.0)
    assert handoff_dir22.is_dir() and (bb_dir22 / "b0.pdb").is_file()

    # 3. R21 #5: Settlement rollback leaves existing L0 files un-overwritten and zero orphan files published
    st_rb = FlywheelStore(tmp_path / "r22_rollback.sqlite")
    st_rb.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s22", shared_dir=str(tmp_path / "sh_rb"))
    st_rb.create_arm("arm-rb22", target_id="MUC1", epitope_id="eprb", engine_mode="RFD4", recipe={"max_rounds": 10})
    st_rb.enqueue_job(
        "job-rb22",
        arm_id="arm-rb22",
        target_id="MUC1",
        requested_vram_gb=20.0,
        n_preds_planned=2,
        payload={"kind": "ESMFOLD2_SCORE"},
        status="RUNNING",
    )

    class _BackendRB22:
        def __init__(self, cif_a: Path, cif_b: Path):
            self.cif_a = cif_a
            self.cif_b = cif_b

        def probe_gpus(self): return []
        def inspect_job(self, _j): return {"status": "RUNNING", "n_preds_done": 0}
        def dispatch_job(self, _j, _g): return {"status": "FAILED"}
        def cleanup_remote(self, _j): pass

        def collect_and_score(self, _j, _scratch):
            return [
                {
                    "prediction_id": "pred-rb22-a",
                    "protocol_digest": "proto22",
                    "candidate_id": "cand-rb22-a",
                    "arm_id": "arm-rb22",
                    "sequence": "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGVYGMDVWGQGTTVTVSS",
                    "structure_path": str(self.cif_a),
                    "seed": 42,
                    "ipsae_min": 0.72,
                    "inference_sec": 30.0,
                },
                {
                    "prediction_id": "pred-rb22-b",
                    "protocol_digest": "proto22",
                    "candidate_id": "cand-rb22-b",
                    "arm_id": "arm-rb22",
                    "sequence": "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGVYGMDVWGQGTTVTVSA",
                    "structure_path": str(self.cif_b),
                    "seed": 42,
                    "ipsae_min": 0.70,
                    "inference_sec": 30.0,
                },
            ]

    src_cif_a = tmp_path / "new_a.cif"
    src_cif_b = tmp_path / "new_b.cif"
    src_cif_a.write_text("NEW_OVERWRITE_ATTEMPT\n", encoding="utf-8")
    src_cif_b.write_text("NEW_BRAND_CIF\n", encoding="utf-8")

    r_rb = FlywheelRunner(st_rb, _BackendRB22(src_cif_a, src_cif_b))  # type: ignore[arg-type]
    existing_cif = r_rb.assets_root / "MUC1" / "cand-rb22-a" / "s42.cif"
    existing_cif.parent.mkdir(parents=True, exist_ok=True)
    existing_cif.write_text("ORIGINAL_COMMITTED_CIF\n", encoding="utf-8")

    job_rb = st_rb.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-rb22'")[0]
    with monkeypatch.context() as mp:
        mp.setattr(st_rb, "update_arm_locked", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("injected tx failure")))
        try:
            r_rb._settle_one(job_rb)
            raise AssertionError("Expected RuntimeError from injected tx failure")
        except RuntimeError:
            pass

    assert st_rb.query_all("SELECT prediction_id FROM predictions") == []
    assert st_rb.query_all("SELECT status FROM gpu_jobs WHERE job_id='job-rb22'")[0]["status"] == "RUNNING"
    assert existing_cif.read_text(encoding="utf-8") == "ORIGINAL_COMMITTED_CIF\n"
    assert not (r_rb.assets_root / "MUC1" / "cand-rb22-b").exists()
    assert list(r_rb.assets_root.rglob("*.tmp*")) == []

    # Without the fault injection, commit succeeds and atomically publishes both CIFs
    r_rb._settle_one(job_rb)
    assert existing_cif.read_text(encoding="utf-8") == "NEW_OVERWRITE_ATTEMPT\n"
    assert (r_rb.assets_root / "MUC1" / "cand-rb22-b" / "s42.cif").read_text(encoding="utf-8") == "NEW_BRAND_CIF\n"
    assert st_rb.query_all("SELECT status FROM gpu_jobs WHERE job_id='job-rb22'")[0]["status"] == "SUCCEEDED"
