"""Dashboard & worker reliability regression tests (Rounds 12-17)."""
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


def test_round12_cached_cluster_stale_flag_and_worker_restart_shard_finalize(tmp_path: Path, monkeypatch):
    from src.compute import hub_client
    from src.core.store import FlywheelStore
    from src.dashboard import server as dash_server
    from src.worker.runner import FlywheelRunner

    with dash_server._CLUSTER_CACHE_LOCK:
        dash_server._CLUSTER_CACHE.clear()
    fail_gpus = {"flag": False}

    class _FlakyGpuClient:
        def __init__(self, **_kw):
            pass

        def health(self):
            return {"ok": True}

        def list_gpus(self, **_kw):
            if fail_gpus["flag"]:
                raise hub_client.ComputeHubError("live gpu query timeout")
            return [{"provider_id": "rtai", "node": "n1", "gpu_index": 0, "total_vram_gb": 24.0, "status": "FREE"}]

        def list_pools(self):
            return [{"provider_id": "rtai", "mode": "static"}]

        def list_envs(self):
            return {"health": [{"env_id": "binder-eval-v1", "status": "READY"}]}

    monkeypatch.setattr(hub_client, "ComputeHubClient", _FlakyGpuClient)
    fresh = dash_server.build_cluster_snapshot(tmp_path)
    assert fresh["source"] == "compute_hub"
    assert fresh["stale"] is False
    assert fresh["hub_error"] is None

    # Expire the 10s fresh TTL while remaining inside the 120s stale fallback window
    with dash_server._CLUSTER_CACHE_LOCK:
        for entry in dash_server._CLUSTER_CACHE.values():
            entry["ts"] -= dash_server._CLUSTER_CACHE_TTL_SEC + 5.0

    fail_gpus["flag"] = True
    cached = dash_server.build_cluster_snapshot(tmp_path)
    assert cached["hub_reachable"] is True
    assert cached["source"] == "compute_hub_cached"
    assert cached["stale"] is True
    assert cached["hub_error"] and "live gpu query timeout" in cached["hub_error"]

    # Worker restart recovery: failed terminal final shard advances round_idx and converges drained arm
    store = FlywheelStore(tmp_path / "flywheel.sqlite")
    store.upsert_target(
        "TFR1",
        molecule_type="VHH",
        len_min=100,
        len_max=150,
        construct_sha256="abc123",
        shared_dir=str(tmp_path / "shared"),
    )
    store.create_arm(
        "arm-r12",
        target_id="TFR1",
        epitope_id="ep1",
        engine_mode="RFD4",
        recipe={"max_rounds": 1, "generation_halted": True},
        status="ACTIVE",
    )
    store.enqueue_job(
        "job-sh-0",
        arm_id="arm-r12",
        target_id="TFR1",
        requested_vram_gb=22.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "shard_group_id": "sh-r12", "shard_index": 0, "shard_total": 2},
        status="SUCCEEDED",
    )
    store.enqueue_job(
        "job-sh-1",
        arm_id="arm-r12",
        target_id="TFR1",
        requested_vram_gb=22.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "shard_group_id": "sh-r12", "shard_index": 1, "shard_total": 2},
        status="RUNNING",
    )

    class _FailedRestartBackend:
        def probe_gpus(self):
            return []

        def inspect_job(self, _job):
            return {"status": "FAILED", "n_preds_done": 0, "error": "worker host rebooted"}

    runner = FlywheelRunner(store, _FailedRestartBackend())  # type: ignore[arg-type]
    rec = runner.reconcile_on_startup()
    assert rec["checked"] == 1
    job1 = store.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-sh-1'")[0]
    assert job1["status"] == "FAILED"
    arm = store.query_all("SELECT * FROM arms WHERE arm_id='arm-r12'")[0]
    assert arm["round_idx"] == 1
    assert arm["status"] == "CONVERGED"


def test_round13_pool_probe_error_stale_and_atomic_worker_restart_recovery(tmp_path: Path, monkeypatch):
    from src.compute import hub_client
    from src.core.store import FlywheelStore
    from src.dashboard import server as dash_server
    from src.worker.runner import FlywheelRunner

    # 6. R12 #6: Healthy HTTP responses with retained FREE GPUs + non-disabled pool probe_error mark snapshot stale
    with dash_server._CLUSTER_CACHE_LOCK:
        dash_server._CLUSTER_CACHE.clear()

    class _PoolProbeErrorClient:
        def __init__(self, **_kw):
            pass

        def health(self):
            return {"ok": True}

        def list_gpus(self, **_kw):
            return [
                {
                    "provider_id": "rtai",
                    "node": "rtai-node-94",
                    "gpu_index": 0,
                    "total_vram_gb": 24.0,
                    "free_vram_gb": 22.0,
                    "status": "FREE",
                }
            ]

        def list_pools(self):
            return [{"provider_id": "rtai", "mode": "auto", "probe_error": "ssh timeout on rtai-node-94"}]

        def list_envs(self):
            return {"health": [{"env_id": "binder-eval-v1", "status": "READY"}]}

    monkeypatch.setattr(hub_client, "ComputeHubClient", _PoolProbeErrorClient)
    snap = dash_server.build_cluster_snapshot(tmp_path)
    assert snap["hub_reachable"] is True
    assert snap["stale"] is True
    assert snap["hub_error"] and "rtai: ssh timeout on rtai-node-94" in snap["hub_error"]
    with dash_server._CLUSTER_CACHE_LOCK:
        assert dash_server._CLUSTER_CACHE == {}

    # 7. R12 #7: Startup sweep finalizes unfinalized finished shard groups idempotently across interrupted crash
    store = FlywheelStore(tmp_path / "fw_r13.sqlite")
    store.upsert_target(
        "EGFR",
        molecule_type="VHH",
        len_min=100,
        len_max=140,
        construct_sha256="def456",
        shared_dir=str(tmp_path / "shared"),
    )
    store.create_arm(
        "arm-r13",
        target_id="EGFR",
        epitope_id="ep1",
        engine_mode="RFD4",
        recipe={"max_rounds": 3},
        status="ACTIVE",
    )
    store.enqueue_job(
        "job-crashed-0",
        arm_id="arm-r13",
        target_id="EGFR",
        requested_vram_gb=22.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "shard_group_id": "sh-crash", "shard_index": 0, "shard_total": 2},
        status="SUCCEEDED",
    )
    store.enqueue_job(
        "job-crashed-1",
        arm_id="arm-r13",
        target_id="EGFR",
        requested_vram_gb=22.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "shard_group_id": "sh-crash", "shard_index": 1, "shard_total": 2},
        status="FAILED",
    )

    class _NoopBackend:
        def probe_gpus(self):
            return []

        def inspect_job(self, _job):
            raise AssertionError("No RUNNING jobs expected")

    runner = FlywheelRunner(store, _NoopBackend())  # type: ignore[arg-type]
    rec1 = runner.reconcile_on_startup()
    assert rec1["checked"] == 0 and rec1["arms_reconciled"] == 1
    arm_after_1 = store.query_all("SELECT * FROM arms WHERE arm_id='arm-r13'")[0]
    assert arm_after_1["round_idx"] == 1
    assert arm_after_1["status"] == "ACTIVE"

    # Re-running reconcile_on_startup must be strictly idempotent (round_idx stays 1)
    rec2 = runner.reconcile_on_startup()
    assert rec2["arms_reconciled"] == 0
    arm_after_2 = store.query_all("SELECT * FROM arms WHERE arm_id='arm-r13'")[0]
    assert arm_after_2["round_idx"] == 1


def test_round14_codex_r13_findings_closed(tmp_path: Path, monkeypatch):
    from src.compute import hub_client
    from src.compute.hub_provider import ComputeHubProvider
    from src.core.store import FlywheelStore
    from src.dashboard import server as dash_server
    from src.worker.runner import FlywheelRunner

    # 1. R13 #1: Unbounded shard_group_finalizations table prevents re-counting >64 groups AND pre-R13 completed rounds
    store = FlywheelStore(tmp_path / "fw_r14.sqlite")
    store.upsert_target(
        "EGFR",
        molecule_type="VHH",
        len_min=100,
        len_max=140,
        construct_sha256="ghi789",
        shared_dir=str(tmp_path / "shared"),
    )
    store.create_arm(
        "arm-65",
        target_id="EGFR",
        epitope_id="ep1",
        engine_mode="RFD4",
        recipe={"max_rounds": 100},
        status="ACTIVE",
    )
    store.update_arm("arm-65", round_idx=65)
    with store.transaction() as db:
        for i in range(65):
            sg = f"sh-65-{i:03d}"
            store.record_shard_group_finalized_locked(db, "arm-65", sg)
            db.execute(
                "INSERT INTO gpu_jobs(job_id, arm_id, target_id, requested_vram_gb, n_preds_planned, status, payload_json, started_at) VALUES (?,?,?,?,?,?,?,?)",
                (
                    f"j-65-{i:03d}",
                    "arm-65",
                    "EGFR",
                    22.0,
                    1,
                    "SUCCEEDED",
                    json.dumps({"kind": "ESMFOLD2_SCORE", "shard_group_id": sg}),
                    "2026-12-07T00:00:00Z",
                ),
            )

    # Pre-Round-13 upgraded DB: round_idx=1 already counted 1 historical completed group, table empty
    store.create_arm(
        "arm-pre13",
        target_id="EGFR",
        epitope_id="ep2",
        engine_mode="RFD4",
        recipe={"max_rounds": 5},
        status="ACTIVE",
    )
    store.update_arm("arm-pre13", round_idx=1)
    store.enqueue_job(
        "j-pre13-0",
        arm_id="arm-pre13",
        target_id="EGFR",
        requested_vram_gb=22.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "shard_group_id": "sh-pre-0"},
        status="SUCCEEDED",
    )

    class _StartupIsolateBackend:
        def probe_gpus(self):
            return []

        def inspect_job(self, _job):
            raise RuntimeError("transient hub inspect outage")

        def collect_and_score(self, _job, _scratch):
            return []

        def cleanup_remote(self, _job):
            pass

    runner = FlywheelRunner(store, _StartupIsolateBackend())  # type: ignore[arg-type]
    # Also test R13 #4 isolation: 1 RUNNING job raises inside inspect_job while an unfinalized arm still reconciles!
    store.create_arm(
        "arm-unfin",
        target_id="EGFR",
        epitope_id="ep3",
        engine_mode="RFD4",
        recipe={"max_rounds": 3},
        status="ACTIVE",
    )
    store.enqueue_job(
        "j-unfin-0",
        arm_id="arm-unfin",
        target_id="EGFR",
        requested_vram_gb=22.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "shard_group_id": "sh-unfin-0"},
        status="SUCCEEDED",
    )
    store.enqueue_job(
        "j-running-err",
        arm_id="arm-pre13",
        target_id="EGFR",
        requested_vram_gb=22.0,
        n_preds_planned=1,
        payload={"kind": "PROTEINMPNN_DESIGN"},
        status="RUNNING",
    )

    for _ in range(3):
        rec = runner.reconcile_on_startup()
        assert rec["errors"] == 1
        assert store.query_all("SELECT round_idx FROM arms WHERE arm_id='arm-65'")[0]["round_idx"] == 65
        assert store.query_all("SELECT round_idx FROM arms WHERE arm_id='arm-pre13'")[0]["round_idx"] == 1
        assert store.query_all("SELECT round_idx FROM arms WHERE arm_id='arm-unfin'")[0]["round_idx"] == 1

    # Verify pre-R13 group got backfilled into shard_group_finalizations
    with store.transaction() as db:
        assert store.is_shard_group_finalized_locked(db, "arm-pre13", "sh-pre-0") is True

    # 2. R13 #4 (Worker & HubProvider): collect_and_score sets ack_cleanup=False; _settle_one preserves scratch/remote on DB failure
    seen_acks: list[bool] = []

    class _FakeHubClient:
        def fetch_artifacts(self, _jid, *, dest_dir=None, ack_cleanup=None):
            seen_acks.append(bool(ack_cleanup))
            Path(dest_dir).mkdir(parents=True, exist_ok=True)
            (Path(dest_dir) / "execution.json").write_text("{}", encoding="utf-8")
            return {"ok": True}

    prov = ComputeHubProvider.__new__(ComputeHubProvider)
    prov.client = _FakeHubClient()

    class _Helper:
        def _settle_extracted_outputs(self, _job, _exec, _extract_dir, _payload):
            return {"summary": {"produced": 0}, "next_jobs": []}

    prov._helper = _Helper()
    prov.collect_and_score({"job_id": "j-hub-ack", "payload_json": json.dumps({"hub_job_id": "ch-1"})}, tmp_path / "sc_ack")
    assert seen_acks == [False]

    store_s = FlywheelStore(tmp_path / "fw_r14_settle.sqlite")
    store_s.upsert_target(
        "TFR1",
        molecule_type="VHH",
        len_min=100,
        len_max=150,
        construct_sha256="jkl012",
        shared_dir=str(tmp_path / "shared"),
    )
    store_s.create_arm("arm-s14", target_id="TFR1", epitope_id="ep1", engine_mode="RFD4", recipe={"max_rounds": 3})
    store_s.enqueue_job(
        "job-s14",
        arm_id="arm-s14",
        target_id="TFR1",
        requested_vram_gb=22.0,
        n_preds_planned=1,
        payload={"kind": "RFD4_GEN"},
        status="RUNNING",
    )
    cleaned_remote: list[str] = []

    class _GenSettleBackend:
        def collect_and_score(self, _job, scratch_dir):
            Path(scratch_dir).mkdir(parents=True, exist_ok=True)
            (Path(scratch_dir) / "keep.txt").write_text("must survive failed commit", encoding="utf-8")
            return {"summary": {"produced": 0}, "next_jobs": []}

        def cleanup_remote(self, job):
            cleaned_remote.append(str(job["job_id"]))

    runner_s = FlywheelRunner(store_s, _GenSettleBackend())  # type: ignore[arg-type]
    orig_upd_job_locked = store_s.update_job_locked
    monkeypatch.setattr(
        store_s,
        "update_job_locked",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("commit failure")),
    )
    job_s14 = store_s.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-s14'")[0]
    try:
        runner_s._settle_one(job_s14)
        raise AssertionError("Expected commit failure")
    except RuntimeError:
        pass
    assert (runner_s.scratch_root / "job-s14" / "keep.txt").is_file()
    assert cleaned_remote == []

    monkeypatch.setattr(store_s, "update_job_locked", orig_upd_job_locked)
    runner_s._settle_one(job_s14)
    assert not (runner_s.scratch_root / "job-s14").exists()
    assert cleaned_remote == ["job-s14"]

    # 3. R13 #9: Warm dashboard cache invalidated when force_refresh sees pool probe_error
    with dash_server._CLUSTER_CACHE_LOCK:
        dash_server._CLUSTER_CACHE.clear()
    pool_err_state = {"err": None}

    class _WarmThenFailPoolClient:
        def __init__(self, **_kw):
            pass

        def health(self):
            return {"ok": True}

        def list_gpus(self, **_kw):
            return [
                {
                    "provider_id": "rtai",
                    "node": "rtai-node-94",
                    "gpu_index": 0,
                    "total_vram_gb": 24.0,
                    "free_vram_gb": 22.0,
                    "status": "FREE",
                }
            ]

        def list_pools(self):
            return [{"provider_id": "rtai", "mode": "auto", "probe_error": pool_err_state["err"]}]

        def list_envs(self):
            return {"health": [{"env_id": "binder-eval-v1", "status": "READY"}]}

    monkeypatch.setattr(hub_client, "ComputeHubClient", _WarmThenFailPoolClient)
    snap_ok = dash_server.build_cluster_snapshot(tmp_path, force_refresh=False)
    assert snap_ok["stale"] is False

    pool_err_state["err"] = "probe timeout on rtai"
    snap_forced = dash_server.build_cluster_snapshot(tmp_path, force_refresh=True)
    assert snap_forced["stale"] is True

    # Immediate subsequent ordinary snapshot within 10s must NOT serve old stale=False warm cache
    snap_next = dash_server.build_cluster_snapshot(tmp_path, force_refresh=False)
    assert snap_next["stale"] is True
    assert snap_next["hub_error"] and "probe timeout on rtai" in snap_next["hub_error"]


def test_round15_codex_r14_findings_closed(tmp_path: Path, monkeypatch):
    from src.compute import hub_client
    from src.compute.hub_client import ComputeHubError
    from src.compute.hub_provider import ComputeHubProvider
    from src.core.store import FlywheelStore
    from src.dashboard import server as dash_server
    from src.worker.runner import FlywheelRunner

    store = FlywheelStore(tmp_path / "fw_r15.sqlite")
    store.upsert_target(
        "PDL1",
        molecule_type="VHH",
        len_min=100,
        len_max=140,
        construct_sha256="r15sha",
        shared_dir=str(tmp_path / "shared"),
    )

    # 1. R14 #3a: Empty gen round increments round_idx without swallowing unfinalized eval shard groups on startup
    store.create_arm("arm-empty15", target_id="PDL1", epitope_id="ep1", engine_mode="RFD4", recipe={"max_rounds": 10})
    store.enqueue_job(
        "job-empty15",
        arm_id="arm-empty15",
        target_id="PDL1",
        requested_vram_gb=22.0,
        n_preds_planned=1,
        payload={"kind": "PROTEINMPNN_DESIGN"},
        status="RUNNING",
    )

    # 2. R14 #3b + #4 + #9: Replay-safe eval settlement, atomic generator follow-ups, and durable cleanup outbox
    class _R15Backend:
        def __init__(self):
            self.fail_cleanup = False
            self.cleaned_ids: list[str] = []
            self.mode_map: dict[str, str] = {}

        def probe_gpus(self):
            return []

        def inspect_job(self, _job):
            return {"status": "RUNNING", "n_preds_done": 0}

        def collect_and_score(self, job, scratch_dir):
            Path(scratch_dir).mkdir(parents=True, exist_ok=True)
            (Path(scratch_dir) / "artifact.txt").write_text("temp-data\n", encoding="utf-8")
            jid = str(job["job_id"])
            mode = self.mode_map.get(jid)
            if mode == "empty_gen":
                return {"summary": {"produced": 0}, "next_jobs": [], "empty_reason": "ZERO_VALID"}
            if mode == "gen_next":
                return {
                    "summary": {"produced": 2},
                    "next_jobs": [{"kind": "ESMFOLD2_SCORE", "n_preds": 2, "candidates": ["c1", "c2"]}],
                }
            return []

        def cleanup_remote(self, job):
            if self.fail_cleanup:
                raise ComputeHubError("transient ack 503")
            self.cleaned_ids.append(str(job["job_id"]))

    backend = _R15Backend()
    backend.mode_map["job-empty15"] = "empty_gen"
    runner = FlywheelRunner(store, backend)  # type: ignore[arg-type]
    j_empty = store.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-empty15'")[0]
    runner._settle_one(j_empty)
    assert store.query_all("SELECT round_idx FROM arms WHERE arm_id='arm-empty15'")[0]["round_idx"] == 1

    # Seed an unfinalized SUCCEEDED eval shard group on the same arm (simulating crash before arm round update)
    store.enqueue_job(
        "job-after-empty-eval",
        arm_id="arm-empty15",
        target_id="PDL1",
        requested_vram_gb=22.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "shard_group_id": "sh-after-empty"},
        status="SUCCEEDED",
    )
    for _ in range(2):
        runner.reconcile_on_startup()
        assert store.query_all("SELECT round_idx FROM arms WHERE arm_id='arm-empty15'")[0]["round_idx"] == 2

    # Replay of successful eval _settle_one never increments round_idx twice (both normal replay & status='RUNNING' replay)
    store.create_arm("arm-replay15", target_id="PDL1", epitope_id="ep2", engine_mode="RFD4", recipe={"max_rounds": 10})
    store.enqueue_job(
        "job-eval-r15",
        arm_id="arm-replay15",
        target_id="PDL1",
        requested_vram_gb=22.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "shard_group_id": "sh-eval-r15"},
        status="RUNNING",
    )
    j_eval = store.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-eval-r15'")[0]
    runner._settle_one(j_eval)
    assert store.query_all("SELECT round_idx FROM arms WHERE arm_id='arm-replay15'")[0]["round_idx"] == 1
    runner._settle_one(j_eval)
    assert store.query_all("SELECT round_idx FROM arms WHERE arm_id='arm-replay15'")[0]["round_idx"] == 1
    store.update_job("job-eval-r15", status="RUNNING")
    runner._settle_one(j_eval)
    assert store.query_all("SELECT round_idx FROM arms WHERE arm_id='arm-replay15'")[0]["round_idx"] == 1

    # R14 #4: Generator settlement rolls back follow-up jobs cleanly on parent tx failure -> retry produces exactly 1 follow-up
    store.create_arm("arm-gen15", target_id="PDL1", epitope_id="ep3", engine_mode="RFD4", recipe={"max_rounds": 5})
    store.enqueue_job(
        "job-gen15",
        arm_id="arm-gen15",
        target_id="PDL1",
        requested_vram_gb=22.0,
        n_preds_planned=1,
        payload={"kind": "RFD4_GEN"},
        status="RUNNING",
    )
    backend.mode_map["job-gen15"] = "gen_next"
    j_gen15 = store.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-gen15'")[0]
    with monkeypatch.context() as mp:
        mp.setattr(store, "update_job_locked", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("parent tx aborted")))
        try:
            runner._settle_one(j_gen15)
            raise AssertionError("Expected RuntimeError on parent job update")
        except RuntimeError:
            pass
    assert len(store.query_all("SELECT job_id FROM gpu_jobs WHERE arm_id='arm-gen15'")) == 1

    res_gen15 = runner._settle_one(j_gen15)
    # 22 GB VRAM shards ['c1', 'c2'] into max_preds=1 (2 follow-up shards + 1 parent = 3 total rows)
    assert len(res_gen15["next_jobs"]) == 2
    assert len(store.query_all("SELECT job_id FROM gpu_jobs WHERE arm_id='arm-gen15'")) == 3
    runner._settle_one(j_gen15)
    assert len(store.query_all("SELECT job_id FROM gpu_jobs WHERE arm_id='arm-gen15'")) == 3

    # R14 #9: ComputeHubProvider.cleanup_remote propagates ComputeHubError & runner outbox replays failed cleanups
    class _FailingAckClient:
        def ack_cleanup(self, _jid):
            raise ComputeHubError("ack 503")

    hub_prov = ComputeHubProvider.__new__(ComputeHubProvider)
    hub_prov.client = _FailingAckClient()
    try:
        hub_prov.cleanup_remote({"job_id": "j-p", "payload_json": json.dumps({"hub_job_id": "ch-fail"})})
        raise AssertionError("Expected ComputeHubError from cleanup_remote")
    except ComputeHubError:
        pass

    store.enqueue_job(
        "job-clean15",
        arm_id="arm-replay15",
        target_id="PDL1",
        requested_vram_gb=22.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "shard_group_id": "sh-clean-15"},
        status="RUNNING",
    )
    backend.fail_cleanup = True
    backend.cleaned_ids.clear()
    j_clean15 = store.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-clean15'")[0]
    runner._settle_one(j_clean15)
    assert len(store.list_pending_job_cleanups()) == 1
    assert backend.cleaned_ids == []

    backend.fail_cleanup = False
    rec_clean = runner.reconcile_on_startup()
    assert rec_clean["cleanups_replayed"] == 1
    assert "job-clean15" in backend.cleaned_ids
    assert store.list_pending_job_cleanups() == []
    assert not (runner.scratch_root / "job-clean15").exists()

    # 3. R14 #10: Warm dashboard cache invalidated when force_refresh receives empty GPU list
    with dash_server._CLUSTER_CACHE_LOCK:
        dash_server._CLUSTER_CACHE.clear()
    gpu_state = {
        "gpus": [
            {
                "provider_id": "rtai",
                "node": "rtai-node-95",
                "gpu_index": 0,
                "total_vram_gb": 24.0,
                "free_vram_gb": 22.0,
                "status": "FREE",
            }
        ]
    }

    class _EmptyFallbackClient:
        def __init__(self, **_kw):
            pass
        def health(self):
            return {"ok": True}
        def list_gpus(self, **_kw):
            return list(gpu_state["gpus"])
        def list_pools(self):
            return [{"provider_id": "rtai", "mode": "auto", "probe_error": None}]
        def list_envs(self):
            return {"health": [{"env_id": "binder-eval-v1", "status": "READY"}]}

    monkeypatch.setattr(hub_client, "ComputeHubClient", _EmptyFallbackClient)
    s_warm = dash_server.build_cluster_snapshot(tmp_path, force_refresh=False)
    assert s_warm["stale"] is False

    gpu_state["gpus"] = []
    s_forced_empty = dash_server.build_cluster_snapshot(tmp_path, force_refresh=True)
    assert s_forced_empty["stale"] is True

    s_next_empty = dash_server.build_cluster_snapshot(tmp_path, force_refresh=False)
    assert s_next_empty["stale"] is True


def test_round16_codex_r15_findings_closed(tmp_path: Path, monkeypatch):
    import threading as _threading
    from src.compute import hub_client
    from src.compute.composite import CompositeComputeBackend
    from src.compute.hub_client import ComputeHubError
    from src.compute.hub_provider import ComputeHubProvider
    from src.core.store import FlywheelStore
    from src.dashboard import server as dash_server
    from src.worker.runner import FlywheelRunner

    store = FlywheelStore(tmp_path / "fw_r16.sqlite")
    store.upsert_target(
        "HER2",
        molecule_type="VHH",
        len_min=100,
        len_max=140,
        construct_sha256="r16sha",
        shared_dir=str(tmp_path / "shared"),
    )

    # 1. R15 #3: Legacy empty rounds with n_preds_done > 0 and only latest in last_empty_round do NOT block pending eval group
    store.create_arm(
        "arm-leg16",
        target_id="HER2",
        epitope_id="ep1",
        engine_mode="RFD4",
        recipe={
            "max_rounds": 10,
            "last_empty_round": {
                "round_idx": 2,
                "job_id": "g-leg-2",
                "kind": "PROTEINMPNN_DESIGN",
                "produced": 6,
                "at": "2026-01-01T00:02:00+00:00",
            },
        },
        status="ACTIVE",
    )
    store.update_arm("arm-leg16", round_idx=2)
    with store.transaction() as db:
        for jid_g, ts_g in (("g-leg-1", "2026-01-01T00:01:00+00:00"), ("g-leg-2", "2026-01-01T00:02:00+00:00")):
            db.execute(
                "INSERT INTO gpu_jobs(job_id, arm_id, target_id, requested_vram_gb, n_preds_planned, n_preds_done, status, payload_json, started_at, finished_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    jid_g, "arm-leg16", "HER2", 22.0, 6, 6, "SUCCEEDED",
                    json.dumps({"kind": "PROTEINMPNN_DESIGN"}), ts_g, ts_g,
                ),
            )
        db.execute(
            "INSERT INTO gpu_jobs(job_id, arm_id, target_id, requested_vram_gb, n_preds_planned, n_preds_done, status, payload_json, started_at, finished_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                "e-leg-3", "arm-leg16", "HER2", 22.0, 1, 1, "SUCCEEDED",
                json.dumps({"kind": "ESMFOLD2_SCORE", "shard_group_id": "sh-leg-3"}),
                "2026-01-01T00:03:00+00:00", "2026-01-01T00:03:30+00:00",
            ),
        )

    class _ReplayCheckBackend:
        def __init__(self):
            self.collect_calls = 0
            self.cleanup_calls: list[dict[str, Any]] = []
            self.fail_cleanup = False

        def probe_gpus(self):
            return []

        def inspect_job(self, _job):
            return {"status": "FAILED", "n_preds_done": 0, "error": "CUDA out of memory"}

        def collect_and_score(self, _job, _scratch_dir):
            self.collect_calls += 1
            return [
                {
                    "prediction_id": "pred-r16",
                    "protocol_digest": "proto-v1",
                    "candidate_id": "cand-r16",
                    "arm_id": "arm-replay16",
                    "parent_backbone_id": "bb-1",
                    "sequence": "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGVYGMDVWGQGTTVTVSS",
                    "t0_pass": True,
                    "seed": 42,
                    "ipsae_min": 0.42,
                    "inference_sec": 360.0,
                    "peak_vram_mb": 12000.0,
                }
            ]

        def cleanup_remote(self, job):
            if self.fail_cleanup:
                raise ComputeHubError("ack 503", status_code=503)
            self.cleanup_calls.append(dict(job))

    backend = _ReplayCheckBackend()
    runner = FlywheelRunner(store, backend)  # type: ignore[arg-type]
    for _ in range(2):
        runner.reconcile_on_startup()
        assert store.query_all("SELECT round_idx FROM arms WHERE arm_id='arm-leg16'")[0]["round_idx"] == 3

    # Eval replay check with nonzero inference_sec=360.0 (0.1h): gpu_hours_spent and round_idx are NOT double-counted and collect_and_score is skipped
    store.create_arm("arm-replay16", target_id="HER2", epitope_id="ep2", engine_mode="RFD4", recipe={"max_rounds": 10})
    store.enqueue_job(
        "job-eval16",
        arm_id="arm-replay16",
        target_id="HER2",
        requested_vram_gb=22.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "shard_group_id": "sh-rep16"},
        status="RUNNING",
    )
    j_eval16 = store.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-eval16'")[0]
    runner._settle_one(j_eval16)
    arm_rep_1 = store.query_all("SELECT round_idx, gpu_hours_spent FROM arms WHERE arm_id='arm-replay16'")[0]
    assert arm_rep_1["round_idx"] == 1
    assert abs(float(arm_rep_1["gpu_hours_spent"]) - 0.1) < 1e-6
    assert backend.collect_calls == 1

    res_replay = runner._settle_one(j_eval16)
    assert res_replay.get("already_settled") is True
    assert backend.collect_calls == 1
    arm_rep_2 = store.query_all("SELECT round_idx, gpu_hours_spent FROM arms WHERE arm_id='arm-replay16'")[0]
    assert arm_rep_2["round_idx"] == 1
    assert abs(float(arm_rep_2["gpu_hours_spent"]) - 0.1) < 1e-6

    # 2. R15 #9: Composite provider never silently routes hub jobs to ssh_cluster; permanent 404 clears outbox; OOM retry uses durable outbox
    class _DummySSH:
        provider_id = "ssh_cluster"
        def __init__(self): self.cleaned: list[str] = []
        def probe_gpus(self): return []
        def cluster_state_nodes(self): return []
        def cleanup_remote(self, job): self.cleaned.append(str(job["job_id"]))

    dummy_ssh = _DummySSH()
    comp = CompositeComputeBackend(tmp_path, store, [dummy_ssh], state_dir=tmp_path / "cs16")  # type: ignore[list-item]
    for bad_payload in (
        {"provider_id": "compute_hub", "hub_job_id": "ch-missing"},
        {"hub_job_id": "ch-missing"},
    ):
        try:
            comp.cleanup_remote({"job_id": "j-hub-miss", "payload_json": json.dumps(bad_payload)})
            raise AssertionError("Expected KeyError instead of falling back to ssh_cluster")
        except KeyError:
            pass
    assert dummy_ssh.cleaned == []

    class _MockStatusClient:
        def __init__(self, code: int):
            self.code = code
        def ack_cleanup(self, _jid):
            raise ComputeHubError(f"http {self.code}", status_code=self.code)

    hub_p = ComputeHubProvider.__new__(ComputeHubProvider)
    hub_p.client = _MockStatusClient(404)
    hub_p.cleanup_remote({"job_id": "j-404", "payload_json": json.dumps({"hub_job_id": "ch-404"})})  # must not raise
    hub_p.client = _MockStatusClient(503)
    try:
        hub_p.cleanup_remote({"job_id": "j-503", "payload_json": json.dumps({"hub_job_id": "ch-503"})})
        raise AssertionError("Expected ComputeHubError on 503")
    except ComputeHubError:
        pass

    # OOM retry branch preserves old hub_job_id cleanup in outbox when transient 503 fails, then replays on next startup drain
    store.enqueue_job(
        "job-oom16",
        arm_id="arm-replay16",
        target_id="HER2",
        requested_vram_gb=18.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "provider_id": "compute_hub", "hub_job_id": "ch-oom-old"},
        status="RUNNING",
    )
    store.update_job("job-oom16", remote_workdir="/remote/oom-old")
    backend.fail_cleanup = True
    backend.cleanup_calls.clear()
    with monkeypatch.context() as mp:
        mp.setattr(backend, "inspect_job", lambda _j: {"status": "FAILED", "n_preds_done": 0, "error": "CUDA out of memory"})
        mp.setattr(runner.backend, "probe_gpus", lambda: [])
        runner.tick(dry_run=False)
    j_oom_after = store.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-oom16'")[0]
    assert j_oom_after["status"] == "QUEUED"
    assert "hub_job_id" not in json.loads(j_oom_after["payload_json"])
    assert json.loads(j_oom_after["payload_json"])["retry_count"] == 1
    outbox_oom = store.list_pending_job_cleanups()
    assert len(outbox_oom) == 1 and outbox_oom[0]["job_id"] == "job-oom16#retry-0"

    backend.fail_cleanup = False
    rec_oom = runner.reconcile_on_startup()
    assert rec_oom["cleanups_replayed"] == 1
    assert store.list_pending_job_cleanups() == []
    assert any(json.loads(c["payload_json"]).get("hub_job_id") == "ch-oom-old" for c in backend.cleanup_calls)

    # 3. R15 #10: Stale slow empty response cannot invalidate a newer healthy cache entry
    with dash_server._CLUSTER_CACHE_LOCK:
        dash_server._CLUSTER_CACHE.clear()
    phase = {"step": "warm"}
    req_a_started = _threading.Event()
    req_b_done = _threading.Event()

    class _RaceClient:
        def __init__(self, **_kw):
            pass
        def health(self):
            return {"ok": True}
        def list_gpus(self, **_kw):
            cur = phase["step"]
            if cur == "warm":
                return [{"provider_id": "rtai", "node": "old-node", "gpu_index": 0, "total_vram_gb": 24.0, "free_vram_gb": 20.0, "status": "FREE"}]
            if cur == "race_a":
                req_a_started.set()
                assert req_b_done.wait(timeout=5.0)
                return []
            if cur == "race_b":
                return [{"provider_id": "rtai", "node": "new-node", "gpu_index": 0, "total_vram_gb": 24.0, "free_vram_gb": 24.0, "status": "FREE"}]
            return []
        def list_pools(self):
            return [{"provider_id": "rtai", "mode": "auto", "probe_error": None}]
        def list_envs(self):
            return {"health": [{"env_id": "binder-eval-v1", "status": "READY"}]}

    monkeypatch.setattr(hub_client, "ComputeHubClient", _RaceClient)
    warm = dash_server.build_cluster_snapshot(tmp_path, force_refresh=False)
    assert warm["gpus"][0]["node"] == "old-node" and warm["stale"] is False

    phase["step"] = "race_a"
    box_a: dict[str, Any] = {}

    def _run_a():
        box_a["res"] = dash_server.build_cluster_snapshot(tmp_path, force_refresh=True)

    th_ra = _threading.Thread(target=_run_a)
    th_ra.start()
    assert req_a_started.wait(timeout=5.0)
    phase["step"] = "race_b"
    snap_b = dash_server.build_cluster_snapshot(tmp_path, force_refresh=True)
    assert snap_b["gpus"][0]["node"] == "new-node" and snap_b["stale"] is False
    req_b_done.set()
    th_ra.join(timeout=5.0)

    cache_val = next(iter(dash_server._CLUSTER_CACHE.values()))
    assert cache_val["payload"]["gpus"][0]["node"] == "new-node"
    assert cache_val["invalidated"] is False
    assert box_a["res"]["gpus"][0]["node"] == "new-node" and box_a["res"]["stale"] is False


def test_round17_codex_r16_findings_closed(tmp_path: Path, monkeypatch):
    import sqlite3
    import threading as _threading
    from types import SimpleNamespace
    from src.compute import hub_client
    from src.compute import ssh_cluster as cm
    from src.core.store import FlywheelStore
    from src.dashboard import server as dash_server
    from src.worker.engines import ClusterComputeBackend
    from src.worker.runner import FlywheelRunner

    store = FlywheelStore(tmp_path / "fw_r17.sqlite")
    store.upsert_target(
        "MUC1",
        molecule_type="VHH",
        len_min=100,
        len_max=140,
        construct_sha256="r17sha",
        shared_dir=str(tmp_path / "shared"),
    )

    # 1. R16 #3: Legacy empty rounds still repair round_idx even if R15 already backfilled shard_group_finalizations
    store.create_arm(
        "arm-leg17",
        target_id="MUC1",
        epitope_id="ep1",
        engine_mode="RFD4",
        recipe={
            "max_rounds": 10,
            "last_empty_round": {
                "round_idx": 2,
                "job_id": "g17-2",
                "kind": "PROTEINMPNN_DESIGN",
                "produced": 6,
                "at": "2026-01-01T00:02:00+00:00",
            },
        },
        status="ACTIVE",
    )
    store.update_arm("arm-leg17", round_idx=2)
    with store.transaction() as db:
        for jid_g, ts_g in (("g17-1", "2026-01-01T00:01:00+00:00"), ("g17-2", "2026-01-01T00:02:00+00:00")):
            db.execute(
                "INSERT INTO gpu_jobs(job_id, arm_id, target_id, requested_vram_gb, n_preds_planned, n_preds_done, status, payload_json, started_at, finished_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    jid_g, "arm-leg17", "MUC1", 22.0, 6, 6, "SUCCEEDED",
                    json.dumps({"kind": "PROTEINMPNN_DESIGN"}), ts_g, ts_g,
                ),
            )
        db.execute(
            "INSERT INTO gpu_jobs(job_id, arm_id, target_id, requested_vram_gb, n_preds_planned, n_preds_done, status, payload_json, started_at, finished_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                "e17-3", "arm-leg17", "MUC1", 22.0, 1, 1, "SUCCEEDED",
                json.dumps({"kind": "ESMFOLD2_SCORE", "shard_group_id": "sh-leg-r15"}),
                "2026-01-01T00:03:00+00:00", "2026-01-01T00:03:30+00:00",
            ),
        )
        store.record_shard_group_finalized_locked(db, "arm-leg17", "sh-leg-r15")

    class _LockTestBackend:
        def __init__(self):
            self.collect_calls = 0
            self.in_collect = _threading.Event()
            self.release_collect = _threading.Event()

        def probe_gpus(self):
            return []

        def inspect_job(self, job):
            if str(job.get("job_id")) == "job-missing-prov":
                raise KeyError("provider removed")
            return {"status": "RUNNING", "n_preds_done": 0}

        def collect_and_score(self, _job, _scratch):
            self.collect_calls += 1
            self.in_collect.set()
            assert self.release_collect.wait(timeout=5.0)
            return [
                {
                    "prediction_id": "pred-r17-conc",
                    "protocol_digest": "proto-v1",
                    "candidate_id": "cand-r17-conc",
                    "arm_id": "arm-conc17",
                    "parent_backbone_id": "bb-17",
                    "sequence": "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGVYGMDVWGQGTTVTVSS",
                    "t0_pass": True,
                    "seed": 42,
                    "ipsae_min": 0.48,
                    "inference_sec": 360.0,
                    "peak_vram_mb": 12000.0,
                }
            ]

        def cleanup_remote(self, _job):
            pass

    backend = _LockTestBackend()
    runner = FlywheelRunner(store, backend)  # type: ignore[arg-type]
    for _ in range(2):
        runner.reconcile_on_startup()
        assert store.query_all("SELECT round_idx FROM arms WHERE arm_id='arm-leg17'")[0]["round_idx"] == 3

    # 2. R16 #4: Overlapping concurrent _settle_one calls on same job_id serialize so only 1 enters collect_and_score
    store.create_arm("arm-conc17", target_id="MUC1", epitope_id="ep2", engine_mode="RFD4", recipe={"max_rounds": 10})
    store.enqueue_job(
        "job-conc17",
        arm_id="arm-conc17",
        target_id="MUC1",
        requested_vram_gb=22.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "shard_group_id": "sh-conc17"},
        status="RUNNING",
    )
    j_conc17 = store.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-conc17'")[0]
    res_conc: list[dict[str, Any]] = []
    err_conc: list[BaseException] = []

    def _do_settle():
        try:
            res_conc.append(runner._settle_one(j_conc17))
        except BaseException as exc:
            err_conc.append(exc)

    th_s1 = _threading.Thread(target=_do_settle)
    th_s1.start()
    assert backend.in_collect.wait(timeout=5.0)
    th_s2 = _threading.Thread(target=_do_settle)
    th_s2.start()
    backend.release_collect.set()
    th_s1.join(timeout=5.0)
    th_s2.join(timeout=5.0)
    assert not err_conc and len(res_conc) == 2
    assert backend.collect_calls == 1
    assert any(r.get("already_settled") is True for r in res_conc)
    arm_c17 = store.query_all("SELECT round_idx, gpu_hours_spent FROM arms WHERE arm_id='arm-conc17'")[0]
    assert arm_c17["round_idx"] == 1 and abs(float(arm_c17["gpu_hours_spent"]) - 0.1) < 1e-6

    # 3. R16 #9: Disjoint SSH retry paths, SSH exit code 255 preserves outbox, tick() isolates inspect_job errors, and schema migration
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    cluster_yaml = cfg_dir / "cluster.yaml"
    cluster_yaml.write_text(
        "nodes: [{name: n1, host: node-h1}]\n"
        "storage:\n"
        "  shared_fs_root: /remote/runtime\n"
        "gpu_selection_policy: {}\n",
        encoding="utf-8",
    )
    exec_yaml = cfg_dir / "executors.yaml"
    exec_yaml.write_text(
        "remote:\n"
        "  runtime_root: /remote/runtime\n"
        "executors: {}\n",
        encoding="utf-8",
    )
    from src.worker import engines as engines_mod
    ccb = ClusterComputeBackend(
        tmp_path,
        store,
        cluster_cfg_path=cluster_yaml,
        executors_cfg_path=exec_yaml,
        state_dir=tmp_path / "ccb_state",
    )
    with monkeypatch.context() as mp:
        mp.setattr(ccb, "_stage_rfd4_denovo", lambda *_a, **_kw: ("echo run", {"ok": True}))
        mp.setattr(engines_mod, "_upload_directory", lambda *_a, **_kw: None)
        mp.setattr(cm, "ssh_run", lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout='{"pid": 123}', stderr=""))
        d1 = ccb.dispatch_job(
            {"job_id": "j-ssh-ret", "target_id": "MUC1", "requested_vram_gb": 12.0, "payload_json": json.dumps({"kind": "RFD4_DENOVO_GEN"})},
            {"host": "node-h1", "gpu_index": 0, "node": "n1", "gpu_uuid": "GPU-1", "gpu_name": "RTX3090", "status": "FREE", "free_vram_gb": 22.0},
        )
        d2 = ccb.dispatch_job(
            {"job_id": "j-ssh-ret", "target_id": "MUC1", "requested_vram_gb": 12.0, "payload_json": json.dumps({"kind": "RFD4_DENOVO_GEN", "retry_count": 1})},
            {"host": "node-h1", "gpu_index": 0, "node": "n1", "gpu_uuid": "GPU-1", "gpu_name": "RTX3090", "status": "FREE", "free_vram_gb": 22.0},
        )
        assert d1["remote_workdir"] == "/remote/runtime/runs/flywheel_v8/j-ssh-ret"
        assert d2["remote_workdir"] == "/remote/runtime/runs/flywheel_v8/j-ssh-ret-a2"
        assert d1["remote_workdir"] != d2["remote_workdir"]

        # Non-zero SSH returncode 255 raises RuntimeError and keeps pending cleanup row
        mp.setattr(cm, "ssh_run", lambda *_a, **_kw: SimpleNamespace(returncode=255, stdout="", stderr="Connection timed out"))
        try:
            ccb.cleanup_remote({"host": "node-h1", "remote_workdir": d1["remote_workdir"]})
            raise AssertionError("Expected RuntimeError on SSH rc=255")
        except RuntimeError as exc:
            assert "rc=255" in str(exc)

    # tick() isolates inspect_job KeyError on missing provider and still drains pending cleanups
    store.enqueue_job(
        "job-missing-prov",
        arm_id="arm-conc17",
        target_id="MUC1",
        requested_vram_gb=22.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "provider_id": "removed_hub"},
        status="RUNNING",
    )
    with store.transaction() as db:
        store.enqueue_pending_job_cleanup_locked(db, "job-drain17", scratch_dir=None, job_snapshot={"job_id": "job-drain17", "payload_json": "{}", "local_only": True})
    assert len(store.list_pending_job_cleanups()) == 1
    runner.tick(dry_run=False)
    assert store.list_pending_job_cleanups() == []

    # Pre-R16 DB migration adds job_snapshot_json safely and preserves existing rows
    old_db_path = tmp_path / "legacy_pre_r16.sqlite"
    con_old = sqlite3.connect(old_db_path)
    con_old.execute(
        "CREATE TABLE pending_job_cleanups (job_id TEXT PRIMARY KEY, scratch_dir TEXT, tar_path TEXT, created_at TEXT NOT NULL)"
    )
    con_old.execute(
        "INSERT INTO pending_job_cleanups(job_id, scratch_dir, tar_path, created_at) VALUES (?,?,?,?)",
        ("j-old-mig", str(tmp_path / "sc_old"), None, "2026-01-01T00:00:00Z"),
    )
    con_old.commit()
    con_old.close()
    migrated_store = FlywheelStore(old_db_path)
    migrated_rows = migrated_store.list_pending_job_cleanups()
    assert len(migrated_rows) == 1 and migrated_rows[0]["job_id"] == "j-old-mig"
    assert migrated_rows[0]["job_snapshot_json"] is None

    # 4. R16 #10: Reverse dashboard race: newer empty response invalidates cache before older healthy request returns
    with dash_server._CLUSTER_CACHE_LOCK:
        dash_server._CLUSTER_CACHE.clear()
    rev_state = {"mode": "warm"}
    older_started = _threading.Event()
    newer_done = _threading.Event()

    class _ReverseRaceClient:
        def __init__(self, **_kw):
            pass
        def health(self):
            return {"ok": True}
        def list_gpus(self, **_kw):
            m = rev_state["mode"]
            if m == "warm":
                return [{"provider_id": "rtai", "node": "warm-1", "gpu_index": 0, "total_vram_gb": 24.0, "free_vram_gb": 20.0, "status": "FREE"}]
            if m == "older_slow":
                older_started.set()
                assert newer_done.wait(timeout=5.0)
                return [{"provider_id": "rtai", "node": "old-healthy", "gpu_index": 0, "total_vram_gb": 24.0, "free_vram_gb": 20.0, "status": "FREE"}]
            if m == "newer_empty":
                return []
            return [{"provider_id": "rtai", "node": "fresh-4", "gpu_index": 0, "total_vram_gb": 24.0, "free_vram_gb": 22.0, "status": "FREE"}]
        def list_pools(self):
            return [{"provider_id": "rtai", "mode": "auto", "probe_error": None}]
        def list_envs(self):
            return {"health": [{"env_id": "binder-eval-v1", "status": "READY"}]}

    monkeypatch.setattr(hub_client, "ComputeHubClient", _ReverseRaceClient)
    assert dash_server.build_cluster_snapshot(tmp_path, force_refresh=False)["gpus"][0]["node"] == "warm-1"

    rev_state["mode"] = "older_slow"
    older_box: dict[str, Any] = {}
    th_old = _threading.Thread(target=lambda: older_box.setdefault("res", dash_server.build_cluster_snapshot(tmp_path, force_refresh=True)))
    th_old.start()
    assert older_started.wait(timeout=5.0)

    rev_state["mode"] = "newer_empty"
    newer_empty = dash_server.build_cluster_snapshot(tmp_path, force_refresh=True)
    assert newer_empty["stale"] is True
    newer_done.set()
    th_old.join(timeout=5.0)

    rev_state["mode"] = "fresh_next"
    next_snap = dash_server.build_cluster_snapshot(tmp_path, force_refresh=False)
    assert next_snap["gpus"][0]["node"] == "fresh-4"
    assert next_snap["stale"] is False
