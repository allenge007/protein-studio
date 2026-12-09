"""Dashboard & worker reliability regression tests (Rounds 28-36)."""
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


def test_round28_codex_r27_findings_closed(tmp_path: Path, monkeypatch):
    from src.compute.composite import CompositeComputeBackend
    from src.compute.hub_client import ComputeHubError
    from src.compute.hub_provider import ComputeHubProvider
    from src.core.store import FlywheelStore
    from src.worker import runner as runner_mod
    from src.worker.runner import FlywheelRunner

    seq_a = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGVYGMDVWGQGTTVTVSS"

    # 1. R27 #1: Post-commit KeyboardInterrupt + Worker 2 draining pending_job_cleanups before Worker 1 checks DB
    l0_dir28 = tmp_path / "l0_28"
    l0_dir28.mkdir(parents=True)
    db28 = l0_dir28 / "l0.sqlite"
    st_w1 = FlywheelStore(db28)
    st_w2 = FlywheelStore(db28)
    st_w1.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s28", shared_dir=str(tmp_path / "sh28"))
    st_w1.create_arm("arm-l0-28", target_id="MUC1", epitope_id="epl028", engine_mode="RFD4", recipe={"max_rounds": 10})
    st_w1.enqueue_job("job-l0-28", arm_id="arm-l0-28", target_id="MUC1", requested_vram_gb=20.0, n_preds_planned=2, payload={"kind": "ESMFOLD2_SCORE"}, status="RUNNING")
    cif1 = l0_dir28 / "new1.cif"
    cif2 = l0_dir28 / "new2.cif"
    cif1.write_text("NEW_1_28\n", encoding="utf-8")
    cif2.write_text("NEW_2_28\n", encoding="utf-8")

    class _Bk28:
        def __init__(self):
            self.cleanups = 0
        def probe_gpus(self): return []
        def inspect_job(self, _j): return {"status": "RUNNING", "n_preds_done": 0}
        def dispatch_job(self, _j, _g): return {"status": "FAILED"}
        def cleanup_remote(self, _j):
            self.cleanups += 1
        def collect_and_score(self, _j, _s):
            return [
                {"prediction_id": "p28-1", "protocol_digest": "p28", "candidate_id": "c28-1", "arm_id": "arm-l0-28", "sequence": seq_a, "structure_path": str(cif1), "seed": 42, "ipsae_min": 0.72, "inference_sec": 30.0},
                {"prediction_id": "p28-2", "protocol_digest": "p28", "candidate_id": "c28-2", "arm_id": "arm-l0-28", "sequence": seq_a, "structure_path": str(cif2), "seed": 43, "ipsae_min": 0.71, "inference_sec": 30.0},
            ]

    bk_w1 = _Bk28()
    bk_w2 = _Bk28()
    r_w1 = FlywheelRunner(st_w1, bk_w1)  # type: ignore[arg-type]
    r_w2 = FlywheelRunner(st_w2, bk_w2)  # type: ignore[arg-type]
    dst1 = r_w1.assets_root / "MUC1" / "c28-1" / "s42.cif"
    dst2 = r_w1.assets_root / "MUC1" / "c28-2" / "s43.cif"
    dst1.parent.mkdir(parents=True, exist_ok=True)
    dst2.parent.mkdir(parents=True, exist_ok=True)
    dst1.write_text("ORIG_1_28\n", encoding="utf-8")
    dst2.write_text("ORIG_2_28\n", encoding="utf-8")

    orig_conn28 = st_w1._connect

    class _ConProxy28:
        def __init__(self, inner):
            self._inner = inner
        def __getattr__(self, name):
            return getattr(self._inner, name)
        def commit(self):
            self._inner.commit()
            # Worker 2 drains pending_job_cleanups BEFORE Worker 1 checks DB commit status!
            drained = r_w2._drain_pending_job_cleanups()
            assert drained == 1
            raise KeyboardInterrupt("post-commit interrupt after Worker 2 drained cleanup")

    job28 = st_w1.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-l0-28'")[0]
    with monkeypatch.context() as mp:
        mp.setattr(st_w1, "_connect", lambda: _ConProxy28(orig_conn28()))
        try:
            r_w1._settle_one(job28)
            raise AssertionError("Expected KeyboardInterrupt after commit()")
        except KeyboardInterrupt:
            pass

    assert st_w2.list_pending_job_cleanups() == []
    assert bk_w2.cleanups == 1
    assert st_w2.query_all("SELECT status FROM gpu_jobs WHERE job_id='job-l0-28'")[0]["status"] == "SUCCEEDED"
    assert dst1.read_text(encoding="utf-8") == "NEW_1_28\n"
    assert dst2.read_text(encoding="utf-8") == "NEW_2_28\n"
    assert list(r_w1.assets_root.rglob("*.bak*")) == []
    assert list(r_w1.assets_root.rglob("*.tmp*")) == []

    # 2. R27 #2: Definitive Hub HTTP 400 rejection drops pending_dispatch_key -> next tick falls back to free SSH GPU
    st_f = FlywheelStore(tmp_path / "r28_fallback.sqlite")
    st_f.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s28", shared_dir=str(tmp_path / "sh28f"))
    st_f.create_arm("arm-f28", target_id="MUC1", epitope_id="epf28", engine_mode="RFD4", recipe={"max_rounds": 10})

    st_f.enqueue_job("job-400-ssh", arm_id="arm-f28", target_id="MUC1", requested_vram_gb=20.0, n_preds_planned=1, payload={"kind": "ESMFOLD2_SCORE"}, status="QUEUED")
    st_f.enqueue_job("job-timeout-keep", arm_id="arm-f28", target_id="MUC1", requested_vram_gb=20.0, n_preds_planned=1, payload={"kind": "ESMFOLD2_SCORE"}, status="QUEUED")

    hub_mode = {"free_gpu": True, "err_mode": "400", "polls": 0}
    ssh_mode = {"free_gpu": False, "launched": []}

    class _HubClient28:
        def poll_job(self, _jid: str) -> dict[str, Any]:
            hub_mode["polls"] += 1
            raise ComputeHubError("not found", status_code=404)
        def submit_job(self, **_kw):
            if hub_mode["err_mode"] == "400":
                raise ComputeHubError("missing workdir", status_code=400)
            raise ComputeHubError("read timeout", status_code=None)

    class _SSH28:
        provider_id = "ssh_cluster"
        def probe_gpus(self):
            if not ssh_mode["free_gpu"]:
                return []
            return [{
                "provider_id": "ssh_cluster",
                "host": "ssh-n28",
                "node": "ssh-n28",
                "gpu_index": 0,
                "status": "FREE",
                "free_vram_gb": 24.0,
                "total_vram_gb": 24.0,
            }]
        def cluster_state_nodes(self): return []
        def dispatch_job(self, job, _gpu):
            ssh_mode["launched"].append(job["job_id"])
            return {"status": "RUNNING", "host": "ssh-n28", "gpu_index": 0, "pid": 5678, "remote_workdir": "/r/ssh28"}
        def inspect_job(self, _j): return {"status": "RUNNING", "n_preds_done": 0}
        def collect_and_score(self, _j, _s): return []
        def cleanup_remote(self, _j): pass

    hub28 = ComputeHubProvider(tmp_path / "proj28", st_f, client=_HubClient28())  # type: ignore[arg-type]
    hub28.probe_gpus = lambda: ([{  # type: ignore[method-assign]
        "provider_id": "compute_hub",
        "hub_provider_id": "rtai",
        "pool_kind": "static",
        "host": "n28",
        "node": "n28",
        "gpu_index": 0,
        "status": "FREE",
        "free_vram_gb": 24.0,
        "total_vram_gb": 24.0,
    }] if hub_mode["free_gpu"] else [])
    hub28.cluster_state_nodes = lambda: []  # type: ignore[method-assign]
    hub28._helper._stage_esmfold2 = lambda *_a, **_kw: ("echo run", {"pred_meta": {"p1": {"candidate_id": "c1"}}})  # type: ignore[method-assign]

    comp28 = CompositeComputeBackend(tmp_path / "proj28", st_f, [hub28, _SSH28()], state_dir=tmp_path / "cs28")  # type: ignore[list-item]
    r28 = FlywheelRunner(st_f, comp28)  # type: ignore[arg-type]

    # Tick 1: job-400-ssh hits Hub HTTP 400 (drops key!); pause job-timeout-keep separately for timeout check
    st_f.update_job("job-timeout-keep", status="CANCELLED")
    with monkeypatch.context() as mp:
        mp.setattr(runner_mod, "enforce_disk_quota", lambda *_a, **_kw: {"disk_hold": False})
        r28.tick()
    r400 = st_f.query_all("SELECT status, payload_json FROM gpu_jobs WHERE job_id='job-400-ssh'")[0]
    assert r400["status"] == "QUEUED" and "pending_dispatch_key" not in json.loads(r400["payload_json"])

    # Also test ambiguous timeout keeps key on job-timeout-keep
    st_f.update_job("job-400-ssh", status="CANCELLED")
    st_f.update_job("job-timeout-keep", status="QUEUED")
    hub_mode["err_mode"] = "timeout"
    with monkeypatch.context() as mp:
        mp.setattr(runner_mod, "enforce_disk_quota", lambda *_a, **_kw: {"disk_hold": False})
        r28.tick()
    rto = st_f.query_all("SELECT status, payload_json FROM gpu_jobs WHERE job_id='job-timeout-keep'")[0]
    assert rto["status"] == "QUEUED" and "pending_dispatch_key" in json.loads(rto["payload_json"])

    # Tick 3: Re-enable job-400-ssh; Hub has 0 GPUs, SSH has 1 FREE GPU -> job-400-ssh launches on SSH while job-timeout-keep waits
    st_f.update_job("job-400-ssh", status="QUEUED")
    hub_mode["free_gpu"] = False
    ssh_mode["free_gpu"] = True
    with monkeypatch.context() as mp:
        mp.setattr(runner_mod, "enforce_disk_quota", lambda *_a, **_kw: {"disk_hold": False})
        r28.tick()

    assert ssh_mode["launched"] == ["job-400-ssh"]
    assert st_f.query_all("SELECT status, host FROM gpu_jobs WHERE job_id='job-400-ssh'")[0]["status"] == "RUNNING"
    assert st_f.query_all("SELECT status FROM gpu_jobs WHERE job_id='job-timeout-keep'")[0]["status"] == "QUEUED"


def test_round29_codex_r28_findings_closed(tmp_path: Path, monkeypatch):
    from src.compute.composite import CompositeComputeBackend
    from src.compute.hub_client import ComputeHubError
    from src.compute.hub_provider import ComputeHubProvider
    from src.core.store import FlywheelStore
    from src.worker import runner as runner_mod
    from src.worker.runner import FlywheelRunner

    # R28 regression: If Hub inserts QUEUED job row AND still returns HTTP 400 (post-insert failure),
    # ComputeHubProvider polls det_jid BEFORE dropping pending_dispatch_key and recovers the Hub job without SSH duplication.
    st29 = FlywheelStore(tmp_path / "r29.sqlite")
    st29.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s29", shared_dir=str(tmp_path / "sh29"))
    st29.create_arm("arm-29", target_id="MUC1", epitope_id="ep29", engine_mode="RFD4", recipe={"max_rounds": 10})

    st29.enqueue_job("job-post-400", arm_id="arm-29", target_id="MUC1", requested_vram_gb=20.0, n_preds_planned=1, payload={"kind": "ESMFOLD2_SCORE"}, status="QUEUED")
    st29.enqueue_job("job-400-503", arm_id="arm-29", target_id="MUC1", requested_vram_gb=20.0, n_preds_planned=1, payload={"kind": "ESMFOLD2_SCORE"}, status="CANCELLED")
    st29.enqueue_job("job-pre-400", arm_id="arm-29", target_id="MUC1", requested_vram_gb=20.0, n_preds_planned=1, payload={"kind": "ESMFOLD2_SCORE"}, status="CANCELLED")

    hub_db29: dict[str, dict[str, Any]] = {}
    poll_mode29 = {"503": False}
    hub_gpu29 = {"free": True}
    ssh_launched29: list[str] = []

    class _HubClient29:
        def poll_job(self, jid: str) -> dict[str, Any]:
            if poll_mode29["503"]:
                raise ComputeHubError("HTTP 503", status_code=503)
            if jid not in hub_db29:
                raise ComputeHubError("not found", status_code=404)
            return dict(hub_db29[jid])

        def submit_job(self, *, tenant, project_id, meta=None, idempotency_key=None, **_kw):
            assert idempotency_key is not None
            fjid = str((meta or {}).get("flywheel_job_id") or "")
            det_jid = ComputeHubProvider.deterministic_hub_job_id(tenant, project_id, idempotency_key)
            if fjid == "job-post-400":
                # Simulated buggy Hub: inserted QUEUED row BEFORE raising HTTP 400!
                hub_db29[det_jid] = {
                    "job_id": det_jid,
                    "tenant": tenant,
                    "project_id": project_id,
                    "provider_id": "rtai",
                    "node": "n29",
                    "gpu_index": 0,
                    "status": "QUEUED",
                    "remote_workdir": f"/r/{det_jid}",
                    "meta": dict(meta or {}, idempotency_key=idempotency_key),
                }
                raise ComputeHubError("post-insert ValueError 400", status_code=400)
            if fjid == "job-400-503":
                raise ComputeHubError("post-insert 400", status_code=400)
            # job-pre-400: genuine pre-insert 400 (no row created)
            raise ComputeHubError("missing workdir 400", status_code=400)

    class _SSH29:
        provider_id = "ssh_cluster"
        def probe_gpus(self):
            return [{
                "provider_id": "ssh_cluster",
                "host": "ssh-n29",
                "node": "ssh-n29",
                "gpu_index": 0,
                "status": "FREE",
                "free_vram_gb": 24.0,
                "total_vram_gb": 24.0,
            }]
        def cluster_state_nodes(self): return []
        def dispatch_job(self, job, _gpu):
            ssh_launched29.append(job["job_id"])
            return {"status": "RUNNING", "host": "ssh-n29", "gpu_index": 0, "pid": 8888, "remote_workdir": "/r/ssh29"}
        def inspect_job(self, _j): return {"status": "RUNNING", "n_preds_done": 0}
        def collect_and_score(self, _j, _s): return []
        def cleanup_remote(self, _j): pass

    hub29 = ComputeHubProvider(tmp_path / "proj29", st29, client=_HubClient29())  # type: ignore[arg-type]
    hub29.probe_gpus = lambda: ([{  # type: ignore[method-assign]
        "provider_id": "compute_hub",
        "hub_provider_id": "rtai",
        "pool_kind": "static",
        "host": "n29",
        "node": "n29",
        "gpu_index": 0,
        "status": "FREE",
        "free_vram_gb": 24.0,
        "total_vram_gb": 24.0,
    }] if hub_gpu29["free"] else [])
    hub29.cluster_state_nodes = lambda: []  # type: ignore[method-assign]
    hub29._helper._stage_esmfold2 = lambda *_a, **_kw: ("echo run", {"pred_meta": {"p1": {"candidate_id": "c1"}}})  # type: ignore[method-assign]

    comp29 = CompositeComputeBackend(tmp_path / "proj29", st29, [hub29, _SSH29()], state_dir=tmp_path / "cs29")  # type: ignore[list-item]
    r29 = FlywheelRunner(st29, comp29)  # type: ignore[arg-type]

    # Case 1: post-insert 400 -> poll_job finds saved Hub job -> RUNNING on Hub, ZERO SSH launches
    with monkeypatch.context() as mp:
        mp.setattr(runner_mod, "enforce_disk_quota", lambda *_a, **_kw: {"disk_hold": False})
        r29.tick()
    r_p400 = st29.query_all("SELECT status, payload_json FROM gpu_jobs WHERE job_id='job-post-400'")[0]
    assert r_p400["status"] == "RUNNING"
    p_p400 = json.loads(r_p400["payload_json"])
    assert p_p400["provider_id"] == "compute_hub" and p_p400["hub_job_id"] in hub_db29
    assert ssh_launched29 == []

    # Case 2: HTTP 400 followed by poll_job 503 keeps pending_dispatch_key (fails closed against SSH fork)
    st29.update_job("job-post-400", status="CANCELLED")
    st29.update_job("job-400-503", status="QUEUED")
    poll_mode29["503"] = True
    with monkeypatch.context() as mp:
        mp.setattr(runner_mod, "enforce_disk_quota", lambda *_a, **_kw: {"disk_hold": False})
        r29.tick()
    r_503 = st29.query_all("SELECT status, payload_json FROM gpu_jobs WHERE job_id='job-400-503'")[0]
    assert r_503["status"] == "QUEUED" and "pending_dispatch_key" in json.loads(r_503["payload_json"])
    st29.update_job("job-400-503", status="CANCELLED")

    # Case 3: Genuine pre-insert HTTP 400 with poll_job=404 drops key and falls back to SSH on next tick
    poll_mode29["503"] = False
    st29.update_job("job-pre-400", status="QUEUED")
    with monkeypatch.context() as mp:
        mp.setattr(runner_mod, "enforce_disk_quota", lambda *_a, **_kw: {"disk_hold": False})
        r29.tick()
    assert st29.query_all("SELECT status FROM gpu_jobs WHERE job_id='job-pre-400'")[0]["status"] == "QUEUED"
    assert "pending_dispatch_key" not in json.loads(st29.query_all("SELECT payload_json FROM gpu_jobs WHERE job_id='job-pre-400'")[0]["payload_json"])

    hub_gpu29["free"] = False
    with monkeypatch.context() as mp:
        mp.setattr(runner_mod, "enforce_disk_quota", lambda *_a, **_kw: {"disk_hold": False})
        r29.tick()
    assert ssh_launched29 == ["job-pre-400"]
    assert st29.query_all("SELECT status FROM gpu_jobs WHERE job_id='job-pre-400'")[0]["status"] == "RUNNING"


def test_round30_codex_r29_findings_closed(tmp_path: Path, monkeypatch):
    from src.compute.composite import CompositeComputeBackend
    from src.compute.hub_client import ComputeHubError
    from src.compute.hub_provider import ComputeHubProvider
    from src.core.store import FlywheelStore
    from src.worker import runner as runner_mod
    from src.worker.runner import FlywheelRunner

    st30 = FlywheelStore(tmp_path / "r30.sqlite")
    st30.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s30", shared_dir=str(tmp_path / "sh30"))
    st30.create_arm("arm-30", target_id="MUC1", epitope_id="ep30", engine_mode="RFD4", recipe={"max_rounds": 10})

    hub_state = {"poll_mode": "500", "hub_free": True}
    calls30 = {"submit": 0, "poll": 0}
    hub_db30: dict[str, dict[str, Any]] = {}
    ssh_launched30: list[str] = []

    class _HubClient30:
        def poll_job(self, jid: str) -> dict[str, Any]:
            calls30["poll"] += 1
            if hub_state["poll_mode"] == "500":
                raise ComputeHubError(
                    f"compute-hub GET /v1/jobs/{jid} returned HTTP 500: KeyError('missing_remote_field')",
                    status_code=500,
                )
            if jid not in hub_db30:
                raise ComputeHubError("not found", status_code=404)
            return dict(hub_db30[jid])

        def submit_job(self, *, tenant, project_id, meta=None, idempotency_key=None, **_kw):
            calls30["submit"] += 1
            assert idempotency_key is not None
            det_jid = ComputeHubProvider.deterministic_hub_job_id(tenant, project_id, idempotency_key)
            hub_db30[det_jid] = {
                "job_id": det_jid,
                "tenant": tenant,
                "project_id": project_id,
                "provider_id": "rtai",
                "node": "n30",
                "gpu_index": 0,
                "status": "RUNNING",
                "remote_workdir": f"/r/{det_jid}",
                "meta": dict(meta or {}, idempotency_key=idempotency_key),
            }
            raise ComputeHubError("legacy HTTP 400 after persist", status_code=400)

    class _SSH30:
        provider_id = "ssh_cluster"

        def probe_gpus(self):
            return [
                {
                    "provider_id": "ssh_cluster",
                    "host": "ssh-n30",
                    "node": "ssh-n30",
                    "gpu_index": 0,
                    "status": "FREE",
                    "free_vram_gb": 24.0,
                    "total_vram_gb": 24.0,
                }
            ]

        def cluster_state_nodes(self):
            return []

        def dispatch_job(self, job, _gpu):
            ssh_launched30.append(job["job_id"])
            return {"status": "RUNNING", "host": "ssh-n30", "gpu_index": 0, "pid": 9999, "remote_workdir": "/r/ssh30"}

        def inspect_job(self, _j):
            return {"status": "RUNNING", "n_preds_done": 0}

        def collect_and_score(self, _j, _s):
            return []

        def cleanup_remote(self, _j):
            pass

    hub30 = ComputeHubProvider(tmp_path / "proj30", st30, client=_HubClient30())  # type: ignore[arg-type]
    hub30.probe_gpus = lambda: (  # type: ignore[method-assign]
        [
            {
                "provider_id": "compute_hub",
                "hub_provider_id": "rtai",
                "pool_kind": "static",
                "host": "n30",
                "node": "n30",
                "gpu_index": 0,
                "status": "FREE",
                "free_vram_gb": 24.0,
                "total_vram_gb": 24.0,
            }
        ]
        if hub_state["hub_free"]
        else []
    )
    hub30.cluster_state_nodes = lambda: []  # type: ignore[method-assign]
    hub30._helper._stage_esmfold2 = lambda *_a, **_kw: ("echo run", {"pred_meta": {"p1": {"candidate_id": "c1"}}})  # type: ignore[method-assign]

    # Case A: Direct ComputeHubProvider.dispatch_job keeps pending_dispatch_key when poll_job returns HTTP 500
    direct_job = {
        "job_id": "j-prov-500",
        "arm_id": "arm-30",
        "target_id": "MUC1",
        "requested_vram_gb": 20.0,
        "payload_json": json.dumps(
            {"kind": "ESMFOLD2_SCORE", "pending_dispatch_key": "j-prov-500:r1:1111", "_dispatch_key_fresh": True}
        ),
    }
    direct_res = hub30.dispatch_job(
        direct_job,
        {"provider_id": "compute_hub", "hub_provider_id": "rtai", "node": "n30", "gpu_index": 0},
    )
    assert calls30["submit"] == 1 and calls30["poll"] >= 1
    assert direct_res["status"] == "BLOCKED"
    assert direct_res["drop_dispatch_key"] is False
    assert json.loads(direct_res["payload_json"])["pending_dispatch_key"] == "j-prov-500:r1:1111"

    # Case B: End-to-end FlywheelRunner fails closed on HTTP 500 (never forks onto SSH), then recovers once Hub poll heals
    comp30 = CompositeComputeBackend(tmp_path / "proj30", st30, [hub30, _SSH30()], state_dir=tmp_path / "cs30")  # type: ignore[list-item]
    r30 = FlywheelRunner(st30, comp30)  # type: ignore[arg-type]
    st30.enqueue_job(
        "job-r30-500",
        arm_id="arm-30",
        target_id="MUC1",
        requested_vram_gb=20.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE"},
        status="QUEUED",
    )

    with monkeypatch.context() as mp:
        mp.setattr(runner_mod, "enforce_disk_quota", lambda *_a, **_kw: {"disk_hold": False})
        r30.tick()
    row1 = st30.query_all("SELECT status, payload_json FROM gpu_jobs WHERE job_id='job-r30-500'")[0]
    p1 = json.loads(row1["payload_json"])
    assert row1["status"] == "QUEUED" and "pending_dispatch_key" in p1
    assert ssh_launched30 == []

    # Subsequent SSH-only tick MUST NOT start a duplicate copy while Hub poll still returns HTTP 500
    hub_state["hub_free"] = False
    with monkeypatch.context() as mp:
        mp.setattr(runner_mod, "enforce_disk_quota", lambda *_a, **_kw: {"disk_hold": False})
        r30.tick()
    row2 = st30.query_all("SELECT status, payload_json FROM gpu_jobs WHERE job_id='job-r30-500'")[0]
    assert row2["status"] == "QUEUED" and json.loads(row2["payload_json"])["pending_dispatch_key"] == p1["pending_dispatch_key"]
    assert ssh_launched30 == []

    # Once Hub poll heals (200 OK), recovery promotes original Hub RUNNING job with ZERO SSH launches
    hub_state["poll_mode"] = "ok"
    with monkeypatch.context() as mp:
        mp.setattr(runner_mod, "enforce_disk_quota", lambda *_a, **_kw: {"disk_hold": False})
        r30.tick()
    row3 = st30.query_all("SELECT status, payload_json FROM gpu_jobs WHERE job_id='job-r30-500'")[0]
    p3 = json.loads(row3["payload_json"])
    assert row3["status"] == "RUNNING" and p3["provider_id"] == "compute_hub" and p3["hub_job_id"] in hub_db30
    assert ssh_launched30 == []


def test_round31_codex_r30_findings_closed(tmp_path: Path, monkeypatch):
    from datetime import datetime, timedelta, timezone
    import os as _os
    from pathlib import Path as _Path
    from src.compute.composite import CompositeComputeBackend
    from src.compute.hub_client import ComputeHubError
    from src.compute.hub_provider import ComputeHubProvider
    from src.core.store import FlywheelStore
    from src.dashboard import read_models as rm_mod
    from src.rsi.online import detect_and_retire_converged_arms
    from src.worker import runner as runner_mod
    from src.worker.runner import FlywheelRunner

    seq_a = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGVYGMDVWGQGTTVTVSS"

    # 1. R30 #1: Fresh staging FileExistsError drops pending_dispatch_key and unblocks SSH fallback
    st31 = FlywheelStore(tmp_path / "r31.sqlite")
    st31.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s31", shared_dir=str(tmp_path / "sh31"))
    st31.create_arm("arm-31", target_id="MUC1", epitope_id="ep31", engine_mode="RFD4", recipe={"max_rounds": 10})
    st31.enqueue_job("job-stage-fail31", arm_id="arm-31", target_id="MUC1", requested_vram_gb=20.0, n_preds_planned=1, payload={"kind": "ESMFOLD2_SCORE"}, status="QUEUED")

    hub_free31 = {"v": True}
    ssh_launched31: list[str] = []

    class _HubClient31:
        def poll_job(self, _jid: str) -> dict[str, Any]:
            raise ComputeHubError("not found", status_code=404)

        def submit_job(self, **_kw):
            raise AssertionError("Should fail at staging before submit_job")

    class _SSH31:
        provider_id = "ssh_cluster"

        def probe_gpus(self):
            return [
                {
                    "provider_id": "ssh_cluster",
                    "host": "ssh-n31",
                    "node": "ssh-n31",
                    "gpu_index": 0,
                    "status": "FREE",
                    "free_vram_gb": 24.0,
                    "total_vram_gb": 24.0,
                }
            ]

        def cluster_state_nodes(self):
            return []

        def dispatch_job(self, job, _gpu):
            ssh_launched31.append(job["job_id"])
            return {"status": "RUNNING", "host": "ssh-n31", "gpu_index": 0, "pid": 1131, "remote_workdir": "/r/ssh31"}

        def inspect_job(self, _j):
            return {"status": "RUNNING", "n_preds_done": 0}

        def collect_and_score(self, _j, _s):
            return []

        def cleanup_remote(self, _j):
            pass

    hub31 = ComputeHubProvider(tmp_path / "proj31", st31, client=_HubClient31())  # type: ignore[arg-type]
    hub31.probe_gpus = lambda: (  # type: ignore[method-assign]
        [
            {
                "provider_id": "compute_hub",
                "hub_provider_id": "rtai",
                "pool_kind": "static",
                "host": "n31",
                "node": "n31",
                "gpu_index": 0,
                "status": "FREE",
                "free_vram_gb": 24.0,
                "total_vram_gb": 24.0,
            }
        ]
        if hub_free31["v"]
        else []
    )
    hub31.cluster_state_nodes = lambda: []  # type: ignore[method-assign]

    comp31 = CompositeComputeBackend(tmp_path / "proj31", st31, [hub31, _SSH31()], state_dir=tmp_path / "cs31")  # type: ignore[list-item]
    r31 = FlywheelRunner(st31, comp31)  # type: ignore[arg-type]

    orig_mkdir = _Path.mkdir

    def _fail_stage_mkdir(self, mode=0o777, parents=False, exist_ok=False):
        if str(self).endswith("/job-stage-fail31/stage"):
            raise FileExistsError("injected stage mkdir conflict")
        return orig_mkdir(self, mode=mode, parents=parents, exist_ok=exist_ok)

    with monkeypatch.context() as mp:
        mp.setattr(runner_mod, "enforce_disk_quota", lambda *_a, **_kw: {"disk_hold": False})
        mp.setattr(_Path, "mkdir", _fail_stage_mkdir)
        r31.tick()

    row_s = st31.query_all("SELECT status, payload_json FROM gpu_jobs WHERE job_id='job-stage-fail31'")[0]
    assert row_s["status"] == "QUEUED"
    assert "pending_dispatch_key" not in json.loads(row_s["payload_json"])
    assert ssh_launched31 == []

    # SSH-only tick immediately dispatches job-stage-fail31
    hub_free31["v"] = False
    with monkeypatch.context() as mp:
        mp.setattr(runner_mod, "enforce_disk_quota", lambda *_a, **_kw: {"disk_hold": False})
        r31.tick()
    assert ssh_launched31 == ["job-stage-fail31"]
    assert st31.query_all("SELECT status FROM gpu_jobs WHERE job_id='job-stage-fail31'")[0]["status"] == "RUNNING"

    # 2. R30 #4: Offline retirement respects DISPATCHING jobs AND commits CONVERGED + rsi_events atomically
    st_rsi = FlywheelStore(tmp_path / "r31_rsi.sqlite")
    st_rsi.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s31", shared_dir=str(tmp_path / "sh31"))
    st_rsi.create_arm("arm-br31", target_id="MUC1", epitope_id="ep31", engine_mode="BREADTH_DE_NOVO", recipe={"generation_halted": True})
    st_rsi.enqueue_job("job-disp31", arm_id="arm-br31", target_id="MUC1", requested_vram_gb=20.0, n_preds_planned=1, payload={"kind": "ESMFOLD2_SCORE"}, status="DISPATCHING")

    assert detect_and_retire_converged_arms(st_rsi) == []
    assert st_rsi.query_all("SELECT status FROM arms WHERE arm_id='arm-br31'")[0]["status"] == "ACTIVE"

    st_rsi.update_job("job-disp31", status="FAILED")
    st_rsi.create_arm("arm-ref31", target_id="MUC1", epitope_id="ep31", engine_mode="PARTIAL_DIFFUSION", recipe={})
    st_rsi.set_flag("arm_prev_floor:arm-ref31", {"floor": 0.50, "round": 1})
    st_rsi.update_arm("arm-ref31", round_idx=2, best_floor_score=0.501, stagnant_rounds=1)

    with monkeypatch.context() as mp:
        mp.setattr(st_rsi, "record_rsi_event", lambda **_kw: (_ for _ in ()).throw(RuntimeError("injected rsi event fail")))
        try:
            detect_and_retire_converged_arms(st_rsi)
            raise AssertionError("Expected RuntimeError during record_rsi_event")
        except RuntimeError:
            pass
    assert st_rsi.query_all("SELECT status FROM arms WHERE arm_id='arm-br31'")[0]["status"] == "ACTIVE"
    assert st_rsi.query_all("SELECT rsi_events.event_id FROM rsi_events") == []

    # Without fault both arms retire atomically with matching rsi_events
    ret = detect_and_retire_converged_arms(st_rsi)
    assert set(ret) == {"arm-br31", "arm-ref31"}
    ev_rows = st_rsi.query_all("SELECT after_json FROM rsi_events ORDER BY event_id")
    assert len(ev_rows) == 2

    # 3. R30 #5: Worker tick(dry_run=True) never writes cluster_state.json
    dry_state_dir = tmp_path / "cs_dry31"
    comp_dry = CompositeComputeBackend(tmp_path / "proj31", st31, [_SSH31()], state_dir=dry_state_dir)  # type: ignore[list-item]
    dry_ops: list[str] = []
    orig_write_text = _Path.write_text
    orig_replace = _Path.replace

    def _spy_write(self, data, *a, **kw):
        if "cluster_state.json" in self.name:
            dry_ops.append(f"write:{self.name}")
        return orig_write_text(self, data, *a, **kw)

    def _spy_replace(self, dst):
        if "cluster_state.json" in str(dst):
            dry_ops.append(f"replace:{_Path(dst).name}")
        return orig_replace(self, dst)

    with monkeypatch.context() as mp:
        mp.setattr(_Path, "write_text", _spy_write)
        mp.setattr(_Path, "replace", _spy_replace)
        preview = FlywheelRunner(st31, comp_dry).tick(dry_run=True)  # type: ignore[arg-type]

    assert preview["dry_run"] is True and preview["available_gpus"] == 1
    assert dry_ops == []
    assert not (dry_state_dir / "cluster_state.json").exists()

    # Normal non-dry probe still persists cluster_state.json
    comp_dry.probe_gpus()
    assert (dry_state_dir / "cluster_state.json").is_file()

    # 4. R30 #6: archive_cold_records exports candidate + prediction Parquet without deleting SQLite lineage rows
    old_ts = (datetime.now(timezone.utc) - timedelta(days=14)).isoformat()
    st_rsi.record_candidate(
        "cid-cold-31",
        target_id="MUC1",
        arm_id="arm-br31",
        parent_backbone_id="bb31",
        sequence=seq_a,
        t0_pass=True,
        retention_tier="AUDIT_ONLY",
    )
    st_rsi.record_prediction(
        "pred-cold-31",
        candidate_id="cid-cold-31",
        protocol_digest="proto31",
        seed=42,
        tier="FULL_MSA",
        ipsae_min=0.41,
    )
    with st_rsi.transaction() as db:
        db.execute("UPDATE candidates SET created_at=? WHERE candidate_id='cid-cold-31'", (old_ts,))

    arch = st_rsi.archive_cold_records(tmp_path / "cold_out31", older_than_days=7)
    assert arch["archived"] == 1 and arch["archived_predictions"] == 1 and arch["deleted_rows"] == 0
    assert arch["parquet"] and _Path(arch["parquet"]).is_file()
    assert arch["predictions_parquet"] and _Path(arch["predictions_parquet"]).is_file()
    assert len(st_rsi.query_all("SELECT candidate_id FROM candidates WHERE candidate_id='cid-cold-31'")) == 1
    assert len(st_rsi.query_all("SELECT prediction_id FROM predictions WHERE prediction_id='pred-cold-31'")) == 1

    # 5. R30 #7a: _PROGRESS_CACHE replaces entry across 3 DB mtime changes (no stale growth)
    with rm_mod._PROGRESS_CACHE_LOCK:
        rm_mod._PROGRESS_CACHE.clear()
    st_p = FlywheelStore(tmp_path / "prog31.sqlite")
    st_p.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s31", shared_dir=str(tmp_path / "sh31"))
    st_p.create_arm("arm-p31", target_id="MUC1", epitope_id="ep31", engine_mode="RFD4", recipe={"max_rounds": 10})
    base_ns = int(st_p.db_path.stat().st_mtime_ns)
    for idx in range(3):
        st_p.record_candidate(f"c-p31-{idx}", target_id="MUC1", arm_id="arm-p31", parent_backbone_id="bb", sequence=seq_a, t0_pass=True)
        st_p.record_prediction(
            f"p-p31-{idx}",
            candidate_id=f"c-p31-{idx}",
            protocol_digest="proto",
            seed=42 + idx,
            tier="FULL_MSA",
            ipsae_min=0.5 + 0.01 * idx,
        )
        _os.utime(st_p.db_path, ns=(base_ns + (idx + 1) * 1_000_000_000, base_ns + (idx + 1) * 1_000_000_000))
        prog_res = rm_mod.build_progress_payload(st_p, window="24h")
        assert prog_res["summary"]["window_evals"] == idx + 1
    with rm_mod._PROGRESS_CACHE_LOCK:
        keys_for_db = [k for k in rm_mod._PROGRESS_CACHE if k[0] == str(st_p.db_path)]
        assert len(keys_for_db) == 1

    # 6. R30 #7b: /api/wiki/note reflects external edits in BOTH note Markdown AND idx.get_links within 60s
    fw_w = tmp_path / "wiki_ws/runs/_flywheel"
    FlywheelStore(fw_w / "flywheel.sqlite").upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="w", shared_dir=str(tmp_path))
    MemoryStore(fw_w / "memory.sqlite")
    ws_w = tmp_path / "wiki_ws"
    srv = create_dashboard_server(ws_w, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        tok = json.loads(urllib.request.urlopen(f"{base}/api/health", timeout=5).read().decode())["csrf_token"]
        _post_json(f"{base}/api/wiki/write", {"path": "01_targets/TargetB.md", "title": "TargetB", "content": "B"}, token=tok)
        _post_json(f"{base}/api/wiki/write", {"path": "01_targets/TargetC.md", "title": "TargetC", "content": "C"}, token=tok)
        _post_json(f"{base}/api/wiki/write", {"path": "01_targets/MUC1.md", "title": "MUC1", "content": "See [[InitX]]"}, token=tok)

        n0 = json.loads(urllib.request.urlopen(f"{base}/api/wiki/note?path=01_targets/MUC1.md", timeout=5).read().decode())
        assert [lk["dst_target"] for lk in n0["links"]["outgoing"]] == ["InitX"]

        # External edit with changed mtime+size within 60s TTL
        note_fp = _Path(n0["note"]["abs_path"])
        note_fp.write_text("# MUC1\nSee [[TargetB]]\n", encoding="utf-8")
        n1 = json.loads(urllib.request.urlopen(f"{base}/api/wiki/note?path=01_targets/MUC1.md", timeout=5).read().decode())
        assert "[[TargetB]]" in n1["note"]["content"]
        assert [lk["dst_target"] for lk in n1["links"]["outgoing"]] == ["TargetB"]

        # External edit preserving EXACT (mtime_ns, size) within 60s TTL
        st_before = note_fp.stat()
        note_fp.write_text("# MUC1\nSee [[TargetC]]\n", encoding="utf-8")
        assert note_fp.stat().st_size == st_before.st_size
        _os.utime(note_fp, ns=(st_before.st_atime_ns, st_before.st_mtime_ns))
        n2 = json.loads(urllib.request.urlopen(f"{base}/api/wiki/note?path=01_targets/MUC1.md", timeout=5).read().decode())
        assert "[[TargetC]]" in n2["note"]["content"]
        assert [lk["dst_target"] for lk in n2["links"]["outgoing"]] == ["TargetC"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_round32_codex_r31_findings_closed(tmp_path: Path, monkeypatch):
    import os as _os
    from pathlib import Path as _Path
    import yaml as _yaml
    from src import cli as cli_mod
    from src.compute import ssh_cluster as sc_mod
    from src.compute.composite import CompositeComputeBackend
    from src.compute.ssh_provider import SSHClusterProvider
    from src.core import gc as gc_mod
    from src.core.gc import enforce_disk_quota
    from src.core.store import FlywheelStore
    from src.dashboard import read_models as rm_mod
    from src.rsi.online import detect_and_retire_converged_arms
    from src.worker.runner import FlywheelRunner

    seq_a = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGVYGMDVWGQGTTVTVSS"

    # 1. R31 #3: reconcile_on_startup retirement emits rsi_events atomically AND refinement checkpoint rolls back on event fail
    st32 = FlywheelStore(tmp_path / "r32.sqlite")
    st32.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s32", shared_dir=str(tmp_path / "sh32"))
    st32.create_arm("arm-boot32", target_id="MUC1", epitope_id="ep32", engine_mode="BREADTH_DE_NOVO", recipe={"generation_halted": True})
    st32.enqueue_job("job-done32", arm_id="arm-boot32", target_id="MUC1", requested_vram_gb=20.0, n_preds_planned=1, payload={"kind": "ESMFOLD2_SCORE"}, status="FAILED")

    class _Noop32:
        def probe_gpus(self, **_kw): return []
        def inspect_job(self, _j): return {"status": "FAILED"}
        def dispatch_job(self, _j, _g): return {"status": "BLOCKED"}
        def collect_and_score(self, _j, _s): return []
        def cleanup_remote(self, _j): pass

    repaired = FlywheelRunner(st32, _Noop32()).reconcile_on_startup()  # type: ignore[arg-type]
    assert repaired["arms_reconciled"] == 1
    assert st32.query_all("SELECT status FROM arms WHERE arm_id='arm-boot32'")[0]["status"] == "CONVERGED"
    ev_boot = st32.query_all("SELECT trigger_metric, after_json FROM rsi_events")
    assert len(ev_boot) == 1 and ev_boot[0]["trigger_metric"] == "startup_reconcile_retired"
    assert json.loads(ev_boot[0]["after_json"])["status"] == "CONVERGED"

    # Refinement checkpoint rollback on record_rsi_event failure -> retry retires cleanly instead of skipping round 2
    st32.create_arm("arm-ref32", target_id="MUC1", epitope_id="ep32", engine_mode="PARTIAL_DIFFUSION", recipe={})
    st32.set_flag("arm_prev_floor:arm-ref32", {"floor": 0.50, "round": 1})
    st32.update_arm("arm-ref32", round_idx=2, best_floor_score=0.501, stagnant_rounds=1)
    with monkeypatch.context() as mp:
        mp.setattr(st32, "record_rsi_event", lambda **_kw: (_ for _ in ()).throw(RuntimeError("injected audit fail")))
        try:
            detect_and_retire_converged_arms(st32)
            raise AssertionError("Expected RuntimeError on record_rsi_event")
        except RuntimeError:
            pass
    assert st32.query_all("SELECT status, stagnant_rounds FROM arms WHERE arm_id='arm-ref32'")[0]["status"] == "ACTIVE"
    assert st32.get_flag("arm_prev_floor:arm-ref32")["round"] == 1
    assert len(st32.query_all("SELECT event_id FROM rsi_events")) == 1

    # Retry succeeds and retires arm-ref32 atomically
    assert detect_and_retire_converged_arms(st32) == ["arm-ref32"]
    assert st32.query_all("SELECT status FROM arms WHERE arm_id='arm-ref32'")[0]["status"] == "CONVERGED"
    assert st32.get_flag("arm_prev_floor:arm-ref32")["round"] == 2
    assert len(st32.query_all("SELECT event_id FROM rsi_events")) == 2

    # 2. R31 #4a: Real Composite + SSHClusterProvider (use_control_master=True) dry_run creates NO ~/.ssh/cluster-gpu-manager dir or cluster_state.json
    ssh_ws = tmp_path / "ssh_ws"
    (ssh_ws / "cfg").mkdir(parents=True)
    ccfg_p = ssh_ws / "cfg/cluster.yaml"
    ecfg_p = ssh_ws / "cfg/executors.yaml"
    ccfg_p.write_text(
        _yaml.safe_dump(
            {
                "cluster_name": "test-ssh",
                "auth": {"use_control_master": True, "probe_timeout_sec": 5},
                "nodes": [{"name": "n32", "host": "h32"}],
                "gpu_selection_policy": {"default_min_free_vram_gb": 16},
            }
        ),
        encoding="utf-8",
    )
    ecfg_p.write_text(_yaml.safe_dump({"environments": {}}), encoding="utf-8")
    ssh_prov = SSHClusterProvider(
        ssh_ws,
        st32,
        cluster_cfg_path=ccfg_p,
        executors_cfg_path=ecfg_p,
        state_dir=ssh_ws / "state_unused",
    )
    comp_ssh = CompositeComputeBackend(ssh_ws, st32, [ssh_prov], state_dir=ssh_ws / "cs32")

    class _FakeSubprocRes:
        returncode = 0
        stdout = (
            "---GPU_CARDS---\n"
            "0, GPU-323232, NVIDIA A100, 100, 24576, 0, 35, 24476\n"
            "---GPU_PROCS---\n"
            "---PROBE_OK---\n"
            "---GPU_PGIDS---\n"
            "---GPU_HEALTH---\n"
        )
        stderr = ""

    recorded_cmds: list[list[str]] = []
    mkdir_calls: list[str] = []
    write_calls: list[str] = []
    orig_mkdir = _Path.mkdir
    orig_write = _Path.write_text

    def _spy_mkdir(self, mode=0o777, parents=False, exist_ok=False):
        mkdir_calls.append(str(self))
        return orig_mkdir(self, mode=mode, parents=parents, exist_ok=exist_ok)

    def _spy_write(self, data, *a, **kw):
        write_calls.append(self.name)
        return orig_write(self, data, *a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(sc_mod.subprocess, "run", lambda cmd, **_kw: (recorded_cmds.append(list(cmd)) or _FakeSubprocRes()))
        mp.setattr(_Path, "mkdir", _spy_mkdir)
        mp.setattr(_Path, "write_text", _spy_write)
        dry_res = FlywheelRunner(st32, comp_ssh).tick(dry_run=True)  # type: ignore[arg-type]

    assert dry_res["dry_run"] is True and dry_res["available_gpus"] == 1
    assert not any("cluster-gpu-manager" in p for p in mkdir_calls)
    assert write_calls == []
    assert recorded_cmds and "ControlMaster=no" in recorded_cmds[0] and "ControlMaster=auto" not in recorded_cmds[0]

    # R31 #4b: CLI worker --dry-run does not invoke reconcile_on_startup()
    cli_ws = tmp_path / "cli_ws"
    st_cli = FlywheelStore(cli_ws / "runs/_flywheel/flywheel.sqlite")
    st_cli.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="c", shared_dir=str(cli_ws))
    st_cli.create_arm("arm-cli32", target_id="MUC1", epitope_id="e", engine_mode="BREADTH_DE_NOVO", recipe={"generation_halted": True})
    reconcile_calls = {"n": 0}
    orig_rec_fn = FlywheelRunner.reconcile_on_startup
    with monkeypatch.context() as mp:
        mp.setattr(FlywheelRunner, "reconcile_on_startup", lambda self: (reconcile_calls.__setitem__("n", reconcile_calls["n"] + 1) or orig_rec_fn(self)))
        cli_mod.main(["--project", str(cli_ws), "worker", "--dry-run"])
    assert reconcile_calls["n"] == 0
    assert st_cli.query_all("SELECT status FROM arms WHERE arm_id='arm-cli32'")[0]["status"] == "ACTIVE"

    # 3. R31 #5a: Wiki backlinks update when B.md removes [[A]] even preserving B.md's exact mtime_ns + size
    fw_w32 = tmp_path / "wiki_w32/runs/_flywheel"
    FlywheelStore(fw_w32 / "flywheel.sqlite").upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="w32", shared_dir=str(tmp_path))
    MemoryStore(fw_w32 / "memory.sqlite")
    ws_w32 = tmp_path / "wiki_w32"
    srv32 = create_dashboard_server(ws_w32, host="127.0.0.1", port=0)
    p32 = srv32.server_address[1]
    th32 = threading.Thread(target=srv32.serve_forever, daemon=True)
    th32.start()
    try:
        base32 = f"http://127.0.0.1:{p32}"
        tok32 = json.loads(urllib.request.urlopen(f"{base32}/api/health", timeout=5).read().decode())["csrf_token"]
        _post_json(f"{base32}/api/wiki/write", {"path": "01_targets/A32.md", "title": "A32", "content": "Target A32"}, token=tok32)
        _post_json(f"{base32}/api/wiki/write", {"path": "01_targets/B32.md", "title": "B32", "content": "See [[A32]]"}, token=tok32)
        na0 = json.loads(urllib.request.urlopen(f"{base32}/api/wiki/note?path=01_targets/A32.md", timeout=5).read().decode())
        assert "01_targets/B32.md" in [b["src_path"] for b in na0["links"]["backlinks"]]

        nb0 = json.loads(urllib.request.urlopen(f"{base32}/api/wiki/note?path=01_targets/B32.md", timeout=5).read().decode())
        b_fp = _Path(nb0["note"]["abs_path"])
        b_st = b_fp.stat()
        old_txt = b_fp.read_text(encoding="utf-8")
        new_txt = old_txt.replace("[[A32]]", "[[Z32]]")
        assert len(new_txt) == len(old_txt)
        b_fp.write_text(new_txt, encoding="utf-8")
        _os.utime(b_fp, ns=(b_st.st_atime_ns, b_st.st_mtime_ns))

        na1 = json.loads(urllib.request.urlopen(f"{base32}/api/wiki/note?path=01_targets/A32.md", timeout=5).read().decode())
        assert "01_targets/B32.md" not in [b["src_path"] for b in na1["links"]["backlinks"]]
    finally:
        srv32.shutdown()
        srv32.server_close()

    # 4. R31 #5b: _PROGRESS_CACHE enforces hard 64-entry LRU cap even within 30s TTL
    with rm_mod._PROGRESS_CACHE_LOCK:
        rm_mod._PROGRESS_CACHE.clear()
    for idx in range(65):
        rm_mod.build_progress_payload(st32, window="24h", target_id=f"T{idx:02d}")
    with rm_mod._PROGRESS_CACHE_LOCK:
        assert len(rm_mod._PROGRESS_CACHE) == rm_mod._PROGRESS_CACHE_MAX_ENTRIES == 64
        assert (str(st32.db_path), "24h", "T00") not in rm_mod._PROGRESS_CACHE
        assert (str(st32.db_path), "24h", "T64") in rm_mod._PROGRESS_CACHE

    # 5. R31 #6: Quota GC never deletes L0_KEEP assets, and clears DB paths before unlinking AUDIT_ONLY files
    gc_root = tmp_path / "gc_ws/runs/_flywheel"
    st_gc = FlywheelStore(gc_root / "flywheel.sqlite")
    st_gc.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="gc", shared_dir=str(tmp_path))
    st_gc.create_arm("arm-gc32", target_id="MUC1", epitope_id="ep", engine_mode="RFD4", recipe={})

    l0_cif = gc_root / "assets/MUC1/c-l0-32/s42.cif"
    aud_cif = gc_root / "assets/MUC1/c-aud-32/s42.cif"
    l0_cif.parent.mkdir(parents=True, exist_ok=True)
    aud_cif.parent.mkdir(parents=True, exist_ok=True)
    l0_cif.write_text("ATOM L0\n", encoding="utf-8")
    aud_cif.write_text("ATOM AUD\n", encoding="utf-8")

    st_gc.record_candidate("c-l0-32", target_id="MUC1", arm_id="arm-gc32", parent_backbone_id="bb", sequence=seq_a, t0_pass=True, retention_tier="L0_KEEP", cif_relpath=str(l0_cif))
    st_gc.record_prediction("p-l0-32", candidate_id="c-l0-32", protocol_digest="pr", seed=42, tier="T2", ipsae_min=0.20)
    st_gc.record_candidate("c-aud-32", target_id="MUC1", arm_id="arm-gc32", parent_backbone_id="bb", sequence=seq_a, t0_pass=False, retention_tier="AUDIT_ONLY", cif_relpath=str(aud_cif))

    unlink_db_states: list[tuple[str, str | None]] = []
    orig_unlink = _Path.unlink

    def _spy_unlink(self, missing_ok=False):
        if str(self) in {str(l0_cif), str(aud_cif)}:
            cid_match = "c-l0-32" if str(self) == str(l0_cif) else "c-aud-32"
            cur_cif = st_gc.query_all("SELECT cif_relpath FROM candidates WHERE candidate_id=?", (cid_match,))[0]["cif_relpath"]
            unlink_db_states.append((cid_match, cur_cif))
        return orig_unlink(self, missing_ok=missing_ok)

    with monkeypatch.context() as mp:
        mp.setattr(gc_mod.Path, "unlink", _spy_unlink)
        enforce_disk_quota(gc_root, st_gc, soft_gb=0.0, hard_gb=20.0, top_k_keep=0, min_ipsae_keep=0.45)

    assert l0_cif.is_file()
    assert st_gc.query_all("SELECT retention_tier, cif_relpath FROM candidates WHERE candidate_id='c-l0-32'")[0]["retention_tier"] == "L0_KEEP"
    assert not aud_cif.exists()
    assert [cid for cid, _ in unlink_db_states] == ["c-aud-32"]
    assert st_gc.query_all("SELECT cif_relpath FROM candidates WHERE candidate_id='c-aud-32'")[0]["cif_relpath"] is None
    assert len(st_gc.query_all("SELECT candidate_id FROM candidates WHERE candidate_id IN ('c-l0-32','c-aud-32')")) == 2


def test_round33_codex_r32_findings_closed(tmp_path: Path, monkeypatch):
    import json
    import pytest
    import sqlite3
    import threading
    import urllib.request
    from pathlib import Path as _Path
    from typing import Any

    from src.compute import ssh_cluster as sc_mod
    from src.compute.hub_client import ComputeHubClient
    from src.compute.hub_provider import ComputeHubProvider
    from src.core import gc as gc_mod
    from src.core.gc import enforce_disk_quota
    from src.core.store import FlywheelStore
    from src.dashboard.server import create_dashboard_server
    from src.mcp_server.tools import ProteinToolRegistry
    from src.memory.store import MemoryStore
    from src.wiki.indexer import WikiIndex

    # 1. R32 #3: MCP _tool_open_or_update_arm records atomic mcp_arm_retired RSI event & rolls back on error
    ws_mcp = tmp_path / "mcp_ws33"
    st_mcp = FlywheelStore(ws_mcp / "runs/_flywheel/flywheel.sqlite")
    MemoryStore(ws_mcp / "runs/_flywheel/memory.sqlite")
    st_mcp.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="m33", shared_dir=str(ws_mcp))
    st_mcp.create_arm("arm-keep33", target_id="MUC1", epitope_id="E1", engine_mode="PARTIAL_DIFFUSION", recipe={})
    st_mcp.create_arm("arm-retire33", target_id="MUC1", epitope_id="E1", engine_mode="PARTIAL_DIFFUSION", recipe={})
    reg = ProteinToolRegistry(ws_mcp)

    orig_rec = st_mcp.record_rsi_event
    with monkeypatch.context() as mp:
        mp.setattr(reg.store, "record_rsi_event", lambda **_kw: (_ for _ in ()).throw(RuntimeError("injected rsi fail")))
        with pytest.raises(RuntimeError, match="injected rsi fail"):
            reg.call_tool("open_or_update_arm", {"arm_id": "arm-retire33", "target_id": "MUC1", "status": "CONVERGED"})
    # Atomicity: arm status rolled back cleanly when RSI event write failed
    assert reg.store.query_all("SELECT status FROM arms WHERE arm_id='arm-retire33'")[0]["status"] == "ACTIVE"
    assert reg.store.query_all("SELECT * FROM rsi_events") == []
    reg.store.record_rsi_event = orig_rec

    res_ret = reg.call_tool("open_or_update_arm", {"arm_id": "arm-retire33", "target_id": "MUC1", "status": "CONVERGED"})
    assert res_ret["ok"] is True
    ev1 = reg.store.query_all("SELECT trigger_metric, after_json FROM rsi_events ORDER BY event_id ASC")
    assert len(ev1) == 1 and ev1[0]["trigger_metric"] == "mcp_arm_retired"
    assert "arm-retire33" in ev1[0]["after_json"]

    # Idempotent update while already CONVERGED must not duplicate RSI event
    res_dup = reg.call_tool("open_or_update_arm", {"arm_id": "arm-retire33", "target_id": "MUC1", "status": "CONVERGED"})
    assert res_dup["ok"] is True
    assert len(reg.store.query_all("SELECT * FROM rsi_events")) == 1

    # Creating a new arm directly with CONVERGED also records an atomic mcp_arm_retired event
    res_new = reg.call_tool("open_or_update_arm", {"arm_id": "arm-created-conv33", "target_id": "MUC1", "status": "CONVERGED"})
    assert res_new["ok"] is True
    ev2 = reg.store.query_all("SELECT trigger_metric, after_json FROM rsi_events ORDER BY event_id ASC")
    assert len(ev2) == 2 and "arm-created-conv33" in ev2[1]["after_json"]

    # 2. R32 #4A: ComputeHubProvider.probe_gpus(persist=False) sends cache_only=True & refresh=False
    recorded_reqs: list[tuple[str, str, dict[str, Any]]] = []
    client = ComputeHubClient(base_url="http://127.0.0.1:8771", token="tok")

    def _fake_req(method: str, path: str, *, params=None, json_body=None, timeout=None):
        _ = (json_body, timeout)
        recorded_reqs.append((method, path, dict(params or {})))
        if path == "/v1/gpus":
            return {"gpus": []}
        if path == "/v1/pools":
            return {"pools": []}
        if path == "/v1/envs":
            return {"environments": []}
        return {}

    monkeypatch.setattr(client, "_req", _fake_req)
    hp = ComputeHubProvider(ws_mcp, reg.store, client=client, refresh_on_probe=True)
    hp.probe_gpus(persist=False)
    gpu_calls_dry = [p for (_m, path, p) in recorded_reqs if path == "/v1/gpus"]
    assert len(gpu_calls_dry) == 1
    assert gpu_calls_dry[0].get("cache_only") is True and gpu_calls_dry[0].get("refresh") is False

    recorded_reqs.clear()
    hp.probe_gpus(persist=True)
    gpu_calls_live = [p for (_m, path, p) in recorded_reqs if path == "/v1/gpus"]
    assert len(gpu_calls_live) == 1
    assert gpu_calls_live[0].get("cache_only") is None and gpu_calls_live[0].get("refresh") is True

    # 3. R32 #4B: ssh_cluster.build_ssh_base_cmd when use_control_master is omitted & allow_control_master=False
    mkdir_seen: list[str] = []
    orig_mkdir = _Path.mkdir
    with monkeypatch.context() as mp:
        mp.setattr(_Path, "mkdir", lambda self, *a, **kw: (mkdir_seen.append(str(self)) or orig_mkdir(self, *a, **kw)))
        cmd_dry = sc_mod.build_ssh_base_cmd("gpu-alias-33", allow_control_master=False)
    assert "ControlMaster=no" in cmd_dry
    assert "ControlPath=none" in cmd_dry
    assert "StrictHostKeyChecking=yes" in cmd_dry
    assert "StrictHostKeyChecking=accept-new" not in cmd_dry
    assert not any("cluster-gpu-manager" in p for p in mkdir_seen)

    # 4. R32 #5: _wiki_sync_cached stores indexed_content_signature so concurrent edit right after idx.sync is caught
    ws_w33 = tmp_path / "wiki_w33"
    fw_w33 = ws_w33 / "runs/_flywheel"
    FlywheelStore(fw_w33 / "flywheel.sqlite").upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="w33", shared_dir=str(ws_w33))
    MemoryStore(fw_w33 / "memory.sqlite")
    srv33 = create_dashboard_server(ws_w33, host="127.0.0.1", port=0)
    p33 = srv33.server_address[1]
    th33 = threading.Thread(target=srv33.serve_forever, daemon=True)
    th33.start()
    try:
        base33 = f"http://127.0.0.1:{p33}"
        tok33 = json.loads(urllib.request.urlopen(f"{base33}/api/health", timeout=5).read().decode())["csrf_token"]
        _post_json(f"{base33}/api/wiki/write", {"path": "01_targets/A33.md", "title": "A33", "content": "Target A33"}, token=tok33)
        _post_json(f"{base33}/api/wiki/write", {"path": "01_targets/B33.md", "title": "B33", "content": "See [[Z33]]\r\n"}, token=tok33)

        orig_sync = WikiIndex.sync
        edit_once = {"done": False}

        def _sync_then_concurrent_edit(self, vdir, force_paths=None):
            res = orig_sync(self, vdir, force_paths=force_paths)
            if not edit_once["done"]:
                edit_once["done"] = True
                fp_b = _Path(vdir) / "01_targets/B33.md"
                raw = fp_b.read_bytes()
                fp_b.write_bytes(raw.replace(b"[[Z33]]", b"[[A33]]"))
            return res

        from src.dashboard import server as ds_mod

        with ds_mod._WIKI_SYNC_LOCK:
            ds_mod._WIKI_SYNC_CACHE.clear()

        with monkeypatch.context() as mp:
            mp.setattr(WikiIndex, "sync", _sync_then_concurrent_edit)
            na_stale = json.loads(urllib.request.urlopen(f"{base33}/api/wiki/note?path=01_targets/A33.md", timeout=5).read().decode())
            assert edit_once["done"] is True
            assert "01_targets/B33.md" not in [b["src_path"] for b in na_stale["links"]["backlinks"]]

        # Next read MUST detect mismatch between disk signature and indexed_content_signature and re-sync
        na_fresh = json.loads(urllib.request.urlopen(f"{base33}/api/wiki/note?path=01_targets/A33.md", timeout=5).read().decode())
        assert "01_targets/B33.md" in [b["src_path"] for b in na_fresh["links"]["backlinks"]]
    finally:
        srv33.shutdown()
        srv33.server_close()

    # 5. R32 #6: gc.enforce_disk_quota protects shared L0_KEEP paths, holds BEGIN IMMEDIATE across unlink, and keeps DB path on PermissionError retry
    gc_root = tmp_path / "gc_ws33/runs/_flywheel"
    st_gc = FlywheelStore(gc_root / "flywheel.sqlite")
    st_gc.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="gc33", shared_dir=str(tmp_path))
    st_gc.create_arm("arm-gc33", target_id="MUC1", epitope_id="E1", engine_mode="RFD4", recipe={})

    shared_cif = gc_root / "assets/MUC1/shared/s42.cif"
    retry_cif = gc_root / "assets/MUC1/retry/s42.cif"
    shared_cif.parent.mkdir(parents=True, exist_ok=True)
    retry_cif.parent.mkdir(parents=True, exist_ok=True)
    shared_cif.write_text("ATOM SHARED\n", encoding="utf-8")
    retry_cif.write_text("ATOM RETRY\n", encoding="utf-8")

    seq_a = "QVQLVESGGGLVQAGGSLRLSCAAS" + "A" * 80
    st_gc.record_candidate("c-l0-shared33", target_id="MUC1", arm_id="arm-gc33", parent_backbone_id="bb", sequence=seq_a, t0_pass=True, retention_tier="L0_KEEP", cif_relpath=str(shared_cif))
    st_gc.record_prediction("p-l0-shared33", candidate_id="c-l0-shared33", protocol_digest="pr", seed=42, tier="T2", ipsae_min=0.50)
    st_gc.record_candidate("c-aud-shared33", target_id="MUC1", arm_id="arm-gc33", parent_backbone_id="bb", sequence=seq_a, t0_pass=False, retention_tier="AUDIT_ONLY", cif_relpath=str(shared_cif))
    st_gc.record_candidate("c-retry33", target_id="MUC1", arm_id="arm-gc33", parent_backbone_id="bb", sequence=seq_a, t0_pass=False, retention_tier="AUDIT_ONLY", cif_relpath=str(retry_cif))

    orig_unlink = _Path.unlink
    lock_blocked = {"yes": False}

    def _fail_first_unlink(self, missing_ok=False):
        if str(self) == str(retry_cif):
            con2 = sqlite3.connect(str(st_gc.db_path), timeout=0.05)
            try:
                with pytest.raises(sqlite3.OperationalError):
                    con2.execute("BEGIN IMMEDIATE")
                lock_blocked["yes"] = True
            finally:
                con2.close()
            raise PermissionError("transient busy")
        return orig_unlink(self, missing_ok=missing_ok)

    with monkeypatch.context() as mp:
        mp.setattr(gc_mod.Path, "unlink", _fail_first_unlink)
        enforce_disk_quota(gc_root, st_gc, soft_gb=0.0, hard_gb=20.0, top_k_keep=0, min_ipsae_keep=0.45)

    assert lock_blocked["yes"] is True
    # Shared file MUST remain intact for L0_KEEP; AUDIT_ONLY reference cleared
    assert shared_cif.is_file()
    assert st_gc.query_all("SELECT cif_relpath FROM candidates WHERE candidate_id='c-l0-shared33'")[0]["cif_relpath"] == str(shared_cif)
    assert st_gc.query_all("SELECT cif_relpath FROM candidates WHERE candidate_id='c-aud-shared33'")[0]["cif_relpath"] is None
    # PermissionError kept DB path intact so retry succeeds on second GC pass
    assert retry_cif.is_file()
    assert st_gc.query_all("SELECT cif_relpath FROM candidates WHERE candidate_id='c-retry33'")[0]["cif_relpath"] == str(retry_cif)

    res_retry = enforce_disk_quota(gc_root, st_gc, soft_gb=0.0, hard_gb=20.0, top_k_keep=0, min_ipsae_keep=0.45)
    assert not retry_cif.exists()
    assert res_retry["freed_bytes"] > 0
    assert st_gc.query_all("SELECT cif_relpath FROM candidates WHERE candidate_id='c-retry33'")[0]["cif_relpath"] is None


def test_round34_codex_r33_findings_closed(tmp_path: Path, monkeypatch):
    import json
    import os
    import subprocess as _sp
    import threading
    import urllib.request
    from pathlib import Path as _Path

    from src.compute import ssh_cluster as sc_mod
    from src.compute.hub_client import ComputeHubClient
    from src.compute.hub_provider import ComputeHubProvider
    from src.core import gc as gc_mod
    from src.core.gc import enforce_disk_quota
    from src.core.store import FlywheelStore
    from src.dashboard.server import create_dashboard_server
    from src.memory.store import MemoryStore
    from src.wiki.indexer import WikiIndex
    from src.worker.engines import ClusterComputeBackend

    # 1. R33 [P1] #6: Shadow file under flywheel root must NEVER cause GC to unlink real L0 asset under project root
    proj34 = tmp_path / "proj34"
    gc_root = proj34 / "runs/_flywheel"
    st_gc = FlywheelStore(gc_root / "flywheel.sqlite")
    st_gc.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="gc34", shared_dir=str(proj34))
    st_gc.create_arm("arm-gc34", target_id="MUC1", epitope_id="E1", engine_mode="RFD4", recipe={})

    real_l0_cif = proj34 / "runs/_flywheel/assets/MUC1/s34.cif"
    shadow_cif = gc_root / "runs/_flywheel/assets/MUC1/s34.cif"
    real_l0_cif.parent.mkdir(parents=True, exist_ok=True)
    shadow_cif.parent.mkdir(parents=True, exist_ok=True)
    real_l0_cif.write_text("ATOM REAL L0\n", encoding="utf-8")
    shadow_cif.write_text("ATOM SHADOW\n", encoding="utf-8")

    seq_a = "QVQLVESGGGLVQAGGSLRLSCAAS" + "A" * 80
    st_gc.record_candidate(
        "c-l0-rel34",
        target_id="MUC1",
        arm_id="arm-gc34",
        parent_backbone_id="bb",
        sequence=seq_a,
        t0_pass=True,
        retention_tier="L0_KEEP",
        cif_relpath="runs/_flywheel/assets/MUC1/s34.cif",
    )
    st_gc.record_prediction("p-l0-rel34", candidate_id="c-l0-rel34", protocol_digest="pr", seed=42, tier="T2", ipsae_min=0.50)
    st_gc.record_candidate(
        "c-aud-abs34",
        target_id="MUC1",
        arm_id="arm-gc34",
        parent_backbone_id="bb",
        sequence=seq_a,
        t0_pass=False,
        retention_tier="AUDIT_ONLY",
        cif_relpath=str(real_l0_cif),
    )

    # 2. R33 [P2] #6: PermissionError on os.lstat (which Path.is_file would swallow) MUST preserve DB retry pointer
    perm_cif = proj34 / "runs/_flywheel/assets/MUC1/perm34.cif"
    perm_cif.write_text("ATOM PERM34\n", encoding="utf-8")
    st_gc.record_candidate(
        "c-perm34",
        target_id="MUC1",
        arm_id="arm-gc34",
        parent_backbone_id="bb",
        sequence=seq_a,
        t0_pass=False,
        retention_tier="AUDIT_ONLY",
        cif_relpath="runs/_flywheel/assets/MUC1/perm34.cif",
    )

    orig_lstat = gc_mod.os.lstat
    perm_cif_norm = _Path(os.path.normpath(str(perm_cif)))
    perm_cif_real = perm_cif.resolve(strict=False)

    def _perm_fail_lstat(path, *a, **kw):
        p_norm = _Path(os.path.normpath(os.path.abspath(os.fspath(path))))
        if p_norm == perm_cif_norm or p_norm == perm_cif_real or str(path).endswith("/perm34.cif"):
            raise PermissionError("eacces on lstat")
        return orig_lstat(path, *a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(gc_mod.os, "lstat", _perm_fail_lstat)
        enforce_disk_quota(gc_root, st_gc, soft_gb=0.0, hard_gb=20.0, top_k_keep=0, min_ipsae_keep=0.45)

    assert real_l0_cif.is_file() and real_l0_cif.read_text(encoding="utf-8") == "ATOM REAL L0\n"
    assert st_gc.query_all("SELECT cif_relpath FROM candidates WHERE candidate_id='c-aud-abs34'")[0]["cif_relpath"] is None
    assert perm_cif.is_file()
    assert st_gc.query_all("SELECT cif_relpath FROM candidates WHERE candidate_id='c-perm34'")[0]["cif_relpath"] == "runs/_flywheel/assets/MUC1/perm34.cif"

    res_retry34 = enforce_disk_quota(gc_root, st_gc, soft_gb=0.0, hard_gb=20.0, top_k_keep=0, min_ipsae_keep=0.45)
    assert not perm_cif.exists()
    assert res_retry34["freed_bytes"] > 0
    assert st_gc.query_all("SELECT cif_relpath FROM candidates WHERE candidate_id='c-perm34'")[0]["cif_relpath"] is None

    # 3. R33 [P2] #4: SSH dry-run options forbid UpdateHostKeys + ClusterMonitor/HubProvider(persist=False) keep in-memory state untouched
    cmd_dry = sc_mod.build_ssh_base_cmd("example.invalid", allow_control_master=False)
    assert "UpdateHostKeys=no" in cmd_dry and "CheckHostIP=no" in cmd_dry
    assert "ControlMaster=no" in cmd_dry and "ControlPath=none" in cmd_dry and "ControlPersist=no" in cmd_dry
    assert "StrictHostKeyChecking=yes" in cmd_dry
    ssh_g = _sp.run(["ssh", "-G", *cmd_dry[1:]], capture_output=True, text=True, check=True)
    ssh_g_lines = set(ssh_g.stdout.splitlines())
    assert "updatehostkeys false" in ssh_g_lines
    assert "controlmaster false" in ssh_g_lines
    assert "stricthostkeychecking true" in ssh_g_lines
    assert "checkhostip no" in ssh_g_lines

    out_mon = tmp_path / "mon34"
    mon = sc_mod.ClusterMonitor({}, output_dir=out_mon, mock=False)
    fake_node_1 = sc_mod.NodeState("n34", "h34", True, gpus=[sc_mod.GPUCardState(0, "RTX4090", 0, 24576, 5, 35, "FREE", uuid="GPU-3400")])
    fake_node_2 = sc_mod.NodeState("n34", "h34", True, gpus=[sc_mod.GPUCardState(0, "RTX4090", 0, 24576, 9, 40, "FREE", uuid="GPU-3400")])
    probe_returns = [fake_node_1]
    with monkeypatch.context() as mp:
        mp.setattr(sc_mod, "probe_cluster", lambda *_a, **_kw: list(probe_returns))
        mon.refresh(persist=True)
        snap_state_json = json.dumps(mon.state, sort_keys=True)
        disk_state_before = (out_mon / "cluster_state.json").read_text(encoding="utf-8")
        assert len(mon.nodes[0].gpus[0].recent_samples) == 1

        probe_returns[:] = [fake_node_2]
        ro_res = mon.refresh(persist=False)
        assert ro_res["nodes"][0]["gpus"][0]["util_pct"] == 9
        assert json.dumps(mon.state, sort_keys=True) == snap_state_json
        assert len(mon.nodes[0].gpus[0].recent_samples) == 1
        assert (out_mon / "cluster_state.json").read_text(encoding="utf-8") == disk_state_before

        ccb = ClusterComputeBackend(proj34, st_gc)
        ccb.available = True
        ccb.monitor = mon
        ccb_gpus = ccb.probe_gpus(persist=False)
        assert len(ccb_gpus) == 1 and ccb_gpus[0]["util_pct"] == 9.0
        assert json.dumps(mon.state, sort_keys=True) == snap_state_json
        assert len(mon.nodes[0].gpus[0].recent_samples) == 1

    # HubProvider(persist=False) also preserves existing _last_nodes & _last_envs_doc
    client34 = ComputeHubClient(base_url="http://127.0.0.1:8771", token="tok")
    monkeypatch.setattr(
        client34,
        "_req",
        lambda _m, p, **_kw: (
            {"gpus": []} if p == "/v1/gpus" else ({"pools": []} if p == "/v1/pools" else {"environments": []})
        ),
    )
    hp34 = ComputeHubProvider(proj34, st_gc, client=client34)
    hp34._last_nodes = [{"name": "preserved-node"}]
    hp34._last_envs_doc = {"environments": [{"env_id": "preserved"}]}
    hp34.probe_gpus(persist=False)
    assert hp34._last_nodes == [{"name": "preserved-node"}]
    assert hp34._last_envs_doc == {"environments": [{"env_id": "preserved"}]}

    # 4. R33 [P2] #5: /api/wiki/note never mixes old body with new links AND WikiIndex.sync honors force_paths
    ws_w34 = tmp_path / "wiki_w34"
    fw_w34 = ws_w34 / "runs/_flywheel"
    FlywheelStore(fw_w34 / "flywheel.sqlite").upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="w34", shared_dir=str(ws_w34))
    MemoryStore(fw_w34 / "memory.sqlite")
    srv34 = create_dashboard_server(ws_w34, host="127.0.0.1", port=0)
    p34 = srv34.server_address[1]
    th34 = threading.Thread(target=srv34.serve_forever, daemon=True)
    th34.start()
    try:
        base34 = f"http://127.0.0.1:{p34}"
        tok34 = json.loads(urllib.request.urlopen(f"{base34}/api/health", timeout=5).read().decode())["csrf_token"]
        _post_json(f"{base34}/api/wiki/write", {"path": "01_targets/Old34.md", "title": "Old34", "content": "Old target"}, token=tok34)
        _post_json(f"{base34}/api/wiki/write", {"path": "01_targets/New34.md", "title": "New34", "content": "New target"}, token=tok34)
        _post_json(f"{base34}/api/wiki/write", {"path": "01_targets/Final34.md", "title": "Final34", "content": "Final target"}, token=tok34)
        w_a = _post_json(f"{base34}/api/wiki/write", {"path": "01_targets/A34.md", "title": "A34", "content": "See [[Old34]]"}, token=tok34)

        idx34 = WikiIndex(ws_w34 / "runs/_flywheel/wiki_index.sqlite")
        # Verify force_paths actually re-indexes an unchanged file (not skipped)
        sync_forced = idx34.sync(_Path(w_a["note"]["abs_path"]).parent.parent, force_paths={"01_targets/A34.md"})
        assert sync_forced["indexed"] >= 1

        # Simulate concurrent edit between entry _wiki_sync_cached (warm on v1) and read_vault_note (reads v2),
        # then another edit to v3 right when force_paths sync runs (old code mixed v2 body with v3 links).
        a_fp = _Path(w_a["note"]["abs_path"])
        import src.dashboard.server as ds_mod34

        orig_sync34 = WikiIndex.sync
        orig_read_note34 = ds_mod34.read_vault_note
        step_state = {"read_n": 0, "bumped": False}

        def _concurrent_read(vdir, rp, *a, **kw):
            step_state["read_n"] += 1
            if step_state["read_n"] == 1:
                a_fp.write_text("# A34\n\nSee [[New34]]\n", encoding="utf-8")
            return orig_read_note34(vdir, rp, *a, **kw)

        def _bump_during_force_sync(self, vdir, force_paths=None):
            if force_paths and "01_targets/A34.md" in force_paths and not step_state["bumped"]:
                step_state["bumped"] = True
                a_fp.write_text("# A34\n\nSee [[Final34]]\n", encoding="utf-8")
            return orig_sync34(self, vdir, force_paths=force_paths)

        with monkeypatch.context() as mp:
            mp.setattr(ds_mod34, "read_vault_note", _concurrent_read)
            mp.setattr(WikiIndex, "sync", _bump_during_force_sync)
            resp = json.loads(urllib.request.urlopen(f"{base34}/api/wiki/note?path=01_targets/A34.md", timeout=5).read().decode())

        assert step_state["bumped"] is True
        # Body and outgoing links MUST match the exact same revision ([[Final34]], NEVER [[New34]] body + [[Final34]] links)
        assert "[[Final34]]" in resp["note"]["content"]
        assert "[[New34]]" not in resp["note"]["content"]
        assert [o["dst_target"] for o in resp["links"]["outgoing"]] == ["Final34"]
    finally:
        srv34.shutdown()
        srv34.server_close()


def test_round35_codex_r34_findings_closed(tmp_path: Path, monkeypatch):
    import json
    import pytest
    import threading
    import urllib.error
    import urllib.request
    from pathlib import Path as _Path

    from src.core.store import FlywheelStore
    from src.dashboard.server import create_dashboard_server
    from src.memory.store import MemoryStore
    from src.wiki.indexer import WikiIndex

    # R34 [P2] #5: /api/wiki/note fails closed (HTTP 409) when continuous writes prevent revision convergence
    ws_w35 = tmp_path / "wiki_w35"
    fw_w35 = ws_w35 / "runs/_flywheel"
    FlywheelStore(fw_w35 / "flywheel.sqlite").upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="w35", shared_dir=str(ws_w35))
    MemoryStore(fw_w35 / "memory.sqlite")
    srv35 = create_dashboard_server(ws_w35, host="127.0.0.1", port=0)
    p35 = srv35.server_address[1]
    th35 = threading.Thread(target=srv35.serve_forever, daemon=True)
    th35.start()
    try:
        base35 = f"http://127.0.0.1:{p35}"
        tok35 = json.loads(urllib.request.urlopen(f"{base35}/api/health", timeout=5).read().decode())["csrf_token"]
        w_self = _post_json(
            f"{base35}/api/wiki/write",
            {"path": "01_targets/A35.md", "title": "A35", "content": "Initial self link [[A35]]"},
            token=tok35,
        )
        a_fp = _Path(w_self["note"]["abs_path"])
        orig_sync35 = WikiIndex.sync
        writer_cnt = {"n": 0}

        def _always_racing_sync(self, vdir, force_paths=None):
            res = orig_sync35(self, vdir, force_paths=force_paths)
            writer_cnt["n"] += 1
            # Continually mutate A35.md right after index commit so indexed sha256 never catches up
            a_fp.write_text(f"# A35\n\nNo self link anymore rev={writer_cnt['n']}\n", encoding="utf-8")
            return res

        a_fp.write_text("# A35\n\nNo self link anymore rev=0\n", encoding="utf-8")
        with monkeypatch.context() as mp:
            mp.setattr(WikiIndex, "sync", _always_racing_sync)
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(f"{base35}/api/wiki/note?path=01_targets/A35.md", timeout=5)
        assert exc_info.value.code == 409
    finally:
        srv35.shutdown()
        srv35.server_close()


def test_round36_codex_r35_findings_closed():
    from src.wiki.indexer import WikiIndex

    # R35 [P3] #5: Unused WikiIndex.get_file_sha256 removed cleanly
    assert not hasattr(WikiIndex, "get_file_sha256")
