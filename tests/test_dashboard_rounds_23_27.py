"""Dashboard & worker reliability regression tests (Rounds 23-27)."""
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


def test_round23_codex_r22_findings_closed(tmp_path: Path, monkeypatch):
    import errno as _errno
    import os as _os
    from unittest.mock import patch as _patch
    from src.compute.hub_client import ComputeHubError
    from src.compute.hub_provider import ComputeHubProvider
    from src.core.gc import enforce_disk_quota
    from src.core.store import FlywheelStore
    from src.worker import engines as engines_mod
    from src.worker import runner as runner_mod
    from src.worker.runner import FlywheelRunner

    seq_a = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGVYGMDVWGQGTTVTVSS"
    seq_b = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGVYGMDVWGQGTTVTVSA"

    # 1. R22 2a + 2b: Recovery succeeds when accepted Hub job holds sole GPU (BUSY), AND preserves original stage_meta
    db_rec = tmp_path / "r23_recover.sqlite"
    st_a = FlywheelStore(db_rec)
    st_b = FlywheelStore(db_rec)
    st_a.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s23", shared_dir=str(tmp_path / "sh23"))
    st_a.create_arm("arm-rec23", target_id="MUC1", epitope_id="ep23", engine_mode="RFD4", recipe={"max_rounds": 10})
    st_a.enqueue_job(
        "job-rec23-a",
        arm_id="arm-rec23",
        target_id="MUC1",
        requested_vram_gb=20.0,
        n_preds_planned=2,
        payload={"kind": "ESMFOLD2_SCORE"},
        status="QUEUED",
    )
    st_a.enqueue_job(
        "job-rec23-b",
        arm_id="arm-rec23",
        target_id="MUC1",
        requested_vram_gb=20.0,
        n_preds_planned=2,
        payload={"kind": "ESMFOLD2_SCORE"},
        status="QUEUED",
    )

    hub_state23: dict[str, Any] = {"jobs": {}, "submits": 0, "poll_503": False, "gpu_busy": False}
    orig_stage_meta23 = {
        "pred_meta": {
            "pred-A": {"candidate_id": "cand-A", "parent_backbone_id": "cand-A", "sequence": seq_a, "seed": 42, "protocol_digest": "p23", "chains": [{"id": "A", "role": "binder", "sequence": seq_a}]},
            "pred-B": {"candidate_id": "cand-B", "parent_backbone_id": "cand-B", "sequence": seq_b, "seed": 42, "protocol_digest": "p23", "chains": [{"id": "A", "role": "binder", "sequence": seq_b}]},
        }
    }

    class _HubClient23:
        def submit_job(self, *, tenant, project_id, command, env_id=None, requested_vram_gb=0.0, preferred_provider=None, workdir_path=None, workdir_tar_b64=None, auto_cleanup_on_fetch=True, meta=None, idempotency_key=None):
            assert idempotency_key is not None
            hub_state23["submits"] += 1
            det_jid = ComputeHubProvider.deterministic_hub_job_id(tenant, project_id, idempotency_key)
            if det_jid not in hub_state23["jobs"]:
                hub_state23["jobs"][det_jid] = {
                    "job_id": det_jid,
                    "provider_id": "rtai",
                    "node": "n23",
                    "gpu_index": 0,
                    "status": "RUNNING",
                    "remote_workdir": f"/remote/r23/{det_jid}",
                    "meta": dict(meta or {}),
                }
            return dict(hub_state23["jobs"][det_jid])

        def poll_job(self, job_id: str) -> dict[str, Any]:
            if hub_state23["poll_503"]:
                raise ComputeHubError("transient 503", status_code=503)
            if job_id not in hub_state23["jobs"]:
                raise ComputeHubError("not found", status_code=404)
            return dict(hub_state23["jobs"][job_id])

    def _gpu23():
        busy = hub_state23["gpu_busy"]
        return [{
            "provider_id": "compute_hub",
            "hub_provider_id": "rtai",
            "pool_kind": "static",
            "host": "n23",
            "node": "n23",
            "gpu_index": 0,
            "status": "BUSY" if busy else "FREE",
            "existing_reservations": 1 if busy else 0,
            "free_vram_gb": 2.0 if busy else 24.0,
            "total_vram_gb": 24.0,
        }]

    def _make_prov23(st_obj, stage_box):
        pv = ComputeHubProvider(tmp_path / "proj23", st_obj, client=_HubClient23())  # type: ignore[arg-type]
        pv.probe_gpus = _gpu23  # type: ignore[method-assign]
        pv.inspect_job = lambda _j: {"status": "RUNNING", "n_preds_done": 0}  # type: ignore[method-assign]
        pv._helper._stage_esmfold2 = lambda *_a, **_kw: ("echo run", dict(stage_box["val"]))  # type: ignore[method-assign]
        return pv

    stage_box = {"val": orig_stage_meta23}
    pv_a = _make_prov23(st_a, stage_box)
    pv_b = _make_prov23(st_b, stage_box)
    r23_a = FlywheelRunner(st_a, pv_a)  # type: ignore[arg-type]
    r23_b = FlywheelRunner(st_b, pv_b)  # type: ignore[arg-type]

    class _SimCrash23(BaseException):
        pass

    orig_fin23 = st_a.finalize_dispatch_claim_locked
    with monkeypatch.context() as mp:
        mp.setattr(st_a, "finalize_dispatch_claim_locked", lambda *_a, **_kw: (_ for _ in ()).throw(_SimCrash23()))
        mp.setattr(runner_mod, "enforce_disk_quota", lambda *_a, **_kw: {"disk_hold": False})
        try:
            r23_a.tick()
            raise AssertionError("Expected _SimCrash23")
        except _SimCrash23:
            pass
    st_a.finalize_dispatch_claim_locked = orig_fin23  # type: ignore[method-assign]

    # Accepted Hub job holds sole GPU BUSY; Hub was down on startup -> requeued to QUEUED;
    # later Hub comes back with GPU still BUSY and retry staging would only return {B}.
    hub_state23["gpu_busy"] = True
    hub_state23["poll_503"] = True
    r23_b.reconcile_on_startup()
    assert st_b.query_all("SELECT status FROM gpu_jobs WHERE job_id='job-rec23-a'")[0]["status"] == "QUEUED"

    hub_state23["poll_503"] = False
    stage_box["val"] = {"pred_meta": {"pred-B": orig_stage_meta23["pred_meta"]["pred-B"]}}
    with _patch.object(runner_mod, "enforce_disk_quota", return_value={"disk_hold": False}):
        r23_b.tick()

    assert hub_state23["submits"] == 1
    row_rec_a = st_b.query_all("SELECT status, payload_json FROM gpu_jobs WHERE job_id='job-rec23-a'")[0]
    assert row_rec_a["status"] == "RUNNING"
    p_rec_a = json.loads(row_rec_a["payload_json"])
    assert sorted(p_rec_a["stage_meta"]["pred_meta"].keys()) == ["pred-A", "pred-B"]

    # Path 2: Second job crashes and recovers immediately inside reconcile_on_startup() while GPU is BUSY
    hub_state23["gpu_busy"] = False
    st_a.enqueue_job(
        "job-rec23-onlyb",
        arm_id="arm-rec23",
        target_id="MUC1",
        requested_vram_gb=20.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE"},
        status="QUEUED",
    )
    st_a.update_job("job-rec23-a", status="SUCCEEDED")
    st_a.update_job("job-rec23-b", status="SUCCEEDED")
    stage_box["val"] = orig_stage_meta23
    with monkeypatch.context() as mp:
        mp.setattr(st_a, "finalize_dispatch_claim_locked", lambda *_a, **_kw: (_ for _ in ()).throw(_SimCrash23()))
        mp.setattr(runner_mod, "enforce_disk_quota", lambda *_a, **_kw: {"disk_hold": False})
        try:
            r23_a.tick()
            raise AssertionError("Expected _SimCrash23")
        except _SimCrash23:
            pass
    st_a.finalize_dispatch_claim_locked = orig_fin23  # type: ignore[method-assign]
    hub_state23["gpu_busy"] = True
    stage_box["val"] = {"pred_meta": {}}  # empty cache simulation on retry MUST NOT return SUCCEEDED_CACHED
    r23_b.reconcile_on_startup()
    row_onlyb = st_b.query_all("SELECT status, payload_json FROM gpu_jobs WHERE job_id='job-rec23-onlyb'")[0]
    assert row_onlyb["status"] == "RUNNING"
    assert sorted(json.loads(row_onlyb["payload_json"])["stage_meta"]["pred_meta"].keys()) == ["pred-A", "pred-B"]

    # Also check ClusterComputeBackend._score_extracted_esmfold2 reconstructs missing pred_meta from scoring_spec.json
    import numpy as _np
    ext23 = tmp_path / "ext_spec23"
    (ext23 / "output").mkdir(parents=True)
    struct23 = ext23 / "output" / "a.cif"
    pae23 = ext23 / "output" / "a_pae.npz"
    tok23 = ext23 / "output" / "a_tok.json"
    struct23.write_text("data_test\n", encoding="utf-8")
    _np.savez_compressed(pae23, pae=_np.zeros((2, 2), dtype=_np.float32), plddt=_np.full(2, 90.0, dtype=_np.float32))
    tok23.write_text(json.dumps([{"token_index": 0, "chain_id": "A"}, {"token_index": 1, "chain_id": "B"}]), encoding="utf-8")
    (ext23 / "output" / "predictions.json").write_text(
        json.dumps([{"prediction_id": "pred-specA", "structure_path": "output/a.cif", "pae_path": "output/a_pae.npz", "chain_token_map": "output/a_tok.json"}]),
        encoding="utf-8",
    )
    (ext23 / "scoring_spec.json").write_text(
        json.dumps({
            "predictions": [{
                "prediction_id": "pred-specA",
                "candidate_id": "cand-specA",
                "chains": [{"id": "A", "role": "target", "sequence": "AAA"}, {"id": "B", "role": "binder", "sequence": seq_a}],
                "protocol": {"seed": 42, "cache_key": "proto23"},
            }]
        }),
        encoding="utf-8",
    )
    helper23 = engines_mod.ClusterComputeBackend(tmp_path / "proj23", st_b)
    scored_spec = helper23._score_extracted_esmfold2(
        {"job_id": "j-spec", "arm_id": "arm-rec23"},
        ext23,
        {"kind": "ESMFOLD2_SCORE", "stage_meta": {"pred_meta": {}}},
    )
    assert len(scored_spec) == 1 and scored_spec[0]["candidate_id"] == "cand-specA"

    # 2. R22 5a + 5b: Post-1st-replace OSError restores original L0 file, AND partial ENOSPC leaves zero .tmp/dirs
    st_l0 = FlywheelStore(tmp_path / "r23_l0_atomic.sqlite")
    st_l0.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s23", shared_dir=str(tmp_path / "sh_l0"))
    st_l0.create_arm("arm-l0", target_id="MUC1", epitope_id="epl0", engine_mode="RFD4", recipe={"max_rounds": 10})
    st_l0.enqueue_job(
        "job-l0-23",
        arm_id="arm-l0",
        target_id="MUC1",
        requested_vram_gb=20.0,
        n_preds_planned=2,
        payload={"kind": "ESMFOLD2_SCORE"},
        status="RUNNING",
    )

    cif_a23 = tmp_path / "l0_a23.cif"
    cif_b23 = tmp_path / "l0_b23.cif"
    cif_a23.write_text("UPDATED_A23\n", encoding="utf-8")
    cif_b23.write_text("UPDATED_B23\n", encoding="utf-8")

    class _BackendL023:
        def probe_gpus(self): return []
        def inspect_job(self, _j): return {"status": "RUNNING", "n_preds_done": 0}
        def dispatch_job(self, _j, _g): return {"status": "FAILED"}
        def cleanup_remote(self, _j): pass

        def collect_and_score(self, _j, _scratch):
            return [
                {
                    "prediction_id": "pred-l0-a23",
                    "protocol_digest": "proto23",
                    "candidate_id": "cand-l0-a23",
                    "arm_id": "arm-l0",
                    "sequence": seq_a,
                    "structure_path": str(cif_a23),
                    "seed": 42,
                    "ipsae_min": 0.72,
                    "inference_sec": 30.0,
                },
                {
                    "prediction_id": "pred-l0-b23",
                    "protocol_digest": "proto23",
                    "candidate_id": "cand-l0-b23",
                    "arm_id": "arm-l0",
                    "sequence": seq_b,
                    "structure_path": str(cif_b23),
                    "seed": 42,
                    "ipsae_min": 0.70,
                    "inference_sec": 30.0,
                },
            ]

    r_l0 = FlywheelRunner(st_l0, _BackendL023())  # type: ignore[arg-type]
    orig_cif_a = r_l0.assets_root / "MUC1" / "cand-l0-a23" / "s42.cif"
    orig_cif_a.parent.mkdir(parents=True, exist_ok=True)
    orig_cif_a.write_text("ORIG_L0_A23\n", encoding="utf-8")
    job_l0 = st_l0.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-l0-23'")[0]

    # (a) Fail on 2nd os.replace inside assets_root -> restores orig_cif_a, cleans cand-l0-b23, rolls back DB
    real_replace = _os.replace
    rep_cnt = {"n": 0}

    def _fail_second_replace(src, dst):
        if str(dst).startswith(str(r_l0.assets_root)) and not str(Path(dst).name).startswith("."):
            rep_cnt["n"] += 1
            if rep_cnt["n"] == 2:
                raise OSError("injected 2nd replace error")
        return real_replace(src, dst)

    with monkeypatch.context() as mp:
        mp.setattr(runner_mod.os, "replace", _fail_second_replace)
        try:
            r_l0._settle_one(job_l0)
            raise AssertionError("Expected OSError on 2nd os.replace")
        except OSError:
            pass

    assert st_l0.query_all("SELECT status FROM gpu_jobs WHERE job_id='job-l0-23'")[0]["status"] == "RUNNING"
    assert st_l0.query_all("SELECT prediction_id FROM predictions") == []
    assert orig_cif_a.read_text(encoding="utf-8") == "ORIG_L0_A23\n"
    assert not (r_l0.assets_root / "MUC1" / "cand-l0-b23").exists()
    assert list(r_l0.assets_root.rglob("*.tmp*")) == []
    assert list(r_l0.assets_root.rglob("*.bak*")) == []

    # (b) Retry after transient os.replace failure publishes BOTH files cleanly and removes backups
    r_l0._settle_one(job_l0)
    assert st_l0.query_all("SELECT status FROM gpu_jobs WHERE job_id='job-l0-23'")[0]["status"] == "SUCCEEDED"
    assert orig_cif_a.read_text(encoding="utf-8") == "UPDATED_A23\n"
    assert (r_l0.assets_root / "MUC1" / "cand-l0-b23" / "s42.cif").read_text(encoding="utf-8") == "UPDATED_B23\n"
    assert list(r_l0.assets_root.rglob("*.tmp*")) == []
    assert list(r_l0.assets_root.rglob("*.bak*")) == []

    # (c) Partial write ENOSPC inside shutil.copy2 cleans up partial temp file AND new candidate directory
    eno_dir = tmp_path / "eno23"
    eno_dir.mkdir(parents=True, exist_ok=True)
    st_eno = FlywheelStore(eno_dir / "r23_enospc.sqlite")
    st_eno.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s23", shared_dir=str(tmp_path / "sh_e"))
    st_eno.create_arm("arm-eno", target_id="MUC1", epitope_id="epen", engine_mode="RFD4", recipe={"max_rounds": 10})
    st_eno.enqueue_job(
        "job-eno23",
        arm_id="arm-eno",
        target_id="MUC1",
        requested_vram_gb=20.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE"},
        status="RUNNING",
    )
    r_eno = FlywheelRunner(st_eno, _BackendL023())  # type: ignore[arg-type]
    import src.core.gc as gc_mod
    real_copy2 = gc_mod.shutil.copy2

    def _partial_enospc_copy(src, dst):
        if str(dst).startswith(str(r_eno.assets_root)):
            Path(dst).write_bytes(b"partial-bytes")
            raise OSError(_errno.ENOSPC, "No space left on device")
        return real_copy2(src, dst)

    job_eno = st_eno.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-eno23'")[0]
    with monkeypatch.context() as mp:
        mp.setattr(gc_mod.shutil, "copy2", _partial_enospc_copy)
        try:
            r_eno._settle_one(job_eno)
            raise AssertionError("Expected ENOSPC OSError")
        except OSError:
            pass
    assert st_eno.query_all("SELECT prediction_id FROM predictions") == []
    assert list(r_eno.assets_root.rglob("*.tmp*")) == []
    assert not (r_eno.assets_root / "MUC1").exists()


def test_round24_codex_r23_findings_closed(tmp_path: Path, monkeypatch):
    import errno as _errno
    import numpy as _np
    import os as _os
    from src.compute.composite import CompositeComputeBackend
    from src.compute.hub_client import ComputeHubError
    from src.compute.hub_provider import ComputeHubProvider
    from src.core.store import FlywheelStore
    from src.worker import engines as engines_mod
    from src.worker import runner as runner_mod
    from src.worker.runner import FlywheelRunner

    seq_a = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGVYGMDVWGQGTTVTVSS"

    # 1. R23 #1 (2a): Production CompositeComputeBackend forwards recover_pending_dispatch on startup AND tick (including under disk_hold)
    st_comp = FlywheelStore(tmp_path / "r24_comp.sqlite")
    st_comp.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s24", shared_dir=str(tmp_path / "sh24"))
    st_comp.create_arm("arm-c24", target_id="MUC1", epitope_id="ep24", engine_mode="RFD4", recipe={"max_rounds": 10})

    ikey_boot = "job-boot24:r0:111122223333"
    ikey_tick = "job-tick24:r0:444455556666"
    ikey_hold = "job-hold24:r0:777788889999"
    det_boot = ComputeHubProvider.deterministic_hub_job_id("academic", "protein_design", ikey_boot)
    det_tick = ComputeHubProvider.deterministic_hub_job_id("academic", "protein_design", ikey_tick)
    det_hold = ComputeHubProvider.deterministic_hub_job_id("academic", "protein_design", ikey_hold)
    leg_ikey = "job-23:r0:abcdefgh1234"
    leg_jid = ComputeHubProvider.legacy_hub_job_id("academic", "protein_design", leg_ikey)
    assert leg_jid == "chj-id-2100773e26f3ce7f"

    hub_db24: dict[str, dict[str, Any]] = {
        det_boot: {"job_id": det_boot, "tenant": "academic", "project_id": "protein_design", "provider_id": "rtai", "node": "n24", "gpu_index": 0, "status": "RUNNING", "remote_workdir": "/r/boot", "meta": {"idempotency_key": ikey_boot, "flywheel_stage_meta": {"from_hub": "boot"}}},
        det_tick: {"job_id": det_tick, "tenant": "academic", "project_id": "protein_design", "provider_id": "rtai", "node": "n24", "gpu_index": 0, "status": "RUNNING", "remote_workdir": "/r/tick", "meta": {"idempotency_key": ikey_tick, "flywheel_stage_meta": {"from_hub": "tick"}}},
        det_hold: {"job_id": det_hold, "tenant": "academic", "project_id": "protein_design", "provider_id": "rtai", "node": "n24", "gpu_index": 0, "status": "RUNNING", "remote_workdir": "/r/hold", "meta": {"idempotency_key": ikey_hold, "flywheel_stage_meta": {"from_hub": "hold"}}},
        leg_jid: {"job_id": leg_jid, "tenant": "academic", "project_id": "protein_design", "provider_id": "rtai", "node": "n24", "gpu_index": 0, "status": "RUNNING", "remote_workdir": "/r/leg", "meta": {"idempotency_key": leg_ikey, "flywheel_job_id": "job-leg24"}},
    }
    submits24 = {"n": 0}
    gpu_busy24 = {"busy": True}

    class _HubClient24:
        def poll_job(self, jid: str) -> dict[str, Any]:
            if jid not in hub_db24:
                raise ComputeHubError("not found", status_code=404)
            return dict(hub_db24[jid])

        def submit_job(self, **_kw):
            submits24["n"] += 1
            raise AssertionError("Should recover without submitting")

    class _DummySSH:
        provider_id = "ssh_cluster"
        def probe_gpus(self): return []
        def cluster_state_nodes(self): return []
        def dispatch_job(self, _j, _g): return {"status": "FAILED"}
        def inspect_job(self, _j): return {"status": "FAILED"}
        def collect_and_score(self, _j, _s): return []
        def cleanup_remote(self, _j): pass

    hub_prov24 = ComputeHubProvider(tmp_path / "proj24", st_comp, client=_HubClient24())  # type: ignore[arg-type]
    hub_prov24.probe_gpus = lambda: [{  # type: ignore[method-assign]
        "provider_id": "compute_hub",
        "hub_provider_id": "rtai",
        "pool_kind": "static",
        "host": "n24",
        "node": "n24",
        "gpu_index": 0,
        "status": "BUSY" if gpu_busy24["busy"] else "FREE",
        "existing_reservations": 1 if gpu_busy24["busy"] else 0,
        "free_vram_gb": 1.0 if gpu_busy24["busy"] else 24.0,
        "total_vram_gb": 24.0,
    }]
    hub_prov24.cluster_state_nodes = lambda: []  # type: ignore[method-assign]
    hub_prov24.inspect_job = lambda _j: {"status": "RUNNING", "n_preds_done": 0}  # type: ignore[method-assign]

    comp_backend = CompositeComputeBackend(tmp_path / "proj24", st_comp, [_DummySSH(), hub_prov24], state_dir=tmp_path / "cs24")  # type: ignore[list-item]
    assert hasattr(comp_backend, "recover_pending_dispatch")

    st_comp.enqueue_job(
        "job-boot24",
        arm_id="arm-c24",
        target_id="MUC1",
        requested_vram_gb=20.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "pending_dispatch_key": ikey_boot, "_dispatch_claim": "clm-b24"},
        status="DISPATCHING",
    )
    st_comp.enqueue_job(
        "job-tick24",
        arm_id="arm-c24",
        target_id="MUC1",
        requested_vram_gb=20.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "pending_dispatch_key": ikey_tick},
        status="QUEUED",
    )
    r_comp = FlywheelRunner(st_comp, comp_backend)  # type: ignore[arg-type]
    r_comp.reconcile_on_startup()
    rb24 = st_comp.query_all("SELECT status, host, payload_json FROM gpu_jobs WHERE job_id='job-boot24'")[0]
    assert rb24["status"] == "RUNNING" and rb24["host"] == "n24"
    pb24 = json.loads(rb24["payload_json"])
    assert pb24["provider_id"] == "compute_hub" and pb24["hub_job_id"] == det_boot and pb24["stage_meta"] == {"from_hub": "boot"}

    with monkeypatch.context() as mp:
        mp.setattr(runner_mod, "enforce_disk_quota", lambda *_a, **_kw: {"disk_hold": False})
        r_comp.tick()
    rt24 = st_comp.query_all("SELECT status, payload_json FROM gpu_jobs WHERE job_id='job-tick24'")[0]
    assert rt24["status"] == "RUNNING"
    pt24 = json.loads(rt24["payload_json"])
    assert pt24["provider_id"] == "compute_hub" and pt24["hub_job_id"] == det_tick and pt24["stage_meta"] == {"from_hub": "tick"}

    # Even when disk_hold=True (and GPU is FREE), accepted pending job recovers to RUNNING while fresh QUEUED job waits
    gpu_busy24["busy"] = False
    st_comp.enqueue_job(
        "job-hold24",
        arm_id="arm-c24",
        target_id="MUC1",
        requested_vram_gb=20.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "pending_dispatch_key": ikey_hold},
        status="QUEUED",
    )
    st_comp.enqueue_job(
        "job-fresh-wait24",
        arm_id="arm-c24",
        target_id="MUC1",
        requested_vram_gb=20.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE"},
        status="QUEUED",
    )
    with monkeypatch.context() as mp:
        mp.setattr(runner_mod, "enforce_disk_quota", lambda *_a, **_kw: {"disk_hold": True, "free_gb": 1.0, "total_gb": 100.0, "min_free_gb": 20.0})
        r_comp.tick()
    assert st_comp.query_all("SELECT status FROM gpu_jobs WHERE job_id='job-hold24'")[0]["status"] == "RUNNING"
    assert st_comp.query_all("SELECT status FROM gpu_jobs WHERE job_id='job-fresh-wait24'")[0]["status"] == "QUEUED"
    assert submits24["n"] == 0

    # 2. R23 #2 (2c/2d): Legacy Round 22 ID recovery fallback on 404 + cross-project rejection
    rec_leg = hub_prov24.recover_pending_dispatch(
        {"job_id": "job-leg24", "payload_json": json.dumps({"pending_dispatch_key": leg_ikey})}
    )
    assert rec_leg is not None and json.loads(rec_leg["payload_json"])["hub_job_id"] == leg_jid
    hub_db24[leg_jid]["project_id"] = "other_project"
    assert hub_prov24.recover_pending_dispatch(
        {"job_id": "job-leg24", "payload_json": json.dumps({"pending_dispatch_key": leg_ikey})}
    ) is None

    # 3. R23 #3 (2b): scoring_spec.json fallback preserves seed=0 and resolves parent_backbone_id / parent_cid
    st_eng = FlywheelStore(tmp_path / "r24_eng.sqlite")
    st_eng.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s24", shared_dir=str(tmp_path / "sh24"))
    st_eng.create_arm("arm-e24", target_id="MUC1", epitope_id="ep24", engine_mode="RFD4", recipe={"max_rounds": 10})
    st_eng.record_candidate(
        "c24-db",
        target_id="MUC1",
        arm_id="arm-e24",
        parent_backbone_id="bb-db-24",
        parent_cid="pc-db-24",
        sequence=seq_a,
        t0_pass=True,
    )
    ext24 = tmp_path / "ext_spec24"
    (ext24 / "output").mkdir(parents=True)
    (ext24 / "output" / "a.cif").write_text("data_test\n", encoding="utf-8")
    _np.savez_compressed(ext24 / "output" / "a_pae.npz", pae=_np.zeros((2, 2), dtype=_np.float32), plddt=_np.full(2, 90.0, dtype=_np.float32))
    (ext24 / "output" / "a_tok.json").write_text(json.dumps([{"token_index": 0, "chain_id": "A"}, {"token_index": 1, "chain_id": "B"}]), encoding="utf-8")
    (ext24 / "output" / "predictions.json").write_text(
        json.dumps([
            {"prediction_id": "p24-dict", "structure_path": "output/a.cif", "pae_path": "output/a_pae.npz", "chain_token_map": "output/a_tok.json"},
            {"prediction_id": "p24-db", "structure_path": "output/a.cif", "pae_path": "output/a_pae.npz", "chain_token_map": "output/a_tok.json"},
        ]),
        encoding="utf-8",
    )
    (ext24 / "scoring_spec.json").write_text(
        json.dumps({
            "predictions": [
                {"prediction_id": "p24-dict", "candidate_id": "c24-dict", "chains": [{"id": "A", "role": "target", "sequence": "AAA"}, {"id": "B", "role": "binder", "sequence": seq_a}], "protocol": {"seed": 0, "cache_key": "proto0"}},
                {"prediction_id": "p24-db", "candidate_id": "c24-db", "chains": [{"id": "A", "role": "target", "sequence": "AAA"}, {"id": "B", "role": "binder", "sequence": seq_a}], "protocol": {"seed": 0, "cache_key": "proto0"}},
            ]
        }),
        encoding="utf-8",
    )
    helper24 = engines_mod.ClusterComputeBackend(tmp_path / "proj24", st_eng)
    scored24 = helper24._score_extracted_esmfold2(
        {"job_id": "j-e24", "arm_id": "arm-e24"},
        ext24,
        {"kind": "ESMFOLD2_SCORE", "stage_meta": {}, "candidates": [{"candidate_id": "c24-dict", "parent_backbone_id": "bb-dict-24", "parent_cid": "pc-dict-24"}]},
    )
    by_pid24 = {r["prediction_id"]: r for r in scored24}
    assert by_pid24["p24-dict"]["seed"] == 0 and by_pid24["p24-dict"]["parent_backbone_id"] == "bb-dict-24" and by_pid24["p24-dict"]["parent_cid"] == "pc-dict-24"
    assert by_pid24["p24-db"]["seed"] == 0 and by_pid24["p24-db"]["parent_backbone_id"] == "bb-db-24" and by_pid24["p24-db"]["parent_cid"] == "pc-db-24"

    # 4. R23 #5 (5a + 5b): Two existing L0 files failing 2nd os.replace + partial copy2 ENOSPC leave ZERO .bak/.tmp
    l0_dir24 = tmp_path / "l0_24"
    l0_dir24.mkdir(parents=True)
    st_l0_24 = FlywheelStore(l0_dir24 / "l0.sqlite")
    st_l0_24.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s24", shared_dir=str(tmp_path / "sh24"))
    st_l0_24.create_arm("arm-l0-24", target_id="MUC1", epitope_id="epl024", engine_mode="RFD4", recipe={"max_rounds": 10})
    st_l0_24.enqueue_job("job-l0-24", arm_id="arm-l0-24", target_id="MUC1", requested_vram_gb=20.0, n_preds_planned=2, payload={"kind": "ESMFOLD2_SCORE"}, status="RUNNING")
    cif1 = l0_dir24 / "new1.cif"
    cif2 = l0_dir24 / "new2.cif"
    cif1.write_text("NEW_1_24\n", encoding="utf-8")
    cif2.write_text("NEW_2_24\n", encoding="utf-8")

    class _Bk24:
        def probe_gpus(self): return []
        def inspect_job(self, _j): return {"status": "RUNNING", "n_preds_done": 0}
        def dispatch_job(self, _j, _g): return {"status": "FAILED"}
        def cleanup_remote(self, _j): pass
        def collect_and_score(self, _j, _s):
            return [
                {"prediction_id": "pl1", "protocol_digest": "p24", "candidate_id": "cl1", "arm_id": "arm-l0-24", "sequence": seq_a, "structure_path": str(cif1), "seed": 42, "ipsae_min": 0.72, "inference_sec": 30.0},
                {"prediction_id": "pl2", "protocol_digest": "p24", "candidate_id": "cl2", "arm_id": "arm-l0-24", "sequence": seq_a, "structure_path": str(cif2), "seed": 43, "ipsae_min": 0.71, "inference_sec": 30.0},
            ]

    r_l0_24 = FlywheelRunner(st_l0_24, _Bk24())  # type: ignore[arg-type]
    dst1 = r_l0_24.assets_root / "MUC1" / "cl1" / "s42.cif"
    dst2 = r_l0_24.assets_root / "MUC1" / "cl2" / "s43.cif"
    dst1.parent.mkdir(parents=True, exist_ok=True)
    dst2.parent.mkdir(parents=True, exist_ok=True)
    dst1.write_text("ORIG_1_24\n", encoding="utf-8")
    dst2.write_text("ORIG_2_24\n", encoding="utf-8")
    job_l0_24 = st_l0_24.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-l0-24'")[0]

    # (5a) Fail on 2nd public os.replace when BOTH destinations already existed
    real_rep24 = _os.replace
    pub_cnt = {"n": 0}

    def _fail_second_pub(src, dst):
        if str(dst).startswith(str(r_l0_24.assets_root)) and not str(Path(dst).name).startswith("."):
            pub_cnt["n"] += 1
            if pub_cnt["n"] == 2:
                raise OSError("injected 2nd publish replace error")
        return real_rep24(src, dst)

    with monkeypatch.context() as mp:
        mp.setattr(runner_mod.os, "replace", _fail_second_pub)
        try:
            r_l0_24._settle_one(job_l0_24)
            raise AssertionError("Expected OSError on 2nd replace")
        except OSError:
            pass
    assert dst1.read_text(encoding="utf-8") == "ORIG_1_24\n"
    assert dst2.read_text(encoding="utf-8") == "ORIG_2_24\n"
    assert st_l0_24.query_all("SELECT prediction_id FROM predictions") == []
    assert list(r_l0_24.assets_root.rglob("*.bak*")) == []
    assert list(r_l0_24.assets_root.rglob("*.tmp*")) == []

    # (5b) os.link fails + fallback shutil.copy2 writes partial bytes to backup temp before raising ENOSPC
    real_cp24 = runner_mod.shutil.copy2

    def _fail_link24(_src, _dst):
        raise OSError(_errno.EXDEV, "cross-device link")

    def _partial_bak_enospc(src, dst):
        if str(dst).startswith(str(r_l0_24.assets_root)) and ".bak" in str(dst):
            Path(dst).write_bytes(b"partial-bak-24")
            raise OSError(_errno.ENOSPC, "No space left on device")
        return real_cp24(src, dst)

    with monkeypatch.context() as mp:
        mp.setattr(runner_mod.os, "link", _fail_link24)
        mp.setattr(runner_mod.shutil, "copy2", _partial_bak_enospc)
        try:
            r_l0_24._settle_one(job_l0_24)
            raise AssertionError("Expected ENOSPC during backup copy2")
        except OSError:
            pass
    assert dst1.read_text(encoding="utf-8") == "ORIG_1_24\n"
    assert dst2.read_text(encoding="utf-8") == "ORIG_2_24\n"
    assert st_l0_24.query_all("SELECT prediction_id FROM predictions") == []
    assert list(r_l0_24.assets_root.rglob("*.bak*")) == []
    assert list(r_l0_24.assets_root.rglob("*.tmp*")) == []


def test_round25_codex_r24_findings_closed(tmp_path: Path, monkeypatch):
    import os as _os
    from src.compute.composite import CompositeComputeBackend
    from src.compute.hub_client import ComputeHubError
    from src.compute.hub_provider import ComputeHubProvider
    from src.core.store import FlywheelStore
    from src.worker import runner as runner_mod
    from src.worker.runner import FlywheelRunner

    seq_a = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGVYGMDVWGQGTTVTVSS"

    # 1. R24 #1: OOM retry clears stale provider_id AND stale provider_id='ssh_cluster' still recovers from Compute Hub
    st25 = FlywheelStore(tmp_path / "r25.sqlite")
    st25.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s25", shared_dir=str(tmp_path / "sh25"))
    st25.create_arm("arm-25", target_id="MUC1", epitope_id="ep25", engine_mode="RFD4", recipe={"max_rounds": 10})

    ikey_boot = "job-stale-b:r1:111122223333"
    ikey_tick = "job-stale-t:r1:444455556666"
    det_boot = ComputeHubProvider.deterministic_hub_job_id("academic", "protein_design", ikey_boot)
    det_tick = ComputeHubProvider.deterministic_hub_job_id("academic", "protein_design", ikey_tick)
    hub_jobs25 = {
        det_boot: {"job_id": det_boot, "tenant": "academic", "project_id": "protein_design", "provider_id": "rtai", "node": "n25", "gpu_index": 0, "status": "RUNNING", "remote_workdir": "/r/boot25", "meta": {"idempotency_key": ikey_boot, "flywheel_stage_meta": {"from_hub": "b25"}}},
        det_tick: {"job_id": det_tick, "tenant": "academic", "project_id": "protein_design", "provider_id": "rtai", "node": "n25", "gpu_index": 0, "status": "RUNNING", "remote_workdir": "/r/tick25", "meta": {"idempotency_key": ikey_tick, "flywheel_stage_meta": {"from_hub": "t25"}}},
    }
    submits25 = {"n": 0}
    ssh_cleanups25: list[str | None] = []

    class _HubClient25:
        def poll_job(self, jid: str) -> dict[str, Any]:
            if jid not in hub_jobs25:
                raise ComputeHubError("not found", status_code=404)
            return dict(hub_jobs25[jid])

        def submit_job(self, **_kw):
            submits25["n"] += 1
            raise AssertionError("Recovery must not call submit_job")

    class _SSH25:
        provider_id = "ssh_cluster"
        def probe_gpus(self): return []
        def cluster_state_nodes(self): return []
        def dispatch_job(self, _j, _g): return {"status": "BLOCKED", "error": "transient ssh"}
        def inspect_job(self, _j): return {"status": "FAILED", "n_preds_done": 0, "error": "CUDA out of memory"}
        def collect_and_score(self, _j, _s): return []
        def cleanup_remote(self, job_snap):
            p = json.loads(job_snap.get("payload_json") or "{}")
            ssh_cleanups25.append(p.get("provider_id"))

    hub25 = ComputeHubProvider(tmp_path / "proj25", st25, client=_HubClient25())  # type: ignore[arg-type]
    hub25.probe_gpus = lambda: [{  # type: ignore[method-assign]
        "provider_id": "compute_hub",
        "hub_provider_id": "rtai",
        "pool_kind": "static",
        "host": "n25",
        "node": "n25",
        "gpu_index": 0,
        "status": "BUSY",
        "existing_reservations": 1,
        "free_vram_gb": 1.0,
        "total_vram_gb": 24.0,
    }]
    hub25.cluster_state_nodes = lambda: []  # type: ignore[method-assign]
    hub25.inspect_job = lambda _j: {"status": "RUNNING", "n_preds_done": 0}  # type: ignore[method-assign]

    comp25 = CompositeComputeBackend(tmp_path / "proj25", st25, [_SSH25(), hub25], state_dir=tmp_path / "cs25")  # type: ignore[list-item]

    # BLOCKED dispatch does not stamp provider_id onto payload_json
    blk_res = comp25.dispatch_job({"job_id": "j-blk", "payload_json": json.dumps({"kind": "ESMFOLD2_SCORE"})}, {"provider_id": "ssh_cluster"})
    assert blk_res["status"] == "BLOCKED" and "provider_id" not in json.loads(blk_res.get("payload_json") or "{}")

    # Pre-existing stale provider_id='ssh_cluster' + pending_dispatch_key recovers from Compute Hub across startup and tick
    st25.enqueue_job(
        "job-stale-boot",
        arm_id="arm-25",
        target_id="MUC1",
        requested_vram_gb=20.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "provider_id": "ssh_cluster", "pending_dispatch_key": ikey_boot, "_dispatch_claim": "clm25"},
        status="DISPATCHING",
    )
    st25.enqueue_job(
        "job-stale-tick",
        arm_id="arm-25",
        target_id="MUC1",
        requested_vram_gb=20.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "provider_id": "ssh_cluster", "pending_dispatch_key": ikey_tick},
        status="QUEUED",
    )
    r25 = FlywheelRunner(st25, comp25)  # type: ignore[arg-type]
    r25.reconcile_on_startup()
    rb25 = st25.query_all("SELECT status, host, payload_json FROM gpu_jobs WHERE job_id='job-stale-boot'")[0]
    assert rb25["status"] == "RUNNING" and rb25["host"] == "n25"
    assert json.loads(rb25["payload_json"])["provider_id"] == "compute_hub"
    assert json.loads(rb25["payload_json"])["hub_job_id"] == det_boot

    # Enqueue RUNNING SSH job to observe live tick() OOM retry clearing stale provider_id
    st25.enqueue_job(
        "job-oom25",
        arm_id="arm-25",
        target_id="MUC1",
        requested_vram_gb=20.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "provider_id": "ssh_cluster"},
        status="RUNNING",
    )
    st25.update_job("job-oom25", remote_workdir="/remote/ssh_oom25")

    with monkeypatch.context() as mp:
        mp.setattr(runner_mod, "enforce_disk_quota", lambda *_a, **_kw: {"disk_hold": False})
        r25.tick()

    rt25 = st25.query_all("SELECT status, payload_json FROM gpu_jobs WHERE job_id='job-stale-tick'")[0]
    assert rt25["status"] == "RUNNING"
    assert json.loads(rt25["payload_json"])["provider_id"] == "compute_hub"
    assert json.loads(rt25["payload_json"])["hub_job_id"] == det_tick
    assert submits25["n"] == 0

    room25 = st25.query_all("SELECT status, payload_json FROM gpu_jobs WHERE job_id='job-oom25'")[0]
    p_oom25 = json.loads(room25["payload_json"])
    assert room25["status"] == "QUEUED" and p_oom25["retry_count"] == 1 and "provider_id" not in p_oom25
    assert ssh_cleanups25 == ["ssh_cluster"]

    # 2. R24 #5: When restore os.replace(bak1, dst1) fails during rollback, .bak is preserved (original bytes NOT destroyed)
    l0_dir25 = tmp_path / "l0_25"
    l0_dir25.mkdir(parents=True)
    st_l0_25 = FlywheelStore(l0_dir25 / "l0.sqlite")
    st_l0_25.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s25", shared_dir=str(tmp_path / "sh25"))
    st_l0_25.create_arm("arm-l0-25", target_id="MUC1", epitope_id="epl025", engine_mode="RFD4", recipe={"max_rounds": 10})
    st_l0_25.enqueue_job("job-l0-25", arm_id="arm-l0-25", target_id="MUC1", requested_vram_gb=20.0, n_preds_planned=2, payload={"kind": "ESMFOLD2_SCORE"}, status="RUNNING")
    cif1 = l0_dir25 / "new1.cif"
    cif2 = l0_dir25 / "new2.cif"
    cif1.write_text("NEW_1_25\n", encoding="utf-8")
    cif2.write_text("NEW_2_25\n", encoding="utf-8")

    class _Bk25:
        def probe_gpus(self): return []
        def inspect_job(self, _j): return {"status": "RUNNING", "n_preds_done": 0}
        def dispatch_job(self, _j, _g): return {"status": "FAILED"}
        def cleanup_remote(self, _j): pass
        def collect_and_score(self, _j, _s):
            return [
                {"prediction_id": "p25-1", "protocol_digest": "p25", "candidate_id": "c25-1", "arm_id": "arm-l0-25", "sequence": seq_a, "structure_path": str(cif1), "seed": 42, "ipsae_min": 0.72, "inference_sec": 30.0},
                {"prediction_id": "p25-2", "protocol_digest": "p25", "candidate_id": "c25-2", "arm_id": "arm-l0-25", "sequence": seq_a, "structure_path": str(cif2), "seed": 43, "ipsae_min": 0.71, "inference_sec": 30.0},
            ]

    r_l0_25 = FlywheelRunner(st_l0_25, _Bk25())  # type: ignore[arg-type]
    dst1 = r_l0_25.assets_root / "MUC1" / "c25-1" / "s42.cif"
    dst2 = r_l0_25.assets_root / "MUC1" / "c25-2" / "s43.cif"
    dst1.parent.mkdir(parents=True, exist_ok=True)
    dst2.parent.mkdir(parents=True, exist_ok=True)
    dst1.write_text("ORIG_1_25\n", encoding="utf-8")
    dst2.write_text("ORIG_2_25\n", encoding="utf-8")
    job_l0_25 = st_l0_25.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-l0-25'")[0]

    real_rep25 = _os.replace

    def _fail_pub2_and_restore1(src, dst):
        if str(dst) == str(dst2) and str(Path(src).name).endswith(".tmp"):
            raise OSError("injected 2nd publish failure")
        if str(dst) == str(dst1) and str(Path(src).name).endswith(".bak"):
            raise OSError("injected restore failure for dst1")
        return real_rep25(src, dst)

    with monkeypatch.context() as mp:
        mp.setattr(runner_mod.os, "replace", _fail_pub2_and_restore1)
        try:
            r_l0_25._settle_one(job_l0_25)
            raise AssertionError("Expected OSError on 2nd replace")
        except OSError:
            pass

    assert st_l0_25.query_all("SELECT status FROM gpu_jobs WHERE job_id='job-l0-25'")[0]["status"] == "RUNNING"
    assert st_l0_25.query_all("SELECT prediction_id FROM predictions") == []
    assert dst2.read_text(encoding="utf-8") == "ORIG_2_25\n"
    assert list(dst2.parent.glob("*.bak*")) == []
    preserved = list(dst1.parent.glob("*.bak"))
    assert len(preserved) == 1 and preserved[0].read_text(encoding="utf-8") == "ORIG_1_25\n"
    assert list(r_l0_25.assets_root.rglob("*.tmp*")) == []


def test_round26_codex_r25_findings_closed(tmp_path: Path, monkeypatch):
    import os as _os
    from src.compute.composite import CompositeComputeBackend
    from src.compute.hub_client import ComputeHubError
    from src.compute.hub_provider import ComputeHubProvider
    from src.core.store import FlywheelStore
    from src.worker import runner as runner_mod
    from src.worker.runner import FlywheelRunner

    seq_a = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGVYGMDVWGQGTTVTVSS"

    # 1. R25 #1: Transient SSH BLOCKED never stalls subsequent SSH dispatches when Compute Hub is returning HTTP 503
    st26 = FlywheelStore(tmp_path / "r26.sqlite")
    st26.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s26", shared_dir=str(tmp_path / "sh26"))
    st26.create_arm("arm-26", target_id="MUC1", epitope_id="ep26", engine_mode="RFD4", recipe={"max_rounds": 10})

    hub_poll_503 = {"enabled": False, "polls": 0}
    ssh_state26 = {"block": True, "dispatches": 0}

    class _HubClient26:
        def poll_job(self, jid: str) -> dict[str, Any]:
            hub_poll_503["polls"] += 1
            if hub_poll_503["enabled"]:
                raise ComputeHubError("HTTP 503 outage", status_code=503)
            raise ComputeHubError("not found", status_code=404)

    class _SSH26:
        provider_id = "ssh_cluster"
        def probe_gpus(self):
            return [{
                "provider_id": "ssh_cluster",
                "host": "ssh-n26",
                "node": "ssh-n26",
                "gpu_index": 0,
                "status": "FREE",
                "free_vram_gb": 24.0,
                "total_vram_gb": 24.0,
            }]
        def cluster_state_nodes(self): return []
        def dispatch_job(self, job, _gpu):
            ssh_state26["dispatches"] += 1
            if ssh_state26["block"]:
                return {"status": "BLOCKED", "error": "transient ssh lock"}
            return {"status": "RUNNING", "host": "ssh-n26", "gpu_index": 0, "pid": 4321, "remote_workdir": "/r/ssh26"}
        def inspect_job(self, _j): return {"status": "RUNNING", "n_preds_done": 0}
        def collect_and_score(self, _j, _s): return []
        def cleanup_remote(self, _j): pass

    hub26 = ComputeHubProvider(tmp_path / "proj26", st26, client=_HubClient26())  # type: ignore[arg-type]
    hub26.probe_gpus = lambda: []  # type: ignore[method-assign]
    hub26.cluster_state_nodes = lambda: []  # type: ignore[method-assign]

    comp26 = CompositeComputeBackend(tmp_path / "proj26", st26, [_SSH26(), hub26], state_dir=tmp_path / "cs26")  # type: ignore[list-item]
    r26 = FlywheelRunner(st26, comp26)  # type: ignore[arg-type]

    st26.enqueue_job(
        "job-ssh26",
        arm_id="arm-26",
        target_id="MUC1",
        requested_vram_gb=20.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE"},
        status="QUEUED",
    )

    with monkeypatch.context() as mp:
        mp.setattr(runner_mod, "enforce_disk_quota", lambda *_a, **_kw: {"disk_hold": False})
        r26.tick()

    row_after_blk = st26.query_all("SELECT status, payload_json FROM gpu_jobs WHERE job_id='job-ssh26'")[0]
    assert row_after_blk["status"] == "QUEUED"
    assert "pending_dispatch_key" not in json.loads(row_after_blk["payload_json"])

    # Compute Hub goes into 503 outage; SSH recovers and dispatches immediately without waiting on Hub 503
    hub_poll_503["enabled"] = True
    ssh_state26["block"] = False
    with monkeypatch.context() as mp:
        mp.setattr(runner_mod, "enforce_disk_quota", lambda *_a, **_kw: {"disk_hold": False})
        r26.tick()

    row_after_ssh = st26.query_all("SELECT status, host, payload_json FROM gpu_jobs WHERE job_id='job-ssh26'")[0]
    assert row_after_ssh["status"] == "RUNNING" and row_after_ssh["host"] == "ssh-n26"
    assert json.loads(row_after_ssh["payload_json"])["provider_id"] == "ssh_cluster"
    assert ssh_state26["dispatches"] == 2 and hub_poll_503["polls"] == 0

    # Pre-existing Hub pending_dispatch_key is preserved across 404s AND never forks onto SSH
    st26.enqueue_job(
        "job-drop404",
        arm_id="arm-26",
        target_id="MUC1",
        requested_vram_gb=20.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "pending_dispatch_key": "job-drop404:r0:deadbeef1234"},
        status="QUEUED",
    )
    hub_poll_503["enabled"] = False
    ssh_state26["block"] = True
    with monkeypatch.context() as mp:
        mp.setattr(runner_mod, "enforce_disk_quota", lambda *_a, **_kw: {"disk_hold": False})
        r26.tick()
    row_kept = st26.query_all("SELECT status, payload_json FROM gpu_jobs WHERE job_id='job-drop404'")[0]
    assert row_kept["status"] == "QUEUED"
    assert json.loads(row_kept["payload_json"])["pending_dispatch_key"] == "job-drop404:r0:deadbeef1234"
    assert ssh_state26["dispatches"] == 2

    # 2. R25 #2: KeyboardInterrupt right after 1st os.replace restores original L0 file instead of deleting backup
    l0_dir26 = tmp_path / "l0_26"
    l0_dir26.mkdir(parents=True)
    st_l0_26 = FlywheelStore(l0_dir26 / "l0.sqlite")
    st_l0_26.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s26", shared_dir=str(tmp_path / "sh26"))
    st_l0_26.create_arm("arm-l0-26", target_id="MUC1", epitope_id="epl026", engine_mode="RFD4", recipe={"max_rounds": 10})
    st_l0_26.enqueue_job("job-l0-26", arm_id="arm-l0-26", target_id="MUC1", requested_vram_gb=20.0, n_preds_planned=2, payload={"kind": "ESMFOLD2_SCORE"}, status="RUNNING")
    cif1 = l0_dir26 / "new1.cif"
    cif2 = l0_dir26 / "new2.cif"
    cif1.write_text("NEW_1_26\n", encoding="utf-8")
    cif2.write_text("NEW_2_26\n", encoding="utf-8")

    class _Bk26:
        def probe_gpus(self): return []
        def inspect_job(self, _j): return {"status": "RUNNING", "n_preds_done": 0}
        def dispatch_job(self, _j, _g): return {"status": "FAILED"}
        def cleanup_remote(self, _j): pass
        def collect_and_score(self, _j, _s):
            return [
                {"prediction_id": "p26-1", "protocol_digest": "p26", "candidate_id": "c26-1", "arm_id": "arm-l0-26", "sequence": seq_a, "structure_path": str(cif1), "seed": 42, "ipsae_min": 0.72, "inference_sec": 30.0},
                {"prediction_id": "p26-2", "protocol_digest": "p26", "candidate_id": "c26-2", "arm_id": "arm-l0-26", "sequence": seq_a, "structure_path": str(cif2), "seed": 43, "ipsae_min": 0.71, "inference_sec": 30.0},
            ]

    r_l0_26 = FlywheelRunner(st_l0_26, _Bk26())  # type: ignore[arg-type]
    dst1 = r_l0_26.assets_root / "MUC1" / "c26-1" / "s42.cif"
    dst2 = r_l0_26.assets_root / "MUC1" / "c26-2" / "s43.cif"
    dst1.parent.mkdir(parents=True, exist_ok=True)
    dst2.parent.mkdir(parents=True, exist_ok=True)
    dst1.write_text("ORIG_1_26\n", encoding="utf-8")
    dst2.write_text("ORIG_2_26\n", encoding="utf-8")
    job_l0_26 = st_l0_26.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-l0-26'")[0]

    real_rep26 = _os.replace

    def _interrupt_right_after_first_replace(src, dst):
        real_rep26(src, dst)
        if str(dst) == str(dst1) and str(Path(src).name).endswith(".tmp"):
            raise KeyboardInterrupt("simulated interrupt right after 1st os.replace")

    with monkeypatch.context() as mp:
        mp.setattr(runner_mod.os, "replace", _interrupt_right_after_first_replace)
        try:
            r_l0_26._settle_one(job_l0_26)
            raise AssertionError("Expected KeyboardInterrupt after 1st os.replace")
        except KeyboardInterrupt:
            pass

    assert st_l0_26.query_all("SELECT status FROM gpu_jobs WHERE job_id='job-l0-26'")[0]["status"] == "RUNNING"
    assert st_l0_26.query_all("SELECT prediction_id FROM predictions") == []
    assert dst1.read_text(encoding="utf-8") == "ORIG_1_26\n"
    assert dst2.read_text(encoding="utf-8") == "ORIG_2_26\n"
    assert list(r_l0_26.assets_root.rglob("*.bak*")) == []
    assert list(r_l0_26.assets_root.rglob("*.tmp*")) == []


def test_round27_codex_r26_findings_closed(tmp_path: Path, monkeypatch):
    import sqlite3 as _sqlite3
    import threading as _threading
    from src.compute.composite import CompositeComputeBackend
    from src.compute.hub_client import ComputeHubError
    from src.compute.hub_provider import ComputeHubProvider
    from src.core.store import FlywheelStore
    from src.worker import runner as runner_mod
    from src.worker.runner import FlywheelRunner

    seq_a = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGVYGMDVWGQGTTVTVSS"

    # 1. R26 #1: Timed-out Hub POST paused before DB insert + two 404 recovery polls reuses exact same key -> 1 Hub job
    st27 = FlywheelStore(tmp_path / "r27.sqlite")
    st27.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s27", shared_dir=str(tmp_path / "sh27"))
    st27.create_arm("arm-27", target_id="MUC1", epitope_id="ep27", engine_mode="RFD4", recipe={"max_rounds": 10})

    st27.enqueue_job(
        "job-slow-post",
        arm_id="arm-27",
        target_id="MUC1",
        requested_vram_gb=20.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE"},
        status="QUEUED",
    )

    hub_lock27 = _threading.Lock()
    post1_paused = _threading.Event()
    post1_resume = _threading.Event()
    hub_rows27: dict[str, dict[str, Any]] = {}
    submit_keys27: list[str] = []
    poll_cnt27 = {"n": 0}

    class _HubClient27:
        def poll_job(self, jid: str) -> dict[str, Any]:
            poll_cnt27["n"] += 1
            if jid not in hub_rows27:
                raise ComputeHubError("not found", status_code=404)
            return dict(hub_rows27[jid])

        def submit_job(self, *, tenant, project_id, command, env_id=None, requested_vram_gb=0.0, preferred_provider=None, workdir_path=None, workdir_tar_b64=None, auto_cleanup_on_fetch=True, meta=None, idempotency_key=None):
            assert idempotency_key is not None
            submit_keys27.append(idempotency_key)
            det_jid = ComputeHubProvider.deterministic_hub_job_id(tenant, project_id, idempotency_key)
            call_num = len(submit_keys27)
            if call_num == 1:
                post1_paused.set()
                assert post1_resume.wait(timeout=5.0)
            with hub_lock27:
                if det_jid not in hub_rows27:
                    hub_rows27[det_jid] = {
                        "job_id": det_jid,
                        "tenant": tenant,
                        "project_id": project_id,
                        "provider_id": "rtai",
                        "node": "n27",
                        "gpu_index": 0,
                        "status": "RUNNING",
                        "remote_workdir": f"/r/{det_jid}",
                        "meta": dict(meta or {}, idempotency_key=idempotency_key),
                    }
                return dict(hub_rows27[det_jid])

    hub27 = ComputeHubProvider(tmp_path / "proj27", st27, client=_HubClient27())  # type: ignore[arg-type]
    hub27.probe_gpus = lambda: [{  # type: ignore[method-assign]
        "provider_id": "compute_hub",
        "hub_provider_id": "rtai",
        "pool_kind": "static",
        "host": "n27",
        "node": "n27",
        "gpu_index": 0,
        "status": "FREE",
        "free_vram_gb": 24.0,
        "total_vram_gb": 24.0,
    }]
    hub27.cluster_state_nodes = lambda: []  # type: ignore[method-assign]
    hub27._helper._stage_esmfold2 = lambda *_a, **_kw: ("echo run", {"pred_meta": {"p1": {"candidate_id": "c1"}}})  # type: ignore[method-assign]
    comp27 = CompositeComputeBackend(tmp_path / "proj27", st27, [hub27], state_dir=tmp_path / "cs27")  # type: ignore[list-item]
    r27 = FlywheelRunner(st27, comp27)  # type: ignore[arg-type]

    # Simulate client timeout of POST #1 (running in background thread paused before Hub row insert)
    job_raw27 = st27.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-slow-post'")[0]
    claimed1 = st27.claim_queued_job_for_dispatch_row("job-slow-post", create_dispatch_key=True)
    assert claimed1 is not None
    tok1, cj1 = claimed1
    t_post1 = _threading.Thread(target=lambda: comp27.dispatch_job(cj1, hub27.probe_gpus()[0]))
    t_post1.start()
    assert post1_paused.wait(timeout=5.0)
    # Client timed out and released claim -> back to QUEUED with K1 preserved
    st27.release_dispatch_claim("job-slow-post", tok1, error_summary="read timeout")

    # Tick runs while POST #1 is still paused before row insert -> pre-dispatch AND dispatch recovery get two 404s,
    # keep exact K1, resume POST #1 before retry finishes, and end up with a single Hub job!
    orig_submit27 = hub27.client.submit_job

    def _resume_post1_then_submit(**kw):
        post1_resume.set()
        t_post1.join(timeout=5.0)
        return orig_submit27(**kw)

    hub27.client.submit_job = _resume_post1_then_submit  # type: ignore[method-assign]
    with monkeypatch.context() as mp:
        mp.setattr(runner_mod, "enforce_disk_quota", lambda *_a, **_kw: {"disk_hold": False})
        r27.tick()

    assert poll_cnt27["n"] >= 4
    assert len(submit_keys27) == 2 and len(set(submit_keys27)) == 1
    assert len(hub_rows27) == 1
    assert st27.query_all("SELECT status FROM gpu_jobs WHERE job_id='job-slow-post'")[0]["status"] == "RUNNING"

    # 2. R26 #2: Concurrent retry with stale QUEUED snapshot (no pending_dispatch_key in memory) never launches on SSH
    ssh_dispatches27 = {"n": 0}

    class _SSH27:
        provider_id = "ssh_cluster"
        def probe_gpus(self):
            return [{
                "provider_id": "ssh_cluster",
                "host": "ssh-n27",
                "node": "ssh-n27",
                "gpu_index": 0,
                "status": "FREE",
                "free_vram_gb": 24.0,
                "total_vram_gb": 24.0,
            }]
        def cluster_state_nodes(self): return []
        def dispatch_job(self, _j, _g):
            ssh_dispatches27["n"] += 1
            return {"status": "RUNNING", "host": "ssh-n27", "gpu_index": 0, "pid": 999}
        def inspect_job(self, _j): return {"status": "RUNNING", "n_preds_done": 0}
        def collect_and_score(self, _j, _s): return []
        def cleanup_remote(self, _j): pass

    hub27_full = ComputeHubProvider(tmp_path / "proj27_2", st27, client=_HubClient27())  # type: ignore[arg-type]
    hub27_full.probe_gpus = lambda: []  # type: ignore[method-assign]
    hub27_full.cluster_state_nodes = lambda: []  # type: ignore[method-assign]
    comp27_mix = CompositeComputeBackend(tmp_path / "proj27_2", st27, [_SSH27(), hub27_full], state_dir=tmp_path / "cs27_2")  # type: ignore[list-item]
    r27_mix = FlywheelRunner(st27, comp27_mix)  # type: ignore[arg-type]

    ikey_conc = "job-conc27:r0:aabbccddeeff"
    det_conc = ComputeHubProvider.deterministic_hub_job_id("academic", "protein_design", ikey_conc)
    st27.enqueue_job(
        "job-conc27",
        arm_id="arm-27",
        target_id="MUC1",
        requested_vram_gb=20.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE"},
        status="QUEUED",
    )

    # Simulate Worker A taking stale queued snapshot WITHOUT pending_dispatch_key, then Worker B accepting on Hub
    orig_select27 = r27_mix._select_gpu
    injected_race = {"done": False}

    def _inject_concurrent_hub_accept(*args, **kwargs):
        gpu_res = orig_select27(*args, **kwargs)
        if not injected_race["done"]:
            injected_race["done"] = True
            hub_rows27[det_conc] = {
                "job_id": det_conc,
                "tenant": "academic",
                "project_id": "protein_design",
                "provider_id": "rtai",
                "node": "n27",
                "gpu_index": 0,
                "status": "RUNNING",
                "remote_workdir": f"/r/{det_conc}",
                "meta": {"idempotency_key": ikey_conc, "flywheel_stage_meta": {"from_hub": "conc"}},
            }
            st27.update_job("job-conc27", payload_json=json.dumps({"kind": "ESMFOLD2_SCORE", "pending_dispatch_key": ikey_conc}))
        return gpu_res

    with monkeypatch.context() as mp:
        mp.setattr(runner_mod, "enforce_disk_quota", lambda *_a, **_kw: {"disk_hold": False})
        mp.setattr(r27_mix, "_select_gpu", _inject_concurrent_hub_accept)
        r27_mix.tick()

    r_conc = st27.query_all("SELECT status, host, payload_json FROM gpu_jobs WHERE job_id='job-conc27'")[0]
    assert r_conc["status"] == "RUNNING" and r_conc["host"] == "n27"
    assert json.loads(r_conc["payload_json"])["provider_id"] == "compute_hub"
    assert json.loads(r_conc["payload_json"])["hub_job_id"] == det_conc
    assert ssh_dispatches27["n"] == 0

    # Also if concurrent key is 404 (in-flight Hub POST), stale snapshot refuses to fork onto SSH
    st27.enqueue_job(
        "job-conc404",
        arm_id="arm-27",
        target_id="MUC1",
        requested_vram_gb=20.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE"},
        status="QUEUED",
    )
    injected_404 = {"done": False}

    def _inject_inflight_hub_key(*args, **kwargs):
        gpu_res = orig_select27(*args, **kwargs)
        if not injected_404["done"] and gpu_res is not None and gpu_res.get("provider_id") == "ssh_cluster":
            injected_404["done"] = True
            st27.update_job("job-conc404", payload_json=json.dumps({"kind": "ESMFOLD2_SCORE", "pending_dispatch_key": "job-conc404:r0:112233445566"}))
        return gpu_res

    with monkeypatch.context() as mp:
        mp.setattr(runner_mod, "enforce_disk_quota", lambda *_a, **_kw: {"disk_hold": False})
        mp.setattr(r27_mix, "_select_gpu", _inject_inflight_hub_key)
        r27_mix.tick()

    r_c404 = st27.query_all("SELECT status, payload_json FROM gpu_jobs WHERE job_id='job-conc404'")[0]
    assert r_c404["status"] == "QUEUED"
    assert json.loads(r_c404["payload_json"])["pending_dispatch_key"] == "job-conc404:r0:112233445566"
    assert ssh_dispatches27["n"] == 0

    # 3. R26 #3: Post-commit KeyboardInterrupt keeps committed L0 files in sync with SQLite; commit rollback still reverts files
    l0_dir27 = tmp_path / "l0_27"
    l0_dir27.mkdir(parents=True)
    st_l0_27 = FlywheelStore(l0_dir27 / "l0.sqlite")
    st_l0_27.upsert_target("MUC1", molecule_type="VHH", len_min=100, len_max=140, construct_sha256="s27", shared_dir=str(tmp_path / "sh27"))
    st_l0_27.create_arm("arm-l0-27", target_id="MUC1", epitope_id="epl027", engine_mode="RFD4", recipe={"max_rounds": 10})
    st_l0_27.enqueue_job("job-l0-27a", arm_id="arm-l0-27", target_id="MUC1", requested_vram_gb=20.0, n_preds_planned=2, payload={"kind": "ESMFOLD2_SCORE"}, status="RUNNING")
    st_l0_27.enqueue_job("job-l0-27b", arm_id="arm-l0-27", target_id="MUC1", requested_vram_gb=20.0, n_preds_planned=2, payload={"kind": "ESMFOLD2_SCORE"}, status="RUNNING")
    cif1 = l0_dir27 / "new1.cif"
    cif2 = l0_dir27 / "new2.cif"
    cif1.write_text("NEW_1_27\n", encoding="utf-8")
    cif2.write_text("NEW_2_27\n", encoding="utf-8")

    class _Bk27:
        def probe_gpus(self): return []
        def inspect_job(self, _j): return {"status": "RUNNING", "n_preds_done": 0}
        def dispatch_job(self, _j, _g): return {"status": "FAILED"}
        def cleanup_remote(self, _j): pass
        def collect_and_score(self, job, _s):
            jid = job["job_id"]
            return [
                {"prediction_id": f"{jid}-p1", "protocol_digest": "p27", "candidate_id": "c27-1", "arm_id": "arm-l0-27", "sequence": seq_a, "structure_path": str(cif1), "seed": 42, "ipsae_min": 0.72, "inference_sec": 30.0},
                {"prediction_id": f"{jid}-p2", "protocol_digest": "p27", "candidate_id": "c27-2", "arm_id": "arm-l0-27", "sequence": seq_a, "structure_path": str(cif2), "seed": 43, "ipsae_min": 0.71, "inference_sec": 30.0},
            ]

    r_l0_27 = FlywheelRunner(st_l0_27, _Bk27())  # type: ignore[arg-type]
    dst1 = r_l0_27.assets_root / "MUC1" / "c27-1" / "s42.cif"
    dst2 = r_l0_27.assets_root / "MUC1" / "c27-2" / "s43.cif"
    dst1.parent.mkdir(parents=True, exist_ok=True)
    dst2.parent.mkdir(parents=True, exist_ok=True)
    dst1.write_text("ORIG_1_27\n", encoding="utf-8")
    dst2.write_text("ORIG_2_27\n", encoding="utf-8")

    # (3a) commit() auto-rollback error (in_transaction becomes False without committing) -> MUST roll back L0 files
    orig_conn_fn = st_l0_27._connect

    class _ConProxy27:
        def __init__(self, inner, mode):
            self._inner = inner
            self._mode = mode
        def __getattr__(self, name):
            return getattr(self._inner, name)
        def commit(self):
            if self._mode == "rollback_err":
                self._inner.rollback()
                raise _sqlite3.OperationalError("simulated SQLITE_FULL rollback")
            self._inner.commit()
            if self._mode == "post_commit_interrupt":
                raise KeyboardInterrupt("simulated interrupt right after commit()")

    job_b = st_l0_27.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-l0-27b'")[0]
    with monkeypatch.context() as mp:
        mp.setattr(st_l0_27, "_connect", lambda: _ConProxy27(orig_conn_fn(), "rollback_err"))
        try:
            r_l0_27._settle_one(job_b)
            raise AssertionError("Expected OperationalError")
        except _sqlite3.OperationalError:
            pass
    assert st_l0_27.query_all("SELECT status FROM gpu_jobs WHERE job_id='job-l0-27b'")[0]["status"] == "RUNNING"
    assert dst1.read_text(encoding="utf-8") == "ORIG_1_27\n"
    assert dst2.read_text(encoding="utf-8") == "ORIG_2_27\n"
    assert list(r_l0_27.assets_root.rglob("*.bak*")) == []
    assert list(r_l0_27.assets_root.rglob("*.tmp*")) == []

    # (3b) KeyboardInterrupt immediately after commit() succeeds -> DB SUCCEEDED AND L0 files kept as NEW_*_27
    job_a = st_l0_27.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-l0-27a'")[0]
    with monkeypatch.context() as mp:
        mp.setattr(st_l0_27, "_connect", lambda: _ConProxy27(orig_conn_fn(), "post_commit_interrupt"))
        try:
            r_l0_27._settle_one(job_a)
            raise AssertionError("Expected KeyboardInterrupt after commit()")
        except KeyboardInterrupt:
            pass
    assert st_l0_27.query_all("SELECT status FROM gpu_jobs WHERE job_id='job-l0-27a'")[0]["status"] == "SUCCEEDED"
    assert dst1.read_text(encoding="utf-8") == "NEW_1_27\n"
    assert dst2.read_text(encoding="utf-8") == "NEW_2_27\n"
    assert list(r_l0_27.assets_root.rglob("*.bak*")) == []
    assert list(r_l0_27.assets_root.rglob("*.tmp*")) == []
