"""Unit and HTTP integration tests for the zero-orchestration vNext dashboard API."""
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


def test_dashboard_overview_candidates_memory_and_path_guard(tmp_path: Path):
    fw_root = tmp_path / "runs/_flywheel"
    store = FlywheelStore(fw_root / "flywheel.sqlite")
    mem = MemoryStore(fw_root / "memory.sqlite")
    bootstrap_protein_memory(mem)

    store.upsert_target(
        "EGFR",
        molecule_type="VHH",
        len_min=100,
        len_max=150,
        construct_sha256="x",
        shared_dir=str(tmp_path),
        ctrl_ipsae_min=0.3588,
        calibrated_vram_gb=19.0,
    )
    store.create_arm("EGFR-partial-v8", target_id="EGFR", epitope_id="E1", engine_mode="PARTIAL_DIFFUSION", recipe={"count": 2})

    good_asset = fw_root / "assets/EGFR/EGFR-seed-01/s42.cif"
    good_asset.parent.mkdir(parents=True)
    good_asset.write_text("data_test\n", encoding="utf-8")

    store.record_candidate(
        "EGFR-seed-01",
        target_id="EGFR",
        arm_id="EGFR-partial-v8",
        parent_backbone_id="bb-1",
        cluster_id="EGFR-C01",
        sequence="QVQLVESGGGLVQAGGSLRLSCAAS" + "A" * 80 + "WGQGTLVTVSS",
        t0_pass=True,
        retention_tier="L0_KEEP",
        cif_relpath="runs/_flywheel/assets/EGFR/EGFR-seed-01/s42.cif",
    )
    store.record_prediction(
        "p-42",
        candidate_id="EGFR-seed-01",
        protocol_digest="digest",
        seed=42,
        tier="T2",
        ipsae_min=0.58,
        plddt_binder=88.5,
    )

    ov = build_overview_payload(tmp_path, store, mem)
    assert ov["counts"]["candidates"] == 1
    assert ov["memory"]["active_guards"] == 3
    assert ov["targets"][0]["with_cif"] == 1
    assert "storage_tiers" in ov and ov["storage_tiers"]["hard_gb"] == 20.0

    cands = build_candidates_payload(store, "EGFR", limit=10)
    assert len(cands) == 1 and cands[0]["has_cif"] is True and cands[0]["ipsae_best"] == 0.58

    detail = build_candidate_detail(store, "EGFR-seed-01")
    assert detail is not None and len(detail["predictions"]) == 1

    mem_ov = build_memory_overview(tmp_path, mem)
    assert mem_ov["counts"]["total"] >= 18
    assert mem_ov["counts"]["active_triggers"] >= 4
    assert len(mem_ov["transitions"]) >= 16
    assert len(mem_ov["inhibitions"]) >= 3
    assert len(mem_ov["composes"]) >= 4
    assert "api_key" not in mem_ov["jev"]

    # Asset path resolver strictly confines reads to displayable assets under runs/_flywheel/assets or _shared_targets
    outside = tmp_path / "secret.txt"
    outside.write_text("nope", encoding="utf-8")
    assert _resolve_under_runs(tmp_path, "runs/_flywheel/assets/EGFR/EGFR-seed-01/s42.cif") == good_asset.resolve()
    assert _resolve_under_runs(tmp_path, "runs/_flywheel/flywheel.sqlite") is None
    assert _resolve_under_runs(tmp_path, "secret.txt") is None
    assert _resolve_under_runs(tmp_path, "../secret.txt") is None


def _post_json(url: str, payload: dict, *, token: str | None = None, origin: str | None = None, content_type: str = "application/json") -> dict:
    headers = {"Content-Type": content_type}
    if token is not None:
        headers["X-Studio-Token"] = token
    if origin is not None:
        headers["Origin"] = origin
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    return json.loads(urllib.request.urlopen(req, timeout=5).read().decode())


def test_dashboard_http_routes_and_vendor_assets(tmp_path: Path):
    fw_root = tmp_path / "runs/_flywheel"
    store = FlywheelStore(fw_root / "flywheel.sqlite")
    mem = MemoryStore(fw_root / "memory.sqlite")
    bootstrap_protein_memory(mem)
    store.upsert_target("TFR1", molecule_type="VHH", len_min=100, len_max=150, construct_sha256="x", shared_dir=str(tmp_path))

    srv = create_dashboard_server(tmp_path, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        health = json.loads(urllib.request.urlopen(f"{base}/api/health", timeout=5).read().decode())
        assert health["ok"] is True and health["vnext"] is True
        csrf_tok = health["csrf_token"]
        assert isinstance(csrf_tok, str) and len(csrf_tok) >= 16

        # CSRF & asset allowlist negative checks
        try:
            _post_json(f"{base}/api/evolution/policy", {"policy_patch": {"gen_eval_slot_ratio": 0.45}}, token=None)
            raise AssertionError("POST without X-Studio-Token should be rejected")
        except urllib.error.HTTPError as exc:
            assert exc.code == 403

        try:
            _post_json(
                f"{base}/api/evolution/policy",
                {"policy_patch": {"gen_eval_slot_ratio": 0.45}},
                token=csrf_tok,
                origin="https://evil.example",
            )
            raise AssertionError("Cross-origin POST should be rejected")
        except urllib.error.HTTPError as exc:
            assert exc.code == 403

        try:
            urllib.request.urlopen(f"{base}/api/flywheel/asset?path=runs/_flywheel/flywheel.sqlite", timeout=5)
            raise AssertionError("SQLite download via /asset should be blocked")
        except urllib.error.HTTPError as exc:
            assert exc.code == 404

        rec = json.loads(urllib.request.urlopen(f"{base}/api/memory/recall?q=TFR1+OOM&offline=1", timeout=5).read().decode())
        assert rec["engine"] == "bm25_fallback" and rec["hits"][0]["name"] == "guard_tfr1_oom_offload"

        # Evolution policy & multi-engine registry routes
        pol = json.loads(urllib.request.urlopen(f"{base}/api/evolution/policy", timeout=5).read().decode())
        assert "policy" in pol and len(pol["engines"]) == 6
        pol_upd = _post_json(
            f"{base}/api/evolution/policy",
            {"policy_patch": {"gen_eval_slot_ratio": 0.45}, "rationale": "unit test"},
            token=csrf_tok,
        )
        assert pol_upd["applied"] is True and pol_upd["policy"]["gen_eval_slot_ratio"] == 0.45

        # New Phase 1-3 read-only endpoints: sequences, progress, windowed telemetry, changes, overview stage counts
        ov = json.loads(urllib.request.urlopen(f"{base}/api/flywheel/overview", timeout=5).read().decode())
        assert "active_jobs_by_stage" in ov and ov["workspace_name"] == tmp_path.name
        seqs = json.loads(urllib.request.urlopen(f"{base}/api/flywheel/sequences?target=TFR1&view=all", timeout=5).read().decode())
        assert "counts" in seqs and "sequences" in seqs
        prog = json.loads(urllib.request.urlopen(f"{base}/api/flywheel/progress?window=24h", timeout=5).read().decode())
        assert prog["window"] == "24h" and len(prog["targets"]) == 1
        tel = json.loads(urllib.request.urlopen(f"{base}/api/flywheel/telemetry?window=72h&bucket=auto", timeout=5).read().decode())
        assert tel["window"] == "72h" and "snapshots" in tel
        chg = json.loads(urllib.request.urlopen(f"{base}/api/flywheel/changes?window=24h", timeout=5).read().decode())
        assert "events" in chg

        # /lite escapes dynamic fields via textContent rather than innerHTML
        lite_html = urllib.request.urlopen(f"{base}/lite", timeout=5).read().decode("utf-8")
        assert ".innerHTML" not in lite_html and "textContent" in lite_html

        revs = json.loads(urllib.request.urlopen(f"{base}/api/evolution/reviews?status=all", timeout=5).read().decode())
        assert len(revs["reviews"]) >= 1

        ags = json.loads(urllib.request.urlopen(f"{base}/api/evolution/agendas?status=all", timeout=5).read().decode())
        assert "agendas" in ags

        arch = json.loads(urllib.request.urlopen(f"{base}/api/evolution/archive", timeout=5).read().decode())
        assert "archive" in arch

        dir_st = json.loads(urllib.request.urlopen(f"{base}/api/director/status", timeout=5).read().decode())
        assert "gate" in dir_st and "runs" in dir_st

        # Obsidian Vault + SAG2-Wiki routes
        wrote = _post_json(
            f"{base}/api/wiki/write",
            {
                "path": "01_targets/TFR1.md",
                "title": "TFR1 Target Brief",
                "content": "## Dimers\nTFR1 requires esmc_offload and links to [[Multi_Engine_Selection]].",
                "targets": ["TFR1"],
                "tags": ["tfr1", "oom"],
            },
            token=csrf_tok,
        )
        assert wrote["ok"] is True and wrote["note"]["path"] == "01_targets/TFR1.md"

        tree = json.loads(urllib.request.urlopen(f"{base}/api/wiki/tree", timeout=5).read().decode())
        assert tree["stats"]["files"] >= 1
        note = json.loads(urllib.request.urlopen(f"{base}/api/wiki/note?path=01_targets/TFR1.md", timeout=5).read().decode())
        assert "TFR1" in note["note"]["content"]
        search = json.loads(urllib.request.urlopen(f"{base}/api/wiki/search?q=TFR1+esmc_offload&offline=1", timeout=5).read().decode())
        assert search["engine"] == "bm25_fallback" and len(search["hits"]) >= 1

        css = urllib.request.urlopen(f"{base}/vendor/molstar.css", timeout=5).read()
        assert len(css) > 1000
    finally:
        srv.shutdown()
        srv.server_close()


def test_cluster_snapshot_isolates_partial_hub_failures(tmp_path: Path, monkeypatch):
    from src.compute import hub_client
    from src.dashboard.server import build_cluster_snapshot

    seen_refresh: list[bool] = []

    class _PartialFailClient:
        def __init__(self, **_kw):
            pass

        def health(self):
            return {"ok": True}

        def list_gpus(self, *, provider_id=None, refresh=False, **_kw):
            seen_refresh.append(bool(refresh))
            return [{"provider_id": "rtai", "node": "n1", "gpu_index": 0, "total_vram_gb": 24.0, "status": "FREE"}]

        def list_pools(self):
            raise hub_client.ComputeHubError("pools endpoint timed out")

        def list_envs(self):
            return {"health": [{"env_id": "binder-eval-v1", "status": "READY"}]}

    monkeypatch.setattr(hub_client, "ComputeHubClient", _PartialFailClient)
    snap = build_cluster_snapshot(tmp_path)
    assert snap["hub_reachable"] is True
    assert snap["source"] == "compute_hub"
    assert len(snap["gpus"]) == 1
    assert snap["pools"] == []
    assert snap["ready_envs"] == ["binder-eval-v1"]
    assert snap["hub_error"] and "list_pools" in snap["hub_error"]
    assert snap["stale"] is True
    assert seen_refresh == [False]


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
        cwd="/Volumes/WorkSpace/Academic/projects/protein_design",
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
    mp1 = _subprocess.Popen([_sys.executable, "-c", mig_proc_code, str(xp_mig_path), str(go_flag)], cwd="/Volumes/WorkSpace/Academic/projects/protein_design")
    mp2 = _subprocess.Popen([_sys.executable, "-c", mig_proc_code, str(xp_mig_path), str(go_flag)], cwd="/Volumes/WorkSpace/Academic/projects/protein_design")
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
        cwd="/Volumes/WorkSpace/Academic/projects/protein_design",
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






















