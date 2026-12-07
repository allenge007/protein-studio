"""Unit tests for decoupled pluggable compute providers (SSH, Colab Jupyter, Composite routing)."""
from __future__ import annotations

import ast
import base64
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import tarfile
import threading

import numpy as np

from src.compute import (
    CompositeComputeBackend,
    ComputeHubClient,
    ComputeHubProvider,
    build_compute_backend,
)
from src.worker.runner import FlywheelRunner, RunnerConfig
from src.core.store import FlywheelStore
from tests.test_phase1_refinement import _make_dummy_complex_cif


def test_runner_has_zero_vendor_or_cluster_coupling():
    src = Path("src/worker/runner.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    mods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.append(node.module)
    for m in mods:
        assert "colab" not in m.lower() and "rtai" not in m.lower() and "ssh" not in m.lower(), m

    # Ensure protein_design/src/compute holds zero duplicated Colab control/OAuth modules
    for p in Path("src/compute").glob("*.py"):
        assert p.name not in {"colab_control.py", "colab_bootstrap.py", "colab_worker.py", "colab_provider.py"}
        txt = p.read_text(encoding="utf-8")
        assert "colab.pa.googleapis.com" not in txt
        assert "oauth2.googleapis.com" not in txt


def test_default_fallback_and_composite_capability_routing(tmp_path: Path):
    store = FlywheelStore(tmp_path / "flywheel.sqlite")
    # Without configs/local/compute_providers.yaml or cluster.yaml, builder succeeds with empty providers (fail-soft).
    empty_backend = build_compute_backend(tmp_path, store)
    assert empty_backend.probe_gpus() == []

    # Build a CompositeComputeBackend with 1 mock SSH provider + 1 failing provider + 1 high-VRAM cloud provider
    dispatched: list[tuple[str, str, int]] = []

    class MockProvider:
        def __init__(self, pid: str, gpus: list[dict], nodes: list[dict], *, fail_probe: bool = False):
            self.provider_id = pid
            self._gpus = gpus
            self._nodes = nodes
            self._fail_probe = fail_probe

        def probe_gpus(self):
            if self._fail_probe:
                raise RuntimeError("transient network error")
            return [dict(g) for g in self._gpus]

        def cluster_state_nodes(self):
            return [dict(n) for n in self._nodes]

        def dispatch_job(self, job, gpu):
            dispatched.append((self.provider_id, job["job_id"], int(gpu["gpu_index"])))
            return {"status": "RUNNING", "pid": 123, "remote_workdir": "/tmp/x", "payload_json": job["payload_json"]}

        def inspect_job(self, job):
            return {"status": "SUCCEEDED", "n_preds_done": 1}

        def collect_and_score(self, job, scratch_dir: Path):
            return []

        def cleanup_remote(self, job):
            return None

    ssh_mock = MockProvider(
        "ssh_cluster",
        [
            {
                "provider_id": "ssh_cluster",
                "node": "rtai-node-95",
                "host": "rtai-node-95",
                "gpu_index": 3,
                "gpu_uuid": "GPU-SSH-3",
                "status": "PARTIAL",
                "free_vram_gb": 12.0,
                "util_pct": 0.0,
                "existing_reservations": 0,
                "recent_samples_ok": True,
                "validated_envs": {"env_rfd4", "env_esmfold2_full"},
                "min_vram_gb": 0.0,
                "provider_priority": 10,
            }
        ],
        [{"name": "rtai-node-95", "host": "rtai-node-95", "reachable": True, "gpus": [{"index": 3, "status": "PARTIAL"}]}],
    )
    dead_mock = MockProvider("dead_cloud", [], [], fail_probe=True)
    h100_mock = MockProvider(
        "colab_h100",
        [
            {
                "provider_id": "colab_h100",
                "node": "colab-h100-01",
                "host": "colab-h100-01",
                "gpu_index": 0,
                "gpu_uuid": "GPU-COLAB-0",
                "status": "FREE",
                "free_vram_gb": 79.0,
                "util_pct": 0.0,
                "existing_reservations": 0,
                "recent_samples_ok": True,
                "validated_envs": {"env_esmfold2_full"},
                "min_vram_gb": 16.0,
                "provider_priority": 20,
            }
        ],
        [{"name": "colab-h100-01", "host": "colab-h100-01", "reachable": True, "gpus": [{"index": 0, "status": "FREE"}]}],
    )

    comp = CompositeComputeBackend(tmp_path, store, [ssh_mock, dead_mock, h100_mock], state_dir=tmp_path / "cstate")
    gpus = comp.probe_gpus()
    assert len(gpus) == 2
    saved_cs = json.loads((tmp_path / "cstate/cluster_state.json").read_text(encoding="utf-8"))
    assert [n["host"] for n in saved_cs["nodes"]] == ["rtai-node-95", "colab-h100-01"]

    runner = FlywheelRunner(store, comp, config=RunnerConfig(root_dir=tmp_path / "fw"))
    # Small 5.5G RFD4 job must NOT land on H100 (min_vram_gb=16.0 and env_rfd4 missing) -> picks ssh_cluster
    g_small = runner._select_gpu(gpus, set(), 5.5, required_env="env_rfd4")
    assert g_small is not None and g_small["provider_id"] == "ssh_cluster"
    # Heavy 21.5G TFR1 fold needs >12G -> lands cleanly on colab_h100
    g_heavy = runner._select_gpu(gpus, set(), 21.5, required_env="env_esmfold2_full")
    assert g_heavy is not None and g_heavy["provider_id"] == "colab_h100"

    store.upsert_target("TFR1", molecule_type="VHH", len_min=100, len_max=150, construct_sha256="x", shared_dir=str(tmp_path))
    store.create_arm("arm-tfr1", target_id="TFR1", epitope_id="E1", engine_mode="LOCAL_CDR_EVOLVE", recipe={})
    store.enqueue_job(
        "job-tfr1-heavy",
        arm_id="arm-tfr1",
        target_id="TFR1",
        requested_vram_gb=21.5,
        n_preds_planned=4,
        payload={"kind": "STABILITY_5SEED", "environment": "env_esmfold2_full"},
    )
    job = store.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-tfr1-heavy'")[0]
    disp = comp.dispatch_job(job, g_heavy)
    assert json.loads(disp["payload_json"])["provider_id"] == "colab_h100"
    assert dispatched == [("colab_h100", "job-tfr1-heavy", 0)]


def test_compute_hub_provider_roundtrip_scoring_and_elastic_queue(tmp_path: Path):
    project = tmp_path / "proj"
    shared = project / "runs/_shared_targets/TNFR1"
    shared.mkdir(parents=True)
    (project / "configs/environments").mkdir(parents=True)
    (project / "src/science/scoring").mkdir(parents=True)
    (project / "src/science/scoring/esmfold2_runner.py").write_text("# runner\n", encoding="utf-8")
    (project / "configs/environments/esmfold2_native.yaml").write_text(
        "torch: '2.6.0+cu124'\n"
        "precision: {fold: float32, esmc: bfloat16}\n"
        "kernel_backend: null\n"
        "sources: {esm: {commit: abc}}\n"
        "inference: {num_loops: 20, num_sampling_steps: 200, num_diffusion_samples: 1, chunk_size: 64}\n",
        encoding="utf-8",
    )
    (project / "configs/environments/esmfold2_artifacts.json").write_text(
        json.dumps({"artifacts": [{"path": "biohub--ESMFold2/model.safetensors", "sha256": "deadbeef"}]}),
        encoding="utf-8",
    )
    (shared / "msa.a3m").write_text(">q\n" + "A" * 20 + "\n", encoding="utf-8")
    (shared / "target_input.json").write_text(
        json.dumps({"residue_range": [1, 20], "chains": [{"id": "A", "sequence": "A" * 20, "msa": "msa.a3m"}]}),
        encoding="utf-8",
    )

    store = FlywheelStore(project / "runs/_flywheel/flywheel.sqlite")
    store.upsert_target("TNFR1", molecule_type="VHH", len_min=100, len_max=150, construct_sha256="x", shared_dir=str(shared), calibrated_vram_gb=17.0)
    store.create_arm("arm-1", target_id="TNFR1", epitope_id="E1", engine_mode="LOCAL_CDR_EVOLVE", recipe={})

    bseq, cif_tmp = _make_dummy_complex_cif(tmp_path / "ref.cif", target_len=20, shift_x=3.0)
    hub_state: dict[str, Any] = {
        "submitted": [],
        "jobs": {},
        "acked": [],
        "auth_headers": [],
    }

    class MockHub(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def _auth(self) -> bool:
            hdr = self.headers.get("Authorization") or ""
            hub_state["auth_headers"].append(hdr)
            if hdr != "Bearer test-hub-token":
                self.send_response(401)
                self.end_headers()
                self.wfile.write(b'{"detail":"Unauthorized"}')
                return False
            return True

        def do_GET(self):
            from urllib.parse import parse_qs, urlparse
            u = urlparse(self.path)
            if u.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok":true,"service":"compute-hub","providers":3}')
                return
            if not self._auth():
                return
            if u.path == "/v1/gpus":
                body = {
                    "gpus": [
                        {
                            "provider_id": "local",
                            "provider_kind": "local",
                            "pool_kind": "static",
                            "cost_tier": 0,
                            "node": "localhost",
                            "gpu_index": 0,
                            "gpu_uuid": "local-0",
                            "gpu_name": "Local CPU",
                            "status": "FREE",
                            "free_vram_gb": 0.0,
                            "total_vram_gb": 0.0,
                            "available_vram_gb": 0.0,
                            "util_pct": 0.0,
                            "active_leases": 0,
                            "max_jobs_per_gpu": 2,
                            "disk_hold": False,
                            "eligible": True,
                            "priority": 100,
                        },
                        {
                            "provider_id": "rtai",
                            "provider_kind": "ssh_cluster",
                            "pool_kind": "static",
                            "cost_tier": 0,
                            "node": "rtai-node-94",
                            "gpu_index": 0,
                            "gpu_uuid": "GPU-RTAI-94-0",
                            "gpu_name": "NVIDIA A10",
                            "status": "FREE",
                            "free_vram_gb": 22.0,
                            "total_vram_gb": 24.0,
                            "available_vram_gb": 22.0,
                            "util_pct": 0.0,
                            "active_leases": 0,
                            "max_jobs_per_gpu": 2,
                            "disk_hold": False,
                            "eligible": True,
                            "priority": 10,
                            "driver_version": "570.86.10",
                            "max_cuda": "12.8",
                        },
                        {
                            "provider_id": "rtai",
                            "provider_kind": "ssh_cluster",
                            "pool_kind": "static",
                            "cost_tier": 0,
                            "node": "rtai-node-1",
                            "gpu_index": 4,
                            "gpu_uuid": "GPU-RTAI-1-4",
                            "gpu_name": "RTX 3090",
                            "status": "FREE",
                            "free_vram_gb": 23.5,
                            "total_vram_gb": 24.0,
                            "available_vram_gb": 23.5,
                            "util_pct": 0.0,
                            "active_leases": 0,
                            "max_jobs_per_gpu": 2,
                            "disk_hold": True,
                            "eligible": False,
                            "priority": 10,
                        },
                    ]
                }
            elif u.path == "/v1/pools":
                body = {
                    "pools": [
                        {"provider_id": "rtai", "kind": "ssh_cluster", "pool_kind": "static", "cost_tier": 0, "mode": "auto", "enabled": True},
                        {"provider_id": "colab", "kind": "colab_jupyter", "pool_kind": "elastic", "cost_tier": 1, "mode": "auto", "enabled": True, "oauth_ready": True, "connected": False, "runtime_name": "colab-a100", "min_vram_gb": 12.0},
                    ]
                }
            elif u.path == "/v1/envs":
                body = {
                    "environments": [
                        {
                            "env_id": "protein.esmfold2.v1",
                            "providers": {
                                "rtai": {"python_bin": "/opt/esm/bin/python", "validated_nodes": ["rtai-node-94"], "env_vars": {"weights": "/opt/weights"}},
                                "colab": {"python_bin": "/content/venv/bin/python", "env_vars": {"weights": "/content/weights"}},
                            },
                        },
                        {
                            "env_id": "protein.rfd4.v1",
                            "providers": {
                                "rtai": {"python_bin": "/opt/rfd4/bin/python", "validated_nodes": ["rtai-node-1"]},
                            },
                        },
                    ],
                    "health": [
                        {"provider_id": "rtai", "runtime_key": "rtai-node-1", "env_id": "protein.rfd4.v1", "status": "DEGRADED", "expires_at": None},
                    ],
                }
            elif u.path == "/v1/jobs/ch-job-1":
                body = hub_state["jobs"]["ch-job-1"]
            elif u.path == "/v1/jobs/ch-job-1/logs":
                body = {"job_id": "ch-job-1", "logs": '{"prediction_id":"p1","status":"SUCCEEDED"}\n'}
            elif u.path == "/v1/jobs/ch-job-1/artifacts":
                qs = parse_qs(u.query)
                dest_dir = Path(qs["dest_dir"][0])
                staged_meta = hub_state["stage_meta"]
                pid = next(iter(staged_meta["pred_meta"].keys()))
                toks = [
                    {"token_index": i, "chain_id": "A" if i < 20 else "B", "residue_position": (i + 1) if i < 20 else (i - 19), "residue_name": "ALA"}
                    for i in range(20 + len(bseq))
                ]
                out_dir = dest_dir / "output" / pid
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "structure.cif").write_text(cif_tmp.read_text(encoding="utf-8"), encoding="utf-8")
                np.savez_compressed(
                    out_dir / "confidence.npz",
                    pae=np.full((len(toks), len(toks)), 3.2, dtype=np.float32),
                    plddt=np.full(len(toks), 89.0, dtype=np.float32),
                )
                (out_dir / "chain_token_map.json").write_text(json.dumps(toks), encoding="utf-8")
                (dest_dir / "output/predictions.json").write_text(json.dumps([{
                    "prediction_id": pid,
                    "peak_vram_mb": 15900.0,
                    "inference_sec": 11.2,
                    "structure_path": f"output/{pid}/structure.cif",
                    "pae_path": f"output/{pid}/confidence.npz",
                    "chain_token_map": f"output/{pid}/chain_token_map.json",
                }]), encoding="utf-8")
                (dest_dir / "execution.json").write_text(json.dumps({"adapter": "esmfold2_native"}), encoding="utf-8")
                tar_p = tmp_path / "artifacts.tar.gz"
                with tarfile.open(tar_p, "w:gz") as tf:
                    for p in sorted(dest_dir.rglob("*")):
                        if p.is_file():
                            tf.add(p, arcname=str(p.relative_to(dest_dir)))
                body = {"job_id": "ch-job-1", "tar_path": str(tar_p), "extracted_to": str(dest_dir), "cleanup_acked": True}
            else:
                self.send_response(404)
                self.end_headers()
                return

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode("utf-8"))

        def do_POST(self):
            if not self._auth():
                return
            ln = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(ln).decode("utf-8") if ln else "{}"
            req = json.loads(raw)
            if self.path == "/v1/jobs":
                hub_state["submitted"].append(req)
                job_resp = {
                    "job_id": "ch-job-1",
                    "status": "QUEUED",
                    "provider_id": req.get("preferred_provider"),
                    "remote_workdir": "/home/users/demo/compute-hub/workdirs/academic/protein_design/ch-job-1",
                }
                hub_state["jobs"]["ch-job-1"] = dict(job_resp)
                body = job_resp
            elif self.path == "/v1/jobs/ch-job-1/ack-cleanup":
                hub_state["acked"].append("ch-job-1")
                body = {"job_id": "ch-job-1", "cleanup_acked_at": "2026-12-01T00:00:00Z"}
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode("utf-8"))

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockHub)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        client = ComputeHubClient(f"http://127.0.0.1:{srv.server_address[1]}", token="test-hub-token")
        assert client.is_reachable() is True
        prov = ComputeHubProvider(project, store, client=client, tenant="academic", project_id="protein_design")

        gpus = prov.probe_gpus()
        # Local CPU omitted; rtai-node-94 FREE + rtai-node-1 DISK_HOLD + colab elastic virtual slot
        assert len(gpus) == 3
        g94 = next(g for g in gpus if g["node"] == "rtai-node-94")
        g1 = next(g for g in gpus if g["node"] == "rtai-node-1")
        g_el = next(g for g in gpus if g.get("elastic_queue"))
        assert "env_esmfold2_full" in g94["validated_envs"] and "protein.esmfold2.v1" in g94["validated_envs"]
        assert g1["status"] == "DISK_HOLD" and g1["existing_reservations"] == 1
        assert "env_rfd4" not in g1["validated_envs"]  # DEGRADED health excluded
        assert g_el["provider_priority"] < g94["provider_priority"]

        job = {
            "job_id": "fw-job-1",
            "arm_id": "arm-1",
            "target_id": "TNFR1",
            "requested_vram_gb": 17.0,
            "payload_json": json.dumps({
                "kind": "ESMFOLD2_SCORE",
                "environment": "env_esmfold2_full",
                "candidates": [{"candidate_id": "cand-1", "sequence": bseq}],
                "seeds": [42],
            }),
        }
        disp = prov.dispatch_job(job, g94)
        assert disp["status"] == "RUNNING"
        pl = json.loads(disp["payload_json"])
        hub_state["stage_meta"] = pl["stage_meta"]
        assert pl["hub_job_id"] == "ch-job-1"
        sub = hub_state["submitted"][0]
        assert sub["tenant"] == "academic" and sub["project_id"] == "protein_design"
        assert sub["env_id"] == "protein.esmfold2.v1"
        assert sub["preferred_provider"] == "rtai"
        assert "esmfold2_runner.py scoring_spec.json" in sub["command"]
        assert not (project / "runs/_flywheel/scratch/fw-job-1/stage").exists()

        job_running = {**job, "payload_json": disp["payload_json"]}
        assert prov.inspect_job(job_running)["status"] == "RUNNING"  # QUEUED maps to RUNNING in Flywheel

        hub_state["jobs"]["ch-job-1"]["status"] = "SUCCEEDED"
        ins = prov.inspect_job(job_running)
        assert ins["status"] == "SUCCEEDED" and ins["n_preds_done"] == 1

        recs = prov.collect_and_score(job_running, tmp_path / "collect_scratch")
        assert len(recs) == 1 and recs[0]["candidate_id"] == "cand-1" and recs[0]["ipsae_min"] > 0.0
        prov.cleanup_remote(job_running)
        assert hub_state["acked"] == ["ch-job-1"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_compute_hub_provider_offline_fails_soft(tmp_path: Path):
    store = FlywheelStore(tmp_path / "flywheel.sqlite")
    client = ComputeHubClient("http://127.0.0.1:1", token="unused", timeout=0.5)
    prov = ComputeHubProvider(tmp_path, store, client=client)
    assert client.is_reachable() is False
    assert prov.probe_gpus() == []
    assert prov.cluster_state_nodes() == []


def test_compute_hub_provider_prioritizes_live_warm_elastic_over_static(tmp_path: Path):
    store = FlywheelStore(tmp_path / "flywheel.sqlite")

    class WarmMockHub(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            from urllib.parse import urlparse
            u = urlparse(self.path)
            if u.path == "/v1/gpus":
                body = {
                    "gpus": [
                        {
                            "provider_id": "rtai", "provider_kind": "ssh_cluster", "pool_kind": "static",
                            "cost_tier": 0, "node": "rtai-node-94", "gpu_index": 0, "gpu_uuid": "GPU-94",
                            "gpu_name": "NVIDIA A10", "status": "FREE", "free_vram_gb": 22.0, "total_vram_gb": 24.0,
                            "available_vram_gb": 22.0, "util_pct": 0.0, "active_leases": 0, "max_jobs_per_gpu": 2,
                            "disk_hold": False, "eligible": True, "priority": 10,
                        },
                        {
                            "provider_id": "colab", "provider_kind": "colab_jupyter", "pool_kind": "elastic",
                            "cost_tier": 1, "node": "colab-l4", "gpu_index": 0, "gpu_uuid": "GPU-COLAB",
                            "gpu_name": "L4", "status": "FREE", "free_vram_gb": 22.5, "total_vram_gb": 22.5,
                            "available_vram_gb": 22.5, "util_pct": 0.0, "active_leases": 0, "max_jobs_per_gpu": 1,
                            "disk_hold": False, "eligible": True, "priority": 20,
                        },
                    ]
                }
            elif u.path == "/v1/pools":
                body = {"pools": []}
            elif u.path == "/v1/envs":
                body = {
                    "environments": [
                        {
                            "env_id": "protein.esmfold2.v1",
                            "providers": {
                                "rtai": {"python_bin": "/opt/esm", "validated_nodes": ["rtai-node-94"]},
                                "colab": {"python_bin": "/content/esm"},
                            },
                        },
                        {
                            "env_id": "protein.rfd4.v1",
                            "providers": {"rtai": {"python_bin": "/opt/rfd4", "validated_nodes": ["rtai-node-94"]}},
                        },
                    ],
                    "health": [],
                }
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode("utf-8"))

    srv = ThreadingHTTPServer(("127.0.0.1", 0), WarmMockHub)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        client = ComputeHubClient(f"http://127.0.0.1:{srv.server_address[1]}", token="tok")
        prov = ComputeHubProvider(tmp_path, store, client=client)
        gpus = prov.probe_gpus()
        g94 = next(g for g in gpus if g["hub_provider_id"] == "rtai")
        g_colab = next(g for g in gpus if g["hub_provider_id"] == "colab")
        assert g_colab["provider_priority"] > g94["provider_priority"]
        assert "protein.esmfold2.v1" in g_colab["validated_envs"]
        assert "protein.rfd4.v1" not in g_colab["validated_envs"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_compute_hub_provider_runtime_key_degraded_min_vram_and_soft_elastic_routing(tmp_path: Path):
    store = FlywheelStore(tmp_path / "flywheel.sqlite")
    submitted: list[dict[str, Any]] = []

    class WarmRoutingMockHub(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            from urllib.parse import urlparse
            u = urlparse(self.path)
            if u.path == "/v1/gpus":
                body = {
                    "gpus": [
                        {
                            "provider_id": "rtai", "provider_kind": "ssh_cluster", "pool_kind": "static",
                            "cost_tier": 0, "node": "rtai-node-94", "runtime_key": "rtai-node-94",
                            "gpu_index": 0, "gpu_uuid": "GPU-94", "gpu_name": "NVIDIA A10", "status": "FREE",
                            "free_vram_gb": 22.0, "total_vram_gb": 24.0, "available_vram_gb": 22.0,
                            "util_pct": 0.0, "active_leases": 0, "max_jobs_per_gpu": 2,
                            "disk_hold": False, "eligible": True, "priority": 10,
                        },
                        {
                            "provider_id": "colab", "provider_kind": "colab_jupyter", "pool_kind": "elastic",
                            "cost_tier": 1, "node": "colab-l4", "runtime_key": "projects/p/runtimes/degraded-rt",
                            "gpu_index": 0, "gpu_uuid": "GPU-COLAB", "gpu_name": "L4", "status": "FREE",
                            "free_vram_gb": 22.5, "total_vram_gb": 22.5, "available_vram_gb": 22.5,
                            "util_pct": 0.0, "active_leases": 0, "max_jobs_per_gpu": 1,
                            "disk_hold": False, "eligible": True, "priority": 20,
                        },
                    ]
                }
            elif u.path == "/v1/pools":
                body = {"pools": []}
            elif u.path == "/v1/envs":
                body = {
                    "environments": [
                        {
                            "env_id": "protein.esmfold2.v1",
                            "providers": {
                                "rtai": {"python_bin": "/opt/esm", "validated_nodes": ["rtai-node-94"]},
                                "colab": {"python_bin": "/content/esm"},
                            },
                        },
                        {
                            "env_id": "protein.mpnn.v1",
                            "providers": {"colab": {"python_bin": "/content/mpnn"}, "rtai": {"python_bin": "/opt/mpnn"}},
                        },
                    ],
                    "health": [
                        {
                            "provider_id": "colab",
                            "runtime_key": "projects/p/runtimes/degraded-rt",
                            "env_id": "protein.esmfold2.v1",
                            "status": "DEGRADED",
                            "expires_at": None,
                        }
                    ],
                }
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode("utf-8"))

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(ln).decode("utf-8") if ln else "{}"
            req = json.loads(raw)
            if self.path == "/v1/jobs":
                submitted.append(req)
                body = {"job_id": f"hub-{len(submitted)}", "status": "QUEUED"}
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(body).encode("utf-8"))
                return
            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), WarmRoutingMockHub)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        client = ComputeHubClient(f"http://127.0.0.1:{srv.server_address[1]}", token="tok")
        prov = ComputeHubProvider(tmp_path, store, client=client)
        gpus = prov.probe_gpus()
        g94 = next(g for g in gpus if g["hub_provider_id"] == "rtai")
        g_colab = next(g for g in gpus if g["hub_provider_id"] == "colab")

        # runtime_key-specific DEGRADED removes esmfold2 from colab validated_envs, leaving healthy mpnn
        assert "protein.esmfold2.v1" not in g_colab["validated_envs"]
        assert "protein.mpnn.v1" in g_colab["validated_envs"]
        # Warm elastic GPU enforces min_vram_gb >= 16.0 so 8 GiB jobs stay on static RTAI
        assert g_colab["pool_kind"] == "elastic"
        assert g_colab["min_vram_gb"] == 16.0
        assert g_colab["provider_priority"] == 110

        # Dispatching onto warm elastic GPU uses soft routing (preferred_provider=None)
        prov._helper._stage_esmfold2 = lambda job, payload, stage_dir, env_meta_override=None: ({}, {"pred_meta": [{"design_id": "d1"}]})
        res_el = prov.dispatch_job(
            {
                "job_id": "fly-el",
                "arm_id": "a1",
                "target_id": "t1",
                "requested_vram_gb": 17.5,
                "payload_json": json.dumps({"kind": "ESMFOLD2_SCORE", "environment": "env_esmfold2_full"}),
            },
            g_colab,
        )
        assert res_el["status"] == "RUNNING"
        assert submitted[-1]["preferred_provider"] is None

        # Dispatching onto static RTAI preserves preferred_provider="rtai"
        res_rt = prov.dispatch_job(
            {
                "job_id": "fly-rt",
                "arm_id": "a1",
                "target_id": "t1",
                "requested_vram_gb": 17.5,
                "payload_json": json.dumps({"kind": "ESMFOLD2_SCORE", "environment": "env_esmfold2_full"}),
            },
            g94,
        )
        assert res_rt["status"] == "RUNNING"
        assert submitted[-1]["preferred_provider"] == "rtai"
    finally:
        srv.shutdown()
        srv.server_close()


def test_flywheel_runner_records_actual_hub_assigned_node_and_syncs_queued_placement(tmp_path: Path):
    project = tmp_path / "proj"
    (project / "runs/_shared_targets/T1").mkdir(parents=True)
    store = FlywheelStore(project / "runs/_flywheel/flywheel.sqlite")
    store.upsert_target(
        "T1",
        molecule_type="VHH",
        len_min=100,
        len_max=150,
        construct_sha256="x",
        shared_dir=str(project / "runs/_shared_targets/T1"),
        calibrated_vram_gb=17.5,
    )
    store.create_arm("arm-1", target_id="T1", epitope_id="E1", engine_mode="LOCAL_CDR_EVOLVE", recipe={})

    hub_jobs: dict[str, dict[str, Any]] = {}
    submitted_reqs: list[dict[str, Any]] = []
    dispatched_targets: list[tuple[str, int]] = []
    dispatch_count = 0

    class PlacementMockHub(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            from urllib.parse import urlparse
            u = urlparse(self.path)
            if u.path == "/v1/gpus":
                body = {
                    "gpus": [
                        {
                            "provider_id": "rtai", "provider_kind": "ssh_cluster", "pool_kind": "static",
                            "cost_tier": 0, "node": "rtai-node-94", "runtime_key": "rtai-node-94",
                            "gpu_index": 1, "gpu_uuid": "GPU-94-1", "gpu_name": "NVIDIA A10", "status": "FREE",
                            "free_vram_gb": 22.0, "total_vram_gb": 24.0, "available_vram_gb": 22.0,
                            "util_pct": 0.0, "active_leases": 0, "max_jobs_per_gpu": 2,
                            "disk_hold": False, "eligible": True, "priority": 10,
                        },
                        {
                            "provider_id": "colab", "provider_kind": "colab_jupyter", "pool_kind": "elastic",
                            "cost_tier": 1, "node": "colab-l4", "runtime_key": "projects/p/runtimes/r1",
                            "gpu_index": 0, "gpu_uuid": "GPU-COLAB", "gpu_name": "L4", "status": "FREE",
                            "free_vram_gb": 22.5, "total_vram_gb": 22.5, "available_vram_gb": 22.5,
                            "util_pct": 0.0, "active_leases": 0, "max_jobs_per_gpu": 1,
                            "disk_hold": False, "eligible": True, "priority": 20,
                        },
                    ]
                }
            elif u.path == "/v1/pools":
                body = {"pools": []}
            elif u.path == "/v1/envs":
                body = {
                    "environments": [
                        {
                            "env_id": "protein.esmfold2.v1",
                            "providers": {
                                "rtai": {"python_bin": "/opt/esm", "validated_nodes": ["rtai-node-94"]},
                                "colab": {"python_bin": "/content/esm"},
                            },
                        }
                    ],
                    "health": [],
                }
            elif u.path.startswith("/v1/jobs/") and u.path.endswith("/logs"):
                jid = u.path.split("/")[3]
                body = {"job_id": jid, "logs": ""}
            elif u.path.startswith("/v1/jobs/"):
                jid = u.path.split("/")[3]
                body = hub_jobs[jid]
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode("utf-8"))

        def do_POST(self):
            nonlocal dispatch_count
            ln = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(ln).decode("utf-8") if ln else "{}"
            req = json.loads(raw)
            if self.path == "/v1/jobs":
                submitted_reqs.append(req)
                dispatch_count += 1
                jid = f"hub-{dispatch_count}"
                if dispatch_count == 1:
                    # Hub falls back to rtai-node-94:1 even though Flywheel picked warm colab-l4:0
                    rec = {"job_id": jid, "status": "RUNNING", "provider_id": "rtai", "node": "rtai-node-94", "gpu_index": 1, "remote_workdir": "/r/1"}
                else:
                    # Hub reports partial ENV_PREPARING placement without gpu_index yet (must not become GPU 0)
                    rec = {"job_id": jid, "status": "ENV_PREPARING", "provider_id": "rtai", "node": "rtai-node-94", "gpu_index": None}
                hub_jobs[jid] = dict(rec)
                body = rec
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(body).encode("utf-8"))
                return
            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), PlacementMockHub)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        client = ComputeHubClient(f"http://127.0.0.1:{srv.server_address[1]}", token="tok")
        prov = ComputeHubProvider(project, store, client=client)
        prov._helper._stage_esmfold2 = lambda job, payload, stage_dir, env_meta_override=None: ({}, {"pred_meta": [{"design_id": "d1"}]})
        orig_dispatch = prov.dispatch_job

        def _spy_dispatch(job, gpu):
            dispatched_targets.append((str(gpu["host"]), int(gpu["gpu_index"])))
            return orig_dispatch(job, gpu)

        prov.dispatch_job = _spy_dispatch
        runner = FlywheelRunner(store, backend=prov, config=RunnerConfig(root_dir=project / "runs/_flywheel", max_concurrent=4))

        store.enqueue_job("fly-1", arm_id="arm-1", target_id="T1", requested_vram_gb=17.5, n_preds_planned=1, payload={"kind": "ESMFOLD2_SCORE", "environment": "env_esmfold2_full"})
        runner.tick()
        assert dispatched_targets[0] == ("colab-l4", 0)
        assert submitted_reqs[0]["preferred_provider"] is None
        row1 = store.query_all("SELECT * FROM gpu_jobs WHERE job_id='fly-1'")[0]
        assert row1["status"] == "RUNNING"
        assert row1["host"] == "rtai-node-94" and row1["gpu_index"] == 1

        # Next tick colab-l4:0 is NOT falsely marked occupied by fly-1; partial ENV_PREPARING without gpu_index does not fabricate GPU 0
        store.enqueue_job("fly-2", arm_id="arm-1", target_id="T1", requested_vram_gb=17.5, n_preds_planned=1, payload={"kind": "ESMFOLD2_SCORE", "environment": "env_esmfold2_full"})
        runner.tick()
        assert dispatched_targets[1] == ("colab-l4", 0)
        row2 = store.query_all("SELECT * FROM gpu_jobs WHERE job_id='fly-2'")[0]
        assert row2["status"] == "RUNNING"
        assert row2["host"] is None and row2["gpu_index"] is None

        # Once hub-2 is placed onto colab-l4:0, runner.tick() syncs host/gpu_index
        hub_jobs["hub-2"].update({"status": "RUNNING", "provider_id": "colab", "node": "colab-l4", "gpu_index": 0})
        runner.tick()
        row2_after = store.query_all("SELECT * FROM gpu_jobs WHERE job_id='fly-2'")[0]
        assert row2_after["host"] == "colab-l4" and row2_after["gpu_index"] == 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_offline_elastic_queue_skipped_when_env_missing_or_degraded(tmp_path: Path):
    project = tmp_path / "proj"
    project.mkdir()
    store = FlywheelStore(project / "runs/_flywheel/flywheel.sqlite")
    env_mode = {"state": "degraded"}

    class _RestrictedElasticMockHub(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path.startswith("/v1/gpus"):
                body = {"gpus": []}
            elif self.path == "/v1/pools":
                if env_mode["state"] == "disconnected_stale_rt_provider_degraded":
                    body = {
                        "pools": [
                            {
                                "provider_id": "colab",
                                "kind": "colab_jupyter",
                                "pool_kind": "elastic",
                                "cost_tier": 1,
                                "mode": "auto",
                                "enabled": True,
                                "oauth_ready": True,
                                "connected": False,
                                "runtime_resource": "projects/p/runtimes/stale-rt",
                                "runtime_name": "colab-l4",
                            }
                        ]
                    }
                elif env_mode["state"] == "disconnected_stale_rt_old_degraded":
                    body = {
                        "pools": [
                            {
                                "provider_id": "colab",
                                "kind": "colab_jupyter",
                                "pool_kind": "elastic",
                                "cost_tier": 1,
                                "mode": "auto",
                                "enabled": True,
                                "oauth_ready": True,
                                "connected": False,
                                "runtime_resource": "projects/p/runtimes/stale-rt",
                                "runtime_name": "colab-l4",
                            }
                        ]
                    }
                else:
                    body = {
                        "pools": [
                            {
                                "provider_id": "colab",
                                "kind": "colab_jupyter",
                                "pool_kind": "elastic",
                                "cost_tier": 1,
                                "mode": "auto",
                                "enabled": True,
                                "oauth_ready": True,
                                "connected": False,
                                "runtime_name": "colab-l4",
                            }
                        ]
                    }
            elif self.path == "/v1/envs":
                if env_mode["state"] == "degraded":
                    body = {
                        "environments": [
                            {"env_id": "protein.esmfold2.v1", "providers": {"colab": {"python_bin": "/content/esm"}}}
                        ],
                        "health": [
                            {"provider_id": "colab", "runtime_key": "colab", "env_id": "protein.esmfold2.v1", "status": "DEGRADED", "expires_at": None}
                        ],
                    }
                elif env_mode["state"] == "kind":
                    body = {
                        "environments": [
                            {"env_id": "protein.esmfold2.v1", "providers": {"colab_jupyter": {"pip_packages": ["esm"]}}}
                        ],
                        "health": [],
                    }
                elif env_mode["state"] == "bootstrap":
                    body = {
                        "environments": [
                            {"env_id": "protein.esmfold2.v1", "providers": {}, "colab_bootstrap": {"pip_packages": ["esm"]}}
                        ],
                        "health": [],
                    }
                elif env_mode["state"] == "empty_mapping":
                    body = {
                        "environments": [
                            {"env_id": "protein.esmfold2.v1", "providers": {"colab": {}}}
                        ],
                        "health": [],
                    }
                elif env_mode["state"] == "colab_validated_nodes_and_other_rt_degraded":
                    body = {
                        "environments": [
                            {
                                "env_id": "protein.esmfold2.v1",
                                "providers": {"colab": {"python_bin": "/content/esm", "validated_nodes": ["other-node"]}},
                            }
                        ],
                        "health": [
                            {
                                "provider_id": "colab",
                                "runtime_key": "projects/p/runtimes/old-rt",
                                "env_id": "protein.esmfold2.v1",
                                "status": "DEGRADED",
                                "expires_at": None,
                            }
                        ],
                    }
                elif env_mode["state"] == "disconnected_stale_rt_provider_degraded":
                    body = {
                        "environments": [
                            {"env_id": "protein.esmfold2.v1", "providers": {"colab": {"python_bin": "/content/esm"}}}
                        ],
                        "health": [
                            {"provider_id": "colab", "runtime_key": "colab", "env_id": "protein.esmfold2.v1", "status": "DEGRADED", "expires_at": None}
                        ],
                    }
                elif env_mode["state"] == "disconnected_stale_rt_old_degraded":
                    body = {
                        "environments": [
                            {"env_id": "protein.esmfold2.v1", "providers": {"colab": {"python_bin": "/content/esm"}}}
                        ],
                        "health": [
                            {"provider_id": "colab", "runtime_key": "projects/p/runtimes/stale-rt", "env_id": "protein.esmfold2.v1", "status": "DEGRADED", "expires_at": None}
                        ],
                    }
                else:
                    body = {
                        "environments": [
                            {"env_id": "protein.esmfold2.v1", "providers": {"rtai": {"python_bin": "/opt/esm"}}}
                        ],
                        "health": [],
                    }
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode("utf-8"))

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _RestrictedElasticMockHub)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        client = ComputeHubClient(f"http://127.0.0.1:{srv.server_address[1]}", token="tok")
        prov = ComputeHubProvider(project, store, client=client)
        runner = FlywheelRunner(store, backend=prov, config=RunnerConfig(root_dir=project / "runs/_flywheel", max_concurrent=4))

        for mode_val in ("degraded", "missing", "empty_mapping", "disconnected_stale_rt_provider_degraded"):
            env_mode["state"] = mode_val
            gpus = prov.probe_gpus()
            assert gpus == []
            assert runner._select_gpu(gpus, set(), 16.0, required_env="env_esmfold2_full") is None

        # Valid provider-kind ("colab_jupyter"), colab_bootstrap-only, and colab mapping with validated_nodes+other-runtime DEGRADED MUST populate offline elastic queue
        for mode_val in ("kind", "bootstrap", "colab_validated_nodes_and_other_rt_degraded", "disconnected_stale_rt_old_degraded"):
            env_mode["state"] = mode_val
            gpus = prov.probe_gpus()
            assert len(gpus) == 1 and gpus[0]["elastic_queue"] is True
            assert "env_esmfold2_full" in gpus[0]["validated_envs"]
            sel = runner._select_gpu(gpus, set(), 16.0, required_env="env_esmfold2_full")
            assert sel is not None and sel["elastic_queue"] is True
    finally:
        srv.shutdown()
        srv.server_close()


