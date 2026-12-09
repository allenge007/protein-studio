"""SSH cluster compute backend adapter and backwards-compatible re-exports for Flywheel worker engines."""
from __future__ import annotations

import base64
import inspect
import io
import json
import math
from pathlib import Path
import re
import shlex
import shutil
import tarfile
from typing import Any
import uuid

import yaml

import src.compute.ssh_cluster as cm
from src.core.store import FlywheelStore
from src.worker.settlement import ScienceJobCodec, ScienceJobSettlementMixin
from src.worker.staging import (
    ScienceJobStagingMixin,
    _AA20,
    _CURATED_EPITOPE_HOTSPOTS,
    _NGLYC_RE,
    _VHH_FR1_PREFIXES,
    _VHH_FRAMEWORK_ROTATION,
    _esmfold2_weight_digest,
    _load_pae_plddt_and_tokens,
    make_official_esmfold2_digest_fn,
    parse_fasta_records,
    run_t0_checks,
)
from src.worker.work_generator import DualEngineWorkGenerator


def _upload_directory(cluster_cfg: dict[str, Any], host: str, local_dir: Path, remote_dir: str) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for p in sorted(local_dir.rglob("*")):
            if p.is_file():
                tar.add(p, arcname=str(p.relative_to(local_dir)), recursive=False)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    extract_code = (
        "import base64,io,sys,tarfile;"
        "data=base64.b64decode(sys.stdin.read().strip());"
        "tar=tarfile.open(fileobj=io.BytesIO(data),mode='r:gz');"
        "tar.extractall(sys.argv[1])"
    )
    script = (
        f"set -e\nmkdir -p {shlex.quote(remote_dir)}\n"
        f"python3 -c {shlex.quote(extract_code)} {shlex.quote(remote_dir)} <<'__FLYWHEEL_TAR__'\n"
        f"{b64}\n__FLYWHEEL_TAR__\n"
    )
    res = cm.ssh_run(cluster_cfg, host, script, timeout=180)
    if res.returncode != 0:
        raise RuntimeError(f"SSH staging upload to {host}:{remote_dir} failed: {res.stderr.strip()[-500:]}")



class ClusterComputeBackend(ScienceJobCodec):
    """Direct-SSH GPU compute backend delegating scientific staging/settlement to ScienceJobCodec."""

    def __init__(
        self,
        project_root: Path,
        store: FlywheelStore,
        *,
        cluster_cfg_path: Path | None = None,
        executors_cfg_path: Path | None = None,
        state_dir: Path | None = None,
    ):
        self.project_root = Path(project_root).resolve()
        self.store = store
        self.cluster_cfg_path = cluster_cfg_path or (self.project_root / "configs/local/cluster.yaml")
        self.executors_cfg_path = executors_cfg_path or (self.project_root / "configs/local/executors.yaml")
        self.available = self.cluster_cfg_path.is_file() and self.executors_cfg_path.is_file()
        if self.available:
            self.cluster_cfg = cm.load_config(self.cluster_cfg_path)
            self.executors_cfg = yaml.safe_load(self.executors_cfg_path.read_text(encoding="utf-8")) or {}
            runtime_root = str((self.executors_cfg.get("remote") or {}).get("runtime_root") or "").rstrip("/")
            self.remote_jobs_base = f"{runtime_root}/runs/flywheel_v8" if runtime_root else "runs/flywheel_v8"
            self.monitor = cm.ClusterMonitor(
                self.cluster_cfg,
                output_dir=state_dir or (self.project_root / "runs/_flywheel/cluster_state"),
            )
            self.envs = self.executors_cfg.get("environments") or {}
        else:
            self.cluster_cfg = {}
            self.executors_cfg = {}
            self.remote_jobs_base = ""
            self.monitor = None
            self.envs = {}

    def _validated_envs_for(self, node_name: str, host: str) -> set[str]:
        out = set()
        for env_name, meta in self.envs.items():
            vnodes = set(meta.get("validated_nodes") or [])
            if node_name in vnodes or host in vnodes:
                out.add(env_name)
        return out

    def probe_gpus(self, *, persist: bool = True) -> list[dict[str, Any]]:
        if not self.available or self.monitor is None:
            return []
        if not persist and hasattr(self.monitor, "probe_readonly_nodes"):
            nodes = self.monitor.probe_readonly_nodes()
        else:
            try:
                ref_params = inspect.signature(self.monitor.refresh).parameters
                accepts_persist = ("persist" in ref_params) or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in ref_params.values()
                )
            except (TypeError, ValueError):
                accepts_persist = False
            self.monitor.refresh(persist=persist) if accepts_persist else self.monitor.refresh()
            nodes = self.monitor.nodes
        sharing = (self.cluster_cfg.get("gpu_selection_policy") or {}).get("sharing", {})
        need_samples = int(sharing.get("trend_samples", 3))
        min_obs_sec = float(sharing.get("min_observation_sec", 20.0))
        max_util = float(sharing.get("max_util_pct", 20.0))

        gpus: list[dict[str, Any]] = []
        for node in nodes:
            if not node.reachable or node.error or node.shared_fs_mounted is False:
                continue
            v_envs = self._validated_envs_for(node.name, node.host)
            for g in node.gpus:
                if not re.fullmatch(r"GPU-[A-Za-z0-9-]+", g.uuid):
                    continue
                samples = g.recent_samples[-need_samples:]
                if g.status == "FREE":
                    samples_ok = True
                elif g.status == "PARTIAL":
                    samples_ok = (
                        len(samples) >= need_samples
                        and (samples[-1]["at"] - samples[0]["at"]) >= min_obs_sec
                        and all(float(s["util_pct"]) <= max_util for s in samples)
                    )
                else:
                    samples_ok = False
                avail_gb = round(max(0, g.free_vram_mb - g.reserved_vram_mb) / 1024.0, 2)
                gpus.append({
                    "node": node.name,
                    "host": node.host,
                    "gpu_index": int(g.index),
                    "gpu_uuid": g.uuid,
                    "gpu_name": g.name,
                    "status": g.status,
                    "free_vram_gb": avail_gb,
                    "total_vram_gb": round(g.total_vram_mb / 1024.0, 2),
                    "util_pct": float(g.util_pct),
                    "existing_reservations": int(g.reservation_count),
                    "recent_samples_ok": samples_ok,
                    "validated_envs": v_envs,
                })
        return gpus


    def dispatch_job(self, job: dict[str, Any], gpu: dict[str, Any]) -> dict[str, Any]:
        job_id = str(job["job_id"])
        payload = json.loads(job.get("payload_json") or "{}")
        kind = str(payload.get("kind") or "")
        host = str(gpu["host"])
        scratch = self.project_root / "runs/_flywheel/scratch" / job_id
        stage_dir = scratch / "stage"
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)

        if kind == "RFD4_PARTIAL_GEN":
            cmd, stage_meta = self._stage_rfd4_partial(job_id, payload, stage_dir)
        elif kind == "RFD4_DENOVO_GEN":
            cmd, stage_meta = self._stage_rfd4_denovo(job, payload, stage_dir)
        elif kind == "BINDCRAFT2_GEN":
            cmd, stage_meta = self._stage_bindcraft2(job, payload, stage_dir)
        elif kind == "PPIFLOW_GEN":
            cmd, stage_meta = self._stage_ppiflow(job, payload, stage_dir)
        elif kind == "PROTEINMPNN_DESIGN":
            cmd, stage_meta = self._stage_proteinmpnn(job_id, payload, stage_dir)
        elif kind in {"ESMFOLD2_SCORE", "STABILITY_5SEED"}:
            cmd, stage_meta = self._stage_esmfold2(job, payload, stage_dir)
            if not stage_meta.get("pred_meta"):
                shutil.rmtree(scratch, ignore_errors=True)
                return {"status": "SUCCEEDED_CACHED", "error": None}
        else:
            shutil.rmtree(scratch, ignore_errors=True)
            return {"status": "FAILED", "error": f"UNSUPPORTED_JOB_KIND:{kind}"}

        attempt = max(int(payload.get("dispatch_attempt") or 0), int(payload.get("retry_count") or 0)) + 1
        payload["dispatch_attempt"] = attempt
        remote_workdir = (
            f"{self.remote_jobs_base}/{job_id}"
            if attempt <= 1
            else f"{self.remote_jobs_base}/{job_id}-a{attempt}"
        )
        _upload_directory(self.cluster_cfg, host, stage_dir, remote_workdir)
        shutil.rmtree(stage_dir, ignore_errors=True)

        req_gb = float(job["requested_vram_gb"])
        shared = str(gpu.get("status", "FREE")) == "PARTIAL"
        sharing = (self.cluster_cfg.get("gpu_selection_policy") or {}).get("sharing", {})
        budget_gb = (req_gb * float(sharing.get("memory_multiplier", 1.1)) + float(sharing.get("memory_margin_gb", 1.0))) if shared else req_gb
        alloc = {
            "node": gpu.get("node", host),
            "host": host,
            "gpu_index": int(gpu["gpu_index"]),
            "gpu_uuid": str(gpu["gpu_uuid"]),
            "gpu_name": str(gpu.get("gpu_name", "GPU")),
            "status": str(gpu.get("status", "FREE")),
            "free_vram_gb": float(gpu["free_vram_gb"]),
            "shared": shared,
            "memory_budget_mb": math.ceil(budget_gb * 1024),
        }
        plan = {
            "status": "PLANNED",
            "allocation": alloc,
            "job_id": job_id,
            "workdir": remote_workdir,
            "command": cmd,
            "min_vram_gb": req_gb,
            "job_dir": f"{remote_workdir}/.cluster-jobs/{job_id}-a{attempt}",
        }
        try:
            launched = cm.launch_job(self.cluster_cfg, plan)
        except Exception as exc:
            payload["cluster_error"] = str(exc)[:300]
            payload["stage_meta"] = stage_meta
            return {
                "status": "BLOCKED",
                "pid": None,
                "remote_workdir": remote_workdir,
                "payload_json": json.dumps(payload, ensure_ascii=False),
                "error": str(exc)[:300],
            }
        payload["cluster_plan"] = launched
        payload["stage_meta"] = stage_meta
        return {
            "status": "RUNNING" if launched["status"] in {"STARTING", "RUNNING", "SUCCEEDED"} else launched["status"],
            "pid": launched.get("pid"),
            "remote_workdir": remote_workdir,
            "payload_json": json.dumps(payload, ensure_ascii=False),
            "error": None if launched["status"] != "BLOCKED" else "Remote GPU reservation BLOCKED",
        }

    def inspect_job(self, job: dict[str, Any]) -> dict[str, Any]:
        payload = json.loads(job.get("payload_json") or "{}")
        plan = payload.get("cluster_plan")
        if not plan:
            return {"status": "FAILED", "n_preds_done": 0, "error": "Missing cluster_plan"}
        obs = cm.inspect_job(self.cluster_cfg, plan)
        st = obs.get("status", "UNKNOWN")
        if st in {"UNREACHABLE", "UNKNOWN", "STARTING", "WAITING_INPUTS"}:
            mapped = "RUNNING"
        else:
            mapped = st
        done_cnt = 0
        for line in (obs.get("stdout.log") or "").splitlines():
            if '"SUCCEEDED"' in line:
                done_cnt += 1
        return {
            "status": mapped,
            "n_preds_done": done_cnt,
            "error": obs.get("reason") or obs.get("dispatch_error") or (obs.get("stderr.log") or "")[-300:],
        }

    def _collect_archive(self, job: dict[str, Any], scratch_dir: Path) -> tuple[dict[str, Any], Path, Path]:
        payload = json.loads(job.get("payload_json") or "{}")
        plan = payload["cluster_plan"]
        scratch_dir.mkdir(parents=True, exist_ok=True)
        cm.collect_job(
            self.cluster_cfg,
            plan,
            scratch_dir / "collected",
            artifacts=["execution.json", "outputs.tar.gz"],
            require_artifacts=True,
        )
        tar_dst = scratch_dir / "outputs.tar.gz"
        shutil.move(str(scratch_dir / "collected/artifacts/outputs.tar.gz"), str(tar_dst))
        execution = json.loads((scratch_dir / "collected/artifacts/execution.json").read_text(encoding="utf-8"))
        extract_dir = scratch_dir / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_dst, "r:gz") as tar:
            tar.extractall(extract_dir, filter="data")
        return execution, extract_dir, payload

    def collect_and_score(self, job: dict[str, Any], scratch_dir: Path) -> list[dict[str, Any]] | dict[str, Any]:
        execution, extract_dir, payload = self._collect_archive(job, scratch_dir)
        return self._settle_extracted_outputs(job, execution, extract_dir, payload)


    def cleanup_remote(self, job: dict[str, Any]) -> None:
        rw = str(job.get("remote_workdir") or "")
        host = str(job.get("host") or "")
        if not rw or not host:
            return
        if not rw.startswith(self.remote_jobs_base + "/") or ".." in Path(rw).parts:
            raise ValueError(f"Unsafe remote_workdir refused: {rw!r}")
        res = cm.ssh_run(self.cluster_cfg, host, f"rm -rf {shlex.quote(rw)}", timeout=60)
        if res is not None and int(getattr(res, "returncode", 0)) != 0:
            err_detail = str(getattr(res, "stderr", "") or getattr(res, "stdout", "") or "").strip()[:300]
            raise RuntimeError(f"SSH cleanup_remote failed on {host} (rc={res.returncode}): {err_detail}")


__all__ = [
    "ClusterComputeBackend",
    "DualEngineWorkGenerator",
    "ScienceJobCodec",
    "ScienceJobStagingMixin",
    "ScienceJobSettlementMixin",
    "make_official_esmfold2_digest_fn",
    "parse_fasta_records",
    "run_t0_checks",
    "_load_pae_plddt_and_tokens",
]
