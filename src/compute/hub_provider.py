"""Thin ComputeProvider adapter delegating scheduling, leases, and autoscaling to compute-hub."""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
import shlex
import shutil
import tarfile
import time
from typing import Any

from .hub_client import ComputeHubClient, ComputeHubError

FLYWHEEL_TO_HUB_ENV: dict[str, str] = {
    "env_rfd4": "protein.rfd4.v1",
    "env_proteinmpnn": "protein.mpnn.v1",
    "env_esmfold2_full": "protein.esmfold2.v1",
    "env_bindcraft2": "protein.bindcraft2.v1",
    "env_ppiflow": "protein.ppiflow.v1",
}
HUB_TO_FLYWHEEL_ENV: dict[str, str] = {v: k for k, v in FLYWHEEL_TO_HUB_ENV.items()}

_KIND_TO_HUB_ENV: dict[str, str] = {
    "RFD4_PARTIAL_GEN": "protein.rfd4.v1",
    "RFD4_DENOVO_GEN": "protein.rfd4.v1",
    "BINDCRAFT2_GEN": "protein.bindcraft2.v1",
    "PPIFLOW_GEN": "protein.ppiflow.v1",
    "PROTEINMPNN_DESIGN": "protein.mpnn.v1",
    "ESMFOLD2_SCORE": "protein.esmfold2.v1",
    "STABILITY_5SEED": "protein.esmfold2.v1",
}


class ComputeHubProvider:
    """Thin client ComputeProvider bridging FlywheelRunner to external compute-hub (:8771)."""

    def __init__(
        self,
        project_root: Path,
        store: Any,
        *,
        provider_id: str = "compute_hub",
        url: str | None = None,
        token: str | None = None,
        token_file: str | Path | None = None,
        tenant: str = "academic",
        project_id: str = "protein_design",
        refresh_on_probe: bool = False,
        client: ComputeHubClient | None = None,
    ):
        self.project_root = Path(project_root).resolve()
        self.store = store
        self.provider_id = provider_id
        self.tenant = str(tenant or "academic")
        self.project_id = str(project_id or "protein_design")
        self.refresh_on_probe = bool(refresh_on_probe)
        self.client = client or ComputeHubClient(url, token=token, token_file=token_file)
        # Used strictly for pure-Python scientific input staging & output metric extraction (zero SSH).
        from src.worker.settlement import ScienceJobCodec

        self._helper = ScienceJobCodec(self.project_root, self.store)
        self._last_nodes: list[dict[str, Any]] = []
        self._last_envs_doc: dict[str, Any] = {}

    @staticmethod
    def _env_aliases(env_id: str) -> list[str]:
        out = [env_id]
        alias = HUB_TO_FLYWHEEL_ENV.get(env_id)
        if alias:
            out.append(alias)
        return out

    def _resolve_node_envs(
        self,
        envs_doc: dict[str, Any],
        *,
        hub_provider_id: str,
        node_name: str,
        runtime_key: str | None = None,
        provider_kind: str | None = None,
    ) -> set[str]:
        now_m = time.time()
        eff_rt_key = str(runtime_key or node_name)
        degraded: set[str] = set()
        for h in envs_doc.get("health") or ():
            if str(h.get("provider_id") or "") != hub_provider_id:
                continue
            if str(h.get("runtime_key") or "") != eff_rt_key:
                continue
            exp = h.get("expires_at")
            if exp is not None and float(exp) <= now_m:
                continue
            if str(h.get("status") or "").upper() == "DEGRADED":
                degraded.add(str(h.get("env_id") or ""))

        validated: set[str] = set()
        for spec in envs_doc.get("environments") or ():
            eid = str(spec.get("env_id") or "")
            if not eid or eid in degraded:
                continue
            providers_map = spec.get("providers") or {}
            pmap = providers_map.get(hub_provider_id)
            if not (isinstance(pmap, dict) and pmap) and provider_kind:
                pmap = providers_map.get(provider_kind)
            if not (isinstance(pmap, dict) and pmap) and spec.get("python_bin"):
                pmap = {
                    "python_bin": spec["python_bin"],
                    "validated_nodes": spec.get("validated_nodes") or [],
                }
            if provider_kind == "colab_jupyter":
                if not (isinstance(pmap, dict) and pmap) and isinstance(spec.get("colab_bootstrap"), dict) and spec.get("colab_bootstrap"):
                    pmap = spec["colab_bootstrap"]
                if not (isinstance(pmap, dict) and pmap):
                    continue
                validated.update(self._env_aliases(eid))
                continue
            if not (isinstance(pmap, dict) and pmap):
                continue
            vnodes = {str(n) for n in (pmap.get("validated_nodes") or ())}
            if not vnodes or node_name in vnodes or eff_rt_key in vnodes:
                validated.update(self._env_aliases(eid))
        return validated

    def _env_meta_for(self, hub_env_id: str, hub_provider_id: str | None) -> dict[str, Any]:
        for spec in (self._last_envs_doc.get("environments") or ()):
            if str(spec.get("env_id") or "") != hub_env_id:
                continue
            providers = spec.get("providers") or {}
            pmap = providers.get(hub_provider_id) if hub_provider_id else None
            if not isinstance(pmap, dict) and providers:
                pmap = next((v for v in providers.values() if isinstance(v, dict)), None)
            if isinstance(pmap, dict):
                ev = pmap.get("env_vars") or {}
                legacy_key = HUB_TO_FLYWHEEL_ENV.get(hub_env_id, "")
                legacy_meta = (self._helper.envs or {}).get(legacy_key) or {}
                return {
                    "python_bin": str(pmap.get("python_bin") or "python3"),
                    "weights": str(ev.get("weights") or ""),
                    "source": str(ev.get("source") or ""),
                    "source_commit": str(pmap.get("source_commit") or legacy_meta.get("source_commit") or ""),
                }
        return {"python_bin": "python3", "weights": "", "source": "", "source_commit": ""}

    def probe_gpus(self, *, persist: bool = True) -> list[dict[str, Any]]:
        try:
            kwargs: dict[str, Any] = {"refresh": (bool(self.refresh_on_probe) if persist else False)}
            if not persist:
                try:
                    sig = inspect.signature(self.client.list_gpus)
                    if "cache_only" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    ):
                        kwargs["cache_only"] = True
                except (ValueError, TypeError):
                    pass
            hub_gpus = self.client.list_gpus(**kwargs)
            pools_doc = self.client.list_pools()
            envs_doc = self.client.list_envs()
        except ComputeHubError:
            if persist:
                self._last_nodes = []
            return []

        if persist:
            self._last_envs_doc = envs_doc
        grouped_nodes: dict[tuple[str, str], dict[str, Any]] = {}
        out_gpus: list[dict[str, Any]] = []

        for g in hub_gpus:
            tot_gb = float(g.get("total_vram_gb") or 0.0)
            if tot_gb <= 0.0:
                continue  # Skip local CPU fallback from GPU scheduling matrix
            hub_pid = str(g.get("provider_id") or "")
            node = str(g.get("node") or hub_pid)
            raw_avail = g.get("available_vram_gb")
            avail_gb = float(raw_avail if raw_avail is not None else (g.get("free_vram_gb") or 0.0))
            free_raw_gb = float(g.get("free_vram_gb") or avail_gb)
            disk_hold = bool(g.get("disk_hold"))
            active_leases = int(g.get("active_leases") or 0)
            max_jobs = int(g.get("max_jobs_per_gpu") or 2)
            eligible = bool(g.get("eligible", True))
            raw_status = str(g.get("status") or "FREE")

            if disk_hold:
                mapped_status = "DISK_HOLD"
            elif not eligible and active_leases >= max_jobs:
                mapped_status = "BUSY"
            else:
                mapped_status = raw_status

            total_mb = int(g.get("total_vram_mb") or round(tot_gb * 1024.0))
            free_mb = int(g.get("free_vram_mb") or round(free_raw_gb * 1024.0))
            used_mb = int(g.get("used_vram_mb") if g.get("used_vram_mb") is not None else max(0, total_mb - free_mb))

            key = (hub_pid, node)
            if key not in grouped_nodes:
                grouped_nodes[key] = {
                    "name": node,
                    "host": node,
                    "provider_id": self.provider_id,
                    "hub_provider_id": hub_pid,
                    "pool_kind": g.get("pool_kind"),
                    "reachable": True,
                    "disk_hold": disk_hold,
                    "gpus": [],
                }
            grouped_nodes[key]["gpus"].append({
                "index": int(g.get("gpu_index") or 0),
                "uuid": str(g.get("gpu_uuid") or f"{node}-gpu-0"),
                "name": str(g.get("gpu_name") or "GPU"),
                "used_vram_mb": used_mb,
                "total_vram_mb": total_mb,
                "reported_free_vram_mb": free_mb,
                "util_pct": float(g.get("util_pct") or 0.0),
                "temp_c": g.get("temp_c"),
                "status": mapped_status,
                "reservation_count": active_leases,
                "driver_version": g.get("driver_version"),
                "max_cuda": g.get("max_cuda"),
            })

            runtime_key = str(g.get("runtime_key") or node)
            validated_envs = self._resolve_node_envs(
                envs_doc,
                hub_provider_id=hub_pid,
                node_name=node,
                runtime_key=runtime_key,
                provider_kind=str(g.get("provider_kind") or ""),
            )
            pool_kind = str(g.get("pool_kind") or "")
            cost_tier = int(g.get("cost_tier") or 0)
            prio_offset = min(19, int(g.get("priority") or 10) // 5)
            min_vram_gb = float(g.get("min_vram_gb") or 0.0)
            if pool_kind == "elastic":
                # Live connected elastic runtime is already warm & billing CU: feed heavy compatible jobs first
                provider_priority = 110
                min_vram_gb = max(min_vram_gb, 16.0)
            else:
                provider_priority = max(1, 100 - cost_tier * 20 - prio_offset)

            out_gpus.append({
                "provider_id": self.provider_id,
                "hub_provider_id": hub_pid,
                "pool_kind": pool_kind,
                "node": node,
                "host": node,
                "gpu_index": int(g.get("gpu_index") or 0),
                "gpu_uuid": str(g.get("gpu_uuid") or f"{node}-gpu-0"),
                "gpu_name": str(g.get("gpu_name") or "GPU"),
                "status": mapped_status,
                "free_vram_gb": round(avail_gb, 2),
                "total_vram_gb": round(tot_gb, 2),
                "util_pct": float(g.get("util_pct") or 0.0),
                "existing_reservations": 0 if eligible else 1,
                "recent_samples_ok": True,
                "validated_envs": validated_envs,
                "min_vram_gb": min_vram_gb,
                "provider_priority": provider_priority,
            })

        # Virtual low-priority elastic queue slot so Flywheel can submit queued work that triggers Colab scale-up
        for pool in pools_doc.get("pools") or ():
            if (
                str(pool.get("pool_kind") or "") == "elastic"
                and bool(pool.get("enabled", True))
                and str(pool.get("mode") or "auto") in {"auto", "keep_warm"}
                and bool(pool.get("oauth_ready"))
                and not bool(pool.get("connected"))
            ):
                ep_id = str(pool["provider_id"])
                ep_envs = self._resolve_node_envs(
                    envs_doc,
                    hub_provider_id=ep_id,
                    node_name=str(pool.get("runtime_name") or ep_id),
                    runtime_key=ep_id,
                    provider_kind=str(pool.get("kind") or ""),
                )
                if not ep_envs:
                    continue
                out_gpus.append({
                    "provider_id": self.provider_id,
                    "hub_provider_id": None,
                    "elastic_queue": True,
                    "node": f"{ep_id}-elastic-queue",
                    "host": f"{ep_id}-elastic-queue",
                    "gpu_index": 0,
                    "gpu_uuid": f"elastic-{ep_id}-0",
                    "gpu_name": "Elastic Queue (auto scale-up)",
                    "status": "FREE",
                    "free_vram_gb": 80.0,
                    "total_vram_gb": 80.0,
                    "util_pct": 0.0,
                    "existing_reservations": 0,
                    "recent_samples_ok": True,
                    "validated_envs": ep_envs,
                    "min_vram_gb": float(pool.get("min_vram_gb") or 0.0),
                    "provider_priority": -10,
                })

        if persist:
            self._last_nodes = list(grouped_nodes.values())
        return out_gpus

    def cluster_state_nodes(self) -> list[dict[str, Any]]:
        return [dict(n) for n in self._last_nodes]

    @staticmethod
    def _remote_runner_command(kind: str) -> str:
        if kind in {"ESMFOLD2_SCORE", "STABILITY_5SEED"}:
            patch = (
                "import json,os;p='scoring_spec.json';d=json.load(open(p));"
                "w=os.environ.get('weights');d['weights']=w if w else d.get('weights','');"
                "json.dump(d,open(p,'w'),indent=2)"
            )
            return f"python3 -c {shlex.quote(patch)} && \"${{COMPUTE_HUB_PYTHON:-python3}}\" esmfold2_runner.py scoring_spec.json"

        patch = (
            "import json,os;p='generator_spec.json';d=json.load(open(p));"
            "w=os.environ.get('weights');s=os.environ.get('source');"
            "d['weights']=w if w else d.get('weights','');"
            "d['source']=s if s else d.get('source','');"
            "json.dump(d,open(p,'w'),indent=2)"
        )
        return f"python3 -c {shlex.quote(patch)} && \"${{COMPUTE_HUB_PYTHON:-python3}}\" generator_runner.py generator_spec.json"

    @staticmethod
    def deterministic_hub_job_id(tenant: str, project_id: str, idempotency_key: str) -> str:
        clean_t = str(tenant or "default").strip().lower()
        clean_p = str(project_id or "default").strip() or "default"
        clean_k = str(idempotency_key).strip()
        key_material = json.dumps([clean_t, clean_p, clean_k], separators=(",", ":"), ensure_ascii=False)
        return f"chj-id-{hashlib.sha256(key_material.encode('utf-8')).hexdigest()[:16]}"

    @staticmethod
    def legacy_hub_job_id(tenant: str, project_id: str, idempotency_key: str) -> str:
        clean_t = str(tenant or "default").strip().lower()
        clean_p = str(project_id or "default").strip() or "default"
        clean_k = str(idempotency_key).strip()
        key_material = f"{clean_t}:{clean_p}:{clean_k}"
        return f"chj-id-{hashlib.sha256(key_material.encode('utf-8')).hexdigest()[:16]}"

    def _format_hub_dispatch_result(
        self,
        hub_job: dict[str, Any],
        payload: dict[str, Any],
        fallback_stage_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        out_p = dict(payload)
        out_p.pop("pending_dispatch_key", None)
        out_p.pop("_dispatch_key_fresh", None)
        out_p["hub_job_id"] = hub_job["job_id"]
        if hub_job.get("provider_id"):
            out_p["hub_provider_id"] = hub_job["provider_id"]
        actual_node, actual_gidx = self._hub_assigned_slot(hub_job)
        if actual_node is not None:
            out_p["hub_node"] = actual_node
            out_p["hub_gpu_index"] = actual_gidx
        hub_meta = hub_job.get("meta") if isinstance(hub_job.get("meta"), dict) else {}
        saved_sm = hub_meta.get("flywheel_stage_meta")
        if isinstance(saved_sm, dict):
            out_p["stage_meta"] = saved_sm
        elif isinstance(fallback_stage_meta, dict):
            out_p["stage_meta"] = fallback_stage_meta

        st = str(hub_job.get("status") or "QUEUED").upper()
        out_p["hub_status"] = st
        if st in {"QUEUED", "DISPATCHING", "ENV_PREPARING", "SUBMITTING", "RUNNING", "SUCCEEDED"}:
            mapped_status = "RUNNING"
        else:
            mapped_status = "FAILED"
        return {
            "status": mapped_status,
            "hub_status": st,
            "host": actual_node,
            "gpu_index": actual_gidx,
            "pid": None,
            "remote_workdir": hub_job.get("remote_workdir"),
            "payload_json": json.dumps(out_p, ensure_ascii=False),
            "error": hub_job.get("error_summary") if mapped_status == "FAILED" else None,
        }

    def recover_pending_dispatch(self, job: dict[str, Any]) -> dict[str, Any] | None:
        try:
            payload = json.loads(job.get("payload_json") or "{}")
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None
        ikey = str(payload.get("pending_dispatch_key") or "").strip()
        if not ikey or not hasattr(self.client, "poll_job"):
            return None
        det_jid = self.deterministic_hub_job_id(self.tenant, self.project_id, ikey)
        try:
            hj = self.client.poll_job(det_jid)
            return self._format_hub_dispatch_result(hj, payload, fallback_stage_meta=None)
        except ComputeHubError as exc:
            if exc.status_code != 404:
                return {"status": "BLOCKED", "error": str(exc)[:300]}
        except Exception as exc:
            return {"status": "BLOCKED", "error": str(exc)[:300]}
        legacy_jid = self.legacy_hub_job_id(self.tenant, self.project_id, ikey)
        if legacy_jid == det_jid:
            return None
        try:
            hj = self.client.poll_job(legacy_jid)
        except ComputeHubError as exc:
            if exc.status_code == 404:
                return None
            return {"status": "BLOCKED", "error": str(exc)[:300]}
        except Exception as exc:
            return {"status": "BLOCKED", "error": str(exc)[:300]}
        clean_t = str(self.tenant or "default").strip().lower()
        clean_p = str(self.project_id or "default").strip() or "default"
        hj_t = str(hj.get("tenant") or "").strip().lower()
        hj_p = str(hj.get("project_id") or "").strip()
        hj_meta = hj.get("meta") if isinstance(hj.get("meta"), dict) else {}
        hj_ikey = str(hj_meta.get("idempotency_key") or "").strip()
        hj_fjid = str(hj_meta.get("flywheel_job_id") or "").strip()
        if (
            (hj_t and hj_t != clean_t)
            or (hj_p and hj_p != clean_p)
            or (hj_ikey and hj_ikey != ikey)
            or (hj_fjid and hj_fjid != str(job.get("job_id") or ""))
        ):
            return None
        return self._format_hub_dispatch_result(hj, payload, fallback_stage_meta=None)

    def dispatch_job(self, job: dict[str, Any], gpu: dict[str, Any]) -> dict[str, Any]:
        job_id = str(job["job_id"])
        payload = json.loads(job.get("payload_json") or "{}")
        is_fresh_key = bool(payload.pop("_dispatch_key_fresh", False))
        dispatch_ikey = str(payload.get("pending_dispatch_key") or "").strip() or None
        if dispatch_ikey and not is_fresh_key:
            recovered = self.recover_pending_dispatch(job)
            if recovered is not None:
                return recovered
        submit_sent = False
        stage_dir: Path | None = None
        try:
            kind = str(payload.get("kind") or "")
            raw_env = str(payload.get("environment") or _KIND_TO_HUB_ENV.get(kind, "protein.esmfold2.v1"))
            hub_env_id = FLYWHEEL_TO_HUB_ENV.get(raw_env, raw_env)
            is_elastic = bool(gpu.get("elastic_queue") or gpu.get("pool_kind") == "elastic")
            hub_pid = None if is_elastic else gpu.get("hub_provider_id")
            env_meta = self._env_meta_for(hub_env_id, str(hub_pid) if hub_pid else None)

            scratch = self.project_root / "runs/_flywheel/scratch" / job_id
            stage_dir = scratch / "stage"
            if stage_dir.exists():
                shutil.rmtree(stage_dir)
            stage_dir.mkdir(parents=True, exist_ok=True)

            if kind == "RFD4_PARTIAL_GEN":
                _, stage_meta = self._helper._stage_rfd4_partial(job_id, payload, stage_dir, env_meta_override=env_meta)
            elif kind == "RFD4_DENOVO_GEN":
                _, stage_meta = self._helper._stage_rfd4_denovo(job, payload, stage_dir, env_meta_override=env_meta)
            elif kind == "BINDCRAFT2_GEN":
                _, stage_meta = self._helper._stage_bindcraft2(job, payload, stage_dir, env_meta_override=env_meta)
            elif kind == "PPIFLOW_GEN":
                _, stage_meta = self._helper._stage_ppiflow(job, payload, stage_dir, env_meta_override=env_meta)
            elif kind == "PROTEINMPNN_DESIGN":
                _, stage_meta = self._helper._stage_proteinmpnn(job_id, payload, stage_dir, env_meta_override=env_meta)
            elif kind in {"ESMFOLD2_SCORE", "STABILITY_5SEED"}:
                _, stage_meta = self._helper._stage_esmfold2(job, payload, stage_dir, env_meta_override=env_meta)
                if not stage_meta.get("pred_meta"):
                    shutil.rmtree(scratch, ignore_errors=True)
                    return {"status": "SUCCEEDED_CACHED", "error": None}
            else:
                shutil.rmtree(scratch, ignore_errors=True)
                return {"status": "FAILED", "error": f"UNSUPPORTED_JOB_KIND:{kind}"}

            remote_cmd = self._remote_runner_command(kind)
            req_vram = float(job["requested_vram_gb"])
            submit_kw: dict[str, Any] = {}
            if dispatch_ikey is not None:
                submit_kw["idempotency_key"] = dispatch_ikey
            submit_meta = {
                "flywheel_job_id": job_id,
                "arm_id": job.get("arm_id"),
                "target_id": job.get("target_id"),
                "kind": kind,
                "flywheel_stage_meta": stage_meta,
            }
            submit_sent = True
            hub_job = self.client.submit_job(
                tenant=self.tenant,
                project_id=self.project_id,
                command=remote_cmd,
                env_id=hub_env_id,
                requested_vram_gb=req_vram,
                preferred_provider=str(hub_pid) if hub_pid else None,
                workdir_path=str(stage_dir),
                auto_cleanup_on_fetch=True,
                meta=submit_meta,
                **submit_kw,
            )
        except Exception as exc:
            if stage_dir is not None:
                shutil.rmtree(stage_dir, ignore_errors=True)
            payload["cluster_error"] = str(exc)[:300]
            status_code = exc.status_code if isinstance(exc, ComputeHubError) else None
            definitive_reject = False
            if is_fresh_key:
                definitive_reject = (not submit_sent) or (
                    status_code is not None
                    and 400 <= int(status_code) < 500
                    and int(status_code) not in {408, 429}
                )
            elif submit_sent and status_code is not None and int(status_code) == 400:
                definitive_reject = True
            if definitive_reject and submit_sent and dispatch_ikey and hasattr(self.client, "poll_job"):
                rec = self.recover_pending_dispatch(job)
                if rec is not None:
                    if str(rec.get("status") or "").upper() in {"RUNNING", "FAILED"}:
                        return rec
                    definitive_reject = False
            out_payload = dict(payload)
            if definitive_reject:
                out_payload.pop("pending_dispatch_key", None)
                out_payload.pop("_dispatch_key_fresh", None)
            return {
                "status": "BLOCKED",
                "pid": None,
                "remote_workdir": None,
                "payload_json": json.dumps(out_payload, ensure_ascii=False),
                "drop_dispatch_key": bool(definitive_reject),
                "error": str(exc)[:300],
            }
        finally:
            if stage_dir is not None:
                shutil.rmtree(stage_dir, ignore_errors=True)

        return self._format_hub_dispatch_result(hub_job, payload, fallback_stage_meta=stage_meta)

    @staticmethod
    def _hub_assigned_slot(hub_job: dict[str, Any]) -> tuple[str | None, int | None]:
        node = hub_job.get("node")
        raw_idx = hub_job.get("gpu_index")
        if node is None or not str(node).strip() or raw_idx is None:
            return None, None
        return str(node), int(raw_idx)

    def inspect_job(self, job: dict[str, Any]) -> dict[str, Any]:
        payload = json.loads(job.get("payload_json") or "{}")
        hub_jid = payload.get("hub_job_id")
        if not hub_jid:
            return {"status": "FAILED", "n_preds_done": 0, "error": "Missing hub_job_id"}
        try:
            hj = self.client.poll_job(str(hub_jid))
        except ComputeHubError as exc:
            if exc.status_code is not None and exc.status_code == 404:
                return {"status": "FAILED", "n_preds_done": int(job.get("n_preds_done") or 0), "error": str(exc)}
            return {"status": "RUNNING", "n_preds_done": int(job.get("n_preds_done") or 0), "error": str(exc)}

        st = str(hj.get("status") or "QUEUED").upper()
        if st in {"QUEUED", "DISPATCHING", "ENV_PREPARING", "SUBMITTING", "RUNNING"}:
            mapped = "RUNNING"
        elif st == "SUCCEEDED":
            mapped = "SUCCEEDED"
        else:
            mapped = "FAILED"
        actual_node, actual_gidx = self._hub_assigned_slot(hj)

        done_cnt = int(job.get("n_preds_done") or 0)
        try:
            logs = self.client.tail_logs(str(hub_jid), lines=80)
            cnt = sum(1 for line in logs.splitlines() if '"SUCCEEDED"' in line)
            if cnt > done_cnt:
                done_cnt = cnt
        except ComputeHubError:
            pass

        return {
            "status": mapped,
            "hub_status": st,
            "host": actual_node,
            "gpu_index": actual_gidx,
            "n_preds_done": done_cnt,
            "error": hj.get("error_summary"),
        }

    def collect_and_score(self, job: dict[str, Any], scratch_dir: Path) -> list[dict[str, Any]] | dict[str, Any]:
        payload = json.loads(job.get("payload_json") or "{}")
        hub_jid = payload.get("hub_job_id")
        if not hub_jid:
            raise RuntimeError(f"Job {job['job_id']} missing hub_job_id")

        scratch_dir = Path(scratch_dir)
        extract_dir = scratch_dir / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        self.client.fetch_artifacts(str(hub_jid), dest_dir=extract_dir, ack_cleanup=False)

        nested_tar = extract_dir / "outputs.tar.gz"
        outer_tar = scratch_dir / "outputs.tar.gz"
        if nested_tar.is_file():
            shutil.move(str(nested_tar), str(outer_tar))
            if not (extract_dir / "output").is_dir():
                with tarfile.open(outer_tar, "r:gz") as tf:
                    tf.extractall(extract_dir, filter="data")

        exec_p = extract_dir / "execution.json"
        execution = json.loads(exec_p.read_text(encoding="utf-8")) if exec_p.is_file() else {}
        return self._helper._settle_extracted_outputs(job, execution, extract_dir, payload)

    def cleanup_remote(self, job: dict[str, Any]) -> None:
        payload = json.loads(job.get("payload_json") or "{}")
        hub_jid = payload.get("hub_job_id")
        if not hub_jid:
            return
        try:
            self.client.ack_cleanup(str(hub_jid))
        except ComputeHubError as exc:
            if exc.status_code == 404:
                return
            raise


def build_compute_hub_provider(
    project_root: Path,
    store: Any,
    provider_id: str,
    cfg: dict[str, Any],
) -> ComputeHubProvider:
    return ComputeHubProvider(
        project_root,
        store,
        provider_id=provider_id,
        url=cfg.get("url"),
        token=cfg.get("token"),
        token_file=cfg.get("token_file"),
        tenant=str(cfg.get("tenant") or "academic"),
        project_id=str(cfg.get("project_id") or "protein_design"),
        refresh_on_probe=bool(cfg.get("refresh_on_probe", False)),
    )
