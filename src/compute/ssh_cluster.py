#!/usr/bin/env python3
"""Project-independent SSH GPU monitoring, dashboard and cooperative dispatch."""
from __future__ import annotations

import argparse
import base64
import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import fnmatch
import glob
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import threading
import time
import uuid
import tarfile
import io
import itertools
import xml.etree.ElementTree as ET


@dataclass
class GPUProcessInfo:
    pid: int
    process_name: str
    used_vram_mb: int | None
    pgid: int | None = None


@dataclass
class GPUCardState:
    index: int
    name: str
    used_vram_mb: int
    total_vram_mb: int
    util_pct: int
    temp_c: int
    status: str
    processes: list[GPUProcessInfo] = field(default_factory=list)
    uuid: str = ""
    recovery_action: str | None = None
    recent_samples: list[dict] = field(default_factory=list)
    reserved_vram_mb: int = 0
    reservation_count: int = 0
    reported_free_vram_mb: int | None = None

    @property
    def free_vram_mb(self):
        return max(0, self.reported_free_vram_mb if self.reported_free_vram_mb is not None
                   else self.total_vram_mb - self.used_vram_mb)

    @property
    def free_vram_gb(self):
        return round(self.free_vram_mb / 1024, 1)


@dataclass
class NodeState:
    name: str
    host: str
    reachable: bool
    shared_fs_mounted: bool | None = None
    gpus: list[GPUCardState] = field(default_factory=list)
    error: str = ""

    @property
    def free_gpu_indices(self):
        return [g.index for g in self.gpus if g.status == "FREE"]


def discover_ssh_aliases(config_path: Path, pattern: str) -> list[str]:
    """Read concrete Host aliases, including Include files; SSH resolves settings."""
    aliases, seen = set(), set()

    def visit(path):
        path = path.expanduser().resolve()
        if path in seen:
            return
        seen.add(path)
        for line in path.read_text(encoding="utf-8").splitlines():
            words = shlex.split(line, comments=True)
            if not words:
                continue
            key = words[0].lower()
            if key == "include":
                for value in words[1:]:
                    include = Path(value).expanduser()
                    if not include.is_absolute():
                        include = Path.home() / ".ssh" / include
                    for match in sorted(glob.glob(str(include))):
                        visit(Path(match))
            elif key == "host":
                for alias in words[1:]:
                    if not any(c in alias for c in "*?![") and fnmatch.fnmatchcase(alias, pattern):
                        aliases.add(alias)
    visit(config_path)
    return sorted(aliases, key=lambda s: [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", s)])


def load_config(path: Path) -> dict:
    import yaml
    cfg = yaml.safe_load(path.expanduser().read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("Cluster config must be a YAML mapping")
    cfg = dict(cfg)
    auth = cfg.setdefault("auth", {})
    discovery = cfg.get("discovery", {})
    nodes = list(cfg.get("nodes", []))
    if discovery:
        ssh_config = Path(discovery.get("ssh_config", "~/.ssh/config")).expanduser()
        auth.setdefault("ssh_config", str(ssh_config))
        nodes += [{"name": a, "host": a} for a in discover_ssh_aliases(ssh_config, discovery["host_pattern"])]
    dedup = {}
    for node in nodes:
        if not node.get("name") or not node.get("host") or node["host"].startswith("-"):
            raise ValueError("Each node needs a name and a valid SSH host/alias")
        dedup.setdefault(node["name"], node)
    if not dedup:
        raise ValueError("No cluster nodes configured/discovered")
    cfg["nodes"] = list(dedup.values())
    return cfg


def build_ssh_base_cmd(host, user="", port=None, proxy_jump="", password_env_var="",
                       use_control_master=None, connect_timeout_sec=None, password_file="", ssh_config="",
                       allow_control_master=True):
    """Do not override User, Port or ProxyJump unless explicitly configured."""
    cmd = ["ssh"]
    if password_file:
        path = Path(password_file).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"SSH password file not found: {path}")
    elif password_env_var:
        if not os.environ.get(password_env_var):
            raise ValueError(f"SSH password environment variable is unset: {password_env_var}")
    if ssh_config:
        cmd += ["-F", str(Path(ssh_config).expanduser())]
    cmd += [
        "-o",
        f"StrictHostKeyChecking={'accept-new' if allow_control_master else 'yes'}",
        "-o",
        "NumberOfPasswordPrompts=1",
    ]
    batch_mode = not password_file and not password_env_var
    if batch_mode:
        cmd += ["-o", "BatchMode=yes"]
    if port is not None:
        cmd += ["-p", str(port)]
    if proxy_jump:
        cmd += ["-J", proxy_jump]
    if connect_timeout_sec is not None:
        cmd += ["-o", f"ConnectTimeout={int(connect_timeout_sec)}"]
    if not allow_control_master:
        cmd += [
            "-o", "PermitLocalCommand=no",
            "-o", "ControlMaster=no",
            "-o", "ControlPath=none",
            "-o", "ControlPersist=no",
            "-o", "UpdateHostKeys=no",
            "-o", "CheckHostIP=no",
        ]
    elif use_control_master is not None:
        use_cm = bool(use_control_master)
        cmd += ["-o", f"ControlMaster={'auto' if use_cm else 'no'}"]
        if use_cm:
            ctrl = Path.home() / ".ssh" / "cluster-gpu-manager"
            ctrl.mkdir(mode=0o700, exist_ok=True)
            cmd += ["-o", f"ControlPath={ctrl}/%C", "-o", "ControlPersist=10m"]
    cmd.append(f"{user}@{host}" if user else host)
    return cmd


def ssh_environment(cfg):
    auth = cfg.get("auth", {})
    env = os.environ.copy()
    if auth.get("password_file") or auth.get("password_env_var"):
        # Native askpass works without a controlling TTY, including ProxyJump children.
        env["SSH_ASKPASS_REQUIRE"] = "force"
        env["SSH_ASKPASS"] = str(Path(__file__).with_name("ssh_askpass.sh").resolve())
        if auth.get("password_file"):
            env["CLUSTER_SSH_PASSWORD_FILE"] = str(Path(auth["password_file"]).expanduser().resolve())
            env.pop("SSHPASS", None)
        else:
            env.pop("CLUSTER_SSH_PASSWORD_FILE", None)
            env["SSHPASS"] = os.environ[auth["password_env_var"]]
    return env


def ssh_run(cfg, host, script, timeout=None, *, allow_control_master=True):
    auth = cfg.get("auth", {})
    keys = ("user", "port", "proxy_jump", "password_env_var", "password_file", "ssh_config",
            "use_control_master", "connect_timeout_sec")
    cmd = build_ssh_base_cmd(host, **{k: auth[k] for k in keys if k in auth}, allow_control_master=allow_control_master)
    return subprocess.run(cmd + ["bash -s"], input=script, env=ssh_environment(cfg), capture_output=True,
                          text=True, timeout=timeout or auth.get("probe_timeout_sec", 30))


def classify_gpu(used_vram_mb, total_vram_mb, util_pct, n_procs,
                 idle_max_vram_mb=1500, idle_max_util_pct=10, min_free_vram_gb=0):
    # Availability describes the card; memory required by a job is a separate filter.
    if used_vram_mb < idle_max_vram_mb and util_pct < idle_max_util_pct and n_procs == 0:
        return "FREE"
    if total_vram_mb > used_vram_mb and util_pct < 50:
        return "PARTIAL"
    return "BUSY"


def probe_node(cfg, node, *, persist=True):
    root = cfg.get("storage", {}).get("shared_fs_root", "")
    script = "set -e\n"
    if root:
        script += f"if test -d {shlex.quote(root)}; then echo FS_OK:1; else echo FS_OK:0; fi\n"
    script += """echo ---GPU_CARDS---
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu,temperature.gpu,memory.free --format=csv,noheader,nounits
echo ---GPU_PROCS---
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits
echo ---PROBE_OK---
echo ---GPU_PGIDS---
nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | xargs -r ps -o pid=,pgid= -p 2>/dev/null || true
echo ---GPU_HEALTH---
nvidia-smi -q -x 2>/dev/null || true
"""
    state = NodeState(node["name"], node["host"], False)
    try:
        result = ssh_run(cfg, node["host"], script, allow_control_master=persist)
        if result.returncode != 0:
            state.error = result.stderr.strip()[-1500:] or f"SSH/GPU query exited {result.returncode}"
            return state
        state.reachable = True
        state.shared_fs_mounted = ("FS_OK:1" in result.stdout) if root else None
        cards = result.stdout.split("---GPU_CARDS---", 1)[1].split("---GPU_PROCS---", 1)
        if "---PROBE_OK---" not in cards[1]:
            raise ValueError("Incomplete GPU/process query; availability unknown")
        process_rows = cards[1].split("---PROBE_OK---", 1)[0]
        recovery = {}
        health = result.stdout.partition("---GPU_HEALTH---")[2].strip()
        if health:
            try:
                recovery = {gpu.findtext("uuid"): gpu.findtext("gpu_recovery_action")
                            for gpu in ET.fromstring(health).findall("gpu")}
            except ET.ParseError:
                pass  # Older drivers may not expose this optional health field.
        processes = {}
        pgids = {int(p): int(g) for p, g in re.findall(r"(?m)^\s*(\d+)\s+(\d+)\s*$", result.stdout.partition("---GPU_PGIDS---")[2].partition("---GPU_HEALTH---")[0])}
        for row in csv.reader(process_rows.strip().splitlines(), skipinitialspace=True):
            if not row:
                continue
            if len(row) != 4:
                raise ValueError("Malformed GPU process row; availability unknown")
            gpu_uuid, pid, name, memory = [s.strip() for s in row]
            try:
                used = int(float(memory))
            except ValueError:
                used = None  # N/A memory must not erase a real PID.
            processes.setdefault(gpu_uuid, []).append(GPUProcessInfo(int(pid), Path(name).name, used, pgids.get(int(pid))))
        policy = cfg.get("gpu_selection_policy", {})
        for row in csv.reader(cards[0].strip().splitlines(), skipinitialspace=True):
            if len(row) != 8:
                raise ValueError("Malformed GPU metrics; availability unknown")
            idx, gpu_uuid, name, used, total, util, temp, free = [s.strip() for s in row]
            idx, used, total, util, temp, free = [int(float(v)) for v in (idx, used, total, util, temp, free)]
            if not (0 <= used <= total and 0 <= free <= total and total > 0 and 0 <= util <= 100):
                raise ValueError("Invalid GPU metrics; availability unknown")
            plist = processes.get(gpu_uuid, [])
            status = classify_gpu(used, total, util, len(plist),
                                  policy.get("idle_max_used_vram_mb", 1500),
                                  policy.get("idle_max_gpu_util_pct", 10))
            action = recovery.get(gpu_uuid)
            if action and action.strip().lower() not in {"none", "n/a", "not supported"}:
                status = "UNHEALTHY"
            state.gpus.append(GPUCardState(idx, name, used, total, util, temp, status, plist, gpu_uuid, action,
                                          reported_free_vram_mb=free))
        if not state.gpus:
            raise ValueError("No GPU metrics returned")
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
        state.gpus = []
        state.error = str(exc)[-1500:]
    return state


def generate_mock_cluster_state():
    return [NodeState("demo-node-1", "demo-node-1", True, None, [
        GPUCardState(0, "Demo GPU 24GB", 12, 24576, 0, 35, "FREE", [], "GPU-demo0"),
        GPUCardState(1, "Demo GPU 24GB", 22000, 24576, 95, 72, "BUSY",
                     [GPUProcessInfo(1234, "training.py", 21800)], "GPU-demo1")]),
        NodeState("demo-node-2", "demo-node-2", False, error="Demo offline node")]


def probe_cluster(cfg, mock=False, *, persist=True):
    if mock:
        return generate_mock_cluster_state()
    workers = int(cfg.get("monitoring", {}).get("max_parallel_probes", 4))
    with ThreadPoolExecutor(max_workers=max(1, min(16, workers, len(cfg["nodes"])))) as pool:
        return list(pool.map(lambda node: probe_node(cfg, node, persist=persist), cfg["nodes"]))


def probe_cluster_from_config(config_path, min_free_vram_gb=20, mock=False):
    return probe_cluster({} if mock else load_config(config_path), mock)


def select_best_idle_gpu(nodes, min_free_vram_gb=20, allow_partial=False, sharing_policy=None, allocation_filter=None, policy=None):
    sharing = sharing_policy or {}
    policy = policy or {}
    required = (min_free_vram_gb * sharing.get("memory_multiplier", 1.1) + sharing.get("memory_margin_gb", 1)) if allow_partial else min_free_vram_gb
    partial_first_max = sharing.get("partial_first_max_vram_gb", 10)
    # Co-tenant protection for large shared requests: a small shared job must not
    # become the second co-tenant on a card that can still host the site's
    # large-class request.  The recorded sub-3 GiB generation reservations
    # co-tenanted every 24 GiB card under max_jobs_per_gpu=2 and left 19.8 GiB
    # free, below the 20.8 GiB T1 evaluation requirement (eligible_gpus=0 with
    # capacity_blocked=false).  The large-class floor is the site's default
    # minimum free memory; cards already too small for it keep packing small
    # co-tenants up to max_jobs_per_gpu.
    floor_mb = int(float(policy.get("default_min_free_vram_gb", sharing.get("co_tenant_floor_gb", 20))) * 1024) if allow_partial else None
    small_class = allow_partial and floor_mb > 0 and required * 1024 < floor_mb
    candidates = []
    for node in nodes:
        if not node.reachable or node.error or node.shared_fs_mounted is False:
            continue
        for g in node.gpus:
            if not re.fullmatch(r"GPU-[A-Za-z0-9-]+", g.uuid):
                continue
            shared = g.status == "PARTIAL"
            avail_mb = g.free_vram_mb - g.reserved_vram_mb
            if avail_mb < required * 1024:
                continue
            if g.status != "FREE" and not (allow_partial and g.status == "PARTIAL"):
                continue
            if g.reservation_count >= sharing.get("max_jobs_per_gpu", 2):
                continue
            if small_class and g.reservation_count >= 1 and avail_mb >= floor_mb:
                # Never become the second small co-tenant on a card that can
                # still host the site's large-class shared request.
                continue
            if shared:
                samples = g.recent_samples[-sharing.get("trend_samples", 3):]
                if len(samples) < sharing.get("trend_samples", 3) or any(s["util_pct"] > sharing.get("max_util_pct", 20) for s in samples):
                    continue
                if samples[-1]["at"] - samples[0]["at"] < sharing.get("min_observation_sec", 20):
                    continue
            card = {
                "node": node.name, "host": node.host, "gpu_index": g.index, "gpu_uuid": g.uuid,
                "gpu_name": g.name, "status": g.status, "free_vram_gb": g.free_vram_gb,
                "total_vram_gb": round(g.total_vram_mb / 1024, 1), "shared": allow_partial,
                "memory_budget_mb": math.ceil(required * 1024), "existing_reservations": g.reservation_count,
                "free_vram_mb": avail_mb}
            if allocation_filter is None or allocation_filter(card):
                if allow_partial and min_free_vram_gb <= partial_first_max:
                    rank = (g.status == "PARTIAL", -avail_mb if g.status == "PARTIAL" else avail_mb, len(node.free_gpu_indices))
                else:
                    rank = (g.status == "FREE", -avail_mb if (allow_partial and g.status == "PARTIAL") else g.free_vram_mb, len(node.free_gpu_indices))
                candidates.append((rank, card))
    return max(candidates, key=lambda c: c[0])[1] if candidates else None


def allocation_cards(allocation):
    """Legacy plans remain one card; grouped plans retain each card's own budget."""
    return allocation.get("devices") or [allocation]


def select_gpu_group(nodes, minima, allow_partial=False, sharing_policy=None, allocation_filter=None, policy=None):
    if len(minima) == 1:
        return select_best_idle_gpu(nodes, minima[0], allow_partial, sharing_policy, allocation_filter, policy)
    choices = []
    for node in nodes:
        options = []
        for minimum in minima:
            options.append([card for gpu in node.gpus if re.fullmatch(r"GPU-[A-Za-z0-9-]+", gpu.uuid) and (card := select_best_idle_gpu(
                [NodeState(node.name, node.host, node.reachable, node.shared_fs_mounted, [gpu], node.error)],
                minimum, allow_partial, sharing_policy))])
        for cards in itertools.product(*options):
            if len({c["gpu_uuid"] for c in cards}) != len(minima):
                continue
            score = (sum(c["status"] == "FREE" for c in cards), min(c["free_vram_gb"] for c in cards))
            group = {**cards[0], "gpu_count": len(cards), "devices": list(cards),
                     "gpu_uuids": [c["gpu_uuid"] for c in cards]}
            if allocation_filter is None or allocation_filter(group):
                choices.append((score, group))
    return max(choices, key=lambda item: item[0])[1] if choices else None


def plan_identity(plan):
    identity = {"job_id": plan["job_id"], "gpu_uuid": plan["allocation"]["gpu_uuid"], "job_dir": plan["job_dir"]}
    if plan["allocation"].get("devices"):
        identity["gpu_uuids"] = [c["gpu_uuid"] for c in allocation_cards(plan["allocation"])]
    return identity


def verify_shared_filesystem_across_nodes(config_path, test_path, mock=False):
    if not test_path.startswith("/"):
        raise ValueError("Shared filesystem test path must be absolute")
    if mock:
        return {"mock": True, "is_globally_shared": False, "node_results": {"demo": "NOT_VERIFIED"}}
    cfg = load_config(config_path)
    nodes = cfg["nodes"]
    token = uuid.uuid4().hex
    probe = test_path.rstrip("/") + "/.cluster_probe_" + token
    status, cleanup = {}, "NOT_NEEDED"
    try:
        write = ssh_run(cfg, nodes[0]["host"], f"set -e\ntest -d {shlex.quote(test_path)}\numask 077\nprintf %s {token} > {shlex.quote(probe)}\n")
        if write.returncode != 0:
            status[nodes[0]["name"]] = "WRITE_FAILED"
        else:
            status[nodes[0]["name"]] = "WRITTEN_OK"
            for node in nodes[1:]:
                try:
                    read = ssh_run(cfg, node["host"], f"cat {shlex.quote(probe)}\n")
                    status[node["name"]] = "VERIFIED_SHARED" if read.returncode == 0 and read.stdout == token else "NOT_VERIFIED"
                except (OSError, subprocess.SubprocessError):
                    status[node["name"]] = "UNREACHABLE"
    except (OSError, subprocess.SubprocessError):
        status[nodes[0]["name"]] = "WRITE_UNKNOWN"
    finally:
        try:
            result = ssh_run(cfg, nodes[0]["host"], f"rm -f {shlex.quote(probe)}\n")
            cleanup = "OK" if result.returncode == 0 else "FAILED"
        except (OSError, subprocess.SubprocessError):
            cleanup = "UNKNOWN"
    for node in nodes:
        status.setdefault(node["name"], "NOT_CHECKED")
    return {"test_path": test_path, "is_globally_shared": all(
        s in ("WRITTEN_OK", "VERIFIED_SHARED") for s in status.values()),
        "node_results": status, "cleanup": cleanup, "probe_file": probe}


def atomic_write(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temp.write_text(content, encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


_FALLBACK_CLUSTER_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>GPU Cluster</title></head>
<body><pre id="cluster-state"></pre>
<script>const STATE = __CLUSTER_STATE__; document.getElementById("cluster-state").textContent = JSON.stringify(STATE, null, 2);</script>
</body></html>
"""


def dashboard_html(payload):
    tmpl_path = Path(__file__).resolve().parents[1] / "assets/dashboard.html"
    template = tmpl_path.read_text(encoding="utf-8") if tmpl_path.is_file() else _FALLBACK_CLUSTER_HTML
    # Escape script-closing markup from SSH output; UI inserts remote text via textContent.
    data = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return template.replace("__CLUSTER_STATE__", data)


def render_minimalist_cluster_html(nodes, recommendation, out_path):
    atomic_write(out_path, dashboard_html({"cluster_name": "GPU Cluster", "updated_at": datetime.now(timezone.utc).isoformat(),
                                         "nodes": [asdict(n) for n in nodes], "recommended_allocation": recommendation}))


class ClusterMonitor:
    def __init__(self, cfg, output_dir=None, mock=False, min_vram=None):
        self.cfg, self.output_dir, self.mock = cfg, output_dir, mock
        self.min_vram = min_vram if min_vram is not None else cfg.get("gpu_selection_policy", {}).get("default_min_free_vram_gb", 20)
        if not math.isfinite(self.min_vram) or self.min_vram < 0:
            raise ValueError("Minimum GPU memory must be a finite nonnegative number")
        self.lock = threading.Lock()
        self.nodes = []
        self.state = {"cluster_name": cfg.get("cluster_name", "GPU Cluster"), "mock": mock,
                      "updated_at": None, "nodes": [], "recommended_allocation": None}
        if output_dir and (output_dir / "cluster_state.json").exists():
            prior = json.loads((output_dir / "cluster_state.json").read_text())
            if prior.get("mock") == mock:
                self.state["nodes"] = prior.get("nodes", [])  # History only; refresh still re-probes every node.

    def _run_probe(self, *, persist: bool = True):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("A cluster probe is already running")
        try:
            start = time.monotonic()
            nodes = probe_cluster(self.cfg, self.mock, persist=persist)
            previous = {g["uuid"]: g for n in self.state["nodes"] for g in n["gpus"]}
            now = time.time()
            for node in nodes:
                for gpu in node.gpus:
                    samples = [dict(s) for s in previous.get(gpu.uuid, {}).get("recent_samples", []) if now - s["at"] < 300]
                    count = self.cfg.get("gpu_selection_policy", {}).get("sharing", {}).get("trend_samples", 3)
                    gpu.recent_samples = (samples + [{"at": now, "util_pct": gpu.util_pct, "used_vram_mb": gpu.used_vram_mb}])[-count:]
            state = {"cluster_name": self.state["cluster_name"], "mock": self.mock,
                     "updated_at": datetime.now(timezone.utc).isoformat(),
                     "probe_duration_sec": round(time.monotonic() - start, 2),
                     "min_vram_gb": self.min_vram, "nodes": [asdict(n) for n in nodes],
                     "recommended_allocation": select_best_idle_gpu(nodes, self.min_vram,
                        self.cfg.get("gpu_selection_policy", {}).get("allow_partial_gpu_if_vram_sufficient", False),
                        self.cfg.get("gpu_selection_policy", {}).get("sharing", {}),
                        policy=self.cfg.get("gpu_selection_policy", {}))}
            if persist:
                if self.output_dir:
                    atomic_write(self.output_dir / "cluster_state.json", json.dumps(state, ensure_ascii=False, indent=2))
                    atomic_write(self.output_dir / "cluster_dashboard.html", dashboard_html(state))
                self.state = state
                self.nodes = nodes
            return state, nodes
        finally:
            self.lock.release()

    def refresh(self, *, persist: bool = True):
        state, _ = self._run_probe(persist=persist)
        return state

    def probe_readonly_nodes(self) -> list[NodeState]:
        _, nodes = self._run_probe(persist=False)
        return nodes


def make_server(monitor, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send_payload(self, status, content, content_type="application/json; charset=utf-8"):
            body = content.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def valid_host(self):
            return self.headers.get("Host") in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}

        def do_GET(self):
            if not self.valid_host():
                return self.send_payload(403, '{"error":"Invalid host"}')
            if self.path == "/":
                return self.send_payload(200, dashboard_html(monitor.state), "text/html; charset=utf-8")
            if self.path == "/api/state":
                return self.send_payload(200, json.dumps(monitor.state, ensure_ascii=False))
            return self.send_payload(404, '{"error":"Not found"}')

        def do_POST(self):
            origin = self.headers.get("Origin")
            expected = {f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}"}
            if not self.valid_host() or origin not in expected or self.headers.get("X-Cluster-Refresh") != "1":
                return self.send_payload(403, '{"error":"Same-origin dashboard refresh required"}')
            if self.path != "/api/refresh":
                return self.send_payload(404, '{"error":"Not found"}')
            try:
                self.send_payload(200, json.dumps(monitor.refresh(), ensure_ascii=False))
            except RuntimeError as exc:
                self.send_payload(409, json.dumps({"error": str(exc)}))
            except Exception as exc:
                self.send_payload(502, json.dumps({"error": str(exc)}))

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def dispatch_plan(cfg, nodes, args):
    policy = cfg.get("gpu_selection_policy", {})
    minimum = args.min_vram_gb if args.min_vram_gb is not None else policy.get("default_min_free_vram_gb", 20)
    if not math.isfinite(minimum) or minimum < 0:
        raise ValueError("Invalid minimum GPU memory")
    sharing = policy.get("allow_partial_gpu_if_vram_sufficient", False) and getattr(args, "allow_shared", True)
    minima = getattr(args, "min_vram_gb_per_gpu", None) or [minimum]
    if not minima or len(minima) > 3 or any(not math.isfinite(v) or v <= 0 for v in minima):
        raise ValueError("Use one to three positive per-GPU memory requirements")
    best = select_gpu_group(nodes, minima, sharing, policy.get("sharing", {}), getattr(args, 'allocation_filter', None), policy)
    if best is None:
        raise ValueError("No healthy GPU meets this task's memory, utilization and sharing requirements")
    if any(not re.fullmatch(r"GPU-[A-Za-z0-9-]+", c["gpu_uuid"]) for c in allocation_cards(best)):
        raise ValueError("A full physical GPU UUID is required for direct dispatch")
    if not args.workdir.startswith("/") or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.job_id):
        raise ValueError("Use an absolute remote workdir and a simple, unique job ID")
    if not args.cmd.strip():
        raise ValueError("Job command must not be empty")
    return {"status": "PLANNED", "allocation": best, "job_id": args.job_id,
            "workdir": args.workdir, "command": args.cmd, "min_vram_gb": minimum,
            **({"min_vram_gb_per_gpu": minima} if len(minima) > 1 else {}),
            "await_inputs": getattr(args, "await_inputs", False),
            "reservation_python": getattr(args, "reservation_python", None),
            "reservation_timeout_sec": policy.get("reservation", {}).get("timeout_sec", 180),
            "job_dir": args.workdir.rstrip("/") + "/.cluster-jobs/" + args.job_id}


def _card_launch_checks(card, minimum, policy, fd):
    q, gpu_uuid = shlex.quote, card["gpu_uuid"]
    shared = card.get("shared", False)
    return f"""
exec {fd}>"/tmp/cluster-gpu-$(id -u)-{gpu_uuid}.lock"
flock {'-s ' if shared else ''}-n {fd} || block 'GPU reserved by another dispatcher'
recovery=$(nvidia-smi -q -i {q(gpu_uuid)} | sed -n 's/^[[:space:]]*GPU Recovery Action[[:space:]]*:[[:space:]]*//p') || block 'GPU health query failed'
case "$recovery" in ''|None|'N/A'|'Not Supported') ;; *) block "GPU recovery required: $recovery" ;; esac
metrics=$(nvidia-smi -i {q(gpu_uuid)} --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits) || block 'GPU metrics query failed'
IFS=, read -r used free util <<< "$metrics"
used=${{used//[[:space:]]/}}; free=${{free//[[:space:]]/}}; util=${{util//[[:space:]]/}}
[[ $used =~ ^[0-9]+$ && $free =~ ^[0-9]+$ && $util =~ ^[0-9]+$ ]] || block 'GPU metrics unknown'
(( free >= {card.get('memory_budget_mb', math.ceil(minimum * 1024))} )) || block 'Insufficient GPU memory on recheck'
procs=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader,nounits) || block 'GPU process query failed'
if {str(not shared).lower()}; then
  (( used < {int(policy.get('idle_max_used_vram_mb', 1500))} && util < {int(policy.get('idle_max_gpu_util_pct', 10))} )) || block 'GPU no longer idle'
  if grep -Fxq {q(gpu_uuid)} <<< "$procs"; then block 'GPU has compute processes'; fi
else
  (( util <= {int(policy.get('sharing', {}).get('max_util_pct', 20))} )) || block 'GPU busy on recheck'
  exec 8>"/tmp/cluster-gpu-$(id -u)-{gpu_uuid}.allocation.lock"
  flock -n 8 || block 'GPU allocation update in progress'
  leases="/tmp/cluster-gpu-$(id -u)-{gpu_uuid}.leases"
  python3 "$job/gpu_lease.py" register "$leases" {q(gpu_uuid)} "$$" "$job" {card.get('memory_budget_mb', math.ceil(minimum * 1024))} {int(policy.get('sharing', {}).get('max_jobs_per_gpu', 2))} >> "$job/lease.log" 2>&1 || block 'Shared GPU memory reservation unavailable; inspect lease.log'
  lease_paths+=("$leases/$$.json")
  flock -u 8
  exec 8>&-
fi
"""


def launch_script(cfg, plan):
    """Hold a shared/exclusive job lease; stage under a bounded memory reservation."""
    best, policy = plan["allocation"], cfg.get("gpu_selection_policy", {})
    q = shlex.quote
    gpu_uuid = best["gpu_uuid"]
    shared = best.get("shared", False)
    cards = allocation_cards(best)
    minima = plan.get("min_vram_gb_per_gpu") or [plan["min_vram_gb"]]
    checks = "\n".join(_card_launch_checks(card, minimum, policy, 9 + i)
                       for i, (card, minimum) in enumerate(sorted(zip(cards, minima), key=lambda item: item[0]["gpu_uuid"])))
    visible = ",".join(c["gpu_uuid"] for c in cards)
    budgets = [math.ceil(v * 1024) for v in minima]
    reserve_extra = " " + q(json.dumps(budgets)) if len(cards) > 1 else ""
    helper = base64.b64encode(Path(__file__).with_name("gpu_lease.py").read_bytes()).decode()
    staged = ""
    if plan.get("await_inputs"):
        timeout = int(plan.get("reservation_timeout_sec", 180))
        staged = f"deadline=$((SECONDS + {timeout}))\n"
        if plan.get("reservation_python"):
            staged += f"""
{q(plan['reservation_python'])} "$job/gpu_lease.py" reserve "$job" {math.ceil(plan['min_vram_gb'] * 1024)} {timeout}{reserve_extra} > "$job/reservation.log" 2>&1 &
reserve_pid=$!
while [[ ! -f "$job/reservation_active.json" ]]; do
  kill -0 "$reserve_pid" 2>/dev/null || block 'CUDA reservation failed; inspect reservation.log'
  (( SECONDS < deadline )) || block 'CUDA reservation startup timed out'
  sleep 0.25
done
"""
        staged += """
mark WAITING_INPUTS
while [[ ! -f "$job/inputs_ready" ]]; do
  (( SECONDS < deadline )) || block 'Input staging reservation expired'
  sleep 0.25
done
if [[ -n "$reserve_pid" ]]; then wait "$reserve_pid" || block 'CUDA reservation ended before handoff'; reserve_pid=''; fi
"""
        for card, minimum in zip(cards, minima):
            staged += f"""
free=$(nvidia-smi -i {q(card['gpu_uuid'])} --query-gpu=memory.free --format=csv,noheader,nounits) || block 'GPU handoff query failed'
(( free >= {card.get('memory_budget_mb', math.ceil(minimum * 1024))} )) || block 'GPU memory changed during reservation handoff'
"""
    # flock coordinates this user's dispatchers, not external users or a site scheduler.
    worker = f"""#!/usr/bin/env bash
set -uo pipefail
cd {q(plan['workdir'])} || exit 1
job={q(plan['job_dir'])}
mark() {{ printf '%s' "$1" > "$job/status.next"; mv "$job/status.next" "$job/status"; }}
block() {{ printf '%s\\n' "$1" > "$job/dispatch_error"; mark BLOCKED; exit 75; }}
lease_paths=(); reserve_pid=''
cleanup() {{ if [[ -f "$job/allocation_started_at" ]]; then date +%s > "$job/allocation_finished_at"; fi; if [[ -n "$reserve_pid" ]]; then kill "$reserve_pid" 2>/dev/null || true; wait "$reserve_pid" 2>/dev/null || true; fi; for lease in "${{lease_paths[@]}}"; do rm -f "$lease"; done; }}
trap cleanup EXIT
{checks}
export CUDA_VISIBLE_DEVICES={q(visible)}
date +%s > "$job/allocation_started_at"
{staged}
mark RUNNING
date +%s > "$job/compute_started_at"
bash -c {q(plan['command'])} > "$job/stdout.log" 2> "$job/stderr.log"
rc=$?
date +%s > "$job/compute_finished_at"
printf '%s' "$rc" > "$job/exit_code"
if (( rc == 0 )); then mark SUCCEEDED; else mark FAILED; fi
exit "$rc"
"""
    encoded = base64.b64encode(worker.encode()).decode()
    return f"""set -e
umask 077
test -d {q(plan['workdir'])}
command -v flock >/dev/null
command -v base64 >/dev/null
command -v setsid >/dev/null
job={q(plan['job_dir'])}
mkdir -p {q(plan['workdir'].rstrip('/') + '/.cluster-jobs')}
mkdir "$job"
printf %s {q(encoded)} | base64 -d > "$job/worker.sh"
printf %s {q(helper)} | base64 -d > "$job/gpu_lease.py"
printf %s {q(base64.b64encode(json.dumps(plan_identity(plan)).encode()).decode())} | base64 -d > "$job/identity.json"
printf STARTING > "$job/status"
nohup setsid bash "$job/worker.sh" > "$job/launcher.log" 2>&1 < /dev/null &
pid=$!
printf '%s' "$pid" > "$job/pid"
for attempt in {{1..30}}; do
  state=$(cat "$job/status")
  [[ "$state" != STARTING ]] && break
  sleep 0.1
done
printf 'CLUSTER_JOB %s %s\\n' "$pid" "$state"
"""


def launch_job(cfg, plan):
    result = ssh_run(cfg, plan["allocation"]["host"], launch_script(cfg, plan))
    match = re.search(r"^CLUSTER_JOB (\d+) (STARTING|WAITING_INPUTS|RUNNING|BLOCKED|SUCCEEDED|FAILED)$", result.stdout, re.M)
    if result.returncode != 0 or not match:
        raise RuntimeError("Remote launch unconfirmed; inspect the job directory before retrying: " + plan["job_dir"])
    return {**plan, "pid": int(match[1]), "status": match[2]}


def inspect_job(cfg, plan, log_lines=40):
    """A failed connection does not change the computation's recorded state."""
    code = '''import json,os,sys,subprocess,hashlib
from pathlib import Path
p=Path(sys.argv[1]); expected=json.loads(sys.argv[2]); limit=int(sys.argv[3])
def read(name):
    f=p/name
    return f.read_text(errors="replace").strip() if f.exists() else None
identity=read("identity.json")
record={"job_id":expected["job_id"],"job_dir":str(p),"status":"UNKNOWN"}
if identity and json.loads(identity)==expected:
    record["status"]=read("status") or "UNKNOWN"
    record["pid"]=int(read("pid")) if read("pid") else None
    record["exit_code"]=int(read("exit_code")) if read("exit_code") is not None else None
    record["dispatch_error"]=read("dispatch_error")
    if record["status"]=="BLOCKED":
        helper=p/"gpu_lease.py"
        record["reservation_helper_revision"]=hashlib.sha256(helper.read_bytes()).hexdigest() if helper.exists() else None
        failure=read("reservation_error.json")
        record["reservation_error"]=json.loads(failure) if failure else None
        record["reservation_log"]=(read("reservation.log") or "")[-4000:]
    record["timing"]={name:float(read(name)) if read(name) else None for name in
        ("allocation_started_at","allocation_finished_at","compute_started_at","compute_finished_at")}
    if record["status"] in ("RUNNING","STARTING","WAITING_INPUTS"):
        try: os.kill(record["pid"],0)
        except (ProcessLookupError,TypeError):
            groups=subprocess.run(["ps","-eo","pgid=,stat="],capture_output=True,text=True)
            members=[line.split() for line in groups.stdout.splitlines() if len(line.split())==2]
            if record["pid"] and groups.returncode==0 and not any(int(group)==record["pid"] and not state.startswith("Z") for group,state in members):
                record.update(status="FAILED",failure_kind="worker_process_lost",reason="Owned worker and its process group no longer exist; collect partial results before recovery")
            else: record["status"]="UNKNOWN"
    for name in ("stdout.log","stderr.log"):
        f=p/name
        if f.exists():
            with f.open("rb") as stream:
                stream.seek(max(0,f.stat().st_size-65536))
                record[name]=b"\\n".join(stream.read().splitlines()[-limit:]).decode(errors="replace")
        else: record[name]=""
else: record["reason"]="Remote job identity is absent or mismatched; do not relaunch"
print(json.dumps(record))
'''
    identity = plan_identity(plan)
    command = "python3 -c " + shlex.quote(code) + " " + " ".join(map(shlex.quote,
        [plan["job_dir"], json.dumps(identity), str(log_lines)]))
    try:
        result = ssh_run(cfg, plan["allocation"]["host"], command)
        if result.returncode:
            return {"status": "UNREACHABLE", "error": result.stderr.strip()[-1500:]}
        return {**json.loads(result.stdout), "last_checked_at": datetime.now(timezone.utc).isoformat()}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"status": "UNREACHABLE", "error": str(exc)}


def collect_job(cfg, plan, destination, artifacts=(), *, require_artifacts=True):
    """Collect declared files and logs only, preserving relative paths and bytes."""
    destination = Path(destination).resolve()
    files = {"job/" + name: plan["job_dir"] + "/" + name for name in
             ("identity.json", "status", "pid", "exit_code", "stdout.log", "stderr.log", "dispatch_error",
              "lease.log", "reservation.log", "reservation_active.json", "reservation_released.json", "reservation_error.json",
              "allocation_started_at", "allocation_finished_at", "compute_started_at", "compute_finished_at")}
    for relative in artifacts:
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError("Artifacts must be relative to the remote workdir")
        files["artifacts/" + relative] = plan["workdir"].rstrip("/") + "/" + relative
    # The transport is text; base64 preserves arbitrary binary scientific artifacts.
    code = '''import base64,io,json,sys,tarfile
from pathlib import Path
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode="w:gz") as archive:
    for relative,source in json.loads(sys.argv[1]).items():
        p=Path(source)
        if p.is_file(): archive.add(str(p),arcname=relative,recursive=False)
print(base64.b64encode(buf.getvalue()).decode())
'''
    result = ssh_run(cfg, plan["allocation"]["host"], "python3 -c " + shlex.quote(code) + " " + shlex.quote(json.dumps(files)))
    if result.returncode:
        raise RuntimeError("Result transfer failed; original job is retained: " + result.stderr[-1500:])
    collected = []
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(result.stdout)), mode="r:gz") as archive:
        for member in archive:
            if member.name not in files or not member.isfile():
                raise ValueError("Unexpected member in remote artifact archive")
            local = destination / member.name
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(archive.extractfile(member).read())
            collected.append(str(local))
    missing = [name for name in artifacts if not (destination / "artifacts" / name).is_file()]
    if missing and require_artifacts:
        raise ValueError("Declared artifacts are not yet present: " + ", ".join(missing))
    return collected


def cancel_job(cfg, plan):
    """Terminate only the verified process group created for this exact job."""
    current = inspect_job(cfg, plan)
    if current["status"] in {"SUCCEEDED", "FAILED", "BLOCKED", "CANCELLED"}:
        return current
    if current["status"] not in {"RUNNING", "STARTING", "WAITING_INPUTS"}:
        raise RuntimeError("Cannot cancel an unverified or unreachable job")
    pid = int(current["pid"])
    command = f'''set -e
job={shlex.quote(plan['job_dir'])}
pid={pid}
cmd=$(tr '\\0' ' ' < /proc/$pid/cmdline)
[[ "$cmd" == *"$job/worker.sh"* ]] || exit 76
pgid=$(ps -o pgid= -p "$pid" | tr -d ' ')
[[ "$pgid" = "$pid" ]] || exit 77
kill -TERM -- "-$pgid"
printf CANCELLED > "$job/status"
'''
    result = ssh_run(cfg, plan["allocation"]["host"], command)
    if result.returncode:
        raise RuntimeError("Job identity changed; no unrelated process was terminated")
    return {**current, "status": "CANCELLED"}


def main():
    parser = argparse.ArgumentParser(description="Portable SSH GPU cluster monitor and dispatcher")
    sub = parser.add_subparsers(dest="action", required=True)
    discovery = sub.add_parser("discover", help="List concrete SSH Host aliases without connecting")
    discovery.add_argument("--ssh-config", type=Path, default=Path.home() / ".ssh/config")
    discovery.add_argument("--pattern", default="*", help="SSH alias glob; defaults to all concrete aliases")
    for action in ("probe", "serve", "verify-shared-fs", "dispatch", "status", "collect", "cancel"):
        p = sub.add_parser(action)
        p.add_argument("--config", type=Path, help="Cluster YAML; required unless --mock")
        p.add_argument("--mock", action="store_true", help="Explicitly use labeled offline demo data")
        if action in ("status", "collect", "cancel"):
            p.add_argument("--job-file", type=Path, required=True, help="Saved real dispatch result/plan JSON")
        if action == "collect":
            p.add_argument("--destination", type=Path, required=True)
            p.add_argument("--artifact", action="append", default=[])
        if action in ("probe", "serve", "dispatch"):
            p.add_argument("--min-vram-gb", type=float)
        if action in ("probe", "serve", "dispatch"):
            p.add_argument("--output-dir", type=Path)
        if action == "probe":
            p.add_argument("--out-json", type=Path, help="Legacy explicit snapshot path")
            p.add_argument("--out-html", type=Path, help="Legacy explicit snapshot path")
        if action == "serve":
            p.add_argument("--port", type=int)
        if action == "verify-shared-fs":
            p.add_argument("--test-path", required=True)
        if action == "dispatch":
            p.add_argument("--workdir", required=True)
            p.add_argument("--job-id", required=True)
            p.add_argument("--cmd", required=True)
            p.add_argument("--min-vram-per-gpu-gb", dest="min_vram_gb_per_gpu",
                           type=lambda value: [float(v) for v in value.split(",")],
                           help="Same-node card budgets, e.g. 20,20; never an automatically divided total")
            mode = p.add_mutually_exclusive_group()
            mode.add_argument("--execute", action="store_true", help="Actually start the requested job")
            mode.add_argument("--dry-run", action="store_true", help="Plan only (default)")
    args = parser.parse_args()
    try:
        if args.action == "discover":
            print(json.dumps(discover_ssh_aliases(args.ssh_config, args.pattern), indent=2))
            return
        if not args.mock and args.config is None:
            parser.error("--config is required for live operations")
        cfg = {"cluster_name": "DEMO GPU Cluster"} if args.mock else load_config(args.config)
        if args.action in ("status", "collect", "cancel"):
            if args.mock:
                parser.error("Real job operations cannot use mock state")
            plan = json.loads(args.job_file.read_text())
            if args.action == "status":
                result = inspect_job(cfg, plan)
            elif args.action == "cancel":
                result = cancel_job(cfg, plan)
            else:
                result = collect_job(cfg, plan, args.destination, args.artifact)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return
        if args.action == "verify-shared-fs":
            result = verify_shared_filesystem_across_nodes(args.config, args.test_path, args.mock)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            if not result["is_globally_shared"]:
                raise SystemExit(2)
            return
        output = args.output_dir
        if output is None and cfg.get("dashboard", {}).get("output_dir"):
            output = Path(cfg["dashboard"]["output_dir"]).expanduser()
            if not output.is_absolute():
                output = args.config.resolve().parent / output
        monitor = ClusterMonitor(cfg, output, args.mock, args.min_vram_gb)
        if args.action == "dispatch":
            if args.mock and args.execute:
                parser.error("Mock state cannot be used to execute jobs")
            monitor.refresh()
            plan = dispatch_plan(cfg, monitor.nodes, args)
            result = launch_job(cfg, plan) if args.execute else plan
            print(json.dumps(result, indent=2, ensure_ascii=False))
            if result["status"] in ("BLOCKED", "FAILED"):
                raise SystemExit(2)
            return
        if args.action == "probe":
            state = monitor.refresh()
            if args.out_json:
                atomic_write(args.out_json, json.dumps(state, indent=2, ensure_ascii=False))
            if args.out_html:
                atomic_write(args.out_html, dashboard_html(state))
            print(json.dumps(state, indent=2, ensure_ascii=False))
        else:
            port = args.port if args.port is not None else cfg.get("dashboard", {}).get("port", 8765)
            server = make_server(monitor, port)
            print(f"Dashboard: http://127.0.0.1:{server.server_port}/", flush=True)
            print("Refresh runs a new SSH probe. Stop with Ctrl-C.", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"[ERROR] {exc}\n")


if __name__ == "__main__":
    main()
