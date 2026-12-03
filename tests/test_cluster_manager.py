"""Offline behavior checks; no real SSH or password reads."""
import argparse
import http.client
import json
import os
from pathlib import Path
import shutil
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "src/compute"
sys.path.insert(0, str(SCRIPTS))
import src.compute.ssh_cluster as cluster

TEST_OUTPUT = Path(tempfile.gettempdir()) / "protein_design_cluster_test"
TEST_OUTPUT.mkdir(parents=True, exist_ok=True)

SAMPLE = """---GPU_CARDS---
0, GPU-test-123, Test GPU, 12, 24576, 0, 35, 24241
---GPU_PROCS---
---PROBE_OK---
"""


class ClusterTests(unittest.TestCase):
    def test_missing_config_is_not_demo(self):
        with self.assertRaises(FileNotFoundError):
            cluster.probe_cluster_from_config(TEST_OUTPUT / "absent.yaml")

    def test_ssh_alias_settings_are_preserved(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as folder:
            password = Path(folder) / "test.pass"
            password.touch()
            cmd = cluster.build_ssh_base_cmd("gpu-alias", password_file=str(password))
            self.assertEqual(cmd[0], "ssh")
            self.assertEqual(cmd[-1], "gpu-alias")
            self.assertNotIn("-p", cmd)
            self.assertNotIn("-J", cmd)
            self.assertFalse(any("ControlPath" in value for value in cmd))

    def test_environment_auth_does_not_mutate_process_environment(self):
        with patch.dict(os.environ, {"CLUSTER_TEST_PASS": "offline-test"}, clear=True):
            with patch.object(cluster.subprocess, "run") as run:
                cluster.ssh_run({"auth": {"password_env_var": "CLUSTER_TEST_PASS"}}, "alias", "true")
                self.assertEqual(run.call_args.kwargs["env"]["SSHPASS"], "offline-test")
                self.assertNotIn("SSHPASS", os.environ)

    def test_discovery_filters_concrete_aliases_and_includes(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as folder:
            path = Path(folder)
            (path / "extra").write_text("Host rtai-node-94\n HostName example\n")
            (path / "config").write_text(f"Include {path / 'extra'}\nHost rtai-jump\nHost rtai-node-*\nHost rtai-node-2 rtai-node-1\n")
            self.assertEqual(cluster.discover_ssh_aliases(path / "config", "rtai-node-*"),
                             ["rtai-node-1", "rtai-node-2", "rtai-node-94"])

    def test_probe_failure_never_yields_idle_gpu(self):
        node = {"name": "gpu", "host": "alias"}
        for result in (subprocess.CompletedProcess([], 1, SAMPLE, "process query failed"),
                       subprocess.CompletedProcess([], 0, SAMPLE.replace("---PROBE_OK---", ""), ""),
                       subprocess.CompletedProcess([], 0, SAMPLE.replace("12, 24576", "[N/A], 24576"), "")):
            with self.subTest(result=result), patch.object(cluster, "ssh_run", return_value=result):
                state = cluster.probe_node({}, node)
                self.assertTrue(state.error)
                self.assertIsNone(cluster.select_best_idle_gpu([state], 1))

    def test_na_process_memory_preserves_busy_pid(self):
        result = subprocess.CompletedProcess([], 0, SAMPLE.replace("---PROBE_OK---", "GPU-test-123, 42, python, [N/A]\n---PROBE_OK---"), "")
        with patch.object(cluster, "ssh_run", return_value=result):
            node = cluster.probe_node({}, {"name": "gpu", "host": "alias"})
        self.assertEqual(node.gpus[0].processes[0].pid, 42)
        self.assertEqual(node.gpus[0].status, "PARTIAL")
        self.assertIsNone(cluster.select_best_idle_gpu([node], 1))

    def test_monitoring_needs_no_project_shared_path(self):
        with patch.object(cluster, "ssh_run", return_value=subprocess.CompletedProcess([], 0, SAMPLE, "")):
            node = cluster.probe_node({}, {"name": "gpu", "host": "alias"})
        self.assertIsNone(node.shared_fs_mounted)
        self.assertEqual(cluster.select_best_idle_gpu([node], 20)["gpu_index"], 0)
        self.assertIsNone(cluster.select_best_idle_gpu([node], 25))
        self.assertEqual(node.gpus[0].status, "FREE")

    def test_idle_but_reboot_required_gpu_is_not_dispatchable(self):
        health = "---GPU_HEALTH---\n<nvidia_smi_log><gpu><uuid>GPU-test-123</uuid><gpu_recovery_action>Reboot</gpu_recovery_action></gpu></nvidia_smi_log>"
        with patch.object(cluster, "ssh_run", return_value=subprocess.CompletedProcess([], 0, SAMPLE + health, "")):
            node = cluster.probe_node({}, {"name": "gpu", "host": "alias"})
        self.assertEqual(node.gpus[0].status, "UNHEALTHY")
        self.assertEqual(node.gpus[0].recovery_action, "Reboot")
        self.assertIsNone(cluster.select_best_idle_gpu([node], 1))

    def test_driver_free_memory_excludes_driver_reserved_bytes(self):
        with patch.object(cluster, 'ssh_run', return_value=subprocess.CompletedProcess([],0,SAMPLE,'')):
            node = cluster.probe_node({}, {'name':'gpu','host':'alias'})
        self.assertEqual(node.gpus[0].free_vram_mb,24241)
        self.assertIsNone(cluster.select_best_idle_gpu([node],23.75))
        self.assertIsNotNone(cluster.select_best_idle_gpu([node],23.5))

    def test_shared_selection_uses_trend_headroom_and_existing_reservations(self):
        gpu = cluster.GPUCardState(0, "test", 1000, 24576, 0, 30, "PARTIAL", uuid="GPU-shared")
        node = cluster.NodeState("test", "test", True, gpus=[gpu])
        self.assertIsNone(cluster.select_best_idle_gpu([node], 4, True))
        gpu.recent_samples = [{"at": t, "util_pct": 0} for t in (0, 10, 20)]
        chosen = cluster.select_best_idle_gpu([node], 4, True)
        self.assertTrue(chosen["shared"])
        self.assertEqual(chosen["memory_budget_mb"], 5530)
        gpu.reserved_vram_mb = 19000
        self.assertIsNone(cluster.select_best_idle_gpu([node], 4, True))
        gpu.reserved_vram_mb = 0
        gpu.recent_samples[1]["util_pct"] = 85
        self.assertIsNone(cluster.select_best_idle_gpu([node], 4, True))
        gpu.recent_samples[1]["util_pct"] = 0
        gpu.status = "UNHEALTHY"
        self.assertIsNone(cluster.select_best_idle_gpu([node], 4, True))

    def test_reconnect_recovers_same_job_and_collects_binary_artifacts(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as folder:
            root = Path(folder)
            job = root / ".cluster-jobs/test-job"
            job.mkdir(parents=True)
            identity = {"job_id": "test-job", "gpu_uuid": "GPU-test-123", "job_dir": str(job)}
            (job / "identity.json").write_text(json.dumps(identity))
            (job / "status").write_text("SUCCEEDED")
            (job / "pid").write_text("12345")
            (job / "exit_code").write_text("0")
            (job / "stdout.log").write_text("real artifact recorded\n")
            payload = bytes(range(256)) * 8
            (root / "result.bin").write_bytes(payload)
            plan = {"job_id": "test-job", "job_dir": str(job), "workdir": str(root),
                    "allocation": {"host": "local-fixture", "gpu_uuid": "GPU-test-123"}}
            with patch.object(cluster, "ssh_run", side_effect=subprocess.TimeoutExpired("ssh", 1)):
                self.assertEqual(cluster.inspect_job({}, plan)["status"], "UNREACHABLE")
            def local_transport(cfg, host, command):
                return subprocess.run(["bash", "-c", command], capture_output=True, text=True)
            with patch.object(cluster, "ssh_run", side_effect=local_transport):
                self.assertEqual(cluster.inspect_job({}, plan)["status"], "SUCCEEDED")
                cluster.collect_job({}, plan, root / "collected", ["result.bin"])
            self.assertEqual((root / "collected/artifacts/result.bin").read_bytes(), payload)
            self.assertEqual((job / "status").read_text(), "SUCCEEDED")
            with patch.object(cluster, "ssh_run", side_effect=local_transport):
                cluster.collect_job({}, plan, root / "partial", ["result.bin", "not-produced.bin"], require_artifacts=False)
                with self.assertRaisesRegex(ValueError, "not yet present"):
                    cluster.collect_job({}, plan, root / "strict", ["result.bin", "not-produced.bin"])
            self.assertEqual((root / "partial/artifacts/result.bin").read_bytes(), payload)

    def test_restart_reuses_trend_but_requires_fresh_probe_for_shared_dispatch(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as folder:
            output = Path(folder)
            cfg = {"gpu_selection_policy": {"allow_partial_gpu_if_vram_sufficient": True}}
            gpu = cluster.GPUCardState(0, "test", 1024, 24576, 0, 30, "PARTIAL", uuid="GPU-shared")
            node = cluster.NodeState("test", "test", True, gpus=[gpu])
            with patch.object(cluster, "probe_cluster", return_value=[node]), patch.object(cluster.time, "time", side_effect=[100, 111, 122]):
                for _ in range(3):
                    monitor = cluster.ClusterMonitor(cfg, output, min_vram=1)
                    monitor.refresh()
            args = argparse.Namespace(min_vram_gb=1, workdir="/work", job_id="shared", cmd="true")
            self.assertTrue(cluster.dispatch_plan(cfg, monitor.nodes, args)["allocation"]["shared"])
            gpu.util_pct, gpu.status = 100, "BUSY"
            with patch.object(cluster, "probe_cluster", return_value=[node]), patch.object(cluster.time, "time", return_value=133):
                monitor.refresh()
            self.assertIsNone(monitor.state["recommended_allocation"])

    def test_shared_fs_missing_node_fails_and_cleans_up(self):
        cfg = {"nodes": [{"name": "a", "host": "a"}, {"name": "b", "host": "b"}]}
        results = [subprocess.CompletedProcess([], 0, "", ""),
                   subprocess.TimeoutExpired("ssh", 1), subprocess.CompletedProcess([], 0, "", "")]
        with patch.object(cluster, "load_config", return_value=cfg), patch.object(cluster, "ssh_run", side_effect=results) as run:
            result = cluster.verify_shared_filesystem_across_nodes(Path("unused"), "/shared")
        self.assertFalse(result["is_globally_shared"])
        self.assertEqual(result["node_results"]["b"], "UNREACHABLE")
        self.assertTrue(run.call_args.args[2].startswith("rm -f "))

    def test_dashboard_refresh_collects_new_data_and_rejects_other_origins(self):
        monitor = cluster.ClusterMonitor({}, mock=True)
        server = cluster.make_server(monitor, 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            connection.request("POST", "/api/refresh", headers={"Origin": "http://elsewhere.invalid", "X-Cluster-Refresh": "1"})
            response = connection.getresponse(); response.read()
            self.assertEqual(response.status, 403)
            headers = {"Origin": f"http://127.0.0.1:{server.server_port}", "X-Cluster-Refresh": "1"}
            with patch.object(cluster, "probe_cluster", wraps=cluster.probe_cluster) as probe:
                for _ in range(2):
                    connection.request("POST", "/api/refresh", headers=headers)
                    response = connection.getresponse()
                    self.assertEqual(response.status, 200)
                    payload = json.loads(response.read())
                    self.assertTrue(payload["mock"])
                    self.assertIsNotNone(payload["updated_at"])
                self.assertEqual(probe.call_count, 2)
        finally:
            connection.close(); server.shutdown(); server.server_close(); thread.join()

    def test_refresh_lock_and_failure_preserve_old_snapshot(self):
        monitor = cluster.ClusterMonitor({}, mock=True)
        initial = monitor.refresh()
        with patch.object(cluster, "probe_cluster", side_effect=OSError("offline")):
            with self.assertRaises(OSError):
                monitor.refresh()
        self.assertIs(monitor.state, initial)
        with monitor.lock, self.assertRaises(RuntimeError):
            monitor.refresh()

    def test_remote_markup_cannot_close_embedded_data_script(self):
        html = cluster.dashboard_html({"nodes": [], "cluster_name": "</script><script>bad</script>"})
        self.assertNotIn("</script><script>bad", html)
        self.assertIn("\\u003c/script>", html)

    def test_standalone_skill_and_mock_dispatch_do_not_need_project_imports(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as folder:
            snapshot = Path(folder) / "snapshot"
            monitor = cluster.ClusterMonitor({}, output_dir=snapshot, mock=True)
            state = monitor.refresh()
            self.assertTrue(state["mock"])
            self.assertTrue((snapshot / "cluster_dashboard.html").is_file())
            args = argparse.Namespace(workdir="/work", job_id="test", cmd="true", min_vram_gb=1, allow_shared=True)
            plan = cluster.dispatch_plan({}, monitor.nodes, args)
            self.assertEqual(plan["status"], "PLANNED")

    def test_local_worker_rechecks_gpu_and_holds_lock_until_completion(self):
        # Exercise the real generated Bash launcher with fake metrics and an OS lock.
        # All local artifacts, including lock files, stay under this validation run.
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as folder:
            path = Path(folder)
            binaries = path / "bin"
            binaries.mkdir()
            (binaries / "flock").write_text(f"#!{sys.executable}\nimport fcntl,sys\ntry: fcntl.flock(int(sys.argv[-1]),fcntl.LOCK_EX|fcntl.LOCK_NB)\nexcept BlockingIOError: sys.exit(1)\n")
            (binaries / "setsid").write_text(f"#!{sys.executable}\nimport os,sys\nos.setsid()\nos.execvp(sys.argv[1],sys.argv[1:])\n")
            (binaries / "nvidia-smi").write_text("#!/bin/bash\ncase \"$*\" in\n*--query-gpu=*) echo '0, 24576, 0';;\n*--query-compute-apps=*) if [[ ${FAKE_BUSY:-0} == 1 ]]; then echo GPU-test-lock; fi;;\nesac\n")
            for executable in binaries.iterdir():
                executable.chmod(0o755)
            env = {**os.environ, "PATH": str(binaries) + os.pathsep + os.environ["PATH"]}
            node = cluster.NodeState("test", "test", True, gpus=[
                cluster.GPUCardState(0, "test", 0, 24576, 0, 30, "FREE", uuid="GPU-test-lock")])

            def launch(job_id, command, busy=False):
                args = argparse.Namespace(min_vram_gb=20, workdir=folder, job_id=job_id, cmd=command)
                plan = cluster.dispatch_plan({}, [node], args)
                script = cluster.launch_script({}, plan).replace('"/tmp/cluster-gpu-', '"' + folder + '/cluster-gpu-')
                result = subprocess.run(["bash", "-s"], input=script, text=True, capture_output=True,
                                        env={**env, "FAKE_BUSY": "1" if busy else "0"}, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                return Path(plan["job_dir"]), result.stdout

            def wait_status(job, expected):
                deadline = time.monotonic() + 15
                while time.monotonic() < deadline:
                    status = (job / "status").read_text().strip()
                    if status == expected:
                        return
                    time.sleep(.05)
                self.assertEqual((job / "status").read_text().strip(), expected)

            release = path / "release"
            job, response = launch("first", 'printf %s "$CUDA_VISIBLE_DEVICES"; while [ ! -f ' + shlex.quote(str(release)) + ' ]; do sleep .05; done')
            try:
                # The launcher may acknowledge STARTING before the worker acquires
                # its lock. Assert the real state before exercising the second job.
                wait_status(job, "RUNNING")
                denied, response = launch("second", "echo should-not-run")
                wait_status(denied, "BLOCKED")
                self.assertFalse((denied / "stdout.log").exists())
            finally:
                release.touch()
                # Keep the release file alive until the owned test worker exits,
                # including when an assertion fails before normal completion.
                deadline = time.monotonic() + 15
                while (job / "status").read_text().strip() in {"STARTING", "RUNNING"} and time.monotonic() < deadline:
                    time.sleep(.05)
            self.assertEqual((job / "status").read_text(), "SUCCEEDED")
            self.assertEqual((job / "exit_code").read_text(), "0")
            self.assertEqual((job / "stdout.log").read_text(), "GPU-test-lock")
            denied, response = launch("busy-on-recheck", "echo should-not-run", busy=True)
            wait_status(denied, "BLOCKED")
            self.assertFalse((denied / "stdout.log").exists())
            failed, response = launch("failure", "exit 7")
            deadline = time.monotonic() + 15
            while (failed / "status").read_text() in {"STARTING", "RUNNING"} and time.monotonic() < deadline:
                time.sleep(.05)
            self.assertEqual((failed / "status").read_text(), "FAILED")
            self.assertEqual((failed / "exit_code").read_text(), "7")


if __name__ == "__main__":
    unittest.main()
