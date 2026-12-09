"""Tests for unified configs/local/settings.yaml loader, saver, and dashboard /api/settings endpoints."""
from __future__ import annotations

import json
from pathlib import Path
import threading
import urllib.error
import urllib.request

import pytest
import yaml

from src.core.config import load_local_settings, public_local_settings, save_local_settings
from src.dashboard.server import create_dashboard_server
from src.memory.jev import load_jev_config


def test_unified_settings_defaults_and_preserves_private_env_file(tmp_path: Path):
    # Defaults when configs/local/settings.yaml does not exist
    pub = public_local_settings(tmp_path)
    assert pub["compute_hub_url"] == "http://127.0.0.1:8771"
    assert pub["worker_max_concurrent"] == 4
    assert pub["worker_interval_sec"] == 15.0
    assert pub["director_cooldown_minutes"] == 0
    assert pub["director_max_runs_per_day"] == 48
    assert pub["jev_enabled"] is True
    assert pub["jev_model"] == "typesafe/jev-preview"
    assert pub["has_env_file"] is False
    assert "env_file" not in pub
    assert "api_key" not in pub

    # Seed legacy memory_jev.yaml with private env_file
    local_dir = tmp_path / "configs/local"
    local_dir.mkdir(parents=True)
    (local_dir / "memory_jev.yaml").write_text(
        'enabled: true\nenv_file: "/tmp/private_decisions.env"\nmodel: "typesafe/jev-preview"\n',
        encoding="utf-8",
    )

    # Save non-secret knobs via save_local_settings -> preserves env_file on disk, never exposes it
    saved = save_local_settings(
        tmp_path,
        {
            "compute_hub_url": "http://127.0.0.1:8888/",
            "worker_max_concurrent": 6,
            "worker_interval_sec": 20,
            "jev_enabled": False,
            "jev_base_url": "http://127.0.0.1:8000/v1/",
            "jev_model": "typesafe/jev-preview",
            "env_file": "/etc/passwd",  # ignored!
            "api_key": "should-not-write",  # ignored!
        },
    )
    assert saved["compute_hub_url"] == "http://127.0.0.1:8888"
    assert saved["worker_max_concurrent"] == 6
    assert saved["worker_interval_sec"] == 20.0
    assert saved["jev_enabled"] is False
    assert saved["has_env_file"] is True
    assert "env_file" not in saved
    assert "api_key" not in saved

    disk = yaml.safe_load((local_dir / "settings.yaml").read_text(encoding="utf-8"))
    assert disk["memory_jev"]["env_file"] == "/tmp/private_decisions.env"
    assert "api_key" not in disk["memory_jev"]

    # load_jev_config picks up unified settings.yaml cleanly
    jcfg = load_jev_config(tmp_path)
    assert jcfg.enabled is False
    assert jcfg.base_url == "http://127.0.0.1:8000/v1"
    assert jcfg.model == "typesafe/jev-preview"

    # Full loader reflects saved values
    full = load_local_settings(tmp_path)
    assert full["worker"]["max_concurrent"] == 6
    assert full["worker"]["interval_sec"] == 20.0


def test_save_local_settings_validation_rejects_bad_inputs(tmp_path: Path):
    with pytest.raises(ValueError):
        save_local_settings(tmp_path, {"compute_hub_url": "file:///etc/passwd"})
    with pytest.raises(ValueError):
        save_local_settings(tmp_path, {"worker_max_concurrent": 99})
    with pytest.raises(ValueError):
        save_local_settings(tmp_path, {"worker_interval_sec": 0.5})
    with pytest.raises(ValueError):
        save_local_settings(tmp_path, {"jev_model": ""})


def test_dashboard_settings_http_get_and_post(tmp_path: Path):
    srv = create_dashboard_server(tmp_path, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/api/health", timeout=5) as hresp:
            csrf_tok = json.loads(hresp.read().decode("utf-8"))["csrf_token"]
        with urllib.request.urlopen(f"{base}/api/settings", timeout=5) as resp:
            assert resp.status == 200
            initial = json.loads(resp.read().decode("utf-8"))
            assert initial["worker_max_concurrent"] == 4

        req = urllib.request.Request(
            f"{base}/api/settings",
            data=json.dumps({"worker_max_concurrent": 8, "worker_interval_sec": 12}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Studio-Token": csrf_tok},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            updated = json.loads(resp.read().decode("utf-8"))
            assert updated["worker_max_concurrent"] == 8
            assert updated["worker_interval_sec"] == 12.0

        # Invalid URL returns 400
        bad_req = urllib.request.Request(
            f"{base}/api/settings",
            data=json.dumps({"compute_hub_url": "ftp://bad"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Studio-Token": csrf_tok},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req, timeout=5)
        assert exc_info.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()


def test_worker_hot_reloads_max_concurrent_and_interval_from_settings(tmp_path: Path):
    from types import SimpleNamespace
    from src.cli import _sync_worker_runtime_settings
    from src.worker.runner import RunnerConfig

    save_local_settings(tmp_path, {"worker_max_concurrent": 16, "worker_interval_sec": 15.0})
    fake_runner = SimpleNamespace(config=RunnerConfig(root_dir=tmp_path / "runs/_flywheel", max_concurrent=16))

    # User lowers max_concurrent to 8 in settings.yaml -> picked up immediately on next cycle
    save_local_settings(tmp_path, {"worker_max_concurrent": 8, "worker_interval_sec": 10.0})
    new_iv, changes = _sync_worker_runtime_settings(
        tmp_path,
        fake_runner,  # type: ignore[arg-type]
        cli_max_concurrent=None,
        cli_interval_sec=None,
        cur_interval_sec=15.0,
    )
    assert fake_runner.config.max_concurrent == 8
    assert new_iv == 10.0
    assert changes == {
        "max_concurrent": {"old": 16, "new": 8},
        "interval_sec": {"old": 15.0, "new": 10.0},
    }

    # Explicit CLI overrides must not be overwritten by settings.yaml
    save_local_settings(tmp_path, {"worker_max_concurrent": 4, "worker_interval_sec": 30.0})
    new_iv2, changes2 = _sync_worker_runtime_settings(
        tmp_path,
        fake_runner,  # type: ignore[arg-type]
        cli_max_concurrent=8,
        cli_interval_sec=10.0,
        cur_interval_sec=10.0,
    )
    assert fake_runner.config.max_concurrent == 8
    assert new_iv2 == 10.0
    assert changes2 is None
