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
from tests._dashboard_helpers import _post_json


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
