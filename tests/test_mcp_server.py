"""End-to-end stdio JSON-RPC 2.0 MCP server tests verifying all 10 tools and Horon guard integration."""
from __future__ import annotations

import io
import json
from pathlib import Path

from src.core import FlywheelStore
from src.mcp_server import TOOL_DEFINITIONS, run_stdio_server
from src.memory import MemoryStore, bootstrap_protein_memory


def _rpc_roundtrip(project: Path, messages: list[dict]) -> list[dict]:
    in_buf = io.StringIO("\n".join(json.dumps(m) for m in messages) + "\n")
    out_buf = io.StringIO()
    run_stdio_server(project, in_stream=in_buf, out_stream=out_buf)
    return [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]


def test_mcp_stdio_protocol_all_10_tools_and_horon_guard(tmp_path: Path):
    fw_root = tmp_path / "runs/_flywheel"
    store = FlywheelStore(fw_root / "flywheel.sqlite")
    mem = MemoryStore(fw_root / "memory.sqlite")
    bootstrap_protein_memory(mem)

    store.upsert_target("EGFR", molecule_type="VHH", len_min=100, len_max=150, construct_sha256="x", shared_dir=str(tmp_path), ctrl_ipsae_min=0.3588, calibrated_vram_gb=19.0)
    store.upsert_target("TFR1", molecule_type="VHH", len_min=100, len_max=150, construct_sha256="x", shared_dir=str(tmp_path), ctrl_ipsae_min=0.1489, calibrated_vram_gb=21.5)
    store.create_arm("EGFR-partial-v8", target_id="EGFR", epitope_id="E1", engine_mode="PARTIAL_DIFFUSION", recipe={})
    store.create_arm("TFR1-partial-v8", target_id="TFR1", epitope_id="E1", engine_mode="PARTIAL_DIFFUSION", recipe={})

    vhh = (
        "EVQLLESGGGLVQPGGSLRLSCAASGSIGSSIGFSWWRQAPGKGREWVSTILLGTGQTKYADSVKGRFTIS"
        "RDNSKNTLYLQMNSLRAEDTAVYYCAAWRVKRVSLSGSGNYRLKLEATWGQGTLVTVSS"
    )
    store.record_candidate("EGFR-seed-01", target_id="EGFR", arm_id="EGFR-partial-v8", parent_backbone_id="EGFR-seed-01", cluster_id="EGFR-C01", sequence=vhh, t0_pass=True, retention_tier="L0_KEEP")
    store.record_prediction("p1", candidate_id="EGFR-seed-01", protocol_digest="proto", seed=42, tier="T2", ipsae_min=0.58)

    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "research_status", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "top_elites", "arguments": {"target_id": "EGFR"}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "verify_candidate", "arguments": {"target_id": "EGFR", "candidate_id": "EGFR-seed-01"}}},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "memory_recall", "arguments": {"query": "TFR1 OOM", "offline": True}}},
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "submit_batch", "arguments": {"target_id": "TFR1", "arm_id": "TFR1-partial-v8", "kind": "ESMFOLD2_SCORE", "requested_vram_gb": 16.0}}},
        {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "submit_batch", "arguments": {"target_id": "TFR1", "arm_id": "TFR1-partial-v8", "kind": "ESMFOLD2_SCORE", "requested_vram_gb": 22.0, "esmc_offload": True}}},
        {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "memory_upsert", "arguments": {"name": "principle_test_egfr", "when_to_read": "EGFR 精修时", "content": "RFD4 t=0.03 有效"}}},
        {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "rsi_online_step", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "wiki_write", "arguments": {"path": "01_targets/TFR1.md", "title": "TFR1 MCP Note", "content": "TFR1 dimer requires esmc_offload."}}},
        {"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "wiki_query", "arguments": {"query": "TFR1 esmc_offload", "offline": True}}},
        {"jsonrpc": "2.0", "id": 13, "method": "tools/call", "params": {"name": "evolution_review", "arguments": {"action": "list_reviews"}}},
    ]

    resps = {r["id"]: r for r in _rpc_roundtrip(tmp_path, reqs)}
    assert resps[1]["result"]["serverInfo"]["name"] == "protein-design"
    listed_names = [t["name"] for t in resps[2]["result"]["tools"]]
    assert len(listed_names) == len(TOOL_DEFINITIONS) == 13

    status_payload = json.loads(resps[3]["result"]["content"][0]["text"])
    assert status_payload["counts"]["candidates"] == 1
    assert status_payload["memory"]["active_guards"] == 3
    assert isinstance(status_payload.get("cluster"), dict)
    assert {"hub_reachable", "total_gpus", "free_eligible_gpus", "ready_envs", "pools"} <= set(status_payload["cluster"])

    elites_payload = json.loads(resps[4]["result"]["content"][0]["text"])
    assert elites_payload["elites"][0]["candidate_id"] == "EGFR-seed-01"

    ver_payload = json.loads(resps[5]["result"]["content"][0]["text"])
    assert ver_payload["g0_hard_pass"] is True

    recall_payload = json.loads(resps[6]["result"]["content"][0]["text"])
    assert recall_payload["hits"][0]["name"] == "guard_tfr1_oom_offload"

    # Req 7: blocked by Horon TFR1 OOM guard!
    assert resps[7]["result"]["isError"] is True
    blocked_payload = json.loads(resps[7]["result"]["content"][0]["text"])
    assert blocked_payload["blocked_by_horon_guard"] is True

    # Req 8: sensor lit by esmc_offload=True & 22G -> allowed and queued!
    assert resps[8]["result"]["isError"] is False
    ok_job = json.loads(resps[8]["result"]["content"][0]["text"])
    assert ok_job["ok"] is True and ok_job["requested_vram_gb"] == 22.0

    # Req 9..13 succeeded
    assert json.loads(resps[9]["result"]["content"][0]["text"])["ok"] is True
    assert "telemetry_snap_id" in json.loads(resps[10]["result"]["content"][0]["text"])
    assert json.loads(resps[11]["result"]["content"][0]["text"])["ok"] is True
    assert len(json.loads(resps[12]["result"]["content"][0]["text"])["hits"]) >= 1
    assert "reviews" in json.loads(resps[13]["result"]["content"][0]["text"])
