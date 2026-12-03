"""Unit tests for Horon SQLite cognitive harness, redstone tool guards, ACE counters, and SAG2-JEV recall."""
from __future__ import annotations

from pathlib import Path

from src.memory import (
    JevConfig,
    JevUnavailableError,
    MemoryStore,
    bootstrap_protein_memory,
    evaluate_tool_guard,
    load_jev_config,
    process_sensor_event,
    recall_sag2,
    reset_sensors,
)


def test_horon_concepts_transitions_and_ace_retirement(tmp_path: Path):
    store = MemoryStore(tmp_path / "memory.sqlite")
    a = store.upsert_concept(
        "recipe_glp1r_t003",
        kind="recipe",
        role="plain",
        target_id="GLP1R",
        when_to_read="优化 GLP1R 高分 VHH 骨架时阅读",
        content="小步长 t=0.03 RFD4 partial diffusion 配 9 MPNN。",
        tags=["glp1r", "rfd4"],
    )
    b = store.upsert_concept(
        "principle_glp1r_cdr3_anchor",
        kind="principle",
        role="plain",
        target_id="GLP1R",
        when_to_read="检查 GLP1R CDR3 锚点时阅读",
        content="保护 PAE<5A 强锚点。",
        tags=["glp1r", "cdr3"],
    )
    c = store.upsert_concept(
        "recipe_bad_experiment",
        kind="recipe",
        role="plain",
        when_to_read="测试无效配方自动淘汰",
        content="高温度随机扰动。",
    )

    # Co-reading records transitions & bumps hit_count
    res1 = store.read_concepts([a["name"], b["name"]])
    assert len(res1["concepts"]) == 2
    assert res1["concepts"][0]["hit_count"] == 1

    # Reading A alone now surfaces B in [YOU MAY ALSO NEED]
    res2 = store.read_concepts([a["name"]])
    assert any(s["name"] == "principle_glp1r_cdr3_anchor" for s in res2["you_may_also_need"])

    # ACE empirical feedback auto-retires repeatedly failing recipes with 0 helps
    for _ in range(3):
        updated = store.record_evidence_outcome(c["name"], helped=False, evidence_patch={"delta_ipsae": 0.001})
    assert updated is not None and updated["status"] == "retired" and updated["fail_count"] == 3


def test_horon_redstone_guard_block_and_inhibition_release(tmp_path: Path):
    store = MemoryStore(tmp_path / "memory.sqlite")
    bootstrap_protein_memory(store)

    # 1. Immutable referee guard blocks editing metrics.py
    g_ref = evaluate_tool_guard(store, "edit", {"path": "src/science/scoring/metrics.py"})
    assert g_ref["decision"] == "block"
    assert g_ref["guards"][0]["name"] == "guard_eval_protocol_immutable"

    # 2. TFR1 submit_batch without offload / low VRAM is blocked
    g_tfr1_bad = evaluate_tool_guard(store, "submit_batch", {"target_id": "TFR1", "requested_vram_gb": 16.0})
    assert g_tfr1_bad["decision"] == "block"
    assert g_tfr1_bad["guards"][0]["name"] == "guard_tfr1_oom_offload"

    # 3. Sensor lights up when offload / >=21.5G is present -> inhibits the guard -> allowed
    lit = process_sensor_event(
        store,
        "tool_call",
        '{"target_id": "TFR1", "esmc_offload": true, "requested_vram_gb": 22.0}',
        tool_name="submit_batch",
        use_jev=False,
    )
    assert any(item["name"] == "sensor_tfr1_offload_confirmed" for item in lit)
    g_tfr1_ok = evaluate_tool_guard(store, "submit_batch", {"target_id": "TFR1", "esmc_offload": True, "requested_vram_gb": 22.0})
    assert g_tfr1_ok["decision"] == "allow"

    # 4. Resetting turn sensors re-arms the guard cleanly
    assert reset_sensors(store, lifespan="turn") >= 1
    g_rearmed = evaluate_tool_guard(store, "submit_batch", {"target_id": "TFR1", "requested_vram_gb": 16.0})
    assert g_rearmed["decision"] == "block"


def test_sag2_jev_default_two_hop_and_offline_fallback(tmp_path: Path):
    store = MemoryStore(tmp_path / "memory.sqlite")
    bootstrap_protein_memory(store)

    # Mock JEV scorer returning high score on guard_tfr1_oom_offload in Hop 1 and scoring Hop-2 neighbors
    calls: list[tuple[str, int]] = []

    def fake_jev_scorer(query: str, cands: list[dict[str, str]], _cfg: JevConfig):
        calls.append((query, len(cands)))
        out = []
        for c in cands:
            t = c["title"].lower()
            if "guard_tfr1" in t:
                sc = 0.95
            elif "tfr1" in t:
                sc = 0.65
            elif "failure_signatures" in t:
                sc = 0.78
            else:
                sc = 0.12
            out.append({"id": c["id"], "score": sc})
        return out

    cfg = JevConfig(enabled=True, model="typesafe/jev-preview")
    res = recall_sag2(store, "TFR1 OOM failure", jev_cfg=cfg, scorer_fn=fake_jev_scorer, limit=5)
    assert res["engine"] == "jev"
    assert res["model"] == "typesafe/jev-preview"
    assert res["hits"][0]["name"] == "guard_tfr1_oom_offload"
    assert len(calls) >= 1

    # When JEV raises JevUnavailableError, automatically falls back to BM25 + Horon Hop 2
    def failing_jev(_q, _c, _cfg):
        raise JevUnavailableError("gateway timeout")

    fb = recall_sag2(store, "TFR1 OOM 显存", jev_cfg=cfg, scorer_fn=failing_jev, limit=5)
    assert fb["engine"] == "bm25_fallback"
    assert "gateway timeout" in (fb["fallback_reason"] or "")
    assert fb["hits"][0]["name"] == "guard_tfr1_oom_offload"
    assert fb["hops"] == 2


def test_load_jev_config_from_yaml_and_dotenv(tmp_path: Path, monkeypatch):
    for k in ("DECISIONS_BASE_URL", "DECISIONS_MODEL", "DECISIONS_API_KEY", "DECISIONS_PROTOCOL", "INFRA_DECISIONS_ENV"):
        monkeypatch.delenv(k, raising=False)
    env_p = tmp_path / "decisions.env"
    env_p.write_text("DECISIONS_BASE_URL=http://127.0.0.1:4555/v1\nDECISIONS_MODEL=custom/jev-v2\n", encoding="utf-8")
    cfg_p = tmp_path / "configs/local/memory_jev.yaml"
    cfg_p.parent.mkdir(parents=True)
    cfg_p.write_text(f"enabled: true\nenv_file: {env_p}\ntimeout_sec: 9.0\n", encoding="utf-8")
    cfg = load_jev_config(tmp_path)
    assert cfg.base_url == "http://127.0.0.1:4555/v1"
    assert cfg.model == "custom/jev-v2"
    assert cfg.timeout_sec == 9.0


def test_jev_decisions_wire_format_predicate_and_answers(monkeypatch):
    from src.memory import jev as jev_mod

    captured: dict = {}

    def fake_post(url: str, payload: dict, headers: dict, timeout: float):
        captured["url"] = url
        captured["payload"] = payload
        return {
            "model": "jev-1.14.0",
            "answers": [
                {"name": "4", "probability": 0.81, "type": "predicate"},
                {"name": "6", "probability": 0.13, "type": "predicate"},
            ],
        }

    monkeypatch.setattr(jev_mod, "_post_json", fake_post)
    cfg = JevConfig(enabled=True, base_url="http://127.0.0.1:8000/v1", model="typesafe/jev-preview")
    ranked = jev_mod.score_candidates(
        "TFR1 OOM",
        [
            {"id": "4", "title": "guard_tfr1_oom_offload", "text": "TFR1 offload"},
            {"id": "6", "title": "recipe_rfd4_partial_diffusion", "text": "RFD4 partial"},
        ],
        cfg,
    )
    assert captured["url"] == "http://127.0.0.1:8000/v1/decisions"
    assert isinstance(captured["payload"]["input"], str)
    assert "state" not in captured["payload"]
    assert captured["payload"]["questions"][0]["type"] == "predicate"
    assert captured["payload"]["questions"][0]["name"] == "4"
    assert "instructions" in captured["payload"]["questions"][0]
    assert ranked[0] == {"id": "4", "score": 0.81}
    assert ranked[1] == {"id": "6", "score": 0.13}
