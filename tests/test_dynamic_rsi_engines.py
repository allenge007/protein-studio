"""Tests for unified 6-engine EngineRegistry, dynamic gen:eval scheduling, policy Review Commit, and DGM archive."""
from __future__ import annotations

import json
from pathlib import Path
import pytest

from src.core import FlywheelStore
from src.memory import MemoryStore, bootstrap_protein_memory
from src.rsi import (
    apply_archived_patch,
    apply_or_stage_policy_shift,
    load_strategy_policy,
    record_evolution_proposal,
    resolve_review_approve,
    resolve_review_rollback,
    run_online_rsi_cycle,
)
from src.worker.engine_registry import (
    ENGINE_CATALOG,
    compute_engine_scorecards,
    is_eval_job_kind,
    normalize_engine_mode,
)
from src.worker.engines import DualEngineWorkGenerator
from src.worker.runner import FlywheelRunner, RunnerConfig


def _seed_store(tmp_path: Path) -> tuple[FlywheelStore, MemoryStore]:
    fw = tmp_path / "runs/_flywheel"
    store = FlywheelStore(fw / "flywheel.sqlite")
    mem = MemoryStore(fw / "memory.sqlite")
    bootstrap_protein_memory(mem)

    tdir = tmp_path / "runs/_shared_targets/TFR1"
    tdir.mkdir(parents=True)
    (tdir / "target.fasta").write_text(">TFR1\n" + "A" * 120 + "\n", encoding="utf-8")

    store.upsert_target(
        "TFR1",
        molecule_type="VHH",
        len_min=100,
        len_max=150,
        construct_sha256="sha",
        shared_dir=str(tdir),
        ctrl_ipsae_min=0.40,
        calibrated_vram_gb=22.0,
    )
    return store, mem


def test_engine_registry_all_six_modes_and_scorecards(tmp_path: Path):
    store, _ = _seed_store(tmp_path)
    assert len(ENGINE_CATALOG) == 6
    assert normalize_engine_mode("BINDCRAFT2") == "BINDCRAFT2_DESIGN"
    assert normalize_engine_mode("CDR_EVOLUTION") == "LOCAL_CDR_EVOLVE"
    assert is_eval_job_kind("ESMFOLD2_SCORE") is True
    assert is_eval_job_kind("BINDCRAFT2_GEN") is False
    assert is_eval_job_kind("PPIFLOW_GEN") is False

    store.create_arm("TFR1-bc2", target_id="TFR1", epitope_id="E1", engine_mode="BINDCRAFT2_DESIGN", recipe={})
    store.record_candidate(
        "TFR1-bc2-c1",
        target_id="TFR1",
        arm_id="TFR1-bc2",
        parent_backbone_id="bb-bc2",
        cluster_id="C1",
        sequence="QVQLVESGGGLVQAGGSLRLSCAAS" + "A" * 80 + "WGQGTLVTVSS",
        t0_pass=True,
        retention_tier="L0_KEEP",
    )
    store.record_prediction("p-bc2", candidate_id="TFR1-bc2-c1", protocol_digest="d", seed=42, tier="T2", ipsae_min=0.61)

    cards = {c["mode"]: c for c in compute_engine_scorecards(store)}
    assert len(cards) == 6
    assert cards["BINDCRAFT2_DESIGN"]["candidates"] == 1
    assert cards["BINDCRAFT2_DESIGN"]["strong_hits"] == 1
    assert cards["BINDCRAFT2_DESIGN"]["max_ipsae"] == 0.61


def test_work_generator_supports_all_new_engines(tmp_path: Path):
    store, _ = _seed_store(tmp_path)
    gen = DualEngineWorkGenerator(tmp_path)

    # Seed one realistic T0-valid VHH parent candidate for POINT_POLISH
    store.create_arm("TFR1-seed", target_id="TFR1", epitope_id="E1", engine_mode="BREADTH_DE_NOVO", recipe={})
    seq = (
        "EVQLLESGGGLVQPGGSLRLSCAASGSIGSSIGFSWWRQAPGKGREWVSTILLGTGQTKYADSVKGRFTIS"
        "RDNSKNTLYLQMNSLRAEDTAVYYCAAWRVKRVSLSGSGNYRLKLEATWGQGTLVTVSS"
    )
    store.record_candidate(
        "TFR1-seed-1",
        target_id="TFR1",
        arm_id="TFR1-seed",
        parent_backbone_id="bb1",
        cluster_id="C1",
        sequence=seq,
        t0_pass=True,
        retention_tier="L0_KEEP",
    )
    store.record_prediction("p1", candidate_id="TFR1-seed-1", protocol_digest="d", seed=42, tier="T2", ipsae_min=0.58)

    for mode, expected_kind in [
        ("BREADTH_DE_NOVO", "RFD4_DENOVO_GEN"),
        ("BINDCRAFT2_DESIGN", "BINDCRAFT2_GEN"),
        ("PPIFLOW_GEN", "PPIFLOW_GEN"),
        ("POINT_POLISH", "ESMFOLD2_SCORE"),
    ]:
        arm_id = f"TFR1-{mode.lower()}"
        store.create_arm(arm_id, target_id="TFR1", epitope_id="E1", engine_mode=mode, recipe={"count": 2, "hotspots": ["A45", "A67"]})
        arm = store.query_all("SELECT * FROM arms WHERE arm_id=?", (arm_id,))[0]
        batch = gen.produce_next_batch(arm, store)
        assert batch is not None
        assert batch["kind"] == expected_kind


def test_work_conserving_gen_eval_slot_scheduler(tmp_path: Path):
    store, mem = _seed_store(tmp_path)
    store.create_arm("TFR1-gen", target_id="TFR1", epitope_id="E1", engine_mode="BINDCRAFT2_DESIGN", recipe={})
    store.create_arm("TFR1-eval", target_id="TFR1", epitope_id="E1", engine_mode="LOCAL_CDR_EVOLVE", recipe={})

    # Configure gen_eval_slot_ratio=0.50 with max_concurrent=4 -> target 2 gen + 2 eval
    apply_or_stage_policy_shift(store, {"gen_eval_slot_ratio": 0.50}, memory_store=mem, require_approval=False)

    # Queue 4 gen jobs and 4 eval jobs
    for i in range(4):
        store.enqueue_job(f"g{i}", target_id="TFR1", arm_id="TFR1-gen", requested_vram_gb=12.0, n_preds_planned=1, payload={"kind": "BINDCRAFT2_GEN"})
        store.enqueue_job(f"e{i}", target_id="TFR1", arm_id="TFR1-eval", requested_vram_gb=18.0, n_preds_planned=1, payload={"kind": "ESMFOLD2_SCORE"})

    class _FakeBackend:
        def __init__(self):
            self.dispatched: list[str] = []

        def probe_gpus(self):
            return [
                {"host": "n0", "gpu_index": idx, "status": "FREE", "free_vram_gb": 40.0, "util_pct": 0}
                for idx in range(4)
            ]

        def inspect_job(self, job):
            return {"status": "RUNNING", "n_preds_done": 0}

        def dispatch_job(self, job, gpu):
            self.dispatched.append(job["job_id"])
            return {"status": "RUNNING", "pid": 1000 + len(self.dispatched), "remote_workdir": f"/tmp/{job['job_id']}"}

        def collect_and_score(self, job, scratch_dir):
            return []

        def cleanup_remote(self, job):
            pass

    backend = _FakeBackend()
    runner = FlywheelRunner(
        store,
        backend,
        generator=None,
        config=RunnerConfig(root_dir=tmp_path / "runs/_flywheel", max_concurrent=4),
    )
    res = runner.tick()
    assert len(res["dispatched"]) == 4
    running = store.query_all("SELECT payload_json FROM gpu_jobs WHERE status='RUNNING'")
    kinds = [json.loads(r["payload_json"])["kind"] for r in running]
    n_gen = sum(1 for k in kinds if not is_eval_job_kind(k))
    n_eval = sum(1 for k in kinds if is_eval_job_kind(k))
    assert n_gen == 2 and n_eval == 2

    # Work-conserving overflow: if ONLY eval jobs remain queued, all 4 slots go to eval (zero GPU idle)
    with store.transaction() as db:
        db.execute("UPDATE gpu_jobs SET status='SUCCEEDED'")
    for i in range(4):
        store.enqueue_job(f"ev-only-{i}", target_id="TFR1", arm_id="TFR1-eval", requested_vram_gb=18.0, n_preds_planned=1, payload={"kind": "ESMFOLD2_SCORE"})
    res2 = runner.tick()
    assert len(res2["dispatched"]) == 4


def test_policy_review_commit_and_online_horon_reflex(tmp_path: Path):
    store, mem = _seed_store(tmp_path)

    # Authentic Horon Post-Commit: bounded policy shifts apply immediately and remain 1-click reversible
    gentle = apply_or_stage_policy_shift(store, {"gen_eval_slot_ratio": 0.48}, memory_store=mem, rationale="gentle nudge")
    assert gentle["applied"] is True
    assert load_strategy_policy(store)["gen_eval_slot_ratio"] == 0.48
    resolve_review_rollback(store, mem, gentle["review"]["id"])
    assert load_strategy_policy(store)["gen_eval_slot_ratio"] == 0.40

    major_direct = apply_or_stage_policy_shift(
        store,
        {"gen_eval_slot_ratio": 0.72, "engine_weights": {"BINDCRAFT2_DESIGN": 1.6}},
        memory_store=mem,
        rationale="direct optimistic pivot to BindCraft2",
    )
    assert major_direct["applied"] is True and major_direct["review"]["review_mode"] == "post_commit"
    assert load_strategy_policy(store)["gen_eval_slot_ratio"] == 0.72
    assert load_strategy_policy(store)["engine_weights"]["BINDCRAFT2_DESIGN"] == 1.6
    resolve_review_rollback(store, mem, major_direct["review"]["id"])
    assert load_strategy_policy(store)["gen_eval_slot_ratio"] == 0.40

    # Explicit opt-in require_approval=True still stages pre_approval until approved
    major = apply_or_stage_policy_shift(
        store,
        {"gen_eval_slot_ratio": 0.72, "engine_weights": {"BINDCRAFT2_DESIGN": 1.6}},
        memory_store=mem,
        rationale="explicitly gated pivot to BindCraft2",
        require_approval=True,
    )
    assert major["applied"] is False and major["review"]["status"] == "pending"
    assert load_strategy_policy(store)["gen_eval_slot_ratio"] == 0.40

    resolve_review_approve(tmp_path, store, mem, major["review"]["id"])
    assert load_strategy_policy(store)["gen_eval_slot_ratio"] == 0.72
    assert load_strategy_policy(store)["engine_weights"]["BINDCRAFT2_DESIGN"] == 1.6

    # Online RSI cycle with heavy eval backlog triggers Horon reflex to lower gen_eval_slot_ratio
    store.create_arm("TFR1-e", target_id="TFR1", epitope_id="E1", engine_mode="PARTIAL_DIFFUSION", recipe={})
    for i in range(8):
        store.enqueue_job(f"q-eval-{i}", target_id="TFR1", arm_id="TFR1-e", requested_vram_gb=18.0, n_preds_planned=1, payload={"kind": "ESMFOLD2_SCORE"})
    cycle = run_online_rsi_cycle(store, root_dir=tmp_path / "runs/_flywheel", memory_store=mem)
    assert any(t["name"] == "trigger_rebalance_eval_priority" for t in cycle["horon_reflex"]["fired_triggers"])
    assert load_strategy_policy(store)["gen_eval_slot_ratio"] < 0.72


def test_dgm_evolution_archive_and_hermetic_referee_guard(tmp_path: Path):
    store, mem = _seed_store(tmp_path)

    # 1) Verified non-referee patch applies cleanly via Review Commit approval
    prop = record_evolution_proposal(
        store,
        category="skill_update",
        target_id="TFR1",
        trigger_metric="LOW_EFFICIENCY",
        hypothesis="Refine TFR1 recipe note",
        changed_files=["configs/recipes_note.txt"],
        patch_files={"configs/recipes_note.txt": "Use BindCraft2 on flat TFR1 patches\n"},
        gate_a_pass=True,
        gate_b_pass=True,
        status="PENDING_REVIEW",
    )
    snap = mem.record_review_snapshot(
        entity_type="l3b_patch",
        entity_key=prop["proposal_id"],
        action_kind="merge",
        review_mode="pre_approval",
        title="Approve L3b skill update",
        before=None,
        after={"proposal_id": prop["proposal_id"]},
    )
    resolve_review_approve(tmp_path, store, mem, snap["id"])
    assert (tmp_path / "configs/recipes_note.txt").read_text(encoding="utf-8").startswith("Use BindCraft2")

    # 2) Hermetic Referee Guard MUST refuse any patch touching locked scoring/gate files
    bad = record_evolution_proposal(
        store,
        category="code_patch",
        trigger_metric="HACK",
        hypothesis="Tamper referee",
        changed_files=["src/science/scoring/metrics.py"],
        patch_files={"src/science/scoring/metrics.py": "# hacked\n"},
        gate_a_pass=True,
        gate_b_pass=True,
        status="PENDING_REVIEW",
    )
    with pytest.raises(ValueError, match="Hermetic Referee Guard"):
        apply_archived_patch(tmp_path, store, bad["proposal_id"])
