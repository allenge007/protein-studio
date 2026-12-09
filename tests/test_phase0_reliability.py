"""Regression tests for Phase 0 backend reliability, clustering, scorecards, and dry-run safety."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

from src.core.clustering import backfill_missing_cluster_ids, resolve_cluster_id
from src.core.gc import enforce_disk_quota
from src.core.store import FlywheelStore
from src.rsi.online import collect_telemetry_snapshot, detect_and_retire_converged_arms, reallocate_ucb_priorities
from src.worker.engine_registry import compute_engine_scorecards
from src.worker.runner import FlywheelRunner, RunnerConfig, _score_promotion_candidates


def _seed_target(store: FlywheelStore, target_id: str = "GLP1R", molecule_type: str = "VHH") -> None:
    store.upsert_target(
        target_id,
        molecule_type=molecule_type,
        len_min=100,
        len_max=150,
        construct_sha256="sha",
        shared_dir="/tmp/shared",
        ctrl_ipsae_min=0.35,
        calibrated_vram_gb=18.0,
    )


def test_empty_mpnn_round_advances_and_converges_breadth_arm(tmp_path: Path):
    """Regression: 0-pass PROTEINMPNN_DESIGN must advance round_idx & auto-converge instead of looping forever."""
    store = FlywheelStore(tmp_path / "flywheel.sqlite")
    _seed_target(store, "GLP1R")
    store.create_arm(
        "GLP1R-breadth-test",
        target_id="GLP1R",
        epitope_id="E1",
        engine_mode="BREADTH_DE_NOVO",
        recipe={"max_rounds": 4, "max_consecutive_empty_rounds": 2, "seed": 1843},
    )

    class _EmptyMpnnBackend:
        def probe_gpus(self):
            return []

        def inspect_job(self, job):
            return {"status": "SUCCEEDED", "n_preds_done": 6}

        def dispatch_job(self, job, gpu):
            return {"status": "RUNNING"}

        def collect_and_score(self, job, scratch_dir):
            return {
                "wall_time_sec": 30.0,
                "peak_vram_mb": 1200.0,
                "summary": {"produced": 6, "t0_pass": 0, "empty_reason": "ALL_T0_REJECTED:NGLYC_MOTIF"},
                "empty_reason": "ALL_T0_REJECTED:NGLYC_MOTIF",
                "next_jobs": [],
            }

        def cleanup_remote(self, job):
            return None

    runner = FlywheelRunner(store, _EmptyMpnnBackend(), config=RunnerConfig(root_dir=tmp_path))

    # Empty round 1 -> round_idx becomes 1, stagnant_rounds becomes 1, still ACTIVE
    store.enqueue_job(
        "job-mpnn-1",
        arm_id="GLP1R-breadth-test",
        target_id="GLP1R",
        requested_vram_gb=1.5,
        n_preds_planned=6,
        payload={"kind": "PROTEINMPNN_DESIGN"},
    )
    store.update_job("job-mpnn-1", status="RUNNING")
    runner._settle_one(store.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-mpnn-1'")[0])
    arm = store.query_all("SELECT * FROM arms WHERE arm_id='GLP1R-breadth-test'")[0]
    assert arm["round_idx"] == 1
    assert arm["stagnant_rounds"] == 1
    assert arm["status"] == "ACTIVE"

    # Empty round 2 -> hits max_consecutive_empty_rounds=2 -> CONVERGED automatically
    store.enqueue_job(
        "job-mpnn-2",
        arm_id="GLP1R-breadth-test",
        target_id="GLP1R",
        requested_vram_gb=1.5,
        n_preds_planned=6,
        payload={"kind": "PROTEINMPNN_DESIGN"},
    )
    store.update_job("job-mpnn-2", status="RUNNING")
    runner._settle_one(store.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-mpnn-2'")[0])
    arm = store.query_all("SELECT * FROM arms WHERE arm_id='GLP1R-breadth-test'")[0]
    assert arm["round_idx"] == 2
    assert arm["stagnant_rounds"] == 2
    assert arm["status"] == "CONVERGED"
    assert "CONSECUTIVE_EMPTY_ROUNDS" in json.loads(arm["recipe_json"]).get("converged_reason", "")


def test_generation_halted_blocks_mpnn_but_drains_queued_evals(tmp_path: Path):
    """Regression: halted drain arm blocks RFD4->MPNN spawn & new gen dispatch, but drains queued evals."""
    store = FlywheelStore(tmp_path / "flywheel.sqlite")
    _seed_target(store, "TFR1")
    store.create_arm(
        "TFR1-drain-arm",
        target_id="TFR1",
        epitope_id="E1",
        engine_mode="BREADTH_DE_NOVO",
        recipe={"max_rounds": 4, "generation_halted": True},
    )

    dispatched_kinds: list[str] = []

    class _DrainBackend:
        def probe_gpus(self):
            return [{"host": "h1", "gpu_index": 0, "status": "FREE", "free_vram_gb": 24.0, "util_pct": 0.0}]

        def inspect_job(self, job):
            return {"status": "SUCCEEDED", "n_preds_done": 1}

        def dispatch_job(self, job, gpu):
            k = json.loads(job["payload_json"])["kind"]
            dispatched_kinds.append(k)
            return {"status": "SUCCEEDED_CACHED", "error": None}

        def collect_and_score(self, job, scratch_dir):
            return {
                "wall_time_sec": 10.0,
                "summary": {"produced": 1},
                "next_jobs": [{"kind": "PROTEINMPNN_DESIGN", "n_preds": 6}],
            }

        def cleanup_remote(self, job):
            return None

    runner = FlywheelRunner(store, _DrainBackend(), config=RunnerConfig(root_dir=tmp_path))

    # 1. Running RFD4 settles on halted arm -> follow-up MPNN must be dropped
    store.enqueue_job(
        "job-rfd4-halted",
        arm_id="TFR1-drain-arm",
        target_id="TFR1",
        requested_vram_gb=6.0,
        n_preds_planned=1,
        payload={"kind": "RFD4_DENOVO_GEN"},
    )
    store.update_job("job-rfd4-halted", status="RUNNING")
    res = runner._settle_one(store.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-rfd4-halted'")[0])
    assert res["next_jobs"] == []
    assert res.get("halted_next_jobs_dropped") == 1

    # 2. Queued ESMFOLD2_SCORE is STILL allowed to dispatch & drain, and auto-closes arm when finished
    store.enqueue_job(
        "job-eval-drain",
        arm_id="TFR1-drain-arm",
        target_id="TFR1",
        requested_vram_gb=18.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "candidates": [], "seeds": [42]},
    )
    runner.tick()
    assert dispatched_kinds == ["ESMFOLD2_SCORE"]
    jrow = store.query_all("SELECT status FROM gpu_jobs WHERE job_id='job-eval-drain'")[0]
    assert jrow["status"] == "SUCCEEDED"
    arm = store.query_all("SELECT status FROM arms WHERE arm_id='TFR1-drain-arm'")[0]
    assert arm["status"] == "CONVERGED"


def test_stability_5seed_does_not_increment_round_and_failed_last_shard_closes_round(tmp_path: Path):
    """Regression: STABILITY_5SEED must not burn generation round_idx; failed last shard closes round."""
    store = FlywheelStore(tmp_path / "flywheel.sqlite")
    _seed_target(store, "EGFR")
    store.create_arm(
        "EGFR-partial-1",
        target_id="EGFR",
        epitope_id="E1",
        engine_mode="PARTIAL_DIFFUSION",
        recipe={"max_rounds": 3},
    )
    seq = "QVQLVESGGGLVQAGGSLRLSCAAS" + "A" * 80 + "WGQGTLVTVSS"
    store.record_candidate("c1", target_id="EGFR", arm_id="EGFR-partial-1", parent_backbone_id="b1", sequence=seq, t0_pass=True)

    class _FailLastBackend:
        def probe_gpus(self):
            return []

        def inspect_job(self, job):
            return {"status": "FAILED", "n_preds_done": 0, "error": "boom"}

        def dispatch_job(self, job, gpu):
            return {"status": "RUNNING"}

        def collect_and_score(self, job, scratch_dir):
            return [
                {
                    "candidate_id": "c1",
                    "prediction_id": f"p-{job['job_id']}",
                    "arm_id": "EGFR-partial-1",
                    "parent_backbone_id": "b1",
                    "sequence": seq,
                    "protocol_digest": "d",
                    "seed": 43,
                    "tier": "T2_STABILITY",
                    "ipsae_min": 0.60,
                    "inference_sec": 12.0,
                    "t0_pass": True,
                }
            ]

        def cleanup_remote(self, job):
            return None

    runner = FlywheelRunner(store, _FailLastBackend(), config=RunnerConfig(root_dir=tmp_path))

    # STABILITY_5SEED finishes -> round_idx must remain 0
    store.enqueue_job(
        "job-5s",
        arm_id="EGFR-partial-1",
        target_id="EGFR",
        requested_vram_gb=18.0,
        n_preds_planned=1,
        payload={"kind": "STABILITY_5SEED", "seeds": [43]},
    )
    store.update_job("job-5s", status="RUNNING")
    runner._settle_one(store.query_all("SELECT * FROM gpu_jobs WHERE job_id='job-5s'")[0])
    assert store.query_all("SELECT round_idx FROM arms WHERE arm_id='EGFR-partial-1'")[0]["round_idx"] == 0

    # Two-shard ESMFOLD2_SCORE where shard 0 succeeded and shard 1 fails -> round_idx increments to 1
    store.enqueue_job(
        "sh-0",
        arm_id="EGFR-partial-1",
        target_id="EGFR",
        requested_vram_gb=18.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "shard_group_id": "g1", "shard_index": 0, "shard_total": 2},
    )
    store.update_job("sh-0", status="SUCCEEDED")
    store.enqueue_job(
        "sh-1",
        arm_id="EGFR-partial-1",
        target_id="EGFR",
        requested_vram_gb=18.0,
        n_preds_planned=1,
        payload={"kind": "ESMFOLD2_SCORE", "shard_group_id": "g1", "shard_index": 1, "shard_total": 2},
    )
    store.update_job("sh-1", status="RUNNING")
    runner.tick()
    assert store.query_all("SELECT round_idx FROM arms WHERE arm_id='EGFR-partial-1'")[0]["round_idx"] == 1


def test_promotion_dedup_missing_seeds_and_cluster_quota(tmp_path: Path):
    """Regression: promotion merges aliases by seq_sha256, queues only missing seeds, and enforces cluster quota."""
    store = FlywheelStore(tmp_path / "flywheel.sqlite")
    _seed_target(store, "TNFR1")
    store.create_arm("TNFR1-a1", target_id="TNFR1", epitope_id="E1", engine_mode="PARTIAL_DIFFUSION", recipe={})

    seq_a = "QVQLVESGGGLVQAGGSLRLSCAAS" + "A" * 80 + "WGQGTLVTVSS"
    seq_b = "QVQLVESGGGLVQAGGSLRLSCAAS" + "D" * 80 + "WGQGTLVTVSS"
    seq_c = "QVQLVESGGGLVQAGGSLRLSCAAS" + "E" * 80 + "WGQGTLVTVSS"
    # Two aliases of seq_a together have seeds 42, 43, 44 -> missing only [45, 46]
    store.record_candidate("a-1", target_id="TNFR1", arm_id="TNFR1-a1", parent_backbone_id="b1", cluster_id="C1", sequence=seq_a, t0_pass=True)
    store.record_candidate("a-2", target_id="TNFR1", arm_id="TNFR1-a1", parent_backbone_id="b1", cluster_id="C1", sequence=seq_a, t0_pass=True)
    store.record_candidate("b-1", target_id="TNFR1", arm_id="TNFR1-a1", parent_backbone_id="b2", cluster_id="C1", sequence=seq_b, t0_pass=True)
    store.record_candidate("c-1", target_id="TNFR1", arm_id="TNFR1-a1", parent_backbone_id="b3", cluster_id="C2", sequence=seq_c, t0_pass=True)

    store.record_prediction("pa42", candidate_id="a-1", protocol_digest="d", seed=42, tier="T2", ipsae_min=0.72)
    store.record_prediction("pa43", candidate_id="a-2", protocol_digest="d", seed=43, tier="T2_STABILITY", ipsae_min=0.71)
    store.record_prediction("pa44", candidate_id="a-2", protocol_digest="d", seed=44, tier="T2_STABILITY", ipsae_min=0.70)
    store.record_prediction("pb42", candidate_id="b-1", protocol_digest="d", seed=42, tier="T2", ipsae_min=0.69)
    store.record_prediction("pc42", candidate_id="c-1", protocol_digest="d", seed=42, tier="T2", ipsae_min=0.65)

    # Top-2 should pick a-1 (C1, missing [45,46]) and c-1 (C2, missing [43..46]) rather than two from C1!
    promo = _score_promotion_candidates(store, "TNFR1-a1", top_k=2, min_ipsae=0.55)
    assert [p["candidate_id"] for p in promo] == ["a-1", "c-1"]
    assert promo[0]["missing_seeds"] == [45, 46]
    assert promo[1]["missing_seeds"] == [43, 44, 45, 46]


def test_clustering_online_and_backfill_and_scorecard_dedup(tmp_path: Path):
    """Verify VHH CDR-aware clustering, parent inheritance, idempotent backfill, and deduplicated scorecards."""
    store = FlywheelStore(tmp_path / "flywheel.sqlite")
    _seed_target(store, "EGFR", molecule_type="VHH")
    store.create_arm("EGFR-pd", target_id="EGFR", epitope_id="E1", engine_mode="PARTIAL_DIFFUSION", recipe={})

    fw1 = "QVQLVESGGGLVQAGGSLRLSCAAS"  # 25
    fw2 = "WYRQAPGKQREL"  # 12
    fw3 = "YYADSVKGRFTISRDNAKNTVYLQMNSL"  # 28
    fw4 = "WGQGTLVTVSS"  # 11
    seq_orig = fw1 + "GFTFSSYAMSW" + fw2 + "VAAISGSGGSTYYADSV" + fw3 + "AARDRGYYYYMDV" + fw4
    seq_mut1 = seq_orig[:100] + "F" + seq_orig[101:]  # 1-aa point mutation
    seq_diff = fw1 + "RTFSNYRMGWA" + fw2 + "VSTINWNGDTQRYADSV" + fw3 + "AAKPLWGTFDSRY" + fw4  # distinct CDRs on same VHH FW

    store.record_candidate("seed-1", target_id="EGFR", arm_id="EGFR-pd", parent_backbone_id="b0", cluster_id="EGFR-C01", sequence=seq_orig, t0_pass=True)
    store.record_candidate("alias-1", target_id="EGFR", arm_id="EGFR-pd", parent_backbone_id="b0", cluster_id=None, sequence=seq_orig, t0_pass=True)
    store.record_candidate("mut-1", target_id="EGFR", arm_id="EGFR-pd", parent_backbone_id="seed-1", parent_cid="seed-1", cluster_id=None, sequence=seq_mut1, t0_pass=True)
    store.record_candidate("diff-1", target_id="EGFR", arm_id="EGFR-pd", parent_backbone_id="b9", cluster_id=None, sequence=seq_diff, t0_pass=True)

    # Online check: distinct CDR on shared VHH framework must NOT collapse into EGFR-C01
    cl_diff = resolve_cluster_id(store, "EGFR", seq_diff, molecule_type="VHH")
    assert cl_diff != "EGFR-C01"

    # Backfill NULL rows idempotently while preserving EGFR-C01
    res1 = backfill_missing_cluster_ids(store, batch_size=2)
    assert res1["already_clustered"] == 1
    assert res1["backfilled_rows"] == 3
    res2 = backfill_missing_cluster_ids(store, batch_size=2)
    assert res2["backfilled_rows"] == 0

    rows = {r["candidate_id"]: r["cluster_id"] for r in store.query_all("SELECT candidate_id, cluster_id FROM candidates")}
    assert rows["seed-1"] == "EGFR-C01"
    assert rows["alias-1"] == "EGFR-C01"
    assert rows["mut-1"] == "EGFR-C01"
    assert rows["diff-1"] != "EGFR-C01" and rows["diff-1"].startswith("EGFR-F")

    # Add 5 seeds on seed-1 + 1 seed on alias-1 -> scorecard must NEVER have strong_hits > unique_sequences
    for s in (42, 43, 44, 45, 46):
        store.record_prediction(f"p-{s}", candidate_id="seed-1", protocol_digest=f"d-{s}", seed=s, tier="T2", ipsae_min=0.62)
    store.record_prediction("p-alias-42", candidate_id="alias-1", protocol_digest="d-42", seed=42, tier="T2", ipsae_min=0.62)
    store.record_prediction("p-mut-42", candidate_id="mut-1", protocol_digest="d-42", seed=42, tier="T2", ipsae_min=0.50)

    cards = {c["mode"]: c for c in compute_engine_scorecards(store)}
    pd_card = cards["PARTIAL_DIFFUSION"]
    assert pd_card["unique_sequences"] == 3
    assert pd_card["scored_sequences"] == 2
    assert pd_card["strong_sequences"] == 1
    assert pd_card["strong_hits"] == 1
    assert pd_card["strong_sequences"] <= pd_card["scored_sequences"] <= pd_card["unique_sequences"]

    # Telemetry diversity entropy & UCB cluster fraction work cleanly without NULL bucket bug
    snap = collect_telemetry_snapshot(store, root_dir=tmp_path)
    assert snap["notes"]["cluster_coverage_ratio"] == 1.0
    reallocate_ucb_priorities(store)
    detect_and_retire_converged_arms(store)


def test_dry_run_has_zero_side_effects_and_gc_protects_active_handoff(tmp_path: Path):
    """Regression: tick(dry_run=True) does not mutate DB; GC preserves scratch/handoff of active jobs."""
    store = FlywheelStore(tmp_path / "flywheel.sqlite")
    _seed_target(store, "TL1A", molecule_type="MINIBINDER")
    store.create_arm("TL1A-a1", target_id="TL1A", epitope_id="E1", engine_mode="BREADTH_DE_NOVO", recipe={})

    handoff_dir = tmp_path / "scratch" / "handoff_job-live"
    stale_dir = tmp_path / "scratch" / "job-old-dead"
    handoff_dir.mkdir(parents=True)
    stale_dir.mkdir(parents=True)
    (handoff_dir / "bb.pdb").write_text("ATOM\n", encoding="utf-8")
    (stale_dir / "junk.bin").write_bytes(b"x" * 1024)
    old_ts = time.time() - 7200
    os.utime(handoff_dir, (old_ts, old_ts))
    os.utime(stale_dir, (old_ts, old_ts))

    store.enqueue_job(
        "job-mpnn-waiting",
        arm_id="TL1A-a1",
        target_id="TL1A",
        requested_vram_gb=1.5,
        n_preds_planned=4,
        payload={"kind": "PROTEINMPNN_DESIGN", "handoff_dir": str(handoff_dir)},
    )

    class _NoopBackend:
        def probe_gpus(self):
            return [{"host": "h1", "gpu_index": 0, "status": "FREE", "free_vram_gb": 24.0, "util_pct": 0.0}]

        def inspect_job(self, job):
            raise AssertionError("dry_run must not inspect running jobs")

        def dispatch_job(self, job, gpu):
            raise AssertionError("dry_run must not dispatch")

        def collect_and_score(self, job, scratch_dir):
            raise AssertionError("dry_run must not settle")

        def cleanup_remote(self, job):
            raise AssertionError("dry_run must not cleanup")

    runner = FlywheelRunner(store, _NoopBackend(), config=RunnerConfig(root_dir=tmp_path))
    dry = runner.tick(dry_run=True)
    assert dry["dry_run"] is True and dry["queued_count"] == 1
    assert store.query_all("SELECT status FROM gpu_jobs WHERE job_id='job-mpnn-waiting'")[0]["status"] == "QUEUED"

    # Trigger soft GC (soft_gb=0.0) -> stale_dir purged, handoff_dir protected!
    enforce_disk_quota(tmp_path, store, soft_gb=0.0, hard_gb=20.0)
    assert handoff_dir.is_dir() and (handoff_dir / "bb.pdb").is_file()
    assert not stale_dir.exists()


def test_hub_waiting_jobs_counted_as_queued_not_running_in_stage_summary(tmp_path: Path):
    """Regression: Flywheel RUNNING rows whose Compute-Hub sub-state is QUEUED/ENV_PREPARING must not inflate running."""
    from src.dashboard.read_models import build_active_jobs_by_stage

    store = FlywheelStore(tmp_path / "flywheel.sqlite")
    _seed_target(store, "TL1A", molecule_type="MINIBINDER")
    store.create_arm("TL1A-a1", target_id="TL1A", epitope_id="E1", engine_mode="PARTIAL_DIFFUSION", recipe={})

    store.enqueue_job(
        "job-real-run",
        arm_id="TL1A-a1",
        target_id="TL1A",
        requested_vram_gb=17.5,
        n_preds_planned=10,
        payload={"kind": "ESMFOLD2_SCORE", "hub_status": "RUNNING"},
    )
    store.enqueue_job(
        "job-hub-prep",
        arm_id="TL1A-a1",
        target_id="TL1A",
        requested_vram_gb=17.5,
        n_preds_planned=10,
        payload={"kind": "ESMFOLD2_SCORE", "hub_status": "ENV_PREPARING"},
    )
    store.enqueue_job(
        "job-hub-queued",
        arm_id="TL1A-a1",
        target_id="TL1A",
        requested_vram_gb=17.5,
        n_preds_planned=10,
        payload={"kind": "STABILITY_5SEED", "hub_status": "QUEUED"},
    )
    store.update_job("job-real-run", status="RUNNING", host="rtai-node-94", gpu_index=2)
    store.update_job("job-hub-prep", status="RUNNING", host="colab-a100", gpu_index=0)
    store.update_job("job-hub-queued", status="RUNNING", host=None, gpu_index=None)

    summary = build_active_jobs_by_stage(store)
    assert summary["total"]["running"] == 1
    assert summary["total"]["queued"] == 2
    assert summary["total"]["hub_waiting"] == 2
    assert summary["by_target"]["TL1A"]["running"] == 1
    assert summary["by_target"]["TL1A"]["queued"] == 2

