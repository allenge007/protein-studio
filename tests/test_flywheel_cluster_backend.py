"""Unit tests for ClusterComputeBackend, DualEngineWorkGenerator, and multi-stage runner wiring."""
from __future__ import annotations

import json
from pathlib import Path
import tarfile

import numpy as np
import pytest

from src.worker.engines import (
    ClusterComputeBackend,
    DualEngineWorkGenerator,
    parse_fasta_records,
    run_t0_checks,
)
from src.worker.runner import FlywheelRunner, RunnerConfig
from src.core.store import FlywheelStore
from tests.test_phase1_refinement import _make_dummy_complex_cif


def _vhh_seq(cdr1: str = "GGSFSSYSL", cdr2: str = "INWDGSVT", cdr3: str = "AASPPGSTSSDF") -> str:
    fr1 = "QVQLVESGGGLVQPGGSLRLSCAAS"  # 25
    fr2 = "GWFRQAPGQGLEAVAA"           # 16 (wait: 25+9+16+8+38+12+11=119; W at pos 1 of fr2)
    fr3 = "YYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYC"  # 38 with C at 96
    fr4 = "WGQGTLVTVSS"                # 11
    return fr1 + cdr1 + fr2 + cdr2 + fr3 + cdr3 + fr4


def _write_fake_configs(tmp_path: Path) -> tuple[Path, Path]:
    c_cfg = tmp_path / "cluster.yaml"
    c_cfg.write_text(
        """
cluster_name: test-cluster
nodes:
  - name: node-a
    host: node-a
gpu_selection_policy:
  idle_max_used_vram_mb: 1500
  idle_max_gpu_util_pct: 10
  allow_partial_gpu_if_vram_sufficient: true
  sharing:
    max_util_pct: 20
    trend_samples: 3
    min_observation_sec: 20
    memory_multiplier: 1.1
    memory_margin_gb: 1
"""
    )
    e_cfg = tmp_path / "executors.yaml"
    e_cfg.write_text(
        """
remote:
  runtime_root: /tmp/fake-runtime
environments:
  env_rfd4:
    python_bin: /opt/rfd4/bin/python
    source: /opt/rfd4
    weights: /opt/weights/rfd4
    source_commit: deadbeef
    validated_nodes: [node-a]
  env_proteinmpnn:
    python_bin: /opt/mpnn/bin/python
    source: /opt/mpnn
    weights: /opt/weights/mpnn
    source_commit: deadbeef
    validated_nodes: [node-a]
  env_esmfold2_full:
    python_bin: /opt/esm/bin/python
    weights: /opt/weights/esm
    validated_nodes: [node-a]
"""
    )
    return c_cfg, e_cfg


def test_t0_checks_and_fasta_parser():
    good = _vhh_seq()
    ok, reasons = run_t0_checks(good, molecule_type="VHH", len_min=100, len_max=150)
    assert ok and reasons == []

    bad_len, r_len = run_t0_checks("QVQL" + "A" * 50 + "WGQGTLVTVSS", molecule_type="VHH", len_min=100, len_max=150)
    assert not bad_len and any("LENGTH_OUT_OF_RANGE" in r for r in r_len)

    bad_fr1, r_fr1 = run_t0_checks("XXXX" + good[4:], molecule_type="VHH", len_min=100, len_max=150)
    assert not bad_fr1 and "BAD_VHH_FR1" in r_fr1

    bad_glyc, r_glyc = run_t0_checks(_vhh_seq(cdr1="GGNFSNYSL"), molecule_type="VHH", len_min=100, len_max=150)
    assert not bad_glyc and "NGLYC_MOTIF" in r_glyc

    bad_fw, r_fw = run_t0_checks(
        good, molecule_type="VHH", len_min=100, len_max=150, expected_fw_positions=[1, 2], expected_fw_seq="ZZ"
    )
    assert not bad_fw and "VHH_FRAMEWORK_MUTATED" in r_fw

    fa = ">native, score=1.2\nAAAA\n>s1, score=0.9\nQVQLBBBB\n"
    recs = parse_fasta_records(fa)
    assert len(recs) == 2 and recs[1][1] == "QVQLBBBB"


def test_cluster_backend_rfd4_staging_mpnn_collection_esm_cache_and_cleanup_guard(tmp_path: Path, monkeypatch):
    repo_root = Path(__file__).resolve().parents[1]
    c_cfg, e_cfg = _write_fake_configs(tmp_path)
    store = FlywheelStore(tmp_path / "fw.sqlite")
    shared_dir = tmp_path / "shared_TNFR1"
    shared_dir.mkdir()
    (shared_dir / "target_cached.a3m").write_text(">q\n" + "A" * 40 + "\n")
    (shared_dir / "target_input.json").write_text(json.dumps({
        "residue_range": [1, 40],
        "chains": [{"id": "A", "sequence": "A" * 40, "msa": "target_cached.a3m"}],
    }))
    store.upsert_target(
        "TNFR1", molecule_type="VHH", len_min=100, len_max=150,
        construct_sha256="sha", shared_dir=str(shared_dir), ctrl_ipsae_min=0.67, calibrated_vram_gb=15.0,
    )
    store.create_arm("arm-rfd4", target_id="TNFR1", epitope_id="E1", engine_mode="PARTIAL_DIFFUSION", recipe={"count": 1})

    vhh = _vhh_seq()
    _, parent_cif = _make_dummy_complex_cif(tmp_path / "parent.cif", target_len=40, binder_seq=vhh)
    backend = ClusterComputeBackend(
        repo_root, store, cluster_cfg_path=c_cfg, executors_cfg_path=e_cfg, state_dir=tmp_path / "cstate"
    )
    backend.project_root = repo_root
    # Isolate scratch under tmp_path via monkeypatched remote upload/launch
    stage_rfd4 = tmp_path / "stage_rfd4"
    stage_rfd4.mkdir()
    _, meta = backend._stage_rfd4_partial(
        "job-1",
        {"parent_cif": str(parent_cif), "molecule_type": "VHH", "partial_fraction": 0.05, "count": 1, "seed": 42},
        stage_rfd4,
    )
    spec_rfd4 = json.loads((stage_rfd4 / "generator_spec.json").read_text())
    assert spec_rfd4["adapter"] == "rfd4_proteina_partial"
    assert spec_rfd4["partial_trajectory_fraction_steps"] == 0.05
    assert "H1-" in spec_rfd4["rfd4_contig"] and "C_CRDGRP" in spec_rfd4["rfd4_conditions"]

    # Path-safety guard on cleanup_remote
    with pytest.raises(ValueError, match="Unsafe remote_workdir"):
        backend.cleanup_remote({"host": "node-a", "remote_workdir": "/etc/passwd"})

    # Test ESMFold2 staging respects PredictionCache
    stage_esm = tmp_path / "stage_esm"
    stage_esm.mkdir()
    _, esm_meta = backend._stage_esmfold2(
        {"job_id": "job-esm", "target_id": "TNFR1"},
        {"kind": "ESMFOLD2_SCORE", "candidates": [{"candidate_id": "c1", "sequence": vhh}], "seeds": [42]},
        stage_esm,
    )
    assert len(esm_meta["pred_meta"]) == 1
    pm = next(iter(esm_meta["pred_meta"].values()))
    store.record_candidate("c1", target_id="TNFR1", arm_id="arm-rfd4", parent_backbone_id="bb", sequence=vhh, t0_pass=True)
    store.record_prediction(
        "p-cached", candidate_id="c1", protocol_digest=pm["protocol_digest"], seed=42, tier="T2", ipsae_min=0.61
    )
    stage_esm2 = tmp_path / "stage_esm2"
    stage_esm2.mkdir()
    _, esm_meta2 = backend._stage_esmfold2(
        {"job_id": "job-esm2", "target_id": "TNFR1"},
        {"kind": "ESMFOLD2_SCORE", "candidates": [{"candidate_id": "c2", "sequence": vhh}], "seeds": [42]},
        stage_esm2,
    )
    assert len(esm_meta2["pred_meta"]) == 0  # Deduplicated by protocol_digest + sequence + seed!

    # Test ProteinMPNN collection -> T0 audit + handoff cleanup + ESMFold2 next_job emission
    handoff = tmp_path / "handoff"
    handoff.mkdir()
    pdb_stub = handoff / "bb0.pdb"
    pdb_stub.write_text("ATOM\n")
    scratch_mpnn = tmp_path / "scratch_mpnn"
    (scratch_mpnn / "extracted/output/seqs").mkdir(parents=True)
    mut_good = _vhh_seq(cdr3="AASPPGSTSSDY")
    mut_bad = "QVQL" + "A" * 40 + "WGQGTLVTVSS"
    (scratch_mpnn / "extracted/output/seqs/bb0.fa").write_text(
        f">bb0, score=1.5\n{vhh}\n"
        f">T=0.15, sample=1, score=0.88\n{mut_good}\n"
        f">T=0.15, sample=2, score=1.10\n{mut_bad}\n"
    )
    (scratch_mpnn / "collected/artifacts").mkdir(parents=True)
    (scratch_mpnn / "collected/artifacts/execution.json").write_text(json.dumps({"wall_time_sec": 12.0, "peak_job_memory_mb": 460.0}))
    with tarfile.open(scratch_mpnn / "collected/artifacts/outputs.tar.gz", "w:gz") as tar:
        tar.add(scratch_mpnn / "extracted/output/seqs/bb0.fa", arcname="output/seqs/bb0.fa")

    monkeypatch.setattr("src.worker.engines.cm.collect_job", lambda *a, **kw: [])
    res_mpnn = backend.collect_and_score(
        {
            "job_id": "job-mpnn",
            "arm_id": "arm-rfd4",
            "target_id": "TNFR1",
            "payload_json": json.dumps({
                "kind": "PROTEINMPNN_DESIGN",
                "cluster_plan": {"allocation": {"host": "node-a"}},
                "backbones": [{"backbone_id": "bb0", "pdb_path": str(pdb_stub)}],
                "handoff_dir": str(handoff),
            }),
        },
        scratch_mpnn,
    )
    assert res_mpnn["summary"]["produced"] == 2
    assert res_mpnn["summary"]["t0_pass"] == 1
    assert not handoff.exists()
    assert len(res_mpnn["next_jobs"]) == 1 and res_mpnn["next_jobs"][0]["kind"] == "ESMFOLD2_SCORE"
    bad_row = store.query_all("SELECT t0_pass, rejection_reasons FROM candidates WHERE candidate_id='bb0-s02'")[0]
    assert bad_row["t0_pass"] == 0 and "LENGTH_OUT_OF_RANGE" in bad_row["rejection_reasons"]


class _MultiStageFakeBackend:
    def __init__(self, root: Path, vhh: str):
        self.root = root
        self.vhh = vhh
        self.cleaned: list[str] = []

    def probe_gpus(self):
        return [
            {
                "host": "node-a",
                "gpu_index": 0,
                "status": "PARTIAL",
                "free_vram_gb": 8.0,
                "util_pct": 0.0,
                "existing_reservations": 0,
                "recent_samples_ok": True,
                "validated_envs": {"env_rfd4", "env_proteinmpnn"},
            },
            {
                "host": "node-a",
                "gpu_index": 1,
                "status": "FREE",
                "free_vram_gb": 23.0,
                "util_pct": 0.0,
                "existing_reservations": 0,
                "recent_samples_ok": True,
                "validated_envs": {"env_rfd4", "env_proteinmpnn", "env_esmfold2_full"},
            },
        ]

    def dispatch_job(self, job, gpu):
        payload = json.loads(job["payload_json"])
        if payload.get("environment") == "env_rfd4":
            # Verify small-class job landed on PARTIAL gpu 0 (leaving 23G FREE gpu 1 for ESMFold2)
            assert gpu["gpu_index"] == 0
        return {"status": "RUNNING", "pid": 123, "remote_workdir": f"/tmp/fake/{job['job_id']}"}

    def inspect_job(self, job):
        return {"status": "SUCCEEDED", "n_preds_done": job["n_preds_planned"]}

    def collect_and_score(self, job, scratch_dir: Path):
        payload = json.loads(job["payload_json"])
        kind = payload["kind"]
        if kind == "RFD4_PARTIAL_GEN":
            return {
                "peak_vram_mb": 3700.0,
                "wall_time_sec": 40.0,
                "summary": {"produced": 1},
                "next_jobs": [{
                    "kind": "PROTEINMPNN_DESIGN",
                    "environment": "env_proteinmpnn",
                    "requested_vram_gb": 1.5,
                    "n_preds": 2,
                }],
            }
        if kind == "PROTEINMPNN_DESIGN":
            return {
                "peak_vram_mb": 460.0,
                "wall_time_sec": 5.0,
                "summary": {"produced": 1, "t0_pass": 1},
                "next_jobs": [{
                    "kind": "ESMFOLD2_SCORE",
                    "environment": "env_esmfold2_full",
                    "requested_vram_gb": 15.0,
                    "n_preds": 1,
                    "candidates": [{"candidate_id": "cand-final", "sequence": self.vhh}],
                }],
            }
        scratch_dir.mkdir(parents=True, exist_ok=True)
        bseq, cif_p = _make_dummy_complex_cif(scratch_dir / "c.cif", target_len=10, binder_seq=self.vhh, shift_x=3.0)
        n = 10 + len(bseq)
        tokens = [{"token_index": i, "chain_id": "A"} for i in range(10)] + [{"token_index": 10 + i, "chain_id": "H"} for i in range(len(bseq))]
        chains = [{"id": "A", "role": "target"}, {"id": "H", "role": "binder"}]
        return [{
            "candidate_id": payload.get("candidates", [{"candidate_id": "c-x"}])[0]["candidate_id"],
            "prediction_id": f"pred-{job['job_id']}",
            "arm_id": job["arm_id"],
            "parent_backbone_id": "bb-1",
            "sequence": bseq,
            "protocol_digest": "proto-official",
            "seed": 42,
            "ipsae_min": 0.64,
            "plddt_binder": 89.0,
            "peak_vram_mb": 14400.0,
            "inference_sec": 50.0,
            "structure_path": str(cif_p),
            "pae": np.full((n, n), 3.0, dtype=np.float32),
            "plddt_vec": np.full(n, 89.0, dtype=np.float32),
            "tokens": tokens,
            "input_chains": chains,
            "independent_delta": 0.0,
            "diagnostic_sig": "OK",
        }]

    def cleanup_remote(self, job):
        self.cleaned.append(job["job_id"])


def test_multistage_chaining_and_local_cdr_evolve_generator(tmp_path: Path):
    root = tmp_path / "fw"
    store = FlywheelStore(root / "flywheel.sqlite")
    vhh = _vhh_seq()
    _, parent_cif = _make_dummy_complex_cif(tmp_path / "p.cif", target_len=12, binder_seq=vhh, shift_x=3.5)
    n = 12 + len(vhh)
    conf_p = tmp_path / "conf.npz"
    np.savez_compressed(conf_p, pae=np.full((n, n), 8.0, dtype=np.float32), plddt=np.full(n, 84.0, dtype=np.float32))

    store.upsert_target(
        "TNFR1", molecule_type="VHH", len_min=100, len_max=150,
        construct_sha256="x", shared_dir=str(tmp_path), ctrl_ipsae_min=0.67, calibrated_vram_gb=15.0,
    )
    store.create_arm(
        "arm-partial", target_id="TNFR1", epitope_id="E1", engine_mode="PARTIAL_DIFFUSION",
        recipe={"parent_cif": str(parent_cif), "partial_fraction": 0.05, "count": 1, "mpnn_count": 2, "max_rounds": 1},
    )
    store.create_arm(
        "arm-cdr", target_id="TNFR1", epitope_id="E1", engine_mode="LOCAL_CDR_EVOLVE",
        recipe={
            "parent_candidate_id": "p0",
            "parent_sequence": vhh,
            "parent_ipsae_min": 0.59,
            "parent_cif": str(parent_cif),
            "parent_confidence_npz": str(conf_p),
            "max_rounds": 1,
        },
    )

    backend = _MultiStageFakeBackend(root, vhh)
    runner = FlywheelRunner(store, backend, generator=DualEngineWorkGenerator(), config=RunnerConfig(root_dir=root))

    # Cycle 1: refills both arms -> dispatches RFD4 on GPU 0 and LOCAL_CDR ESMFold2 on GPU 1
    t1 = runner.tick()
    assert len(t1["refilled"]) == 2
    assert len(t1["dispatched"]) == 2

    # Cycle 2: settles RFD4 (-> MPNN queued) and CDR ESMFold2 (arm-cdr -> CONVERGED), dispatches MPNN
    t2 = runner.tick()
    assert t2["settled"] == 2
    cdr_arm = store.query_all("SELECT status, round_idx, best_single_score FROM arms WHERE arm_id='arm-cdr'")[0]
    assert cdr_arm["status"] == "CONVERGED" and cdr_arm["round_idx"] == 1 and cdr_arm["best_single_score"] == 0.64

    # Cycle 3 & 4: settles MPNN (-> ESMFold2 queued) -> settles final ESMFold2 (arm-partial -> CONVERGED)
    runner.tick()
    runner.tick()
    pd_arm = store.query_all("SELECT status, round_idx, best_single_score FROM arms WHERE arm_id='arm-partial'")[0]
    assert pd_arm["status"] == "CONVERGED" and pd_arm["round_idx"] == 1
    assert len(backend.cleaned) == 4


def test_cluster_backend_unique_attempt_dir_and_blocked_fallback(tmp_path: Path, monkeypatch):
    from src.worker import engines as cb

    proj = tmp_path / "proj"
    root = proj / "runs/_flywheel"
    (proj / "configs/local").mkdir(parents=True, exist_ok=True)
    (proj / "configs/local/cluster.yaml").write_text("nodes:\n  - name: rtai-node-1\n    host: rtai-node-1\n")
    (proj / "configs/local/executors.yaml").write_text("remote:\n  runtime_root: /remote/runs\n")

    store = FlywheelStore(root / "flywheel.sqlite")
    store.upsert_target(
        "GLP1R", molecule_type="VHH", len_min=100, len_max=150,
        construct_sha256="x", shared_dir=str(tmp_path), ctrl_ipsae_min=0.55, calibrated_vram_gb=15.0,
    )
    store.create_arm("arm-g", target_id="GLP1R", epitope_id="E1", engine_mode="LOCAL_CDR_EVOLVE", recipe={})

    seen_job_dirs = []
    monkeypatch.setattr(cb, "_upload_directory", lambda cfg, host, local, remote: None)
    monkeypatch.setattr(cb.ClusterComputeBackend, "_stage_esmfold2", lambda self, job, payload, stage_dir: ("echo ok", {"pred_meta": [{"candidate_id": "c1"}]}))

    def _fake_launch(cfg, plan):
        seen_job_dirs.append(plan["job_dir"])
        if len(seen_job_dirs) == 1:
            raise RuntimeError("Remote launch unconfirmed; inspect the job directory before retrying")
        return {**plan, "status": "RUNNING", "pid": 4321}

    monkeypatch.setattr(cb.cm, "launch_job", _fake_launch)

    backend = cb.ClusterComputeBackend(proj, store, state_dir=root / "cluster_state")
    gpu = {"host": "rtai-node-1", "node": "rtai-node-1", "gpu_index": 0, "gpu_uuid": "GPU-0", "status": "FREE", "free_vram_gb": 48.0}
    job = {
        "job_id": "job-GLP1R-retry",
        "target_id": "GLP1R",
        "arm_id": "arm-g",
        "requested_vram_gb": 15.0,
        "payload_json": json.dumps({"kind": "ESMFOLD2_SCORE", "candidate_id": "c1"}),
    }

    res1 = backend.dispatch_job(job, gpu)
    assert res1["status"] == "BLOCKED"
    assert seen_job_dirs[0].endswith("/.cluster-jobs/job-GLP1R-retry-a1")
    assert "Remote launch unconfirmed" in (res1["error"] or "")

    job["payload_json"] = res1["payload_json"]
    res2 = backend.dispatch_job(job, gpu)
    assert res2["status"] == "RUNNING"
    assert res2["pid"] == 4321
    assert seen_job_dirs[1].endswith("/.cluster-jobs/job-GLP1R-retry-a2")


def _write_bonded_complex_cif(path: Path, *, target_len: int, binder_seq: str, binder_chain: str = "B") -> Path:
    """Create a synthetic complex CIF with realistic ~1.33 A C-N peptide bonds so fragments stay contiguous."""
    import gemmi

    aa3 = {
        "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY", "H": "HIS",
        "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN",
        "R": "ARG", "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
    }
    st = gemmi.Structure()
    model = st.add_model(gemmi.Model(1))

    def _add_chain(cid: str, seq: str, y_off: float) -> None:
        ch = model.add_chain(gemmi.Chain(cid))
        for i, aa in enumerate(seq):
            res = gemmi.Residue()
            res.name = aa3.get(aa, "ALA")
            res.seqid = gemmi.SeqId(i + 1, " ")
            x0 = i * 3.8
            for aname, dx, dy, elem in (("N", 0.0, 0.0, "N"), ("CA", 1.45, 0.4, "C"), ("C", 2.55, 0.0, "C"), ("O", 2.8, -1.1, "O")):
                atom = gemmi.Atom()
                atom.name = aname
                atom.element = gemmi.Element(elem)
                atom.pos = gemmi.Position(x0 + dx, y_off + dy, 0.0)
                res.add_atom(atom)
            ch.add_residue(res)

    _add_chain("A", "A" * target_len, 0.0)
    _add_chain(binder_chain, binder_seq, 6.0)
    st.make_mmcif_document().write_file(str(path))
    return path


def test_rfd4_denovo_staging_and_settlement_vhh_and_minibinder(tmp_path: Path):
    import shutil
    from src.compute.hub_provider import _KIND_TO_HUB_ENV
    from src.science.generators.rfd4 import H_NBBCII10_DEFAULTS

    assert _KIND_TO_HUB_ENV["RFD4_DENOVO_GEN"] == "protein.rfd4.v1"

    repo_root = Path(__file__).resolve().parents[1]
    c_cfg, e_cfg = _write_fake_configs(tmp_path)
    store = FlywheelStore(tmp_path / "fw.sqlite")

    # 1) VHH target (TNFA-like, UniProt offset 77..116)
    shared_vhh = tmp_path / "shared_TNFA"
    shared_vhh.mkdir()
    (shared_vhh / "target_input.json").write_text(json.dumps({
        "residue_range": [77, 116],
        "chains": [{"id": "A", "sequence": "A" * 40, "msa": "target_cached.a3m"}],
    }))
    store.upsert_target(
        "TNFA", molecule_type="VHH", len_min=100, len_max=150,
        construct_sha256="sha-t", shared_dir=str(shared_vhh), ctrl_ipsae_min=0.53, calibrated_vram_gb=18.0,
    )
    store.create_arm("TNFA-denovo", target_id="TNFA", epitope_id="E1", engine_mode="BREADTH_DE_NOVO", recipe={})
    parent_vhh_cif = _write_bonded_complex_cif(tmp_path / "tnfa_parent.cif", target_len=40, binder_seq=_vhh_seq())
    store.record_candidate(
        "tnfa-c1", target_id="TNFA", arm_id="TNFA-denovo", parent_backbone_id="bb",
        sequence=_vhh_seq(), t0_pass=True, cif_relpath=str(parent_vhh_cif),
    )

    backend = ClusterComputeBackend(
        repo_root, store, cluster_cfg_path=c_cfg, executors_cfg_path=e_cfg, state_dir=tmp_path / "cstate"
    )
    backend.project_root = repo_root

    stage_vhh = tmp_path / "stage_denovo_vhh"
    stage_vhh.mkdir()
    _, meta_vhh = backend._stage_rfd4_denovo(
        {"job_id": "job-dn-vhh", "target_id": "TNFA"},
        {"kind": "RFD4_DENOVO_GEN", "molecule_type": "VHH", "count": 2, "seed": 42, "hotspots": ["A85", "A95"]},
        stage_vhh,
    )
    spec_vhh = json.loads((stage_vhh / "generator_spec.json").read_text())
    assert spec_vhh["adapter"] == "rfd4_proteina"
    assert spec_vhh["framework_pdb"] == "h-NbBCII10.pdb"
    assert (stage_vhh / "h-NbBCII10.pdb").is_file()
    assert (stage_vhh / "rfd4_target.pdb").is_file()
    assert "H1:7-7" in spec_vhh["rfd4_contig"] and "H3:12-12" in spec_vhh["rfd4_contig"]
    assert "C_HOT" in spec_vhh["rfd4_conditions"] and "2" in spec_vhh["rfd4_conditions"]["C_CRDGRP"]
    assert meta_vhh["mapped_hotspots"] == ["A/9", "A/19"]

    # Build a synthetic generated VHH CIF with exact conserved h-NbBCII10 framework + CDRs (7 + 6 + 12)
    fw = H_NBBCII10_DEFAULTS["expected_framework_seq"]
    vhh_gen_seq = fw[:25] + ("G" * 7) + fw[25:44] + ("S" * 6) + fw[44:85] + ("Y" * 12) + fw[85:]
    assert len(vhh_gen_seq) == 25 + 7 + 19 + 6 + 41 + 12 + 10
    extract_vhh = tmp_path / "extract_vhh"
    (extract_vhh / "output").mkdir(parents=True)
    _write_bonded_complex_cif(extract_vhh / "output/backbone_0.cif", target_len=40, binder_seq=vhh_gen_seq, binder_chain="H")

    settled_vhh = backend._settle_extracted_outputs(
        {"job_id": "job-dn-vhh", "target_id": "TNFA", "arm_id": "TNFA-denovo"},
        {"wall_time_sec": 35.0, "peak_job_memory_mb": 3800.0},
        extract_vhh,
        {"kind": "RFD4_DENOVO_GEN", "molecule_type": "VHH", "mpnn_count": 6, "stage_meta": meta_vhh},
    )
    assert settled_vhh["summary"]["produced"] == 1
    assert settled_vhh["next_jobs"][0]["kind"] == "PROTEINMPNN_DESIGN"
    bb0 = settled_vhh["next_jobs"][0]["backbones"][0]
    assert bb0["binder_chain"] == "H"
    assert len(bb0["design_positions"]) == 7 + 6 + 12
    handoff_vhh = Path(settled_vhh["next_jobs"][0]["handoff_dir"])
    if handoff_vhh.exists():
        shutil.rmtree(handoff_vhh, ignore_errors=True)

    # 2) Minibinder target (IL7RA-like)
    shared_mb = tmp_path / "shared_IL7RA"
    shared_mb.mkdir()
    (shared_mb / "target_input.json").write_text(json.dumps({
        "residue_range": [1, 40],
        "chains": [{"id": "A", "sequence": "A" * 40, "msa": "target_cached.a3m"}],
    }))
    store.upsert_target(
        "IL7RA", molecule_type="minibinder", len_min=40, len_max=100,
        construct_sha256="sha-i", shared_dir=str(shared_mb), ctrl_ipsae_min=0.45, calibrated_vram_gb=16.0,
    )
    store.create_arm("IL7RA-denovo", target_id="IL7RA", epitope_id="E1", engine_mode="BREADTH_DE_NOVO", recipe={})
    parent_mb_cif = _write_bonded_complex_cif(tmp_path / "il7ra_parent.cif", target_len=40, binder_seq="A" * 60)
    store.record_candidate(
        "il7ra-c1", target_id="IL7RA", arm_id="IL7RA-denovo", parent_backbone_id="bb",
        sequence="A" * 60, t0_pass=True, cif_relpath=str(parent_mb_cif),
    )

    stage_mb = tmp_path / "stage_denovo_mb"
    stage_mb.mkdir()
    _, meta_mb = backend._stage_rfd4_denovo(
        {"job_id": "job-dn-mb", "target_id": "IL7RA"},
        {"kind": "RFD4_DENOVO_GEN", "molecule_type": "minibinder", "binder_length": 60, "count": 2, "seed": 99},
        stage_mb,
    )
    spec_mb = json.loads((stage_mb / "generator_spec.json").read_text())
    assert spec_mb["adapter"] == "rfd4_proteina"
    assert spec_mb["rfd4_contig"] == "A1-40,/0,60-60"
    assert spec_mb.get("framework_pdb") is None

    extract_mb = tmp_path / "extract_mb"
    (extract_mb / "output").mkdir(parents=True)
    shutil.copy2(parent_mb_cif, extract_mb / "output/backbone_0.cif")
    settled_mb = backend._settle_extracted_outputs(
        {"job_id": "job-dn-mb", "target_id": "IL7RA", "arm_id": "IL7RA-denovo"},
        {"wall_time_sec": 28.0, "peak_job_memory_mb": 3200.0},
        extract_mb,
        {"kind": "RFD4_DENOVO_GEN", "molecule_type": "minibinder", "mpnn_count": 6, "stage_meta": meta_mb},
    )
    assert settled_mb["summary"]["produced"] == 1
    bb_mb = settled_mb["next_jobs"][0]["backbones"][0]
    assert bb_mb["binder_chain"] == "B"
    assert bb_mb["design_positions"] == list(range(1, 61))
    handoff_mb = Path(settled_mb["next_jobs"][0]["handoff_dir"])
    if handoff_mb.exists():
        shutil.rmtree(handoff_mb, ignore_errors=True)


def test_runtime_calibrated_sharding_and_shard_group_barrier(tmp_path: Path):
    from src.worker.runner import shard_eval_job_spec

    # 1) Fast target (TNFR1 ~45s/pred): 10 candidates fit cleanly in 1 shard (<=12), avoiding load overhead
    fast_spec = {
        "kind": "ESMFOLD2_SCORE",
        "candidates": [{"candidate_id": f"c{i}", "sequence": "A" * 110} for i in range(10)],
        "seeds": [42],
        "n_preds": 10,
    }
    fast_shards = shard_eval_job_spec(fast_spec, target_id="TNFR1", vram_gb=17.0, avg_inference_sec=45.0, target_shard_minutes=25.0)
    assert len(fast_shards) == 1

    # 2) Medium target (TNFA ~480s/pred): 12 candidates -> 4 shards x 3 candidates (~24m/shard)
    med_spec = {
        "kind": "ESMFOLD2_SCORE",
        "candidates": [{"candidate_id": f"c{i}", "sequence": "A" * 120} for i in range(12)],
        "seeds": [42],
        "n_preds": 12,
    }
    med_shards = shard_eval_job_spec(med_spec, target_id="TNFA", vram_gb=17.0, avg_inference_sec=480.0, target_shard_minutes=25.0)
    assert len(med_shards) == 4
    assert all(s["n_preds"] == 3 and s["shard_total"] == 4 for s in med_shards)
    assert len({s["shard_group_id"] for s in med_shards}) == 1

    # 3) Heavy homomer (TFR1 ~5000s/pred): 1 candidate x 4 seeds STABILITY_5SEED -> splits into 4x1 or 2x2 (<=2 cap)
    tfr1_spec = {
        "kind": "STABILITY_5SEED",
        "candidate_ids": ["TFR1-c1"],
        "candidates": ["TFR1-c1"],
        "seeds": [43, 44, 45, 46],
        "n_preds": 4,
    }
    tfr1_shards = shard_eval_job_spec(tfr1_spec, target_id="TFR1", vram_gb=22.0, avg_inference_sec=5000.0, target_shard_minutes=25.0)
    assert len(tfr1_shards) == 4
    assert [s["seeds"] for s in tfr1_shards] == [[43], [44], [45], [46]]

    # 4) End-to-end shard-group barrier in FlywheelRunner:
    # 3 shards dispatch in parallel in 1 tick; round_idx only advances after the FINAL shard settles!
    store = FlywheelStore(tmp_path / "fw_shard.sqlite")
    store.upsert_target(
        "TNFA", molecule_type="VHH", len_min=100, len_max=150,
        construct_sha256="x", shared_dir=str(tmp_path), ctrl_ipsae_min=0.53, calibrated_vram_gb=17.0,
    )
    store.create_arm("TNFA-sh", target_id="TNFA", epitope_id="E1", engine_mode="POINT_POLISH", recipe={"max_rounds": 1})
    for i in range(9):
        store.record_candidate(f"TNFA-c{i}", target_id="TNFA", arm_id="TNFA-sh", parent_backbone_id="bb", sequence="A" * 120, t0_pass=True)

    shards = shard_eval_job_spec(
        {
            "kind": "ESMFOLD2_SCORE",
            "environment": "env_esmfold2_full",
            "candidates": [{"candidate_id": f"TNFA-c{i}", "sequence": "A" * 120} for i in range(9)],
            "seeds": [42],
            "n_preds": 9,
        },
        target_id="TNFA",
        vram_gb=17.0,
        avg_inference_sec=480.0,
        target_shard_minutes=25.0,
    )
    assert len(shards) == 3
    for idx, sh in enumerate(shards):
        store.enqueue_job(f"job-sh-{idx}", arm_id="TNFA-sh", target_id="TNFA", requested_vram_gb=17.0, n_preds_planned=3, payload=sh)

    class _ShardBackend:
        def __init__(self):
            self.finish_ids: set[str] = set()

        def probe_gpus(self):
            return [
                {"host": "n0", "gpu_index": g, "status": "FREE", "free_vram_gb": 24.0, "util_pct": 0}
                for g in range(3)
            ]

        def dispatch_job(self, job, gpu):
            return {"status": "RUNNING", "pid": 100 + gpu["gpu_index"], "remote_workdir": f"/tmp/{job['job_id']}"}

        def inspect_job(self, job):
            return {"status": "SUCCEEDED" if job["job_id"] in self.finish_ids else "RUNNING"}

        def collect_and_score(self, job, scratch_dir):
            p = json.loads(job["payload_json"])
            return [
                {
                    "prediction_id": f"pred-{c['candidate_id']}",
                    "candidate_id": c["candidate_id"],
                    "arm_id": "TNFA-sh",
                    "sequence": c["sequence"],
                    "protocol_digest": "proto",
                    "seed": 42,
                    "tier": "T2",
                    "ipsae_min": 0.56,
                    "plddt_binder": 88.0,
                    "inference_sec": 300.0,
                    "peak_vram_mb": 16000.0,
                }
                for c in p["candidates"]
            ]

        def cleanup_remote(self, job):
            pass

    backend = _ShardBackend()
    runner = FlywheelRunner(store, backend, generator=None, config=RunnerConfig(root_dir=tmp_path / "fw", max_concurrent=4))
    t1 = runner.tick()
    assert len(t1["dispatched"]) == 3  # All 3 shards dispatched in parallel onto 3 GPUs!

    # Complete shard 0 & shard 1 -> arm stays round_idx=0 & ACTIVE
    backend.finish_ids = {"job-sh-0", "job-sh-1"}
    t2 = runner.tick()
    assert t2["settled"] == 2
    arm_mid = store.query_all("SELECT round_idx, status FROM arms WHERE arm_id='TNFA-sh'")[0]
    assert arm_mid["round_idx"] == 0 and arm_mid["status"] == "ACTIVE"

    # Complete final shard 2 -> round_idx advances once to 1 & hits max_rounds=1 -> CONVERGED
    backend.finish_ids.add("job-sh-2")
    t3 = runner.tick()
    assert t3["settled"] == 1
    arm_end = store.query_all("SELECT round_idx, status FROM arms WHERE arm_id='TNFA-sh'")[0]
    assert arm_end["round_idx"] == 1 and arm_end["status"] == "CONVERGED"
