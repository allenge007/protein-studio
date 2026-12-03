import json

from pathlib import Path
import uuid

import pyarrow.parquet as pq
import pytest
import yaml

from src.core.tables import records_table
from src.core.utils import atomic_json
from src.science.scoring.jobs import prepare_job
from src.science.scoring.esmfold2_protocol import device_partition
from src.compute.ssh_cluster import GPUCardState, NodeState, select_gpu_group


def prepared_project(tmp_path):
    project, run = tmp_path / "project", tmp_path / "run"
    repo = Path(__file__).resolve().parents[1]
    names = ["configs/environments/esmfold2_native.yaml", "configs/environments/esmfold2_artifacts.json",
             "configs/scoring_funnel.yaml"]
    frozen = {name: {"content": yaml.safe_load((repo / name).read_text())} for name in names}
    frozen["configs/campaigns/test.yaml"] = {"content": {"protocol": {
        "model": "esmfold2_full", "variant": "full_msa", "optimization_mode": "off",
        "samples": 1, "target_msa": True, "binder_msa": False, "templates": False, "local_seed": 101}}}
    (project / "configs/local").mkdir(parents=True)
    (project / "configs/local/executors.yaml").write_text(yaml.safe_dump({"environments": {
        "env_esmfold2_full": {"weights": "/validated/cache", "min_vram_gb": 20}}}))
    dossier = run / "1_target_dossier"
    dossier.mkdir(parents=True)
    (dossier / "target.a3m").write_text(">query\nACDE\n>homolog\nAC-E\n")
    (dossier / "epitopes.yaml").write_text("epitopes: []\n")
    atomic_json(dossier / "target_input.json", {"residue_range": [72, 75], "chains": [
        {"id": c, "sequence": "ACDE", "msa": "target.a3m"} for c in "ABC"]})
    atomic_json(run / "manifest.json", {"run_uid": str(uuid.uuid4()), "campaign": "test",
                                        "effective_scientific_configs": frozen})
    final = run / "3_final_results"
    final.mkdir()
    pq.write_table(records_table([{"candidate_id": "candidate", "sequence": "FGHIK"}]),
                   final / "candidate_metrics.parquet")
    folder = run / "2_subagent_tasks/S5-T2-001"
    atomic_json(folder / "task_state.json", {"stage": "S5", "tier": "T2", "attempt": 1,
        "key": "fixture", "environment": "env_esmfold2_full", "candidate_ids": ["candidate"]})
    return project, run, folder


def node(name="test", cards=2):
    return NodeState(name, name, True, gpus=[GPUCardState(i, "GPU", 16, 24576, 0, 30,
        "PARTIAL", uuid=f"GPU-{name}{i}", recent_samples=[{"at": t, "util_pct": 0} for t in (0, 10, 20)])
        for i in range(cards)])


@pytest.mark.parametrize('count,trunk', [(2, 1), (3, 2)])
def test_trunk_placement_retains_scientific_inputs_and_original_spec(tmp_path, count, trunk):
    project, run, folder = prepared_project(tmp_path)
    prepare_job(project, run, folder.name, gpu_count=2)
    old = folder / 'attempt_01/input_multi_gpu/scoring_spec.json'
    before = old.read_bytes()
    result = prepare_job(project, run, folder.name, gpu_count=count, trunk_device=trunk,
                         triangle_early_release=True, caller_release=True)
    spec = json.loads((folder / f'attempt_01/input_trunk_cuda{trunk}_{count}gpu/scoring_spec.json').read_text())
    original = json.loads(before)['predictions'][0]
    actual = spec['predictions'][0]
    assert old.read_bytes() == before
    assert actual['chains'] == original['chains']
    for field in ('seed', 'parameters', 'weight_digest', 'target_scope', 'input_digest', 'variant'):
        assert actual['protocol'][field] == original['protocol'][field]
    assert actual['protocol']['cache_key'] != original['protocol']['cache_key']
    assert spec['trunk_device'] == trunk and spec['esmc_offload']
    assert len(result['job_request']['min_vram_gb_per_gpu']) == count


@pytest.mark.parametrize('count,trunk', [(1, 1), (2, 2), (3, None), (3, 1)])
def test_no_unassigned_or_unused_trunk_card(count, trunk):
    with pytest.raises(ValueError):
        device_partition(count, trunk)


def test_three_cards_are_distinct_and_same_node():
    assert select_gpu_group([node('a', 2), node('b', 2)], [20]*3, True) is None
    group = select_gpu_group([node('a', 3)], [20]*3, True)
    assert len(set(group['gpu_uuids'])) == 3


def test_cpu_pair_storage_retains_full_protocol_and_input(tmp_path):
    from src.science.scoring.esmfold2_protocol import esmfold2_context
    project, run, folder = prepared_project(tmp_path)
    prepare_job(project, run, folder.name, caller_release=True)
    old = folder / 'attempt_01/input/scoring_spec.json'
    before = old.read_bytes()
    prepare_job(project, run, folder.name, caller_release=True, lm_pair_offload=True)
    spec = json.loads((folder / 'attempt_01/input_cpu_pair/scoring_spec.json').read_text())
    original = json.loads(before)['predictions'][0]
    actual = spec['predictions'][0]
    assert old.read_bytes() == before and spec['lm_pair_offload']
    assert actual['chains'] == original['chains']
    for field in ('seed', 'parameters', 'weight_digest', 'target_scope', 'input_digest', 'variant'):
        assert actual['protocol'][field] == original['protocol'][field]
    assert actual['protocol']['cache_key'] != original['protocol']['cache_key']
    context = esmfold2_context(project, run, json.loads((run/'manifest.json').read_text()),
                              environment='env_esmfold2_full', fast=False,
                              caller_release=True, lm_pair_offload=True)
    assert context['numerical'] == actual['protocol']['numerical_mode']


def test_cpu_pair_storage_requires_compatible_full_loop(tmp_path):
    project, run, folder = prepared_project(tmp_path)
    with pytest.raises(ValueError, match='requires Full caller_release'):
        prepare_job(project, run, folder.name, lm_pair_offload=True)
