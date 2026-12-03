import json
from pathlib import Path

from src.science.generators.resources import memory_requirement


def pdb(path, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(f'ATOM  {n:5d}  CA  ALA A{n:4d}    {n:8.3f}{0:8.3f}{0:8.3f}  1.00 20.00           C\n' for n in range(1, size + 1)) + 'END\n')


def test_memory_floor_tracks_input_size_and_model_without_lowering_defaults(tmp_path):
    spec = {"adapter": "rfantibody", "source_commit": "pinned", "weights": "/weights/model.pt",
            "count": 2, "target_pdb": "target.pdb", "design_loops": ["H1:7"]}
    for index, size, peak, source in [(1, 10, 2400, "pinned"), (2, 20, 8200, "pinned"), (3, 10, 23000, "different")]:
        root = tmp_path / "runs/campaign/target" / str(index)
        pdb(root / "target.pdb", size)
        path = root / "2_subagent_tasks/S2-001/attempt_01/job_01/collected/artifacts/execution.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"spec": {**spec, "source_commit": source}, "source_commit": source, "peak_job_memory_mb": peak}))
    current = tmp_path / "runs/campaign/current/1"
    pdb(current / "target.pdb", 10)
    result = memory_requirement(tmp_path, current, spec, 6)
    assert result["min_vram_gb"] == 6 and result["measured_floor"]["peak_job_memory_mb"] == 2400
    pdb(current / "target.pdb", 15)
    result = memory_requirement(tmp_path, current, spec, 6)
    assert result["min_vram_gb"] == 9 and result["observed_input_upper_bound"] == 20
    assert result["measured_floor"]["evidence"].endswith("execution.json")
    changed = memory_requirement(tmp_path, current, {**spec, "count": 4}, 6)
    assert changed["min_vram_gb"] == 6 and changed["measured_floor"] is None
    pdb(current / "target.pdb", 30)
    result = memory_requirement(tmp_path, current, spec, 6)
    assert result["observed_input_upper_bound"] is None and result["min_vram_gb"] == 9
