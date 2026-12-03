"""Staging occupancy is a process budget; it is not a second science retry."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

HELPER = Path(__file__).resolve().parents[1] / 'src/compute/gpu_lease.py'
spec = importlib.util.spec_from_file_location('reservation_helper', HELPER)
lease = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lease)


def test_reservation_includes_cuda_context_and_releases_both_devices(tmp_path, monkeypatch):
    budgets = [24064, 22528]
    free = [23982, 22364]  # Matches the observed 3090/A10 context-limited failure.
    contexts = [254, 226]
    allocated = [0, 0]
    released = []
    class Device:
        def __enter__(self): return self
        def __exit__(self, *args): return False
    cuda = SimpleNamespace(mem_get_info=lambda i:(free[i]*1024**2, (free[i]+contexts[i])*1024**2),
        synchronize=lambda i:None, memory_allocated=lambda i=0:allocated[i],
        device=lambda i:Device(), empty_cache=lambda:released.append(True))
    def empty(size, dtype, device):
        i = int(device.split(':')[1]); assert size <= free[i]*1024**2
        allocated[i] = size
        return SimpleNamespace(fill_=lambda value:None)
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(cuda=cuda,empty=empty,uint8='uint8',OutOfMemoryError=RuntimeError))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','GPU-first,GPU-second')
    monkeypatch.setattr(lease,'process_memory_mb',lambda gpu:contexts[['GPU-first','GPU-second'].index(gpu)])
    (tmp_path/'inputs_ready').touch()
    lease.reserve(str(tmp_path),budgets[0],5,json.dumps(budgets))
    record=json.loads((tmp_path/'reservation_active.json').read_text())
    for i, device in enumerate(record['devices']):
        assert device['context_mb']+device['tensor_mb'] <= budgets[i]-128
        assert device['tensor_mb'] > budgets[i]-512
    assert len(released)==2 and (tmp_path/'reservation_released.json').exists()


def test_reservation_does_not_shrink_to_fit_competing_memory():
    with pytest.raises(MemoryError,match='actual CUDA free'):
        lease.reservation_tensor_mb(24064,254,22000)


def test_shared_register_uses_actual_free_not_total_minus_used(tmp_path,monkeypatch):
    responses=iter(['19000\n',''])
    monkeypatch.setattr(lease.subprocess,'check_output',lambda *a,**kw:next(responses))
    with pytest.raises(RuntimeError,match='memory changed'):
        lease.register(str(tmp_path),'GPU-test',42,'/job',20000,2)
    assert not list(tmp_path.glob('*.json'))


def test_missing_context_measurement_does_not_assume_zero(monkeypatch):
    monkeypatch.setattr(lease.subprocess,'check_output',lambda *a,**kw:'GPU-other, 123, 200\n')
    with pytest.raises(RuntimeError,match='not yet observable'):
        lease.process_memory_mb('GPU-target')


def test_reservation_legacy_pytorch_without_mem_get_info_or_oom_class(tmp_path, monkeypatch):
    import os
    class Device:
        def __enter__(self): return self
        def __exit__(self, *args): return False
    cuda = SimpleNamespace(
        synchronize=lambda i: None,
        memory_allocated=lambda i=0: 0,
        device=lambda i: Device(),
        empty_cache=lambda: None,
    )
    def empty(size, dtype, device):
        return SimpleNamespace(fill_=lambda value: None)
    # torch < 1.13 lacks torch.cuda.mem_get_info and torch.OutOfMemoryError
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=cuda, empty=empty, uint8='uint8'))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-legacy')
    pid = os.getpid()
    def fake_nvidia_smi(cmd, **kw):
        if '--query-gpu=memory.free,memory.total' in cmd:
            return '24000, 24576\n'
        return f'GPU-legacy, {pid}, 256\n'
    monkeypatch.setattr(lease.subprocess, 'check_output', fake_nvidia_smi)
    (tmp_path / 'inputs_ready').touch()
    lease.reserve(str(tmp_path), 20000, 5)
    assert (tmp_path / 'reservation_released.json').exists()
    active = json.loads((tmp_path / 'reservation_active.json').read_text())
    assert active['devices'][0]['cuda_free_mb'] == 24000
    assert active['devices'][0]['cuda_total_mb'] == 24576

    # OOM error without torch.OutOfMemoryError class still classifies cleanly as reservation_oom
    def oom_empty(size, dtype, device):
        raise RuntimeError("CUDA out of memory")
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=cuda, empty=oom_empty, uint8='uint8'))
    with pytest.raises(RuntimeError, match='CUDA out of memory'):
        lease.reserve(str(tmp_path), 20000, 5)
    err = json.loads((tmp_path / 'reservation_error.json').read_text())
    assert err['kind'] == 'reservation_oom'
