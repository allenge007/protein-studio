"""Regression: a CUDA-only task interpreter with no PyTorch can still stage a lease.

BindCraft2 (JAX) ships neither torch nor a torch CUDA runtime, yet the recorded
dispatcher runs `gpu_lease.py reserve` with the task's own `reservation_python`.
The staging helper must hold real VRAM through the CUDA driver API instead of
failing on `import torch` (the original S2-001 fault: BLOCKED, zero candidates).
"""
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

HELPER = Path(__file__).resolve().parents[1] / 'src/compute/gpu_lease.py'
spec = importlib.util.spec_from_file_location('gpu_lease_torch_free', HELPER)
lease = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lease)


class _FakeDriver:
    """Record committed MiB and make it observable through the nvidia-smi shim."""
    def __init__(self, state):
        self.state = state
        self.state['calls'].append('__init__')

    def init_context(self, index):
        self.state['held'] += 4  # touched context probe
        self.state['calls'].append(('init_context', index))
        return index

    def allocate(self, handle, mb):
        self.state['held'] += int(mb)
        self.state['calls'].append(('allocate', handle, int(mb)))
        return int(mb) * 1024 * 1024

    def release(self):
        self.state['released'] += 1
        self.state['held'] = 0
        self.state['calls'].append('release')


def _install_torch_free(monkeypatch, free_mb=23881, total_mb=24576):
    """Force the exact fault condition and stub only external measurements."""
    monkeypatch.setitem(sys.modules, 'torch', None)  # import torch -> ModuleNotFoundError
    state = {'held': 0, 'released': 0, 'calls': [], 'base_context_mb': 250}
    monkeypatch.setattr(lease, '_CudaDriverReservation', lambda: _FakeDriver(state))

    def nvidia_smi(argv, **kw):
        if '--query-gpu=memory.free,memory.total' in argv:
            return f'{free_mb}, {total_mb}\n'
        if '--query-compute-apps=gpu_uuid,pid,used_memory' in argv:
            return f'GPU-a, {os.getpid()}, {state["base_context_mb"] + state["held"]}\n'
        raise AssertionError(f'unexpected nvidia-smi query: {argv}')

    monkeypatch.setattr(lease.subprocess, 'check_output', nvidia_smi)
    return state


def test_no_torch_still_writes_active_and_released_lease(tmp_path, monkeypatch):
    state = _install_torch_free(monkeypatch)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-a')
    (tmp_path / 'inputs_ready').touch()

    # The original failure raised ModuleNotFoundError: torch here.
    lease.reserve(str(tmp_path), 10240, 5)

    assert not (tmp_path / 'reservation_error.json').exists()
    active = json.loads((tmp_path / 'reservation_active.json').read_text())
    released = json.loads((tmp_path / 'reservation_released.json').read_text())
    assert active['backend'] == 'cuda_driver'
    assert active['memory_mb'] == 10240 and active['timeout_sec'] == 5
    assert active['pid'] == os.getpid()
    device = active['devices'][0]
    assert device['gpu_uuid'] == 'GPU-a' and device['context_mb'] == 254
    assert device['cuda_free_mb'] == 23881 and device['cuda_total_mb'] == 24576
    assert device['tensor_mb'] > 0 and device['cuda_allocated_bytes'] == device['tensor_mb'] * 1024 * 1024
    # Real observable process occupancy, not a zero-byte virtual reservation.
    assert device['process_memory_mb'] > 9000
    assert active['cuda_allocated_bytes'] == device['cuda_allocated_bytes']
    assert released['reason'] == 'inputs_ready'
    assert state['released'] == 1
    assert state['calls'][-1] == 'release'


def test_torch_path_is_unchanged_when_torch_is_available(tmp_path, monkeypatch):
    class Device:
        def __enter__(self): return self
        def __exit__(self, *args): return False
    cuda = SimpleNamespace(mem_get_info=lambda i: (24000 * 1024**2, 24576 * 1024**2),
                           synchronize=lambda i: None, memory_allocated=lambda i=0: 0,
                           device=lambda i: Device(), empty_cache=lambda: None)
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(
        cuda=cuda, empty=lambda size, dtype, device: SimpleNamespace(fill_=lambda v: None),
        uint8='uint8', OutOfMemoryError=RuntimeError))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-a')
    monkeypatch.setattr(lease, 'process_memory_mb', lambda gpu: 254)
    monkeypatch.setattr(lease, '_CudaDriverReservation',
                        lambda: pytest.fail('torch-free fallback used with torch importable'))
    (tmp_path / 'inputs_ready').touch()
    lease.reserve(str(tmp_path), 10240, 5)
    active = json.loads((tmp_path / 'reservation_active.json').read_text())
    assert 'backend' not in active
    assert active['devices'][0]['cuda_free_mb'] == 24000
    assert (tmp_path / 'reservation_released.json').exists()


def test_torch_free_reservation_refuses_insufficient_capacity(tmp_path, monkeypatch):
    state = _install_torch_free(monkeypatch, free_mb=9000)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-a')
    (tmp_path / 'inputs_ready').touch()
    with pytest.raises(MemoryError, match='actual CUDA free memory'):
        lease.reserve(str(tmp_path), 10240, 5)
    assert not (tmp_path / 'reservation_active.json').exists()
    assert not (tmp_path / 'reservation_released.json').exists()
    err = json.loads((tmp_path / 'reservation_error.json').read_text())
    assert err['kind'] == 'reservation_capacity' and err['backend'] == 'cuda_driver'
    assert state['released'] == 1  # committed bytes released on failure


def test_nvidia_smi_mem_info_validates_live_measurements(monkeypatch):
    monkeypatch.setattr(lease.subprocess, 'check_output', lambda *a, **kw: '12000, 24576\n')
    assert lease._nvidia_smi_mem_info_mb('GPU-a') == (12000, 24576)
    monkeypatch.setattr(lease.subprocess, 'check_output', lambda *a, **kw: '25000, 24576')
    with pytest.raises(ValueError, match='Invalid GPU memory'):
        lease._nvidia_smi_mem_info_mb('GPU-a')


def test_cuda_driver_backend_commits_and_frees_real_device_bytes(monkeypatch):
    calls = []

    class Fn:
        def __init__(self, name, outputs):
            self.name, self.outputs = name, outputs
            self.argtypes = self.restype = None
        def __call__(self, *args):
            calls.append((self.name, args))
            out = self.outputs.get(self.name)
            if out is not None and args and hasattr(args[0], '_obj'):
                args[0]._obj.value = out  # emulate cuDeviceGet/cuCtxCreate/cuMemAlloc writes
            return 0

    class Lib:
        def __init__(self):
            self.fns = {}
            self.looked_up = []
        def __getattr__(self, name):
            self.looked_up.append(name)
            base = name[:-3] if name.endswith('_v2') else name
            if base not in self.fns:
                self.fns[base] = Fn(base, {'cuDeviceGet': 7, 'cuCtxCreate': 1234, 'cuMemAlloc': 9999})
            return self.fns[base]

    lib = Lib()
    monkeypatch.setattr(ctypes, 'CDLL', lambda name: lib)

    driver = lease._CudaDriverReservation()
    handle = driver.init_context(0)
    assert driver.allocate(handle, 2) == 2 * 1024 * 1024
    assert driver.allocate(handle, 0) == 0  # never call cuMemAlloc with a zero size
    driver.release()

    assert 'cuMemAlloc_v2' in lib.looked_up and 'cuCtxCreate_v2' in lib.looked_up
    names = [name for name, _ in calls]
    assert names[0] == 'cuInit'
    assert names.count('cuMemAlloc') == 2  # context probe + 2 MiB block
    assert names.count('cuMemsetD8') == 2  # physical bytes committed, not virtual
    assert names.count('cuCtxSynchronize') == 2
    assert names.count('cuMemFree') == 2 and 'cuCtxDestroy' in names
    assert driver.contexts == []
