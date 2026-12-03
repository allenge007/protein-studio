"""Small remote helper: cooperative memory accounting and bounded CUDA input staging."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def register(directory, gpu_uuid, worker_pid, job_dir, budget_mb, max_jobs):
    """Caller holds the short allocation lock; never count observed memory twice."""
    root = Path(directory)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    leases = []
    for path in root.glob("*.json"):
        lease = json.loads(path.read_text())
        process = Path("/proc") / str(lease["pid"]) / "cmdline"
        if not process.exists() or (lease["job_dir"] + "/worker.sh").encode() not in process.read_bytes():
            path.unlink(missing_ok=True)
            continue
        leases.append(lease)
    if len(leases) >= int(max_jobs):
        raise RuntimeError("Shared GPU job limit reached")
    metrics = subprocess.check_output(["nvidia-smi", "-i", gpu_uuid, "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
    free = int(metrics.strip())
    processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"], text=True)
    observed = {}
    for row in csv.reader(processes.splitlines(), skipinitialspace=True):
        if row[0] != gpu_uuid:
            continue
        try:
            group, memory = os.getpgid(int(row[1])), int(row[2])
        except (ProcessLookupError, ValueError):
            continue
        observed[group] = observed.get(group, 0) + memory
    extra = sum(max(0, lease["budget_mb"] - observed.get(lease["pid"], 0)) for lease in leases)
    if free - extra < int(budget_mb):
        raise RuntimeError("GPU memory changed or is reserved for another active batch")
    lease = {"pid": int(worker_pid), "job_dir": job_dir, "budget_mb": int(budget_mb), "gpu_uuid": gpu_uuid}
    (root / (str(worker_pid) + ".json")).write_text(json.dumps(lease))


def process_memory_mb(gpu_uuid):
    rows = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                                   "--format=csv,noheader,nounits"], text=True)
    matching = [int(row[2]) for row in csv.reader(rows.splitlines(), skipinitialspace=True)
                if len(row) == 3 and row[0] == gpu_uuid and int(row[1]) == os.getpid()]
    if not matching:
        raise RuntimeError('CUDA context memory is not yet observable for the reservation process')
    return sum(matching)


def reservation_tensor_mb(budget_mb, context_mb, free_mb):
    # The budget is process occupancy, not tensor bytes. Leave 128 MiB for the
    # staging helper's allocator/kernel bookkeeping; do not lower job admission.
    tensor_mb = max(0, (int(budget_mb) - int(context_mb) - 128) // 2 * 2)
    if tensor_mb > free_mb - 128:
        raise MemoryError("Reservation budget does not fit the actual CUDA free memory")
    return tensor_mb


def cuda_mem_info_bytes(torch, index, gpu_uuid):
    """Return (free_bytes, total_bytes), falling back to nvidia-smi on PyTorch < 1.13."""
    if hasattr(torch.cuda, "mem_get_info"):
        return torch.cuda.mem_get_info(index)
    # Initialize this device's CUDA context before sampling free memory on PyTorch < 1.13.
    probe = torch.empty(1, dtype=torch.uint8, device=f"cuda:{index}")
    torch.cuda.synchronize(index)
    del probe
    raw = subprocess.check_output(
        ["nvidia-smi", "-i", gpu_uuid, "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    free_mb, total_mb = (int(part.strip()) for part in raw.split(",", 1))
    return free_mb * 1024 * 1024, total_mb * 1024 * 1024


class _CudaDriverReservation:
    """Hold committed VRAM through the CUDA driver API, with no ML framework.

    ``reservation_python`` is the task's own interpreter. CUDA-only/JAX
    environments such as BindCraft2 ship no PyTorch, so the input-staging lease
    must be able to hold memory with just libcuda and the standard library.
    """
    def __init__(self):
        import ctypes
        self.ct = ctypes
        lib = ctypes.CDLL("libcuda.so.1")
        self.lib = lib

        def api(name, argtypes):
            # Modern drivers expose 64-bit _v2 entry points; plain symbols remain
            # available for calls that have no v2 variant.
            fn = getattr(lib, name + "_v2", None) or getattr(lib, name)
            fn.argtypes, fn.restype = argtypes, ctypes.c_int
            return fn

        self.cuInit = api("cuInit", [ctypes.c_uint])
        self.cuDeviceGet = api("cuDeviceGet", [ctypes.POINTER(ctypes.c_int), ctypes.c_int])
        self.cuCtxCreate = api("cuCtxCreate", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int])
        self.cuCtxSetCurrent = api("cuCtxSetCurrent", [ctypes.c_void_p])
        self.cuMemAlloc = api("cuMemAlloc", [ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t])
        self.cuMemsetD8 = api("cuMemsetD8", [ctypes.c_size_t, ctypes.c_ubyte, ctypes.c_size_t])
        self.cuMemFree = api("cuMemFree", [ctypes.c_size_t])
        self.cuCtxSynchronize = api("cuCtxSynchronize", [])
        self.cuCtxDestroy = api("cuCtxDestroy", [ctypes.c_void_p])
        self._check(self.cuInit(0), "cuInit")
        self.contexts = []

    def _check(self, rc, label):
        if rc:
            if rc == 2:
                raise MemoryError(f"CUDA driver {label} out of memory (CUresult={rc})")
            raise RuntimeError(f"CUDA driver {label} failed (CUresult={rc})")

    def init_context(self, index):
        """Create this device's context and make its VRAM observable to nvidia-smi."""
        ct = self.ct
        device = ct.c_int()
        self._check(self.cuDeviceGet(ct.byref(device), index), "cuDeviceGet")
        ctx = ct.c_void_p()
        self._check(self.cuCtxCreate(ct.byref(ctx), 0, device.value), "cuCtxCreate")
        self.contexts.append([ctx, []])
        handle = len(self.contexts) - 1
        # A touched buffer commits the context's own memory, so process_memory_mb
        # can observe this reservation process before we sample free VRAM.
        self.allocate(handle, 4)
        return handle

    def allocate(self, handle, mb):
        """cuMemAlloc + cuMemsetD8 commit real device bytes, not a virtual promise."""
        ct = self.ct
        nbytes = int(mb) * 1024 * 1024
        if nbytes <= 0:
            return 0
        self._check(self.cuCtxSetCurrent(self.contexts[handle][0]), "cuCtxSetCurrent")
        ptr = ct.c_size_t()
        self._check(self.cuMemAlloc(ct.byref(ptr), nbytes), "cuMemAlloc")
        self.contexts[handle][1].append(ptr.value)
        self._check(self.cuMemsetD8(ptr.value, 0, nbytes), "cuMemsetD8")
        self._check(self.cuCtxSynchronize(), "cuCtxSynchronize")
        return nbytes

    def release(self):
        for ctx, ptrs in self.contexts:
            try:
                self.cuCtxSetCurrent(ctx)
                for ptr in ptrs:
                    self.cuMemFree(ptr)
                self.cuCtxDestroy(ctx)
            except Exception:
                # Process exit also tears down the context; a best-effort cleanup
                # failure must never mask the recorded reservation result.
                pass
        self.contexts = []


def _nvidia_smi_mem_info_mb(gpu_uuid):
    """Sample live free/total MiB once the reservation context is initialized."""
    raw = subprocess.check_output(
        ["nvidia-smi", "-i", gpu_uuid,
         "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
        text=True).strip().splitlines()[0]
    free_mb, total_mb = (int(part.strip()) for part in raw.split(",", 1))
    if not 0 <= free_mb <= total_mb or total_mb <= 0:
        raise ValueError("Invalid GPU memory query result")
    return free_mb, total_mb


def _reserve_cuda_driver(job_dir, memory_mb, timeout_sec, budgets_json):
    """Torch-free input staging; mirrors the PyTorch lease's file contract."""
    root = Path(job_dir)
    budgets = json.loads(budgets_json) if budgets_json else [int(memory_mb)]
    visible = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    devices = []
    driver = None
    index = 0
    try:
        driver = _CudaDriverReservation()
        for index, budget in enumerate(budgets):
            gpu_uuid = visible[index]
            handle = driver.init_context(index)  # Initialize this context first.
            free_mb, total_mb = _nvidia_smi_mem_info_mb(gpu_uuid)
            context = process_memory_mb(gpu_uuid)
            detail = {"index": index, "gpu_uuid": gpu_uuid, "memory_mb": int(budget),
                      "context_mb": context, "cuda_free_mb": free_mb, "cuda_total_mb": total_mb}
            devices.append(detail)
            amount = reservation_tensor_mb(budget, context, free_mb)
            allocated = driver.allocate(handle, amount)
            detail.update(tensor_mb=amount, cuda_allocated_bytes=allocated,
                          process_memory_mb=process_memory_mb(gpu_uuid))
    except Exception as exc:
        if driver is not None:
            driver.release()
        is_oom = "out of memory" in str(exc).lower()
        (root / "reservation_error.json").write_text(json.dumps({
            "kind": "reservation_oom" if is_oom else
                    "reservation_capacity" if isinstance(exc, MemoryError) else "reservation_device_failure",
            "reason": str(exc)[:1500], "devices": devices, "gpu_uuid": visible[index],
            "backend": "cuda_driver", "at": time.time()}))
        raise
    (root / "reservation_active.json").write_text(json.dumps({
        "pid": os.getpid(), "memory_mb": int(memory_mb), "created_at": time.time(),
        "timeout_sec": int(timeout_sec),
        "cuda_allocated_bytes": sum(d["cuda_allocated_bytes"] for d in devices),
        "devices": devices, "backend": "cuda_driver"}))
    try:
        deadline = time.monotonic() + int(timeout_sec)
        while not (root / "inputs_ready").exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("Input-staging reservation expired; memory released without computation")
            time.sleep(.25)
    finally:
        driver.release()
    (root / "reservation_released.json").write_text(json.dumps({"at": time.time(), "reason": "inputs_ready"}))


def reserve(job_dir, memory_mb, timeout_sec, budgets_json=None):
    """Occupy only the committed job's requested bytes until input-ready or expiry."""
    try:
        import torch
    except ImportError:
        # CUDA-only task interpreters (e.g. BindCraft2/JAX) have no PyTorch.
        # Never fail the lease on an ML-framework import the job does not need.
        return _reserve_cuda_driver(job_dir, memory_mb, timeout_sec, budgets_json)
    root = Path(job_dir)
    budgets = json.loads(budgets_json) if budgets_json else [int(memory_mb)]
    held = []
    devices = []
    visible = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    index = 0
    try:
        for index, budget in enumerate(budgets):
            free, total = cuda_mem_info_bytes(torch, index, visible[index])  # Initialize this context first.
            context = process_memory_mb(visible[index])
            detail = {"index":index, "gpu_uuid":visible[index], "memory_mb":int(budget),
                      "context_mb":context, "cuda_free_mb":free // (1024 * 1024),
                      "cuda_total_mb":total // (1024 * 1024)}
            devices.append(detail)
            amount = reservation_tensor_mb(budget, context, detail['cuda_free_mb'])
            block = torch.empty(amount * 1024 * 1024, dtype=torch.uint8, device=f"cuda:{index}")
            block.fill_(0)
            held.append(block)
            torch.cuda.synchronize(index)
            detail.update(tensor_mb=amount, cuda_allocated_bytes=torch.cuda.memory_allocated(index),
                          process_memory_mb=process_memory_mb(visible[index]))
    except Exception as exc:
        oom_cls = getattr(torch, "OutOfMemoryError", ())
        is_oom = (bool(oom_cls) and isinstance(exc, oom_cls)) or "out of memory" in str(exc).lower()
        (root / 'reservation_error.json').write_text(json.dumps({
            'kind':'reservation_oom' if is_oom else
                   'reservation_capacity' if isinstance(exc, MemoryError) else 'reservation_device_failure',
            'reason':str(exc)[:1500], 'devices':devices, 'gpu_uuid':visible[index], 'at':time.time()}))
        raise
    (root / "reservation_active.json").write_text(json.dumps({"pid": os.getpid(), "memory_mb": int(memory_mb),
        "created_at": time.time(), "timeout_sec": int(timeout_sec), "cuda_allocated_bytes": torch.cuda.memory_allocated(),
        "devices": devices}))
    deadline = time.monotonic() + int(timeout_sec)
    while not (root / "inputs_ready").exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("Input-staging reservation expired; memory released without computation")
        time.sleep(.25)
    del held
    del block
    for index in range(len(budgets)):
        with torch.cuda.device(index):
            torch.cuda.empty_cache()
    (root / "reservation_released.json").write_text(json.dumps({"at": time.time(), "reason": "inputs_ready"}))


if __name__ == "__main__":
    if sys.argv[1] == "register":
        register(*sys.argv[2:])
    else:
        reserve(*sys.argv[2:])
