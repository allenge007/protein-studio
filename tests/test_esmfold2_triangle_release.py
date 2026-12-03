"""Arithmetic and control-flow fixtures for the triangle release path.

What this file does check: the element-wise arithmetic of the patched forward equals a
straightforward out-of-place transcription of the pinned stock arithmetic, the patched chunked
contraction equals the sum of its chunks in the same order for both flow directions, the
guards (inference only, stock backend) still refuse, and the number of full-width buffers the
forward asks for is bounded.

What this file does NOT check, and must not be read as evidence for: torch storage aliasing,
tensor lifetimes, allocator behaviour or peak memory. The stand-ins here are NumPy arrays:
``FakeTensor.sigmoid_``/``mul_``/``__setitem__`` rebind ``self.array`` to a fresh array instead of
mutating shared storage, ``split``/``chunk`` are ``np.split`` copies rather than strided views, the
ledger records only the buffers this fixture knows how to see, and the projections and
normalisations are plain array multiplications that the ledger never accounts for. Any statement
about retained storage or peak VRAM has to come from the measured PyTorch probe on the cluster
(validation/allocator-sample/collected-storage-probe/artifacts/probe.json) or from the storage
trace the real cofold job writes, not from this file.
"""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src.science.scoring import esmfold2_runner

FLOWS = {"outgoing": "bikd,bjkd->bijd", "incoming": "bkid,bkjd->bijd"}


class Ledger:
    """Records the buffers this fixture can see, so call shapes are counted, not assumed."""

    def __init__(self):
        self.allocations = []
        self.in_place_ops = []
        self.writes = []

    def allocate(self, label, array):
        self.allocations.append({"label": label, "elements": int(np.asarray(array).size)})

    def in_place(self, label, elements):
        self.in_place_ops.append({"label": label, "elements": int(elements)})

    def write(self, label, array):
        self.writes.append({"label": label, "elements": int(np.asarray(array).size)})

    def allocations_of_at_least(self, elements):
        return [entry for entry in self.allocations if entry["elements"] >= elements]


class FakeTensor:
    """NumPy-backed stand-in with the call shapes of a strided torch tensor."""

    def __init__(self, array, ledger, label="tensor"):
        self.array = np.asarray(array, dtype=np.float64)
        self.ledger = ledger
        self.label = label

    @property
    def shape(self):
        return self.array.shape

    def numel(self):
        return int(self.array.size)

    def element_size(self):
        return 4

    @property
    def device(self):
        return "cpu"

    def new_ones(self, shape):
        ones = np.ones(shape)
        self.ledger.allocate("visibility", ones)
        return FakeTensor(ones, self.ledger, "visibility")

    def new_empty(self, shape):
        empty = np.empty(shape)
        self.ledger.allocate("new_empty_of_" + self.label, empty)
        return FakeTensor(empty, self.ledger, "new_empty")

    def sigmoid_(self):
        self.ledger.in_place("sigmoid_", self.array.size)
        self.array = 1.0 / (1.0 + np.exp(-self.array))
        return self

    def mul_(self, other):
        self.ledger.in_place("mul_", self.array.size)
        self.array = self.array * value_of(other)
        return self

    def float(self):
        return self

    def unsqueeze(self, dim):
        return FakeTensor(np.expand_dims(self.array, dim), self.ledger, "unsqueeze")

    def chunk(self, pieces, dim=-1):
        return tuple(FakeTensor(part, self.ledger, "chunk") for part in np.split(self.array, pieces, axis=dim))

    def split(self, size, dim=-1):
        # A strided split is a view: it copies nothing, so it is not recorded as an allocation.
        count = self.array.shape[dim] // size
        bounds = np.cumsum([0] + [size] * count)
        return tuple(FakeTensor(part, self.ledger, "split") for part in np.split(self.array, bounds[1:-1], axis=dim))

    def __getitem__(self, key):
        return FakeTensor(self.array[key], self.ledger, "slice")

    def __setitem__(self, key, value):
        self.ledger.write("routed_slice", value_of(value))
        self.array[key] = value_of(value)

    def __mul__(self, other):
        product = self.array * value_of(other)
        self.ledger.allocate("mul_out", product)
        return FakeTensor(product, self.ledger, "mul_out")

    __rmul__ = __mul__


def value_of(tensor):
    return tensor.array if isinstance(tensor, FakeTensor) else np.asarray(tensor)


def fake_torch(ledger, grad_enabled=False):
    def forbidden(name):
        def call(*args, **kwargs):
            raise AssertionError(f"triangle release called allocating torch.{name}")
        return call

    def sigmoid(tensor):
        # The output gate is one bundle-quarter wide: the stock allocating call is left alone there.
        result = 1.0 / (1.0 + np.exp(-value_of(tensor)))
        ledger.allocate("sigmoid_out", result)
        return FakeTensor(result, ledger, "sigmoid_out")

    def einsum(equation, left, right):
        left_array, right_array = value_of(left), value_of(right)
        result = np.einsum(equation, left_array, right_array)
        ledger.allocate("einsum_out", result)
        return FakeTensor(result, ledger, "einsum_out")

    def empty(shape, dtype=None, device=None):
        # Only the routed buffer is requested through torch.empty; its dtype widening is exact, which
        # the numeric comparison against the allocating form covers.
        buffer = np.empty(shape)
        ledger.allocate("float32_routed_buffer", buffer)
        return FakeTensor(buffer, ledger, "float32_routed_buffer")

    return SimpleNamespace(is_grad_enabled=lambda: grad_enabled, sigmoid=sigmoid, einsum=einsum,
                           empty=empty, float32="float32", mul=forbidden("mul"),
                           bmm=forbidden("bmm"), cuda=None)


def project(tensor, weight):
    array = value_of(tensor)
    result = array @ weight if weight is not None else array
    ledger = getattr(tensor, "ledger", None)
    if ledger is not None:
        ledger.allocate("projection", result)
    return FakeTensor(result, ledger, "projection")


def contract(left, right, equation="bikd,bjkd->bijd"):
    return FakeTensor(np.einsum(equation, value_of(left), value_of(right)),
                      getattr(left, "ledger", None), "contraction")


def build_block(latent=2, pairs=3, channels=4, chunk_size=2, flow="outgoing"):
    """A block whose bundle is four latent groups wide, as the split expects."""
    rng = np.random.default_rng(7)
    weights = {"bundle": rng.normal(size=(channels, 4 * latent)), "mix": rng.normal(size=(latent, latent)),
               "emit": rng.normal(size=(latent, latent)), "gate": rng.normal(size=(channels, latent))}
    module = SimpleNamespace(
        _use_kernels=False, _chunk_size=chunk_size, latent_channels=latent, flow=flow, _row_block=2,
        _einsum_equation=FLOWS[flow],
        norm_start=lambda tensor: FakeTensor(value_of(tensor), getattr(tensor, "ledger", None), "norm"),
        norm_mix=lambda tensor: project(tensor, weights["mix"]),
        proj_bundle=lambda tensor: project(tensor, weights["bundle"]),
        proj_emit=lambda tensor: project(tensor, weights["emit"]),
        proj_gate=lambda tensor: project(tensor, weights["gate"]),
        _triangular_contract_chunked=lambda left, right, size: contract(left, right),
        _triangular_contract=contract,
    )
    return module, rng, (1, pairs, pairs, channels), weights


def reference_forward(module, weights, pair_grid, visibility):
    """Out-of-place transcription of the pinned stock arithmetic."""
    normalized = value_of(pair_grid)
    bundled = normalized @ weights["bundle"]
    signal, gate = np.split(bundled, 2, axis=-1)
    routed = signal * (1.0 / (1.0 + np.exp(-gate))) * value_of(visibility)[..., None]
    left, right = np.split(routed, 2, axis=-1)
    mixed = (np.einsum(FLOWS[module.flow], left, right) @ weights["mix"]) @ weights["emit"]
    gate_out = 1.0 / (1.0 + np.exp(-(normalized @ weights["gate"])))
    return mixed * gate_out


def run_forward(module, ledger, pair_grid, visibility, monkeypatch, grad_enabled=False):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(ledger, grad_enabled=grad_enabled))
    return esmfold2_runner.triangle_forward_release(module, pair_grid, visibility=visibility)


def setup(monkeypatch):
    ledger = Ledger()
    module, rng, shape, weights = build_block()
    pair_grid = FakeTensor(rng.normal(size=shape), ledger, "pair_grid")
    visibility = FakeTensor(rng.uniform(size=shape[:3]), ledger, "visibility")
    return ledger, module, weights, shape, pair_grid, visibility


def test_no_full_width_bundle_is_ever_allocated(monkeypatch):
    ledger, module, weights, shape, pair_grid, visibility = setup(monkeypatch)
    _, rows, columns, channels = shape
    bundle_elements = rows * columns * 4 * module.latent_channels
    routed_elements = rows * columns * 2 * module.latent_channels
    run_forward(module, ledger, pair_grid, visibility, monkeypatch)
    # The whole four-group bundle is never materialised: it only exists one row block at a time.
    assert ledger.allocations_of_at_least(bundle_elements) == []
    # Exactly one output buffer survives for the contraction, and it is half the bundle wide.
    assert [entry["elements"] for entry in ledger.allocations
            if entry["label"] == "float32_routed_buffer"] == [routed_elements]
    # Projections stay proportional to a row block (row_block=2 here), not to the whole grid.
    block_allocations = [entry["elements"] for entry in ledger.allocations if entry["label"] == "projection"]
    assert max(block_allocations) <= 2 * columns * 4 * module.latent_channels


def test_forward_is_numerically_identical_to_the_allocating_form(monkeypatch):
    ledger, module, weights, shape, pair_grid, visibility = setup(monkeypatch)
    expected = reference_forward(module, weights, pair_grid, visibility)
    result = run_forward(module, ledger, pair_grid, visibility, monkeypatch)
    assert np.array_equal(result.array, expected)


def test_forward_matches_without_chunking_and_without_visibility(monkeypatch):
    for chunk_size in (2, None):
        ledger, module, weights, shape, pair_grid, visibility = setup(monkeypatch)
        module._chunk_size = chunk_size
        for mask in (visibility, None):
            result = run_forward(module, ledger, pair_grid, mask, monkeypatch)
            effective = mask if mask is not None else FakeTensor(np.ones(shape[:3]), ledger)
            assert np.array_equal(result.array, reference_forward(module, weights, pair_grid, effective))


@pytest.mark.parametrize("flow", sorted(FLOWS))
def test_contraction_chunks_fill_one_buffer_in_the_pinned_order(monkeypatch, flow):
    """Control fixture: same einsum per chunk, same order, one output buffer instead of a cat."""
    rng = np.random.default_rng(11)
    left = rng.normal(size=(1, 5, 5, 2))
    right = rng.normal(size=(1, 5, 5, 2))
    ledger = Ledger()
    monkeypatch.setitem(sys.modules, "torch", fake_torch(ledger))
    module = SimpleNamespace(flow=flow, _einsum_equation=FLOWS[flow])
    out = esmfold2_runner.triangular_contract_chunked_into(module, FakeTensor(left, ledger),
                                                           FakeTensor(right, ledger), 2)
    # Reference: the pinned helper's behaviour, i.e. the same chunks concatenated along dim=1.
    chunks, length = [], left.shape[1] if flow == "outgoing" else left.shape[2]
    for start in range(0, length, 2):
        end = min(start + 2, length)
        source = left[:, start:end] if flow == "outgoing" else left[:, :, start:end]
        chunks.append(np.einsum(FLOWS[flow], source, right))
    assert out.shape == (1, length, length, 2)
    assert np.array_equal(out.array, np.concatenate(chunks, axis=1))
    assert np.array_equal(out.array, np.einsum(FLOWS[flow], left, right))
    assert [entry["elements"] for entry in ledger.allocations
            if entry["label"] == "new_empty_of_einsum_out"] == [out.array.size]
    # One output buffer for the whole contraction, never a list of chunk-sized ones kept alive.
    assert sum(entry["elements"] for entry in ledger.allocations
               if entry["label"] == "einsum_out") == out.array.size


def test_release_refuses_grad_and_kernel_backends(monkeypatch):
    ledger, module, weights, shape, pair_grid, visibility = setup(monkeypatch)
    with pytest.raises(RuntimeError):
        run_forward(module, ledger, pair_grid, None, monkeypatch, grad_enabled=True)
    module._use_kernels = True
    with pytest.raises(RuntimeError):
        run_forward(module, ledger, pair_grid, None, monkeypatch)
    module._use_kernels = False
    result = run_forward(module, ledger, pair_grid, None, monkeypatch)
    labels = [entry["label"] for entry in ledger.allocations]
    assert labels.count("float32_routed_buffer") == 1        # exactly one routed buffer
    assert labels[-1] == "sigmoid_out"                    # the stock output gate, one quarter wide
    # The contracted default is the pinned upstream helper (its chunk list is measured, not assumed,
    # which is why the preallocated alternative is not used). What this fixture can still control is
    # that no full-width projection buffer is ever requested and that only one routed buffer exists.
    assert [entry["label"] for entry in ledger.allocations
            if entry["label"] == "float32_routed_buffer"] == ["float32_routed_buffer"]
    assert np.array_equal(result.array, reference_forward(module, weights, pair_grid,
                                                          FakeTensor(np.ones(shape[:3]), ledger)))


class FakeCuda:
    """Allocator counters a release can only observe, never change."""

    def __init__(self, reserved_mb, allocated_mb):
        self.reserved, self.allocated, self.released = reserved_mb, allocated_mb, 0

    def is_initialized(self):
        return True

    def memory_reserved(self):
        return self.reserved * 1024**2

    def memory_allocated(self):
        return self.allocated * 1024**2

    def empty_cache(self):
        self.released += 1
        self.reserved = self.allocated


def install_cuda(monkeypatch, cuda):
    stub = fake_torch(Ledger())
    stub.cuda = cuda
    monkeypatch.setitem(sys.modules, "torch", stub)


def test_dead_reservation_is_released_only_when_it_can_help(monkeypatch):
    big = esmfold2_runner.LARGE_ALLOCATION_BYTES
    cuda = FakeCuda(reserved_mb=20480, allocated_mb=20280)
    install_cuda(monkeypatch, cuda)
    # A small tensor never pays the synchronising call, however much is reserved.
    assert esmfold2_runner.release_dead_allocator_blocks(1024)["released"] is False
    assert cuda.released == 0
    # A large tensor with almost no dead reservation is left alone as well.
    assert esmfold2_runner.release_dead_allocator_blocks(big, min_dead_mb=256)["released"] is False
    assert cuda.released == 0
    # A large tensor with dead reservation returns those pages to the driver.
    outcome = esmfold2_runner.release_dead_allocator_blocks(big, min_dead_mb=64)
    assert outcome["released"] is True
    assert outcome["dead_mb_before"] == pytest.approx(200.0)
    assert outcome["dead_mb_after"] == pytest.approx(0.0)
    assert cuda.released == 1
