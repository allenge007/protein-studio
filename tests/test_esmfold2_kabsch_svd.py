"""Focused control-flow and numerical fixtures for the Kabsch SVD recovery.

Recorded defect: ESMFold2 ``DiffusionStructureHead._weighted_rigid_align`` crashes with
``RuntimeError: cusolver error: CUSOLVER_STATUS_INTERNAL_ERROR, when calling
cusolverDnCreate(handle)`` from ``torch.linalg.svd(H32, driver='gesvd')`` on the frozen
full_msa cofold (attempt_01 and attempt_02, identical protocol, same GPU). The repair keeps the
upstream Kabsch arithmetic and only changes the SVD host when cuSOLVER's handle creation fails:
when the CUDA path works it is the exact upstream call (bit-identical), and on a cusolver-named
RuntimeError it retries the tiny ``[B, 3, 3]`` SVD and the reflection determinant on CPU (LAPACK).

What this file checks: the recovery is numerically equivalent to a transcription of the pinned
upstream for both a working CUDA SVD and the cusolver-error fallback, it re-raises any
non-cusolver error, the result is a valid reflection-corrected Kabsch rotation, and
``install_kabsch_svd_recovery`` binds the recovery only when the upstream source digest matches the
pinned one (and refuses a changed upstream). What it does NOT check, and is not evidence for:
cuSOLVER availability, GPU allocation context, memory or timing. Those come from the dispatched
GPU sample.

Stand-ins are NumPy-backed (``FakeTensor`` / ``fake_torch`` monkeypatched into ``sys.modules``),
matching the fixture pattern of ``test_esmfold2_triangle_release.py``, so this file runs in the
project interpreter without torch.
"""
import hashlib
import sys
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest

from src.science.scoring import esmfold2_runner

KABSCH_UPSTREAM_SHA256 = "1370c9a216aa81f2161ca5cb98b8f7386b87a842d36daa6b9f9a155d22be04ad"

# The pinned upstream ``DiffusionStructureHead._weighted_rigid_align`` source (decorator + def +
# body, original indentation). textwrap.dedent of this string hashes to KABSCH_UPSTREAM_SHA256;
# it is what ``install_kabsch_svd_recovery`` verifies before binding the recovery.
UPSTREAM_SOURCE = (
    "    @staticmethod\n"
    "    def _weighted_rigid_align(\n"
    "        x: Tensor, x_gt: Tensor, w: Tensor, mask: Tensor\n"
    "    ) -> Tensor:\n"
    '        """Kabsch alignment: align x to x_gt with weights w."""\n'
    "        w = (mask * w).unsqueeze(-1)  # [B, N, 1]\n"
    "        denom = w.sum(dim=-2, keepdim=True).clamp(min=1e-8)\n"
    "        mu = (x * w).sum(dim=-2, keepdim=True) / denom\n"
    "        mu_gt = (x_gt * w).sum(dim=-2, keepdim=True) / denom\n"
    "        x_c = x - mu\n"
    "        xgt_c = x_gt - mu_gt\n"
    '        H = torch.einsum("bni,bnj->bij", w * xgt_c, x_c)\n'
    "        H32 = H.float()\n"
    '        U, _, Vh = torch.linalg.svd(H32, driver="gesvd" if H32.is_cuda else None)\n'
    "        det = torch.linalg.det(U @ Vh)\n"
    "        ones = torch.ones_like(det)\n"
    '        R = (U @ torch.diag_embed(torch.stack([ones, ones, det], dim=-1)) @ Vh).to(\n'
    "            H.dtype\n"
    "        )\n"
    "        return x_c @ R.transpose(-1, -2) + mu_gt\n"
)


class FakeTensor:
    """NumPy-backed stand-in with the calling shape of a torch tensor in the Kabsch path."""

    def __init__(self, array, is_cuda=True):
        self.array = np.asarray(array, dtype=np.float64)
        self.is_cuda = is_cuda

    @property
    def device(self):
        return "cuda" if self.is_cuda else "cpu"

    @property
    def dtype(self):
        return "float64"

    def __mul__(self, other):
        return FakeTensor(self.array * _value(other), self.is_cuda)

    __rmul__ = __mul__

    def __sub__(self, other):
        return FakeTensor(self.array - _value(other), self.is_cuda)

    def __truediv__(self, other):
        return FakeTensor(self.array / _value(other), self.is_cuda)

    def __matmul__(self, other):
        return FakeTensor(self.array @ _value(other), self.is_cuda)

    def __add__(self, other):
        return FakeTensor(self.array + _value(other), self.is_cuda)

    def unsqueeze(self, dim):
        return FakeTensor(np.expand_dims(self.array, dim), self.is_cuda)

    def sum(self, dim, keepdim=False):
        return FakeTensor(np.sum(self.array, axis=dim, keepdims=keepdim), self.is_cuda)

    def clamp(self, min):
        return FakeTensor(np.maximum(self.array, min), self.is_cuda)

    def float(self):
        return self

    def detach(self):
        return self

    def cpu(self):
        return FakeTensor(self.array, is_cuda=False)

    def to(self, device):
        return FakeTensor(self.array, is_cuda=(device == "cuda"))

    def transpose(self, dim0, dim1):
        axes = list(range(self.array.ndim))
        axes[dim0], axes[dim1] = axes[dim1], axes[dim0]
        return FakeTensor(np.transpose(self.array, axes), self.is_cuda)


def _value(tensor):
    return tensor.array if isinstance(tensor, FakeTensor) else np.asarray(tensor)


def fake_torch(fail_cusolver_gesvd):
    """Minimal ``torch`` for the Kabsch path.

    ``fail_cusolver_gesvd`` makes ``linalg.svd`` raise a cusolver-named RuntimeError when
    ``driver == 'gesvd'`` (the CUDA branch of the upstream call) while ``driver is None`` (the CPU
    fallback) succeeds, so the recovery's CPU retry is exercised. When False every svd succeeds.
    """

    def einsum(equation, *tensors):
        return FakeTensor(np.einsum(equation, *[_value(t) for t in tensors]))

    def svd(tensor, driver=None):
        if fail_cusolver_gesvd and driver == "gesvd":
            raise RuntimeError("cusolver error: CUSOLVER_STATUS_INTERNAL_ERROR, when calling "
                               "cusolverDnCreate(handle)")
        U, S, Vh = np.linalg.svd(_value(tensor))
        cuda = getattr(tensor, "is_cuda", False)
        return FakeTensor(U, cuda), FakeTensor(S, cuda), FakeTensor(Vh, cuda)

    def det(tensor):
        return FakeTensor(np.linalg.det(_value(tensor)), getattr(tensor, "is_cuda", False))

    def ones_like(tensor):
        return FakeTensor(np.ones_like(_value(tensor)), getattr(tensor, "is_cuda", False))

    def stack(tensors, dim=-1):
        return FakeTensor(np.stack([_value(t) for t in tensors], axis=dim))

    def diag_embed(vectors):
        # vectors is [..., K]; build [..., K, K] with vectors on the diagonal. Fill each diagonal
        # element explicitly because ``eye[..., idx, idx] = vec`` is an advanced-index assignment
        # that does not broadcast a leading batch dimension.
        vec = _value(vectors)
        k = vec.shape[-1]
        eye = np.zeros(vec.shape[:-1] + (k, k))
        for i in range(k):
            eye[..., i, i] = vec[..., i]
        return FakeTensor(eye)

    linalg = SimpleNamespace(svd=svd, det=det)
    return SimpleNamespace(einsum=einsum, linalg=linalg, diag_embed=diag_embed,
                           stack=stack, ones_like=ones_like, float32="float64")


def _diag3(vectors):
    # The Kabsch reflection correction is diag(1, 1, det) per batch element. ``vectors`` holds the
    # determinant(s), so it is a batch (or a scalar) of scalars; build [batch..., 3, 3] and fill each
    # diagonal element explicitly so the batch (or scalar) broadcasts cleanly.
    eye = np.zeros(vectors.shape + (3, 3))
    eye[..., 0, 0] = 1.0
    eye[..., 1, 1] = 1.0
    eye[..., 2, 2] = vectors
    return eye


def reference_kabsch(x, x_gt, w, mask):
    """Out-of-place transcription of the pinned upstream Kabsch alignment (float64)."""
    w2 = (mask * w)[..., None]
    denom = np.maximum(w2.sum(axis=-2, keepdims=True), 1e-8)
    mu = (x * w2).sum(axis=-2, keepdims=True) / denom
    mu_gt = (x_gt * w2).sum(axis=-2, keepdims=True) / denom
    x_c = x - mu
    xgt_c = x_gt - mu_gt
    H = np.einsum("bni,bnj->bij", w2 * xgt_c, x_c)
    U, _, Vh = np.linalg.svd(H.astype(np.float64))
    det = np.linalg.det(U @ Vh)
    R = U @ _diag3(det) @ Vh
    return x_c @ np.swapaxes(R, -1, -2) + mu_gt


def run_recovery(x, x_gt, w, mask, monkeypatch, fail_cusolver_gesvd):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(fail_cusolver_gesvd))
    tensors = (FakeTensor(x), FakeTensor(x_gt), FakeTensor(w), FakeTensor(mask))
    return esmfold2_runner._weighted_rigid_align_recovery(*tensors)


@pytest.fixture
def geometry():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(2, 16, 3))
    x_gt = rng.normal(size=(2, 16, 3))
    w = rng.uniform(0.5, 1.0, size=(2, 16))
    mask = rng.integers(0, 2, size=(2, 16)).astype(np.float64)
    return x, x_gt, w, mask


def test_recovery_equals_reference_when_cuda_svd_succeeds(monkeypatch, geometry):
    x, x_gt, w, mask = geometry
    result = run_recovery(x, x_gt, w, mask, monkeypatch, fail_cusolver_gesvd=False)
    assert np.allclose(result.array, reference_kabsch(x, x_gt, w, mask), atol=1e-9)
    assert result.array.shape == x.shape


def test_recovery_falls_back_to_cpu_and_matches_reference_on_cusolver_error(monkeypatch, geometry):
    x, x_gt, w, mask = geometry
    result = run_recovery(x, x_gt, w, mask, monkeypatch, fail_cusolver_gesvd=True)
    assert np.allclose(result.array, reference_kabsch(x, x_gt, w, mask), atol=1e-9)


def test_recovery_re_raises_non_cusolver_error(monkeypatch, geometry):
    x, x_gt, w, mask = geometry
    stub = fake_torch(fail_cusolver_gesvd=True)

    def svd(tensor, driver=None):
        raise RuntimeError("some other linear algebra failure")

    stub.linalg.svd = svd
    monkeypatch.setitem(sys.modules, "torch", stub)
    with pytest.raises(RuntimeError, match="some other linear algebra failure"):
        esmfold2_runner._weighted_rigid_align_recovery(
            FakeTensor(x), FakeTensor(x_gt), FakeTensor(w), FakeTensor(mask))


def test_recovery_output_is_a_proper_rotation(monkeypatch, geometry):
    x, x_gt, w, mask = geometry
    result = run_recovery(x, x_gt, w, mask, monkeypatch, fail_cusolver_gesvd=True)
    xb, xgtb, wb = x[0], x_gt[0], w[0] * mask[0]
    w2 = wb[..., None]
    denom = np.maximum(w2.sum(axis=-2, keepdims=True), 1e-8)
    mu = (xb * w2).sum(axis=-2, keepdims=True) / denom
    mu_gt = (xgtb * w2).sum(axis=-2, keepdims=True) / denom
    x_c, xgt_c = xb - mu, xgtb - mu_gt
    U, _, Vh = np.linalg.svd(np.einsum("ni,nj->ij", w2 * xgt_c, x_c))
    det = np.linalg.det(U @ Vh)
    R = U @ _diag3(det) @ Vh
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-9)
    assert np.allclose(result.array[0], x_c @ R.T + mu_gt, atol=1e-9)


class FakeHead:
    def _weighted_rigid_align(self):
        return None


def test_install_refuses_changed_upstream_source(monkeypatch):
    import inspect as _inspect
    fake_model = SimpleNamespace(structure_head=FakeHead())
    monkeypatch.setattr(_inspect, "getsource", lambda obj: "def _weighted_rigid_align(): pass\n")
    outcome = esmfold2_runner.install_kabsch_svd_recovery(fake_model)
    assert outcome["installed"] is False
    assert "upstream" in outcome["reason"]
    # A changed upstream leaves the stock method bound (recovery is not installed).
    assert fake_model.structure_head._weighted_rigid_align.__name__ == "_weighted_rigid_align"


def test_install_binds_recovery_on_pinned_upstream(monkeypatch):
    import inspect as _inspect
    assert hashlib.sha256(textwrap.dedent(UPSTREAM_SOURCE).encode()).hexdigest() == \
        esmfold2_runner.KABSCH_UPSTREAM_SHA256
    fake_model = SimpleNamespace(structure_head=FakeHead())
    monkeypatch.setattr(_inspect, "getsource", lambda obj: UPSTREAM_SOURCE)
    outcome = esmfold2_runner.install_kabsch_svd_recovery(fake_model)
    assert outcome["installed"] is True
    assert outcome["mode"] == "kabsch_svd_cpu_fallback_v1"
    bound = fake_model.structure_head._weighted_rigid_align
    assert callable(bound)
    assert "recovery" in bound.__name__


def test_kabsch_pin_is_recorded_in_the_runner_source():
    source = open(esmfold2_runner.__file__).read()
    assert KABSCH_UPSTREAM_SHA256 in source
    assert "kabsch_svd_cpu_fallback_v1" in source
    assert "_weighted_rigid_align_recovery" in source
    assert "install_kabsch_svd_recovery" in source
    assert "structure_head" in source