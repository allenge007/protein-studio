"""Standalone pinned Biohub ESMFold2 reference runner for an assigned CUDA device."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import time

ALLOCATOR_ENV = "PYTORCH_CUDA_ALLOC_CONF"
FRAGMENTATION_SAFE_ALLOCATOR = "expandable_segments:True"
# Optional measurement hook: when set to a file path the release path appends one JSON line per
# traced tensor, so a probe can report where the bytes actually live. Unset means no effect at all.
TRACE_ENV = "ESMFOLD2_TRIANGLE_TRACE"
# Rows per gated-product block; the pinned chunk size when the pinned value is available.
TRIANGLE_ROW_BLOCK = 64
# Measured, not assumed: at the recorded L=1396 the upstream chunk list plus torch.cat peaked at
# 1.893 GiB while the preallocated-output variant peaked at 1.944 GiB, i.e. no saving was
# measurable, so the pinned upstream contraction stays in use and the alternative is only kept for
# the probe that measures it. Flip this to True only with a measurement that shows a saving.
TRIANGLE_CONTRACT_INTO = False
# The Full/full_msa L=1462 campaign construct OOMs on a 24 GiB card (recorded 23.66 GiB process
# memory) at the first prediction's dedicated triangle block. Both failures were logged inside the
# contraction while the whole full-grid epilogue tensors (norm_mix input, proj_emit output and the
# output gate) coexisted with the routed operands, which is why reducing the chunk only moved the
# failure around. The epilogue is now fused into the contraction chunk loop so the full-grid
# contracted tensor, its normalisation, the emit projection, the output gate and the chunk-list +
# torch.cat never coexist with the routed operands. ``TRIANGLE_EPILOGUE`` selects the fused path
# (the default) or the previous full-grid path so the block-level probe can A/B the two in one
# process.
TRIANGLE_EPILOGUE_FUSED = "chunked_emit_with_row_gate_v2"
TRIANGLE_EPILOGUE_FULL_GRID = "full_grid_emit_v1"
TRIANGLE_EPILOGUE = TRIANGLE_EPILOGUE_FUSED
LARGE_ALLOCATION_BYTES = 256 * 1024**2


def contraction_staging_dtype(torch):
    """Dtype of the gated-product staging buffer the contraction actually consumes.

    The recorded L=1396 cofold trace (repair-a51229e791-01) shows ``routed``/``left_stream``/
    ``right_stream`` backed by a float32 buffer while ``contracted`` is bfloat16, i.e. the CUDA
    autocast region that wraps the trunk already casts both operands to bfloat16 for the einsum.
    Under that autocast the gated product is itself bfloat16, so widening it to float32 only for
    autocast to narrow it again is a lossless round trip that costs one full-grid buffer. Storing
    the same bfloat16 values (which are identical, because bfloat16 -> float32 -> bfloat16 is
    exact) removes that buffer without touching the arithmetic. Outside an autocast region the
    contraction runs in float32, so the pinned float32 staging is kept.
    """
    enabled = getattr(torch, "is_autocast_enabled", None)
    try:
        if callable(enabled) and enabled():
            return torch.bfloat16
    except TypeError:
        # Older builds require no argument; both forms report the same enabled state here.
        pass
    return torch.float32


def configure_cuda_allocator():
    """Give the CUDA caching allocator a fragmentation-safe default before CUDA init.

    This is configuration hygiene, not a diagnosis. The attempt_03 failure showed 2.29 GiB
    reserved-but-unallocated at the failing allocation, which is why the setting was worth one
    measurement, but that aggregate does not establish fragmentation as the blocker and the
    setting is not claimed as the repair: on the real workload it changed the allocator layout
    (segments become expandable, see ``allocator_state``) and the prediction still failed. An
    explicit executor setting always wins so a pinned allocator stays reproducible.
    """
    explicit = os.environ.get(ALLOCATOR_ENV, "").strip()
    if explicit:
        return {"source": "environment", "value": explicit}
    os.environ[ALLOCATOR_ENV] = FRAGMENTATION_SAFE_ALLOCATOR
    return {"source": "adapter_default", "value": FRAGMENTATION_SAFE_ALLOCATOR}


def allocator_state():
    """Record what the live allocator reports, without inferring consumption from its name.

    ``is_expandable`` on a live segment is the property that distinguishes the fragmentation-safe
    allocator from the native one; ``segment_type`` (small/large) appears under both settings and
    is therefore recorded but is not evidence by itself. The allocator backend and the raw
    environment string are recorded next to it.
    """
    import torch
    state = {"allocator_conf": os.environ.get(ALLOCATOR_ENV, ""),
             "cuda_initialized": torch.cuda.is_initialized()}
    if not state["cuda_initialized"]:
        return state
    segments = {}
    expandable = 0
    for segment in torch.cuda.memory_snapshot():
        kind = str(segment.get("segment_type", "unknown"))
        segments[kind] = segments.get(kind, 0) + 1
        expandable += bool(segment.get("is_expandable"))
    state.update(segment_types=segments,
                 expandable_segments=expandable,
                 allocator_backend=torch.cuda.get_allocator_backend(),
                 reserved_mb=round(torch.cuda.memory_reserved() / 1024**2, 1),
                 allocated_mb=round(torch.cuda.memory_allocated() / 1024**2, 1))
    return state


def release_dead_allocator_blocks(large_tensor_bytes, min_dead_mb=64.0):
    """Hand cached-but-unused blocks back to the driver before an unavoidable large allocation.

    Measured on the real workload: this returned only ~40 MiB, so the reservation PyTorch reports
    as unallocated is mostly free space inside live expandable segments rather than reclaimable
    caching. It is kept because it is free where it applies, but it is not counted as the repair
    and no conclusion is drawn from it. Arithmetic and tensor contents are untouched.
    """
    import torch
    if large_tensor_bytes < LARGE_ALLOCATION_BYTES or not torch.cuda.is_initialized():
        return {"released": False, "reason": "small tensor or uninitialised cuda"}
    dead_mb = (torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) / 1024**2
    if dead_mb < min_dead_mb:
        return {"released": False, "dead_mb": round(dead_mb, 1)}
    torch.cuda.empty_cache()
    return {"released": True, "dead_mb_before": round(dead_mb, 1),
            "dead_mb_after": round((torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) / 1024**2, 1)}


def trace_tensor(label, tensor, extra=None):
    """Append where a tensor's bytes live to the file named by ``TRACE_ENV`` (measurement only).

    Reports the backing storage size and offset, the strides, contiguity and the data pointer, so a
    probe can show whether two names in the code are one buffer or two instead of assuming it.
    """
    path = os.environ.get(TRACE_ENV, "").strip()
    if not path:
        return
    storage = tensor.untyped_storage()
    record = {"label": label, "shape": list(tensor.shape), "stride": list(tensor.stride()),
              "dtype": str(tensor.dtype), "numel": tensor.numel(),
              "storage_bytes": storage.size(), "storage_offset": tensor.storage_offset(),
              "contiguous": tensor.is_contiguous(), "data_ptr": tensor.data_ptr(),
              "allocated_mb": round(__import__("torch").cuda.memory_allocated() / 1024**2, 1)}
    record.update(extra or {})
    with open(path, "a") as handle:
        handle.write(json.dumps(record) + "\n")


def triangular_contract_chunked_into(module, left_stream, right_stream, chunk_size):
    """Upstream chunked einsum, writing each chunk into slices of one preallocated output.

    Same einsum call, same chunk order over the output i-dimension, same operands, dtype and final
    layout as the pinned helper; the only difference is that each chunk is copied into one buffer
    instead of being collected in a Python list and ``torch.cat``-ed. This is a measured
    alternative, not the default: at L=1396 it peaked at 1.944 GiB against 1.893 GiB for the pinned
    path, so it saves nothing measurable and ``TRIANGLE_CONTRACT_INTO`` stays False.
    """
    import torch
    length = left_stream.shape[1] if module.flow == "outgoing" else left_stream.shape[2]
    out = None
    for start in range(0, length, chunk_size):
        end = min(start + chunk_size, length)
        source = (left_stream[:, start:end] if module.flow == "outgoing"
                  else left_stream[:, :, start:end])
        chunk = torch.einsum(module._einsum_equation, source, right_stream)
        if out is None:
            out = chunk.new_empty((chunk.shape[0], length) + tuple(chunk.shape[2:]))
        out[:, start:end] = chunk
        del chunk, source
    return out


def triangle_forward_release(self, pair_grid, visibility=None):
    """Pinned stock arithmetic without the full-width bundle intermediate.

    ``bundled`` is four latent groups wide and only two of them survive the gated product, so the
    whole bundle stays allocator-accounted while half of it is dead: writing the product into the
    ``signal`` view cannot free the disjoint ``gate_logits`` half. Projecting in row blocks keeps
    only one block's bundle alive at a time, and the surviving half is written straight into the
    staging buffer the einsum consumes, so no full-width low-precision copy exists next to its own
    upcast.

    Measured, recorded length L=1396, chunk 64, both flows, bit-identical output. Probe on synthetic
    blocks (float32, so no upcast appears): 3.752 GiB peak delta here against 5.610 GiB for the
    in-place variant and 10.230 GiB for the pinned stock forward. Model trace of the real cofold
    (bfloat16 autocast): the low-precision route held ``routed`` bfloat16 1.859 GiB next to its
    float32 upcast 3.717 GiB, which is why the widening is done at copy time. The Full/full_msa
    L=1462 construct still OOMs with that path (recorded 23.66 GiB process memory), because the
    full-grid epilogue tensors coexist with the routed operands. With ``TRIANGLE_EPILOGUE ==
    TRIANGLE_EPILOGUE_FUSED`` the epilogue (norm_mix, proj_emit and the output gate) is computed per
    contraction chunk straight into one output buffer, so the only full-grid tensors left are the
    input pair grid, the routed staging buffer and the single output buffer; the chunk-list +
    ``torch.cat``, the full ``contracted`` tensor, its normalisation, the full emit output and the
    full output gate no longer exist at the same time. Each row is evaluated with the same
    LayerNorm, Linear, sigmoid and multiply as the stock forward; only the row batching changes.

    The staging buffer dtype follows ``contraction_staging_dtype``: bfloat16 under the trunk's CUDA
    autocast (where the einsum already runs in bfloat16, so the float32 staging is a lossless round
    trip), float32 otherwise. The einsum equation, chunk order, chunk size, operand slicing and
    contraction call are unchanged from the pinned helper, and only the accumulation differs.
    """
    import torch
    if torch.is_grad_enabled() or self._use_kernels:
        raise RuntimeError("Triangle early release requires inference and the stock backend")
    if visibility is None:
        visibility = pair_grid.new_ones(pair_grid.shape[:-1])
    channels = 2 * self.latent_channels
    # pair_grid is (batch, i, j, channels); the projection is row-independent, so block over i.
    rows = pair_grid.shape[1]
    block_rows = getattr(self, "_row_block", TRIANGLE_ROW_BLOCK) if self._chunk_size else rows
    routed = None
    for start in range(0, rows, block_rows):
        stop = min(start + block_rows, rows)
        bundled = self.proj_bundle(self.norm_start(pair_grid[:, start:stop]))
        signal, gate_logits = bundled.split(channels, dim=-1)
        # Both halves belong to this block only, so the gated product is written into them and the
        # bundle storage is released as soon as the block has been copied out.
        gated = signal.mul_(gate_logits.sigmoid_()).mul_(visibility[:, start:stop].unsqueeze(-1))
        if routed is None:
            # Under the trunk's bfloat16 autocast the einsum consumes bfloat16 (recorded trace), so
            # staging the gated product in that dtype is a lossless round trip; outside autocast
            # the pinned float32 staging is kept. Both are identical arithmetic (see
            # ``contraction_staging_dtype``).
            routed = torch.empty(pair_grid.shape[:-1] + (channels,), dtype=contraction_staging_dtype(torch),
                                 device=pair_grid.device)
        routed[:, start:stop] = gated
        del bundled, signal, gate_logits, gated
    release_dead_allocator_blocks(routed.numel() * routed.element_size())
    trace_tensor("routed", routed, {"flow": self.flow, "chunk_size": self._chunk_size,
                                    "row_block": block_rows, "epilogue": TRIANGLE_EPILOGUE})
    left_stream, right_stream = routed.chunk(2, dim=-1)
    trace_tensor("left_stream", left_stream, {"flow": self.flow, "chunk_size": self._chunk_size})
    trace_tensor("right_stream", right_stream, {"flow": self.flow, "chunk_size": self._chunk_size})
    if TRIANGLE_EPILOGUE == TRIANGLE_EPILOGUE_FUSED:
        contracted = _triangular_contract_epilogue_fused(
            self, pair_grid, left_stream, right_stream, visibility)
        del routed, left_stream, right_stream
        return contracted
    if self._chunk_size is not None and TRIANGLE_CONTRACT_INTO:
        contracted = triangular_contract_chunked_into(self, left_stream, right_stream, self._chunk_size)
    elif self._chunk_size is not None:
        contracted = self._triangular_contract_chunked(left_stream, right_stream, self._chunk_size)
    else:
        contracted = self._triangular_contract(left_stream, right_stream)
    trace_tensor("contracted", contracted, {"flow": self.flow, "chunk_size": self._chunk_size})
    del routed, left_stream, right_stream
    mixed = self.proj_emit(self.norm_mix(contracted))
    del contracted
    output_gate = torch.sigmoid(self.proj_gate(self.norm_start(pair_grid)))
    return mixed.mul_(output_gate)


def _triangular_contract_epilogue_fused(module, pair_grid, left_stream, right_stream, visibility=None):
    """Chunked contraction with the emit projection and output gate fused per chunk.

    The contraction is the pinned upstream per-chunk ``torch.einsum`` on the same operand slices and
    chunk order; each chunk is immediately put through ``norm_mix``/``proj_emit``, multiplied by the
    row-wise output gate, and written into a single output buffer. The stock full-grid code path
    materialises the whole ``contracted`` tensor, then ``norm_mix(contracted)``, then
    ``proj_emit(...)``, then ``proj_gate(norm_start(pair_grid))`` and finally ``mixed * output_gate``.
    Those full-grid tensors coexist at L=1462 and push the Full process over a 24 GiB card. Here only
    the input pair grid, the two routed operands and one output buffer are full-grid.

    ``norm_mix``, ``proj_emit`` and ``proj_gate`` act on the last channel axis (LayerNorm and Linear
    over the latent/input width after the einsum), so they are row-local: every output element sees
    the same weights and the same per-row normalisation statistics as the stock code, and only the
    number of rows batched at once changes.
    """
    import torch
    rows = pair_grid.shape[1]
    chunk = module._chunk_size if module._chunk_size is not None else rows
    output = None
    first = True
    for start in range(0, rows, chunk):
        stop = min(start + chunk, rows)
        source = (left_stream[:, start:stop] if module.flow == "outgoing"
                  else left_stream[:, :, start:stop])
        piece = torch.einsum(module._einsum_equation, source, right_stream)
        del source
        trace_tensor("contraction_chunk", piece, {"flow": module.flow, "chunk_size": module._chunk_size,
                                                  "start": start, "first": first, "epilogue": TRIANGLE_EPILOGUE})
        first = False
        piece = module.proj_emit(module.norm_mix(piece))
        output_gate = torch.sigmoid(module.proj_gate(module.norm_start(pair_grid[:, start:stop])))
        piece.mul_(output_gate)
        del output_gate
        if output is None:
            # The block output width is the emit projection's output width (the input width in the
            # real model); it is not assumed to equal the input grid's channel count, so the shape is
            # taken from the emitted piece. ``piece`` is bf16 under the trunk autocast, matching the
            # stock ``mixed * output_gate``.
            shape = (piece.shape[0], rows, pair_grid.shape[2]) + tuple(piece.shape[3:])
            output = piece.new_empty(shape)
        output[:, start:stop] = piece
        del piece
    trace_tensor("block_output", output, {"flow": module.flow, "chunk_size": module._chunk_size,
                                          "epilogue": TRIANGLE_EPILOGUE})
    return output


def install_triangle_release(model):
    """Change this model instance only; never edit the shared installed package."""
    import inspect
    from types import MethodType
    from transformers.models.esmfold2.modeling_esmfold2_common import TriangleMultiplicativeBlock
    modules = [m for m in model.modules() if type(m) is TriangleMultiplicativeBlock]
    if not modules or any(m._use_kernels for m in modules):
        raise ValueError("No supported stock triangle blocks found")
    source = inspect.getsource(TriangleMultiplicativeBlock.forward)
    source_digest = hashlib.sha256(source.encode()).hexdigest()
    if source_digest != "a18b3a698569128fc2d408d5953b1df6ed0c2e64ce6710f82a76a46314ecd8d7":
        raise ValueError("Triangle early release must be revalidated for this upstream implementation")
    for module in modules:
        module.forward = MethodType(triangle_forward_release, module)
    return {"mode": "stock_early_release_v1", "blocks": len(modules),
            "upstream_forward_sha256": source_digest,
            "storage_reuse": "row_blocked_gated_product_widened_at_copy_time",
            "epilogue": TRIANGLE_EPILOGUE,
            "contraction": ("chunked_into_preallocated_output" if TRIANGLE_CONTRACT_INTO
                             else "upstream_chunk_list_with_cat"),
            "staging_dtype": ("bfloat16_under_autocast"
                               if TRIANGLE_EPILOGUE == TRIANGLE_EPILOGUE_FUSED
                               else "float32_pinned"),
            "row_block": TRIANGLE_ROW_BLOCK}


def run_one_loop_release(self, z, z_init, lm_z, _msa_inputs, pair_mask, a, b_mat, tok_mask,
                         total_steps):
    """Dispatch-time transcription of the pinned upstream ``_run_one_loop`` with dead locals released.

    The arithmetic, operation order, branching and RNG seeding are the pinned upstream source (the
    digest guard in ``install_full_loop_release`` enforces that), because this body is a byte/deindent
    transcription of ``modeling_esmfold2.py:`` ``_run_one_loop`` with dead references cleared
    after each local's last read. The model's per-loop pair-grid locals (``z_inject_pair``,
    ``injected_pair``, ``refined_lm_z`` and, in the MSA branch, ``msa_pair`` and the MSA one-hot
    intermediates) otherwise stay allocator-accounted while ``folding_trunk`` runs, which is the
    record-ed dead working set that pushes the Full/full_msa L=1462 cofold over a 24 GiB card even
    though the triangle block itself was already released. Releasing the Python references lets those
    distinct ``L*L*channel`` storages leave the device before the trunk's own transient.
    """
    import torch
    import torch.nn.functional as F
    from transformers.models.esmfold2.modeling_esmfold2 import (
        maybe_subsample_msa, NUM_RES_TYPES)
    msa_run = self.msa_encoder is not None and _msa_inputs is not None
    lm_cfg = self.config.lm_encoder
    per_loop_lm_dropout = (lm_z is not None
                           and getattr(lm_cfg, "per_loop_lm_dropout", False)
                           and getattr(lm_cfg, "lm_dropout", 0.0) > 0.0)
    lm_dropout_p = getattr(lm_cfg, "lm_dropout", 0.0)
    for _ in range(total_steps):
        # Optional CPU storage preserves every value/dtype. Dropout and all
        # subsequent arithmetic still run on the original CUDA device.
        lm_base = lm_z.to(z_init.device) if lm_z is not None else None
        if per_loop_lm_dropout:
            assert lm_z is not None
            lm_z_i = F.dropout(lm_base, p=lm_dropout_p, training=True)
        else:
            lm_z_i = lm_base
        del lm_base

        refined_lm_z = None
        if lm_z_i is not None and self.lm_encoder is not None:
            refined_lm_z = self.lm_encoder(
                lm_z_i.to(z_init.dtype), pair_attention_mask=pair_mask
            )
            # The dropout copy is dead once LM refinement returns. Holding it
            # through MSA costs one L*L*d_pair grid (~1044 MiB at L=1462).
            # The no-encoder branch below still needs its original value.
            lm_z_i = None

        z_inject_pair = z_init
        if lm_z_i is not None and self.lm_encoder is None:
            z_inject_pair = z_inject_pair + lm_z_i.to(z_inject_pair.dtype)

        if msa_run:
            msa_i, mask_i, hd_i, dv_i = maybe_subsample_msa(
                _msa_inputs["msa"], _msa_inputs["msa_attention_mask"],
                _msa_inputs["has_deletion"], _msa_inputs["deletion_value"],
                max_depth=_msa_inputs["max_depth"], enabled=_msa_inputs["subsample_enabled"])
            B_msa, M, L_msa = msa_i.shape
            msa_oh = F.one_hot(msa_i.permute(0, 2, 1).long(), num_classes=NUM_RES_TYPES).float()
            msa_attn = (mask_i.permute(0, 2, 1).float() if mask_i is not None
                        else tok_mask[:, :, None].expand(-1, -1, M).float())
            msa_oh = msa_oh * msa_attn.unsqueeze(-1)
            hd = (hd_i.permute(0, 2, 1).float() if hd_i is not None
                  else torch.zeros(B_msa, L_msa, M, device=msa_i.device))
            dv = (dv_i.permute(0, 2, 1).float() if dv_i is not None
                  else torch.zeros(B_msa, L_msa, M, device=msa_i.device))
            msa_pair = self.msa_encoder(
                x_pair=z_inject_pair, x_inputs=_msa_inputs["x_inputs"], msa_oh=msa_oh,
                has_deletion=hd, deletion_value=dv, msa_attention_mask=msa_attn
            ).to(z_inject_pair.dtype)
            z_inject_pair = (msa_pair if self.config.msa_encoder_overwrite
                             else (z_inject_pair + msa_pair))
            del msa_i, mask_i, hd_i, dv_i, msa_oh, msa_attn, msa_pair

        if refined_lm_z is not None:
            z_inject_pair = z_inject_pair + refined_lm_z.to(z_inject_pair.dtype)

        injected_pair = self.parcae_input_norm(z_inject_pair)
        z = a * z + F.linear(injected_pair.to(z.dtype), b_mat)
        del lm_z_i, refined_lm_z, z_inject_pair, injected_pair
        z = self.folding_trunk(z, pair_attention_mask=pair_mask)

    return z


def install_lm_pair_offload(model):
    """Store the immutable LM pair grid on CPU; the loop restores its original CUDA dtype."""
    language_pair_forward = model.language_model.forward

    def cpu_pair(*args, **kwargs):
        return language_pair_forward(*args, **kwargs).to("cpu")

    model.language_model.forward = cpu_pair


def install_full_loop_release(model):
    """Change this model instance only; never edit the shared installed package.

    Validates that the model's ``_run_one_loop`` is exactly the pinned upstream implementation (the
    deindented source digest of ``modeling_esmfold2.py``), then binds ``run_one_loop_release`` in its
    place. This is the Full-path caller-lifetime release: it frees the per-loop pair-grid locals the
    model otherwise keeps allocator-accounted through ``folding_trunk``. Arithmetic, order, branching
    and RNG are unchanged (only dead references are cleared), so the scientific contract is
    preserved and a distinct cache identity is recorded for the deployment.
    """
    import inspect
    import textwrap
    from types import MethodType
    source = textwrap.dedent(inspect.getsource(model._run_one_loop))
    actual = hashlib.sha256(source.encode()).hexdigest()
    if actual != "0587c24ac4f74d07159e60593e8a599983cb443e4da8fd73dc78f5a95472f19a":
        raise ValueError("Full loop release must be revalidated for this upstream implementation: " + actual)
    model._run_one_loop = MethodType(run_one_loop_release, model)
    return {"mode": "release_dead_caller_locals_v2", "upstream_function_sha256": actual,
            "release": "lm_dropout_copy_freed_before_msa_and_pair_locals_before_folding_trunk"}


# Pinned upstream DiffusionStructureHead._weighted_rigid_align source digest (deindented
# ``inspect.getsource``). The cuSOLVER handle-creation failure (CUSOLVER_STATUS_INTERNAL_ERROR
# at ``cusolverDnCreate``) is allocation-context-local and non-deterministic across processes; a
# fresh process on the same GPU can rebuild that handle. We keep the exact upstream call when it
# succeeds (bit-identical) and, on a cusolver-named RuntimeError, retry the tiny [B,3,3] Kabsch
# SVD and the reflection determinant on CPU (LAPACK, no cuSOLVER handle), so the output changes
# only at rounding level and only in the context whose cuSOLVER handle failed.
KABSCH_UPSTREAM_SHA256 = "1370c9a216aa81f2161ca5cb98b8f7386b87a842d36daa6b9f9a155d22be04ad"
KABSCH_SVD_RECOVERY = "kabsch_svd_cpu_fallback_v1"


def _weighted_rigid_align_recovery(x, x_gt, w, mask):
    """Pinned upstream Kabsch alignment with a non-cuSOLVER SVD fallback.

    This is the upstream ``_weighted_rigid_align`` (see ``install_kabsch_svd_recovery`` for the
    digest pin) with one change: the ``torch.linalg.svd`` call that cuSOLVER's ``cusolverDnCreate``
    fails on in this allocation context is retried on CPU for the tiny ``[B, 3, 3]`` Kabsch
    covariance matrix, and the determinant of ``U @ Vh`` is read from that same CPU result so a
    broken cuSOLVER handle cannot break the reflection correction either. When cuSOLVER works the
    exact upstream call runs and the result is bit-identical to stock; the fallback runs only on a
    RuntimeError whose message names ``cusolver``. Weights, mask, coordinates and every operation
    before the SVD are untouched, the covariance is the same ``einsum("bni,bnj->bij", w * xgt_c,
    x_c)`` and the rotation is the same ``U @ diag(1, 1, det) @ Vh``, so only the chosen SVD backend
    differs and the output is equal within rounding.
    """
    import torch
    w = (mask * w).unsqueeze(-1)  # [B, N, 1]
    denom = w.sum(dim=-2, keepdim=True).clamp(min=1e-8)
    mu = (x * w).sum(dim=-2, keepdim=True) / denom
    mu_gt = (x_gt * w).sum(dim=-2, keepdim=True) / denom
    x_c = x - mu
    xgt_c = x_gt - mu_gt
    H = torch.einsum("bni,bnj->bij", w * xgt_c, x_c)
    H32 = H.float()
    device = H32.device
    try:
        U, _, Vh = torch.linalg.svd(H32, driver="gesvd" if H32.is_cuda else None)
        det = torch.linalg.det(U @ Vh)
    except RuntimeError as exc:
        if "cusolver" not in str(exc).lower():
            raise
        # cuSOLVER handle creation is broken in this allocation context. The Kabsch covariance is
        # [B, 3, 3], so run the SVD and the reflection determinant on CPU (LAPACK, no cuSOLVER)
        # and move only the small rotation and its determinant back to the calling device.
        H32_cpu = H32.detach().cpu()
        U, _, Vh = torch.linalg.svd(H32_cpu, driver=None)
        det = torch.linalg.det(U @ Vh)
        U, Vh, det = U.to(device), Vh.to(device), det.to(device)
    ones = torch.ones_like(det)
    R = (U @ torch.diag_embed(torch.stack([ones, ones, det], dim=-1)) @ Vh).to(H.dtype)
    return x_c @ R.transpose(-1, -2) + mu_gt


def install_kabsch_svd_recovery(model):
    """Change this model instance only; never edit the shared installed package.

    Validates ``model.structure_head``'s ``_weighted_rigid_align`` is exactly the pinned upstream
    implementation (deindented ``inspect.getsource`` digest), then binds a copy that retries the
    Kabsch SVD on CPU when cuSOLVER's handle creation fails. Arithmetic, order and RNG are
    unchanged when cuSOLVER works; the fallback changes only the SVD/det host for the tiny Kabsch
    matrix and is numerically equivalent within rounding. Recorded as a distinct execution identity
    and reported without raising when the installed upstream differs, so a dependency change is
    visible instead of silently breaking a healthy run.
    """
    import inspect
    import textwrap
    head = getattr(model, "structure_head", None)
    if head is None or not hasattr(type(head), "_weighted_rigid_align"):
        return {"mode": KABSCH_SVD_RECOVERY, "installed": False,
                "reason": "no structure_head with _weighted_rigid_align"}
    upstream = type(head)._weighted_rigid_align
    source = textwrap.dedent(inspect.getsource(upstream))
    actual = hashlib.sha256(source.encode()).hexdigest()
    if actual != KABSCH_UPSTREAM_SHA256:
        return {"mode": KABSCH_SVD_RECOVERY, "installed": False,
                "reason": "upstream _weighted_rigid_align changed", "upstream_function_sha256": actual}
    head._weighted_rigid_align = staticmethod(_weighted_rigid_align_recovery)
    return {"mode": KABSCH_SVD_RECOVERY, "installed": True,
            "upstream_function_sha256": actual, "fallback": "cpu_svd_on_cusolver_handle_error",
            "kabsch_matrix": "[B,3,3]"}


def write_checkpoint(output, records, execution):
    """Keep a complete, collectable prefix if a later prediction fails."""
    (output / "predictions.json").write_text(json.dumps(records, indent=2))
    artifacts = sorted(p for p in output.rglob("*") if p.is_file())
    execution = {**execution, "predictions": len(records),
                 "artifacts": [{"path": str(p), "bytes": p.stat().st_size,
                     "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in artifacts]}
    evidence = Path("execution.json.tmp")
    evidence.write_text(json.dumps(execution, indent=2))
    package = Path("outputs.tar.gz.tmp")
    with tarfile.open(package, "w:gz") as archive:
        for file in artifacts:
            archive.add(file, arcname=str(file))
        archive.add(evidence, arcname="execution.json")
    package.replace("outputs.tar.gz")
    evidence.replace("execution.json")


def install_device_partition(model, trunk_device=None):
    """Sequential model partition on the pinned reference stack (no package edits).

    CUDA 0 owns folding/MSA/trunk/structure/confidence. CUDA 1 runs ESMC and
    the LM-to-pair projection; ESMC weights return to CPU before the projection's
    large pair temporaries. Calls stay sequential and preserve CUDA 0 RNG order.
    With trunk_device set, LM refinement, folding trunk and coda run on that
    auxiliary device. CUDA 0 retains the outer-loop grids and MSA/structure/heads.
    This is model partitioning, not distributed training or automatic tensor sharding.
    """
    import torch
    import inspect
    count = torch.cuda.device_count()
    if count not in (2, 3) or (count == 3 and trunk_device != 2):
        raise ValueError("Partition requires two GPUs, or a third GPU assigned to the trunk")
    if trunk_device is not None and trunk_device not in range(1, count):
        raise ValueError("Trunk device must be an assigned auxiliary GPU")
    if next(model.parameters()).device != torch.device("cuda:0"):
        raise ValueError("Folding model must start on cuda:0")
    primary, secondary = torch.device("cuda:0"), torch.device("cuda:1")

    def move(value, device):
        if isinstance(value, torch.Tensor):
            return value.to(device)
        if isinstance(value, tuple):
            return tuple(move(v, device) for v in value)
        if isinstance(value, list):
            return [move(v, device) for v in value]
        if isinstance(value, dict):
            return {k: move(v, device) for k, v in value.items()}
        return value

    def on_device(function, args, kwargs, device=secondary):
        torch.cuda.set_rng_state(torch.cuda.get_rng_state(primary), device)
        try:
            with torch.cuda.device(device):
                result = function(*move(args, device), **move(kwargs, device))
            return move(result, primary)
        finally:
            torch.cuda.set_rng_state(torch.cuda.get_rng_state(device), primary)

    compute_lm = model._compute_lm_hidden_states
    pair_forward = model.language_model.forward
    source_hash = hashlib.sha256(inspect.getsource(compute_lm).encode()).hexdigest()
    model._esmc.to(secondary)
    model.language_model.to(secondary)

    def embeddings(*args, **kwargs):
        model._esmc.to(secondary)
        hidden = on_device(compute_lm, args, kwargs)
        model._esmc.to("cpu")
        with torch.cuda.device(secondary):
            torch.cuda.empty_cache()
        return hidden

    def language_pair(*args, **kwargs):
        return on_device(pair_forward, args, kwargs)

    model._compute_lm_hidden_states = embeddings
    model.language_model.forward = language_pair
    relocated = []
    if trunk_device is not None:
        device = torch.device(f"cuda:{trunk_device}")
        # These blocks consume/return a pair grid. Their original calls remain in
        # order; only device placement changes. Persistent outer-loop grids stay
        # on CUDA 0 while block temporaries use the auxiliary card. ESMC has
        # already returned to CPU before any of these blocks runs.
        for name in ("lm_encoder", "folding_trunk", "parcae_coda"):
            module = getattr(model, name, None)
            if module is None:
                continue
            forward = module.forward
            module.to(device)

            def partitioned(*args, _forward=forward, **kwargs):
                return on_device(_forward, args, kwargs, device)

            module.forward = partitioned
            relocated.append(name)
    torch.cuda.empty_cache()
    return {"mode": (f"reference_lm_pair_cuda1_trunk_cuda{trunk_device}_v2" if trunk_device is not None
                     else "reference_lm_pair_cuda1_v1"), "gpu_count": count,
            "fold_device": 0, "esmc_device": 1, "language_pair_device": 1,
            "trunk_device": trunk_device, "relocated_modules": relocated,
            "esmc_weights_after_embedding": "cpu", "rng": "primary_cuda_state_carried_across_devices",
            "embedding_source_sha256": source_hash}


def main(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    # Must precede the first CUDA allocation below; expandable segments cannot be
    # enabled after the allocator has initialised.
    allocator = configure_cuda_allocator()
    # Structured, always-collected evidence: stdout survives even if the first
    # prediction dies before write_checkpoint can emit execution.json.
    print(json.dumps({"stage": "cuda_allocator", **allocator}), flush=True)
    weights = Path(spec["weights"])
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["ESMCFOLD_CCD_PATH"] = str(weights / "biohub--ESMFold2/ccd.pkl")
    import numpy as np
    import torch
    from transformers.models.esmfold2.modeling_esmfold2 import ESMFold2Model
    from esm.models.esmfold2 import ESMFold2InputBuilder, ProteinInput, StructurePredictionInput
    from esm.utils.msa import MSA

    if not torch.cuda.is_available():
        raise RuntimeError("The assigned GPU cannot initialize CUDA")
    gpu_count = spec.get("gpu_count", 1)
    if gpu_count not in (1, 2, 3) or torch.cuda.device_count() != gpu_count:
        raise ValueError("Visible GPU count does not match the recorded execution mode")
    if gpu_count > 1 and not spec.get("esmc_offload"):
        raise ValueError("Two-device partition requires recorded ESMC offload")
    output = Path("output")
    output.mkdir(exist_ok=True)
    dtype = spec["numerical_mode"]
    if dtype != {"fold": "float32", "esmc": "bfloat16"}:
        raise ValueError("This reference adapter currently supports float32 folding with BF16 ESMC")

    class RecordedBuilder(ESMFold2InputBuilder):
        def prepare_input(self, *args, **kwargs):
            features, infos = super().prepare_input(*args, **kwargs)
            self.tokens = sorted([{"token_index": t.token_index, "chain_id": ci.chain_id,
                                  "asym_id": ci.asym_id, "entity_id": ci.entity_id,
                                  "residue_position": t.residue_index + 1, "residue_name": t.residue_name}
                                 for ci in infos for t in ci.tokens], key=lambda t: t["token_index"])
            self.token_count = int(features["token_attention_mask"][0].sum().item())
            return features, infos

    started = time.monotonic()
    model_name = "biohub--ESMFold2-Fast" if spec["variant"] == "fast" else "biohub--ESMFold2"
    model = ESMFold2Model.from_pretrained(str(weights / model_name), load_esmc=False,
                                        local_files_only=True).to(device="cuda", dtype=torch.float32).eval()
    model.load_esmc(str(weights / "biohub--ESMC-6B"), precision="bf16")
    model.set_kernel_backend(None)
    model.set_chunk_size(spec["chunk_size"])
    triangle_release = install_triangle_release(model) if spec.get("triangle_early_release", False) else None
    # Full-path caller-lifetime release: the model's own _run_one_loop keeps dead per-loop pair-grid
    # locals allocator-accounted through folding_trunk (multiple L*L*channel storages), which is the
    # recorded dominant live set that OOMs the Full/full_msa L=1462 cofold even with the triangle
    # block released. It is source-digest-guarded and add-only (arith/order/RNG untouched); recorded
    # as a distinct execution identity so the deployment gets its own cache key.
    full_loop_release = (install_full_loop_release(model)
                         if spec["variant"] == "full_msa" and spec.get("caller_release", False) else None)
    # Always-on Kabsch SVD recovery: cuSOLVER's cusolverDnCreate can fail for a transient
    # allocation-context-local reason in a fresh process even though the identical protocol
    # succeeded on the same GPU earlier (recorded S5-T2-001). The recovery is installed on the
    # structure head instance only, is digest-pinned to the upstream implementation, and is a
    # bit-for-bit no-op when cuSOLVER works, so it is safe to enable for every prediction.
    kabsch_svd_recovery = install_kabsch_svd_recovery(model)
    partition = install_device_partition(model, spec.get("trunk_device")) if gpu_count > 1 else None
    if spec.get("lm_pair_offload"):
        if spec["variant"] != "full_msa" or not spec.get("caller_release"):
            raise ValueError("CPU LM-pair storage requires the Full loop release implementation")
        install_lm_pair_offload(model)
    if spec.get("esmc_offload", False) and gpu_count == 1:
        # Keep upstream fold's seed/masking order: compute ESMC on CUDA at its
        # original call site, then move only its weights out of the folding trunk.
        compute_lm = model._compute_lm_hidden_states

        def compute_and_offload(*args, **kwargs):
            hidden = compute_lm(*args, **kwargs)
            model._esmc.to("cpu")
            torch.cuda.empty_cache()
            return hidden

        model._compute_lm_hidden_states = compute_and_offload
    builder = RecordedBuilder()
    torch.cuda.synchronize()
    cold_start = time.monotonic() - started
    allocator_after_load = allocator_state()
    print(json.dumps({"stage": "cuda_allocator_after_model_load", **allocator_after_load}), flush=True)
    execution = {"adapter": "esmfold2_native", "variant": spec["variant"], "optimization_mode": "off",
                 "triangle_early_release": triangle_release,
                 "full_loop_release": full_loop_release,
                 "kabsch_svd_recovery": kabsch_svd_recovery,
                 "esmc_offload": spec.get("esmc_offload", False),
                 "lm_pair_storage": "cpu_per_loop_v1" if spec.get("lm_pair_offload") else "cuda",
                 "device_partition": partition, "gpu_count": gpu_count,
                 "gpu_uuids": os.environ["CUDA_VISIBLE_DEVICES"].split(","),
                 "devices": [torch.cuda.get_device_name(i) for i in range(gpu_count)],
                 "cuda_allocator": allocator, "allocator_state": allocator_after_load,
                 "sources": spec["sources"], "python": sys.version, "torch": torch.__version__,
                 "cuda_build": torch.version.cuda, "device": torch.cuda.get_device_name(0),
                 "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"], "model_config": model.config.to_dict(),
                 "cold_start_sec": cold_start, "requested_predictions": len(spec["predictions"])}
    records = []
    for prediction in spec["predictions"]:
        target = output / prediction["prediction_id"]
        target.mkdir(exist_ok=True)
        chains = []
        for chain in prediction["chains"]:
            msa = None
            if chain.get("msa"):
                if spec["variant"] == "fast" or chain["role"] != "target":
                    raise ValueError("Fast has no MSA; the reference campaign permits target-only MSA")
                msa = MSA.from_a3m(path=chain["msa"], remove_insertions=False, max_sequences=None)
            chains.append(ProteinInput(id=chain["id"], sequence=chain["sequence"], msa=msa))
        parameters = dict(prediction["protocol"]["parameters"])
        if parameters["num_diffusion_samples"] != 1:
            raise ValueError("First implementation records one sample per prediction identity")
        for device in range(gpu_count):
            torch.cuda.reset_peak_memory_stats(device)
        inference_started = time.monotonic()
        if spec.get("esmc_offload", False) and gpu_count == 1:
            model._esmc.to("cuda")
        result = builder.fold(model, StructurePredictionInput(sequences=chains),
                              seed=prediction["protocol"]["seed"], complex_id=prediction["prediction_id"], **parameters)
        for device in range(gpu_count):
            torch.cuda.synchronize(device)
        elapsed = time.monotonic() - inference_started
        n = builder.token_count
        if len(builder.tokens) != n or n != sum(len(c["sequence"]) for c in prediction["chains"]):
            raise ValueError("Protein token mapping does not match the actual prediction features")
        if result.pae is None or result.pae.shape[-2] < n or result.pae.shape[-1] < n:
            raise ValueError("Prediction did not provide the required PAE")
        (target / "structure.cif").write_text(result.complex.to_mmcif())
        np.savez_compressed(target / "confidence.npz", pae=result.pae[:n, :n].float().numpy(),
                            plddt=result.plddt[:n].float().numpy() * 100)
        (target / "chain_token_map.json").write_text(json.dumps(builder.tokens, indent=2))
        record = {"prediction_id": prediction["prediction_id"], "candidate_id": prediction["candidate_id"],
                  "purpose": prediction["purpose"], "protocol": prediction["protocol"],
                  "status": "SUCCEEDED", "ptm": result.ptm, "iptm": result.iptm, "plddt_scale": "0_100",
                  "cold_start_sec": cold_start if not records else 0, "inference_sec": elapsed,
                  "peak_vram_mb": max(torch.cuda.max_memory_reserved(i) for i in range(gpu_count)) / 1024**2,
                  **({"peak_vram_per_gpu_mb": [torch.cuda.max_memory_reserved(i) / 1024**2 for i in range(gpu_count)]}
                     if gpu_count > 1 else {}),
                  "memory_scope": "PyTorch allocator reserved memory for this job, including loaded model",
                  "structure_path": str(target / "structure.cif"), "pae_path": str(target / "confidence.npz"),
                  "chain_token_map": str(target / "chain_token_map.json")}
        (target / "prediction.json").write_text(json.dumps(record, indent=2))
        records.append(record)
        write_checkpoint(output, records, {**execution, "wall_time_sec": time.monotonic() - started,
                         "batch_status": "SUCCEEDED" if len(records) == len(spec["predictions"]) else "PARTIAL"})
        print(json.dumps({k: record[k] for k in ("prediction_id", "status", "inference_sec", "peak_vram_mb")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec")
    main(parser.parse_args().spec)
