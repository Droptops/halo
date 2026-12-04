"""GQA-aware tiled causal attention in fp32 scores over cuBLAS tensor cores and fused Triton causal softmax.

Serves wide-head causal layers (such as Gemma 4's 512-dim global attention) in O(S) saved memory instead of
materializing or saving the full ``[B, H, S, S]`` score matrix, and without repeating KV heads."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.fp32_matmul import bmm_fp32, to_autocast_dtype

# Peak fp32 score-tile scratch per launch (256 MiB -> <= 384 MiB fwd, <= 768 MiB bwd scratch; O(S) saved).
_MAX_SCORES_BYTES = 256 * 1024 * 1024
_MAX_Q_TILE = 512
_MIN_Q_TILE = 64
_Q_TILE_ALIGN = 64
_FWD_SINGLE_MAX_K = 1024
_FWD_BLOCK_K = 1024
_BWD_BLOCK_K = 512
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)


def tile_plan(batch: int, heads: int, seq: int, max_scores_bytes: int = _MAX_SCORES_BYTES) -> tuple[int, int]:
    """``(batch_chunk, q_tile)`` keeping each tile's fp32 score buffer within ``max_scores_bytes``.

    Prefers keeping the full batch together while ``q_tile >= _MIN_Q_TILE``; for large batches chunks along the batch
    axis so cuBLAS GEMMs stay well-tiled without spiking scratch memory."""
    if batch <= 0 or heads <= 0 or seq <= 0:
        raise ValueError(f"expected positive (batch, heads, seq), got ({batch}, {heads}, {seq})")
    bytes_per_q_row_per_batch = heads * seq * 4
    max_q_all_batch = max_scores_bytes // max(batch * bytes_per_q_row_per_batch, 1)
    if max_q_all_batch >= _MIN_Q_TILE:
        q_tile = min(_MAX_Q_TILE, max_q_all_batch // _Q_TILE_ALIGN * _Q_TILE_ALIGN)
        return batch, min(seq, max(_Q_TILE_ALIGN, q_tile))
    # Large batch: pick a batch chunk that keeps q_tile >= _MIN_Q_TILE when a single row fits.
    max_q_one_row = max_scores_bytes // max(bytes_per_q_row_per_batch, 1)
    q_tile = min(_MAX_Q_TILE, max(_Q_TILE_ALIGN, (max_q_one_row // _Q_TILE_ALIGN) * _Q_TILE_ALIGN))
    q_tile = min(seq, q_tile)
    batch_chunk = max(1, min(batch, max_scores_bytes // max(q_tile * bytes_per_q_row_per_batch, 1)))
    return batch_chunk, q_tile


@triton.jit(do_not_specialize=["q_start", "q_len", "kv_len"])
def _causal_softmax_fwd_single_kernel(
    scores_ptr,
    probs_ptr,
    lse_ptr,
    q_start,
    q_len,
    kv_len,
    scale,
    BLOCK_K: tl.constexpr,
):
    """Single-pass causal softmax when ``kv_len <= BLOCK_K``: reads fp32 scores once, writes 16-bit probs and fp32 LSE."""
    row = tl.program_id(0).to(tl.int64)
    q_pos = q_start + (row % q_len)
    keys = tl.arange(0, BLOCK_K)
    in_bounds = keys < kv_len
    valid = keys <= q_pos
    offsets = row * kv_len + keys
    s = tl.load(scores_ptr + offsets, mask=valid, other=float("-inf"))
    s = tl.where(valid, s * scale, float("-inf"))
    m = tl.max(s, axis=0)
    exp_s = tl.where(valid, tl.exp(s - m), 0.0)
    denom = tl.sum(exp_s, axis=0)
    lse = m + tl.log(denom)
    if lse_ptr is not None:
        tl.store(lse_ptr + row, lse)
    probs = tl.where(valid, exp_s / denom, 0.0)
    tl.store(probs_ptr + offsets, probs, mask=in_bounds)


@triton.jit(do_not_specialize=["q_start", "q_len", "kv_len"])
def _causal_softmax_fwd_loop_kernel(
    scores_ptr,
    probs_ptr,
    lse_ptr,
    q_start,
    q_len,
    kv_len,
    scale,
    BLOCK_K: tl.constexpr,
):
    """Two-pass online-safe causal softmax for ``kv_len > BLOCK_K``: exact fp32 LSE, 16-bit probs, masked tail zeroed."""
    row = tl.program_id(0).to(tl.int64)
    q_pos = q_start + (row % q_len)
    row_offset = row * kv_len
    row_scores = scores_ptr + row_offset
    row_probs = probs_ptr + row_offset

    # First key block always contains key 0 <= q_pos, so m and denom start finite with no -inf subtraction edge cases.
    keys0 = tl.arange(0, BLOCK_K)
    valid0 = keys0 <= q_pos
    s0 = tl.load(row_scores + keys0, mask=valid0, other=float("-inf"))
    s0 = tl.where(valid0, s0 * scale, float("-inf"))
    m = tl.max(s0, axis=0)
    denom = tl.sum(tl.where(valid0, tl.exp(s0 - m), 0.0), axis=0)

    k_base = BLOCK_K
    while k_base <= q_pos:
        keys = k_base + tl.arange(0, BLOCK_K)
        valid = keys <= q_pos
        s = tl.load(row_scores + keys, mask=valid, other=float("-inf"))
        s = tl.where(valid, s * scale, float("-inf"))
        block_m = tl.max(s, axis=0)
        new_m = tl.maximum(m, block_m)
        denom = denom * tl.exp(m - new_m) + tl.sum(tl.where(valid, tl.exp(s - new_m), 0.0), axis=0)
        m = new_m
        k_base += BLOCK_K

    lse = m + tl.log(denom)
    if lse_ptr is not None:
        tl.store(lse_ptr + row, lse)

    zeros = tl.zeros((BLOCK_K,), dtype=tl.float32)
    k_base = 0
    while k_base < kv_len:
        keys = k_base + tl.arange(0, BLOCK_K)
        in_bounds = keys < kv_len
        if k_base <= q_pos:
            valid = keys <= q_pos
            s = tl.load(row_scores + keys, mask=valid, other=0.0)
            probs = tl.where(valid, tl.exp(s * scale - lse), 0.0)
            tl.store(row_probs + keys, probs, mask=in_bounds)
        else:
            tl.store(row_probs + keys, zeros, mask=in_bounds)
        k_base += BLOCK_K


@triton.jit(do_not_specialize=["q_start", "q_len", "kv_len"])
def _causal_softmax_bwd_kernel(
    scores_ptr,
    dp_ptr,
    lse_ptr,
    delta_ptr,
    probs_ptr,
    ds_ptr,
    q_start,
    q_len,
    kv_len,
    scale,
    BLOCK_K: tl.constexpr,
):
    """Fused causal softmax backward: reconstructs probs and d_scores from fp32 scores, dP, LSE and delta in one pass."""
    row = tl.program_id(0).to(tl.int64)
    k_start = tl.program_id(1) * BLOCK_K
    keys = k_start + tl.arange(0, BLOCK_K)
    in_bounds = keys < kv_len
    q_pos = q_start + (row % q_len)
    offsets = row * kv_len + keys
    if k_start > q_pos:
        zeros = tl.zeros((BLOCK_K,), dtype=tl.float32)
        if probs_ptr is not None:
            tl.store(probs_ptr + offsets, zeros, mask=in_bounds)
        if ds_ptr is not None:
            tl.store(ds_ptr + offsets, zeros, mask=in_bounds)
        return

    allowed = keys <= q_pos
    scores = tl.load(scores_ptr + offsets, mask=allowed, other=0.0)
    lse = tl.load(lse_ptr + row)
    probs = tl.where(allowed, tl.exp(scores * scale - lse), 0.0)
    if probs_ptr is not None:
        tl.store(probs_ptr + offsets, probs, mask=in_bounds)
    if ds_ptr is not None:
        dp = tl.load(dp_ptr + offsets, mask=allowed, other=0.0)
        delta = tl.load(delta_ptr + row)
        ds = tl.where(allowed, probs * (dp - delta) * scale, 0.0)
        tl.store(ds_ptr + offsets, ds, mask=in_bounds)


def _causal_softmax_fwd(
    scores: torch.Tensor,
    q_start: int,
    q_len: int,
    scale: float,
    dtype: torch.dtype,
    lse_out: torch.Tensor | None,
) -> torch.Tensor:
    """``scores`` is contiguous ``[B_c * KV, G * q_len, kv_len]`` fp32; returns ``probs`` in ``dtype``."""
    kv_len = scores.shape[-1]
    n_rows = scores.numel() // kv_len
    probs = torch.empty(scores.shape, dtype=dtype, device=scores.device)
    if kv_len <= _FWD_SINGLE_MAX_K:
        _causal_softmax_fwd_single_kernel[(n_rows,)](
            scores,
            probs,
            lse_out,
            q_start,
            q_len,
            kv_len,
            scale,
            BLOCK_K=_FWD_SINGLE_MAX_K,
            num_warps=8,
        )
    else:
        _causal_softmax_fwd_loop_kernel[(n_rows,)](
            scores,
            probs,
            lse_out,
            q_start,
            q_len,
            kv_len,
            scale,
            BLOCK_K=_FWD_BLOCK_K,
            num_warps=8,
        )
    return probs


def _causal_softmax_bwd(
    scores: torch.Tensor,
    dp: torch.Tensor | None,
    lse_tile: torch.Tensor,
    delta_tile: torch.Tensor | None,
    q_start: int,
    q_len: int,
    scale: float,
    writes_probs: bool,
    dtype: torch.dtype,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    kv_len = scores.shape[-1]
    n_rows = scores.numel() // kv_len
    probs = torch.empty(scores.shape, dtype=dtype, device=scores.device) if writes_probs else None
    ds = torch.empty(scores.shape, dtype=dtype, device=scores.device) if dp is not None else None
    grid = (n_rows, triton.cdiv(kv_len, _BWD_BLOCK_K))
    _causal_softmax_bwd_kernel[grid](
        scores,
        dp,
        lse_tile,
        delta_tile,
        probs,
        ds,
        q_start,
        q_len,
        kv_len,
        scale,
        BLOCK_K=_BWD_BLOCK_K,
        num_warps=4,
    )
    return probs, ds


def _forward_tile(
    q_tile: torch.Tensor,
    k_pref: torch.Tensor,
    v_pref: torch.Tensor,
    q_start: int,
    q_len: int,
    scale: float,
    lse_tile: torch.Tensor | None,
) -> torch.Tensor:
    """Isolated frame so fp32 ``scores`` is freed before the output matmul."""
    scores = bmm_fp32(q_tile, k_pref.transpose(1, 2))
    probs = _causal_softmax_fwd(scores, q_start, q_len, scale, q_tile.dtype, lse_tile)
    del scores
    return torch.bmm(probs, v_pref)


def _backward_tile_softmax(
    q_tile: torch.Tensor,
    k_pref: torch.Tensor,
    v_pref: torch.Tensor,
    do_tile: torch.Tensor,
    lse_tile: torch.Tensor,
    delta_tile: torch.Tensor | None,
    q_start: int,
    q_len: int,
    scale: float,
    needs_scores_grad: bool,
    needs_value_grad: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Isolated frame so fp32 ``scores`` and ``dp`` are freed before dQ/dK/dV matmuls."""
    scores = bmm_fp32(q_tile, k_pref.transpose(1, 2))
    dp = bmm_fp32(do_tile, v_pref.transpose(1, 2)) if needs_scores_grad else None
    return _causal_softmax_bwd(scores, dp, lse_tile, delta_tile, q_start, q_len, scale, needs_value_grad, q_tile.dtype)


def _tiled_causal_backward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    grad_out: torch.Tensor,
    scale: float,
    needs_q: bool,
    needs_k: bool,
    needs_v: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """O(S)-memory GQA-aware tiled causal backward from saved ``(Q, K, V, out, lse)``."""
    batch, heads, seq, dim = query.shape
    kv_heads = key.shape[1]
    group = heads // kv_heads
    batch_chunk, q_tile_size = tile_plan(batch, heads, seq)

    with torch.autocast(query.device.type, enabled=False):
        key_3d = key.contiguous().view(batch * kv_heads, seq, dim)
        val_3d = value.contiguous().view(batch * kv_heads, seq, dim)
        d_query = torch.empty_like(query) if needs_q else None
        d_key_fp32 = (
            torch.zeros(batch * kv_heads, seq, dim, dtype=torch.float32, device=key.device) if needs_k else None
        )
        d_val_fp32 = (
            torch.zeros(batch * kv_heads, seq, dim, dtype=torch.float32, device=value.device) if needs_v else None
        )
        needs_scores_grad = needs_q or needs_k
        delta = (
            (grad_out.float() * out.float()).sum(dim=-1).transpose(1, 2).contiguous() if needs_scores_grad else None
        )

        for b_start in range(0, batch, batch_chunk):
            b_end = min(b_start + batch_chunk, batch)
            b_cur = b_end - b_start
            kv_slice = slice(b_start * kv_heads, b_end * kv_heads)
            for q_start in range(0, seq, q_tile_size):
                q_end = min(q_start + q_tile_size, seq)
                cur_q = q_end - q_start
                q_tile = query[b_start:b_end, :, q_start:q_end].contiguous().view(b_cur * kv_heads, group * cur_q, dim)
                do_tile = (
                    grad_out[b_start:b_end, q_start:q_end]
                    .transpose(1, 2)
                    .contiguous()
                    .view(b_cur * kv_heads, group * cur_q, dim)
                )
                lse_tile = lse[b_start:b_end, :, q_start:q_end].contiguous()
                delta_tile = delta[b_start:b_end, :, q_start:q_end].contiguous() if delta is not None else None
                k_pref = key_3d[kv_slice, :q_end]
                v_pref = val_3d[kv_slice, :q_end]

                probs, ds = _backward_tile_softmax(
                    q_tile,
                    k_pref,
                    v_pref,
                    do_tile,
                    lse_tile,
                    delta_tile,
                    q_start,
                    cur_q,
                    scale,
                    needs_scores_grad,
                    needs_v,
                )
                if d_query is not None:
                    d_query[b_start:b_end, :, q_start:q_end] = torch.bmm(ds, k_pref).view(b_cur, heads, cur_q, dim)
                if d_key_fp32 is not None:
                    bmm_fp32(ds.transpose(1, 2), q_tile, out=d_key_fp32[kv_slice, :q_end])
                if d_val_fp32 is not None:
                    bmm_fp32(probs.transpose(1, 2), do_tile, out=d_val_fp32[kv_slice, :q_end])

        d_key = None if d_key_fp32 is None else d_key_fp32.view(batch, kv_heads, seq, dim).to(key.dtype)
        d_val = None if d_val_fp32 is None else d_val_fp32.view(batch, kv_heads, seq, dim).to(value.dtype)
    return d_query, d_key, d_val


class _TiledCausalAttention(torch.autograd.Function):
    """Causal GQA attention tiled along Q in fp32 scores; saves only ``(Q, K, V, out, lse)`` (O(S) memory)."""

    @staticmethod
    def forward(ctx, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> torch.Tensor:
        batch, heads, seq, dim = query.shape
        kv_heads = key.shape[1]
        group = heads // kv_heads
        records_grad = any(ctx.needs_input_grad[:3])
        batch_chunk, q_tile_size = tile_plan(batch, heads, seq)

        key_3d = key.contiguous().view(batch * kv_heads, seq, dim)
        val_3d = value.contiguous().view(batch * kv_heads, seq, dim)
        out = torch.empty(batch, seq, heads, dim, dtype=query.dtype, device=query.device)
        lse = torch.empty(batch, heads, seq, dtype=torch.float32, device=query.device) if records_grad else None

        for b_start in range(0, batch, batch_chunk):
            b_end = min(b_start + batch_chunk, batch)
            b_cur = b_end - b_start
            kv_slice = slice(b_start * kv_heads, b_end * kv_heads)
            for q_start in range(0, seq, q_tile_size):
                q_end = min(q_start + q_tile_size, seq)
                cur_q = q_end - q_start
                q_tile = query[b_start:b_end, :, q_start:q_end].contiguous().view(b_cur * kv_heads, group * cur_q, dim)
                lse_tile = (
                    torch.empty(b_cur, heads, cur_q, dtype=torch.float32, device=query.device)
                    if records_grad
                    else None
                )
                out_tile = _forward_tile(
                    q_tile, key_3d[kv_slice, :q_end], val_3d[kv_slice, :q_end], q_start, cur_q, scale, lse_tile
                )
                out[b_start:b_end, q_start:q_end] = out_tile.view(b_cur, heads, cur_q, dim).transpose(1, 2)
                if lse is not None:
                    lse[b_start:b_end, :, q_start:q_end] = lse_tile

        if records_grad:
            ctx.save_for_backward(query, key, value, out, lse)
            ctx.scale = scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        query, key, value, out, lse = ctx.saved_tensors
        dq, dk, dv = _tiled_causal_backward(
            query, key, value, out, lse, grad_out, ctx.scale, *ctx.needs_input_grad[:3]
        )
        return dq, dk, dv, None


class _ExactMatmulFwdTiledBwdAttention(torch.autograd.Function):
    """Bit-exact ``_matmul_global_attention`` causal forward saving only ``(Q, K, V, out, lse)`` (freeing the
    ``[B, H, S, S]`` fp32/bf16 score planes immediately) paired with O(S)-memory GQA-aware tiled backward."""

    @staticmethod
    def forward(ctx, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> torch.Tensor:
        batch, heads, seq, dim = query.shape
        kv_heads = key.shape[1]
        group = heads // kv_heads
        records_grad = any(ctx.needs_input_grad[:3])

        q = query.reshape(batch * kv_heads, group * seq, dim)
        k = key.reshape(batch * kv_heads, seq, dim)
        scores = bmm_fp32(q, k.transpose(1, 2))
        if scale != 1.0:
            scores.mul_(scale)
        scores = scores.view(batch, kv_heads, group, seq, seq)
        allowed = torch.ones(seq, seq, dtype=torch.bool, device=query.device).tril()
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        lse = torch.logsumexp(scores, dim=-1).view(batch, heads, seq).contiguous() if records_grad else None
        probs = torch.softmax(scores, dim=-1)
        del scores
        out = torch.matmul(probs.to(query.dtype).view(batch, kv_heads, group * seq, seq), value)
        del probs
        out = out.view(batch, heads, seq, dim).transpose(1, 2).contiguous()
        if records_grad:
            ctx.save_for_backward(query, key, value, out, lse)
            ctx.scale = scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        query, key, value, out, lse = ctx.saved_tensors
        dq, dk, dv = _tiled_causal_backward(
            query, key, value, out, lse, grad_out, ctx.scale, *ctx.needs_input_grad[:3]
        )
        return dq, dk, dv, None


class _ExactSDPAFwdTiledBwdAttention(torch.autograd.Function):
    """Bit-exact mem-efficient SDPA causal forward paired with O(S)-memory GQA-aware tiled backward (4-5x faster
    than SM80 mem-efficient SDPA backward on wide 512-dim heads past the matmul budget, with identical forward)."""

    @staticmethod
    def forward(ctx, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> torch.Tensor:
        batch, heads, seq, dim = query.shape
        kv_heads = key.shape[1]
        group = heads // kv_heads
        records_grad = any(ctx.needs_input_grad[:3])

        k_rep = key.repeat_interleave(group, dim=1) if group > 1 else key
        if key.data_ptr() == value.data_ptr() and key.shape == value.shape and key.stride() == value.stride():
            v_rep = k_rep
        else:
            v_rep = value.repeat_interleave(group, dim=1) if group > 1 else value
        out, lse, *_ = torch.ops.aten._efficient_attention_forward(
            query.transpose(1, 2),
            k_rep.transpose(1, 2),
            v_rep.transpose(1, 2),
            None,
            None,
            None,
            None,
            None,
            0.0,
            1,
            compute_log_sumexp=records_grad,
            scale=scale,
        )
        del k_rep, v_rep
        out = out.contiguous()
        if records_grad:
            ctx.save_for_backward(query, key, value, out, lse[:, :, :seq].float().contiguous())
            ctx.scale = scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        query, key, value, out, lse = ctx.saved_tensors
        dq, dk, dv = _tiled_causal_backward(
            query, key, value, out, lse, grad_out, ctx.scale, *ctx.needs_input_grad[:3]
        )
        return dq, dk, dv, None


def _prepare_tiled_inputs(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, caller: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    query, key, value = to_autocast_dtype(query, key, value)
    if query.dtype not in _SUPPORTED_DTYPES or not (query.dtype == key.dtype == value.dtype):
        raise ValueError(f"{caller} expects matching bf16/fp16 tensors, got {(query.dtype, key.dtype, value.dtype)}")
    return query, key, value


def tiled_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Causal attention for ``[B, H, S, D]`` queries and ``[B, KV, S, D]`` keys/values on CUDA in bf16/fp16.
    Returns ``[B, S, H, D]``."""
    query, key, value = _prepare_tiled_inputs(query, key, value, "tiled_causal_attention")
    with torch.autocast(query.device.type, enabled=False):
        return _TiledCausalAttention.apply(query, key, value, scale)


def exact_matmul_fwd_tiled_bwd_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Bit-exact ``_matmul_global_attention`` causal forward with O(S)-memory tiled backward. Returns ``[B, S, H, D]``."""
    query, key, value = _prepare_tiled_inputs(query, key, value, "exact_matmul_fwd_tiled_bwd_attention")
    with torch.autocast(query.device.type, enabled=False):
        return _ExactMatmulFwdTiledBwdAttention.apply(query, key, value, scale)


def exact_sdpa_fwd_tiled_bwd_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Bit-exact mem-efficient SDPA causal forward with O(S)-memory tiled backward. Returns ``[B, S, H, D]``."""
    query, key, value = _prepare_tiled_inputs(query, key, value, "exact_sdpa_fwd_tiled_bwd_attention")
    with torch.autocast(query.device.type, enabled=False):
        return _ExactSDPAFwdTiledBwdAttention.apply(query, key, value, scale)
