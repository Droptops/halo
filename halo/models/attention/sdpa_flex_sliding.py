"""The ``sdpa_flex_sliding`` attention: masked causal layers on compiled FlexAttention (with FA3 backward on Hopper
for pure sliding windows), unmasked/short causal narrow-head layers on bit-exact mem-efficient SDPA forward with
FlashAttention backward, wide-head global layers on bit-exact matmul or SDPA forward with O(S)-memory tiled backward
(or per-document mem-efficient attention on packed rows past the budget), the rest on ``sdpa``."""

from __future__ import annotations

import functools
import importlib
import logging
from collections.abc import Callable

import torch
from torch.autograd.function import once_differentiable
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag
from halo.hardware import is_blackwell_gpu, is_hopper_gpu
from halo.kernels.fp32_matmul import bmm_fp32, to_autocast_dtype
from halo.kernels.tiled_causal_attention import (
    exact_matmul_fwd_tiled_bwd_attention,
    exact_sdpa_fwd_tiled_bwd_attention,
)
from halo.log import warn_once
from halo.models.attention.gpt_oss_sinks import uses_gpt_oss_sinks
from halo.models.attention.layout import (
    AttentionCall,
    attention_call,
    attention_calls,
    has_sliding_window_layers,
)
from halo.models.attention.selection import (
    FLASH_MAX_HEAD_DIM,
    declared_model_class,
    effective_attn_implementation,
    flash_attention_deterministic,
    has_attention_logit_softcap,
    has_head_dim_beyond_flash,
)

logger = logging.getLogger(__name__)

SDPA_FLEX_SLIDING = "sdpa_flex_sliding"

# A call carrying any of these keeps SDPA.
_SDPA_ONLY_KWARGS = ("s_aux", "softcap", "position_bias")

# Saved for backward per score: the fp32 softmax output and the 16-bit weights.
_SAVED_BYTES_PER_SCORE = 6
# 16 heads at 4,096 tokens per row; past it a global layer moves to SDPA-fwd + tiled-bwd or varlen SDPA.
MATMUL_GLOBAL_BUDGET_BYTES = 2 * 2**30
# Minimum sequence length where exact-matmul-fwd + tiled-bwd beats saving [B, H, S, S] scores (2k/4k saves 1.9-7.5 GiB).
_EXACT_MATMUL_TILED_MIN_SEQ = 2048
# Minimum sequence length where exact-SDPA-fwd + tiled-bwd replaces full mem-efficient SDPA past the matmul budget.
_EXACT_SDPA_TILED_MIN_SEQ = 512
# Minimum micro-batch query tokens (B * S) before swapping matched SDPA backward for cross-backend FlashAttention
# backward: below this volume, layout-transpose overhead and unaveraged per-tile cross-backend gradient rounding
# outweigh the backward speedup (4-arm 2x H200 ablation isolated a -0.0063 loss_mean shift at 1,024 tokens).
_EXACT_SDPA_FLASH_BWD_MIN_TOKENS = 2048
# Upstream FA3 Hopper backward rejects deterministic=True above head_dim 128.
_FA3_MAX_DETERMINISTIC_HEAD_DIM = 128
_FLASH_DTYPES = (torch.bfloat16, torch.float16)
_FLASH_HEAD_DIM_ALIGN = 8
# `aten::_efficient_attention_forward` requires an explicit attn_bias's last dim to be aligned to 8 elements.
_SDPA_BIAS_ALIGN = 8

# Tuned on Gemma 4's head_dim-256 sliding layers on SM100+. A length-dependent choice would be a guard the compiled
# kernel recompiles on.
_SM100_SLIDING_KERNEL_OPTIONS = {
    "BLOCK_M": 128,
    "BLOCK_N": 64,
    "BLOCK_M1": 32,
    "BLOCK_N1": 64,
    "BLOCK_M2": 64,
    "BLOCK_N2": 32,
    "num_warps": 8,
    "num_stages": 2,
}
_TUNED_HEAD_DIM = 256

# FlexAttention's block-sparsity tile.
_TILE = 128
# The narrowest query/key or value head Inductor's FlexAttention kernel takes (``tl.dot``'s minimum); a narrower
# one keeps SDPA, as a head wider than FLASH_MAX_HEAD_DIM does.
FLEX_MIN_HEAD_DIM = 16
# Query rows of a dense mask reduced to key runs per pass, to bound the temporaries.
_INTERVAL_ROWS = 256

# Cached on the dense mask so every layer of a forward shares them and they are freed with it.
_INTERVALS_ATTR = "_flex_sliding_intervals"
_BLOCK_MASKS_ATTR = "_flex_sliding_block_masks"
_DOCUMENTS_ATTR = "_flex_sliding_documents"
_PURE_SLIDING_ATTR = "_flex_sliding_pure_causal"
_ATTN_BIAS_ATTR = "_flex_sliding_attn_bias"
# ``custom_mask_type`` of the mem-efficient kernel: causal from each document's first query and key.
_CAUSAL_FROM_TOP_LEFT = 1

# Every call has one shape family per attention signature (one padded row, a block mask, autocast off, all
# inputs requiring grad or none), so it compiles once per signature at warm-up.
_compiled_flex = torch.compile(flex_attention, dynamic=True)

# The deterministic-algorithms mode the warm-up compiled under, ``None`` in a process that ran none.
_warmed_deterministic: bool | None = None

_warned_unwarmed_calls: set[tuple] = set()


def _pad_to_tile(length: int) -> int:
    return -length % _TILE


def key_intervals(allowed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Per query, the first and last key of a boolean ``[Q, K]`` mask as int32 ``[Q]`` tensors (an empty row gets
    ``first = K``, ``last = -1``), or ``None`` when some query's keys are not one contiguous run."""
    q_len, kv_len = allowed.shape
    first = torch.empty(q_len, dtype=torch.int32, device=allowed.device)
    last = torch.empty_like(first)
    contiguous = torch.ones((), dtype=torch.bool, device=allowed.device)
    for start in range(0, q_len, _INTERVAL_ROWS):
        rows = allowed[start : start + _INTERVAL_ROWS]
        count = rows.sum(dim=-1, dtype=torch.int32)
        lo = rows.view(torch.uint8).argmax(dim=-1)  # the first allowed key (0 for an empty row)
        runs = rows[:, 0].to(torch.int32) + (rows[:, 1:] & ~rows[:, :-1]).sum(dim=-1, dtype=torch.int32)
        contiguous &= (runs <= 1).all()
        empty = count == 0
        first[start : start + rows.shape[0]] = torch.where(empty, kv_len, lo)
        last[start : start + rows.shape[0]] = torch.where(empty, -1, lo + count - 1)
    if not contiguous.item():  # one host sync per mask, which every sliding layer of a forward shares
        return None
    return first, last


def _row_intervals(attention_mask: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
    """Per-row ``(first, last)`` key intervals cached once on ``attention_mask``; ``None`` if non-contiguous."""
    if hasattr(attention_mask, _INTERVALS_ATTR):
        return getattr(attention_mask, _INTERVALS_ATTR)
    intervals: list[tuple[torch.Tensor, torch.Tensor]] | None = []
    for row in attention_mask.to(torch.bool):
        pair = key_intervals(row[0])
        if pair is None:
            intervals = None
            break
        intervals.append(pair)
    setattr(attention_mask, _INTERVALS_ATTR, intervals)
    return intervals


def _is_pure_sliding_causal_mask(attention_mask: torch.Tensor, sliding_window: int | None) -> bool:
    """Whether every row of a ``[B, 1, S, S]`` boolean mask is exact unpadded, non-packed causal (or sliding-window
    causal with ``sliding_window``). Verified from the mask's exact ``(first, last)`` intervals and cached on it."""
    if attention_mask.ndim != 4 or attention_mask.shape[1] != 1 or attention_mask.shape[2] != attention_mask.shape[3]:
        return False
    cache: dict[int | None, bool] = getattr(attention_mask, _PURE_SLIDING_ATTR, None)
    if cache is None:
        cache = {}
        setattr(attention_mask, _PURE_SLIDING_ATTR, cache)
    if sliding_window in cache:
        return cache[sliding_window]

    intervals = _row_intervals(attention_mask)
    if not intervals:
        cache[sliding_window] = False
        return False
    seq = attention_mask.shape[-1]
    positions = torch.arange(seq, dtype=torch.int32, device=attention_mask.device)
    expected_first = (
        (positions - (sliding_window - 1)).clamp_(min=0)
        if sliding_window is not None and sliding_window < seq
        else torch.zeros_like(positions)
    )
    matches = torch.ones((), dtype=torch.bool, device=attention_mask.device)
    for first, last in intervals:
        matches &= (last == positions).all() & (first == expected_first).all()
    result = bool(matches.item())
    cache[sliding_window] = result
    return result


def _cached_attn_bias(attention_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Boolean ``[B, 1, S, S]`` mask converted once per dtype to the ``0 / -inf`` additive bias SDPA builds."""
    cache: dict[torch.dtype, torch.Tensor] = getattr(attention_mask, _ATTN_BIAS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(attention_mask, _ATTN_BIAS_ATTR, cache)
    bias = cache.get(dtype)
    if bias is None:
        bias = torch.zeros(attention_mask.shape, dtype=dtype, device=attention_mask.device).masked_fill_(
            ~attention_mask.to(torch.bool), float("-inf")
        )
        cache[dtype] = bias
    return bias


def interval_block_mask(first: torch.Tensor, last: torch.Tensor, kv_len: int) -> BlockMask:
    """Both sides padded to whole tiles. The mask function compares against the two ``[Q]`` bounds, as a ``[Q, K]``
    grid's flattened offset outgrows int32 past about 46k tokens."""
    q_len = first.shape[0]
    q_pad, kv_pad = q_len + _pad_to_tile(q_len), kv_len + _pad_to_tile(kv_len)
    first = torch.nn.functional.pad(first, (0, q_pad - q_len), value=kv_pad)
    last = torch.nn.functional.pad(last, (0, q_pad - q_len), value=-1)
    tile_first, tile_last = first.view(-1, _TILE), last.view(-1, _TILE)
    starts = torch.arange(0, kv_pad, _TILE, device=first.device, dtype=torch.int32)
    ends = starts + _TILE - 1
    full = (tile_first.amax(dim=1)[:, None] <= starts) & (tile_last.amin(dim=1)[:, None] >= ends)
    reached = (tile_first.amin(dim=1)[:, None] <= ends) & (tile_last.amax(dim=1)[:, None] >= starts)
    partial = reached & ~full

    def blocks(selected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        counts = selected.sum(dim=-1, dtype=torch.int32)
        indices = torch.argsort(selected.to(torch.int8), dim=-1, descending=True, stable=True).to(torch.int32)
        return counts[None, None], indices[None, None]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx >= first[q_idx]) & (kv_idx <= last[q_idx])

    return BlockMask.from_kv_blocks(
        *blocks(partial), *blocks(full), BLOCK_SIZE=_TILE, mask_mod=mask_mod, seq_lengths=(q_pad, kv_pad)
    )


def row_block_masks(attention_mask: torch.Tensor) -> list[BlockMask] | None:
    """``None`` when a row allows some query a non-contiguous set of keys, left to SDPA. Built once per mask."""
    masks = getattr(attention_mask, _BLOCK_MASKS_ATTR, None)
    if masks is not None:
        return masks or None
    kv_len = attention_mask.shape[-1]
    intervals = _row_intervals(attention_mask)
    masks = [] if intervals is None else [interval_block_mask(first, last, kv_len) for first, last in intervals]
    setattr(attention_mask, _BLOCK_MASKS_ATTR, masks)
    return masks or None


def causal_documents(attention_mask: torch.Tensor) -> tuple[torch.Tensor, int] | None:
    """``(cu_seqlens, max_len)`` when each query attends exactly its own document, from the document's first token up
    to itself; ``None`` for any other mask, which SDPA then serves. Built once per mask tensor."""
    if hasattr(attention_mask, _DOCUMENTS_ATTR):
        return getattr(attention_mask, _DOCUMENTS_ATTR)
    batch, _, seq, _ = attention_mask.shape
    positions = torch.arange(seq, dtype=torch.int32, device=attention_mask.device)
    causal = torch.ones((), dtype=torch.bool, device=attention_mask.device)
    starts, documents = [], None
    intervals = _row_intervals(attention_mask)
    if intervals is not None:
        for first, last in intervals:
            begins = first == positions
            document_start = torch.where(begins, positions, 0).cummax(dim=0).values
            causal &= ((last == positions) & (first == document_start)).all()
            starts.append(positions[begins] + len(starts) * seq)
        if causal.item():
            cu_seqlens = torch.cat([*starts, positions.new_tensor([batch * seq])])
            documents = cu_seqlens, int(cu_seqlens.diff().max())
    setattr(attention_mask, _DOCUMENTS_ATTR, documents)
    return documents


@functools.lru_cache(maxsize=1)
def _flash_backward_kernel() -> tuple[str, Callable] | None:
    """Resolve the fastest installed dense FlashAttention backward kernel (FA3 on Hopper, else FA2), or ``None``."""
    if is_hopper_gpu():
        try:
            fa3 = importlib.import_module("flash_attn_interface")
            fn = getattr(fa3, "_flash_attn_backward", None)
            if fn is not None:
                return "fa3", fn
        except ImportError:
            pass
    try:
        fa2 = importlib.import_module("flash_attn.flash_attn_interface")
        fn = getattr(fa2, "_wrapped_flash_attn_backward", None)
        if fn is not None:
            return "fa2", fn
    except ImportError:
        pass
    return None


def _run_flash_backward(
    impl: str,
    bwd_fn: Callable,
    do_bshd: torch.Tensor,
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    o_bshd: torch.Tensor,
    lse: torch.Tensor,
    scale: float,
    sliding_window: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dq = torch.empty_like(q_bshd)
    dk = torch.empty_like(k_bshd)
    dv = torch.empty_like(v_bshd)
    w_left = (sliding_window - 1) if sliding_window else -1
    deterministic = flash_attention_deterministic() or torch.are_deterministic_algorithms_enabled()
    if impl == "fa3":
        bwd_fn(
            do_bshd,
            q_bshd,
            k_bshd,
            v_bshd,
            o_bshd,
            lse,
            None,
            None,
            None,
            None,
            None,
            None,
            dq,
            dk,
            dv,
            softmax_scale=scale,
            is_causal=True,
            window_size_left=w_left,
            window_size_right=0,
            softcap=0.0,
            deterministic=deterministic,
        )
    else:
        bwd_fn(
            do_bshd,
            q_bshd,
            k_bshd,
            v_bshd,
            o_bshd,
            lse,
            dq,
            dk,
            dv,
            0.0,
            scale,
            True,
            w_left,
            0,
            0.0,
            None,
            deterministic,
            rng_state=None,
        )
    return dq.transpose(1, 2), dk.transpose(1, 2), dv.transpose(1, 2)


def _padded_rows(tensor: torch.Tensor) -> list[torch.Tensor]:
    """Each batch row of ``[B, H, S, D]`` as a contiguous ``[1, H, S', D]``, ``S'`` padded to whole tiles."""
    padding = _pad_to_tile(tensor.shape[-2])
    return [
        torch.nn.functional.pad(row, (0, 0, 0, padding)) if padding else row.contiguous() for row in tensor.split(1)
    ]


def _block_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_masks: list[BlockMask],
    scaling: float | None,
) -> torch.Tensor:
    """Returns ``[B, S, H, D]``."""
    q_len = query.shape[-2]
    # fp32 rotary output beside 16-bit values would otherwise be a graph the warm-up never compiled.
    query, key, value = to_autocast_dtype(query, key, value)
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value = (t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value))
    tuned = (
        query.dtype in (torch.bfloat16, torch.float16) and query.shape[-1] == _TUNED_HEAD_DIM and is_blackwell_gpu()
    )
    kernel_options = _SM100_SLIDING_KERNEL_OPTIONS if tuned else None
    rows = zip(_padded_rows(query), _padded_rows(key), _padded_rows(value), block_masks, strict=True)
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        out = torch.cat(
            [
                _compiled_flex(
                    q,
                    k,
                    v,
                    block_mask=block_mask,
                    scale=scaling,
                    enable_gqa=query.shape[1] != key.shape[1],
                    kernel_options=kernel_options,
                )
                for q, k, v, block_mask in rows
            ]
        )
    return out[:, :, :q_len].transpose(1, 2).contiguous()


class _ExactFlexFwdFlashBwd(torch.autograd.Function):
    """Bit-exact compiled FlexAttention forward (returning natural-log LSE) paired with FlashAttention-3 backward
    on Hopper for pure unpadded sliding-window causal calls."""

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        block_masks: list[BlockMask],
        scale: float,
        sliding_window: int | None,
        flash_impl: str,
        flash_bwd_fn: Callable,
    ) -> torch.Tensor:
        q_len = query.shape[-2]
        rows = zip(_padded_rows(query), _padded_rows(key), _padded_rows(value), block_masks, strict=True)
        outs, lses = [], []
        enable_gqa = query.shape[1] != key.shape[1]
        with torch.no_grad(), torch.autocast(query.device.type, enabled=False):
            for q_row, k_row, v_row, block_mask in rows:
                o_row, lse_row = _compiled_flex(
                    q_row,
                    k_row,
                    v_row,
                    block_mask=block_mask,
                    scale=scale,
                    enable_gqa=enable_gqa,
                    return_lse=True,
                )
                outs.append(o_row[:, :, :q_len])
                lses.append(lse_row[:, :, :q_len])
        out = (outs[0] if len(outs) == 1 else torch.cat(outs)).transpose(1, 2).contiguous()
        if any(ctx.needs_input_grad[:3]):
            lse = (lses[0] if len(lses) == 1 else torch.cat(lses)).float().contiguous()
            ctx.save_for_backward(query, key, value, out, lse)
            ctx.scale = scale
            ctx.sliding_window = sliding_window
            ctx.flash_impl = flash_impl
            ctx.flash_bwd_fn = flash_bwd_fn
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        query, key, value, out, lse = ctx.saved_tensors
        q_bshd = query.transpose(1, 2).contiguous()
        k_bshd = key.transpose(1, 2).contiguous()
        v_bshd = value.transpose(1, 2).contiguous()
        do_bshd = grad_out.contiguous()
        with torch.autocast(query.device.type, enabled=False):
            dq, dk, dv = _run_flash_backward(
                ctx.flash_impl,
                ctx.flash_bwd_fn,
                do_bshd,
                q_bshd,
                k_bshd,
                v_bshd,
                out,
                lse,
                ctx.scale,
                ctx.sliding_window,
            )
        return (
            dq if ctx.needs_input_grad[0] else None,
            dk if ctx.needs_input_grad[1] else None,
            dv if ctx.needs_input_grad[2] else None,
            None,
            None,
            None,
            None,
            None,
        )


class _ExactSDPAFwdFlashBwd(torch.autograd.Function):
    """Bit-exact mem-efficient SDPA forward (using the exact cached additive bias when masked, or causal mask type 1
    when unmasked) paired with FlashAttention-3/2 GQA backward for pure causal narrow-head calls."""

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_bias: torch.Tensor | None,
        scale: float,
        sliding_window: int | None,
        flash_impl: str,
        flash_bwd_fn: Callable,
    ) -> torch.Tensor:
        batch, heads, seq, _ = query.shape
        kv_heads = key.shape[1]
        group = heads // kv_heads
        k_rep = key.repeat_interleave(group, dim=1) if group > 1 else key
        v_rep = value.repeat_interleave(group, dim=1) if group > 1 else value
        records_grad = any(ctx.needs_input_grad[:3])
        bias_expanded = attn_bias.expand(batch, heads, seq, seq) if attn_bias is not None else None
        custom_mask_type = 0 if bias_expanded is not None else _CAUSAL_FROM_TOP_LEFT
        out, lse, *_ = torch.ops.aten._efficient_attention_forward(
            query.transpose(1, 2),
            k_rep.transpose(1, 2),
            v_rep.transpose(1, 2),
            bias_expanded,
            None,
            None,
            None,
            None,
            0.0,
            custom_mask_type,
            compute_log_sumexp=records_grad,
            scale=scale,
        )
        out = out.contiguous()
        if records_grad:
            ctx.save_for_backward(query, key, value, out, lse[:, :, :seq].float().contiguous())
            ctx.scale = scale
            ctx.sliding_window = sliding_window
            ctx.flash_impl = flash_impl
            ctx.flash_bwd_fn = flash_bwd_fn
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        query, key, value, out, lse = ctx.saved_tensors
        q_bshd = query.transpose(1, 2).contiguous()
        k_bshd = key.transpose(1, 2).contiguous()
        v_bshd = value.transpose(1, 2).contiguous()
        do_bshd = grad_out.contiguous()
        with torch.autocast(query.device.type, enabled=False):
            dq, dk, dv = _run_flash_backward(
                ctx.flash_impl,
                ctx.flash_bwd_fn,
                do_bshd,
                q_bshd,
                k_bshd,
                v_bshd,
                out,
                lse,
                ctx.scale,
                ctx.sliding_window,
            )
        return (
            dq if ctx.needs_input_grad[0] else None,
            dk if ctx.needs_input_grad[1] else None,
            dv if ctx.needs_input_grad[2] else None,
            None,
            None,
            None,
            None,
            None,
        )


class _Fp32ScoreMatmul(torch.autograd.Function):
    """In at least fp32 at 16-bit GEMM speed (upcast inputs would run an fp32 GEMM, ~18x slower at Gemma 4's shapes).
    :func:`bmm_fp32` has no derivative on that path, hence the explicit backward."""

    @staticmethod
    def forward(ctx, query: torch.Tensor, key_t: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(query, key_t)
        return bmm_fp32(query, key_t)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        query, key_t = ctx.saved_tensors
        grad = grad.to(query.dtype)
        grad_query = torch.bmm(grad, key_t.transpose(1, 2)) if ctx.needs_input_grad[0] else None
        grad_key_t = torch.bmm(query.transpose(1, 2), grad) if ctx.needs_input_grad[1] else None
        return grad_query, grad_key_t


def _matmul_global_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    is_causal: bool,
) -> torch.Tensor:
    """Two matmuls and a softmax over fp32 logits, as mem-efficient SDPA keeps them. Each KV group's query heads stack
    on the sequence axis, so no KV copy is made; masked scores take the dtype minimum, so no row softmaxes to NaN."""
    batch, heads, q_len, dim = query.shape
    kv_heads = key.shape[1]
    group = heads // kv_heads
    causal = attention_mask is None and is_causal and q_len > 1
    if causal:
        key, value = key[:, :, :q_len], value[:, :, :q_len]
    kv_len = key.shape[-2]
    q = query.reshape(batch * kv_heads, group * q_len, dim)
    k = key.reshape(batch * kv_heads, kv_len, dim)
    q, k = to_autocast_dtype(q, k)  # bmm's out_dtype form falls through autocast
    scores = _Fp32ScoreMatmul.apply(q, k.transpose(1, 2))
    if scaling != 1.0:
        scores.mul_(scaling)
    scores = scores.view(batch, kv_heads, group, q_len, kv_len)
    if causal:
        allowed = torch.ones(q_len, kv_len, dtype=torch.bool, device=query.device).tril()
    elif attention_mask is not None:
        allowed = (
            attention_mask[:, :, None]
            if attention_mask.shape[1] == 1
            else attention_mask.view(batch, kv_heads, group, q_len, kv_len)
        )
    else:
        allowed = None
    if allowed is not None:
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
    # Rebound, so the fp32 logits are freed before the 16-bit copy of the weights is made.
    scores = torch.softmax(scores, dim=-1)
    out = torch.matmul(scores.to(query.dtype).view(batch, kv_heads, group * q_len, kv_len), value)
    return out.view(batch, heads, q_len, dim).transpose(1, 2).contiguous()


class _VarlenCausalAttention(torch.autograd.Function):
    """The kernel SDPA runs these heads on, causal within each ``cu_seqlens`` document, over their own tiles."""

    @staticmethod
    def forward(ctx, query, key, value, cu_seqlens: torch.Tensor, max_len: int, scale: float) -> torch.Tensor:
        records_grad = any(ctx.needs_input_grad[:3])
        out, logsumexp, seed, offset, *_ = torch.ops.aten._efficient_attention_forward(
            query,
            key,
            value,
            None,
            cu_seqlens,
            cu_seqlens,
            max_len,
            max_len,
            0.0,
            _CAUSAL_FROM_TOP_LEFT,
            compute_log_sumexp=records_grad,
            scale=scale,
        )
        if records_grad:
            ctx.save_for_backward(query, key, value, out, logsumexp, cu_seqlens, seed, offset)
            ctx.max_len, ctx.scale = max_len, scale
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        query, key, value, out, logsumexp, cu_seqlens, seed, offset = ctx.saved_tensors
        grad_query, grad_key, grad_value, _ = torch.ops.aten._efficient_attention_backward(
            grad.contiguous(),
            query,
            key,
            value,
            None,
            out,
            cu_seqlens,
            cu_seqlens,
            ctx.max_len,
            ctx.max_len,
            logsumexp,
            0.0,
            seed,
            offset,
            _CAUSAL_FROM_TOP_LEFT,
            False,
            scale=ctx.scale,
        )
        return grad_query, grad_key, grad_value, None, None, None


def _varlen_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    documents: tuple[torch.Tensor, int],
    scaling: float,
) -> torch.Tensor:
    """The KV heads repeat per query group as SDPA repeats them. Returns ``[B, S, H, D]``."""
    batch, heads, seq, dim = query.shape
    query, key, value = to_autocast_dtype(query, key, value)

    def tokens(tensor: torch.Tensor) -> torch.Tensor:
        tokens_first, group = tensor.transpose(1, 2), heads // tensor.shape[1]
        if group > 1:
            tokens_first = tokens_first.repeat_interleave(group, dim=2)
        return tokens_first.reshape(1, batch * seq, heads, dim)

    with torch.autocast(query.device.type, enabled=False):
        out = _VarlenCausalAttention.apply(tokens(query), tokens(key), tokens(value), *documents, scaling)
    return out.view(batch, seq, heads, dim)


def _flex_widths(head_dim: int, v_head_dim: int) -> bool:
    return min(head_dim, v_head_dim) >= FLEX_MIN_HEAD_DIM and head_dim <= FLASH_MAX_HEAD_DIM


def _flex_runs(call: AttentionCall) -> bool:
    return _flex_widths(call.head_dim, call.v_head_dim) and call.softcap is None


def _flex_call(module: torch.nn.Module) -> AttentionCall | None:
    call = attention_call(module)
    return call if call is not None and _flex_runs(call) else None


def _flex_serves(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    window: int | None,
    scaling: float | None,
) -> bool:
    """Whether FlexAttention takes a masked call: more queries than the window and one tile (a single-tile row gives
    the block mask size-1 dims, which Dynamo specializes on), and the heads, widths and scaling of the call the warm-up
    compiles for the module, so no call compiles mid-run."""
    if not (
        attention_mask is not None
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and _flex_widths(query.shape[-1], value.shape[-1])
        and query.shape[-2] > max(window or 0, _TILE)
    ):
        return False
    call = _flex_call(module)
    expected = None if call is None else (call.heads, call.kv_heads, call.head_dim, call.v_head_dim, call.scaling)
    made = (query.shape[1], key.shape[1], query.shape[-1], value.shape[-1], scaling)
    if made == expected:
        return True
    warn_once(
        logger,
        _warned_unwarmed_calls,
        (type(module).__name__, made),
        "%s: a %s call (query / KV heads, query / value widths, scaling) %s is not the call the FlexAttention "
        "warm-up compiles for its module, %s, so it runs SDPA",
        SDPA_FLEX_SLIDING,
        type(module).__name__,
        made,
        expected,
    )
    return False


def _varlen_serves(query: torch.Tensor, key: torch.Tensor, attention_mask: torch.Tensor | None) -> bool:
    return (
        attention_mask is not None
        and query.shape[-2] == key.shape[-2]
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and query.shape[-1] > FLASH_MAX_HEAD_DIM
    )


def _flash_bwd_eligible_shapes(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> bool:
    return (
        query.shape[-2] == key.shape[-2] > 1
        and query.shape[-1] == value.shape[-1]
        and FLEX_MIN_HEAD_DIM <= query.shape[-1] <= FLASH_MAX_HEAD_DIM
        and query.shape[-1] % _FLASH_HEAD_DIM_ALIGN == 0
    )


def _flash_bwd_device_ok(tensor: torch.Tensor) -> bool:
    """Real CUDA storage check: CPU test stubs (``CudaLike``) set ``is_cuda = True`` while ``device.type == 'cpu'``."""
    return tensor.device.type == "cuda"


def _flash_bwd_supports_call(impl: str, head_dim: int) -> bool:
    """Upstream FA3 Hopper backward rejects ``deterministic=True`` above ``head_dim=128`` (e.g. Gemma 4 ``256``)."""
    return not (
        impl == "fa3"
        and head_dim > _FA3_MAX_DETERMINISTIC_HEAD_DIM
        and (flash_attention_deterministic() or torch.are_deterministic_algorithms_enabled())
    )


def _sdpa_flash_bwd_serves(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    sliding_window: int | None,
    impl: str,
) -> bool:
    """Whether a causal narrow-head training call qualifies for exact SDPA forward + FlashAttention backward:
    supported shape/alignment, deterministic compatibility, enough micro-batch tokens (``B * S``) to amortize
    layout transposes and average cross-backend backward rounding, and an exact pure-causal / sliding mask."""
    if not (
        _flash_bwd_eligible_shapes(query, key, value)
        and _flash_bwd_supports_call(impl, query.shape[-1])
        and query.shape[0] * query.shape[-2] >= _EXACT_SDPA_FLASH_BWD_MIN_TOKENS
    ):
        return False
    if attention_mask is None:
        return sliding_window is None or query.shape[-2] <= sliding_window
    return (
        attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and query.shape[-2] % _SDPA_BIAS_ALIGN == 0
        and _is_pure_sliding_causal_mask(attention_mask, sliding_window)
    )


def flex_sliding_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    is_causal: bool | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """Bit-exact forward with fast backward: wide-head global layers on exact matmul/SDPA forward + O(S)-memory tiled
    backward (or per-document varlen SDPA for packed rows), masked causal sliding layers on compiled FlexAttention
    (with FA3 backward on Hopper for pure sliding windows), short/unmasked causal narrow-head layers on exact SDPA
    forward + FA3/FA2 backward, and the rest on ``sdpa``."""
    boolean_mask = attention_mask is None or attention_mask.dtype == torch.bool
    eligible = (
        query.is_cuda
        and not dropout
        and not kwargs.get("output_attentions", False)
        and boolean_mask
        and getattr(module, "is_causal", False)
        and all(kwargs.get(name) is None for name in _SDPA_ONLY_KWARGS)
    )
    causal = module.is_causal if is_causal is None else is_causal
    scale = query.shape[-1] ** -0.5 if scaling is None else scaling
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value))

    mem_efficient_only = (
        eligible
        and sliding_window is None
        and query.shape[-1] == value.shape[-1]
        # SDPA would run this head on its mem-efficient kernel alone.
        and (query.shape[-1] > FLASH_MAX_HEAD_DIM or not torch.backends.cuda.flash_sdp_enabled())
    )
    if mem_efficient_only:
        within_budget = query.shape[:-1].numel() * key.shape[-2] * _SAVED_BYTES_PER_SCORE <= MATMUL_GLOBAL_BUDGET_BYTES
        unmasked_causal_square = attention_mask is None and causal and query.shape[-2] == key.shape[-2]
        if within_budget:
            if unmasked_causal_square and records_grad and query.shape[-2] >= _EXACT_MATMUL_TILED_MIN_SEQ:
                q_cast, k_cast, v_cast = to_autocast_dtype(query, key, value)
                if q_cast.dtype in _FLASH_DTYPES and q_cast.dtype == k_cast.dtype == v_cast.dtype:
                    return exact_matmul_fwd_tiled_bwd_attention(q_cast, k_cast, v_cast, scale), None
            return _matmul_global_attention(query, key, value, attention_mask, scale, causal), None
        if unmasked_causal_square and records_grad and query.shape[-2] >= _EXACT_SDPA_TILED_MIN_SEQ:
            q_cast, k_cast, v_cast = to_autocast_dtype(query, key, value)
            if q_cast.dtype in _FLASH_DTYPES and q_cast.dtype == k_cast.dtype == v_cast.dtype:
                return exact_sdpa_fwd_tiled_bwd_attention(q_cast, k_cast, v_cast, scale), None

    if eligible and _flex_serves(module, query, key, value, attention_mask, sliding_window, scaling):
        block_masks = row_block_masks(attention_mask)
        if block_masks is not None:
            resolved_bwd = (
                _flash_backward_kernel()
                if (_flash_bwd_device_ok(query) and records_grad and causal and is_hopper_gpu())
                else None
            )
            if (
                resolved_bwd is not None
                and resolved_bwd[0] == "fa3"
                and _flash_bwd_eligible_shapes(query, key, value)
                and _flash_bwd_supports_call(resolved_bwd[0], query.shape[-1])
                and _is_pure_sliding_causal_mask(attention_mask, sliding_window)
            ):
                q_cast, k_cast, v_cast = to_autocast_dtype(query, key, value)
                if q_cast.dtype in _FLASH_DTYPES and q_cast.dtype == k_cast.dtype == v_cast.dtype:
                    out = _ExactFlexFwdFlashBwd.apply(
                        q_cast, k_cast, v_cast, block_masks, scale, sliding_window, *resolved_bwd
                    )
                    return out, None
            return _block_sparse_attention(query, key, value, block_masks, scaling), None

    if eligible and records_grad and causal and _flash_bwd_device_ok(query):
        resolved_bwd = _flash_backward_kernel()
        if resolved_bwd is not None and _sdpa_flash_bwd_serves(
            query, key, value, attention_mask, sliding_window, resolved_bwd[0]
        ):
            q_cast, k_cast, v_cast = to_autocast_dtype(query, key, value)
            if q_cast.dtype in _FLASH_DTYPES and q_cast.dtype == k_cast.dtype == v_cast.dtype:
                attn_bias = _cached_attn_bias(attention_mask, q_cast.dtype) if attention_mask is not None else None
                out = _ExactSDPAFwdFlashBwd.apply(
                    q_cast, k_cast, v_cast, attn_bias, scale, sliding_window, *resolved_bwd
                )
                return out, None

    if mem_efficient_only and _varlen_serves(query, key, attention_mask):
        documents = causal_documents(attention_mask)
        if documents is not None:
            return _varlen_causal_attention(query, key, value, documents, scale), None

    return ALL_ATTENTION_FUNCTIONS["sdpa"](
        module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs
    )


def register_flex_sliding_attention() -> str:
    if SDPA_FLEX_SLIDING not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(SDPA_FLEX_SLIDING, flex_sliding_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(SDPA_FLEX_SLIDING, sdpa_mask)
        logger.info(
            f"Registered attention '{SDPA_FLEX_SLIDING}': masked causal layers on compiled block-sparse FlexAttention "
            "(with FA3 backward on Hopper for pure sliding windows), short causal narrow-head layers on exact SDPA "
            "forward + FA3/FA2 backward, wide-head global layers on exact matmul/SDPA forward + O(S)-memory tiled "
            "backward (or per-document mem-efficient attention on packed rows), the rest on SDPA."
        )
    return SDPA_FLEX_SLIDING


def flex_sliding_enabled() -> bool:
    return env_flag("HALO_FLEX_SLIDING", True)


def resolve_flex_sliding_attn_implementation(model_config, attn_implementation: str) -> str:
    """Taken where the run resolved to ``sdpa`` on CUDA for a model with sliding-window layers or a head wider than
    flash runs. Plain SDPA stays for a model whose every call carries what these kernels are not given (GptOss's sinks,
    Gemma 2's softcap), a class transformers does not declare backend-compatible (Inkling, whose calls carry a dense
    relative bias) and remote code, whose attention need not dispatch through the registry."""
    if (
        attn_implementation != "sdpa"
        or not torch.cuda.is_available()
        or not flex_sliding_enabled()
        or uses_gpt_oss_sinks(model_config)
        or has_attention_logit_softcap(model_config)
    ):
        return attn_implementation
    model_class = declared_model_class(model_config)
    if (
        model_class is None
        or not model_class.is_backend_compatible()
        or not (has_sliding_window_layers(model_config) or has_head_dim_beyond_flash(model_config))
    ):
        return attn_implementation
    return register_flex_sliding_attention()


def flex_attention_calls(model: torch.nn.Module) -> set[AttentionCall]:
    """The call arguments the compiled kernel's guards key on."""
    return {call for call in attention_calls(model) if _flex_runs(call)}


def warm_flex_sliding_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the training and forward-only graphs of each masked call, so no rank compiles one mid-run, and record
    the deterministic mode they compiled under. Rank-local; the caller fences it."""
    global _warmed_deterministic
    if effective_attn_implementation(model.config) != SDPA_FLEX_SLIDING:
        return
    calls = flex_attention_calls(model)
    if not calls:  # no graph for a later mode to miss
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    resolved_bwd = _flash_backward_kernel() if (device.type == "cuda" and is_hopper_gpu()) else None
    warm_lse_fwd = resolved_bwd is not None and resolved_bwd[0] == "fa3"
    for call in sorted(calls, key=str):
        span = max(call.window or 0, _TILE)
        seq = 2 * span + 3  # past the window and a tile, off the tile edge (the padded path)
        positions = torch.arange(seq, device=device)
        document = positions >= span  # two documents
        mask = (positions[None] <= positions[:, None]) & (document[None] == document[:, None])
        if call.window:
            mask &= positions[:, None] - positions[None] < call.window
        block_masks = row_block_masks(mask[None, None])
        q_shape, k_shape = (1, call.heads, seq, call.head_dim), (1, call.kv_heads, seq, call.head_dim)
        v_shape = (1, call.kv_heads, seq, call.v_head_dim)
        for records_grad in (True, False):
            q = torch.zeros(q_shape, device=device, dtype=dtype, requires_grad=records_grad)
            k = torch.zeros(k_shape, device=device, dtype=dtype, requires_grad=records_grad)
            v = torch.zeros(v_shape, device=device, dtype=dtype, requires_grad=records_grad)
            out = _block_sparse_attention(q, k, v, block_masks, call.scaling)
            if records_grad:
                out.sum().backward()
        if (
            warm_lse_fwd
            and _flash_bwd_supports_call(resolved_bwd[0], call.head_dim)
            and call.head_dim == call.v_head_dim
            and call.head_dim % _FLASH_HEAD_DIM_ALIGN == 0
        ):
            q = torch.zeros(q_shape, device=device, dtype=dtype)
            k = torch.zeros(k_shape, device=device, dtype=dtype)
            v = torch.zeros(v_shape, device=device, dtype=dtype)
            scale = call.head_dim**-0.5 if call.scaling is None else call.scaling
            with torch.no_grad(), torch.autocast(device.type, enabled=False):
                for q_row, k_row, v_row, bm in zip(
                    _padded_rows(q), _padded_rows(k), _padded_rows(v), block_masks, strict=True
                ):
                    _compiled_flex(
                        q_row,
                        k_row,
                        v_row,
                        block_mask=bm,
                        scale=scale,
                        enable_gqa=call.heads != call.kv_heads,
                        return_lse=True,
                    )
    _warmed_deterministic = torch.are_deterministic_algorithms_enabled()
    logger.info(
        f"Compiled the {SDPA_FLEX_SLIDING} FlexAttention kernels of {len(calls)} call(s) (training and forward-only)"
    )


def reject_full_determinism_after_warmup(full_determinism: bool) -> None:
    """Call before ``Trainer.__init__`` turns it on. Dynamo guards on the mode, so each rank would recompile at its own
    first long masked call while its peers wait in the next collective."""
    if full_determinism and _warmed_deterministic is False:
        raise ValueError(
            f"full_determinism: true cannot run with the {SDPA_FLEX_SLIDING} attention this model was built with: "
            "its FlexAttention graphs were compiled at load without deterministic mode, which full_determinism "
            "turns on afterwards, so each rank would recompile them at its own first long masked call while its "
            "peers wait in the next collective (a DeepEP dispatch times out). Set HALO_FLEX_SLIDING=0 to build "
            "the model on plain SDPA, or drop full_determinism."
        )
