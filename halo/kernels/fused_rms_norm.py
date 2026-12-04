"""Exact-forward Gemma-mode RMSNorm with a single-pass persistent multi-row Triton backward.

Forward delegates directly to ``torch.nn.functional.rms_norm`` so outputs match bit-for-bit; backward fuses ``dX``
and partial ``dW`` accumulation into one HBM read pass over ``(X, dY)`` instead of PyTorch's two-pass
``layer_norm_grad_input`` + ``GammaBetaBackwardCUDAKernel``."""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
# Gate the Python/Triton backward to large planes (>= 8192 rows and >= 8M elements) so small/medium
# hidden norms stay on zero-overhead C++ F.rms_norm backward while high-row head norms (q_norm/k_norm
# at >= 2k tokens) and long-context hidden norms (>= 8k tokens) avoid PyTorch's slow 2-pass GammaBetaBackward.
_MIN_ROWS_FOR_FUSED_BWD = 8192
_MIN_ELEMENTS_FOR_FUSED_BWD = 8 * 1024 * 1024
_MAX_DIM_FOR_FUSED_BWD = 4096


@functools.lru_cache(maxsize=16)
def _device_sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


def _backward_tile_config(n_rows: int, dim: int, device_index: int) -> tuple[int, int, int, int]:
    """``(block_m, block_d, num_warps, num_ctas)`` tuned for both narrow head norms (256/512) and wide hidden norms."""
    block_d = triton.next_power_of_2(dim)
    if block_d <= 512:
        block_m, num_warps = 16, 4
    elif block_d <= 2048:
        block_m, num_warps = 8, 8
    else:
        block_m, num_warps = 4, 8
    sm_count = _device_sm_count(device_index)
    num_ctas = min(triton.cdiv(n_rows, block_m), sm_count * 2)
    return block_m, block_d, num_warps, max(1, num_ctas)


@triton.jit(do_not_specialize=["n_rows"])
def _gemma_rms_norm_bwd_kernel(
    x_ptr,
    dy_ptr,
    w_ptr,
    dx_ptr,
    partial_dw_ptr,
    n_rows,
    eps,
    D: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Single-pass persistent multi-row RMSNorm backward: computes ``dX`` and per-CTA fp32 ``dW`` partial sums."""
    pid = tl.program_id(0)
    num_ctas = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_D)[None, :]
    col_mask = cols < D
    w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    if COMPUTE_DW:
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    row_start = pid * BLOCK_M
    stride_ctas = num_ctas * BLOCK_M
    while row_start < n_rows:
        rows = row_start + tl.arange(0, BLOCK_M)[:, None]
        row_mask = rows < n_rows
        mask = row_mask & col_mask
        offs = rows.to(tl.int64) * D + cols

        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=1)[:, None] / D
        rstd = tl.math.rsqrt(mean_sq + eps)
        x_hat = x * rstd

        if COMPUTE_DW:
            dw_acc += tl.sum(dy * x_hat, axis=0)
        if COMPUTE_DX:
            m = dy * w
            dot = tl.sum(m * x_hat, axis=1)[:, None] / D
            dx = rstd * (m - x_hat * dot)
            tl.store(dx_ptr + offs, dx, mask=mask)
        row_start += stride_ctas

    if COMPUTE_DW:
        c1d = tl.arange(0, BLOCK_D)
        tl.store(partial_dw_ptr + pid * D + c1d, dw_acc, mask=c1d < D)


class _GemmaRMSNormFastBwd(torch.autograd.Function):
    """Bit-exact ``F.rms_norm`` forward with single-pass Triton backward for weighted Gemma-mode norms."""

    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        dim = hidden_states.shape[-1]
        out = F.rms_norm(hidden_states, (dim,), weight, eps)
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(hidden_states, weight)
            ctx.eps = float(eps)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight = ctx.saved_tensors
        needs_dx, needs_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        dim = x.shape[-1]
        n_rows = x.numel() // dim

        x_2d = x.reshape(n_rows, dim).contiguous()
        dy_2d = grad_out.reshape(n_rows, dim).contiguous()
        w_1d = weight.contiguous()

        device_index = x.device.index if x.device.index is not None else torch.cuda.current_device()
        block_m, block_d, num_warps, num_ctas = _backward_tile_config(n_rows, dim, device_index)
        dx_2d = torch.empty_like(x_2d) if needs_dx else x_2d
        partial_dw = torch.empty((num_ctas, dim), device=x.device, dtype=torch.float32) if needs_dw else w_1d

        _gemma_rms_norm_bwd_kernel[(num_ctas,)](
            x_2d,
            dy_2d,
            w_1d,
            dx_2d,
            partial_dw,
            n_rows,
            ctx.eps,
            D=dim,
            COMPUTE_DX=needs_dx,
            COMPUTE_DW=needs_dw,
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )

        dx = dx_2d.view(x.shape) if needs_dx else None
        dw = partial_dw.sum(dim=0).to(weight.dtype) if needs_dw else None
        return dx, dw, None


def gemma_rms_norm(hidden_states: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """Gemma-mode RMSNorm: exact ``F.rms_norm`` forward with single-pass Triton backward on weighted CUDA training."""
    dim = hidden_states.shape[-1]
    if weight is not None and weight.dtype != hidden_states.dtype:
        return F.rms_norm(hidden_states.float(), (dim,), weight.float(), eps).type_as(hidden_states)
    if (
        hidden_states.is_cuda
        and torch.is_grad_enabled()
        and weight is not None
        and weight.requires_grad
        and hidden_states.dtype in _SUPPORTED_DTYPES
        and 0 < dim <= _MAX_DIM_FOR_FUSED_BWD
        and hidden_states.numel() >= _MIN_ELEMENTS_FOR_FUSED_BWD
        and hidden_states.numel() // dim >= _MIN_ROWS_FOR_FUSED_BWD
    ):
        return _GemmaRMSNormFastBwd.apply(hidden_states, weight, eps)
    return F.rms_norm(hidden_states, (dim,), weight, eps)
