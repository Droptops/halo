"""Exact-forward / exact-backward Triton kernels for Inkling 2 and Inkling-2-Mini training.

Fuses the primary memory-bandwidth and kernel-launch bottlenecks of ``Inkling2LoopForConditionalGeneration``
without altering the mathematical forward pass, loss, or gradients:
  - ``inkling2_softcapped_swiglu``: single-pass ``cap_g*tanh(g/cap_g) * sigmoid(g) * cap_u*tanh(u/cap_u)``.
  - ``inkling2_rms_norm`` / ``inkling2_unweighted_rms_norm``: single-pass weighted & unweighted RMSNorms (179 modules).
  - ``inkling2_attn_residual``: single-pass ``cat + unweighted RMSNorm + Q@K^T*rsqrt(H) + softmax + W@V`` for both
    ``BlockAttentionResidual`` and ``MessageAttentionResidual`` (eliminating ``cat``, fp32 ``sgemm``, and ``bmm``).
  - ``inkling2_dual_norm_cat`` / ``inkling2_message_mix``: fused ``MessageGate`` pre-norm-concat and gated mix.
  - ``inkling2_chunked_head_ce``: ``-100``-filtered chunked Triton softcapped vocab-cut cross-entropy (unlocks 32k
    and 64k-token micro-batches on 200k vocabulary).
"""

from __future__ import annotations

import functools
import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh as tl_tanh

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

_LOWP_DTYPES = (torch.bfloat16, torch.float16)
_ALL_CUDA_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_NORM_DIM = 8192


@functools.lru_cache(maxsize=16)
def _device_sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


# ---------------------------------------------------------------------------
# 1. Fused Inkling2SoftcappedSwiGLU: cap_g*tanh(g/cap_g)*sigmoid(g)*cap_u*tanh(u/cap_u)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_elems", "gate_cap", "up_cap"])
def _softcapped_swiglu_fwd_kernel(
    g_ptr,
    u_ptr,
    y_ptr,
    n_elems,
    gate_cap,
    up_cap,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    inv_g = 1.0 / gate_cap
    inv_u = 1.0 / up_cap
    a = tl_tanh(g * inv_g) * gate_cap
    s = tl.sigmoid(g)
    b = tl_tanh(u * inv_u) * up_cap
    tl.store(y_ptr + offs, a * s * b, mask=mask)


@triton.jit(do_not_specialize=["n_elems", "gate_cap", "up_cap"])
def _softcapped_swiglu_bwd_kernel(
    g_ptr,
    u_ptr,
    dy_ptr,
    dg_ptr,
    du_ptr,
    n_elems,
    gate_cap,
    up_cap,
    COMPUTE_DG: tl.constexpr,
    COMPUTE_DU: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    inv_g = 1.0 / gate_cap
    inv_u = 1.0 / up_cap
    tg = tl_tanh(g * inv_g)
    tu = tl_tanh(u * inv_u)
    a = tg * gate_cap
    s = tl.sigmoid(g)
    b = tu * up_cap
    if COMPUTE_DG:
        da_dg = 1.0 - tg * tg
        dg = dy * b * (da_dg * s + a * s * (1.0 - s))
        tl.store(dg_ptr + offs, dg, mask=mask)
    if COMPUTE_DU:
        du = dy * (a * s) * (1.0 - tu * tu)
        tl.store(du_ptr + offs, du, mask=mask)


class _Inkling2SoftcappedSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
        g = gate.contiguous()
        u = up.contiguous()
        y = torch.empty_like(g)
        n = g.numel()
        block = 1024
        _softcapped_swiglu_fwd_kernel[(triton.cdiv(n, block),)](
            g, u, y, n, float(gate_cap), float(up_cap), BLOCK=block, num_warps=4
        )
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(g, u)
            ctx.gate_cap = float(gate_cap)
            ctx.up_cap = float(up_cap)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        g, u = ctx.saved_tensors
        dy = grad_out.contiguous()
        needs_dg, needs_du = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        dg = torch.empty_like(g) if needs_dg else g
        du = torch.empty_like(u) if needs_du else u
        n = g.numel()
        block = 1024
        _softcapped_swiglu_bwd_kernel[(triton.cdiv(n, block),)](
            g,
            u,
            dy,
            dg,
            du,
            n,
            ctx.gate_cap,
            ctx.up_cap,
            COMPUTE_DG=needs_dg,
            COMPUTE_DU=needs_du,
            BLOCK=block,
            num_warps=4,
        )
        return (dg if needs_dg else None), (du if needs_du else None), None, None


def inkling2_softcapped_swiglu(gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    if (
        gate.is_cuda
        and gate.device.type == "cuda"
        and up.is_cuda
        and gate.shape == up.shape
        and gate.dtype == up.dtype
        and gate.dtype in _ALL_CUDA_DTYPES
        and gate.numel() > 0
        and gate_cap > 0.0
        and up_cap > 0.0
    ):
        return _Inkling2SoftcappedSwiGLUFn.apply(gate, up, gate_cap, up_cap)
    dtype = gate.dtype
    gf, uf = gate.float(), up.float()
    return (torch.tanh(gf / gate_cap) * gate_cap * torch.sigmoid(gf) * torch.tanh(uf / up_cap) * up_cap).to(dtype)


# ---------------------------------------------------------------------------
# 2. Single-pass Inkling2 RMSNorm (weighted & unweighted)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows", "eps"])
def _inkling2_rms_norm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    eps,
    D: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    offs = row * D + cols
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / D
    rstd = tl.math.rsqrt(mean_sq + eps)
    tl.store(rstd_ptr + row, rstd)
    y = x * rstd
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = y * w
    tl.store(y_ptr + offs, y, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _inkling2_rms_norm_bwd_kernel(
    x_ptr,
    dy_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    partial_dw_ptr,
    n_rows,
    D: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_ctas = tl.num_programs(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if COMPUTE_DW:
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    row = pid
    while row < n_rows:
        offs = row * D + cols
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        x_hat = x * rstd
        if COMPUTE_DW:
            dw_acc += dy * x_hat
        if COMPUTE_DX:
            m = dy * w if HAS_WEIGHT else dy
            dot = tl.sum(m * x_hat, axis=0) / D
            dx = rstd * (m - x_hat * dot)
            tl.store(dx_ptr + offs, dx, mask=mask)
        row += num_ctas

    if COMPUTE_DW:
        tl.store(partial_dw_ptr + pid * D + cols, dw_acc, mask=mask)


class _Inkling2RMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
        dim = x.shape[-1]
        n_rows = x.numel() // dim
        x_2d = x.reshape(n_rows, dim).contiguous()
        has_w = weight is not None
        w_1d = weight.contiguous() if has_w else x_2d
        y_2d = torch.empty_like(x_2d)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(dim)
        num_warps = 4 if block_d <= 1024 else 8
        _inkling2_rms_norm_fwd_kernel[(n_rows,)](
            x_2d, w_1d, y_2d, rstd, n_rows, float(eps), D=dim, HAS_WEIGHT=has_w, BLOCK_D=block_d, num_warps=num_warps
        )
        if ctx.needs_input_grad[0] or (has_w and ctx.needs_input_grad[1]):
            ctx.save_for_backward(x_2d, weight if has_w else None, rstd)
            ctx.x_shape = x.shape
            ctx.has_w = has_w
        return y_2d.view(x.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, weight, rstd = ctx.saved_tensors
        has_w = ctx.has_w
        needs_dx = ctx.needs_input_grad[0]
        needs_dw = has_w and ctx.needs_input_grad[1]
        n_rows, dim = x_2d.shape
        dy_2d = grad_out.reshape(n_rows, dim).contiguous()
        w_1d = weight.contiguous() if has_w else x_2d
        block_d = triton.next_power_of_2(dim)
        num_warps = 4 if block_d <= 1024 else 8
        dx_2d = torch.empty_like(x_2d) if needs_dx else x_2d
        if needs_dw:
            dev_idx = x_2d.device.index if x_2d.device.index is not None else torch.cuda.current_device()
            num_ctas = max(1, min(n_rows, _device_sm_count(dev_idx) * 2))
            partial_dw = torch.empty((num_ctas, dim), device=x_2d.device, dtype=torch.float32)
        else:
            num_ctas = n_rows
            partial_dw = w_1d
        _inkling2_rms_norm_bwd_kernel[(num_ctas,)](
            x_2d,
            dy_2d,
            w_1d,
            rstd,
            dx_2d,
            partial_dw,
            n_rows,
            D=dim,
            HAS_WEIGHT=has_w,
            COMPUTE_DX=needs_dx,
            COMPUTE_DW=needs_dw,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        dx = dx_2d.view(ctx.x_shape) if needs_dx else None
        dw = partial_dw.sum(dim=0).to(weight.dtype) if needs_dw else None
        return dx, dw, None


def inkling2_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dim = x.shape[-1]
    if x.is_cuda and x.device.type == "cuda" and x.dtype in _ALL_CUDA_DTYPES and 0 < dim <= _MAX_NORM_DIM and x.numel() > 0:
        return _Inkling2RMSNormFn.apply(x, weight, eps)
    xf = x.float()
    return (weight.float() * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps))).to(x.dtype)


def inkling2_unweighted_rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    dim = x.shape[-1]
    if x.is_cuda and x.device.type == "cuda" and x.dtype in _ALL_CUDA_DTYPES and 0 < dim <= _MAX_NORM_DIM and x.numel() > 0:
        return _Inkling2RMSNormFn.apply(x, None, eps)
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


# ---------------------------------------------------------------------------
# 3. Single-pass Fused BlockAttentionResidual & MessageAttentionResidual
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows", "n_prev", "eps", "inv_sqrt_d"])
def _attn_residual_fwd_kernel(
    blocks_ptr,     # [n_rows, n_prev, D]
    partial_ptr,    # [n_rows, D]
    queries_ptr,    # [Q, D] fp32
    out_ptr,        # [n_rows, Q, D] fp32
    rstd_ptr,       # [n_rows, K] fp32   where K = n_prev + 1
    weights_ptr,    # [n_rows, Q, K] fp32
    n_rows,
    n_prev,
    eps,
    inv_sqrt_d,
    Q: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    MAX_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    k_total = n_prev + 1

    # Load all Q query vectors into registers (Q <= 4).
    q0 = tl.load(queries_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if Q >= 2:
        q1 = tl.load(queries_ptr + D + cols, mask=mask, other=0.0).to(tl.float32)
    if Q >= 3:
        q2 = tl.load(queries_ptr + 2 * D + cols, mask=mask, other=0.0).to(tl.float32)
    if Q >= 4:
        q3 = tl.load(queries_ptr + 3 * D + cols, mask=mask, other=0.0).to(tl.float32)

    # Pass 1: compute rstd[k] and raw scores[q, k] -> store temporarily in weights_ptr[row, q, k]
    m0 = -float("inf")
    m1 = -float("inf")
    m2 = -float("inf")
    m3 = -float("inf")
    for k in range(0, MAX_K):
        if k < k_total:
            if k < n_prev:
                v = tl.load(blocks_ptr + (row * n_prev + k) * D + cols, mask=mask, other=0.0).to(tl.float32)
            else:
                v = tl.load(partial_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.math.rsqrt(tl.sum(v * v, axis=0) / D + eps)
            tl.store(rstd_ptr + row * k_total + k, rstd)
            xh = v * rstd
            s0 = tl.sum(xh * q0, axis=0) * inv_sqrt_d
            tl.store(weights_ptr + (row * Q + 0) * k_total + k, s0)
            m0 = tl.maximum(m0, s0)
            if Q >= 2:
                s1 = tl.sum(xh * q1, axis=0) * inv_sqrt_d
                tl.store(weights_ptr + (row * Q + 1) * k_total + k, s1)
                m1 = tl.maximum(m1, s1)
            if Q >= 3:
                s2 = tl.sum(xh * q2, axis=0) * inv_sqrt_d
                tl.store(weights_ptr + (row * Q + 2) * k_total + k, s2)
                m2 = tl.maximum(m2, s2)
            if Q >= 4:
                s3 = tl.sum(xh * q3, axis=0) * inv_sqrt_d
                tl.store(weights_ptr + (row * Q + 3) * k_total + k, s3)
                m3 = tl.maximum(m3, s3)

    # Softmax denominators over K (tiny <= 16)
    d0 = 0.0
    d1 = 0.0
    d2 = 0.0
    d3 = 0.0
    for k in range(0, MAX_K):
        if k < k_total:
            e0 = tl.exp(tl.load(weights_ptr + (row * Q + 0) * k_total + k) - m0)
            tl.store(weights_ptr + (row * Q + 0) * k_total + k, e0)
            d0 += e0
            if Q >= 2:
                e1 = tl.exp(tl.load(weights_ptr + (row * Q + 1) * k_total + k) - m1)
                tl.store(weights_ptr + (row * Q + 1) * k_total + k, e1)
                d1 += e1
            if Q >= 3:
                e2 = tl.exp(tl.load(weights_ptr + (row * Q + 2) * k_total + k) - m2)
                tl.store(weights_ptr + (row * Q + 2) * k_total + k, e2)
                d2 += e2
            if Q >= 4:
                e3 = tl.exp(tl.load(weights_ptr + (row * Q + 3) * k_total + k) - m3)
                tl.store(weights_ptr + (row * Q + 3) * k_total + k, e3)
                d3 += e3

    inv_d0 = 1.0 / d0
    inv_d1 = 1.0 / d1 if Q >= 2 else 0.0
    inv_d2 = 1.0 / d2 if Q >= 3 else 0.0
    inv_d3 = 1.0 / d3 if Q >= 4 else 0.0

    # Pass 2: normalize weights, write weights_ptr, accumulate weighted sums of xh into out[0..Q-1]
    acc0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    if Q >= 2:
        acc1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    if Q >= 3:
        acc2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    if Q >= 4:
        acc3 = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for k in range(0, MAX_K):
        if k < k_total:
            if k < n_prev:
                v = tl.load(blocks_ptr + (row * n_prev + k) * D + cols, mask=mask, other=0.0).to(tl.float32)
            else:
                v = tl.load(partial_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row * k_total + k)
            xh = v * rstd
            w0 = tl.load(weights_ptr + (row * Q + 0) * k_total + k) * inv_d0
            tl.store(weights_ptr + (row * Q + 0) * k_total + k, w0)
            acc0 += w0 * xh
            if Q >= 2:
                w1 = tl.load(weights_ptr + (row * Q + 1) * k_total + k) * inv_d1
                tl.store(weights_ptr + (row * Q + 1) * k_total + k, w1)
                acc1 += w1 * xh
            if Q >= 3:
                w2 = tl.load(weights_ptr + (row * Q + 2) * k_total + k) * inv_d2
                tl.store(weights_ptr + (row * Q + 2) * k_total + k, w2)
                acc2 += w2 * xh
            if Q >= 4:
                w3 = tl.load(weights_ptr + (row * Q + 3) * k_total + k) * inv_d3
                tl.store(weights_ptr + (row * Q + 3) * k_total + k, w3)
                acc3 += w3 * xh

    tl.store(out_ptr + (row * Q + 0) * D + cols, acc0, mask=mask)
    if Q >= 2:
        tl.store(out_ptr + (row * Q + 1) * D + cols, acc1, mask=mask)
    if Q >= 3:
        tl.store(out_ptr + (row * Q + 2) * D + cols, acc2, mask=mask)
    if Q >= 4:
        tl.store(out_ptr + (row * Q + 3) * D + cols, acc3, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "n_prev", "inv_sqrt_d"])
def _attn_residual_bwd_kernel(
    blocks_ptr,
    partial_ptr,
    queries_ptr,
    dout_ptr,        # [n_rows, Q, D] fp32
    rstd_ptr,        # [n_rows, K]
    weights_ptr,     # [n_rows, Q, K]
    dblocks_ptr,     # [n_rows, n_prev, D]
    dpartial_ptr,    # [n_rows, D]
    partial_dq_ptr,  # [num_ctas, Q, D] fp32
    dw_scratch_ptr,  # [n_rows, Q, K] fp32 (temp for d_w[q, k])
    n_rows,
    n_prev,
    inv_sqrt_d,
    Q: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    MAX_K: tl.constexpr,
    COMPUTE_DB: tl.constexpr,
    COMPUTE_DP: tl.constexpr,
    COMPUTE_DQ: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_ctas = tl.num_programs(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    k_total = n_prev + 1

    q0 = tl.load(queries_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if Q >= 2:
        q1 = tl.load(queries_ptr + D + cols, mask=mask, other=0.0).to(tl.float32)
    if Q >= 3:
        q2 = tl.load(queries_ptr + 2 * D + cols, mask=mask, other=0.0).to(tl.float32)
    if Q >= 4:
        q3 = tl.load(queries_ptr + 3 * D + cols, mask=mask, other=0.0).to(tl.float32)

    if COMPUTE_DQ:
        dq0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        if Q >= 2:
            dq1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        if Q >= 3:
            dq2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        if Q >= 4:
            dq3 = tl.zeros((BLOCK_D,), dtype=tl.float32)

    row = pid
    while row < n_rows:
        do0 = tl.load(dout_ptr + (row * Q + 0) * D + cols, mask=mask, other=0.0).to(tl.float32)
        if Q >= 2:
            do1 = tl.load(dout_ptr + (row * Q + 1) * D + cols, mask=mask, other=0.0).to(tl.float32)
        if Q >= 3:
            do2 = tl.load(dout_ptr + (row * Q + 2) * D + cols, mask=mask, other=0.0).to(tl.float32)
        if Q >= 4:
            do3 = tl.load(dout_ptr + (row * Q + 3) * D + cols, mask=mask, other=0.0).to(tl.float32)

        # Pass 1: compute d_w[q, k] = dot(do[q], xh[k]) and sum_k w[q, k] * d_w[q, k]
        wd0 = 0.0
        wd1 = 0.0
        wd2 = 0.0
        wd3 = 0.0
        for k in range(0, MAX_K):
            if k < k_total:
                if k < n_prev:
                    v = tl.load(blocks_ptr + (row * n_prev + k) * D + cols, mask=mask, other=0.0).to(tl.float32)
                else:
                    v = tl.load(partial_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
                rstd = tl.load(rstd_ptr + row * k_total + k)
                xh = v * rstd
                dw0_k = tl.sum(do0 * xh, axis=0)
                tl.store(dw_scratch_ptr + (row * Q + 0) * k_total + k, dw0_k)
                wd0 += tl.load(weights_ptr + (row * Q + 0) * k_total + k) * dw0_k
                if Q >= 2:
                    dw1_k = tl.sum(do1 * xh, axis=0)
                    tl.store(dw_scratch_ptr + (row * Q + 1) * k_total + k, dw1_k)
                    wd1 += tl.load(weights_ptr + (row * Q + 1) * k_total + k) * dw1_k
                if Q >= 3:
                    dw2_k = tl.sum(do2 * xh, axis=0)
                    tl.store(dw_scratch_ptr + (row * Q + 2) * k_total + k, dw2_k)
                    wd2 += tl.load(weights_ptr + (row * Q + 2) * k_total + k) * dw2_k
                if Q >= 4:
                    dw3_k = tl.sum(do3 * xh, axis=0)
                    tl.store(dw_scratch_ptr + (row * Q + 3) * k_total + k, dw3_k)
                    wd3 += tl.load(weights_ptr + (row * Q + 3) * k_total + k) * dw3_k

        # Pass 2: compute d_score[q, k], accumulate d_xh[k] and dq[q], apply RMSNorm backward to v[k]
        for k in range(0, MAX_K):
            if k < k_total:
                if k < n_prev:
                    v = tl.load(blocks_ptr + (row * n_prev + k) * D + cols, mask=mask, other=0.0).to(tl.float32)
                else:
                    v = tl.load(partial_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
                rstd = tl.load(rstd_ptr + row * k_total + k)
                xh = v * rstd

                w0 = tl.load(weights_ptr + (row * Q + 0) * k_total + k)
                ds0 = w0 * (tl.load(dw_scratch_ptr + (row * Q + 0) * k_total + k) - wd0) * inv_sqrt_d
                dxh = w0 * do0 + ds0 * q0
                if COMPUTE_DQ:
                    dq0 += ds0 * xh

                if Q >= 2:
                    w1 = tl.load(weights_ptr + (row * Q + 1) * k_total + k)
                    ds1 = w1 * (tl.load(dw_scratch_ptr + (row * Q + 1) * k_total + k) - wd1) * inv_sqrt_d
                    dxh += w1 * do1 + ds1 * q1
                    if COMPUTE_DQ:
                        dq1 += ds1 * xh
                if Q >= 3:
                    w2 = tl.load(weights_ptr + (row * Q + 2) * k_total + k)
                    ds2 = w2 * (tl.load(dw_scratch_ptr + (row * Q + 2) * k_total + k) - wd2) * inv_sqrt_d
                    dxh += w2 * do2 + ds2 * q2
                    if COMPUTE_DQ:
                        dq2 += ds2 * xh
                if Q >= 4:
                    w3 = tl.load(weights_ptr + (row * Q + 3) * k_total + k)
                    ds3 = w3 * (tl.load(dw_scratch_ptr + (row * Q + 3) * k_total + k) - wd3) * inv_sqrt_d
                    dxh += w3 * do3 + ds3 * q3
                    if COMPUTE_DQ:
                        dq3 += ds3 * xh

                if (k < n_prev and COMPUTE_DB) or (k == n_prev and COMPUTE_DP):
                    dot = tl.sum(dxh * xh, axis=0) / D
                    dv = rstd * (dxh - xh * dot)
                    if k < n_prev:
                        tl.store(dblocks_ptr + (row * n_prev + k) * D + cols, dv, mask=mask)
                    else:
                        tl.store(dpartial_ptr + row * D + cols, dv, mask=mask)

        row += num_ctas

    if COMPUTE_DQ:
        tl.store(partial_dq_ptr + (pid * Q + 0) * D + cols, dq0, mask=mask)
        if Q >= 2:
            tl.store(partial_dq_ptr + (pid * Q + 1) * D + cols, dq1, mask=mask)
        if Q >= 3:
            tl.store(partial_dq_ptr + (pid * Q + 2) * D + cols, dq2, mask=mask)
        if Q >= 4:
            tl.store(partial_dq_ptr + (pid * Q + 3) * D + cols, dq3, mask=mask)


class _Inkling2AttnResidualFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        queries: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        orig_prefix = partial_block_states.shape[:-1]
        dim = partial_block_states.shape[-1]
        n_rows = partial_block_states.numel() // dim
        n_prev = block_states.shape[-2]
        k_total = n_prev + 1
        q_2d = queries.reshape(-1, dim).float().contiguous()
        q_cnt = q_2d.shape[0]

        blocks_3d = block_states.reshape(n_rows, n_prev, dim).contiguous()
        partial_2d = partial_block_states.reshape(n_rows, dim).contiguous()
        out_3d = torch.empty((n_rows, q_cnt, dim), device=partial_2d.device, dtype=torch.float32)
        rstd = torch.empty((n_rows, k_total), device=partial_2d.device, dtype=torch.float32)
        weights = torch.empty((n_rows, q_cnt, k_total), device=partial_2d.device, dtype=torch.float32)

        block_d = triton.next_power_of_2(dim)
        max_k = 16 if k_total <= 16 else triton.next_power_of_2(k_total)
        inv_sqrt_d = 1.0 / math.sqrt(float(dim))
        num_warps = 4 if block_d <= 2048 else 8

        _attn_residual_fwd_kernel[(n_rows,)](
            blocks_3d,
            partial_2d,
            q_2d,
            out_3d,
            rstd,
            weights,
            n_rows,
            n_prev,
            float(eps),
            inv_sqrt_d,
            Q=q_cnt,
            D=dim,
            BLOCK_D=block_d,
            MAX_K=max_k,
            num_warps=num_warps,
        )
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            ctx.save_for_backward(blocks_3d, partial_2d, q_2d, rstd, weights)
            ctx.blocks_shape = block_states.shape
            ctx.partial_shape = partial_block_states.shape
            ctx.queries_shape = queries.shape
            ctx.queries_dtype = queries.dtype
            ctx.max_k = max_k
            ctx.inv_sqrt_d = inv_sqrt_d
        return out_3d.view(*orig_prefix, q_cnt, dim)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        blocks_3d, partial_2d, q_2d, rstd, weights = ctx.saved_tensors
        needs_db, needs_dp, needs_dq = ctx.needs_input_grad[:3]
        n_rows, n_prev, dim = blocks_3d.shape
        q_cnt = q_2d.shape[0]
        k_total = n_prev + 1

        dout_3d = grad_out.reshape(n_rows, q_cnt, dim).float().contiguous()
        dblocks = torch.empty_like(blocks_3d) if needs_db else blocks_3d
        dpartial = torch.empty_like(partial_2d) if needs_dp else partial_2d
        dw_scratch = torch.empty((n_rows, q_cnt, k_total), device=partial_2d.device, dtype=torch.float32)

        block_d = triton.next_power_of_2(dim)
        num_warps = 4 if block_d <= 2048 else 8
        if needs_dq:
            dev_idx = partial_2d.device.index if partial_2d.device.index is not None else torch.cuda.current_device()
            num_ctas = max(1, min(n_rows, _device_sm_count(dev_idx) * 2))
            partial_dq = torch.empty((num_ctas, q_cnt, dim), device=partial_2d.device, dtype=torch.float32)
        else:
            num_ctas = n_rows
            partial_dq = q_2d

        _attn_residual_bwd_kernel[(num_ctas,)](
            blocks_3d,
            partial_2d,
            q_2d,
            dout_3d,
            rstd,
            weights,
            dblocks,
            dpartial,
            partial_dq,
            dw_scratch,
            n_rows,
            n_prev,
            ctx.inv_sqrt_d,
            Q=q_cnt,
            D=dim,
            BLOCK_D=block_d,
            MAX_K=ctx.max_k,
            COMPUTE_DB=needs_db,
            COMPUTE_DP=needs_dp,
            COMPUTE_DQ=needs_dq,
            num_warps=num_warps,
        )
        db = dblocks.view(ctx.blocks_shape) if needs_db else None
        dp = dpartial.view(ctx.partial_shape) if needs_dp else None
        dq = partial_dq.sum(dim=0).to(ctx.queries_dtype).view(ctx.queries_shape) if needs_dq else None
        return db, dp, dq, None


def inkling2_attn_residual(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Single-pass fused block/message attention residual returning ``[..., Q, H]`` in fp32."""
    dim = partial_block_states.shape[-1]
    q_cnt = queries.numel() // dim if dim > 0 else 0
    k_total = block_states.shape[-2] + 1
    if (
        block_states.is_cuda
        and block_states.device.type == "cuda"
        and partial_block_states.is_cuda
        and queries.is_cuda
        and block_states.dtype in _ALL_CUDA_DTYPES
        and partial_block_states.dtype in _ALL_CUDA_DTYPES
        and 1 <= q_cnt <= 4
        and 1 <= k_total <= 32
        and 0 < dim <= _MAX_NORM_DIM
        and partial_block_states.numel() > 0
    ):
        return _Inkling2AttnResidualFn.apply(block_states, partial_block_states, queries, eps)
    stacked = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    q = queries.float().view(-1, dim)
    weights = (stacked @ q.T * (dim**-0.5)).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


# ---------------------------------------------------------------------------
# 4. Fused Inkling2LoopMessageGate helpers: dual-norm-cat & gated-mix
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows", "eps"])
def _dual_norm_cat_fwd_kernel(
    h_ptr,
    m_ptr,
    out_ptr,
    rh_ptr,
    rm_ptr,
    n_rows,
    eps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    h = tl.load(h_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    rh = tl.math.rsqrt(tl.sum(h * h, axis=0) / D + eps)
    rm = tl.math.rsqrt(tl.sum(m * m, axis=0) / D + eps)
    tl.store(rh_ptr + row, rh)
    tl.store(rm_ptr + row, rm)
    out_base = out_ptr + row * (2 * D)
    tl.store(out_base + cols, h * rh, mask=mask)
    tl.store(out_base + D + cols, m * rm, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _dual_norm_cat_bwd_kernel(
    h_ptr,
    m_ptr,
    dout_ptr,
    rh_ptr,
    rm_ptr,
    dh_ptr,
    dm_ptr,
    n_rows,
    D: tl.constexpr,
    COMPUTE_DH: tl.constexpr,
    COMPUTE_DM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    dout_base = dout_ptr + row * (2 * D)
    if COMPUTE_DH:
        h = tl.load(h_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
        rh = tl.load(rh_ptr + row)
        hh = h * rh
        g1 = tl.load(dout_base + cols, mask=mask, other=0.0).to(tl.float32)
        dot1 = tl.sum(g1 * hh, axis=0) / D
        tl.store(dh_ptr + row * D + cols, rh * (g1 - hh * dot1), mask=mask)
    if COMPUTE_DM:
        m = tl.load(m_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
        rm = tl.load(rm_ptr + row)
        mh = m * rm
        g2 = tl.load(dout_base + D + cols, mask=mask, other=0.0).to(tl.float32)
        dot2 = tl.sum(g2 * mh, axis=0) / D
        tl.store(dm_ptr + row * D + cols, rm * (g2 - mh * dot2), mask=mask)


class _Inkling2DualNormCatFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h: torch.Tensor, m: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        dim = h.shape[-1]
        n_rows = h.numel() // dim
        h_2d = h.reshape(n_rows, dim).contiguous()
        m_2d = m.reshape(n_rows, dim).contiguous()
        out = torch.empty((n_rows, 2 * dim), device=h.device, dtype=out_dtype)
        rh = torch.empty((n_rows,), device=h.device, dtype=torch.float32)
        rm = torch.empty((n_rows,), device=h.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(dim)
        num_warps = 4 if block_d <= 2048 else 8
        _dual_norm_cat_fwd_kernel[(n_rows,)](
            h_2d, m_2d, out, rh, rm, n_rows, float(eps), D=dim, BLOCK_D=block_d, num_warps=num_warps
        )
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(h_2d, m_2d, rh, rm)
            ctx.h_shape = h.shape
            ctx.m_shape = m.shape
        return out.view(*h.shape[:-1], 2 * dim)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h_2d, m_2d, rh, rm = ctx.saved_tensors
        needs_dh, needs_dm = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        n_rows, dim = h_2d.shape
        dout = grad_out.reshape(n_rows, 2 * dim).contiguous()
        dh = torch.empty_like(h_2d) if needs_dh else h_2d
        dm = torch.empty_like(m_2d) if needs_dm else m_2d
        block_d = triton.next_power_of_2(dim)
        num_warps = 4 if block_d <= 2048 else 8
        _dual_norm_cat_bwd_kernel[(n_rows,)](
            h_2d, m_2d, dout, rh, rm, dh, dm, n_rows, D=dim, COMPUTE_DH=needs_dh, COMPUTE_DM=needs_dm, BLOCK_D=block_d, num_warps=num_warps
        )
        return (dh.view(ctx.h_shape) if needs_dh else None), (dm.view(ctx.m_shape) if needs_dm else None), None, None


def inkling2_dual_norm_cat(h: torch.Tensor, m: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    dim = h.shape[-1]
    if (
        h.is_cuda
        and m.is_cuda
        and h.shape == m.shape
        and h.dtype in _ALL_CUDA_DTYPES
        and m.dtype in _ALL_CUDA_DTYPES
        and 0 < dim <= _MAX_NORM_DIM
        and h.numel() > 0
    ):
        return _Inkling2DualNormCatFn.apply(h, m, eps, out_dtype)
    hf, mf = h.float(), m.float()
    hn = hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + eps)
    mn = mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + eps)
    return torch.cat([hn, mn], dim=-1).to(out_dtype)


@triton.jit(do_not_specialize=["n_elems"])
def _message_mix_fwd_kernel(h_ptr, m_ptr, fp_ptr, mp_ptr, y_ptr, n_elems, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    f = tl_tanh(tl.load(fp_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    g = tl_tanh(tl.load(mp_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    tl.store(y_ptr + offs, (1.0 - f) * h + g * m, mask=mask)


@triton.jit(do_not_specialize=["n_elems"])
def _message_mix_bwd_kernel(
    h_ptr,
    m_ptr,
    fp_ptr,
    mp_ptr,
    dy_ptr,
    dh_ptr,
    dm_ptr,
    dfp_ptr,
    dmp_ptr,
    n_elems,
    C_DH: tl.constexpr,
    C_DM: tl.constexpr,
    C_DFP: tl.constexpr,
    C_DMP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    f = tl_tanh(tl.load(fp_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    g = tl_tanh(tl.load(mp_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    if C_DH:
        tl.store(dh_ptr + offs, dy * (1.0 - f), mask=mask)
    if C_DM:
        tl.store(dm_ptr + offs, dy * g, mask=mask)
    if C_DFP:
        h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(dfp_ptr + offs, -dy * h * (1.0 - f * f), mask=mask)
    if C_DMP:
        m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(dmp_ptr + offs, dy * m * (1.0 - g * g), mask=mask)


class _Inkling2MessageMixFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h: torch.Tensor, m: torch.Tensor, f_pre: torch.Tensor, m_pre: torch.Tensor) -> torch.Tensor:
        hc, mc = h.contiguous(), m.contiguous()
        fc, gc = f_pre.contiguous(), m_pre.contiguous()
        y = torch.empty(hc.shape, device=hc.device, dtype=torch.float32)
        n = hc.numel()
        block = 1024
        _message_mix_fwd_kernel[(triton.cdiv(n, block),)](hc, mc, fc, gc, y, n, BLOCK=block, num_warps=4)
        if any(ctx.needs_input_grad[:4]):
            ctx.save_for_backward(hc, mc, fc, gc)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        hc, mc, fc, gc = ctx.saved_tensors
        dy = grad_out.contiguous()
        c_dh, c_dm, c_dfp, c_dmp = ctx.needs_input_grad[:4]
        dh = torch.empty_like(hc) if c_dh else hc
        dm = torch.empty_like(mc) if c_dm else mc
        dfp = torch.empty_like(fc) if c_dfp else fc
        dmp = torch.empty_like(gc) if c_dmp else gc
        n = hc.numel()
        block = 1024
        _message_mix_bwd_kernel[(triton.cdiv(n, block),)](
            hc, mc, fc, gc, dy, dh, dm, dfp, dmp, n, C_DH=c_dh, C_DM=c_dm, C_DFP=c_dfp, C_DMP=c_dmp, BLOCK=block, num_warps=4
        )
        return (dh if c_dh else None), (dm if c_dm else None), (dfp if c_dfp else None), (dmp if c_dmp else None)


def inkling2_message_mix(h: torch.Tensor, m: torch.Tensor, f_pre: torch.Tensor, m_pre: torch.Tensor) -> torch.Tensor:
    if (
        h.is_cuda
        and m.is_cuda
        and f_pre.is_cuda
        and m_pre.is_cuda
        and h.shape == m.shape == f_pre.shape == m_pre.shape
        and h.numel() > 0
    ):
        return _Inkling2MessageMixFn.apply(h, m, f_pre, m_pre)
    return (1.0 - torch.tanh(f_pre.float())) * h.float() + torch.tanh(m_pre.float()) * m.float()


# ---------------------------------------------------------------------------
# 5. Exact -100-filtered Chunked Inkling2HeadTransform Softcapped CE
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows", "vocab_size", "softcap"])
def _inkling2_softcap_ce_row_kernel(
    logits_ptr,
    targets_ptr,
    losses_ptr,
    correct_ptr,
    n_rows,
    vocab_size,
    stride_r,
    softcap,
    HAS_SOFTCAP: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    target = tl.load(targets_ptr + row).to(tl.int64)
    row_ptr = logits_ptr + row * stride_r
    inv_cap = 1.0 / softcap if HAS_SOFTCAP else 1.0

    m_i = -float("inf")
    d_i = 0.0
    target_z = 0.0
    best_val = -float("inf")
    best_idx = tl.cast(-1, tl.int64)

    for v0 in range(0, vocab_size, BLOCK_V):
        cols = v0 + tl.arange(0, BLOCK_V)
        mask = cols < vocab_size
        raw = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        z = tl_tanh(raw * inv_cap) * softcap if HAS_SOFTCAP else raw
        z_masked = tl.where(mask, z, -float("inf"))
        tile_max = tl.max(z_masked, axis=0)
        new_m = tl.maximum(m_i, tile_max)
        d_i = d_i * tl.exp(m_i - new_m) + tl.sum(tl.where(mask, tl.exp(z_masked - new_m), 0.0), axis=0)
        m_i = new_m

        if tile_max > best_val:
            best_val = tile_max
            is_max = mask & (z == tile_max)
            best_idx = tl.min(tl.where(is_max, cols.to(tl.int64), vocab_size), axis=0)

        if target >= v0 and target < v0 + BLOCK_V:
            is_tgt = mask & (cols.to(tl.int64) == target)
            target_z += tl.sum(tl.where(is_tgt, z, 0.0), axis=0)

    lse = m_i + tl.log(d_i)
    tl.store(losses_ptr + row, lse - target_z)
    tl.store(correct_ptr + row, tl.where(best_idx == target, 1, 0).to(tl.int32))

    if COMPUTE_GRAD:
        for v0 in range(0, vocab_size, BLOCK_V):
            cols = v0 + tl.arange(0, BLOCK_V)
            mask = cols < vocab_size
            raw = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_SOFTCAP:
                t = tl_tanh(raw * inv_cap)
                z = t * softcap
                dz = tl.exp(z - lse) - tl.where(cols.to(tl.int64) == target, 1.0, 0.0)
                d_raw = dz * (1.0 - t * t)
            else:
                d_raw = tl.exp(raw - lse) - tl.where(cols.to(tl.int64) == target, 1.0, 0.0)
            tl.store(row_ptr + cols, d_raw, mask=mask)


class _Inkling2ChunkedHeadCEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h_valid: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        y_valid: torch.Tensor,
        softcap: float | None,
        chunk_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m_tokens, hidden_size = h_valid.shape
        vocab_size = weight.shape[0]
        compute_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else h_valid.dtype
        w_c = weight if weight.dtype == compute_dtype else weight.to(compute_dtype)
        b_c = None if bias is None else (bias if bias.dtype == compute_dtype else bias.to(compute_dtype))

        need_dh = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_db = bias is not None and ctx.needs_input_grad[2]
        need_grad = need_dh or need_dw or need_db

        dh_valid = torch.empty((m_tokens, hidden_size), device=h_valid.device, dtype=h_valid.dtype) if need_dh else None
        dw_acc = torch.zeros_like(weight, dtype=torch.float32) if need_dw else None
        db_acc = torch.zeros_like(bias, dtype=torch.float32) if need_db else None

        loss_sum = torch.zeros((), device=h_valid.device, dtype=torch.float32)
        correct_sum = torch.zeros((), device=h_valid.device, dtype=torch.int64)
        has_softcap = softcap is not None and softcap > 0.0
        cap_val = float(softcap) if softcap is not None else 0.0

        for start in range(0, m_tokens, chunk_rows):
            end = min(start + chunk_rows, m_tokens)
            c_rows = end - start
            h_c = h_valid[start:end]
            h_cc = h_c if h_c.dtype == compute_dtype else h_c.to(compute_dtype)
            y_c = y_valid[start:end].contiguous()

            logits_c = F.linear(h_cc, w_c, b_c)
            losses_c = torch.empty((c_rows,), device=h_valid.device, dtype=torch.float32)
            correct_c = torch.empty((c_rows,), device=h_valid.device, dtype=torch.int32)
            _inkling2_softcap_ce_row_kernel[(c_rows,)](
                logits_c,
                y_c,
                losses_c,
                correct_c,
                c_rows,
                vocab_size,
                logits_c.stride(0),
                cap_val,
                HAS_SOFTCAP=has_softcap,
                COMPUTE_GRAD=need_grad,
                BLOCK_V=4096,
                num_warps=8,
            )
            loss_sum = loss_sum + losses_c.sum()
            correct_sum = correct_sum + correct_c.sum(dtype=torch.int64)

            if need_grad:
                if need_dh:
                    dh_c = logits_c @ w_c
                    dh_valid[start:end] = dh_c if dh_c.dtype == h_valid.dtype else dh_c.to(h_valid.dtype)
                if need_dw:
                    dw_acc.add_((logits_c.t() @ h_cc).float())
                if need_db:
                    db_acc.add_(logits_c.float().sum(dim=0))
            del logits_c, losses_c, correct_c

        if need_grad:
            ctx.save_for_backward(
                dh_valid if need_dh else None,
                dw_acc.to(weight.dtype) if need_dw else None,
                db_acc.to(bias.dtype) if need_db else None,
            )
        return loss_sum, correct_sum

    @staticmethod
    def backward(ctx, grad_loss_sum: torch.Tensor, _grad_correct):
        dh_valid, dw, db = ctx.saved_tensors
        scale = grad_loss_sum.to(torch.float32)
        dh_out = (dh_valid.float() * scale).to(dh_valid.dtype) if dh_valid is not None else None
        dw_out = (dw.float() * scale).to(dw.dtype) if dw is not None else None
        db_out = (db.float() * scale).to(db.dtype) if db is not None else None
        return dh_out, dw_out, db_out, None, None, None


def inkling2_chunked_head_ce(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    labels: torch.Tensor | None,
    *,
    shift_labels: torch.Tensor | None = None,
    softcap: float | None = None,
    num_items_in_batch: torch.Tensor | int | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    hidden_size = hidden_states.shape[-1]
    if shift_labels is None:
        if labels is None:
            raise ValueError("inkling2_chunked_head_ce requires labels or shift_labels")
        shift_hidden = hidden_states[..., :-1, :].reshape(-1, hidden_size)
        flat_labels = labels[..., 1:].reshape(-1)
    else:
        shift_hidden = hidden_states.reshape(-1, hidden_size)
        flat_labels = shift_labels.reshape(-1)

    if flat_labels.device != shift_hidden.device:
        flat_labels = flat_labels.to(shift_hidden.device)

    valid_idx = torch.nonzero(flat_labels != ignore_index, as_tuple=False).squeeze(-1)
    n_valid = int(valid_idx.numel())
    if n_valid == 0:
        zero = shift_hidden.sum().float() * 0.0
        if weight.requires_grad:
            zero = zero + weight.sum().float() * 0.0
        if bias is not None and bias.requires_grad:
            zero = zero + bias.sum().float() * 0.0
        return zero, None

    h_valid = shift_hidden.index_select(0, valid_idx)
    y_valid = flat_labels.index_select(0, valid_idx)
    vocab_size = weight.shape[0]
    chunk_rows = max(128, min(1024, (192 * 1024 * 1024) // max(vocab_size, 1)))
    loss_sum, correct_sum = _Inkling2ChunkedHeadCEFn.apply(h_valid, weight, bias, y_valid, softcap, chunk_rows)
    if num_items_in_batch is not None:
        denom = (
            num_items_in_batch.to(device=loss_sum.device, dtype=torch.float32)
            if torch.is_tensor(num_items_in_batch)
            else torch.tensor(float(num_items_in_batch), device=loss_sum.device, dtype=torch.float32)
        )
        loss = loss_sum / denom
    else:
        loss = loss_sum / float(n_valid)
    token_accuracy = correct_sum.to(torch.float32) / float(n_valid)
    return loss, token_accuracy
