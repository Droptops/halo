"""Exact-forward / exact-backward Triton kernels for Qwen3 training when Liger is off.

Covers:
  - ``qwen3_rms_norm``: single-pass ``w * (x.float() * rstd).to(x.dtype)`` matching ``Qwen3RMSNorm``.
  - ``qwen3_head_norm_rope``: single-pass ``transpose(1,2) + weighted QK-RMSNorm + bit-exact RoPE``.
  - ``qwen3_swiglu``: delegates to :class:`halo.kernels.fused_glu.GluCombine` SiLU Triton kernel.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from halo.kernels.fused_glu import GluCombine

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_MAX_NORM_DIM = 8192
_MAX_HEAD_DIM = 256
_SILU_COMBINE = GluCombine.silu()


@functools.lru_cache(maxsize=16)
def _device_sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


@triton.jit
def _mul_round_add_bf16(a, b, c, d):
    s = tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b16 %z, %h1, %h2;
            .reg .b32 %b1, %b2;
            .reg .f32 %p1, %p2;
            mov.b16 %z, 0;
            mul.rn.f32 %p1, $1, $2;
            cvt.rn.bf16.f32 %h1, %p1;
            mov.b32 %b1, {%z, %h1};
            mov.b32 %p1, %b1;
            mul.rn.f32 %p2, $3, $4;
            cvt.rn.bf16.f32 %h2, %p2;
            mov.b32 %b2, {%z, %h2};
            mov.b32 %p2, %b2;
            add.rn.f32 $0, %p1, %p2;
        }
        """,
        constraints="=f,f,f,f,f",
        args=[a, b, c, d],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    return s.to(tl.bfloat16)


@triton.jit
def _mul_round_add_fp16(a, b, c, d):
    s = tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b16 %h1, %h2;
            .reg .f32 %p1, %p2;
            mul.rn.f32 %p1, $1, $2;
            cvt.rn.f16.f32 %h1, %p1;
            cvt.f32.f16 %p1, %h1;
            mul.rn.f32 %p2, $3, $4;
            cvt.rn.f16.f32 %h2, %p2;
            cvt.f32.f16 %p2, %h2;
            add.rn.f32 $0, %p1, %p2;
        }
        """,
        constraints="=f,f,f,f,f",
        args=[a, b, c, d],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    return s.to(tl.float16)


@triton.jit(do_not_specialize=["n_rows"])
def _qwen3_rms_norm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    eps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_BF16: tl.constexpr,
    IS_FP16: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    offs = row * D + cols
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / D
    rstd = tl.math.rsqrt(mean_sq + eps)
    tl.store(rstd_ptr + row, rstd)
    x_hat = x * rstd
    if IS_BF16:
        x_hat = x_hat.to(tl.bfloat16).to(tl.float32)
    elif IS_FP16:
        x_hat = x_hat.to(tl.float16).to(tl.float32)
    tl.store(y_ptr + offs, x_hat * w, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _qwen3_rms_norm_bwd_kernel(
    x_ptr,
    dy_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    partial_dw_ptr,
    n_rows,
    D: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_ctas = tl.num_programs(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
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
            m = dy * w
            dot = tl.sum(m * x_hat, axis=0) / D
            dx = rstd * (m - x_hat * dot)
            tl.store(dx_ptr + offs, dx, mask=mask)
        row += num_ctas

    if COMPUTE_DW:
        tl.store(partial_dw_ptr + pid * D + cols, dw_acc, mask=mask)


class _Qwen3RMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        dim = x.shape[-1]
        n_rows = x.numel() // dim
        x_2d = x.reshape(n_rows, dim).contiguous()
        w_1d = weight.contiguous()
        y_2d = torch.empty_like(x_2d)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(dim)
        num_warps = 4 if block_d <= 1024 else 8
        _qwen3_rms_norm_fwd_kernel[(n_rows,)](
            x_2d,
            w_1d,
            y_2d,
            rstd,
            n_rows,
            float(eps),
            D=dim,
            BLOCK_D=block_d,
            IS_BF16=x.dtype == torch.bfloat16,
            IS_FP16=x.dtype == torch.float16,
            num_warps=num_warps,
        )
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(x_2d, w_1d, rstd)
            ctx.x_shape = x.shape
            ctx.w_dtype = weight.dtype
        return y_2d.view(x.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w_1d, rstd = ctx.saved_tensors
        needs_dx, needs_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        n_rows, dim = x_2d.shape
        dy_2d = grad_out.reshape(n_rows, dim).contiguous()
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
        _qwen3_rms_norm_bwd_kernel[(num_ctas,)](
            x_2d,
            dy_2d,
            w_1d,
            rstd,
            dx_2d,
            partial_dw,
            n_rows,
            D=dim,
            COMPUTE_DX=needs_dx,
            COMPUTE_DW=needs_dw,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        dx = dx_2d.view(ctx.x_shape) if needs_dx else None
        dw = partial_dw.sum(dim=0).to(ctx.w_dtype) if needs_dw else None
        return dx, dw, None


def qwen3_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dim = x.shape[-1]
    if (
        x.is_cuda
        and x.device.type == "cuda"
        and x.dtype in _SUPPORTED_DTYPES
        and 0 < dim <= _MAX_NORM_DIM
        and x.numel() > 0
    ):
        return _Qwen3RMSNormFn.apply(x, weight, eps)
    xf = x.float()
    return weight * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "stride_xb",
        "stride_xs",
        "stride_xh",
        "stride_ob",
        "stride_oh",
        "stride_os",
        "stride_cb",
        "stride_cs",
        "stride_sb",
        "stride_ss",
        "eps",
    ]
)
def _qwen3_head_norm_rope_fwd_kernel(
    x_ptr,
    w_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    rstd_ptr,
    seq_len,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_ob,
    stride_oh,
    stride_os,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    eps,
    HALF_D: tl.constexpr,
    BLOCK_HD: tl.constexpr,
    IS_BF16: tl.constexpr,
    IS_FP16: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    n_heads = tl.num_programs(1).to(tl.int64)
    b = bs // seq_len
    s = bs % seq_len

    offs = tl.arange(0, BLOCK_HD)
    mask = offs < HALF_D
    x_base = x_ptr + b * stride_xb + s * stride_xs + h * stride_xh
    o_base = out_ptr + b * stride_ob + h * stride_oh + s * stride_os

    x1 = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)

    d_full = 2 * HALF_D
    mean_sq = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / d_full
    rstd = tl.math.rsqrt(mean_sq + eps)
    tl.store(rstd_ptr + (b * n_heads + h) * seq_len + s, rstd)

    n1 = x1 * rstd
    n2 = x2 * rstd
    if IS_BF16:
        n1 = (n1.to(tl.bfloat16).to(tl.float32) * w1).to(tl.bfloat16).to(tl.float32)
        n2 = (n2.to(tl.bfloat16).to(tl.float32) * w2).to(tl.bfloat16).to(tl.float32)
    elif IS_FP16:
        n1 = (n1.to(tl.float16).to(tl.float32) * w1).to(tl.float16).to(tl.float32)
        n2 = (n2.to(tl.float16).to(tl.float32) * w2).to(tl.float16).to(tl.float32)
    else:
        n1 = n1 * w1
        n2 = n2 * w2

    c_base = cos_ptr + b * stride_cb + s * stride_cs
    s_base = sin_ptr + b * stride_sb + s * stride_ss
    c1 = tl.load(c_base + offs, mask=mask, other=0.0).to(tl.float32)
    c2 = tl.load(c_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(s_base + offs, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(s_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)

    if IS_BF16:
        o1 = _mul_round_add_bf16(n1, c1, -n2, s1)
        o2 = _mul_round_add_bf16(n2, c2, n1, s2)
    elif IS_FP16:
        o1 = _mul_round_add_fp16(n1, c1, -n2, s1)
        o2 = _mul_round_add_fp16(n2, c2, n1, s2)
    else:
        o1 = n1 * c1 - n2 * s1
        o2 = n2 * c2 + n1 * s2

    tl.store(o_base + offs, o1, mask=mask)
    tl.store(o_base + HALF_D + offs, o2, mask=mask)


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "n_heads",
        "n_total",
        "stride_xb",
        "stride_xs",
        "stride_xh",
        "stride_dyb",
        "stride_dyh",
        "stride_dys",
        "stride_dxb",
        "stride_dxs",
        "stride_dxh",
        "stride_cb",
        "stride_cs",
        "stride_sb",
        "stride_ss",
    ]
)
def _qwen3_head_norm_rope_bwd_kernel(
    x_ptr,
    w_ptr,
    dy_ptr,
    cos_ptr,
    sin_ptr,
    rstd_ptr,
    dx_ptr,
    partial_dw_ptr,
    seq_len,
    n_heads,
    n_total,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_dyb,
    stride_dyh,
    stride_dys,
    stride_dxb,
    stride_dxs,
    stride_dxh,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    HALF_D: tl.constexpr,
    BLOCK_HD: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_ctas = tl.num_programs(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_HD)
    mask = offs < HALF_D
    w1 = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)

    if COMPUTE_DW:
        dw1 = tl.zeros((BLOCK_HD,), dtype=tl.float32)
        dw2 = tl.zeros((BLOCK_HD,), dtype=tl.float32)

    d_full = 2 * HALF_D
    idx = pid
    while idx < n_total:
        h = idx % n_heads
        bs = idx // n_heads
        b = bs // seq_len
        s = bs % seq_len

        dy_base = dy_ptr + b * stride_dyb + h * stride_dyh + s * stride_dys
        dy1 = tl.load(dy_base + offs, mask=mask, other=0.0).to(tl.float32)
        dy2 = tl.load(dy_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)

        c_base = cos_ptr + b * stride_cb + s * stride_cs
        s_base = sin_ptr + b * stride_sb + s * stride_ss
        c1 = tl.load(c_base + offs, mask=mask, other=0.0).to(tl.float32)
        c2 = tl.load(c_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(s_base + offs, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(s_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)

        g1 = dy1 * c1 + dy2 * s2
        g2 = dy2 * c2 - dy1 * s1

        x_base = x_ptr + b * stride_xb + s * stride_xs + h * stride_xh
        x1 = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + (b * n_heads + h) * seq_len + s)
        xh1 = x1 * rstd
        xh2 = x2 * rstd

        if COMPUTE_DW:
            dw1 += g1 * xh1
            dw2 += g2 * xh2
        if COMPUTE_DX:
            m1 = g1 * w1
            m2 = g2 * w2
            dot = (tl.sum(m1 * xh1, axis=0) + tl.sum(m2 * xh2, axis=0)) / d_full
            dx1 = rstd * (m1 - xh1 * dot)
            dx2 = rstd * (m2 - xh2 * dot)
            dx_base = dx_ptr + b * stride_dxb + s * stride_dxs + h * stride_dxh
            tl.store(dx_base + offs, dx1, mask=mask)
            tl.store(dx_base + HALF_D + offs, dx2, mask=mask)

        idx += num_ctas

    if COMPUTE_DW:
        pw_base = partial_dw_ptr + pid * d_full
        tl.store(pw_base + offs, dw1, mask=mask)
        tl.store(pw_base + HALF_D + offs, dw2, mask=mask)


class _Qwen3HeadNormRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_bshd: torch.Tensor,
        weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        b, s, h, d = x_bshd.shape
        if x_bshd.stride(-1) != 1:
            x_bshd = x_bshd.contiguous()
        w_1d = weight.contiguous()
        if cos.stride(-1) != 1:
            cos = cos.contiguous()
        if sin.stride(-1) != 1:
            sin = sin.contiguous()
        cb = 0 if cos.shape[0] == 1 else cos.stride(0)
        sb = 0 if sin.shape[0] == 1 else sin.stride(0)
        cs, ss = cos.stride(1), sin.stride(1)

        out = torch.empty((b, h, s, d), device=x_bshd.device, dtype=x_bshd.dtype)
        rstd = torch.empty((b, h, s), device=x_bshd.device, dtype=torch.float32)
        half_d = d // 2
        block_hd = triton.next_power_of_2(half_d)
        _qwen3_head_norm_rope_fwd_kernel[(b * s, h)](
            x_bshd,
            w_1d,
            cos,
            sin,
            out,
            rstd,
            s,
            x_bshd.stride(0),
            x_bshd.stride(1),
            x_bshd.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            cb,
            cs,
            sb,
            ss,
            float(eps),
            HALF_D=half_d,
            BLOCK_HD=block_hd,
            IS_BF16=x_bshd.dtype == torch.bfloat16,
            IS_FP16=x_bshd.dtype == torch.float16,
            num_warps=2 if block_hd <= 64 else 4,
        )
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(x_bshd, w_1d, rstd, cos, sin)
            ctx.w_dtype = weight.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_bshd, w_1d, rstd, cos, sin = ctx.saved_tensors
        needs_dx, needs_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        b, s, h, d = x_bshd.shape
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        cb = 0 if cos.shape[0] == 1 else cos.stride(0)
        sb = 0 if sin.shape[0] == 1 else sin.stride(0)
        cs, ss = cos.stride(1), sin.stride(1)

        n_total = b * s * h
        half_d = d // 2
        block_hd = triton.next_power_of_2(half_d)
        dx = torch.empty((b, s, h, d), device=x_bshd.device, dtype=x_bshd.dtype) if needs_dx else x_bshd
        if needs_dw:
            dev_idx = x_bshd.device.index if x_bshd.device.index is not None else torch.cuda.current_device()
            num_ctas = max(1, min(n_total, _device_sm_count(dev_idx) * 2))
            partial_dw = torch.empty((num_ctas, d), device=x_bshd.device, dtype=torch.float32)
        else:
            num_ctas = n_total
            partial_dw = w_1d

        _qwen3_head_norm_rope_bwd_kernel[(num_ctas,)](
            x_bshd,
            w_1d,
            grad_out,
            cos,
            sin,
            rstd,
            dx,
            partial_dw,
            s,
            h,
            n_total,
            x_bshd.stride(0),
            x_bshd.stride(1),
            x_bshd.stride(2),
            grad_out.stride(0),
            grad_out.stride(1),
            grad_out.stride(2),
            dx.stride(0),
            dx.stride(1),
            dx.stride(2),
            cb,
            cs,
            sb,
            ss,
            HALF_D=half_d,
            BLOCK_HD=block_hd,
            COMPUTE_DX=needs_dx,
            COMPUTE_DW=needs_dw,
            num_warps=2 if block_hd <= 64 else 4,
        )
        dw = partial_dw.sum(dim=0).to(ctx.w_dtype) if needs_dw else None
        return (dx if needs_dx else None), dw, None, None, None


def qwen3_head_norm_rope(
    x_bshd: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    d = x_bshd.shape[-1]
    if (
        x_bshd.is_cuda
        and x_bshd.device.type == "cuda"
        and cos.is_cuda
        and sin.is_cuda
        and x_bshd.ndim == 4
        and cos.ndim == 3
        and sin.ndim == 3
        and d % 2 == 0
        and 0 < d <= _MAX_HEAD_DIM
        and x_bshd.dtype in _SUPPORTED_DTYPES
        and cos.shape[-1] == d
        and sin.shape[-1] == d
        and cos.shape[1] == x_bshd.shape[1]
        and sin.shape[1] == x_bshd.shape[1]
        and cos.shape[0] in (1, x_bshd.shape[0])
        and sin.shape[0] in (1, x_bshd.shape[0])
        and x_bshd.numel() > 0
    ):
        return _Qwen3HeadNormRopeFn.apply(x_bshd, weight, cos, sin, eps)
    xf = x_bshd.float()
    normed = (weight * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x_bshd.dtype)).transpose(1, 2)
    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    half = d // 2
    rot = torch.cat((-normed[..., half:], normed[..., :half]), dim=-1)
    return (normed * c) + (rot * s)


def qwen3_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _SILU_COMBINE(gate, up)
