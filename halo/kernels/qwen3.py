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


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "stride_qb",
        "stride_qs",
        "stride_qh",
        "stride_kb",
        "stride_ks",
        "stride_kh",
        "stride_oqb",
        "stride_oqh",
        "stride_oqs",
        "stride_okb",
        "stride_okh",
        "stride_oks",
        "stride_cb",
        "stride_cs",
        "stride_sb",
        "stride_ss",
        "q_eps",
        "k_eps",
    ]
)
def _qwen3_qk_head_norm_rope_fwd_kernel(
    q_ptr,
    qw_ptr,
    k_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    oq_ptr,
    ok_ptr,
    rstd_q_ptr,
    rstd_k_ptr,
    seq_len,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_oqb,
    stride_oqh,
    stride_oqs,
    stride_okb,
    stride_okh,
    stride_oks,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    q_eps,
    k_eps,
    H_Q: tl.constexpr,
    H_K: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_HD: tl.constexpr,
    IS_BF16: tl.constexpr,
    IS_FP16: tl.constexpr,
):
    tile_s = tl.program_id(0).to(tl.int64)
    bh = tl.program_id(1).to(tl.int64)
    h_tot = H_Q + H_K
    b = bh // h_tot
    h_idx = bh % h_tot

    s_offs = tile_s * BLOCK_S + tl.arange(0, BLOCK_S)
    d_offs = tl.arange(0, BLOCK_HD)
    s_mask = s_offs < seq_len
    d_mask = d_offs < HALF_D
    mask = s_mask[:, None] & d_mask[None, :]
    d_full = 2 * HALF_D

    c_base = cos_ptr + b * stride_cb + s_offs[:, None] * stride_cs
    s_base = sin_ptr + b * stride_sb + s_offs[:, None] * stride_ss
    c1 = tl.load(c_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    c2 = tl.load(c_base + HALF_D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(s_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(s_base + HALF_D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)

    if h_idx < H_Q:
        h = h_idx
        x_base = q_ptr + b * stride_qb + s_offs[:, None] * stride_qs + h * stride_qh
        o_base = oq_ptr + b * stride_oqb + h * stride_oqh + s_offs[:, None] * stride_oqs
        r_base = rstd_q_ptr + (b * H_Q + h) * seq_len + s_offs
        w1 = tl.load(qw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)[None, :]
        w2 = tl.load(qw_ptr + HALF_D + d_offs, mask=d_mask, other=0.0).to(tl.float32)[None, :]
        x1 = tl.load(x_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_base + HALF_D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        mean_sq = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / d_full
        rstd = tl.math.rsqrt(mean_sq + q_eps)
        tl.store(r_base, rstd, mask=s_mask)
        n1 = x1 * rstd[:, None]
        n2 = x2 * rstd[:, None]
        if IS_BF16:
            n1 = (n1.to(tl.bfloat16).to(tl.float32) * w1).to(tl.bfloat16).to(tl.float32)
            n2 = (n2.to(tl.bfloat16).to(tl.float32) * w2).to(tl.bfloat16).to(tl.float32)
            o1 = _mul_round_add_bf16(n1, c1, -n2, s1)
            o2 = _mul_round_add_bf16(n2, c2, n1, s2)
        elif IS_FP16:
            n1 = (n1.to(tl.float16).to(tl.float32) * w1).to(tl.float16).to(tl.float32)
            n2 = (n2.to(tl.float16).to(tl.float32) * w2).to(tl.float16).to(tl.float32)
            o1 = _mul_round_add_fp16(n1, c1, -n2, s1)
            o2 = _mul_round_add_fp16(n2, c2, n1, s2)
        else:
            n1 = n1 * w1
            n2 = n2 * w2
            o1 = n1 * c1 - n2 * s1
            o2 = n2 * c2 + n1 * s2
        tl.store(o_base + d_offs[None, :], o1, mask=mask)
        tl.store(o_base + HALF_D + d_offs[None, :], o2, mask=mask)
    else:
        h = h_idx - H_Q
        x_base = k_ptr + b * stride_kb + s_offs[:, None] * stride_ks + h * stride_kh
        o_base = ok_ptr + b * stride_okb + h * stride_okh + s_offs[:, None] * stride_oks
        r_base = rstd_k_ptr + (b * H_K + h) * seq_len + s_offs
        w1 = tl.load(kw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)[None, :]
        w2 = tl.load(kw_ptr + HALF_D + d_offs, mask=d_mask, other=0.0).to(tl.float32)[None, :]
        x1 = tl.load(x_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_base + HALF_D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        mean_sq = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / d_full
        rstd = tl.math.rsqrt(mean_sq + k_eps)
        tl.store(r_base, rstd, mask=s_mask)
        n1 = x1 * rstd[:, None]
        n2 = x2 * rstd[:, None]
        if IS_BF16:
            n1 = (n1.to(tl.bfloat16).to(tl.float32) * w1).to(tl.bfloat16).to(tl.float32)
            n2 = (n2.to(tl.bfloat16).to(tl.float32) * w2).to(tl.bfloat16).to(tl.float32)
            o1 = _mul_round_add_bf16(n1, c1, -n2, s1)
            o2 = _mul_round_add_bf16(n2, c2, n1, s2)
        elif IS_FP16:
            n1 = (n1.to(tl.float16).to(tl.float32) * w1).to(tl.float16).to(tl.float32)
            n2 = (n2.to(tl.float16).to(tl.float32) * w2).to(tl.float16).to(tl.float32)
            o1 = _mul_round_add_fp16(n1, c1, -n2, s1)
            o2 = _mul_round_add_fp16(n2, c2, n1, s2)
        else:
            n1 = n1 * w1
            n2 = n2 * w2
            o1 = n1 * c1 - n2 * s1
            o2 = n2 * c2 + n1 * s2
        tl.store(o_base + d_offs[None, :], o1, mask=mask)
        tl.store(o_base + HALF_D + d_offs[None, :], o2, mask=mask)


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "n_tiles",
        "stride_qb",
        "stride_qs",
        "stride_qh",
        "stride_kb",
        "stride_ks",
        "stride_kh",
        "stride_dqb",
        "stride_dqh",
        "stride_dqs",
        "stride_dkb",
        "stride_dkh",
        "stride_dks",
        "stride_oxqb",
        "stride_oxqs",
        "stride_oxqh",
        "stride_oxkb",
        "stride_oxks",
        "stride_oxkh",
        "stride_cb",
        "stride_cs",
        "stride_sb",
        "stride_ss",
    ]
)
def _qwen3_qk_head_norm_rope_bwd_kernel(
    q_ptr,
    qw_ptr,
    k_ptr,
    kw_ptr,
    dyq_ptr,
    dyk_ptr,
    cos_ptr,
    sin_ptr,
    rstd_q_ptr,
    rstd_k_ptr,
    dxq_ptr,
    dxk_ptr,
    pdwq_ptr,
    pdwk_ptr,
    seq_len,
    n_tiles,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_dqb,
    stride_dqh,
    stride_dqs,
    stride_dkb,
    stride_dkh,
    stride_dks,
    stride_oxqb,
    stride_oxqs,
    stride_oxqh,
    stride_oxkb,
    stride_oxks,
    stride_oxkh,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    H_Q: tl.constexpr,
    H_K: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_HD: tl.constexpr,
    COMPUTE_DXQ: tl.constexpr,
    COMPUTE_DWQ: tl.constexpr,
    COMPUTE_DXK: tl.constexpr,
    COMPUTE_DWK: tl.constexpr,
):
    tile_s = tl.program_id(0).to(tl.int64)
    bh = tl.program_id(1).to(tl.int64)
    h_tot = H_Q + H_K
    b = bh // h_tot
    h_idx = bh % h_tot

    s_offs = tile_s * BLOCK_S + tl.arange(0, BLOCK_S)
    d_offs = tl.arange(0, BLOCK_HD)
    s_mask = s_offs < seq_len
    d_mask = d_offs < HALF_D
    mask = s_mask[:, None] & d_mask[None, :]
    d_full = 2 * HALF_D

    c_base = cos_ptr + b * stride_cb + s_offs[:, None] * stride_cs
    s_base = sin_ptr + b * stride_sb + s_offs[:, None] * stride_ss
    c1 = tl.load(c_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    c2 = tl.load(c_base + HALF_D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(s_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(s_base + HALF_D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)

    if h_idx < H_Q:
        h = h_idx
        dy_base = dyq_ptr + b * stride_dqb + h * stride_dqh + s_offs[:, None] * stride_dqs
        x_base = q_ptr + b * stride_qb + s_offs[:, None] * stride_qs + h * stride_qh
        rstd = tl.load(rstd_q_ptr + (b * H_Q + h) * seq_len + s_offs, mask=s_mask, other=0.0)[:, None]
        w1 = tl.load(qw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)[None, :]
        w2 = tl.load(qw_ptr + HALF_D + d_offs, mask=d_mask, other=0.0).to(tl.float32)[None, :]
        dy1 = tl.load(dy_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        dy2 = tl.load(dy_base + HALF_D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(x_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_base + HALF_D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)

        g1 = dy1 * c1 + dy2 * s2
        g2 = dy2 * c2 - dy1 * s1
        xh1 = x1 * rstd
        xh2 = x2 * rstd

        if COMPUTE_DWQ:
            dw1 = tl.sum(tl.where(mask, g1 * xh1, 0.0), axis=0)
            dw2 = tl.sum(tl.where(mask, g2 * xh2, 0.0), axis=0)
            p_idx = (b * H_Q + h) * n_tiles + tile_s
            tl.store(pdwq_ptr + p_idx * d_full + d_offs, dw1, mask=d_mask)
            tl.store(pdwq_ptr + p_idx * d_full + HALF_D + d_offs, dw2, mask=d_mask)
        if COMPUTE_DXQ:
            m1 = g1 * w1
            m2 = g2 * w2
            dot = (tl.sum(m1 * xh1, axis=1) + tl.sum(m2 * xh2, axis=1)) / d_full
            dx1 = rstd * (m1 - xh1 * dot[:, None])
            dx2 = rstd * (m2 - xh2 * dot[:, None])
            dx_base = dxq_ptr + b * stride_oxqb + s_offs[:, None] * stride_oxqs + h * stride_oxqh
            tl.store(dx_base + d_offs[None, :], dx1, mask=mask)
            tl.store(dx_base + HALF_D + d_offs[None, :], dx2, mask=mask)
    else:
        h = h_idx - H_Q
        dy_base = dyk_ptr + b * stride_dkb + h * stride_dkh + s_offs[:, None] * stride_dks
        x_base = k_ptr + b * stride_kb + s_offs[:, None] * stride_ks + h * stride_kh
        rstd = tl.load(rstd_k_ptr + (b * H_K + h) * seq_len + s_offs, mask=s_mask, other=0.0)[:, None]
        w1 = tl.load(kw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)[None, :]
        w2 = tl.load(kw_ptr + HALF_D + d_offs, mask=d_mask, other=0.0).to(tl.float32)[None, :]
        dy1 = tl.load(dy_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        dy2 = tl.load(dy_base + HALF_D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(x_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_base + HALF_D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)

        g1 = dy1 * c1 + dy2 * s2
        g2 = dy2 * c2 - dy1 * s1
        xh1 = x1 * rstd
        xh2 = x2 * rstd

        if COMPUTE_DWK:
            dw1 = tl.sum(tl.where(mask, g1 * xh1, 0.0), axis=0)
            dw2 = tl.sum(tl.where(mask, g2 * xh2, 0.0), axis=0)
            p_idx = (b * H_K + h) * n_tiles + tile_s
            tl.store(pdwk_ptr + p_idx * d_full + d_offs, dw1, mask=d_mask)
            tl.store(pdwk_ptr + p_idx * d_full + HALF_D + d_offs, dw2, mask=d_mask)
        if COMPUTE_DXK:
            m1 = g1 * w1
            m2 = g2 * w2
            dot = (tl.sum(m1 * xh1, axis=1) + tl.sum(m2 * xh2, axis=1)) / d_full
            dx1 = rstd * (m1 - xh1 * dot[:, None])
            dx2 = rstd * (m2 - xh2 * dot[:, None])
            dx_base = dxk_ptr + b * stride_oxkb + s_offs[:, None] * stride_oxks + h * stride_oxkh
            tl.store(dx_base + d_offs[None, :], dx1, mask=mask)
            tl.store(dx_base + HALF_D + d_offs[None, :], dx2, mask=mask)


class _Qwen3QKHeadNormRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_bshd: torch.Tensor,
        q_weight: torch.Tensor,
        k_bshd: torch.Tensor,
        k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        q_eps: float,
        k_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, s, h_q, d = q_bshd.shape
        h_k = k_bshd.shape[2]
        if q_bshd.stride(-1) != 1:
            q_bshd = q_bshd.contiguous()
        if k_bshd.stride(-1) != 1:
            k_bshd = k_bshd.contiguous()
        qw = q_weight.contiguous()
        kw = k_weight.contiguous()
        if cos.stride(-1) != 1:
            cos = cos.contiguous()
        if sin.stride(-1) != 1:
            sin = sin.contiguous()
        cb = 0 if cos.shape[0] == 1 else cos.stride(0)
        sb = 0 if sin.shape[0] == 1 else sin.stride(0)
        cs, ss = cos.stride(1), sin.stride(1)

        out_q = torch.empty((b, h_q, s, d), device=q_bshd.device, dtype=q_bshd.dtype)
        out_k = torch.empty((b, h_k, s, d), device=k_bshd.device, dtype=k_bshd.dtype)
        rstd_q = torch.empty((b, h_q, s), device=q_bshd.device, dtype=torch.float32)
        rstd_k = torch.empty((b, h_k, s), device=k_bshd.device, dtype=torch.float32)

        half_d = d // 2
        block_hd = triton.next_power_of_2(half_d)
        block_s = 16 if s < 512 else 32
        n_tiles = triton.cdiv(s, block_s)
        _qwen3_qk_head_norm_rope_fwd_kernel[(n_tiles, b * (h_q + h_k))](
            q_bshd,
            qw,
            k_bshd,
            kw,
            cos,
            sin,
            out_q,
            out_k,
            rstd_q,
            rstd_k,
            s,
            q_bshd.stride(0),
            q_bshd.stride(1),
            q_bshd.stride(2),
            k_bshd.stride(0),
            k_bshd.stride(1),
            k_bshd.stride(2),
            out_q.stride(0),
            out_q.stride(1),
            out_q.stride(2),
            out_k.stride(0),
            out_k.stride(1),
            out_k.stride(2),
            cb,
            cs,
            sb,
            ss,
            float(q_eps),
            float(k_eps),
            H_Q=h_q,
            H_K=h_k,
            HALF_D=half_d,
            BLOCK_S=block_s,
            BLOCK_HD=block_hd,
            IS_BF16=q_bshd.dtype == torch.bfloat16,
            IS_FP16=q_bshd.dtype == torch.float16,
            num_warps=4,
        )
        if any(ctx.needs_input_grad[:4]):
            ctx.save_for_backward(q_bshd, qw, k_bshd, kw, rstd_q, rstd_k, cos, sin)
            ctx.qw_dtype = q_weight.dtype
            ctx.kw_dtype = k_weight.dtype
        return out_q, out_k

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor, grad_k: torch.Tensor):
        q_bshd, qw, k_bshd, kw, rstd_q, rstd_k, cos, sin = ctx.saved_tensors
        need_dxq, need_dwq, need_dxk, need_dwk = ctx.needs_input_grad[:4]
        b, s, h_q, d = q_bshd.shape
        h_k = k_bshd.shape[2]
        if grad_q.stride(-1) != 1:
            grad_q = grad_q.contiguous()
        if grad_k.stride(-1) != 1:
            grad_k = grad_k.contiguous()
        cb = 0 if cos.shape[0] == 1 else cos.stride(0)
        sb = 0 if sin.shape[0] == 1 else sin.stride(0)
        cs, ss = cos.stride(1), sin.stride(1)

        half_d = d // 2
        block_hd = triton.next_power_of_2(half_d)
        block_s = 32 if s < 1024 else 64
        n_tiles = triton.cdiv(s, block_s)

        dx_q = torch.empty((b, s, h_q, d), device=q_bshd.device, dtype=q_bshd.dtype) if need_dxq else q_bshd
        dx_k = torch.empty((b, s, h_k, d), device=k_bshd.device, dtype=k_bshd.dtype) if need_dxk else k_bshd
        pdw_q = torch.empty((b * h_q * n_tiles, d), device=q_bshd.device, dtype=torch.float32) if need_dwq else qw
        pdw_k = torch.empty((b * h_k * n_tiles, d), device=k_bshd.device, dtype=torch.float32) if need_dwk else kw

        _qwen3_qk_head_norm_rope_bwd_kernel[(n_tiles, b * (h_q + h_k))](
            q_bshd,
            qw,
            k_bshd,
            kw,
            grad_q,
            grad_k,
            cos,
            sin,
            rstd_q,
            rstd_k,
            dx_q,
            dx_k,
            pdw_q,
            pdw_k,
            s,
            n_tiles,
            q_bshd.stride(0),
            q_bshd.stride(1),
            q_bshd.stride(2),
            k_bshd.stride(0),
            k_bshd.stride(1),
            k_bshd.stride(2),
            grad_q.stride(0),
            grad_q.stride(1),
            grad_q.stride(2),
            grad_k.stride(0),
            grad_k.stride(1),
            grad_k.stride(2),
            dx_q.stride(0),
            dx_q.stride(1),
            dx_q.stride(2),
            dx_k.stride(0),
            dx_k.stride(1),
            dx_k.stride(2),
            cb,
            cs,
            sb,
            ss,
            H_Q=h_q,
            H_K=h_k,
            HALF_D=half_d,
            BLOCK_S=block_s,
            BLOCK_HD=block_hd,
            COMPUTE_DXQ=need_dxq,
            COMPUTE_DWQ=need_dwq,
            COMPUTE_DXK=need_dxk,
            COMPUTE_DWK=need_dwk,
            num_warps=4,
        )
        dw_q = pdw_q.sum(dim=0).to(ctx.qw_dtype) if need_dwq else None
        dw_k = pdw_k.sum(dim=0).to(ctx.kw_dtype) if need_dwk else None
        return (
            dx_q if need_dxq else None,
            dw_q,
            dx_k if need_dxk else None,
            dw_k,
            None,
            None,
            None,
            None,
        )


def qwen3_qk_head_norm_rope(
    q_bshd: torch.Tensor,
    q_weight: torch.Tensor,
    k_bshd: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_eps: float,
    k_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch 2D-tiled fused Q+K RMSNorm + transpose + bit-exact RoPE."""
    d = q_bshd.shape[-1]
    if (
        q_bshd.is_cuda
        and q_bshd.device.type == "cuda"
        and k_bshd.is_cuda
        and k_bshd.device == q_bshd.device
        and cos.is_cuda
        and sin.is_cuda
        and q_bshd.ndim == 4
        and k_bshd.ndim == 4
        and q_bshd.shape[:2] == k_bshd.shape[:2]
        and q_bshd.shape[-1] == k_bshd.shape[-1]
        and q_bshd.dtype == k_bshd.dtype
        and cos.ndim == 3
        and sin.ndim == 3
        and d % 2 == 0
        and 0 < d <= _MAX_HEAD_DIM
        and q_bshd.dtype in _SUPPORTED_DTYPES
        and cos.shape[-1] == d
        and sin.shape[-1] == d
        and cos.shape[1] == q_bshd.shape[1]
        and sin.shape[1] == q_bshd.shape[1]
        and cos.shape[0] in (1, q_bshd.shape[0])
        and sin.shape[0] in (1, q_bshd.shape[0])
        and q_bshd.numel() > 0
        and k_bshd.numel() > 0
    ):
        return _Qwen3QKHeadNormRopeFn.apply(q_bshd, q_weight, k_bshd, k_weight, cos, sin, q_eps, k_eps)
    return (
        qwen3_head_norm_rope(q_bshd, q_weight, cos, sin, q_eps),
        qwen3_head_norm_rope(k_bshd, k_weight, cos, sin, k_eps),
    )


def qwen3_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _SILU_COMBINE(gate, up)
