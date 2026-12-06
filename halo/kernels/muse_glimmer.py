"""Exact-forward / exact-backward Triton and cuBLAS-epilogue kernels for Muse Glimmer training.

Fuses the unfused eager bottlenecks of ``MuseGlimmerForConditionalGeneration`` without altering the mathematical
forward pass, loss, or gradients:
  - ``muse_centered_rms_norm``: single-pass ``(1 + w) * rms_norm(x.float())`` (zero ``dW`` work when frozen).
  - ``muse_head_norm_scale_rope``: single-pass ``transpose(1,2) + weightless RMSNorm + scale + bit-exact RoPE``
    (supports both RoPE sliding layers and NoPE full layers).
  - ``muse_attn_gate``: single-pass ``attn_out * sigmoid(gate_pre)``.
  - ``muse_swiglu``: delegates to :class:`halo.kernels.fused_glu.GluCombine` SiLU Triton kernel.
  - ``muse_lora_linear``: zero-dropout frozen-base LoRA linear fusing ``+ scaling * (x @ A.T) @ B.T`` into ``addmm_``.
  - ``muse_chunked_head_ce``: ``-100``-filtered, single-pass Triton softcapped cross-entropy over ``lm_head`` chunks
    with exact ``MuseHeadTransform`` (``output_multiplier`` + ``softcap * tanh(x / softcap)``), eliminating the
    ``[B, S, 202048]`` logit materialization and skipping ``dW`` when ``lm_head`` is frozen.
"""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh as tl_tanh

from halo.kernels.fused_glu import GluCombine
from halo.kernels.logprobs import LABEL_IGNORE_INDEX


@triton.jit
def _mul_round_add_bf16(a, b, c, d):
    """Exact ``bf16(bf16(a * b) + bf16(c * d))`` via inline PTX so LLVM cannot fuse into an fp32 FMA."""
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
    """Exact ``fp16(fp16(a * b) + fp16(c * d))`` via inline PTX so LLVM cannot fuse into an fp32 FMA."""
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

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_MAX_CENTERED_NORM_DIM = 8192
_MAX_HEAD_DIM = 256
_SILU_COMBINE = GluCombine.silu()


@functools.lru_cache(maxsize=16)
def _device_sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


# ---------------------------------------------------------------------------
# 1. MuseGlimmerTextCenteredRMSNorm: (1 + w) * rms_norm(x.float())
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rms_norm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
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
    offs = row * D + cols
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / D
    rstd = tl.math.rsqrt(mean_sq + eps)
    tl.store(rstd_ptr + row, rstd)
    y = x * rstd * (1.0 + w)
    tl.store(y_ptr + offs, y, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rms_norm_bwd_kernel(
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
    w_eff = 1.0 + tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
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
            m = dy * w_eff
            dot = tl.sum(m * x_hat, axis=0) / D
            dx = rstd * (m - x_hat * dot)
            tl.store(dx_ptr + offs, dx, mask=mask)
        row += num_ctas

    if COMPUTE_DW:
        tl.store(partial_dw_ptr + pid * D + cols, dw_acc, mask=mask)


class _MuseCenteredRMSNormFn(torch.autograd.Function):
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
        _centered_rms_norm_fwd_kernel[(n_rows,)](
            x_2d, w_1d, y_2d, rstd, n_rows, float(eps), D=dim, BLOCK_D=block_d, num_warps=num_warps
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
        _centered_rms_norm_bwd_kernel[(num_ctas,)](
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


def muse_centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Single-pass fused ``(1 + w) * rms_norm(x.float())`` matching ``MuseGlimmerTextCenteredRMSNorm``."""
    dim = x.shape[-1]
    if (
        x.is_cuda
        and x.device.type == "cuda"
        and x.dtype in _SUPPORTED_DTYPES
        and 0 < dim <= _MAX_CENTERED_NORM_DIM
        and x.numel() > 0
    ):
        return _MuseCenteredRMSNormFn.apply(x, weight, eps)
    x_f = x.float()
    out = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + eps)
    return (out * (1.0 + weight.float())).type_as(x)


# ---------------------------------------------------------------------------
# 2. Fused transpose(1,2) + weightless QK RMSNorm + qk_scale + bit-exact RoPE
# ---------------------------------------------------------------------------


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
        "scale",
    ]
)
def _head_norm_scale_rope_fwd_kernel(
    x_ptr,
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
    scale,
    HALF_D: tl.constexpr,
    BLOCK_HD: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_ROPE: tl.constexpr,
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
    d_full = 2 * HALF_D
    mean_sq = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / d_full
    rstd = tl.math.rsqrt(mean_sq + eps)
    tl.store(rstd_ptr + (b * n_heads + h) * seq_len + s, rstd)

    n1 = x1 * rstd
    n2 = x2 * rstd
    if IS_BF16:
        n1 = n1.to(tl.bfloat16).to(tl.float32)
        n2 = n2.to(tl.bfloat16).to(tl.float32)
        if HAS_SCALE:
            n1 = (n1 * scale).to(tl.bfloat16).to(tl.float32)
            n2 = (n2 * scale).to(tl.bfloat16).to(tl.float32)
    elif IS_FP16:
        n1 = n1.to(tl.float16).to(tl.float32)
        n2 = n2.to(tl.float16).to(tl.float32)
        if HAS_SCALE:
            n1 = (n1 * scale).to(tl.float16).to(tl.float32)
            n2 = (n2 * scale).to(tl.float16).to(tl.float32)
    else:
        if HAS_SCALE:
            n1 = n1 * scale
            n2 = n2 * scale

    if HAS_ROPE:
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
    else:
        tl.store(o_base + offs, n1, mask=mask)
        tl.store(o_base + HALF_D + offs, n2, mask=mask)


@triton.jit(
    do_not_specialize=[
        "seq_len",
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
        "scale",
    ]
)
def _head_norm_scale_rope_bwd_kernel(
    x_ptr,
    dy_ptr,
    cos_ptr,
    sin_ptr,
    rstd_ptr,
    dx_ptr,
    seq_len,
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
    scale,
    HALF_D: tl.constexpr,
    BLOCK_HD: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_ROPE: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    n_heads = tl.num_programs(1).to(tl.int64)
    b = bs // seq_len
    s = bs % seq_len

    offs = tl.arange(0, BLOCK_HD)
    mask = offs < HALF_D
    x_base = x_ptr + b * stride_xb + s * stride_xs + h * stride_xh
    dy_base = dy_ptr + b * stride_dyb + h * stride_dyh + s * stride_dys
    dx_base = dx_ptr + b * stride_dxb + s * stride_dxs + h * stride_dxh

    dy1 = tl.load(dy_base + offs, mask=mask, other=0.0).to(tl.float32)
    dy2 = tl.load(dy_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_ROPE:
        c_base = cos_ptr + b * stride_cb + s * stride_cs
        s_base = sin_ptr + b * stride_sb + s * stride_ss
        c1 = tl.load(c_base + offs, mask=mask, other=0.0).to(tl.float32)
        c2 = tl.load(c_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(s_base + offs, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(s_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
        g1 = dy1 * c1 + dy2 * s2
        g2 = dy2 * c2 - dy1 * s1
    else:
        g1 = dy1
        g2 = dy2

    if HAS_SCALE:
        g1 = g1 * scale
        g2 = g2 * scale

    x1 = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + (b * n_heads + h) * seq_len + s)
    xh1 = x1 * rstd
    xh2 = x2 * rstd
    d_full = 2 * HALF_D
    dot = (tl.sum(g1 * xh1, axis=0) + tl.sum(g2 * xh2, axis=0)) / d_full
    dx1 = rstd * (g1 - xh1 * dot)
    dx2 = rstd * (g2 - xh2 * dot)
    tl.store(dx_base + offs, dx1, mask=mask)
    tl.store(dx_base + HALF_D + offs, dx2, mask=mask)


class _MuseHeadNormScaleRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_bshd: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        eps: float,
        scale: float,
    ) -> torch.Tensor:
        b, s, h, d = x_bshd.shape
        if x_bshd.stride(-1) != 1:
            x_bshd = x_bshd.contiguous()
        has_rope = cos is not None and sin is not None
        if has_rope:
            if cos.stride(-1) != 1:
                cos = cos.contiguous()
            if sin.stride(-1) != 1:
                sin = sin.contiguous()
            # Broadcast batch-1 cos/sin without copying.
            cb = 0 if cos.shape[0] == 1 else cos.stride(0)
            sb = 0 if sin.shape[0] == 1 else sin.stride(0)
            cs, ss = cos.stride(1), sin.stride(1)
            cos_arg, sin_arg = cos, sin
        else:
            cb = cs = sb = ss = 0
            cos_arg = sin_arg = x_bshd

        out = torch.empty((b, h, s, d), device=x_bshd.device, dtype=x_bshd.dtype)
        rstd = torch.empty((b, h, s), device=x_bshd.device, dtype=torch.float32)
        half_d = d // 2
        block_hd = triton.next_power_of_2(half_d)
        has_scale = scale != 1.0
        _head_norm_scale_rope_fwd_kernel[(b * s, h)](
            x_bshd,
            cos_arg,
            sin_arg,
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
            float(scale),
            HALF_D=half_d,
            BLOCK_HD=block_hd,
            HAS_SCALE=has_scale,
            HAS_ROPE=has_rope,
            IS_BF16=x_bshd.dtype == torch.bfloat16,
            IS_FP16=x_bshd.dtype == torch.float16,
            num_warps=2 if block_hd <= 64 else 4,
        )
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(x_bshd, rstd, cos if has_rope else None, sin if has_rope else None)
            ctx.scale = float(scale)
            ctx.has_rope = has_rope
            ctx.has_scale = has_scale
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_bshd, rstd, cos, sin = ctx.saved_tensors
        b, s, h, d = x_bshd.shape
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        dx = torch.empty((b, s, h, d), device=x_bshd.device, dtype=x_bshd.dtype)
        if ctx.has_rope:
            cb = 0 if cos.shape[0] == 1 else cos.stride(0)
            sb = 0 if sin.shape[0] == 1 else sin.stride(0)
            cs, ss = cos.stride(1), sin.stride(1)
            cos_arg, sin_arg = cos, sin
        else:
            cb = cs = sb = ss = 0
            cos_arg = sin_arg = x_bshd
        half_d = d // 2
        block_hd = triton.next_power_of_2(half_d)
        _head_norm_scale_rope_bwd_kernel[(b * s, h)](
            x_bshd,
            grad_out,
            cos_arg,
            sin_arg,
            rstd,
            dx,
            s,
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
            ctx.scale,
            HALF_D=half_d,
            BLOCK_HD=block_hd,
            HAS_SCALE=ctx.has_scale,
            HAS_ROPE=ctx.has_rope,
            num_warps=2 if block_hd <= 64 else 4,
        )
        return dx, None, None, None, None


def muse_head_norm_scale_rope(
    x_bshd: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
    scale: float = 1.0,
) -> torch.Tensor:
    """Fused ``transpose(1,2) + weightless RMSNorm + optional scale + optional RoPE`` on ``[B, S, H, D]``."""
    d = x_bshd.shape[-1]
    rope_ok = cos is None or (
        sin is not None
        and cos.is_cuda
        and sin.is_cuda
        and cos.ndim == 3
        and sin.ndim == 3
        and cos.shape[-1] == d
        and sin.shape[-1] == d
        and cos.shape[1] == x_bshd.shape[1]
        and sin.shape[1] == x_bshd.shape[1]
        and cos.shape[0] in (1, x_bshd.shape[0])
        and sin.shape[0] in (1, x_bshd.shape[0])
    )
    if (
        x_bshd.is_cuda
        and x_bshd.device.type == "cuda"
        and x_bshd.ndim == 4
        and d % 2 == 0
        and 0 < d <= _MAX_HEAD_DIM
        and x_bshd.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and rope_ok
        and x_bshd.numel() > 0
    ):
        return _MuseHeadNormScaleRopeFn.apply(x_bshd, cos, sin, eps, scale)
    x = x_bshd.transpose(1, 2)
    xf = x.float()
    out = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).type_as(x)
    if scale != 1.0:
        out = out * scale
    if cos is not None and sin is not None:
        c = cos.unsqueeze(1)
        s = sin.unsqueeze(1)
        half = d // 2
        rot = torch.cat((-out[..., half:], out[..., :half]), dim=-1)
        out = (out * c) + (rot * s)
    return out


# ---------------------------------------------------------------------------
# 3. Fused attention output gate: attn_out * sigmoid(gate_pre)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_elems"])
def _attn_gate_fwd_kernel(
    a_ptr,
    g_ptr,
    y_ptr,
    n_elems,
    BLOCK: tl.constexpr,
    IS_BF16: tl.constexpr,
    IS_FP16: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    if IS_BF16:
        s = s.to(tl.bfloat16).to(tl.float32)
    elif IS_FP16:
        s = s.to(tl.float16).to(tl.float32)
    tl.store(y_ptr + offs, a * s, mask=mask)


@triton.jit(do_not_specialize=["n_elems"])
def _attn_gate_bwd_kernel(
    a_ptr,
    g_ptr,
    dy_ptr,
    da_ptr,
    dg_ptr,
    n_elems,
    COMPUTE_DA: tl.constexpr,
    COMPUTE_DG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    if COMPUTE_DA:
        tl.store(da_ptr + offs, dy * s, mask=mask)
    if COMPUTE_DG:
        tl.store(dg_ptr + offs, dy * a * s * (1.0 - s), mask=mask)


class _MuseAttnGateFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_out: torch.Tensor, gate_pre: torch.Tensor) -> torch.Tensor:
        a = attn_out.contiguous()
        g = gate_pre.contiguous()
        y = torch.empty_like(a)
        n = a.numel()
        block = 1024
        _attn_gate_fwd_kernel[(triton.cdiv(n, block),)](
            a,
            g,
            y,
            n,
            BLOCK=block,
            IS_BF16=a.dtype == torch.bfloat16,
            IS_FP16=a.dtype == torch.float16,
            num_warps=4,
        )
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(a, g)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a, g = ctx.saved_tensors
        dy = grad_out.contiguous()
        needs_da, needs_dg = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        da = torch.empty_like(a) if needs_da else a
        dg = torch.empty_like(g) if needs_dg else g
        n = a.numel()
        block = 1024
        _attn_gate_bwd_kernel[(triton.cdiv(n, block),)](
            a, g, dy, da, dg, n, COMPUTE_DA=needs_da, COMPUTE_DG=needs_dg, BLOCK=block, num_warps=4
        )
        return (da if needs_da else None), (dg if needs_dg else None)


def muse_attn_gate(attn_out: torch.Tensor, gate_pre: torch.Tensor) -> torch.Tensor:
    """Single-pass fused ``attn_out * sigmoid(gate_pre)``."""
    if (
        attn_out.is_cuda
        and attn_out.device.type == "cuda"
        and gate_pre.is_cuda
        and attn_out.shape == gate_pre.shape
        and attn_out.dtype == gate_pre.dtype
        and attn_out.dtype in _SUPPORTED_DTYPES
        and attn_out.numel() > 0
    ):
        return _MuseAttnGateFn.apply(attn_out, gate_pre)
    return attn_out * torch.sigmoid(gate_pre)


# ---------------------------------------------------------------------------
# 4. Fused SwiGLU via Halo's GluCombine.silu
# ---------------------------------------------------------------------------


def muse_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _SILU_COMBINE(gate, up)


# ---------------------------------------------------------------------------
# 5. Zero-dropout frozen-base LoRA linear with cuBLAS addmm_ epilogue fusion
# ---------------------------------------------------------------------------


class _MuseLoraLinearFn(torch.autograd.Function):
    """Fuses ``F.linear(x, W_base) + scaling * F.linear(F.linear(x, A), B)`` into in-place ``addmm_`` in both
    forward and backward, avoiding ``[N, out_features]`` and ``[N, in_features]`` LoRA intermediates."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_base: torch.Tensor,
        w_a: torch.Tensor,
        w_b: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        compute_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        x_c = x_2d.to(compute_dtype)
        w_c = w_base if w_base.dtype == compute_dtype else w_base.to(compute_dtype)
        a_c = w_a if w_a.dtype == compute_dtype else w_a.to(compute_dtype)
        b_c = w_b if w_b.dtype == compute_dtype else w_b.to(compute_dtype)

        h_a = F.linear(x_c, a_c)  # [N, r]
        out_2d = F.linear(x_c, w_c)  # [N, out]
        out_2d.addmm_(h_a, b_c.t(), beta=1.0, alpha=scaling)

        if any(ctx.needs_input_grad[:4]):
            ctx.save_for_backward(x_c, h_a, w_base, w_a, w_b)
            ctx.scaling = float(scaling)
            ctx.orig_shape = orig_shape
            ctx.x_dtype = x.dtype
            ctx.compute_dtype = compute_dtype
        return out_2d.view(*orig_shape[:-1], w_c.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, h_a, w_base, w_a, w_b = ctx.saved_tensors
        compute_dtype = ctx.compute_dtype
        scaling = ctx.scaling
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        dy_c = dy_2d if dy_2d.dtype == compute_dtype else dy_2d.to(compute_dtype)

        b_c = w_b if w_b.dtype == compute_dtype else w_b.to(compute_dtype)
        needs_dx, _, needs_da, needs_db = ctx.needs_input_grad[:4]

        d_b = None
        if needs_db:
            d_b = dy_c.t() @ h_a
            if d_b.dtype != w_b.dtype:
                d_b = d_b.to(w_b.dtype)
            d_b.mul_(scaling)

        d_ha = None
        if needs_da or needs_dx:
            d_ha = dy_c @ b_c  # [N, r]

        d_a = None
        if needs_da:
            d_a = d_ha.t() @ x_c
            if d_a.dtype != w_a.dtype:
                d_a = d_a.to(w_a.dtype)
            d_a.mul_(scaling)

        dx = None
        if needs_dx:
            w_c = w_base if w_base.dtype == compute_dtype else w_base.to(compute_dtype)
            a_c = w_a if w_a.dtype == compute_dtype else w_a.to(compute_dtype)
            dx_2d = dy_c @ w_c  # [N, in]
            dx_2d.addmm_(d_ha, a_c, beta=1.0, alpha=scaling)
            dx = dx_2d.to(ctx.x_dtype).view(ctx.orig_shape)

        return dx, None, d_a, d_b, None


def muse_lora_linear(
    x: torch.Tensor,
    w_base: torch.Tensor,
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    return _MuseLoraLinearFn.apply(x, w_base, w_a, w_b, scaling)


# ---------------------------------------------------------------------------
# 6. Exact -100-filtered chunked MuseHeadTransform Softcapped Cross-Entropy
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows", "vocab_size", "output_multiplier", "softcap"])
def _muse_softcap_ce_row_kernel(
    logits_ptr,
    targets_ptr,
    losses_ptr,
    correct_ptr,
    n_rows,
    vocab_size,
    stride_r,
    output_multiplier,
    softcap,
    HAS_MULT: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Per-row online softmax + exact MuseHeadTransform softcap + CE + argmax + in-place d_raw overwrite.

    Keeps unscaled ``d_raw`` in ``[-mult, +mult]`` during bf16 storage so subsequent ``d_raw @ W`` GEMM retains
    full bf16 mantissa even for 65,536-token micro-batches; caller scales ``d_hidden`` by ``grad_loss / denom``.
    """
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    target = tl.load(targets_ptr + row).to(tl.int64)
    row_ptr = logits_ptr + row * stride_r

    inv_softcap = 1.0 / softcap if HAS_SOFTCAP else 1.0
    mult_over_cap = (output_multiplier * inv_softcap) if HAS_MULT else inv_softcap

    m_i = -float("inf")
    d_i = 0.0
    target_z = 0.0
    best_val = -float("inf")
    best_idx = tl.cast(-1, tl.int64)

    for v0 in range(0, vocab_size, BLOCK_V):
        cols = v0 + tl.arange(0, BLOCK_V)
        mask = cols < vocab_size
        raw = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_SOFTCAP:
            t = tl_tanh(raw * mult_over_cap)
            z = t * softcap
        elif HAS_MULT:
            z = raw * output_multiplier
        else:
            z = raw
        z_masked = tl.where(mask, z, -float("inf"))
        tile_max = tl.max(z_masked, axis=0)
        new_m = tl.maximum(m_i, tile_max)
        d_i = d_i * tl.exp(m_i - new_m) + tl.sum(tl.where(mask, tl.exp(z_masked - new_m), 0.0), axis=0)
        m_i = new_m

        if tile_max > best_val:
            best_val = tile_max
            # Earliest column achieving tile_max inside this tile (matches PyTorch argmax tie-breaking).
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
                t = tl_tanh(raw * mult_over_cap)
                z = t * softcap
                dz = tl.exp(z - lse) - tl.where(cols.to(tl.int64) == target, 1.0, 0.0)
                d_raw = dz * (1.0 - t * t) * (output_multiplier if HAS_MULT else 1.0)
            elif HAS_MULT:
                z = raw * output_multiplier
                dz = tl.exp(z - lse) - tl.where(cols.to(tl.int64) == target, 1.0, 0.0)
                d_raw = dz * output_multiplier
            else:
                z = raw
                d_raw = tl.exp(z - lse) - tl.where(cols.to(tl.int64) == target, 1.0, 0.0)
            tl.store(row_ptr + cols, d_raw, mask=mask)


class _MuseChunkedSoftcapCEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h_valid: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        y_valid: torch.Tensor,
        output_multiplier: float | None,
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
        need_grad = torch.is_grad_enabled() and (need_dh or need_dw or need_db)

        dh_valid = torch.empty((m_tokens, hidden_size), device=h_valid.device, dtype=h_valid.dtype) if need_dh else None
        dw_acc = torch.zeros_like(weight, dtype=torch.float32) if need_dw else None
        db_acc = torch.zeros_like(bias, dtype=torch.float32) if need_db else None

        loss_sum = torch.zeros((), device=h_valid.device, dtype=torch.float32)
        correct_sum = torch.zeros((), device=h_valid.device, dtype=torch.int64)

        has_mult = output_multiplier is not None and output_multiplier != 1.0
        has_softcap = softcap is not None and softcap > 0.0
        mult_val = float(output_multiplier) if output_multiplier is not None else 1.0
        cap_val = float(softcap) if softcap is not None else 0.0

        for start in range(0, m_tokens, chunk_rows):
            end = min(start + chunk_rows, m_tokens)
            c_rows = end - start
            h_c = h_valid[start:end]
            h_cc = h_c if h_c.dtype == compute_dtype else h_c.to(compute_dtype)
            y_c = y_valid[start:end].contiguous()

            logits_c = F.linear(h_cc, w_c, b_c)  # [c_rows, V] in compute_dtype
            losses_c = torch.empty((c_rows,), device=h_valid.device, dtype=torch.float32)
            correct_c = torch.empty((c_rows,), device=h_valid.device, dtype=torch.int32)

            _muse_softcap_ce_row_kernel[(c_rows,)](
                logits_c,
                y_c,
                losses_c,
                correct_c,
                c_rows,
                vocab_size,
                logits_c.stride(0),
                mult_val,
                cap_val,
                HAS_MULT=has_mult,
                HAS_SOFTCAP=has_softcap,
                COMPUTE_GRAD=need_grad,
                BLOCK_V=4096,
                num_warps=8,
            )
            loss_sum = loss_sum + losses_c.sum()
            correct_sum = correct_sum + correct_c.sum(dtype=torch.int64)

            if need_grad:
                # logits_c now holds unscaled d_raw in compute_dtype.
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
        return dh_out, dw_out, db_out, None, None, None, None


def muse_chunked_head_ce(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    labels: torch.Tensor | None,
    *,
    shift_labels: torch.Tensor | None = None,
    output_multiplier: float | None = None,
    softcap: float | None = None,
    num_items_in_batch: torch.Tensor | int | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact ``-100``-filtered chunked cross-entropy under ``MuseHeadTransform``, returning ``(loss, token_accuracy)``."""
    hidden_size = hidden_states.shape[-1]
    if shift_labels is None:
        if labels is None:
            raise ValueError("muse_chunked_head_ce requires labels or shift_labels")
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
    # Keep transient [chunk_rows, V] buffer <= ~384 MiB (1024 rows at V=202,048 bf16).
    chunk_rows = max(128, min(1024, (192 * 1024 * 1024) // max(vocab_size, 1)))
    loss_sum, correct_sum = _MuseChunkedSoftcapCEFn.apply(
        h_valid, weight, bias, y_valid, output_multiplier, softcap, chunk_rows
    )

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
