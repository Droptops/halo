"""Bit-exact fused Triton single-tensor Rotary Position Embedding (RoPE).

Matches HuggingFace's ``(x * cos) + (rotate_half(x) * sin)`` bit-for-bit on CUDA bf16/fp16/fp32 tensors by
preserving intermediate dtype rounding between multiplication and addition, eliminating the ``rotate_half``
concatenation copy and multi-kernel elementwise chain (used by Gemma 4's single-tensor ``apply_rotary_pos_emb``)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_MAX_HALF_HEAD_DIM = 1024
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _rotate_half_eager(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope_eager(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1) -> torch.Tensor:
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return (x * cos) + (_rotate_half_eager(x) * sin)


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


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "stride_xb",
        "stride_xs",
        "stride_xh",
        "stride_ob",
        "stride_os",
        "stride_oh",
        "stride_cb",
        "stride_cs",
        "stride_sb",
        "stride_ss",
    ]
)
def _single_tensor_rope_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    seq_len,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_ob,
    stride_os,
    stride_oh,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    HALF_D: tl.constexpr,
    BLOCK_HD: tl.constexpr,
    IS_BF16: tl.constexpr,
    IS_FP16: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    """Single-pass fused RoPE matching eager ``(x * cos) + (rotate_half(x) * sin)`` (and its exact transpose in
    backward) bit-for-bit without materializing ``rotate_half``."""
    bs = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = bs // seq_len
    s = bs % seq_len

    offs = tl.arange(0, BLOCK_HD)
    mask = offs < HALF_D

    x_base = x_ptr + b * stride_xb + s * stride_xs + h * stride_xh
    o_base = out_ptr + b * stride_ob + s * stride_os + h * stride_oh
    c_base = cos_ptr + b * stride_cb + s * stride_cs
    s_base = sin_ptr + b * stride_sb + s * stride_ss

    x1 = tl.load(x_base + offs, mask=mask, other=0.0)
    x2 = tl.load(x_base + HALF_D + offs, mask=mask, other=0.0)
    c1 = tl.load(c_base + offs, mask=mask, other=0.0)
    c2 = tl.load(c_base + HALF_D + offs, mask=mask, other=0.0)
    s1 = tl.load(s_base + offs, mask=mask, other=0.0)
    s2 = tl.load(s_base + HALF_D + offs, mask=mask, other=0.0)

    if IS_BF16 or IS_FP16:
        x1_f, x2_f = x1.to(tl.float32), x2.to(tl.float32)
        c1_f, c2_f = c1.to(tl.float32), c2.to(tl.float32)
        s1_f, s2_f = s1.to(tl.float32), s2.to(tl.float32)
        if BACKWARD:
            a1, b1, c1_, d1 = x1_f, c1_f, x2_f, s2_f
            a2, b2, c2_, d2 = x2_f, c2_f, -x1_f, s1_f
        else:
            a1, b1, c1_, d1 = x1_f, c1_f, -x2_f, s1_f
            a2, b2, c2_, d2 = x2_f, c2_f, x1_f, s2_f
        if IS_BF16:
            o1 = _mul_round_add_bf16(a1, b1, c1_, d1)
            o2 = _mul_round_add_bf16(a2, b2, c2_, d2)
        else:
            o1 = _mul_round_add_fp16(a1, b1, c1_, d1)
            o2 = _mul_round_add_fp16(a2, b2, c2_, d2)
    else:
        if BACKWARD:
            o1 = x1 * c1 + x2 * s2
            o2 = x2 * c2 - x1 * s1
        else:
            o1 = x1 * c1 + (-x2) * s1
            o2 = x2 * c2 + x1 * s2

    tl.store(o_base + offs, o1, mask=mask)
    tl.store(o_base + HALF_D + offs, o2, mask=mask)


def _launch_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int,
    *,
    backward: bool,
) -> torch.Tensor:
    if unsqueeze_dim == 2:
        batch, seq_len, heads, head_dim = x.shape
        stride_xb, stride_xs, stride_xh = x.stride(0), x.stride(1), x.stride(2)
    else:
        batch, heads, seq_len, head_dim = x.shape
        stride_xb, stride_xh, stride_xs = x.stride(0), x.stride(1), x.stride(2)

    out = torch.empty_like(x)
    if unsqueeze_dim == 2:
        stride_ob, stride_os, stride_oh = out.stride(0), out.stride(1), out.stride(2)
    else:
        stride_ob, stride_oh, stride_os = out.stride(0), out.stride(1), out.stride(2)

    stride_cb = 0 if cos.shape[0] == 1 else cos.stride(0)
    stride_cs = cos.stride(1)
    stride_sb = 0 if sin.shape[0] == 1 else sin.stride(0)
    stride_ss = sin.stride(1)

    half_d = head_dim // 2
    block_hd = triton.next_power_of_2(half_d)
    num_warps = 2 if block_hd <= 64 else (4 if block_hd <= 256 else 8)
    _single_tensor_rope_kernel[(batch * seq_len, heads)](
        x,
        cos,
        sin,
        out,
        seq_len,
        stride_xb,
        stride_xs,
        stride_xh,
        stride_ob,
        stride_os,
        stride_oh,
        stride_cb,
        stride_cs,
        stride_sb,
        stride_ss,
        HALF_D=half_d,
        BLOCK_HD=block_hd,
        IS_BF16=x.dtype == torch.bfloat16,
        IS_FP16=x.dtype == torch.float16,
        BACKWARD=backward,
        num_warps=num_warps,
    )
    return out


class _FusedSingleTensorRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> torch.Tensor:
        out = _launch_rope(x, cos, sin, unsqueeze_dim, backward=False)
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(cos, sin)
            ctx.unsqueeze_dim = unsqueeze_dim
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        cos, sin = ctx.saved_tensors
        if grad_out.dtype != cos.dtype:
            grad_out = grad_out.to(cos.dtype)
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        dx = _launch_rope(grad_out, cos, sin, ctx.unsqueeze_dim, backward=True)
        return dx, None, None, None


def _can_use_fused_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> bool:
    if (
        not x.is_cuda
        or x.ndim != 4
        or cos.ndim != 3
        or sin.ndim != 3
        or unsqueeze_dim not in (1, 2)
        or x.dtype not in _SUPPORTED_DTYPES
        or cos.dtype != x.dtype
        or sin.dtype != x.dtype
        or cos.requires_grad
        or sin.requires_grad
        or x.stride(-1) != 1
        or cos.stride(-1) != 1
        or sin.stride(-1) != 1
    ):
        return False
    head_dim = x.shape[-1]
    if head_dim == 0 or head_dim % 2 != 0 or head_dim // 2 > _MAX_HALF_HEAD_DIM:
        return False
    seq_len = x.shape[1] if unsqueeze_dim == 2 else x.shape[2]
    batch = x.shape[0]
    return (
        cos.shape[0] in (1, batch)
        and sin.shape[0] in (1, batch)
        and cos.shape[1] == seq_len
        and sin.shape[1] == seq_len
        and cos.shape[2] == head_dim
        and sin.shape[2] == head_dim
    )


def fused_single_tensor_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> torch.Tensor:
    """Drop-in replacement for single-tensor ``apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=...)``."""
    if not _can_use_fused_rope(x, cos, sin, unsqueeze_dim):
        return _apply_rope_eager(x, cos, sin, unsqueeze_dim=unsqueeze_dim)
    return _FusedSingleTensorRoPE.apply(x, cos, sin, unsqueeze_dim)
