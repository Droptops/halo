"""Hopper Triton kernels for Nemotron-H (Nemotron-3.5-Lightning):
  1. Fused Mamba-2 discretization + FLA Hopper Tensor-Core SSD chunk scan (exact fp32 inter-chunk states,
     native cu_seqlens packed-document isolation, atomic-free fp32 dA/ddt_bias/dD reductions).
  2. Fused single-pass grouped NemotronHRMSNormGated (silu(gate) * x -> per-group RMSNorm -> weight).
  3. Fused vectorized ReLU^2 (max(x, 0)^2) activation for NemotronHMoE routed and shared experts.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_CUDA_DTYPES = (torch.bfloat16, torch.float16)
_REDUCE_CHUNKS = 32

try:
    from fla.ops.common.chunk_h import chunk_bwd_dh as _fla_chunk_bwd_dh
    from fla.ops.common.chunk_h import chunk_fwd_h as _fla_chunk_fwd_h
    from fla.ops.common.chunk_o import chunk_bwd_dv as _fla_chunk_bwd_dv
    from fla.ops.common.chunk_o import chunk_fwd_o as _fla_chunk_fwd_o
    from fla.ops.utils import chunk_local_cumsum as _fla_chunk_local_cumsum
    from fla.ops.utils import prepare_chunk_indices as _fla_prepare_chunk_indices
    from fla.ops.utils.constant import RCP_LN2 as _FLA_RCP_LN2

    _HAS_FLA_SIMPLE_GLA = True
except Exception:
    _HAS_FLA_SIMPLE_GLA = False


def has_fla_ssd() -> bool:
    return _HAS_FLA_SIMPLE_GLA


# ---------------------------------------------------------------------------
# 1. Fused Mamba-2 Discretization (dt_bias + softplus + clamp -> v=x*dt, g=A*dt)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_tokens", "dt_min", "dt_max"])
def _mamba2_discretize_fwd_kernel(
    x_ptr,          # [N, H, P]
    dt_ptr,         # [N, H]
    A_ptr,          # [H]
    dt_bias_ptr,    # [H]
    v_ptr,          # [N, H, P]
    g_ptr,          # [N, H] fp32
    dt_c_ptr,       # [N, H] fp32
    dscale_ptr,     # [N, H] fp32 (d dt_c / d dt_raw)
    n_tokens,
    stride_x_tok,
    stride_x_h,
    stride_dt_tok,
    stride_v_tok,
    stride_v_h,
    dt_min,
    dt_max,
    H: tl.constexpr,
    P: tl.constexpr,
    BLOCK_P: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    DT_SOFTPLUS: tl.constexpr,
    HAS_UPPER: tl.constexpr,
    SAVE_GRAD_AUX: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tok = pid // H
    h = pid % H
    if tok >= n_tokens:
        return

    dt_off = tok * tl.cast(stride_dt_tok, tl.int64) + h
    u = tl.load(dt_ptr + dt_off).to(tl.float32)
    if HAS_BIAS:
        u = u + tl.load(dt_bias_ptr + h).to(tl.float32)

    if DT_SOFTPLUS:
        dt_sp = tl.where(u > 20.0, u, tl.log(1.0 + tl.exp(u)))
        d_sp = tl.sigmoid(u)
    else:
        dt_sp = u
        d_sp = 1.0

    if HAS_UPPER:
        dt_c = tl.minimum(tl.maximum(dt_sp, dt_min), dt_max)
        in_bounds = (dt_sp >= dt_min) & (dt_sp <= dt_max)
    else:
        dt_c = tl.maximum(dt_sp, dt_min)
        in_bounds = dt_sp >= dt_min

    a_val = tl.load(A_ptr + h).to(tl.float32)
    gh_off = tok * H + h
    tl.store(g_ptr + gh_off, a_val * dt_c)
    if SAVE_GRAD_AUX:
        tl.store(dt_c_ptr + gh_off, dt_c)
        tl.store(dscale_ptr + gh_off, tl.where(in_bounds, d_sp, 0.0))

    p = tl.arange(0, BLOCK_P)
    p_mask = p < P
    p64 = p.to(tl.int64)
    x_base = tok * tl.cast(stride_x_tok, tl.int64) + h * tl.cast(stride_x_h, tl.int64)
    v_base = tok * tl.cast(stride_v_tok, tl.int64) + h * tl.cast(stride_v_h, tl.int64)
    x = tl.load(x_ptr + x_base + p64, mask=p_mask, other=0.0).to(tl.float32)
    tl.store(v_ptr + v_base + p64, x * dt_c, mask=p_mask)


@triton.jit(do_not_specialize=["n_tokens"])
def _mamba2_discretize_bwd_kernel(
    x_ptr,              # [N, H, P]
    dv_ptr,             # [N, H, P]
    dg_ptr,             # [N, H] fp32
    A_ptr,              # [H]
    dt_c_ptr,           # [N, H] fp32
    dscale_ptr,         # [N, H] fp32
    dx_ptr,             # [N, H, P]
    ddt_ptr,            # [N, H]
    partial_dA_ptr,     # [CHUNKS, H] fp32
    partial_dbias_ptr,  # [CHUNKS, H] fp32
    n_tokens,
    stride_x_tok,
    stride_x_h,
    stride_dv_tok,
    stride_dv_h,
    stride_dx_tok,
    stride_dx_h,
    H: tl.constexpr,
    P: tl.constexpr,
    BLOCK_P: tl.constexpr,
    CHUNKS: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DDT: tl.constexpr,
    NEED_DA: tl.constexpr,
    NEED_DBIAS: tl.constexpr,
):
    chunk = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    per_chunk = (n_tokens + CHUNKS - 1) // CHUNKS
    t_start = chunk * per_chunk
    t_end = tl.minimum(t_start + per_chunk, n_tokens)

    p = tl.arange(0, BLOCK_P)
    p_mask = p < P
    p64 = p.to(tl.int64)
    a_val = tl.load(A_ptr + h).to(tl.float32)

    sxt = tl.cast(stride_x_tok, tl.int64)
    sxh = tl.cast(stride_x_h, tl.int64)
    sdvt = tl.cast(stride_dv_tok, tl.int64)
    sdvh = tl.cast(stride_dv_h, tl.int64)
    sdxt = tl.cast(stride_dx_tok, tl.int64)
    sdxh = tl.cast(stride_dx_h, tl.int64)

    acc_dA = 0.0
    acc_dbias = 0.0
    t = t_start
    while t < t_end:
        gh_off = t * H + h
        dt_c = tl.load(dt_c_ptr + gh_off)
        dscale = tl.load(dscale_ptr + gh_off)
        dg = tl.load(dg_ptr + gh_off).to(tl.float32)

        x = tl.load(x_ptr + t * sxt + h * sxh + p64, mask=p_mask, other=0.0).to(tl.float32)
        dv = tl.load(dv_ptr + t * sdvt + h * sdvh + p64, mask=p_mask, other=0.0).to(tl.float32)

        if NEED_DX:
            tl.store(dx_ptr + t * sdxt + h * sdxh + p64, dv * dt_c, mask=p_mask)

        dot_dv_x = tl.sum(dv * x, axis=0)
        ddt_raw = (dot_dv_x + dg * a_val) * dscale
        if NEED_DDT:
            tl.store(ddt_ptr + gh_off, ddt_raw)
        if NEED_DA:
            acc_dA += dg * dt_c
        if NEED_DBIAS:
            acc_dbias += ddt_raw
        t += 1

    if NEED_DA:
        tl.store(partial_dA_ptr + chunk * H + h, acc_dA)
    if NEED_DBIAS:
        tl.store(partial_dbias_ptr + chunk * H + h, acc_dbias)


class _Mamba2DiscretizeFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,  # [B, T, H, P]
        dt: torch.Tensor,             # [B, T, H]
        A: torch.Tensor,              # [H]
        dt_bias: torch.Tensor | None, # [H]
        dt_softplus: bool,
        dt_min: float,
        dt_max: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen, n_heads, head_dim = hidden_states.shape
        n_tokens = bsz * seqlen
        x_3d = hidden_states.contiguous().view(n_tokens, n_heads, head_dim)
        dt_2d = dt.contiguous().view(n_tokens, n_heads)
        a_1d = A.contiguous()
        has_bias = dt_bias is not None
        bias_1d = dt_bias.contiguous() if has_bias else a_1d
        need_any = any(ctx.needs_input_grad[:4])

        v = torch.empty((bsz, seqlen, n_heads, head_dim), device=x_3d.device, dtype=x_3d.dtype)
        g = torch.empty((bsz, seqlen, n_heads), device=x_3d.device, dtype=torch.float32)
        dt_c = torch.empty((n_tokens, n_heads), device=x_3d.device, dtype=torch.float32) if need_any else g
        dscale = torch.empty((n_tokens, n_heads), device=x_3d.device, dtype=torch.float32) if need_any else g
        v_3d = v.view(n_tokens, n_heads, head_dim)

        if n_tokens > 0:
            block_p = triton.next_power_of_2(head_dim)
            has_upper = math.isfinite(dt_max)
            _mamba2_discretize_fwd_kernel[(n_tokens * n_heads,)](
                x_3d,
                dt_2d,
                a_1d,
                bias_1d,
                v_3d,
                g,
                dt_c,
                dscale,
                n_tokens,
                x_3d.stride(0),
                x_3d.stride(1),
                dt_2d.stride(0),
                v_3d.stride(0),
                v_3d.stride(1),
                float(dt_min),
                float(dt_max) if has_upper else 0.0,
                H=n_heads,
                P=head_dim,
                BLOCK_P=block_p,
                HAS_BIAS=has_bias,
                DT_SOFTPLUS=bool(dt_softplus),
                HAS_UPPER=has_upper,
                SAVE_GRAD_AUX=need_any,
                num_warps=4,
            )

        if need_any:
            ctx.save_for_backward(x_3d, a_1d, dt_c, dscale)
            ctx.in_shape = (bsz, seqlen, n_heads, head_dim)
            ctx.dt_dtype = dt.dtype
            ctx.A_dtype = A.dtype
            ctx.bias_dtype = dt_bias.dtype if has_bias else None
            ctx.has_bias = has_bias
        return v, g

    @staticmethod
    def backward(ctx, dv: torch.Tensor, dg: torch.Tensor):
        x_3d, a_1d, dt_c, dscale = ctx.saved_tensors
        bsz, seqlen, n_heads, head_dim = ctx.in_shape
        n_tokens = bsz * seqlen
        need_dx, need_ddt, need_dA = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        need_dbias = ctx.has_bias and ctx.needs_input_grad[3]

        if n_tokens == 0:
            return (
                torch.zeros((bsz, seqlen, n_heads, head_dim), device=x_3d.device, dtype=x_3d.dtype) if need_dx else None,
                torch.zeros((bsz, seqlen, n_heads), device=x_3d.device, dtype=ctx.dt_dtype) if need_ddt else None,
                torch.zeros((n_heads,), device=x_3d.device, dtype=ctx.A_dtype) if need_dA else None,
                torch.zeros((n_heads,), device=x_3d.device, dtype=ctx.bias_dtype) if need_dbias else None,
                None,
                None,
                None,
            )

        dv_3d = dv.contiguous().view(n_tokens, n_heads, head_dim)
        dg_2d = dg.contiguous().view(n_tokens, n_heads)
        dx = torch.empty((bsz, seqlen, n_heads, head_dim), device=x_3d.device, dtype=x_3d.dtype) if need_dx else x_3d
        dx_3d = dx.view(n_tokens, n_heads, head_dim) if need_dx else x_3d
        ddt = torch.empty((bsz, seqlen, n_heads), device=x_3d.device, dtype=ctx.dt_dtype) if need_ddt else dg_2d
        partial_dA = torch.empty((_REDUCE_CHUNKS, n_heads), device=x_3d.device, dtype=torch.float32) if need_dA else dg_2d
        partial_dbias = (
            torch.empty((_REDUCE_CHUNKS, n_heads), device=x_3d.device, dtype=torch.float32) if need_dbias else dg_2d
        )

        block_p = triton.next_power_of_2(head_dim)
        _mamba2_discretize_bwd_kernel[(_REDUCE_CHUNKS, n_heads)](
            x_3d,
            dv_3d,
            dg_2d,
            a_1d,
            dt_c,
            dscale,
            dx_3d,
            ddt,
            partial_dA,
            partial_dbias,
            n_tokens,
            x_3d.stride(0),
            x_3d.stride(1),
            dv_3d.stride(0),
            dv_3d.stride(1),
            dx_3d.stride(0),
            dx_3d.stride(1),
            H=n_heads,
            P=head_dim,
            BLOCK_P=block_p,
            CHUNKS=_REDUCE_CHUNKS,
            NEED_DX=need_dx,
            NEED_DDT=need_ddt,
            NEED_DA=need_dA,
            NEED_DBIAS=need_dbias,
            num_warps=4,
        )
        dA_out = partial_dA.sum(dim=0).to(ctx.A_dtype) if need_dA else None
        dbias_out = partial_dbias.sum(dim=0).to(ctx.bias_dtype) if need_dbias else None
        return (dx if need_dx else None), (ddt if need_ddt else None), dA_out, dbias_out, None, None, None


# ---------------------------------------------------------------------------
# 2. Fused D-skip add: out = o + D[h] * x with atomic-free fp32 dD reduction
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_tokens"])
def _mamba2_d_skip_fwd_kernel(
    o_ptr,
    x_ptr,
    D_ptr,
    out_ptr,
    n_tokens,
    stride_o_tok,
    stride_o_h,
    stride_x_tok,
    stride_x_h,
    stride_out_tok,
    stride_out_h,
    H: tl.constexpr,
    P: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tok = pid // H
    h = pid % H
    if tok >= n_tokens:
        return
    p = tl.arange(0, BLOCK_P)
    mask = p < P
    p64 = p.to(tl.int64)
    d_val = tl.load(D_ptr + h).to(tl.float32)
    o = tl.load(o_ptr + tok * tl.cast(stride_o_tok, tl.int64) + h * tl.cast(stride_o_h, tl.int64) + p64, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + tok * tl.cast(stride_x_tok, tl.int64) + h * tl.cast(stride_x_h, tl.int64) + p64, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + tok * tl.cast(stride_out_tok, tl.int64) + h * tl.cast(stride_out_h, tl.int64) + p64, o + d_val * x, mask=mask)


@triton.jit(do_not_specialize=["n_tokens"])
def _mamba2_d_skip_bwd_kernel(
    dout_ptr,
    x_ptr,
    D_ptr,
    dx_ptr,
    partial_dD_ptr,
    n_tokens,
    stride_do_tok,
    stride_do_h,
    stride_x_tok,
    stride_x_h,
    stride_dx_tok,
    stride_dx_h,
    H: tl.constexpr,
    P: tl.constexpr,
    BLOCK_P: tl.constexpr,
    CHUNKS: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DD: tl.constexpr,
):
    chunk = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    per_chunk = (n_tokens + CHUNKS - 1) // CHUNKS
    t_start = chunk * per_chunk
    t_end = tl.minimum(t_start + per_chunk, n_tokens)

    p = tl.arange(0, BLOCK_P)
    mask = p < P
    p64 = p.to(tl.int64)
    d_val = tl.load(D_ptr + h).to(tl.float32)
    sdot = tl.cast(stride_do_tok, tl.int64)
    sdoh = tl.cast(stride_do_h, tl.int64)
    sxt = tl.cast(stride_x_tok, tl.int64)
    sxh = tl.cast(stride_x_h, tl.int64)
    sdxt = tl.cast(stride_dx_tok, tl.int64)
    sdxh = tl.cast(stride_dx_h, tl.int64)

    acc_dD = 0.0
    t = t_start
    while t < t_end:
        do = tl.load(dout_ptr + t * sdot + h * sdoh + p64, mask=mask, other=0.0).to(tl.float32)
        if NEED_DX:
            tl.store(dx_ptr + t * sdxt + h * sdxh + p64, do * d_val, mask=mask)
        if NEED_DD:
            x = tl.load(x_ptr + t * sxt + h * sxh + p64, mask=mask, other=0.0).to(tl.float32)
            acc_dD += tl.sum(do * x, axis=0)
        t += 1

    if NEED_DD:
        tl.store(partial_dD_ptr + chunk * H + h, acc_dD)


class _Mamba2DSkipAddFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, o: torch.Tensor, x: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, n_heads, head_dim = o.shape
        n_tokens = bsz * seqlen
        o_3d = o.contiguous().view(n_tokens, n_heads, head_dim)
        x_3d = x.contiguous().view(n_tokens, n_heads, head_dim)
        d_1d = D.contiguous()
        out = torch.empty_like(o)
        out_3d = out.view(n_tokens, n_heads, head_dim)
        if n_tokens > 0:
            _mamba2_d_skip_fwd_kernel[(n_tokens * n_heads,)](
                o_3d,
                x_3d,
                d_1d,
                out_3d,
                n_tokens,
                o_3d.stride(0),
                o_3d.stride(1),
                x_3d.stride(0),
                x_3d.stride(1),
                out_3d.stride(0),
                out_3d.stride(1),
                H=n_heads,
                P=head_dim,
                BLOCK_P=triton.next_power_of_2(head_dim),
                num_warps=4,
            )
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            ctx.save_for_backward(x_3d if ctx.needs_input_grad[2] else None, d_1d)
            ctx.in_shape = (bsz, seqlen, n_heads, head_dim)
            ctx.x_dtype = x.dtype
            ctx.d_dtype = D.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_do, need_dx, need_dD = ctx.needs_input_grad[:3]
        if not (need_dx or need_dD):
            return (grad_out if need_do else None), None, None
        x_3d, d_1d = ctx.saved_tensors
        bsz, seqlen, n_heads, head_dim = ctx.in_shape
        n_tokens = bsz * seqlen
        if n_tokens == 0:
            return (
                grad_out if need_do else None,
                torch.zeros((bsz, seqlen, n_heads, head_dim), device=grad_out.device, dtype=ctx.x_dtype) if need_dx else None,
                torch.zeros((n_heads,), device=grad_out.device, dtype=ctx.d_dtype) if need_dD else None,
            )
        do_3d = grad_out.contiguous().view(n_tokens, n_heads, head_dim)
        dx = torch.empty((bsz, seqlen, n_heads, head_dim), device=grad_out.device, dtype=ctx.x_dtype) if need_dx else do_3d
        dx_3d = dx.view(n_tokens, n_heads, head_dim) if need_dx else do_3d
        partial_dD = torch.empty((_REDUCE_CHUNKS, n_heads), device=grad_out.device, dtype=torch.float32) if need_dD else do_3d
        _mamba2_d_skip_bwd_kernel[(_REDUCE_CHUNKS, n_heads)](
            do_3d,
            x_3d if need_dD else do_3d,
            d_1d,
            dx_3d,
            partial_dD,
            n_tokens,
            do_3d.stride(0),
            do_3d.stride(1),
            x_3d.stride(0) if need_dD else do_3d.stride(0),
            x_3d.stride(1) if need_dD else do_3d.stride(1),
            dx_3d.stride(0),
            dx_3d.stride(1),
            H=n_heads,
            P=head_dim,
            BLOCK_P=triton.next_power_of_2(head_dim),
            CHUNKS=_REDUCE_CHUNKS,
            NEED_DX=need_dx,
            NEED_DD=need_dD,
            num_warps=4,
        )
        dD_out = partial_dD.sum(dim=0).to(ctx.d_dtype) if need_dD else None
        return (grad_out if need_do else None), (dx if need_dx else None), dD_out


# ---------------------------------------------------------------------------
# 3. Exact-FP32-State FLA Hopper Tensor-Core Mamba-2 SSD Scan
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["T_total"])
def _nemotron_ssd_bwd_dqkg_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    h_ptr,
    do_ptr,
    dh_ptr,
    dq_ptr,
    dk_ptr,
    dg_ptr,
    cu_seqlens_ptr,
    chunk_indices_ptr,
    T_total,
    B: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Hopper-safe Triton backward kernel for gated Mamba-2 SSD (dq, dk, dg).

    Avoids the Triton 3.4-3.7.0 Hopper WGMMA post-elementwise accumulator reuse bug (#640)
    by using fresh tl.dot accumulators for the intra-chunk diagonal contractions.
    """
    pid0 = tl.program_id(0).to(tl.int64)
    i_k = pid0 % NK
    i_t = pid0 // NK
    i_bh = tl.program_id(1).to(tl.int64)
    i_b = i_bh // H
    i_h = i_bh % H

    t_tot64 = tl.cast(T_total, tl.int64)
    all_bt = tl.cast(B, tl.int64) * t_tot64
    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices_ptr + i_t * 2).to(tl.int64)
        i_t_local = tl.load(chunk_indices_ptr + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
        t_seq = eos - bos
    else:
        nt_seq = tl.cdiv(t_tot64, BT)
        i_tg = i_b * nt_seq + i_t
        i_t_local = i_t
        bos = i_b * t_tot64
        t_seq = t_tot64

    q_base = q_ptr + (bos * H + i_h) * K
    k_base = k_ptr + (bos * H + i_h) * K
    v_base = v_ptr + (bos * H + i_h) * V
    do_base = do_ptr + (bos * H + i_h) * V
    h_base = h_ptr + (i_tg * H + i_h) * (V * K)
    dh_base = dh_ptr + (i_tg * H + i_h) * (V * K)
    dq_base = dq_ptr + (bos * H + i_h) * K
    dk_base = dk_ptr + (bos * H + i_h) * K
    g_base = g_ptr + bos * H + i_h
    dg_base = dg_ptr + i_k * (all_bt * H) + bos * H + i_h

    o_t = i_t_local * BT + tl.arange(0, BT)
    m_t = o_t < t_seq
    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K
    m_qk = m_t[:, None] & m_k[None, :]

    b_dq_off = tl.zeros([BT, BK], dtype=tl.float32)
    b_dk_off = tl.zeros([BT, BK], dtype=tl.float32)
    b_ds = tl.zeros([BT, BT], dtype=tl.float32)
    b_dg_last_h = 0.0

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        m_hv = m_t[:, None] & m_v[None, :]
        m_h = m_v[:, None] & m_k[None, :]
        b_v = tl.load(v_base + o_t[:, None] * (H * V) + o_v[None, :], mask=m_hv, other=0.0)
        b_do = tl.load(do_base + o_t[:, None] * (H * V) + o_v[None, :], mask=m_hv, other=0.0)
        b_h = tl.load(h_base + o_v[:, None] * K + o_k[None, :], mask=m_h, other=0.0).to(tl.float32)
        b_dh = tl.load(dh_base + o_v[:, None] * K + o_k[None, :], mask=m_h, other=0.0).to(tl.float32)
        b_dg_last_h += tl.sum(b_h * b_dh)
        b_ds += tl.dot(b_do, tl.trans(b_v))
        b_dq_off += tl.dot(b_do, b_h.to(b_do.dtype))
        b_dk_off += tl.dot(b_v, b_dh.to(b_v.dtype))

    b_g = tl.load(g_base + o_t * H, mask=m_t, other=0.0).to(tl.float32)
    last_pos = tl.minimum(i_t_local * BT + BT, t_seq) - 1
    b_g_last = tl.load(g_base + last_pos * H).to(tl.float32)

    b_dq_scaled = b_dq_off * tl.math.exp2(b_g)[:, None]
    b_dk_scaled = b_dk_off * tl.where(m_t, tl.math.exp2(b_g_last - b_g), 0.0)[:, None]

    b_q = tl.load(q_base + o_t[:, None] * (H * K) + o_k[None, :], mask=m_qk, other=0.0)
    b_k = tl.load(k_base + o_t[:, None] * (H * K) + o_k[None, :], mask=m_qk, other=0.0)

    b_dg_last = b_dg_last_h * tl.math.exp2(b_g_last) + tl.sum(b_dk_scaled * b_k.to(tl.float32))

    m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_ds_g = tl.where(m_A, b_ds * tl.math.exp2(b_g[:, None] - b_g[None, :]), 0.0).to(b_k.dtype)

    b_dq = b_dq_scaled + tl.dot(b_ds_g, b_k)
    b_dk = b_dk_scaled + tl.dot(tl.trans(b_ds_g), b_q)

    b_dg = tl.sum(b_dq * b_q.to(tl.float32), axis=1) - tl.sum(b_dk * b_k.to(tl.float32), axis=1)
    b_dg = tl.where(o_t < last_pos, b_dg, b_dg + b_dg_last)

    tl.store(dq_base + o_t[:, None] * (H * K) + o_k[None, :], b_dq, mask=m_qk)
    tl.store(dk_base + o_t[:, None] * (H * K) + o_k[None, :], b_dk, mask=m_qk)
    tl.store(dg_base + o_t * H, b_dg, mask=m_t)


def _nemotron_chunk_bwd_dqkg(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    h: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
    chunk_indices: torch.LongTensor | None,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, seqlen, heads, state_k = q.shape
    head_v = v.shape[-1]
    bk = min(max(triton.next_power_of_2(state_k), 16), 64)
    bv = min(max(triton.next_power_of_2(head_v), 16), 64)
    nk = triton.cdiv(state_k, bk)
    is_varlen = cu_seqlens is not None
    nt = len(chunk_indices) if is_varlen else triton.cdiv(seqlen, chunk_size)

    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dg_part = torch.empty((nk, bsz, seqlen, heads), device=g.device, dtype=torch.float32)

    dummy_idx = q if not is_varlen else chunk_indices
    dummy_cu = q if not is_varlen else cu_seqlens
    _nemotron_ssd_bwd_dqkg_kernel[(nk * nt, bsz * heads)](
        q,
        k,
        v,
        g,
        h,
        do,
        dh,
        dq,
        dk,
        dg_part,
        dummy_cu,
        dummy_idx,
        seqlen,
        B=bsz,
        H=heads,
        K=state_k,
        V=head_v,
        BT=chunk_size,
        BK=bk,
        BV=bv,
        NK=nk,
        IS_VARLEN=is_varlen,
        num_warps=4,
        num_stages=2,
    )
    dg = dg_part.sum(dim=0)
    return dq, dk, dg


class _FlaMamba2SSDFn(torch.autograd.Function):
    """Hopper Tensor-Core Mamba-2 SSD scan with FLA chunk_h/chunk_o/chunk_bwd_dh/dv + Hopper-safe dq/dk/dg backward."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        initial_state: torch.Tensor | None,
        output_final_state: bool,
        cu_seqlens: torch.LongTensor | None,
        cu_seqlens_cpu: torch.LongTensor | None,
        chunk_size: int,
    ):
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        g_c = g.contiguous()
        h0 = initial_state.contiguous() if initial_state is not None else None
        chunk_indices = (
            _fla_prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
            if cu_seqlens is not None
            else None
        )
        g_cum = _fla_chunk_local_cumsum(
            g_c,
            chunk_size=chunk_size,
            scale=_FLA_RCP_LN2,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        h, ht = _fla_chunk_fwd_h(
            k=k_c,
            v=v_c,
            g=g_cum,
            g_gamma=None,
            gk=None,
            gv=None,
            h0=h0,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            states_in_fp32=False,
            state_v_first=True,
        )
        o = _fla_chunk_fwd_o(
            q=q_c,
            k=k_c,
            v=v_c,
            g=g_cum,
            g_gamma=None,
            h=h,
            scale=1.0,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            state_v_first=True,
        )
        ctx.save_for_backward(q_c, k_c, v_c, g_cum, h0, chunk_indices)
        ctx.cu_seqlens = cu_seqlens
        ctx.chunk_size = chunk_size
        return o.to(q.dtype), ht

    @staticmethod
    def backward(ctx, do: torch.Tensor, dht: torch.Tensor | None):
        q_c, k_c, v_c, g_cum, h0, chunk_indices = ctx.saved_tensors
        cu_seqlens = ctx.cu_seqlens
        chunk_size = ctx.chunk_size
        do_c = do.contiguous()
        dht_c = dht.contiguous() if dht is not None else None

        h, _ = _fla_chunk_fwd_h(
            k=k_c,
            v=v_c,
            g=g_cum,
            g_gamma=None,
            gk=None,
            gv=None,
            h0=h0,
            output_final_state=False,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            states_in_fp32=True,
            state_v_first=True,
        )
        dh, dh0 = _fla_chunk_bwd_dh(
            q=q_c,
            k=k_c,
            v=v_c,
            g=g_cum,
            g_gamma=None,
            gk=None,
            gv=None,
            do=do_c,
            h0=h0,
            dht=dht_c,
            scale=1.0,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            states_in_fp32=True,
            state_v_first=True,
        )
        dq, dk, dg = _nemotron_chunk_bwd_dqkg(
            q=q_c,
            k=k_c,
            v=v_c,
            g=g_cum,
            h=h,
            do=do_c,
            dh=dh,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
        )
        dv = _fla_chunk_bwd_dv(
            q=q_c,
            k=k_c,
            g=g_cum,
            g_gamma=None,
            do=do_c,
            dh=dh,
            scale=1.0,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            state_v_first=True,
        )
        dg = _fla_chunk_local_cumsum(
            dg,
            chunk_size=chunk_size,
            reverse=True,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        ).to(g_cum.dtype)
        return dq.to(q_c.dtype), dk.to(k_c.dtype), dv.to(v_c.dtype), dg, dh0, None, None, None, None


def nemotron_mamba2_ssd_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    initial_states: torch.Tensor | None,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    return_final_states: bool,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused Hopper Tensor-Core Mamba-2 SSD scan with exact fp32 inter-chunk states and native cu_seqlens."""
    bsz, seqlen, n_heads, _head_dim = hidden_states.shape
    n_groups = B.shape[2]
    v, g = _Mamba2DiscretizeFn.apply(
        hidden_states,
        dt,
        A,
        dt_bias,
        bool(dt_softplus),
        float(dt_limit[0]),
        float(dt_limit[1]),
    )
    if n_groups != n_heads:
        reps = n_heads // n_groups
        b_h = B.unsqueeze(3).expand(bsz, seqlen, n_groups, reps, B.shape[-1]).reshape(bsz, seqlen, n_heads, B.shape[-1])
        c_h = C.unsqueeze(3).expand(bsz, seqlen, n_groups, reps, C.shape[-1]).reshape(bsz, seqlen, n_heads, C.shape[-1])
    else:
        b_h, c_h = B, C
    b_h = b_h.to(v.dtype)
    c_h = c_h.to(v.dtype)
    eff_chunk = 64 if chunk_size >= 64 else max(16, 1 << (chunk_size.bit_length() - 1))
    o, final_state = _FlaMamba2SSDFn.apply(
        c_h,
        b_h,
        v,
        g,
        initial_states.float() if initial_states is not None else None,
        bool(return_final_states),
        cu_seqlens,
        cu_seqlens_cpu,
        eff_chunk,
    )
    if D is not None:
        o = _Mamba2DSkipAddFn.apply(o, hidden_states, D)
    return o, final_state


# ---------------------------------------------------------------------------
# 4. Single-Pass Fused Grouped NemotronHRMSNormGated
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows", "eps"])
def _grouped_gated_rmsnorm_fwd_kernel(
    x_ptr,
    gate_ptr,
    w_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    eps,
    stride_x,
    stride_gate,
    stride_out,
    N_GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_G: tl.constexpr,
    HAS_GATE: tl.constexpr,
    SAVE_RSTD: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // N_GROUPS
    grp = pid % N_GROUPS
    if row >= n_rows:
        return

    cols = tl.arange(0, BLOCK_G)
    mask = cols < GROUP_SIZE
    c64 = cols.to(tl.int64)
    g_off = grp * tl.cast(GROUP_SIZE, tl.int64) + c64

    x = tl.load(x_ptr + row * tl.cast(stride_x, tl.int64) + g_off, mask=mask, other=0.0).to(tl.float32)
    if HAS_GATE:
        gate = tl.load(gate_ptr + row * tl.cast(stride_gate, tl.int64) + g_off, mask=mask, other=0.0).to(tl.float32)
        y_in = x * (gate * tl.sigmoid(gate))
    else:
        y_in = x

    var = tl.sum(y_in * y_in, axis=0) / GROUP_SIZE
    rstd = tl.rsqrt(var + eps)
    if SAVE_RSTD:
        tl.store(rstd_ptr + row * N_GROUPS + grp, rstd)

    y_norm = (y_in * rstd).to(out_ptr.dtype.element_ty)
    w = tl.load(w_ptr + g_off, mask=mask, other=0.0)
    tl.store(out_ptr + row * tl.cast(stride_out, tl.int64) + g_off, w * y_norm, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _grouped_gated_rmsnorm_bwd_kernel(
    x_ptr,
    gate_ptr,
    w_ptr,
    rstd_ptr,
    dout_ptr,
    dx_ptr,
    dgate_ptr,
    partial_dw_ptr,
    n_rows,
    stride_x,
    stride_gate,
    stride_dout,
    stride_dx,
    stride_dgate,
    N_GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_G: tl.constexpr,
    CHUNKS: tl.constexpr,
    HAS_GATE: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DGATE: tl.constexpr,
    NEED_DW: tl.constexpr,
):
    chunk = tl.program_id(0).to(tl.int64)
    grp = tl.program_id(1).to(tl.int64)
    per_chunk = (n_rows + CHUNKS - 1) // CHUNKS
    r_start = chunk * per_chunk
    r_end = tl.minimum(r_start + per_chunk, n_rows)

    cols = tl.arange(0, BLOCK_G)
    mask = cols < GROUP_SIZE
    c64 = cols.to(tl.int64)
    gs64 = tl.cast(GROUP_SIZE, tl.int64)
    g_off = grp * gs64 + c64
    w = tl.load(w_ptr + g_off, mask=mask, other=0.0).to(tl.float32)

    sx = tl.cast(stride_x, tl.int64)
    sg = tl.cast(stride_gate, tl.int64)
    sdo = tl.cast(stride_dout, tl.int64)
    sdx = tl.cast(stride_dx, tl.int64)
    sdg = tl.cast(stride_dgate, tl.int64)

    acc_dw = tl.zeros((BLOCK_G,), dtype=tl.float32)
    r = r_start
    while r < r_end:
        x = tl.load(x_ptr + r * sx + g_off, mask=mask, other=0.0).to(tl.float32)
        do = tl.load(dout_ptr + r * sdo + g_off, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + r * N_GROUPS + grp)
        if HAS_GATE:
            gate = tl.load(gate_ptr + r * sg + g_off, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(gate)
            silu_g = gate * sig
            y_in = x * silu_g
        else:
            y_in = x

        y_norm = y_in * rstd
        if NEED_DW:
            acc_dw += do * y_norm

        m = do * w
        c_dot = tl.sum(m * y_norm, axis=0) / GROUP_SIZE
        dy_in = rstd * (m - y_norm * c_dot)
        if HAS_GATE:
            if NEED_DX:
                tl.store(dx_ptr + r * sdx + g_off, dy_in * silu_g, mask=mask)
            if NEED_DGATE:
                dsilu = sig * (1.0 + gate * (1.0 - sig))
                tl.store(dgate_ptr + r * sdg + g_off, dy_in * x * dsilu, mask=mask)
        else:
            if NEED_DX:
                tl.store(dx_ptr + r * sdx + g_off, dy_in, mask=mask)
        r += 1

    if NEED_DW:
        tl.store(partial_dw_ptr + chunk * (N_GROUPS * gs64) + g_off, acc_dw, mask=mask)


class _NemotronGroupedGatedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        gate: torch.Tensor | None,
        group_size: int,
        eps: float,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        last_dim = orig_shape[-1]
        n_rows = hidden_states.numel() // last_dim
        n_groups = last_dim // group_size
        x_2d = hidden_states.contiguous().view(n_rows, last_dim)
        w_1d = weight.contiguous()
        has_gate = gate is not None
        g_2d = gate.contiguous().view(n_rows, last_dim) if has_gate else x_2d
        need_any = ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or (has_gate and ctx.needs_input_grad[2])

        out = torch.empty(orig_shape, device=x_2d.device, dtype=x_2d.dtype)
        out_2d = out.view(n_rows, last_dim)
        rstd = torch.empty((n_rows, n_groups), device=x_2d.device, dtype=torch.float32) if need_any else x_2d

        if n_rows > 0:
            block_g = triton.next_power_of_2(group_size)
            _grouped_gated_rmsnorm_fwd_kernel[(n_rows * n_groups,)](
                x_2d,
                g_2d,
                w_1d,
                out_2d,
                rstd,
                n_rows,
                float(eps),
                x_2d.stride(0),
                g_2d.stride(0),
                out_2d.stride(0),
                N_GROUPS=n_groups,
                GROUP_SIZE=group_size,
                BLOCK_G=block_g,
                HAS_GATE=has_gate,
                SAVE_RSTD=need_any,
                num_warps=4 if block_g <= 512 else 8,
            )

        if need_any:
            ctx.save_for_backward(x_2d, g_2d if has_gate else None, w_1d, rstd)
            ctx.orig_shape = orig_shape
            ctx.group_size = group_size
            ctx.n_groups = n_groups
            ctx.has_gate = has_gate
            ctx.gate_dtype = gate.dtype if has_gate else None
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, g_2d, w_1d, rstd = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        last_dim = orig_shape[-1]
        n_rows = x_2d.shape[0]
        group_size = ctx.group_size
        n_groups = ctx.n_groups
        has_gate = ctx.has_gate
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_dg = has_gate and ctx.needs_input_grad[2]

        if n_rows == 0:
            return (
                torch.zeros(orig_shape, device=x_2d.device, dtype=x_2d.dtype) if need_dx else None,
                torch.zeros_like(w_1d) if need_dw else None,
                torch.zeros(orig_shape, device=x_2d.device, dtype=ctx.gate_dtype) if need_dg else None,
                None,
                None,
            )

        do_2d = grad_out.contiguous().view(n_rows, last_dim)
        dx = torch.empty(orig_shape, device=x_2d.device, dtype=x_2d.dtype) if need_dx else x_2d
        dx_2d = dx.view(n_rows, last_dim) if need_dx else x_2d
        dg = torch.empty(orig_shape, device=x_2d.device, dtype=ctx.gate_dtype) if need_dg else x_2d
        dg_2d = dg.view(n_rows, last_dim) if need_dg else x_2d
        partial_dw = (
            torch.empty((_REDUCE_CHUNKS, last_dim), device=x_2d.device, dtype=torch.float32) if need_dw else x_2d
        )
        block_g = triton.next_power_of_2(group_size)
        _grouped_gated_rmsnorm_bwd_kernel[(_REDUCE_CHUNKS, n_groups)](
            x_2d,
            g_2d if has_gate else x_2d,
            w_1d,
            rstd,
            do_2d,
            dx_2d,
            dg_2d,
            partial_dw,
            n_rows,
            x_2d.stride(0),
            g_2d.stride(0) if has_gate else x_2d.stride(0),
            do_2d.stride(0),
            dx_2d.stride(0),
            dg_2d.stride(0),
            N_GROUPS=n_groups,
            GROUP_SIZE=group_size,
            BLOCK_G=block_g,
            CHUNKS=_REDUCE_CHUNKS,
            HAS_GATE=has_gate,
            NEED_DX=need_dx,
            NEED_DGATE=need_dg,
            NEED_DW=need_dw,
            num_warps=4 if block_g <= 512 else 8,
        )
        dw_out = partial_dw.sum(dim=0).to(w_1d.dtype) if need_dw else None
        return (dx if need_dx else None), dw_out, (dg if need_dg else None), None, None


def nemotron_grouped_gated_rmsnorm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor | None,
    group_size: int,
    eps: float,
) -> torch.Tensor:
    if (
        hidden_states.is_cuda
        and hidden_states.device.type == "cuda"
        and hidden_states.dtype in _CUDA_DTYPES
        and weight.is_cuda
        and weight.dtype == hidden_states.dtype
        and (gate is None or (gate.is_cuda and gate.dtype in _CUDA_DTYPES))
        and hidden_states.shape[-1] % group_size == 0
        and group_size <= 4096
    ):
        return _NemotronGroupedGatedRMSNormFn.apply(hidden_states, weight, gate, group_size, eps)
    input_dtype = hidden_states.dtype
    h = hidden_states.to(torch.float32)
    if gate is not None:
        h = h * F.silu(gate.to(torch.float32))
    *prefix_dims, last_dim = h.shape
    group_count = last_dim // group_size
    hg = h.view(*prefix_dims, group_count, group_size)
    hg = hg * torch.rsqrt(hg.pow(2).mean(-1, keepdim=True) + eps)
    return weight * hg.view(*prefix_dims, last_dim).to(input_dtype)


# ---------------------------------------------------------------------------
# 5. Fused Vectorized ReLU^2 Activation for Nemotron-H MoE & Shared Experts
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_elements"])
def _relu2_fwd_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.maximum(x, 0.0)
    tl.store(out_ptr + offs, r * r, mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _relu2_bwd_kernel(x_ptr, dy_ptr, dx_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.maximum(x, 0.0)
    tl.store(dx_ptr + offs, 2.0 * r * dy, mask=mask)


class _NemotronRelu2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        out = torch.empty_like(x_c)
        n = x_c.numel()
        if n > 0:
            _relu2_fwd_kernel[(triton.cdiv(n, 1024),)](x_c, out, n, BLOCK=1024, num_warps=4)
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(x_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x_c,) = ctx.saved_tensors
        dy_c = grad_out.contiguous()
        dx = torch.empty_like(x_c)
        n = x_c.numel()
        if n > 0:
            _relu2_bwd_kernel[(triton.cdiv(n, 1024),)](x_c, dy_c, dx, n, BLOCK=1024, num_warps=4)
        return dx


def nemotron_relu2(x: torch.Tensor) -> torch.Tensor:
    if x.is_cuda and x.device.type == "cuda" and x.dtype in _CUDA_DTYPES:
        return _NemotronRelu2Fn.apply(x)
    return F.relu(x).square()
