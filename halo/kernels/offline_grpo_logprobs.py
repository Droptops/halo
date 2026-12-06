"""Single-pass Triton chunked selective log-softmax directly from hidden states for Offline GRPO.

Eliminates full ``[B, C, V]`` logit materialization and avoids multi-tile vocab launch overhead on
151k-vocab models while preserving fp32 softmax normalization and full bf16 mantissa precision in
backward via per-row gradient magnitude factoring (``u = sign(g) * (1{v==t} - p)``).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["n_rows", "vocab_size", "inv_temp"])
def _selective_logprob_fwd_kernel(
    logits_ptr,
    targets_ptr,
    lse_ptr,
    logp_ptr,
    n_rows,
    vocab_size,
    stride_r,
    inv_temp,
    HAS_TEMP: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    target = tl.load(targets_ptr + row).to(tl.int64)
    row_ptr = logits_ptr + row * stride_r

    m_i = -float("inf")
    d_i = 0.0
    target_z = 0.0

    for v0 in range(0, vocab_size, BLOCK_V):
        cols = v0 + tl.arange(0, BLOCK_V)
        mask = cols < vocab_size
        z = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_TEMP:
            z = z * inv_temp
        z_masked = tl.where(mask, z, -float("inf"))
        tile_max = tl.max(z_masked, axis=0)
        new_m = tl.maximum(m_i, tile_max)
        d_i = d_i * tl.exp(m_i - new_m) + tl.sum(tl.where(mask, tl.exp(z_masked - new_m), 0.0), axis=0)
        m_i = new_m

        if target >= v0 and target < v0 + BLOCK_V:
            is_tgt = mask & (cols.to(tl.int64) == target)
            target_z += tl.sum(tl.where(is_tgt, z, 0.0), axis=0)

    lse = m_i + tl.log(d_i)
    tl.store(lse_ptr + row, lse)
    tl.store(logp_ptr + row, target_z - lse)


@triton.jit(do_not_specialize=["n_rows", "vocab_size", "inv_temp"])
def _selective_logprob_bwd_kernel(
    logits_ptr,
    targets_ptr,
    lse_ptr,
    grad_sign_ptr,
    n_rows,
    vocab_size,
    stride_r,
    inv_temp,
    HAS_TEMP: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Overwrites ``logits_ptr`` in place with unit-scaled ``sign(g) * (1{v==t} - p_v)``.

    Caller multiplies by ``|g| * inv_temp`` on the small ``[c_rows, H]`` tensors so bf16 storage
    of ``u_c`` keeps full mantissa even when ``|g| ~ 1e-4``.
    """
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    target = tl.load(targets_ptr + row).to(tl.int64)
    lse = tl.load(lse_ptr + row)
    g_sign = tl.load(grad_sign_ptr + row)
    row_ptr = logits_ptr + row * stride_r

    for v0 in range(0, vocab_size, BLOCK_V):
        cols = v0 + tl.arange(0, BLOCK_V)
        mask = cols < vocab_size
        if g_sign == 0.0:
            tl.store(row_ptr + cols, tl.zeros((BLOCK_V,), dtype=tl.float32), mask=mask)
        else:
            z = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_TEMP:
                z = z * inv_temp
            p = tl.exp(z - lse)
            one_hot = tl.where(cols.to(tl.int64) == target, 1.0, 0.0)
            u = g_sign * (one_hot - p)
            tl.store(row_ptr + cols, u, mask=mask)


class _TritonSelectiveHeadLogprobsFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets: torch.Tensor,
        temperature: float,
        chunk_rows: int,
    ) -> torch.Tensor:
        m_tokens, _hidden_size = hidden.shape
        vocab_size = weight.shape[0]
        compute_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else hidden.dtype
        w_c = weight if weight.dtype == compute_dtype else weight.to(compute_dtype)
        b_c = None if bias is None else (bias if bias.dtype == compute_dtype else bias.to(compute_dtype))

        lse = torch.empty((m_tokens,), device=hidden.device, dtype=torch.float32)
        logps = torch.empty((m_tokens,), device=hidden.device, dtype=torch.float32)
        inv_temp = 1.0 / float(temperature)
        has_temp = float(temperature) != 1.0

        for start in range(0, m_tokens, chunk_rows):
            end = min(start + chunk_rows, m_tokens)
            c_rows = end - start
            h_c = hidden[start:end]
            h_cc = h_c if h_c.dtype == compute_dtype else h_c.to(compute_dtype)
            t_c = targets[start:end].contiguous()
            logits_c = F.linear(h_cc, w_c, b_c)
            _selective_logprob_fwd_kernel[(c_rows,)](
                logits_c,
                t_c,
                lse[start:end],
                logps[start:end],
                c_rows,
                vocab_size,
                logits_c.stride(0),
                inv_temp,
                HAS_TEMP=has_temp,
                BLOCK_V=8192,
                num_warps=8,
            )
            del logits_c

        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or (bias is not None and ctx.needs_input_grad[2]):
            ctx.save_for_backward(hidden, weight, bias, targets, lse)
            ctx.temperature = float(temperature)
            ctx.chunk_rows = int(chunk_rows)
            ctx.compute_dtype = compute_dtype
        return logps

    @staticmethod
    def backward(ctx, grad_logps: torch.Tensor):
        hidden, weight, bias, targets, lse = ctx.saved_tensors
        need_dh = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_db = bias is not None and ctx.needs_input_grad[2]

        m_tokens, hidden_size = hidden.shape
        vocab_size = weight.shape[0]
        compute_dtype = ctx.compute_dtype
        w_c = weight if weight.dtype == compute_dtype else weight.to(compute_dtype)
        b_c = None if bias is None else (bias if bias.dtype == compute_dtype else bias.to(compute_dtype))

        inv_temp = 1.0 / ctx.temperature
        has_temp = ctx.temperature != 1.0
        chunk_rows = ctx.chunk_rows

        dh = torch.empty((m_tokens, hidden_size), device=hidden.device, dtype=hidden.dtype) if need_dh else None
        num_chunks = (m_tokens + chunk_rows - 1) // chunk_rows
        direct_dw_dtype = weight.dtype if num_chunks <= 4 else torch.float32
        dw_acc = None
        db_acc = torch.zeros((vocab_size,), device=bias.device, dtype=torch.float32) if need_db else None

        g_f = grad_logps.contiguous().to(torch.float32)
        g_mag = g_f.abs() * inv_temp
        g_sign = torch.where(g_f > 0, 1.0, torch.where(g_f < 0, -1.0, 0.0)).to(torch.float32)

        for start in range(0, m_tokens, chunk_rows):
            end = min(start + chunk_rows, m_tokens)
            c_rows = end - start
            h_c = hidden[start:end]
            h_cc = h_c if h_c.dtype == compute_dtype else h_c.to(compute_dtype)
            t_c = targets[start:end].contiguous()
            lse_c = lse[start:end].contiguous()
            sign_c = g_sign[start:end].contiguous()
            mag_c = g_mag[start:end]

            logits_c = F.linear(h_cc, w_c, b_c)
            _selective_logprob_bwd_kernel[(c_rows,)](
                logits_c,
                t_c,
                lse_c,
                sign_c,
                c_rows,
                vocab_size,
                logits_c.stride(0),
                inv_temp,
                HAS_TEMP=has_temp,
                BLOCK_V=8192,
                num_warps=8,
            )
            # logits_c now holds unit-scaled u_c in compute_dtype.
            if need_dh:
                dh_unit = logits_c @ w_c
                dh[start:end] = (dh_unit.float() * mag_c.unsqueeze(-1)).to(hidden.dtype)
            if need_dw:
                h_scaled = (h_cc.float() * mag_c.unsqueeze(-1)).to(compute_dtype)
                chunk_dw = logits_c.t() @ h_scaled
                if direct_dw_dtype != chunk_dw.dtype:
                    chunk_dw = chunk_dw.to(direct_dw_dtype)
                if dw_acc is None:
                    dw_acc = chunk_dw
                else:
                    dw_acc.add_(chunk_dw)
            if need_db:
                db_acc.add_((logits_c.float() * mag_c.unsqueeze(-1)).sum(dim=0))
            del logits_c

        dw = (dw_acc if dw_acc.dtype == weight.dtype else dw_acc.to(weight.dtype)) if need_dw else None
        db = db_acc.to(bias.dtype) if need_db else None
        return dh, dw, db, None, None, None


def triton_selective_head_logprobs(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    targets: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Exact fp32-normalized per-token log-probabilities ``[M]`` straight from ``hidden [M, H]``."""
    m_tokens = hidden.shape[0]
    if m_tokens == 0:
        return hidden.new_empty((0,), dtype=torch.float32)
    if (
        hidden.is_cuda
        and hidden.device.type == "cuda"
        and hidden.dtype in (torch.bfloat16, torch.float16)
        and targets.ndim == 1
        and targets.shape[0] == m_tokens
    ):
        vocab_size = weight.shape[0]
        # Keep transient [chunk_rows, V] bf16 buffer <= ~640 MiB (2048 rows at V=151,936).
        chunk_rows = max(128, min(2048, (320 * 1024 * 1024) // max(vocab_size, 1)))
        return _TritonSelectiveHeadLogprobsFn.apply(hidden, weight, bias, targets, float(temperature), chunk_rows)
    logits = F.linear(hidden, weight, bias).float()
    if temperature != 1.0:
        logits = logits / float(temperature)
    logps = F.log_softmax(logits, dim=-1)
    return logps.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
