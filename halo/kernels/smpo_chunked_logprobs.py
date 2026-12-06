"""Fused completion-only chunked linear logprobs + mean-logit kernel for SMPO on large-vocab models (Nemotron-H 131k).

Avoids materializing [B, S, 131072] fp32 logits (~17.2 GiB/step) and skips lm_head projection on ~65-75% masked
prompt/pad tokens while returning exact per-token completion log-probabilities (with arbitrary per-token margin+SFT
gradients in backward) and exact detached mean chosen/rejected logits.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["n_rows", "vocab_size"])
def _smpo_logp_and_sum_fwd_kernel(
    logits_ptr,
    targets_ptr,
    lse_ptr,
    logp_ptr,
    logit_sum_ptr,
    n_rows,
    vocab_size,
    stride_r,
    BLOCK_V: tl.constexpr,
):
    """Computes exact fp32 LSE, target log-prob, and row logit sum in one streaming pass over vocab."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    target = tl.load(targets_ptr + row).to(tl.int64)
    row_ptr = logits_ptr + row * stride_r
    m_i = -float("inf")
    d_i = 0.0
    tgt_z = 0.0
    sum_z = 0.0
    for v0 in range(0, vocab_size, BLOCK_V):
        cols = v0 + tl.arange(0, BLOCK_V)
        mask = cols < vocab_size
        z = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        sum_z += tl.sum(z, axis=0)
        zm = tl.where(mask, z, -float("inf"))
        tm = tl.max(zm, axis=0)
        new_m = tl.maximum(m_i, tm)
        d_i = d_i * tl.exp(m_i - new_m) + tl.sum(tl.where(mask, tl.exp(zm - new_m), 0.0), axis=0)
        m_i = new_m
        if target >= v0 and target < v0 + BLOCK_V:
            is_t = mask & (cols.to(tl.int64) == target)
            tgt_z += tl.sum(tl.where(is_t, z, 0.0), axis=0)
    lse = m_i + tl.log(d_i)
    tl.store(lse_ptr + row, lse)
    tl.store(logp_ptr + row, tgt_z - lse)
    tl.store(logit_sum_ptr + row, sum_z)


@triton.jit(do_not_specialize=["n_rows", "vocab_size"])
def _smpo_logp_bwd_inplace_kernel(
    logits_ptr,
    targets_ptr,
    lse_ptr,
    grad_logp_ptr,
    n_rows,
    vocab_size,
    stride_r,
    BLOCK_V: tl.constexpr,
):
    """Overwrites logits_ptr in place with grad_logp[row] * (1{v==target} - exp(z - lse))."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    target = tl.load(targets_ptr + row).to(tl.int64)
    lse = tl.load(lse_ptr + row)
    g = tl.load(grad_logp_ptr + row).to(tl.float32)
    row_ptr = logits_ptr + row * stride_r
    for v0 in range(0, vocab_size, BLOCK_V):
        cols = v0 + tl.arange(0, BLOCK_V)
        mask = cols < vocab_size
        z = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        p = tl.exp(z - lse)
        one_hot = tl.where(cols.to(tl.int64) == target, 1.0, 0.0)
        tl.store(row_ptr + cols, g * (one_hot - p), mask=mask)


class _SmpoChunkedLinearLogprobsFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h_valid: torch.Tensor,  # [N_valid, H]
        weight: torch.Tensor,   # [V, H]
        t_valid: torch.Tensor,  # [N_valid] int64
        chunk_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_rows, _h = h_valid.shape
        vocab_size = weight.shape[0]
        compute_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else h_valid.dtype
        w_c = weight if weight.dtype == compute_dtype else weight.to(compute_dtype)

        lse = torch.empty((n_rows,), device=h_valid.device, dtype=torch.float32)
        logp = torch.empty((n_rows,), device=h_valid.device, dtype=torch.float32)
        logit_sum = torch.empty((n_rows,), device=h_valid.device, dtype=torch.float32)

        for start in range(0, n_rows, chunk_rows):
            end = min(start + chunk_rows, n_rows)
            c_rows = end - start
            h_c = h_valid[start:end]
            h_cc = h_c if h_c.dtype == compute_dtype else h_c.to(compute_dtype)
            t_c = t_valid[start:end].contiguous()
            logits_c = F.linear(h_cc, w_c)
            _smpo_logp_and_sum_fwd_kernel[(c_rows,)](
                logits_c,
                t_c,
                lse[start:end],
                logp[start:end],
                logit_sum[start:end],
                c_rows,
                vocab_size,
                logits_c.stride(0),
                BLOCK_V=8192,
                num_warps=8,
            )
            del logits_c

        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(h_valid, weight, t_valid, lse)
            ctx.chunk_rows = int(chunk_rows)
            ctx.compute_dtype = compute_dtype
        ctx.mark_non_differentiable(logit_sum)
        return logp, logit_sum

    @staticmethod
    def backward(ctx, grad_logp: torch.Tensor, _grad_logit_sum: torch.Tensor | None):
        h_valid, weight, t_valid, lse = ctx.saved_tensors
        need_dh, need_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        n_rows, hidden_size = h_valid.shape
        vocab_size = weight.shape[0]
        compute_dtype = ctx.compute_dtype
        chunk_rows = ctx.chunk_rows
        w_c = weight if weight.dtype == compute_dtype else weight.to(compute_dtype)
        g_logp = grad_logp.contiguous()

        dh = torch.empty((n_rows, hidden_size), device=h_valid.device, dtype=h_valid.dtype) if need_dh else None
        dw_acc = None

        for start in range(0, n_rows, chunk_rows):
            end = min(start + chunk_rows, n_rows)
            c_rows = end - start
            h_c = h_valid[start:end]
            h_cc = h_c if h_c.dtype == compute_dtype else h_c.to(compute_dtype)
            t_c = t_valid[start:end].contiguous()
            lse_c = lse[start:end].contiguous()
            g_c = g_logp[start:end].contiguous()
            logits_c = F.linear(h_cc, w_c)
            _smpo_logp_bwd_inplace_kernel[(c_rows,)](
                logits_c,
                t_c,
                lse_c,
                g_c,
                c_rows,
                vocab_size,
                logits_c.stride(0),
                BLOCK_V=8192,
                num_warps=8,
            )
            if need_dh:
                dh_c = torch.mm(logits_c, w_c)
                dh[start:end] = dh_c if dh_c.dtype == h_valid.dtype else dh_c.to(h_valid.dtype)
            if need_dw:
                if dw_acc is None:
                    dw_acc = torch.mm(logits_c.t(), h_cc)
                else:
                    dw_acc.addmm_(logits_c.t(), h_cc)
            del logits_c

        dw = (dw_acc if dw_acc.dtype == weight.dtype else dw_acc.to(weight.dtype)) if need_dw else None
        return dh, dw, None, None


def smpo_chunked_linear_logprobs(
    hidden_states: torch.Tensor,  # [1, T, H]
    weight: torch.Tensor,         # [V, H]
    flat_labels: torch.Tensor,    # [1, T]
    flat_mask: torch.Tensor,      # [T - 1] bool
    is_chosen: torch.Tensor,      # [T - 1] bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (flat_logps [T-1], mean_chosen_logits scalar, mean_rejected_logits scalar) without [1, T, V] logits."""
    seq_minus_1 = flat_mask.shape[0]
    vocab_size = weight.shape[0]
    valid_idx = flat_mask.nonzero(as_tuple=True)[0]
    if valid_idx.numel() == 0:
        zero_lp = hidden_states.sum() * 0.0 + hidden_states.new_zeros((seq_minus_1,), dtype=torch.float32)
        zero_m = hidden_states.new_zeros((), dtype=torch.float32)
        return zero_lp, zero_m, zero_m

    h_shift = hidden_states[0, :-1]
    t_shift = flat_labels[0, 1:]
    h_v = h_shift.index_select(0, valid_idx)
    t_v = t_shift.index_select(0, valid_idx).long()

    if h_v.is_cuda and h_v.device.type == "cuda" and h_v.dtype in (torch.bfloat16, torch.float16):
        chunk_rows = max(128, min(1024, (200 * 1024 * 1024) // max(vocab_size, 1)))
        valid_logps, valid_logit_sums = _SmpoChunkedLinearLogprobsFn.apply(h_v, weight, t_v, chunk_rows)
    else:
        logits_v = F.linear(h_v, weight).float()
        lse_v = torch.logsumexp(logits_v, dim=-1)
        valid_logps = logits_v.gather(-1, t_v.unsqueeze(-1)).squeeze(-1) - lse_v
        valid_logit_sums = logits_v.detach().sum(dim=-1, dtype=torch.float32)

    flat_logps = valid_logps.new_zeros((seq_minus_1,)).index_copy(0, valid_idx, valid_logps)
    with torch.no_grad():
        chosen_v = is_chosen.index_select(0, valid_idx)
        chosen_sum = valid_logit_sums[chosen_v].sum()
        chosen_cnt = chosen_v.sum(dtype=torch.float32)
        rejected_sum = valid_logit_sums[~chosen_v].sum()
        rejected_cnt = (~chosen_v).sum(dtype=torch.float32)
        mean_chosen_logits = chosen_sum / (chosen_cnt * float(vocab_size)).clamp(min=1.0)
        mean_rejected_logits = rejected_sum / (rejected_cnt * float(vocab_size)).clamp(min=1.0)
    return flat_logps, mean_chosen_logits, mean_rejected_logits
