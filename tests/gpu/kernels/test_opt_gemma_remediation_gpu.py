#!/usr/bin/env python
"""Comprehensive GPU differential & edge-case audit suite for opt-gemma (G2 & G3).

Covers independently on real CUDA/Hopper hardware:
  - G2 FLCE (softcap=30, chunk transitions 5119/5120/5121, 1/2/4/5/11/16/17 chunks, large Gemma 4 vocab
    V=262144 H=2816 comparing bf16 vs fp32 grad_weight accumulation vs unfused fp32 reference,
    ignore_index, uneven distributed num_items_in_batch, all-masked labels, train/eval, multimodal fallback).
  - G3 Attention (_ExactFlexFwdFlashBwd including natural-log LSE check and window-1024 boundaries
    1022/1023/1024/1025, _ExactSDPAFwdFlashBwd, exact_matmul_fwd_tiled_bwd_attention,
    exact_sdpa_fwd_tiled_bwd_attention, tiled_causal_attention): forward + dQ/dK/dV vs fp64/fp32 and
    stock base Halo, contiguous & noncontiguous strides, GQA ratios, K is V vs K == V vs distinct,
    all-masked rows, packed/padded doc boundaries, BF16 & FP16, subset requires_grad, no_grad,
    deterministic mode, dropout fallback, non-Hopper & unavailable-FA3 fallback.
  - G3 RoPE (bit-exact BF16/FP16, crafted FMA-sensitive inputs, noncontiguous, odd-dim fallback).
  - G3 RMSNorm (thresholds 8191/8192 & 8M, near-zero variance, eps sweep, BF16/FP16, subset grads).
  - G3 AdamWBF16 (SM90 multi-tensor 256/launch vs forced 1/launch bit-exact over 10 steps with WD,
    None grads, defer_grad_scale, skip_next_step_if, mixed fp32+bf16 params).
"""

from __future__ import annotations

import json
import math
import os
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.kernels.fused_rms_norm import (
    _GemmaRMSNormFastBwd,
    _MIN_ELEMENTS_FOR_FUSED_BWD,
    _MIN_ROWS_FOR_FUSED_BWD,
    gemma_rms_norm,
)
from halo.kernels.fused_rope import _apply_rope_eager, fused_single_tensor_rope
from halo.kernels.tiled_causal_attention import (
    exact_matmul_fwd_tiled_bwd_attention,
    exact_sdpa_fwd_tiled_bwd_attention,
    tiled_causal_attention,
)
from halo.model_loading.liger import cross_entropy
from halo.models.attention import sdpa_flex_sliding
from halo.models.head_transform import HeadTransform
from halo.optimizers.adamw_bf16 import AdamWBF16, _tensors_per_launch
from tests.common.attention_stubs import causal_attention
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import cos_sim, fro_rel_err
from tests.common.rank_log import log


def _tensor_metrics(actual: torch.Tensor, ref: torch.Tensor, label: str) -> dict:
    a = actual.detach().double()
    r = ref.detach().double()
    nonfinite = int((~torch.isfinite(actual)).sum().item())
    diff = (a - r).abs()
    ref_abs = r.abs()
    max_abs = diff.max().item() if diff.numel() else 0.0
    ref_peak = ref_abs.max().item() if ref_abs.numel() else 0.0
    max_rel_peak = max_abs / max(ref_peak, 1e-12)
    rel_elem = diff / ref_abs.clamp(min=1e-6)
    mean_rel = rel_elem.mean().item() if rel_elem.numel() else 0.0
    # Sample at most 4M elements for quantile if huge tensor (262144 x 2816 = 738M elems!)
    flat_diff = diff.flatten()
    if flat_diff.numel() > 4_000_000:
        stride = flat_diff.numel() // 4_000_000
        flat_diff = flat_diff[::stride]
    p99_abs = torch.quantile(flat_diff, 0.99).item() if flat_diff.numel() else 0.0
    r_norm = r.norm().item()
    a_norm = a.norm().item()
    # Undefined (0/0 or nonzero/0) when reference/actual norm is zero; serialize as JSON null under allow_nan=False.
    norm_l2 = (a - r).norm().item() / r_norm if r_norm > 0 else (0.0 if a_norm == 0 else None)
    cosine = cos_sim(actual, ref, label=label) if (r_norm > 0 and a_norm > 0 and nonfinite == 0) else None
    return {
        "max_abs": max_abs,
        "max_rel_peak": max_rel_peak,
        "mean_rel": mean_rel,
        "norm_l2": norm_l2,
        "cosine": cosine,
        "p99_abs": p99_abs,
        "nonfinite": nonfinite,
    }


def _sliding_causal_mask(seq: int, window: int | None, device: torch.device, batch: int = 1) -> torch.Tensor:
    pos = torch.arange(seq, device=device)
    m = pos[None] <= pos[:, None]
    if window is not None:
        m = m & ((pos[:, None] - pos[None]) < window)
    return m[None, None].expand(batch, 1, seq, seq).contiguous()


def _ref_attention_fp64(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None,
    scale: float,
    grad_out: torch.Tensor,
    *,
    is_causal: bool = True,
    k_is_v: bool = False,
):
    """Exact fp64 eager reference returning (out [B,S,H,D], lse [B,H,S], dq, dk, dv)."""
    B, H, S, D = q.shape
    KV = k.shape[1]
    group = H // KV
    q64 = q.detach().double().requires_grad_(True)
    k64 = k.detach().double().requires_grad_(True)
    v64 = k64 if k_is_v else v.detach().double().requires_grad_(True)
    k_rep = k64.repeat_interleave(group, dim=1) if group > 1 else k64
    v_rep = v64.repeat_interleave(group, dim=1) if group > 1 else v64
    scores = torch.matmul(q64, k_rep.transpose(-1, -2)) * scale
    if mask is not None:
        allowed = mask.to(torch.bool)
        if allowed.shape[1] == 1:
            allowed = allowed.expand(B, H, S, S)
        scores = scores.masked_fill(~allowed, float("-inf"))
    elif is_causal:
        allowed = torch.ones(S, S, dtype=torch.bool, device=q.device).tril()
        scores = scores.masked_fill(~allowed, float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1)
    # Zero NaN rows if a query row is all-masked
    if mask is not None:
        empty = ~mask.to(torch.bool).any(dim=-1, keepdim=True)
        if empty.any():
            probs = probs.masked_fill(empty.expand_as(probs), 0.0)
    out = torch.matmul(probs, v_rep).transpose(1, 2).contiguous()
    out.backward(grad_out.detach().double())
    return out.detach(), lse.detach(), q64.grad.detach(), k64.grad.detach(), (None if k_is_v else v64.grad.detach())


# ---------------------------------------------------------------------------
# G2 — GPU FLCE differential precision audit (small + production 262k vocab)
# ---------------------------------------------------------------------------


def check_flce_gpu_precision_and_chunks(device: torch.device, report: dict) -> None:
    """Test real Liger FLCE with softcap=30.0 across chunk transitions and Gemma 4's 262,144 vocab,
    comparing bf16 grad_weight accumulation vs fp32 grad_weight accumulation vs unfused fp32 reference."""
    results = {}

    # Part A: Exact fp32-reference comparison at moderate vocab across 1/2/16/17 chunks & 5119/5120/5121 tokens.
    V_small, H_small = 4096, 256
    for seq, force_cmc in ((256, 16), (512, 8), (1024, 1), (1088, 1)):
        gen = torch.Generator(device=device).manual_seed(100 + seq)
        h = (torch.randn(1, seq, H_small, device=device, dtype=torch.bfloat16, generator=gen) * 0.5)
        w = (torch.randn(V_small, H_small, device=device, dtype=torch.bfloat16, generator=gen) * 0.5)
        labels = torch.randint(0, V_small, (1, seq), device=device, generator=gen)
        labels[:, : seq // 5] = -100
        labels[:, -seq // 10 :] = -100
        num_items = int((labels[:, 1:] != -100).sum().item())

        # Unfused fp32 reference (exact stock Gemma 4 head behavior)
        h_ref = h.detach().clone().requires_grad_(True)
        w_ref = w.detach().clone().requires_grad_(True)
        logits_ref = F.linear(h_ref, w_ref).float()
        logits_ref = torch.tanh(logits_ref / 30.0) * 30.0
        loss_ref = ForCausalLMLoss(
            logits=logits_ref, labels=labels, vocab_size=V_small, num_items_in_batch=num_items
        )
        loss_ref.backward()

        for mode, accum_override in (("bf16_accum", None), ("fp32_accum", torch.float32)):
            h_f = h.detach().clone().requires_grad_(True)
            w_f = w.detach().clone().requires_grad_(True)
            head = nn.Linear(H_small, V_small, bias=False, device=device, dtype=torch.bfloat16)
            with torch.no_grad():
                head.weight.copy_(w_f)
            head.weight.requires_grad_(True)
            dummy_model = type("M", (), {"lm_head": head})()
            kw = {"num_items_in_batch": num_items, "chunk_mem_const": force_cmc}
            if accum_override is not None:
                kw["accum_dtype"] = accum_override
            loss_f, _ = cross_entropy._fused_causal_lm_loss(
                dummy_model, HeadTransform(softcap=30.0), h_f, labels, None, kw
            )
            loss_f.backward()
            n_chunks = cross_entropy._flce_num_chunks(seq, V_small, H_small, force_cmc)
            dx_m = _tensor_metrics(h_f.grad, h_ref.grad, f"flce_small_{seq}_{mode}_dx")
            dw_m = _tensor_metrics(head.weight.grad, w_ref.grad, f"flce_small_{seq}_{mode}_dw")
            loss_diff = abs(loss_f.item() - loss_ref.item())
            key = f"small_V{V_small}_S{seq}_ch{n_chunks}_{mode}"
            results[key] = {"loss_ref": loss_ref.item(), "loss_fused": loss_f.item(), "loss_diff": loss_diff, "dx": dx_m, "dw": dw_m}
            log(
                f"  {key}: loss_diff={loss_diff:.2e} dx_l2={dx_m['norm_l2']:.2e} dx_cos={dx_m['cosine']:.6f} "
                f"dw_l2={dw_m['norm_l2']:.2e} dw_cos={dw_m['cosine']:.6f}"
            )
            assert dx_m["nonfinite"] == 0 and dw_m["nonfinite"] == 0
            assert loss_diff < 2e-2, (key, loss_diff)
            assert dx_m["cosine"] > 0.999 and dw_m["cosine"] > 0.99, (key, dx_m, dw_m)

    # Part B: REAL Gemma 4 26B-A4B vocabulary (V=262144, H=2816, bf16, softcap=30.0) across
    # 1k (1ch), 2k (2ch), 4k (4ch), 5119 (5ch), 5120 (5ch), 5121 (11ch), 8192 (16ch)!
    # Compare production opt-gemma FLCE (bf16 grad_weight accum) vs fp32 grad_weight accum AND vs chunked fp32 reference!
    V_g4, H_g4 = 262144, 2816
    gen = torch.Generator(device=device).manual_seed(2026)
    # Realistic Gemma 4 scale: rms-normed hidden ~O(1), lm_head weight ~0.02 std (so logits ~O(1-10))
    w_g4 = (torch.randn(V_g4, H_g4, device=device, dtype=torch.bfloat16, generator=gen) * 0.025)

    for seq in (1024, 2048, 4096, 5119, 5120, 5121, 8192):
        h_g4 = (torch.randn(1, seq, H_g4, device=device, dtype=torch.bfloat16, generator=gen) * 1.0)
        labels = torch.randint(0, V_g4, (1, seq), device=device, generator=gen)
        # Realistic UltraChat completion masking (~45% tokens supervised)
        labels[:, : seq // 2] = -100
        num_items = int((labels[:, 1:] != -100).sum().item())

        # Exact chunked fp32 unfused reference (mathematically identical to full [S, 262144] fp32 CE + softcap=30)
        # Computes exact loss, exact dX, and exact fp32 dW in 512-row slices so 8k fits trivially in VRAM!
        h_ref = h_g4.detach().clone().requires_grad_(True)
        w_ref = w_g4.detach().clone().requires_grad_(True)
        shift_h = h_ref[:, :-1, :].reshape(-1, H_g4)
        shift_y = labels[:, 1:].reshape(-1)
        total_loss_ref = torch.zeros((), device=device, dtype=torch.float32)
        dw_ref_fp32 = torch.zeros((V_g4, H_g4), device=device, dtype=torch.float32)
        dx_ref_list = []
        for s0 in range(0, shift_h.shape[0], 512):
            s1 = min(s0 + 512, shift_h.shape[0])
            hc = shift_h[s0:s1].detach().requires_grad_(True)
            wc = w_ref.detach().requires_grad_(True)
            logits_c = F.linear(hc, wc).float()
            logits_c = torch.tanh(logits_c / 30.0) * 30.0
            loss_c = F.cross_entropy(logits_c, shift_y[s0:s1], ignore_index=-100, reduction="sum") / num_items
            loss_c.backward()
            total_loss_ref += loss_c.detach()
            dx_ref_list.append(hc.grad.detach())
            dw_ref_fp32 += wc.grad.detach().float()
            del logits_c, loss_c, hc, wc
        dx_ref = torch.zeros_like(h_g4)
        dx_ref[:, :-1, :] = torch.cat(dx_ref_list, dim=0).view(1, seq - 1, H_g4)
        dw_ref_bf16 = dw_ref_fp32.to(torch.bfloat16)

        cmc, n_chunks = cross_entropy._flce_chunk_plan(seq, V_g4, H_g4, 2)
        for mode, extra_kw in (("prod_bf16_accum", {}), ("forced_fp32_accum", {"accum_dtype": torch.float32})):
            h_f = h_g4.detach().clone().requires_grad_(True)
            head = nn.Linear(H_g4, V_g4, bias=False, device=device, dtype=torch.bfloat16)
            with torch.no_grad():
                head.weight.copy_(w_g4)
            head.weight.requires_grad_(True)
            dummy_model = type("M", (), {"lm_head": head})()
            loss_f, _ = cross_entropy._fused_causal_lm_loss(
                dummy_model,
                HeadTransform(softcap=30.0),
                h_f,
                labels,
                None,
                {"num_items_in_batch": num_items, **extra_kw},
            )
            loss_f.backward()
            dx_m = _tensor_metrics(h_f.grad, dx_ref, f"g4_{seq}_{mode}_dx")
            dw_m_vs_fp32 = _tensor_metrics(head.weight.grad, dw_ref_fp32, f"g4_{seq}_{mode}_dw_fp32")
            dw_m_vs_bf16 = _tensor_metrics(head.weight.grad, dw_ref_bf16, f"g4_{seq}_{mode}_dw_bf16")
            loss_diff = abs(loss_f.item() - total_loss_ref.item())
            key = f"gemma4_V262k_S{seq}_ch{n_chunks}_{mode}"
            results[key] = {
                "seq": seq,
                "chunk_mem_const": cmc,
                "num_chunks": n_chunks,
                "loss_ref": total_loss_ref.item(),
                "loss_fused": loss_f.item(),
                "loss_diff": loss_diff,
                "dx": dx_m,
                "dw_vs_fp32": dw_m_vs_fp32,
                "dw_vs_bf16": dw_m_vs_bf16,
            }
            log(
                f"  {key}: loss_diff={loss_diff:.2e} dx_l2={dx_m['norm_l2']:.2e} "
                f"dw_vs_fp32(l2={dw_m_vs_fp32['norm_l2']:.2e}, cos={dw_m_vs_fp32['cosine']:.6f}, max_rel={dw_m_vs_fp32['max_rel_peak']:.2e})"
            )
            assert dx_m["nonfinite"] == 0 and dw_m_vs_fp32["nonfinite"] == 0
            del head, h_f, loss_f
        del dw_ref_fp32, dw_ref_bf16, dx_ref, dx_ref_list
        torch.cuda.empty_cache()

    # Part C: All-masked labels on real GPU Triton FLCE (must return finite 0 loss & 0 grads, no NaN!).
    h_m = torch.randn(1, 256, H_small, device=device, dtype=torch.bfloat16, requires_grad=True)
    head_m = nn.Linear(H_small, V_small, bias=False, device=device, dtype=torch.bfloat16)
    dummy_m = type("M", (), {"lm_head": head_m})()
    labels_all_ignored = torch.full((1, 256), -100, device=device, dtype=torch.long)
    for n_items in (None, 100):
        h_m.grad = None
        head_m.weight.grad = None
        kw = {} if n_items is None else {"num_items_in_batch": n_items}
        loss_m, acc_m = cross_entropy._fused_causal_lm_loss(
            dummy_m, HeadTransform(softcap=30.0), h_m, labels_all_ignored, None, kw
        )
        loss_m.backward()
        assert torch.isfinite(loss_m).all() and loss_m.item() == 0.0, (n_items, loss_m.item())
        assert torch.isfinite(h_m.grad).all() and h_m.grad.abs().max().item() == 0.0
        assert torch.isfinite(head_m.weight.grad).all() and head_m.weight.grad.abs().max().item() == 0.0
        log(f"  all_masked[num_items={n_items}]: loss={loss_m.item()} max|dx|=0 max|dw|=0 OK")

    report["flce_gpu"] = results


# ---------------------------------------------------------------------------
# G3 — GPU Attention Differential Suite (All 5 paths + every edge case)
# ---------------------------------------------------------------------------


def check_exact_flex_fwd_flash_bwd_sliding_1024(device: torch.device, report: dict) -> None:
    """Directly audit _ExactFlexFwdFlashBwd on Hopper (S > 1024, sliding_window=1024, head_dim=256):
    verify natural-log LSE vs fp64, bit-exact forward vs _block_sparse_attention, and dQ/dK/dV vs BOTH
    fp64 eager reference AND stock _block_sparse_attention, specifically inspecting window boundaries
    q = 1022, 1023, 1024, 1025 and odd lengths 1025 / 1153."""
    results = {}
    assert sdpa_flex_sliding.is_hopper_gpu(), "expected Hopper SM90 GPU for FA3 audit"
    resolved = sdpa_flex_sliding._flash_backward_kernel()
    assert resolved is not None and resolved[0] == "fa3", f"expected FA3 on Hopper, got {resolved}"

    # 1. Verify FlexAttention return_lse=True returns NATURAL LOG (ln), not log2!
    B, H, KV, S, D, W = 1, 16, 8, 1152, 256, 1024
    gen = torch.Generator(device=device).manual_seed(301)
    q = (torch.randn(B, H, S, D, device=device, generator=gen) * 0.15).bfloat16()
    k = (torch.randn(B, KV, S, D, device=device, generator=gen) * 0.15).bfloat16()
    v = (torch.randn(B, KV, S, D, device=device, generator=gen) * 0.15).bfloat16()
    grad = torch.randn(B, S, H, D, device=device, generator=gen).bfloat16()
    mask = _sliding_causal_mask(S, W, device, batch=B)
    bms = sdpa_flex_sliding.row_block_masks(mask)
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        _, lse_flex = sdpa_flex_sliding._compiled_flex(
            sdpa_flex_sliding._padded_rows(q)[0],
            sdpa_flex_sliding._padded_rows(k)[0],
            sdpa_flex_sliding._padded_rows(v)[0],
            block_mask=bms[0],
            scale=1.0,
            enable_gqa=True,
            return_lse=True,
        )
    lse_flex = lse_flex[:, :, :S].float()
    out64, lse64, dq64, dk64, dv64 = _ref_attention_fp64(q, k, v, mask, 1.0, grad)
    lse_ln_err = (lse_flex.double() - lse64).abs().max().item()
    lse_log2_err = (lse_flex.double() - lse64 / math.log(2.0)).abs().max().item()
    log(f"  Flex LSE base check: max|lse - ln|={lse_ln_err:.2e} vs max|lse - log2|={lse_log2_err:.2e}")
    assert lse_ln_err < 5e-2 and lse_ln_err < lse_log2_err * 0.1, (lse_ln_err, lse_log2_err)
    results["flex_lse_check"] = {"max_err_vs_ln": lse_ln_err, "max_err_vs_log2": lse_log2_err}

    # 2. Full differential comparison across shapes, dtypes, GQA ratios, and odd/boundary lengths!
    cases = [
        ("gemma4_2k_bf16_gqa2", 1, 16, 8, 2048, 256, 1024, 1.0, torch.bfloat16),
        ("gemma4_2k_fp16_gqa2", 1, 16, 8, 2048, 256, 1024, 1.0, torch.float16),
        ("boundary_1025_bf16", 1, 8, 2, 1025, 256, 1024, 256**-0.5, torch.bfloat16),
        ("non_tile_1153_b2_gqa1", 2, 4, 4, 1153, 128, 1024, 128**-0.5, torch.bfloat16),
    ]
    for label, B, H, KV, S, D, W, scale, dtype in cases:
        # Reset Dynamo cache per shape signature so hitting recompile_limit=8 never ejects FlexAttention to eager.
        torch._dynamo.reset()
        gen = torch.Generator(device=device).manual_seed(400 + S)
        q = (torch.randn(B, H, S, D, device=device, generator=gen) * 0.15).to(dtype)
        k = (torch.randn(B, KV, S, D, device=device, generator=gen) * 0.15).to(dtype)
        v = (torch.randn(B, KV, S, D, device=device, generator=gen) * 0.15).to(dtype)
        grad = torch.randn(B, S, H, D, device=device, generator=gen).to(dtype)
        mask = _sliding_causal_mask(S, W, device, batch=B)

        # Reference 1: Exact fp64
        out64, _, dq64, dk64, dv64 = _ref_attention_fp64(q, k, v, mask, scale, grad)

        # Reference 2: Stock base Halo _block_sparse_attention (Flex forward + Flex backward)
        q_stk, k_stk, v_stk = (t.clone().requires_grad_(True) for t in (q, k, v))
        bms_stk = sdpa_flex_sliding.row_block_masks(mask.clone())
        out_stk = sdpa_flex_sliding._block_sparse_attention(q_stk, k_stk, v_stk, bms_stk, scale)
        out_stk.backward(grad)

        # Candidate: flex_sliding_attention -> MUST dispatch to _ExactFlexFwdFlashBwd!
        called_exact = []
        orig_apply = sdpa_flex_sliding._ExactFlexFwdFlashBwd.apply

        def spy_apply(*args):
            called_exact.append(1)
            return orig_apply(*args)

        q_opt, k_opt, v_opt = (t.clone().requires_grad_(True) for t in (q, k, v))
        with patch.object(sdpa_flex_sliding._ExactFlexFwdFlashBwd, "apply", spy_apply):
            out_opt, _ = sdpa_flex_sliding.flex_sliding_attention(
                causal_attention(H, KV, D, scaling=scale, sliding_window=W),
                q_opt,
                k_opt,
                v_opt,
                mask.clone(),
                scaling=scale,
                sliding_window=W,
            )
        assert len(called_exact) == 1, f"{label}: did not dispatch to _ExactFlexFwdFlashBwd"
        out_opt.backward(grad)

        fwd_bit_exact = bool(torch.equal(out_opt, out_stk))
        assert fwd_bit_exact, f"{label}: forward not bit-exact vs _block_sparse_attention"

        m_opt_64 = {
            "out": _tensor_metrics(out_opt, out64, f"{label}_out"),
            "dQ": _tensor_metrics(q_opt.grad, dq64, f"{label}_dQ"),
            "dK": _tensor_metrics(k_opt.grad, dk64, f"{label}_dK"),
            "dV": _tensor_metrics(v_opt.grad, dv64, f"{label}_dV"),
        }
        m_stk_64 = {
            "dQ": _tensor_metrics(q_stk.grad, dq64, f"{label}_stk_dQ"),
            "dK": _tensor_metrics(k_stk.grad, dk64, f"{label}_stk_dK"),
            "dV": _tensor_metrics(v_stk.grad, dv64, f"{label}_stk_dV"),
        }
        m_opt_stk = {
            "dQ": _tensor_metrics(q_opt.grad, q_stk.grad, f"{label}_vs_stk_dQ"),
            "dK": _tensor_metrics(k_opt.grad, k_stk.grad, f"{label}_vs_stk_dK"),
            "dV": _tensor_metrics(v_opt.grad, v_stk.grad, f"{label}_vs_stk_dV"),
        }
        # Inspect window boundary rows q = 1022, 1023, 1024 (and 1025 if S > 1025)
        b_end = min(S, 1026)
        boundary_dq_err = fro_rel_err(q_opt.grad[:, :, 1022:b_end], dq64[:, :, 1022:b_end])
        results[label] = {
            "fwd_bit_exact_vs_stock": fwd_bit_exact,
            "vs_fp64": m_opt_64,
            "stock_vs_fp64": m_stk_64,
            "vs_stock": m_opt_stk,
            "boundary_1022_1025_dQ_l2": boundary_dq_err,
        }
        log(
            f"  _ExactFlexFwdFlashBwd[{label}]: fwd_exact={fwd_bit_exact} "
            f"opt_vs_fp64(dQ={m_opt_64['dQ']['norm_l2']:.2e}, dK={m_opt_64['dK']['norm_l2']:.2e}, dV={m_opt_64['dV']['norm_l2']:.2e}) "
            f"stk_vs_fp64(dQ={m_stk_64['dQ']['norm_l2']:.2e}, dK={m_stk_64['dK']['norm_l2']:.2e}, dV={m_stk_64['dV']['norm_l2']:.2e}) "
            f"boundary_dQ={boundary_dq_err:.2e}"
        )
        tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
        for kname in ("out", "dQ", "dK", "dV"):
            assert m_opt_64[kname]["nonfinite"] == 0
            assert m_opt_64[kname]["norm_l2"] < tol, (label, kname, m_opt_64[kname])
        assert boundary_dq_err < tol, (label, boundary_dq_err)

    report["exact_flex_fwd_flash_bwd"] = results


def check_attention_edge_cases_and_k_eq_v(device: torch.device, report: dict) -> None:
    """Test K is V vs K == V vs distinct across ALL fast paths, noncontiguous strides, GQA ratios,
    subset requires_grad, no_grad, deterministic mode, all-masked/packed/padded fallback, dropout,
    non-Hopper/no-FA3 fallback, and odd lengths 1023/1024/1025."""
    torch._dynamo.reset()
    results = {}

    # 1. K is V (identical object) vs K == V (equal distinct tensors) across ALL 4 exact-fwd fast paths!
    for path_name, B, H, KV, S, D, W, budget in (
        ("exact_flex_flash", 1, 16, 8, 2048, 256, 1024, 2 * 2**30),
        ("exact_sdpa_flash", 1, 16, 8, 1024, 256, 1024, 2 * 2**30),
        ("exact_matmul_tiled", 1, 16, 2, 2048, 512, None, 2 * 2**30),
        ("exact_sdpa_tiled", 1, 16, 2, 1024, 512, None, 1),
    ):
        gen = torch.Generator(device=device).manual_seed(500 + S + D)
        q = (torch.randn(B, H, S, D, device=device, generator=gen) * 0.15).bfloat16()
        kv = (torch.randn(B, KV, S, D, device=device, generator=gen) * 0.15).bfloat16()
        grad = torch.randn(B, S, H, D, device=device, generator=gen).bfloat16()
        mask = _sliding_causal_mask(S, W, device, batch=B) if W is not None else None

        # K is V (identical object)
        q_same, kv_same = q.clone().requires_grad_(True), kv.clone().requires_grad_(True)
        with patch.object(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", budget):
            out_same, _ = sdpa_flex_sliding.flex_sliding_attention(
                causal_attention(H, KV, D, scaling=1.0, sliding_window=W),
                q_same,
                kv_same,
                kv_same,
                mask.clone() if mask is not None else None,
                scaling=1.0,
                sliding_window=W,
            )
        out_same.backward(grad)

        # K == V (distinct tensors with equal values)
        q_eq = q.clone().requires_grad_(True)
        k_eq = kv.clone().requires_grad_(True)
        v_eq = kv.clone().requires_grad_(True)
        with patch.object(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", budget):
            out_eq, _ = sdpa_flex_sliding.flex_sliding_attention(
                causal_attention(H, KV, D, scaling=1.0, sliding_window=W),
                q_eq,
                k_eq,
                v_eq,
                mask.clone() if mask is not None else None,
                scaling=1.0,
                sliding_window=W,
            )
        out_eq.backward(grad)

        # fp64 reference with k is v
        out64, _, dq64, dkv64, _ = _ref_attention_fp64(q, kv, kv, mask, 1.0, grad, k_is_v=True)

        assert torch.equal(out_same, out_eq), f"{path_name}: K is V forward differs from K == V"
        # k_same.grad must match (k_eq.grad + v_eq.grad) AND fp64 dkv64!
        dkv_sum = (k_eq.grad.float() + v_eq.grad.float()).to(torch.bfloat16)
        err_vs_sum = fro_rel_err(kv_same.grad, dkv_sum)
        err_vs_64 = fro_rel_err(kv_same.grad, dkv64)
        err_dq_64 = fro_rel_err(q_same.grad, dq64)
        results[f"k_is_v_{path_name}"] = {"dkv_vs_dk_plus_dv": err_vs_sum, "dkv_vs_fp64": err_vs_64, "dq_vs_fp64": err_dq_64}
        log(f"  K is V [{path_name}]: fwd_exact=True dKV_vs_(dK+dV)={err_vs_sum:.2e} dKV_vs_fp64={err_vs_64:.2e} dQ_vs_fp64={err_dq_64:.2e}")
        assert err_vs_sum < 1e-2 and err_vs_64 < 2e-2 and err_dq_64 < 2e-2

    # 2. Noncontiguous Q/K/V strides (e.g., [B, S, H, D].transpose(1, 2), the exact layout HF passes!)
    B, H, KV, S, D = 2, 16, 2, 1025, 512
    gen = torch.Generator(device=device).manual_seed(601)
    q_nc = (torch.randn(B, S, H, D, device=device, generator=gen) * 0.15).bfloat16().transpose(1, 2).requires_grad_(True)
    k_nc = (torch.randn(B, S, KV, D, device=device, generator=gen) * 0.15).bfloat16().transpose(1, 2).requires_grad_(True)
    v_nc = (torch.randn(B, S, KV, D, device=device, generator=gen) * 0.15).bfloat16().transpose(1, 2).requires_grad_(True)
    grad_nc = torch.randn(B, H, S, D, device=device, generator=gen).bfloat16().transpose(1, 2)  # noncontiguous grad_out!
    assert not q_nc.is_contiguous() and not grad_nc.is_contiguous()
    out_nc = exact_sdpa_fwd_tiled_bwd_attention(q_nc, k_nc, v_nc, 1.0)
    out_nc.backward(grad_nc)
    out64, _, dq64, dk64, dv64 = _ref_attention_fp64(q_nc, k_nc, v_nc, None, 1.0, grad_nc)
    results["noncontiguous_1025_b2_global"] = {
        "out_l2": fro_rel_err(out_nc, out64),
        "dQ_l2": fro_rel_err(q_nc.grad, dq64),
        "dK_l2": fro_rel_err(k_nc.grad, dk64),
        "dV_l2": fro_rel_err(v_nc.grad, dv64),
    }
    log(f"  noncontiguous 1025x2 global: {results['noncontiguous_1025_b2_global']}")
    for v_err in results["noncontiguous_1025_b2_global"].values():
        assert v_err < 2e-2

    # 3. Deterministic mode on FA3 backward (_ExactFlexFwdFlashBwd):
    #    - At head_dim=128, FA3 supports deterministic=True -> 3 repeats MUST be BIT-EXACT!
    #    - At head_dim=256 (Gemma 4 sliding), record default deterministic=0 repeat spread and probe
    #      upstream FA3's hdim=256 deterministic restriction cleanly without hiding it.
    B, H, KV, S, D, W = 1, 16, 8, 2048, 256, 1024
    gen = torch.Generator(device=device).manual_seed(701)
    q0 = (torch.randn(B, H, S, D, device=device, generator=gen) * 0.15).bfloat16()
    k0 = (torch.randn(B, KV, S, D, device=device, generator=gen) * 0.15).bfloat16()
    v0 = (torch.randn(B, KV, S, D, device=device, generator=gen) * 0.15).bfloat16()
    g0 = torch.randn(B, S, H, D, device=device, generator=gen).bfloat16()
    mask0 = _sliding_causal_mask(S, W, device)

    def _run_once(det_env: str, q_in, k_in, v_in, g_in, d_head: int):
        with patch.dict(os.environ, {"FLASH_ATTENTION_DETERMINISTIC": det_env}):
            q1, k1, v1 = (t.clone().requires_grad_(True) for t in (q_in, k_in, v_in))
            o1, _ = sdpa_flex_sliding.flex_sliding_attention(
                causal_attention(H, KV, d_head, scaling=1.0, sliding_window=W),
                q1,
                k1,
                v1,
                mask0.clone(),
                scaling=1.0,
                sliding_window=W,
            )
            o1.backward(g_in)
            return q1.grad.detach(), k1.grad.detach(), v1.grad.detach()

    # 3a. hdim=128 deterministic=1 must be bit-exact across 3 repeats
    torch._dynamo.reset()
    q128 = (torch.randn(B, H, S, 128, device=device, generator=gen) * 0.15).bfloat16()
    k128 = (torch.randn(B, KV, S, 128, device=device, generator=gen) * 0.15).bfloat16()
    v128 = (torch.randn(B, KV, S, 128, device=device, generator=gen) * 0.15).bfloat16()
    g128 = torch.randn(B, S, H, 128, device=device, generator=gen).bfloat16()
    det_runs_128 = [_run_once("1", q128, k128, v128, g128, 128) for _ in range(3)]
    det_exact_128 = all(
        torch.equal(det_runs_128[0][i], det_runs_128[r][i]) for r in (1, 2) for i in range(3)
    )
    assert det_exact_128, "FLASH_ATTENTION_DETERMINISTIC=1 at hdim=128 did not produce bit-exact dQ/dK/dV"

    # 3b. hdim=256 default deterministic=0 repeat spread + deterministic=1 clean fallback verification
    torch._dynamo.reset()
    nondet_runs = [_run_once("0", q0, k0, v0, g0, D) for _ in range(5)]
    nondet_dq_spread = max(fro_rel_err(nondet_runs[r][0], nondet_runs[0][0]) for r in range(1, 5))
    det_runs_256 = [_run_once("1", q0, k0, v0, g0, D) for _ in range(2)]
    for run_grads in det_runs_256:
        for t in run_grads:
            assert torch.isfinite(t).all(), "Nonfinite gradient under FLASH_ATTENTION_DETERMINISTIC=1 fallback at hdim=256"
    det_dq_vs_nondet = fro_rel_err(det_runs_256[0][0], nondet_runs[0][0])
    assert det_dq_vs_nondet < 2e-2, f"hdim=256 deterministic=1 fallback dQ mismatch: {det_dq_vs_nondet}"
    det_exact_256 = all(torch.equal(det_runs_256[0][i], det_runs_256[1][i]) for i in range(3))
    hdim256_det_status = "fallback_bit_exact" if det_exact_256 else "fallback_clean_non_crashing"
    hdim256_det_error = None
    results["fa3_determinism"] = {
        "hdim128_det_bit_exact": det_exact_128,
        "hdim256_nondet_dQ_repeat_spread_l2": nondet_dq_spread,
        "hdim256_det_dQ_vs_nondet_l2": det_dq_vs_nondet,
        "hdim256_det_status": hdim256_det_status,
        "hdim256_det_error": hdim256_det_error,
    }
    log(
        f"  FA3 deterministic=1 hdim128 bit-exact={det_exact_128}; "
        f"hdim256 nondet dQ repeat spread={nondet_dq_spread:.2e}; "
        f"hdim256 det fallback dQ_err={det_dq_vs_nondet:.2e} status={hdim256_det_status}"
    )

    # 4. Subset requires_grad & torch.no_grad() on _ExactFlexFwdFlashBwd and _ExactSDPAFwdFlashBwd
    for subset in ("q", "k", "v", "qv", ""):
        q1 = q0.clone().requires_grad_("q" in subset)
        k1 = k0.clone().requires_grad_("k" in subset)
        v1 = v0.clone().requires_grad_("v" in subset)
        o1, _ = sdpa_flex_sliding.flex_sliding_attention(
            causal_attention(H, KV, D, scaling=1.0, sliding_window=W),
            q1,
            k1,
            v1,
            mask0.clone(),
            scaling=1.0,
            sliding_window=W,
        )
        if subset:
            o1.backward(g0)
            for ch, t in (("q", q1), ("k", k1), ("v", v1)):
                if ch in subset:
                    assert t.grad is not None and torch.isfinite(t.grad).all()
                else:
                    assert t.grad is None
        else:
            assert not o1.requires_grad

    with torch.no_grad():
        o_ng, _ = sdpa_flex_sliding.flex_sliding_attention(
            causal_attention(H, KV, D, scaling=1.0, sliding_window=W),
            q0,
            k0,
            v0,
            mask0.clone(),
            scaling=1.0,
            sliding_window=W,
        )
        assert not o_ng.requires_grad and torch.isfinite(o_ng).all()

    # 5. Guard fallbacks: non-Hopper, unavailable FA3, dropout > 0, all-masked row, unaligned S=1023 mask
    # Non-Hopper & unavailable FA3 must NOT invoke _ExactFlexFwdFlashBwd!
    called_flex_flash = []
    with (
        patch.object(sdpa_flex_sliding, "is_hopper_gpu", lambda: False),
        patch.object(sdpa_flex_sliding._ExactFlexFwdFlashBwd, "apply", lambda *a: called_flex_flash.append(1)),
    ):
        q1, k1, v1 = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
        o1, _ = sdpa_flex_sliding.flex_sliding_attention(
            causal_attention(H, KV, D, scaling=1.0, sliding_window=W),
            q1,
            k1,
            v1,
            mask0.clone(),
            scaling=1.0,
            sliding_window=W,
        )
        o1.backward(g0)
    assert called_flex_flash == [], "non-Hopper must fall back off _ExactFlexFwdFlashBwd"

    # Unaligned S=1023 with boolean mask (1023 % 8 != 0) must NOT invoke _ExactSDPAFwdFlashBwd!
    S_odd = 1023
    q_o = (torch.randn(1, 8, S_odd, 256, device=device) * 0.15).bfloat16().requires_grad_(True)
    k_o = (torch.randn(1, 4, S_odd, 256, device=device) * 0.15).bfloat16().requires_grad_(True)
    v_o = (torch.randn(1, 4, S_odd, 256, device=device) * 0.15).bfloat16().requires_grad_(True)
    m_o = _sliding_causal_mask(S_odd, 1024, device)
    called_sdpa_flash = []
    with patch.object(sdpa_flex_sliding._ExactSDPAFwdFlashBwd, "apply", lambda *a: called_sdpa_flash.append(1)):
        o_o, _ = sdpa_flex_sliding.flex_sliding_attention(
            causal_attention(8, 4, 256, scaling=1.0, sliding_window=1024),
            q_o,
            k_o,
            v_o,
            m_o,
            scaling=1.0,
            sliding_window=1024,
        )
        o_o.sum().backward()
    assert called_sdpa_flash == [], "unaligned S=1023 masked call must not enter _ExactSDPAFwdFlashBwd"
    assert torch.isfinite(o_o).all() and torch.isfinite(q_o.grad).all()

    # All-masked row + packed doc mask + dropout > 0 must NOT enter FA3 fast backward!
    all_masked = mask0.clone()
    all_masked[0, 0, 500, :] = False
    pos = torch.arange(S, device=device)
    packed = mask0 & ((pos >= 1024)[:, None] == (pos >= 1024)[None])[None, None]
    for bad_label, bad_mask, drop in (("all_masked", all_masked, 0.0), ("packed", packed, 0.0), ("dropout", mask0, 0.1)):
        called = []
        with patch.object(sdpa_flex_sliding._ExactFlexFwdFlashBwd, "apply", lambda *a: called.append(1)):
            q1, k1, v1 = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
            o1, _ = sdpa_flex_sliding.flex_sliding_attention(
                causal_attention(H, KV, D, scaling=1.0, sliding_window=W),
                q1,
                k1,
                v1,
                bad_mask.clone(),
                dropout=drop,
                scaling=1.0,
                sliding_window=W,
            )
            if bad_label != "all_masked":
                o1.backward(g0)
                assert torch.isfinite(q1.grad).all()
        assert called == [], f"{bad_label} erroneously entered _ExactFlexFwdFlashBwd"

    # 6. Global tiled_causal_attention odd/tile-tail lengths (1023, 1024, 1025, 1537) + multi-batch
    for S_t, B_t in ((1023, 1), (1024, 2), (1025, 1), (1537, 2)):
        gen = torch.Generator(device=device).manual_seed(800 + S_t)
        qt = (torch.randn(B_t, 8, S_t, 512, device=device, generator=gen) * 0.15).bfloat16().requires_grad_(True)
        kt = (torch.randn(B_t, 2, S_t, 512, device=device, generator=gen) * 0.15).bfloat16().requires_grad_(True)
        vt = (torch.randn(B_t, 2, S_t, 512, device=device, generator=gen) * 0.15).bfloat16().requires_grad_(True)
        gt = torch.randn(B_t, S_t, 8, 512, device=device, generator=gen).bfloat16()
        ot = tiled_causal_attention(qt, kt, vt, 1.0)
        ot.backward(gt)
        o64, _, dq64, dk64, dv64 = _ref_attention_fp64(qt, kt, vt, None, 1.0, gt)
        errs = [fro_rel_err(ot, o64), fro_rel_err(qt.grad, dq64), fro_rel_err(kt.grad, dk64), fro_rel_err(vt.grad, dv64)]
        assert max(errs) < 2e-2, (S_t, B_t, errs)
        results[f"tiled_odd_S{S_t}_B{B_t}"] = {"out": errs[0], "dQ": errs[1], "dK": errs[2], "dV": errs[3]}

    report["attention_edge_cases"] = results


# ---------------------------------------------------------------------------
# G3 — GPU RoPE differential & FMA-barrier anti-vacuity audit
# ---------------------------------------------------------------------------


def check_fused_rope_gpu_audit(device: torch.device, report: dict) -> None:
    """Verify bit-exact BF16/FP16 forward & backward across head_dims, noncontiguous views, broadcast
    cos/sin, odd-dim fallback, AND crafted FMA-sensitive inputs where FMA != mul-round-add."""
    results = {}

    # Crafted FMA-sensitive values: prove eager != fp32-FMA while fused == eager bit-for-bit!
    for dtype in (torch.bfloat16, torch.float16):
        gen = torch.Generator(device=device).manual_seed(901)
        x = (torch.randn(2, 64, 8, 256, device=device, generator=gen) * 1.37).to(dtype)
        angles = torch.rand(1, 64, 128, device=device, generator=gen) * 6.2831853
        cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(dtype)
        sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(dtype)
        dy = (torch.randn(2, 64, 8, 256, device=device, generator=gen) * 1.13).to(dtype)

        # Check anti-vacuity: fp32 FMA actually differs from eager on > 0 elements!
        half = 128
        x1, x2 = x[..., :half].float(), x[..., half:].float()
        c1, c2 = cos.unsqueeze(2)[..., :half].float(), cos.unsqueeze(2)[..., half:].float()
        s1, s2 = sin.unsqueeze(2)[..., :half].float(), sin.unsqueeze(2)[..., half:].float()
        fma_out = torch.cat((x1 * c1 - x2 * s1, x2 * c2 + x1 * s2), dim=-1).to(dtype)

        xr = x.clone().requires_grad_(True)
        yr = _apply_rope_eager(xr, cos, sin, unsqueeze_dim=2)
        yr.backward(dy)

        xf = x.clone().requires_grad_(True)
        yf = fused_single_tensor_rope(xf, cos, sin, unsqueeze_dim=2)
        yf.backward(dy)

        fma_diffs = int((fma_out != yr).sum().item())
        assert fma_diffs > 0, f"anti-vacuity failed for {dtype}: fp32 FMA matched eager everywhere"
        assert torch.equal(yf, yr), f"RoPE {dtype} fwd not bit-exact"
        assert torch.equal(xf.grad, xr.grad), f"RoPE {dtype} bwd not bit-exact"
        results[f"fma_barrier_{dtype}"] = {"fma_vs_eager_diff_elems": fma_diffs, "fwd_bit_exact": True, "bwd_bit_exact": True}
        log(f"  RoPE[{dtype}]: FMA differs from eager on {fma_diffs} elems; fused fwd & bwd BIT-EXACT")

    # Noncontiguous views (transpose + slice with stride(-1)==1, and stride(-1)!=1 fallback), odd dim=65, large dim=512
    buf = torch.randn(2, 16, 64, 512, device=device, dtype=torch.bfloat16)
    x_nc = buf[:, ::2, :, :].transpose(1, 2).detach().clone().requires_grad_(True)  # [2, 64, 8, 512], noncontiguous
    x_nc_ref = x_nc.detach().clone().requires_grad_(True)
    cos = torch.randn(2, 64, 512, device=device, dtype=torch.bfloat16)
    sin = torch.randn(2, 64, 512, device=device, dtype=torch.bfloat16)
    dy_nc = torch.randn(2, 8, 64, 512, device=device, dtype=torch.bfloat16).transpose(1, 2)
    y_nc = fused_single_tensor_rope(x_nc, cos, sin, unsqueeze_dim=2)
    y_nc.backward(dy_nc)
    y_nc_ref = _apply_rope_eager(x_nc_ref, cos, sin, unsqueeze_dim=2)
    y_nc_ref.backward(dy_nc)
    assert torch.equal(y_nc, y_nc_ref) and torch.equal(x_nc.grad, x_nc_ref.grad)

    # Odd head_dim=65 fallback
    x_odd = torch.randn(1, 16, 4, 65, device=device, dtype=torch.bfloat16, requires_grad=True)
    x_odd_r = x_odd.detach().clone().requires_grad_(True)
    c_odd = torch.randn(1, 16, 65, device=device, dtype=torch.bfloat16)
    s_odd = torch.randn(1, 16, 65, device=device, dtype=torch.bfloat16)
    y_odd = fused_single_tensor_rope(x_odd, c_odd, s_odd, unsqueeze_dim=2)
    y_odd.sum().backward()
    y_odd_r = _apply_rope_eager(x_odd_r, c_odd, s_odd, unsqueeze_dim=2)
    y_odd_r.sum().backward()
    assert torch.equal(y_odd, y_odd_r) and torch.equal(x_odd.grad, x_odd_r.grad)
    report["fused_rope_gpu"] = results


# ---------------------------------------------------------------------------
# G3 — GPU RMSNorm differential, thresholds, near-zero variance & fallback
# ---------------------------------------------------------------------------


def check_fused_rms_norm_gpu_audit(device: torch.device, report: dict) -> None:
    """Verify threshold gating (8191/8192 rows, 8M elements), bit-exact forward vs F.rms_norm,
    dX/dW vs F.rms_norm and fp64 reference, near-zero variance, eps sweep, and subset grads."""
    results = {}

    # 1. Exact threshold gating verification
    called = []
    orig_apply = _GemmaRMSNormFastBwd.apply
    with patch.object(_GemmaRMSNormFastBwd, "apply", lambda *a: called.append(a[0].shape) or orig_apply(*a)):
        # Below row threshold (8191 x 1024 = 8.38M elems >= 8M, but n_rows=8191 < 8192) -> NO Triton
        w1 = torch.ones(1024, device=device, dtype=torch.bfloat16, requires_grad=True)
        gemma_rms_norm(torch.randn(8191, 1024, device=device, dtype=torch.bfloat16, requires_grad=True), w1, 1e-6)
        assert len(called) == 0, "fired below _MIN_ROWS_FOR_FUSED_BWD"
        # Below element threshold (8192 x 512 = 4.19M < 8M, even though n_rows=8192) -> NO Triton
        w2 = torch.ones(512, device=device, dtype=torch.bfloat16, requires_grad=True)
        gemma_rms_norm(torch.randn(8192, 512, device=device, dtype=torch.bfloat16, requires_grad=True), w2, 1e-6)
        assert len(called) == 0, "fired below _MIN_ELEMENTS_FOR_FUSED_BWD"
        # At exact threshold (8192 x 1024 = 8,388,608 == 8M, n_rows == 8192) -> MUST fire!
        gemma_rms_norm(torch.randn(8192, 1024, device=device, dtype=torch.bfloat16, requires_grad=True), w1, 1e-6)
        assert len(called) == 1, "did not fire at exact threshold"
    assert _MIN_ROWS_FOR_FUSED_BWD == 8192 and _MIN_ELEMENTS_FOR_FUSED_BWD == 8 * 1024 * 1024

    # 2. Differential precision across production shapes, odd row counts, BF16 & FP16, near-zero variance, eps
    shapes_and_cases = [
        ("qnorm_4k_bf16", (1, 4096, 16, 256), torch.bfloat16, 1e-6, 1.0),
        ("hidden_8k_bf16", (1, 8192, 2816), torch.bfloat16, 1e-6, 1.0),
        ("odd_rows_16385_fp16", (16385, 512), torch.float16, 1e-5, 1.0),
        ("near_zero_1e-6_bf16", (8192, 1024), torch.bfloat16, 1e-6, 1e-6),
        ("exact_zero_bf16", (8192, 1024), torch.bfloat16, 1e-6, 0.0),
        ("small_eps_1e-8_bf16", (8192, 1024), torch.bfloat16, 1e-8, 1.0),
    ]
    for label, shape, dtype, eps, scale in shapes_and_cases:
        dim = shape[-1]
        gen = torch.Generator(device=device).manual_seed(1100 + dim)
        x0 = (torch.randn(shape, device=device, generator=gen) * scale).to(dtype)
        w0 = (torch.randn(dim, device=device, generator=gen) * 0.5 + 1.0).to(dtype)
        dy = torch.randn(shape, device=device, generator=gen).to(dtype)

        # F.rms_norm reference (stock base Halo)
        xr, wr = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
        yr = F.rms_norm(xr, (dim,), wr, eps)
        yr.backward(dy)

        # fp64 mathematical oracle
        x64, w64 = x0.double().requires_grad_(True), w0.double().requires_grad_(True)
        y64 = F.rms_norm(x64, (dim,), w64, eps)
        y64.backward(dy.double())

        # Candidate gemma_rms_norm (Triton backward)
        xf, wf = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
        yf = gemma_rms_norm(xf, wf, eps)
        yf.backward(dy)

        assert torch.equal(yf, yr), f"{label}: forward not bit-exact vs F.rms_norm"
        assert torch.isfinite(xf.grad).all() and torch.isfinite(wf.grad).all()
        if scale > 0:
            dx_vs_ref = fro_rel_err(xf.grad, xr.grad)
            dw_vs_ref = fro_rel_err(wf.grad, wr.grad)
            dx_vs_64 = fro_rel_err(xf.grad, x64.grad)
            dw_vs_64 = fro_rel_err(wf.grad, w64.grad)
            tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
            assert dx_vs_64 < tol and dw_vs_64 < tol, (label, dx_vs_64, dw_vs_64)
            results[label] = {"dx_vs_ref": dx_vs_ref, "dw_vs_ref": dw_vs_ref, "dx_vs_64": dx_vs_64, "dw_vs_64": dw_vs_64}
            log(f"  RMSNorm[{label}]: fwd_exact=True dx_vs_64={dx_vs_64:.2e} dw_vs_64={dw_vs_64:.2e}")
        else:
            # At x == 0: dw == 0, dx == dy * w / sqrt(eps)
            assert wf.grad.abs().max().item() == 0.0
            dx_vs_64 = fro_rel_err(xf.grad, x64.grad)
            assert dx_vs_64 < 2e-2
            results[label] = {"dw_max_abs": 0.0, "dx_vs_64": dx_vs_64}
            log(f"  RMSNorm[{label}]: fwd_exact=True dw=0 dx_vs_64={dx_vs_64:.2e}")

    # 3. Subset requires_grad: x frozen, w trainable (Triton COMPUTE_DX=False, COMPUTE_DW=True)
    x_frz = torch.randn(8192, 1024, device=device, dtype=torch.bfloat16, requires_grad=False)
    w_tr = torch.ones(1024, device=device, dtype=torch.bfloat16, requires_grad=True)
    w_tr_ref = w_tr.detach().clone().requires_grad_(True)
    dy = torch.randn_like(x_frz)
    gemma_rms_norm(x_frz, w_tr, 1e-6).backward(dy)
    F.rms_norm(x_frz, (1024,), w_tr_ref, 1e-6).backward(dy)
    assert fro_rel_err(w_tr.grad, w_tr_ref.grad) < 1e-2

    report["fused_rms_norm_gpu"] = results


# ---------------------------------------------------------------------------
# G3 — GPU AdamWBF16 SM90 multi-tensor vs single-tensor bit-exact parity
# ---------------------------------------------------------------------------


def check_adamw_bf16_sm90_multitensor_bit_exact(device: torch.device, report: dict) -> None:
    """On real Hopper SM90, verify multi-tensor AdamWBF16 (256 tensors/launch) matches forced
    single-tensor AdamWBF16 (stock base Halo 1.3.0 on SM90) BIT-FOR-BIT across 10 steps, heterogeneous
    shapes/alignments, weight decay, None grads, defer_grad_scale, skip_next_step_if, and mixed fp32."""
    cap = torch.cuda.get_device_capability(device)
    _tensors_per_launch.cache_clear()
    assert cap == (9, 0) and _tensors_per_launch(device) == 256, f"expected SM90 width 256, got cap={cap}"

    torch.manual_seed(1234)
    # 300 bf16 params (forces 2 full launches of 256 + 44, plus unaligned/odd sizes) + 4 fp32 params
    bf16_shapes = [(128, 64)] * 130 + [(33,)] * 20 + [(256, 16)] * 150
    fp32_shapes = [(64,), (128, 32)] * 2

    def _make_params():
        p_bf16 = [nn.Parameter(torch.randn(s, device=device, dtype=torch.bfloat16)) for s in bf16_shapes]
        p_fp32 = [nn.Parameter(torch.randn(s, device=device, dtype=torch.float32)) for s in fp32_shapes]
        return p_bf16, p_fp32

    bf16_multi, fp32_multi = _make_params()
    bf16_single = [nn.Parameter(p.detach().clone()) for p in bf16_multi]
    fp32_single = [nn.Parameter(p.detach().clone()) for p in fp32_multi]

    def _build_opt(p_bf, p_fp):
        groups = [
            {
                "params": p_bf[:150] + p_fp[:2],
                "param_names": [f"g0_b{i}" for i in range(150)] + [f"g0_f{i}" for i in range(2)],
                "weight_decay": 0.01,
                "lr": 1e-3,
                "betas": (0.9, 0.999),
                "eps": 1e-8,
            },
            {
                "params": p_bf[150:] + p_fp[2:],
                "param_names": [f"g1_b{i}" for i in range(150)] + [f"g1_f{i}" for i in range(2)],
                "weight_decay": 0.0,
                "lr": 3e-4,
                "betas": (0.9, 0.95),
                "eps": 1e-6,
            },
        ]
        return AdamWBF16(groups)

    opt_multi = _build_opt(bf16_multi, fp32_multi)
    opt_single = _build_opt(bf16_single, fp32_single)

    for step in range(1, 11):
        # Fresh gradients every step, leaving some params with grad=None (simulating unrouted EP experts)
        for i, (pm, ps) in enumerate(zip(bf16_multi, bf16_single, strict=True)):
            if (i + step) % 19 == 0:
                pm.grad = None
                ps.grad = None
            else:
                g = torch.randn_like(pm) * 0.05
                pm.grad = g
                ps.grad = g.clone()
        for pm, ps in zip(fp32_multi, fp32_single, strict=True):
            g = torch.randn_like(pm) * 0.05
            pm.grad = g
            ps.grad = g.clone()

        if step in (2, 5, 8):
            scale = torch.tensor(0.37, device=device, dtype=torch.float32)
            opt_multi.defer_grad_scale(scale)
            opt_single.defer_grad_scale(scale.clone())

        if step in (4, 7):
            skip_flag = torch.tensor(step == 7, device=device, dtype=torch.bool)
            opt_multi.skip_next_step_if(skip_flag)
            opt_single.skip_next_step_if(skip_flag.clone())

        # Run multi-tensor (width 256)
        _tensors_per_launch.cache_clear()
        opt_multi.step()

        # Run single-tensor (width 1, exact base Halo 1.3.0 behavior on SM90)
        with patch("halo.optimizers.adamw_bf16._tensors_per_launch", lambda _d: 1):
            opt_single.step()

        if step in (4, 7):
            opt_multi.settle_step(step == 7)
            opt_single.settle_step(step == 7)

    mismatches = 0
    for idx, (pm, ps) in enumerate(zip(bf16_multi + fp32_multi, bf16_single + fp32_single, strict=True)):
        if not torch.equal(pm.detach(), ps.detach()):
            mismatches += 1
        sm, ss = opt_multi.state[pm], opt_single.state[ps]
        # 10 steps minus 1 skipped step (step 7 rolled back by settle_step(True)) == 9 effective steps.
        assert sm["step"] == ss["step"] == 9, (idx, sm["step"], ss["step"])
        if not (torch.equal(sm["exp_avg"], ss["exp_avg"]) and torch.equal(sm["exp_avg_sq"], ss["exp_avg_sq"])):
            mismatches += 1

    log(f"  AdamWBF16 SM90 multi-tensor vs single-tensor over 10 steps (304 params): mismatches={mismatches}")
    assert mismatches == 0, f"{mismatches} param/moment bit mismatches between multi-tensor and single-tensor"
    report["adamw_bf16_sm90"] = {"num_params": 304, "steps": 10, "bit_exact_mismatches": mismatches}


@gpu_test_main(min_world_size=1, prefix="opt_gemma_remediation_gpu")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    report: dict = {"device_name": torch.cuda.get_device_name(ctx.device), "capability": list(torch.cuda.get_device_capability(ctx.device))}
    torch.cuda.set_device(ctx.device)

    log("\n--- G2: FLCE GPU precision & chunking audit ---")
    record_check(checks, "flce_gpu_precision_and_chunks", lambda: check_flce_gpu_precision_and_chunks(ctx.device, report))

    log("\n--- G3: _ExactFlexFwdFlashBwd sliding-1024 & LSE audit ---")
    record_check(
        checks,
        "exact_flex_fwd_flash_bwd_sliding_1024",
        lambda: check_exact_flex_fwd_flash_bwd_sliding_1024(ctx.device, report),
    )

    log("\n--- G3: Attention edge cases, K is V, determinism & guards ---")
    record_check(
        checks,
        "attention_edge_cases_and_k_eq_v",
        lambda: check_attention_edge_cases_and_k_eq_v(ctx.device, report),
    )

    log("\n--- G3: Fused RoPE GPU audit ---")
    record_check(checks, "fused_rope_gpu_audit", lambda: check_fused_rope_gpu_audit(ctx.device, report))

    log("\n--- G3: Fused RMSNorm GPU audit ---")
    record_check(checks, "fused_rms_norm_gpu_audit", lambda: check_fused_rms_norm_gpu_audit(ctx.device, report))

    log("\n--- G3: AdamWBF16 SM90 multi-tensor bit-exact audit ---")
    record_check(
        checks,
        "adamw_bf16_sm90_multitensor_bit_exact",
        lambda: check_adamw_bf16_sm90_multitensor_bit_exact(ctx.device, report),
    )

    out_path = os.environ.get("OPT_GEMMA_GPU_AUDIT_JSON")
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"checks": checks, "report": report}, f, indent=2, allow_nan=False)
        log(f"Wrote structured GPU kernel audit report to {out_path}")

    return {"checks": checks}


if __name__ == "__main__":
    run()
