#!/usr/bin/env python3
"""Hopper GPU numerical parity tests for opt-hf (Qwen3 Triton kernels + packed Offline GRPO selective logprobs)."""
from __future__ import annotations

import copy
import os
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.kernels.offline_grpo_logprobs import triton_selective_head_logprobs
from halo.kernels.qwen3 import qwen3_head_norm_rope, qwen3_qk_head_norm_rope, qwen3_rms_norm
from halo.models.families import qwen3 as q3_fam
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.harness import gpu_test_main, record_check


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    return (af - bf).norm().item() / max(bf.norm().item(), 1e-12)


def test_qwen3_rms_norm(device: torch.device) -> None:
    print("=== [1/4] qwen3_rms_norm (D=2560) ===", flush=True)
    gen = torch.Generator(device=device).manual_seed(11)
    x0 = (torch.randn(2, 1024, 2560, device=device, generator=gen) * 0.5).bfloat16()
    w0 = (torch.randn(2560, device=device, generator=gen) * 0.2 + 1.0).bfloat16()
    g0 = torch.randn_like(x0)

    xe, we = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    xf, wf = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    x64, w64 = x0.double().detach().requires_grad_(True), w0.double().detach().requires_grad_(True)

    ye = we * (xe.float() * torch.rsqrt(xe.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(xe.dtype)
    ye.backward(g0)
    y64 = w64 * (x64 * torch.rsqrt(x64.pow(2).mean(-1, keepdim=True) + 1e-6))
    y64.backward(g0.double())
    yf = qwen3_rms_norm(xf, wf, 1e-6)
    yf.backward(g0)

    dx_f64, dx_e64 = rel_l2(xf.grad, x64.grad), rel_l2(xe.grad, x64.grad)
    dw_f64, dw_e64 = rel_l2(wf.grad, w64.grad), rel_l2(we.grad, w64.grad)
    print(
        f"  fwd_rel={rel_l2(yf, ye):.2e} dx_vs_eager={rel_l2(xf.grad, xe.grad):.2e} "
        f"dx_f64={dx_f64:.2e} (e64={dx_e64:.2e}) dw_f64={dw_f64:.2e} (e64={dw_e64:.2e})"
    )
    assert rel_l2(yf, ye) < 1e-3 and dx_f64 <= dx_e64 + 1e-3 and dw_f64 <= dw_e64 + 1e-3


def test_qwen3_head_norm_rope(device: torch.device) -> None:
    print("=== [2/4] qwen3_head_norm_rope (Q=32, K=8, D=128) ===", flush=True)
    for heads in (32, 8):
        gen = torch.Generator(device=device).manual_seed(22 + heads)
        x0 = (torch.randn(2, 512, heads, 128, device=device, generator=gen) * 0.4).bfloat16()
        w0 = (torch.randn(128, device=device, generator=gen) * 0.2 + 1.0).bfloat16()
        cos = torch.randn(2, 512, 128, device=device, generator=gen).bfloat16()
        sin = torch.randn(2, 512, 128, device=device, generator=gen).bfloat16()
        g0 = torch.randn(2, heads, 512, 128, device=device, generator=gen).bfloat16()

        xe, we = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
        xf, wf = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
        x64, w64 = x0.double().detach().requires_grad_(True), w0.double().detach().requires_grad_(True)

        yn = (we * (xe.float() * torch.rsqrt(xe.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(xe.dtype)).transpose(1, 2)
        c, s = cos.unsqueeze(1), sin.unsqueeze(1)
        ye = (yn * c) + (torch.cat((-yn[..., 64:], yn[..., :64]), dim=-1) * s)
        ye.backward(g0)

        yn64 = (w64 * (x64 * torch.rsqrt(x64.pow(2).mean(-1, keepdim=True) + 1e-6))).transpose(1, 2)
        c64, s64 = cos.double().unsqueeze(1), sin.double().unsqueeze(1)
        y64 = (yn64 * c64) + (torch.cat((-yn64[..., 64:], yn64[..., :64]), dim=-1) * s64)
        y64.backward(g0.double())

        yf = qwen3_head_norm_rope(xf, wf, cos, sin, 1e-6)
        yf.backward(g0)

        dx_f64, dx_e64 = rel_l2(xf.grad, x64.grad), rel_l2(xe.grad, x64.grad)
        dw_f64, dw_e64 = rel_l2(wf.grad, w64.grad), rel_l2(we.grad, w64.grad)
        print(
            f"  H={heads}: fwd_rel={rel_l2(yf, ye):.2e} dx_f64={dx_f64:.2e} (e64={dx_e64:.2e}) "
            f"dw_f64={dw_f64:.2e} (e64={dw_e64:.2e})"
        )
        assert rel_l2(yf, ye) < 1e-3 and dx_f64 <= dx_e64 + 1e-3 and dw_f64 <= dw_e64 + 1e-3


def test_selective_head_logprobs(device: torch.device) -> None:
    print("=== [3/4] triton_selective_head_logprobs (V=151936, M=2048, signed/tiny GRPO grads) ===", flush=True)
    V, H, M = 151936, 512, 2048
    gen = torch.Generator(device=device).manual_seed(33)
    h0 = (torch.randn(M, H, device=device, generator=gen) * 0.4).bfloat16()
    w0 = (torch.randn(V, H, device=device, generator=gen) * 0.04).bfloat16()
    targets = torch.randint(0, V, (M,), device=device, generator=gen)
    # Realistic signed, tiny, and zero-masked GRPO advantages/gradients!
    grad_lp = torch.randn(M, device=device, generator=gen, dtype=torch.float32) * 1e-3
    grad_lp[::5] = 0.0

    he, we = h0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    hf, wf = h0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    h32, w32 = h0.float().detach().requires_grad_(True), w0.float().detach().requires_grad_(True)

    l32 = F.log_softmax(F.linear(h32, w32), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    l32.backward(grad_lp)

    le = F.log_softmax(F.linear(he, we).float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    le.backward(grad_lp)

    lf = triton_selective_head_logprobs(hf, wf, None, targets, temperature=1.0)
    lf.backward(grad_lp)

    lp_diff = (lf.detach() - le.detach()).abs().max().item()
    dh_f32, dh_e32 = rel_l2(hf.grad, h32.grad), rel_l2(he.grad, h32.grad)
    dw_f32, dw_e32 = rel_l2(wf.grad, w32.grad), rel_l2(we.grad, w32.grad)
    print(
        f"  max_lp_diff={lp_diff:.2e} dh_vs_eager={rel_l2(hf.grad, he.grad):.2e} "
        f"dh_f32={dh_f32:.2e} (e32={dh_e32:.2e}) dw_f32={dw_f32:.2e} (e32={dw_e32:.2e})"
    )
    assert lp_diff < 5e-4 and dh_f32 <= dh_e32 + 2e-3 and dw_f32 <= dw_e32 + 2e-3


def test_e2e_packed_offline_grpo(device: torch.device) -> None:
    print("=== [4/4] End-to-End Packed Offline GRPO (Qwen3 + FA3 + padded batch=4) ===", flush=True)
    cfg = Qwen3Config(
        vocab_size=2048,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = "flash_attention_3"
    torch.manual_seed(0)
    m_base = Qwen3ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).train()
    m_opt = copy.deepcopy(m_base)
    m_base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m_opt.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Ragged left-padded prompts + right-padded completions (simulating batch=8 with >55% padding)
    prompt_lens = [12, 40, 18, 35]
    comp_lens = [15, 64, 22, 48]
    max_p, max_c = max(prompt_lens), max(comp_lens)
    gen = torch.Generator(device=device).manual_seed(77)
    input_ids = torch.zeros((4, max_p + max_c), dtype=torch.long, device=device)
    attn_mask = torch.zeros_like(input_ids)
    comp_mask = torch.zeros((4, max_c), dtype=torch.long, device=device)
    for i, (pl, cl) in enumerate(zip(prompt_lens, comp_lens, strict=True)):
        toks = torch.randint(1, 2048, (pl + cl,), device=device, generator=gen)
        input_ids[i, max_p - pl : max_p + cl] = toks
        attn_mask[i, max_p - pl : max_p + cl] = 1
        comp_mask[i, :cl] = 1

    # Baseline full-logits path (exact OfflineGRPOTrainer._scores_full_logits)
    logits_b = m_base(input_ids=input_ids, attention_mask=attn_mask, logits_to_keep=max_c + 1, use_cache=False).logits
    logits_b = logits_b[:, :-1, :][:, -max_c:]
    lp_b = F.log_softmax(logits_b.float(), dim=-1).gather(-1, input_ids[:, -max_c:].unsqueeze(-1)).squeeze(-1)
    adv = torch.tensor([1.0, -0.8, 0.5, -1.2], device=device)
    loss_b = -(lp_b * adv.unsqueeze(-1) * comp_mask).sum() / comp_mask.sum()
    loss_b.backward()

    # Patched Qwen3 + packed Triton Offline GRPO path
    q3_fam.apply_qwen3_patches()
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer._pp_runner = None
    trainer._armed_completion_term = None
    trainer._armed_candidate_ids = None
    trainer._armed_row_spans = None
    trainer._given_row_spans = None
    trainer._use_chunked_grpo_logprobs = False
    trainer.temperature = 1.0
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=False)
    trainer.accelerator = SimpleNamespace(unwrap_model=lambda m, **kw: m)

    assert trainer._can_use_packed_triton_logps(m_opt, input_ids) is True
    lp_o = trainer._get_per_token_logps(m_opt, input_ids, attn_mask, max_c)
    loss_o = -(lp_o * adv.unsqueeze(-1) * comp_mask).sum() / comp_mask.sum()
    loss_o.backward()

    valid = comp_mask.bool()
    lp_max_diff = (lp_o.detach()[valid] - lp_b.detach()[valid]).abs().max().item()
    loss_diff = abs(float(loss_o.detach()) - float(loss_b.detach()))
    max_g_err = max(
        rel_l2(po.grad, pb.grad)
        for (_, pb), (_, po) in zip(m_base.named_parameters(), m_opt.named_parameters(), strict=True)
        if pb.requires_grad and pb.grad is not None
    )
    print(f"  valid_lp_max_diff={lp_max_diff:.2e} loss_b={float(loss_b.detach()):.6f} loss_o={float(loss_o.detach()):.6f} loss_diff={loss_diff:.2e} max_grad_rel={max_g_err:.2e}")
    assert lp_max_diff < 5e-2 and loss_diff < 5e-3 and max_g_err < 3e-2

    print("=== [5/5] SDPA -> FA3 Scoped Upgrade Parity (uncheckpointed + forced-GC recompute) ===", flush=True)
    for force_ckpt in (False, True):
        m_sdpa_ref = copy.deepcopy(m_base)
        m_sdpa_ref.config._attn_implementation = "sdpa"
        m_sdpa_ref.zero_grad(set_to_none=True)
        m_sdpa_opt = copy.deepcopy(m_sdpa_ref)
        if force_ckpt:
            os.environ["HALO_OFFLINE_GRPO_ADAPTIVE_CKPT"] = "0"
        else:
            os.environ.pop("HALO_OFFLINE_GRPO_ADAPTIVE_CKPT", None)
        try:
            logits_r = m_sdpa_ref(input_ids=input_ids, attention_mask=attn_mask, logits_to_keep=max_c + 1, use_cache=False).logits
            logits_r = logits_r[:, :-1, :][:, -max_c:]
            lp_r = F.log_softmax(logits_r.float(), dim=-1).gather(-1, input_ids[:, -max_c:].unsqueeze(-1)).squeeze(-1)
            loss_r = -(lp_r * adv.unsqueeze(-1) * comp_mask).sum() / comp_mask.sum()
            loss_r.backward()

            assert trainer._can_use_packed_triton_logps(m_sdpa_opt, input_ids) is True
            assert trainer._resolve_packed_flash_impl(m_sdpa_opt) in ("flash_attention_3", "flash_attention_2")
            lp_s = trainer._get_per_token_logps(m_sdpa_opt, input_ids, attn_mask, max_c)
            loss_s = -(lp_s * adv.unsqueeze(-1) * comp_mask).sum() / comp_mask.sum()
            loss_s.backward()
            assert m_sdpa_opt.config._attn_implementation == "sdpa"
            s_lp_diff = (lp_s.detach()[valid] - lp_r.detach()[valid]).abs().max().item()
            s_loss_diff = abs(float(loss_s.detach()) - float(loss_r.detach()))
            s_grad_err = max(
                rel_l2(po.grad, pb.grad)
                for (_, pb), (_, po) in zip(m_sdpa_ref.named_parameters(), m_sdpa_opt.named_parameters(), strict=True)
                if pb.requires_grad and pb.grad is not None
            )
            print(f"  force_ckpt={force_ckpt}: lp_diff={s_lp_diff:.2e} loss_diff={s_loss_diff:.2e} max_grad_rel={s_grad_err:.2e}")
            assert s_lp_diff < 6e-2 and s_loss_diff < 5e-3 and s_grad_err < 4e-2
        finally:
            os.environ.pop("HALO_OFFLINE_GRPO_ADAPTIVE_CKPT", None)

    print("=== [6/6] Fused 2D-Tiled qwen3_qk_head_norm_rope Parity + B=1 Varlen Kwargs ===", flush=True)
    torch.manual_seed(7)
    b, s, h_q, h_k, d = 1, 777, 32, 8, 128
    q_in = torch.randn(b, s, h_q, d, device=device, dtype=torch.bfloat16)
    k_in = torch.randn(b, s, h_k, d, device=device, dtype=torch.bfloat16)
    qw = torch.randn(d, device=device, dtype=torch.bfloat16)
    kw = torch.randn(d, device=device, dtype=torch.bfloat16)
    theta = torch.randn(b, s, d // 2, device=device, dtype=torch.float32)
    cos = torch.cat([theta.cos(), theta.cos()], dim=-1).to(torch.bfloat16)
    sin = torch.cat([theta.sin(), theta.sin()], dim=-1).to(torch.bfloat16)
    eps = 1e-6

    def _eager_head_norm_rope(x, w):
        xf = x.float()
        n = (w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)).transpose(1, 2)
        c, sn = cos.unsqueeze(1), sin.unsqueeze(1)
        rot = torch.cat((-n[..., d // 2 :], n[..., : d // 2]), dim=-1)
        return (n * c) + (rot * sn)

    q_r, k_r = q_in.detach().clone().requires_grad_(True), k_in.detach().clone().requires_grad_(True)
    qw_r, kw_r = qw.detach().clone().requires_grad_(True), kw.detach().clone().requires_grad_(True)
    oq_r, ok_r = _eager_head_norm_rope(q_r, qw_r), _eager_head_norm_rope(k_r, kw_r)
    gq = torch.randn_like(oq_r)
    gk = torch.randn_like(ok_r)
    (oq_r * gq).sum().backward()
    (ok_r * gk).sum().backward()

    q_t, k_t = q_in.detach().clone().requires_grad_(True), k_in.detach().clone().requires_grad_(True)
    qw_t, kw_t = qw.detach().clone().requires_grad_(True), kw.detach().clone().requires_grad_(True)
    oq_t, ok_t = qwen3_qk_head_norm_rope(q_t, qw_t, k_t, kw_t, cos, sin, eps, eps)
    ((oq_t * gq).sum() + (ok_t * gk).sum()).backward()

    oq_rel, ok_rel = rel_l2(oq_t, oq_r), rel_l2(ok_t, ok_r)
    dq_rel = rel_l2(q_t.grad, q_r.grad)
    dk_rel = rel_l2(k_t.grad, k_r.grad)
    dqw_rel = rel_l2(qw_t.grad, qw_r.grad)
    dkw_rel = rel_l2(kw_t.grad, kw_r.grad)
    print(
        f"  qk_fused oq_rel={oq_rel:.2e} ok_rel={ok_rel:.2e} "
        f"dq_rel={dq_rel:.2e} dk_rel={dk_rel:.2e} dqw_rel={dqw_rel:.2e} dkw_rel={dkw_rel:.2e}"
    )
    assert oq_rel < 1e-3 and ok_rel < 1e-3
    assert dq_rel < 5e-3 and dk_rel < 5e-3 and dqw_rel < 5e-3 and dkw_rel < 5e-3

    # Verify B=1 single-row varlen path matches baseline
    m_b1 = copy.deepcopy(m_base)
    m_b1.config._attn_implementation = "sdpa"
    m_b1.zero_grad(set_to_none=True)
    in_b1 = input_ids[:1]
    am_b1 = attn_mask[:1]
    cm_b1 = comp_mask[:1]
    lp_b1_ref = F.log_softmax(
        m_b1(input_ids=in_b1, attention_mask=am_b1, logits_to_keep=max_c + 1, use_cache=False).logits[:, :-1, :][:, -max_c:].float(),
        dim=-1,
    ).gather(-1, in_b1[:, -max_c:].unsqueeze(-1)).squeeze(-1)
    lp_b1_opt = trainer._get_per_token_logps(m_b1, in_b1, am_b1, max_c)
    b1_diff = (lp_b1_opt.detach()[cm_b1.bool()] - lp_b1_ref.detach()[cm_b1.bool()]).abs().max().item()
    print(f"  B=1 varlen lp_max_diff={b1_diff:.2e}")
    assert b1_diff < 5e-2
    print("ALL_OPT_HF_GPU_PARITY_CHECKS_PASSED", flush=True)


@gpu_test_main(min_world_size=1, prefix="opt_hf_kernels")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.cuda.set_device(ctx.device)
    record_check(checks, "qwen3_rms_norm", lambda: test_qwen3_rms_norm(ctx.device))
    record_check(checks, "qwen3_head_norm_rope", lambda: test_qwen3_head_norm_rope(ctx.device))
    record_check(checks, "selective_head_logprobs", lambda: test_selective_head_logprobs(ctx.device))
    record_check(checks, "e2e_packed_offline_grpo", lambda: test_e2e_packed_offline_grpo(ctx.device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
