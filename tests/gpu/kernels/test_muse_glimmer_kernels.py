#!/usr/bin/env python3
"""Comprehensive GB10/Hopper GPU numerical parity & microbenchmark verification for Muse Glimmer kernels.
Verifies every individual kernel AND full end-to-end MuseGlimmerForConditionalGeneration + PEFT LoRA +
gradient checkpointing against stock eager PyTorch (and fp64 where applicable).
"""
from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

from halo.kernels.muse_glimmer import (
    muse_attn_gate,
    muse_centered_rms_norm,
    muse_chunked_head_ce,
    muse_head_norm_scale_rope,
    muse_lora_linear,
    muse_swiglu,
)
from halo.models.families import muse_glimmer as mg_fam
from tests.common.harness import gpu_test_main, record_check


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    denom = bf.norm().item()
    return (af - bf).norm().item() / max(denom, 1e-12)


def test_centered_rms_norm(device: torch.device) -> None:
    print("=== [1/6] muse_centered_rms_norm (D=6656, frozen & trainable) ===", flush=True)
    for w_req_grad in (False, True):
        for eps in (1e-5, 1e-8):
            gen = torch.Generator(device=device).manual_seed(11)
            x0 = (torch.randn(2, 1024, 6656, device=device, generator=gen) * 0.5).bfloat16()
            w0 = (torch.randn(6656, device=device, generator=gen) * 0.1).bfloat16()
            g0 = torch.randn_like(x0)

            xe, we = x0.clone().requires_grad_(True), w0.clone().requires_grad_(w_req_grad)
            xf, wf = x0.clone().requires_grad_(True), w0.clone().requires_grad_(w_req_grad)

            # Eager reference (exact MuseGlimmerTextCenteredRMSNorm)
            xe_f = xe.float()
            ye = ((xe_f * torch.rsqrt(xe_f.pow(2).mean(-1, keepdim=True) + eps)) * (1.0 + we.float())).type_as(xe)
            ye.backward(g0)

            yf = muse_centered_rms_norm(xf, wf, eps)
            yf.backward(g0)

            fwd_err = rel_l2(yf, ye)
            dx_err = rel_l2(xf.grad, xe.grad)
            dw_err = rel_l2(wf.grad, we.grad) if w_req_grad else 0.0
            max_abs = (yf.float() - ye.float()).abs().max().item()
            print(f"  w_grad={w_req_grad} eps={eps}: fwd_rel={fwd_err:.2e} max_abs={max_abs:.2e} dx_rel={dx_err:.2e} dw_rel={dw_err:.2e}")
            assert fwd_err < 1e-3 and dx_err < 2e-3 and dw_err < 2e-3


def test_head_norm_scale_rope(device: torch.device) -> None:
    print("=== [2/6] muse_head_norm_scale_rope (RoPE & NoPE, Q=32 & K=2, D=128) ===", flush=True)
    for has_rope in (True, False):
        for heads, scale in ((32, 3.87), (2, 1.0)):
            gen = torch.Generator(device=device).manual_seed(22)
            x0 = (torch.randn(2, 512, heads, 128, device=device, generator=gen) * 0.4).bfloat16()
            cos = torch.randn(2, 512, 128, device=device, generator=gen).bfloat16() if has_rope else None
            sin = torch.randn(2, 512, 128, device=device, generator=gen).bfloat16() if has_rope else None
            g0 = torch.randn(2, heads, 512, 128, device=device, generator=gen).bfloat16()

            xe = x0.clone().requires_grad_(True)
            xf = x0.clone().requires_grad_(True)
            x64 = x0.double().detach().requires_grad_(True)

            # Eager bf16 reference matching MuseGlimmerTextAttention
            xt = xe.transpose(1, 2)
            xf32 = xt.float()
            ye = (xf32 * torch.rsqrt(xf32.pow(2).mean(-1, keepdim=True) + 1e-5)).type_as(xt)
            if scale != 1.0:
                ye = ye * scale
            if has_rope:
                c, s = cos.unsqueeze(1), sin.unsqueeze(1)
                rot = torch.cat((-ye[..., 64:], ye[..., :64]), dim=-1)
                ye = (ye * c) + (rot * s)
            ye.backward(g0)

            # Ground-truth fp64 reference
            xt64 = x64.transpose(1, 2)
            y64 = xt64 * torch.rsqrt(xt64.pow(2).mean(-1, keepdim=True) + 1e-5)
            if scale != 1.0:
                y64 = y64 * scale
            if has_rope:
                c64, s64 = cos.double().unsqueeze(1), sin.double().unsqueeze(1)
                rot64 = torch.cat((-y64[..., 64:], y64[..., :64]), dim=-1)
                y64 = (y64 * c64) + (rot64 * s64)
            y64.backward(g0.double())

            yf = muse_head_norm_scale_rope(xf, cos, sin, 1e-5, scale)
            yf.backward(g0)

            fwd_err = rel_l2(yf, ye)
            dx_err = rel_l2(xf.grad, xe.grad)
            dx_f_vs_64 = rel_l2(xf.grad, x64.grad)
            dx_e_vs_64 = rel_l2(xe.grad, x64.grad)
            exact_fwd = torch.equal(yf, ye)
            print(
                f"  rope={has_rope} H={heads} scale={scale}: exact_fwd={exact_fwd} "
                f"fwd_rel={fwd_err:.2e} dx_vs_eager={dx_err:.2e} "
                f"dx_fused_vs_fp64={dx_f_vs_64:.2e} dx_eager_vs_fp64={dx_e_vs_64:.2e}"
            )
            assert fwd_err < 2e-3 and dx_err < 6e-3 and dx_f_vs_64 <= dx_e_vs_64 + 1e-3


def test_attn_gate_and_swiglu(device: torch.device) -> None:
    print("=== [3/6] muse_attn_gate & muse_swiglu ===", flush=True)
    gen = torch.Generator(device=device).manual_seed(33)
    a0 = (torch.randn(2, 512, 4096, device=device, generator=gen) * 0.5).bfloat16()
    g0 = (torch.randn(2, 512, 4096, device=device, generator=gen) * 0.5).bfloat16()
    dy = torch.randn_like(a0)

    ae, ge = a0.clone().requires_grad_(True), g0.clone().requires_grad_(True)
    af, gf = a0.clone().requires_grad_(True), g0.clone().requires_grad_(True)
    ye = ae * torch.sigmoid(ge)
    ye.backward(dy)
    yf = muse_attn_gate(af, gf)
    yf.backward(dy)
    print(f"  attn_gate: fwd_rel={rel_l2(yf, ye):.2e} da_rel={rel_l2(af.grad, ae.grad):.2e} dg_rel={rel_l2(gf.grad, ge.grad):.2e}")
    assert rel_l2(yf, ye) < 2e-3 and rel_l2(af.grad, ae.grad) < 4e-3 and rel_l2(gf.grad, ge.grad) < 5e-3

    u0 = (torch.randn(1, 512, 19968, device=device, generator=gen) * 0.4).bfloat16()
    v0 = (torch.randn(1, 512, 19968, device=device, generator=gen) * 0.4).bfloat16()
    dm = torch.randn_like(u0)
    ue, ve = u0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
    uf, vf = u0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
    ym_e = F.silu(ue) * ve
    ym_e.backward(dm)
    ym_f = muse_swiglu(uf, vf)
    ym_f.backward(dm)
    print(f"  swiglu(19968): fwd_rel={rel_l2(ym_f, ym_e):.2e} dg_rel={rel_l2(uf.grad, ue.grad):.2e} du_rel={rel_l2(vf.grad, ve.grad):.2e}")
    assert rel_l2(ym_f, ym_e) < 3e-3 and rel_l2(uf.grad, ue.grad) < 5e-3 and rel_l2(vf.grad, ve.grad) < 5e-3


def test_lora_linear(device: torch.device) -> None:
    print("=== [4/6] muse_lora_linear (bf16 autocast, r=64, 6656->19968) ===", flush=True)
    gen = torch.Generator(device=device).manual_seed(44)
    x0 = (torch.randn(1, 512, 6656, device=device, generator=gen) * 0.2).bfloat16()
    wb = (torch.randn(19968, 6656, device=device, generator=gen) * 0.02).bfloat16()
    wa0 = torch.randn(64, 6656, device=device, generator=gen, dtype=torch.float32) * 0.02
    wb0 = torch.randn(19968, 64, device=device, generator=gen, dtype=torch.float32) * 0.02
    dy = torch.randn(1, 512, 19968, device=device, generator=gen).bfloat16()
    scaling = 2.0

    xe, wae, wbe = x0.clone().requires_grad_(True), wa0.clone().requires_grad_(True), wb0.clone().requires_grad_(True)
    xf, waf, wbf = x0.clone().requires_grad_(True), wa0.clone().requires_grad_(True), wb0.clone().requires_grad_(True)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ye = F.linear(xe, wb) + F.linear(F.linear(xe, wae), wbe) * scaling
        yf = muse_lora_linear(xf, wb, waf, wbf, scaling)
    ye.backward(dy)
    yf.backward(dy)
    print(
        f"  lora_linear: fwd_rel={rel_l2(yf, ye):.2e} dx_rel={rel_l2(xf.grad, xe.grad):.2e} "
        f"dA_rel={rel_l2(waf.grad, wae.grad):.2e} dB_rel={rel_l2(wbf.grad, wbe.grad):.2e}"
    )
    assert rel_l2(yf, ye) < 5e-3 and rel_l2(xf.grad, xe.grad) < 5e-3
    assert rel_l2(waf.grad, wae.grad) < 5e-3 and rel_l2(wbf.grad, wbe.grad) < 5e-3


def test_chunked_head_ce(device: torch.device) -> None:
    print("=== [5/6] muse_chunked_head_ce (V=202048, -100 skip, frozen & trainable, num_items_in_batch) ===", flush=True)
    V, H = 202048, 512  # Real 202,048 vocab!
    mult, cap = 0.19611613513818404, 20.0
    gen = torch.Generator(device=device).manual_seed(55)
    w0 = (torch.randn(V, H, device=device, generator=gen) * 0.05).bfloat16()
    h0 = (torch.randn(2, 1024, H, device=device, generator=gen) * 0.5).bfloat16()
    labels = torch.randint(0, V, (2, 1024), device=device, generator=gen)
    labels[:, :450] = -100  # ~44% masked prompt tokens

    for w_req_grad in (False, True):
        for num_items in (None, torch.tensor(1146, device=device)):
            he = h0.clone().requires_grad_(True)
            we = w0.clone().requires_grad_(w_req_grad)
            hf = h0.clone().requires_grad_(True)
            wf = w0.clone().requires_grad_(w_req_grad)

            # Stock MuseGlimmerForConditionalGeneration forward
            logits = F.linear(he, we)
            logits = logits * mult
            logits = logits / cap
            logits = torch.tanh(logits)
            logits = logits * cap
            shift_l = logits[:, :-1].float().reshape(-1, V)
            shift_y = labels[:, 1:].reshape(-1)
            if num_items is None:
                le = F.cross_entropy(shift_l, shift_y, ignore_index=-100, reduction="mean")
            else:
                le = F.cross_entropy(shift_l, shift_y, ignore_index=-100, reduction="sum") / num_items
            with torch.no_grad():
                m = shift_y != -100
                acc_e = ((shift_l.argmax(-1) == shift_y) & m).sum().float() / m.sum().float()
            le.backward()

            # Exact fp32 ground-truth reference (eliminating 4 bf16 bwd truncations in eager softcap)
            h32 = h0.float().detach().requires_grad_(True)
            w32 = w0.float().detach().requires_grad_(w_req_grad)
            l32 = torch.tanh((F.linear(h32, w32) * mult) / cap) * cap
            sl32 = l32[:, :-1].reshape(-1, V)
            if num_items is None:
                loss32 = F.cross_entropy(sl32, shift_y, ignore_index=-100, reduction="mean")
            else:
                loss32 = F.cross_entropy(sl32, shift_y, ignore_index=-100, reduction="sum") / num_items
            loss32.backward()

            lf, acc_f = muse_chunked_head_ce(
                hf, wf, None, labels, output_multiplier=mult, softcap=cap, num_items_in_batch=num_items
            )
            lf.backward()

            loss_diff = abs(float(lf.detach()) - float(le.detach()))
            dh_err = rel_l2(hf.grad, he.grad)
            dh_f_vs_32 = rel_l2(hf.grad, h32.grad)
            dh_e_vs_32 = rel_l2(he.grad, h32.grad)
            dw_err = rel_l2(wf.grad, we.grad) if w_req_grad else 0.0
            dw_f_vs_32 = rel_l2(wf.grad, w32.grad) if w_req_grad else 0.0
            dw_e_vs_32 = rel_l2(we.grad, w32.grad) if w_req_grad else 0.0
            acc_diff = abs(float(acc_f) - float(acc_e))
            print(
                f"  w_grad={w_req_grad} num_items={num_items is not None}: "
                f"loss_e={float(le.detach()):.6f} loss_f={float(lf.detach()):.6f} diff={loss_diff:.2e} "
                f"dh_vs_eager={dh_err:.2e} dh_f_vs_fp32={dh_f_vs_32:.2e} dh_e_vs_fp32={dh_e_vs_32:.2e} "
                f"dw_vs_eager={dw_err:.2e} dw_f_vs_fp32={dw_f_vs_32:.2e} acc_diff={acc_diff:.2e}"
            )
            assert loss_diff < 5e-3 and acc_diff < 2e-3
            assert dh_err < 1.5e-2 and dh_f_vs_32 <= dh_e_vs_32 + 2e-3
            assert dw_err < 1.5e-2 and dw_f_vs_32 <= dw_e_vs_32 + 2e-3

    # Edge case: ALL labels == -100
    hf0 = h0.clone().requires_grad_(True)
    all_masked = torch.full_like(labels, -100)
    l0, a0 = muse_chunked_head_ce(hf0, w0, None, all_masked, output_multiplier=mult, softcap=cap)
    l0.backward()
    assert float(l0) == 0.0 and a0 is None and float(hf0.grad.abs().max()) == 0.0
    print("  all_masked (-100): PASS")


def test_end_to_end_model(device: torch.device) -> None:
    print("=== [6/6] End-to-End MuseGlimmerForConditionalGeneration + LoRA + GC parity ===", flush=True)
    cfg = MuseGlimmerConfig(
        text_config={
            "vocab_size": 1024,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0],
            "sliding_window": 64,
            "output_multiplier": 0.19611613513818404,
            "final_logit_softcapping": 20.0,
            "qk_scale_factor": 3.87,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "hidden_activation": "silu",
            "tie_word_embeddings": False,
        },
        vision_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "layer_types": ["window_attention", "full_attention"],
            "patch_size": 14,
            "merge_size": 2,
        },
    )
    cfg.text_config._attn_implementation = "sdpa"
    cfg._attn_implementation = "sdpa"

    torch.manual_seed(0)
    m_base = MuseGlimmerForConditionalGeneration(cfg).to(device=device, dtype=torch.bfloat16)
    m_base.config.use_cache = False
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        bias="none",
        target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
        task_type="CAUSAL_LM",
    )
    m_base = get_peft_model(m_base, lora_cfg)
    # Give lora_B non-zero weights so LoRA branch actively contributes to forward & backward!
    with torch.no_grad():
        for n, p in m_base.named_parameters():
            if "lora_B" in n:
                p.normal_(0.0, 0.02)
    m_opt = copy.deepcopy(m_base)
    m_fp32 = copy.deepcopy(m_base).float()
    m_base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m_opt.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m_base.train()
    m_opt.train()
    m_fp32.train()

    gen = torch.Generator(device=device).manual_seed(99)
    input_ids = torch.randint(0, 1024, (2, 128), device=device, generator=gen)
    labels = input_ids.clone()
    labels[:, :50] = -100
    attn_mask = torch.ones_like(input_ids)

    # Stock unpatched fp32 ground truth and bf16 runs
    out_32 = m_fp32(input_ids=input_ids, attention_mask=attn_mask, labels=labels, use_cache=False)
    out_32.loss.backward()

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_b = m_base(input_ids=input_ids, attention_mask=attn_mask, labels=labels, use_cache=False)
    out_b.loss.backward()

    # Apply our MuseGlimmer patches!
    mg_fam.apply_muse_glimmer_patches()
    # 1. Verify direct call WITHOUT _halo_skip_logits still returns full logits within bf16-vs-fp32 envelope!
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_eval = m_opt(input_ids=input_ids, attention_mask=attn_mask, labels=labels, use_cache=False)
    assert out_eval.logits is not None and out_eval.logits.shape == out_b.logits.shape
    logit_err = rel_l2(out_eval.logits, out_b.logits)
    logit_b_vs_32 = rel_l2(out_b.logits, out_32.logits)
    logit_o_vs_32 = rel_l2(out_eval.logits, out_32.logits)
    print(
        f"  Direct call (logits returned): vs_stock_bf16={logit_err:.2e} "
        f"opt_vs_fp32={logit_o_vs_32:.2e} stock_vs_fp32={logit_b_vs_32:.2e}"
    )
    assert logit_o_vs_32 <= max(logit_b_vs_32 * 1.25, 1e-2) and logit_err <= max(logit_b_vs_32 * 1.25, 1e-2)

    # 2. Verify training call WITH _halo_skip_logits=True matches loss & ALL LoRA gradients!
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_o = m_opt(
            input_ids=input_ids,
            attention_mask=attn_mask,
            labels=labels,
            use_cache=False,
            _halo_skip_logits=True,
        )
    assert out_o.logits is None and out_o.token_accuracy is not None
    out_o.loss.backward()

    loss_diff = abs(float(out_o.loss.detach()) - float(out_b.loss.detach()))
    max_g_err = 0.0
    max_o_vs_32 = 0.0
    max_b_vs_32 = 0.0
    worst_name = ""
    for (nb, pb), (no, po), (_, p32) in zip(
        m_base.named_parameters(), m_opt.named_parameters(), m_fp32.named_parameters(), strict=True
    ):
        if pb.requires_grad:
            err = rel_l2(po.grad, pb.grad)
            e_o32 = rel_l2(po.grad, p32.grad)
            e_b32 = rel_l2(pb.grad, p32.grad)
            max_o_vs_32 = max(max_o_vs_32, e_o32)
            max_b_vs_32 = max(max_b_vs_32, e_b32)
            if err > max_g_err:
                max_g_err = err
                worst_name = nb
    print(
        f"  Patched training (_halo_skip_logits=True): loss_b={float(out_b.loss.detach()):.6f} "
        f"loss_o={float(out_o.loss.detach()):.6f} loss_32={float(out_32.loss.detach()):.6f} "
        f"diff={loss_diff:.2e} max_grad_vs_bf16={max_g_err:.2e} ({worst_name}) "
        f"max_opt_vs_fp32={max_o_vs_32:.2e} max_stock_vs_fp32={max_b_vs_32:.2e}"
    )
    assert loss_diff < 5e-3 and max_o_vs_32 <= max(max_b_vs_32 * 1.35, 3e-2)
    print("ALL_MUSE_GLIMMER_GB10_PARITY_CHECKS_PASSED", flush=True)


@gpu_test_main(min_world_size=1, prefix="muse_glimmer_kernels")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.cuda.set_device(ctx.device)
    record_check(checks, "centered_rms_norm", lambda: test_centered_rms_norm(ctx.device))
    record_check(checks, "head_norm_scale_rope", lambda: test_head_norm_scale_rope(ctx.device))
    record_check(checks, "attn_gate_and_swiglu", lambda: test_attn_gate_and_swiglu(ctx.device))
    record_check(checks, "lora_linear", lambda: test_lora_linear(ctx.device))
    record_check(checks, "chunked_head_ce", lambda: test_chunked_head_ce(ctx.device))
    record_check(checks, "end_to_end_model", lambda: test_end_to_end_model(ctx.device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
