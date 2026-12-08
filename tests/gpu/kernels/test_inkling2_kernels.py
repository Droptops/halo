#!/usr/bin/env python3
"""Hopper H200 GPU numerical parity suite for Inkling-2-Mini Triton kernels and E2E looped model."""

from __future__ import annotations

import copy
import os

import torch
import torch.nn.functional as F

from halo.kernels.inkling2 import (
    inkling2_attn_residual,
    inkling2_chunked_head_ce,
    inkling2_dual_norm_cat,
    inkling2_message_mix,
    inkling2_rms_norm,
    inkling2_softcapped_swiglu,
    inkling2_unweighted_rms_norm,
)
from halo.models.families import inkling2 as ink2_fam
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    return (af - bf).norm().item() / max(bf.norm().item(), 1e-12)


def test_softcapped_swiglu(device: torch.device) -> None:
    print("=== [1/6] inkling2_softcapped_swiglu (D=1152, N=4096) ===", flush=True)
    gen = torch.Generator(device=device).manual_seed(11)
    g0 = (torch.randn(4096, 1152, device=device, generator=gen) * 2.5).bfloat16()
    u0 = (torch.randn(4096, 1152, device=device, generator=gen) * 2.5).bfloat16()
    dy = torch.randn_like(g0)

    ge, ue = g0.clone().requires_grad_(True), u0.clone().requires_grad_(True)
    gf, uf = g0.clone().requires_grad_(True), u0.clone().requires_grad_(True)
    g64, u64 = g0.double().detach().requires_grad_(True), u0.double().detach().requires_grad_(True)

    cap_g, cap_u = 15.0, 15.0
    ye = (torch.tanh(ge.float() / cap_g) * cap_g * torch.sigmoid(ge.float()) * torch.tanh(ue.float() / cap_u) * cap_u).to(g0.dtype)
    ye.backward(dy)
    y64 = torch.tanh(g64 / cap_g) * cap_g * torch.sigmoid(g64) * torch.tanh(u64 / cap_u) * cap_u
    y64.backward(dy.double())
    yf = inkling2_softcapped_swiglu(gf, uf, cap_g, cap_u)
    yf.backward(dy)

    fwd_rel = rel_l2(yf, ye)
    dg_f64, dg_e64 = rel_l2(gf.grad, g64.grad), rel_l2(ge.grad, g64.grad)
    du_f64, du_e64 = rel_l2(uf.grad, u64.grad), rel_l2(ue.grad, u64.grad)
    print(f"  fwd_rel={fwd_rel:.2e} dg_f64={dg_f64:.2e}(e={dg_e64:.2e}) du_f64={du_f64:.2e}(e={du_e64:.2e})")
    assert fwd_rel < 1e-3 and dg_f64 <= max(dg_e64 * 1.5, 2e-3) and du_f64 <= max(du_e64 * 1.5, 2e-3)


def test_rms_norms(device: torch.device) -> None:
    print("=== [2/6] inkling2_rms_norm & unweighted_rms_norm (D=2304) ===", flush=True)
    gen = torch.Generator(device=device).manual_seed(22)
    x0 = (torch.randn(2, 1024, 2304, device=device, generator=gen) * 0.7).bfloat16()
    w0 = (torch.randn(2304, device=device, generator=gen) * 0.2 + 1.0).bfloat16()
    dy = torch.randn_like(x0)

    xe, we = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    xf, wf = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    x64, w64 = x0.double().detach().requires_grad_(True), w0.double().detach().requires_grad_(True)

    ye = (we.float() * (xe.float() * torch.rsqrt(xe.float().pow(2).mean(-1, keepdim=True) + 1e-6))).to(x0.dtype)
    ye.backward(dy)
    y64 = w64 * (x64 * torch.rsqrt(x64.pow(2).mean(-1, keepdim=True) + 1e-6))
    y64.backward(dy.double())
    yf = inkling2_rms_norm(xf, wf, 1e-6)
    yf.backward(dy)

    fwd_rel = rel_l2(yf, ye)
    dx_f64, dx_e64 = rel_l2(xf.grad, x64.grad), rel_l2(xe.grad, x64.grad)
    dw_f64, dw_e64 = rel_l2(wf.grad, w64.grad), rel_l2(we.grad, w64.grad)
    print(f"  weighted: fwd_rel={fwd_rel:.2e} dx_f64={dx_f64:.2e}(e={dx_e64:.2e}) dw_f64={dw_f64:.2e}(e={dw_e64:.2e})")
    assert fwd_rel < 1e-3 and dx_f64 <= max(dx_e64 * 1.5, 2e-3) and dw_f64 <= max(dw_e64 * 1.5, 2e-3)

    # Unweighted in fp32 (as in MessageGate / residuals)
    u0 = torch.randn(2, 512, 2304, device=device, generator=gen)
    du = torch.randn_like(u0)
    ue = u0.clone().requires_grad_(True)
    uf = u0.clone().requires_grad_(True)
    (ue * torch.rsqrt(ue.square().mean(-1, keepdim=True) + 1e-6)).backward(du)
    inkling2_unweighted_rms_norm(uf, 1e-6).backward(du)
    u_dx = rel_l2(uf.grad, ue.grad)
    print(f"  unweighted fp32: dx_rel={u_dx:.2e}")
    assert u_dx < 1e-4


def test_attn_residual(device: torch.device) -> None:
    print("=== [3/6] inkling2_attn_residual (Q=1,3,4; K_prev=0,1,8; D=2304) ===", flush=True)
    gen = torch.Generator(device=device).manual_seed(33)
    for q_cnt in (1, 3, 4):
        for n_prev in (0, 1, 8):
            b0 = torch.randn(1, 256, n_prev, 2304, device=device, dtype=torch.bfloat16, generator=gen)
            p0 = torch.randn(1, 256, 2304, device=device, dtype=torch.float32, generator=gen)
            q0 = torch.randn(q_cnt, 2304, device=device, dtype=torch.float32, generator=gen)
            dy = torch.randn(1, 256, q_cnt, 2304, device=device, dtype=torch.float32, generator=gen)

            be, pe, qe = b0.clone().requires_grad_(True), p0.clone().requires_grad_(True), q0.clone().requires_grad_(True)
            bf, pf, qf = b0.clone().requires_grad_(True), p0.clone().requires_grad_(True), q0.clone().requires_grad_(True)

            st = torch.cat([be, pe.unsqueeze(-2)], dim=-2).float()
            st = st * torch.rsqrt(st.square().mean(-1, keepdim=True) + 1e-6)
            w = (st @ qe.T * (2304**-0.5)).softmax(dim=-2)
            ye = w.transpose(-1, -2) @ st
            ye.backward(dy)

            yf = inkling2_attn_residual(bf, pf, qf, eps=1e-6)
            yf.backward(dy)

            fwd_rel = rel_l2(yf, ye)
            dp_rel = rel_l2(pf.grad, pe.grad)
            dq_rel = rel_l2(qf.grad, qe.grad)
            db_rel = rel_l2(bf.grad, be.grad) if n_prev > 0 else 0.0
            print(f"  Q={q_cnt} K_prev={n_prev}: fwd={fwd_rel:.2e} db={db_rel:.2e} dp={dp_rel:.2e} dq={dq_rel:.2e}")
            assert fwd_rel < 5e-4 and dp_rel < 1e-3 and dq_rel < 1e-3 and db_rel < 5e-3


def test_message_gate_helpers(device: torch.device) -> None:
    print("=== [4/6] inkling2_dual_norm_cat & inkling2_message_mix (D=2304) ===", flush=True)
    gen = torch.Generator(device=device).manual_seed(44)
    h0 = torch.randn(1, 512, 2304, device=device, generator=gen)
    m0 = torch.randn(1, 512, 2304, device=device, generator=gen)
    dy_cat = torch.randn(1, 512, 4608, device=device, dtype=torch.bfloat16, generator=gen)

    he, me = h0.clone().requires_grad_(True), m0.clone().requires_grad_(True)
    hf, mf = h0.clone().requires_grad_(True), m0.clone().requires_grad_(True)
    hn = he * torch.rsqrt(he.square().mean(-1, keepdim=True) + 1e-6)
    mn = me * torch.rsqrt(me.square().mean(-1, keepdim=True) + 1e-6)
    ye = torch.cat([hn, mn], dim=-1).to(torch.bfloat16)
    ye.backward(dy_cat)
    yf = inkling2_dual_norm_cat(hf, mf, 1e-6, torch.bfloat16)
    yf.backward(dy_cat)
    assert rel_l2(yf, ye) < 1e-3 and rel_l2(hf.grad, he.grad) < 1e-3 and rel_l2(mf.grad, me.grad) < 1e-3

    fp0 = torch.randn(1, 512, 2304, device=device, generator=gen)
    mp0 = torch.randn(1, 512, 2304, device=device, generator=gen)
    dy_mix = torch.randn(1, 512, 2304, device=device, generator=gen)
    he, me, fpe, mpe = [t.clone().requires_grad_(True) for t in (h0, m0, fp0, mp0)]
    hf, mf, fpf, mpf = [t.clone().requires_grad_(True) for t in (h0, m0, fp0, mp0)]
    ye = (1.0 - torch.tanh(fpe)) * he + torch.tanh(mpe) * me
    ye.backward(dy_mix)
    yf = inkling2_message_mix(hf, mf, fpf, mpf)
    yf.backward(dy_mix)
    for a, b in ((yf, ye), (hf.grad, he.grad), (mf.grad, me.grad), (fpf.grad, fpe.grad), (mpf.grad, mpe.grad)):
        assert rel_l2(a, b) < 1e-4
    print("  dual_norm_cat & message_mix: PASS")


def test_chunked_head_ce(device: torch.device) -> None:
    print("=== [5/6] inkling2_chunked_head_ce (V=200058, softcap=30.0, -100 skip) ===", flush=True)
    gen = torch.Generator(device=device).manual_seed(55)
    h0 = (torch.randn(1, 1024, 2304, device=device, generator=gen) * 0.3).bfloat16()
    w0 = (torch.randn(200058, 2304, device=device, generator=gen) * 0.02).bfloat16()
    labels = torch.randint(0, 200058, (1, 1024), device=device, generator=gen)
    labels[:, :400] = -100

    # Compare both fused and bf16 eager against fp32 ground truth
    h_f = h0.clone().requires_grad_(True)
    h_e = h0.clone().requires_grad_(True)
    h_32 = h0.float().detach().requires_grad_(True)

    loss_f, acc_f = inkling2_chunked_head_ce(h_f, w0, None, labels, softcap=30.0)
    loss_f.backward()

    logits_e = F.linear(h_e[:, :-1], w0).float()
    logits_e = torch.tanh(logits_e / 30.0) * 30.0
    y_shift = labels[:, 1:].reshape(-1)
    loss_e = F.cross_entropy(logits_e.reshape(-1, 200058), y_shift, ignore_index=-100)
    loss_e.backward()
    valid = y_shift != -100
    acc_e = (logits_e.reshape(-1, 200058)[valid].argmax(-1) == y_shift[valid]).float().mean()

    logits_32 = F.linear(h_32[:, :-1], w0.float())
    logits_32 = torch.tanh(logits_32 / 30.0) * 30.0
    loss_32 = F.cross_entropy(logits_32.reshape(-1, 200058), y_shift, ignore_index=-100)
    loss_32.backward()

    loss_diff = abs(float(loss_f.detach()) - float(loss_e.detach()))
    acc_diff = abs(float(acc_f.detach()) - float(acc_e.detach()))
    dh_f32 = rel_l2(h_f.grad, h_32.grad)
    dh_e32 = rel_l2(h_e.grad, h_32.grad)
    print(f"  loss_diff={loss_diff:.2e} acc_diff={acc_diff:.2e} dh_f32={dh_f32:.2e} (e32={dh_e32:.2e})")
    assert loss_diff < 5e-4 and acc_diff == 0.0 and dh_f32 <= max(dh_e32 * 1.5, 5e-3)


def test_e2e_inkling2_loop(device: torch.device) -> None:
    print("=== [6/6] E2E Inkling2LoopForConditionalGeneration (stock vs Triton + chunked CE) ===", flush=True)
    ink2_fam.apply_inkling2_patches()
    torch.manual_seed(0)
    m_base = tiny_family_model(TINY_MOE_VLM_FAMILIES["inkling2_loop"]).to(device=device, dtype=torch.bfloat16).train()
    excite_messages(m_base)
    m_opt = copy.deepcopy(m_base)
    ids = torch.randint(0, m_base.config.text_config.unpadded_vocab_size, (1, 48), device=device)
    labels = ids.clone()
    labels[:, :16] = -100

    os.environ["HALO_INKLING2_FAST_KERNELS"] = "0"
    try:
        out_b = m_base(input_ids=ids, labels=labels, use_cache=False)
        out_b.loss.backward()
    finally:
        os.environ.pop("HALO_INKLING2_FAST_KERNELS", None)

    out_o = m_opt(input_ids=ids, labels=labels, use_cache=False, _halo_skip_logits=True)
    assert out_o.logits is None and out_o.token_accuracy is not None
    out_o.loss.backward()

    loss_diff = abs(float(out_o.loss.detach()) - float(out_b.loss.detach()))
    max_g = max(
        rel_l2(po.grad, pb.grad)
        for (_, pb), (_, po) in zip(m_base.named_parameters(), m_opt.named_parameters(), strict=True)
        if pb.grad is not None and po.grad is not None and pb.grad.float().norm().item() > 1e-4
    )
    print(f"  loss_b={float(out_b.loss.detach()):.6f} loss_o={float(out_o.loss.detach()):.6f} loss_diff={loss_diff:.2e} max_grad_rel={max_g:.2e}")
    assert loss_diff < 2e-2 and max_g < 8e-2
    print("ALL_OPT_INKLING_GPU_PARITY_CHECKS_PASSED", flush=True)


@gpu_test_main(min_world_size=1, prefix="inkling2_kernels")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.cuda.set_device(ctx.device)
    record_check(checks, "softcapped_swiglu", lambda: test_softcapped_swiglu(ctx.device))
    record_check(checks, "rms_norms", lambda: test_rms_norms(ctx.device))
    record_check(checks, "attn_residual", lambda: test_attn_residual(ctx.device))
    record_check(checks, "message_gate_helpers", lambda: test_message_gate_helpers(ctx.device))
    record_check(checks, "chunked_head_ce", lambda: test_chunked_head_ce(ctx.device))
    record_check(checks, "e2e_inkling2_loop", lambda: test_e2e_inkling2_loop(ctx.device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
