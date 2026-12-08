#!/usr/bin/env python3
"""Hopper GPU parity tests for Nemotron-H fast Mamba-2 SSD, grouped gated RMSNorm, ReLU2, and SMPO chunked logprobs."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHRMSNormGated

from halo.kernels.nemotron_mamba2_ssd import (
    nemotron_grouped_gated_rmsnorm,
    nemotron_mamba2_ssd_scan,
    nemotron_relu2,
)
from halo.kernels.smpo_chunked_logprobs import smpo_chunked_linear_logprobs
from halo.models.families.nemotron_h import _grouped_chunk_scan
from tests.common.harness import gpu_test_main, record_check


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    return (af - bf).norm().item() / max(bf.norm().item(), 1e-12)


def test_mamba2_ssd_parity(device: torch.device) -> None:
    print("=== [1/4] nemotron_mamba2_ssd_scan (H=64, P=64, N=128, G=8, single & packed cu_seqlens) ===", flush=True)
    gen = torch.Generator(device=device).manual_seed(11)
    bsz, seqlen, heads, hdim, groups, state = 2, 512, 64, 64, 8, 128

    x0 = (torch.randn(bsz, seqlen, heads, hdim, device=device, generator=gen) * 0.5).bfloat16()
    dt0 = (torch.randn(bsz, seqlen, heads, device=device, generator=gen) - 2.0).bfloat16()
    A0 = (-torch.linspace(0.5, 4.0, heads, device=device, dtype=torch.float32))
    B0 = (torch.randn(bsz, seqlen, groups, state, device=device, generator=gen) * 0.2).bfloat16()
    C0 = (torch.randn(bsz, seqlen, groups, state, device=device, generator=gen) * 0.2).bfloat16()
    D0 = torch.linspace(0.5, 1.5, heads, device=device, dtype=torch.float32)
    bias0 = torch.linspace(-1.0, 0.5, heads, device=device, dtype=torch.float32)
    dy = torch.randn_like(x0)

    def make_inputs():
        return (
            x0.clone().requires_grad_(True),
            dt0.clone().requires_grad_(True),
            A0.clone().requires_grad_(True),
            B0.clone().requires_grad_(True),
            C0.clone().requires_grad_(True),
            D0.clone().requires_grad_(True),
            bias0.clone().requires_grad_(True),
        )

    xf, dtf, Af, Bf, Cf, Df, bf = make_inputs()
    yf, fs_f = nemotron_mamba2_ssd_scan(
        xf, dtf, Af, Bf, Cf, 128, Df, bf, None, True, (0.0, float("inf")), True
    )
    (yf.float() * dy.float()).sum().add(fs_f.float().pow(2).sum() * 0.01).backward()

    xr, dtr, Ar, Br, Cr, Dr, br = make_inputs()
    yr, fs_r = _grouped_chunk_scan(
        xr, dtr, Ar, Br, Cr, 128, Dr, br, None, True, (0.0, float("inf"))
    )
    (yr.float() * dy.float()).sum().add(fs_r.float().pow(2).sum() * 0.01).backward()

    errs = {
        "y": rel_l2(yf, yr),
        "fs": rel_l2(fs_f, fs_r),
        "dx": rel_l2(xf.grad, xr.grad),
        "ddt": rel_l2(dtf.grad, dtr.grad),
        "dA": rel_l2(Af.grad, Ar.grad),
        "dB": rel_l2(Bf.grad, Br.grad),
        "dC": rel_l2(Cf.grad, Cr.grad),
        "dD": rel_l2(Df.grad, Dr.grad),
        "dbias": rel_l2(bf.grad, br.grad),
    }
    print("  batched:", " ".join(f"{k}={v:.2e}" for k, v in errs.items()))
    for k, v in errs.items():
        assert v < 1.5e-2, f"batched {k} err={v}"

    # Packed varlen cu_seqlens check (3 docs: 193, 257, 130 tokens)
    lens = [193, 257, 130]
    total = sum(lens)
    xp = (torch.randn(1, total, heads, hdim, device=device, generator=gen) * 0.5).bfloat16()
    dtp = (torch.randn(1, total, heads, device=device, generator=gen) - 2.0).bfloat16()
    Bp = (torch.randn(1, total, groups, state, device=device, generator=gen) * 0.2).bfloat16()
    Cp = (torch.randn(1, total, groups, state, device=device, generator=gen) * 0.2).bfloat16()
    dyp = torch.randn_like(xp)
    cu_cpu = torch.tensor([0, 193, 450, 580], dtype=torch.long)
    cu_dev = cu_cpu.to(device=device)

    xp_f, dtp_f, Bp_f, Cp_f = [t.clone().requires_grad_(True) for t in (xp, dtp, Bp, Cp)]
    yp_f, _ = nemotron_mamba2_ssd_scan(
        xp_f, dtp_f, A0, Bp_f, Cp_f, 128, D0, bias0, None, True, (0.0, float("inf")), False,
        cu_seqlens=cu_dev, cu_seqlens_cpu=cu_cpu,
    )
    (yp_f.float() * dyp.float()).sum().backward()

    xp_r, dtp_r, Bp_r, Cp_r = [t.clone().requires_grad_(True) for t in (xp, dtp, Bp, Cp)]
    outs = []
    pos = 0
    for l in lens:
        o_doc, _ = _grouped_chunk_scan(
            xp_r[:, pos:pos + l], dtp_r[:, pos:pos + l], A0, Bp_r[:, pos:pos + l], Cp_r[:, pos:pos + l],
            128, D0, bias0, None, True, (0.0, float("inf")),
        )
        outs.append(o_doc)
        pos += l
    yp_r = torch.cat(outs, dim=1)
    (yp_r.float() * dyp.float()).sum().backward()
    perrs = {
        "y": rel_l2(yp_f, yp_r),
        "dx": rel_l2(xp_f.grad, xp_r.grad),
        "ddt": rel_l2(dtp_f.grad, dtp_r.grad),
        "dB": rel_l2(Bp_f.grad, Bp_r.grad),
        "dC": rel_l2(Cp_f.grad, Cp_r.grad),
    }
    print("  packed:", " ".join(f"{k}={v:.2e}" for k, v in perrs.items()))
    for k, v in perrs.items():
        assert v < 1.5e-2, f"packed {k} err={v}"


def test_grouped_gated_rmsnorm(device: torch.device) -> None:
    print("=== [2/4] nemotron_grouped_gated_rmsnorm (H=4096, G=8, group_size=512) ===", flush=True)
    gen = torch.Generator(device=device).manual_seed(22)
    x0 = torch.randn(2, 512, 4096, device=device, dtype=torch.bfloat16, generator=gen)
    g0 = torch.randn(2, 512, 4096, device=device, dtype=torch.bfloat16, generator=gen)
    w0 = (torch.randn(4096, device=device, generator=gen) * 0.3 + 1.0).bfloat16()
    dy = torch.randn_like(x0)

    xf, gf, wf = x0.clone().requires_grad_(True), g0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    yf = nemotron_grouped_gated_rmsnorm(xf, wf, gf, 512, 1e-5)
    yf.backward(dy)

    norm = NemotronHRMSNormGated(4096, 512, eps=1e-5).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(w0)
    xr, gr = x0.clone().requires_grad_(True), g0.clone().requires_grad_(True)
    yr = norm(xr, gr)
    yr.backward(dy)

    print(
        f"  y={rel_l2(yf, yr):.2e} dx={rel_l2(xf.grad, xr.grad):.2e} "
        f"dg={rel_l2(gf.grad, gr.grad):.2e} dw={rel_l2(wf.grad, norm.weight.grad):.2e}"
    )
    assert rel_l2(yf, yr) < 3e-3
    assert rel_l2(xf.grad, xr.grad) < 6e-3
    assert rel_l2(gf.grad, gr.grad) < 6e-3
    assert rel_l2(wf.grad, norm.weight.grad) < 6e-3


def test_relu2(device: torch.device) -> None:
    print("=== [3/4] nemotron_relu2 (N=4096, M=1856) ===", flush=True)
    gen = torch.Generator(device=device).manual_seed(33)
    x0 = torch.randn(4096, 1856, device=device, dtype=torch.bfloat16, generator=gen)
    dy = torch.randn_like(x0)
    xf = x0.clone().requires_grad_(True)
    yf = nemotron_relu2(xf)
    yf.backward(dy)
    xr = x0.float().detach().requires_grad_(True)
    yr = F.relu(xr).square()
    yr.backward(dy.float())
    print(f"  y={rel_l2(yf, yr):.2e} dx={rel_l2(xf.grad, xr.grad):.2e}")
    assert rel_l2(yf, yr) < 3e-3 and rel_l2(xf.grad, xr.grad) < 4e-3


def test_smpo_chunked_logprobs(device: torch.device) -> None:
    print("=== [4/4] smpo_chunked_linear_logprobs (V=131072, H=2688, T=3072, ~35% valid completions) ===", flush=True)
    gen = torch.Generator(device=device).manual_seed(44)
    t_len, hidden, vocab = 3072, 2688, 131072
    h0 = (torch.randn(1, t_len, hidden, device=device, generator=gen) * 0.2).bfloat16()
    w0 = (torch.randn(vocab, hidden, device=device, generator=gen) * 0.02).bfloat16()
    labels = torch.randint(0, vocab, (1, t_len), device=device, dtype=torch.long, generator=gen)
    # Simulate 4 chosen + 4 rejected packed docs with ~65% prompt masked
    for i in range(8):
        s = i * 384
        labels[0, s : s + 240] = -100
    flat_mask = labels[0, 1:] != -100
    is_chosen = torch.arange(t_len - 1, device=device) < (t_len // 2)
    # Non-uniform per-token weights simulating margin + SFT gradients
    g_lp = torch.randn(t_len - 1, device=device, dtype=torch.float32, generator=gen) * flat_mask.float() * 0.01

    hf, wf = h0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    lpf, mch_f, mrj_f = smpo_chunked_linear_logprobs(hf, wf, labels, flat_mask, is_chosen)
    (lpf * g_lp).sum().backward()

    hr, wr = h0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    logits_r = F.linear(hr[0, :-1], wr).float()
    lpr = F.log_softmax(logits_r, dim=-1).gather(-1, labels[0, 1:].clamp(min=0).unsqueeze(-1)).squeeze(-1)
    lpr = lpr.masked_fill(~flat_mask, 0.0)
    (lpr * g_lp).sum().backward()
    mch_r = logits_r[flat_mask & is_chosen].mean()
    mrj_r = logits_r[flat_mask & ~is_chosen].mean()

    lp_diff = (lpf.detach() - lpr.detach()).abs().max().item()
    mch_diff = abs(float(mch_f) - float(mch_r))
    mrj_diff = abs(float(mrj_f) - float(mrj_r))
    dh_err = rel_l2(hf.grad, hr.grad)
    dw_err = rel_l2(wf.grad, wr.grad)
    print(f"  lp_max_diff={lp_diff:.2e} mch_diff={mch_diff:.2e} mrj_diff={mrj_diff:.2e} dh={dh_err:.2e} dw={dw_err:.2e}")
    assert lp_diff < 1e-3 and mch_diff < 1e-4 and mrj_diff < 1e-4 and dh_err < 5e-3 and dw_err < 6e-3
    print("ALL_OPT_NEMOTRON_GPU_PARITY_CHECKS_PASSED", flush=True)


@gpu_test_main(min_world_size=1, prefix="nemotron_fast_ssd")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.cuda.set_device(ctx.device)
    record_check(checks, "mamba2_ssd_parity", lambda: test_mamba2_ssd_parity(ctx.device))
    record_check(checks, "grouped_gated_rmsnorm", lambda: test_grouped_gated_rmsnorm(ctx.device))
    record_check(checks, "relu2", lambda: test_relu2(ctx.device))
    record_check(checks, "smpo_chunked_logprobs", lambda: test_smpo_chunked_logprobs(ctx.device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
