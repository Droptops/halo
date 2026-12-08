"""CPU unit tests for Nemotron-H fast SSD, grouped gated RMSNorm, ReLU2, and SMPO chunked logprobs fallbacks."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHRMSNormGated

from halo.kernels.nemotron_mamba2_ssd import nemotron_grouped_gated_rmsnorm, nemotron_relu2
from halo.kernels.smpo_chunked_logprobs import smpo_chunked_linear_logprobs


def test_cpu_fallbacks_exact():
    torch.manual_seed(0)
    # Grouped gated RMSNorm
    norm = NemotronHRMSNormGated(hidden_size=32, group_size=8, eps=1e-5)
    x = torch.randn(2, 6, 32, requires_grad=True)
    g = torch.randn(2, 6, 32, requires_grad=True)
    y_ref = norm(x, g)
    y_got = nemotron_grouped_gated_rmsnorm(x, norm.weight, g, norm.group_size, norm.variance_epsilon)
    torch.testing.assert_close(y_got, y_ref, rtol=1e-5, atol=1e-6)

    # ReLU2
    z = torch.randn(4, 16)
    torch.testing.assert_close(nemotron_relu2(z), F.relu(z).square(), rtol=1e-6, atol=1e-6)

    # SMPO chunked linear logprobs (CPU fallback)
    h = torch.randn(1, 10, 16, requires_grad=True)
    w = torch.randn(64, 16, requires_grad=True)
    labels = torch.tensor([[-100, -100, 3, 5, 7, -100, -100, 9, 11, 13]])
    flat_mask = labels[0, 1:] != -100
    is_chosen = torch.tensor([True, True, True, True, False, False, False, False, False])

    lp, m_ch, m_rj = smpo_chunked_linear_logprobs(h, w, labels, flat_mask, is_chosen)
    logits = F.linear(h[0, :-1], w).float()
    logp_ref = F.log_softmax(logits, dim=-1).gather(-1, labels[0, 1:].clamp(min=0).unsqueeze(-1)).squeeze(-1)
    logp_ref = logp_ref.masked_fill(~flat_mask, 0.0)
    torch.testing.assert_close(lp, logp_ref, rtol=1e-5, atol=1e-6)
    ch_mask = flat_mask & is_chosen
    rj_mask = flat_mask & ~is_chosen
    torch.testing.assert_close(m_ch, logits[ch_mask].mean(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(m_rj, logits[rj_mask].mean(), rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
