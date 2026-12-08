"""CPU unit tests for Inkling 2 / Inkling-2-Mini Triton fast-path fallbacks, guards, and patch idempotence."""

from __future__ import annotations

import inspect
import os
from unittest.mock import patch

import pytest
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.kernels.inkling2 import (
    inkling2_attn_residual,
    inkling2_dual_norm_cat,
    inkling2_message_mix,
    inkling2_rms_norm,
    inkling2_softcapped_swiglu,
    inkling2_unweighted_rms_norm,
)
from halo.models.families import inkling2 as ink2_fam
from tests.common.inkling2 import excite_messages
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model


def test_cpu_fallbacks_match_eager():
    torch.manual_seed(0)
    g = torch.randn(4, 32, requires_grad=True)
    u = torch.randn(4, 32, requires_grad=True)
    y = inkling2_softcapped_swiglu(g, u, 15.0, 15.0)
    y_ref = torch.tanh(g / 15.0) * 15.0 * torch.sigmoid(g) * torch.tanh(u / 15.0) * 15.0
    torch.testing.assert_close(y, y_ref, rtol=1e-5, atol=1e-6)

    x = torch.randn(2, 6, 32, requires_grad=True)
    w = torch.randn(32, requires_grad=True)
    torch.testing.assert_close(
        inkling2_rms_norm(x, w, 1e-6),
        w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)),
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        inkling2_unweighted_rms_norm(x, 1e-6),
        x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6),
        rtol=1e-5,
        atol=1e-6,
    )

    blocks = torch.randn(2, 5, 3, 32)
    partial = torch.randn(2, 5, 32)
    q = torch.randn(3, 32)
    out = inkling2_attn_residual(blocks, partial, q, eps=1e-6)
    assert out.shape == (2, 5, 3, 32)

    h = torch.randn(2, 5, 32)
    m = torch.randn(2, 5, 32)
    dnc = inkling2_dual_norm_cat(h, m, 1e-6, torch.float32)
    assert dnc.shape == (2, 5, 64)

    fp = torch.randn(2, 5, 32)
    mp = torch.randn(2, 5, 32)
    mix = inkling2_message_mix(h, m, fp, mp)
    torch.testing.assert_close(mix, (1.0 - torch.tanh(fp)) * h + torch.tanh(mp) * m, rtol=1e-5, atol=1e-6)


def test_patches_idempotent_and_preserve_text_model_forward():
    ink2_fam.apply_inkling2_patches()
    ink2_fam.apply_inkling2_patches()
    src = inspect.getsource(loop_modeling.Inkling2LoopTextModel.forward)
    assert "self.layers" in src

    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["inkling2_loop"]).train()
    excite_messages(model)
    ids = torch.randint(0, 64, (1, 12))
    out = model(input_ids=ids, labels=ids, use_cache=False, _halo_skip_logits=True)
    # On CPU, _can_use_chunked_head_ce returns False and falls back cleanly to eager logits+loss.
    assert out.logits is not None and torch.isfinite(out.loss)

    with patch.dict(os.environ, {"HALO_INKLING2_FAST_KERNELS": "0", "HALO_INKLING2_ADAPTIVE_CKPT": "0"}):
        assert ink2_fam._inkling2_fast_kernels_enabled() is False
        assert ink2_fam._select_uncheckpointed_inkling2_layers(model.model.language_model, 12, torch.device("cpu")) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
