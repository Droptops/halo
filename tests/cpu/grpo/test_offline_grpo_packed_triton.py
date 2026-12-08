"""CPU unit tests for Offline GRPO packed Triton log-prob guards and Qwen3 fast-path fallbacks."""

from __future__ import annotations

import inspect
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3Model

from halo.kernels.offline_grpo_logprobs import triton_selective_head_logprobs
from halo.kernels.qwen3 import qwen3_head_norm_rope, qwen3_rms_norm
from halo.models.families import qwen3 as q3_fam
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.models import TINY_QWEN3_CONFIG


def test_cpu_fallbacks_match_eager():
    x = torch.randn(2, 8, 64, requires_grad=True)
    w = torch.randn(64, requires_grad=True)
    y = qwen3_rms_norm(x, w, 1e-6)
    y_ref = w * (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype)
    assert torch.allclose(y, y_ref, atol=1e-6)

    q = torch.randn(2, 8, 4, 16)
    qw = torch.randn(16)
    cos = torch.randn(2, 8, 16)
    sin = torch.randn(2, 8, 16)
    out = qwen3_head_norm_rope(q, qw, cos, sin, 1e-6)
    assert out.shape == (2, 4, 8, 16)

    h = torch.randn(12, 64, requires_grad=True)
    lw = torch.randn(128, 64, requires_grad=True)
    tgt = torch.randint(0, 128, (12,))
    lp = triton_selective_head_logprobs(h, lw, None, tgt, temperature=1.0)
    lp_ref = torch.log_softmax((h @ lw.t()).float(), dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(lp, lp_ref, atol=1e-5)


def test_qwen3_patches_idempotent_and_preserve_model_forward():
    q3_fam.apply_qwen3_patches()
    q3_fam.apply_qwen3_patches()
    # Qwen3Model.forward is untouched so PP source-inspection tests remain exact.
    src = inspect.getsource(Qwen3Model.forward)
    assert "self.layers" in src

    model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG)).train()
    ids = torch.randint(0, 128, (2, 10))
    out = model(input_ids=ids, labels=ids, use_cache=False)
    assert out.logits is not None and torch.isfinite(out.loss)


def test_packed_triton_guard_refuses_cpu_and_env_toggle():
    model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG)).train()
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer._pp_runner = None
    trainer._armed_completion_term = None
    trainer._armed_candidate_ids = None
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=False)
    ids = torch.randint(0, 128, (2, 10))
    assert trainer._can_use_packed_triton_logps(model, ids) is False
    with patch.dict(os.environ, {"HALO_OFFLINE_GRPO_PACKED_TRITON": "0"}):
        assert trainer._can_use_packed_triton_logps(model, ids) is False

    # Adaptive checkpointing returns 0 on CPU and when disabled.
    assert q3_fam.compute_uncheckpointed_decoder_layers(model.model, 16, torch.device("cpu"), 2) == 0
    with patch.dict(os.environ, {"HALO_OFFLINE_GRPO_ADAPTIVE_CKPT": "0"}):
        assert q3_fam.compute_uncheckpointed_decoder_layers(model.model, 16, torch.device("cpu"), 2) == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
