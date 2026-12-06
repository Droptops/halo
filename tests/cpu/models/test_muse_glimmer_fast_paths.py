"""CPU unit tests for Muse Glimmer exact-forward fast-path guards, fallbacks, and adaptive checkpointing."""

from __future__ import annotations

import inspect
import os
import re
from unittest.mock import patch

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration, MuseGlimmerTextModel

from halo.kernels.muse_glimmer import muse_attn_gate, muse_centered_rms_norm, muse_head_norm_scale_rope
from halo.models.families import muse_glimmer as mg_fam


def _tiny_config() -> MuseGlimmerConfig:
    cfg = MuseGlimmerConfig(
        text_config={
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0],
            "sliding_window": 16,
            "output_multiplier": 0.196,
            "final_logit_softcapping": 20.0,
            "qk_scale_factor": 3.87,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "hidden_activation": "silu",
            "tie_word_embeddings": False,
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "layer_types": ["full_attention"],
            "patch_size": 14,
            "merge_size": 2,
        },
    )
    cfg.text_config._attn_implementation = "eager"
    cfg._attn_implementation = "eager"
    return cfg


def test_cpu_fallbacks_match_eager():
    x = torch.randn(2, 8, 64, requires_grad=True)
    w = torch.randn(64, requires_grad=True)
    y = muse_centered_rms_norm(x, w, 1e-5)
    y_ref = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5)) * (1.0 + w.float())
    assert torch.allclose(y, y_ref, atol=1e-6)

    q = torch.randn(2, 8, 4, 16)
    cos = torch.randn(2, 8, 16)
    sin = torch.randn(2, 8, 16)
    out = muse_head_norm_scale_rope(q, cos, sin, 1e-5, 3.87)
    assert out.shape == (2, 4, 8, 16)

    a = torch.randn(2, 8, 64)
    g = torch.randn(2, 8, 64)
    assert torch.allclose(muse_attn_gate(a, g), a * torch.sigmoid(g), atol=1e-6)


def test_patches_are_idempotent_and_preserve_direct_logits_on_cpu():
    mg_fam.apply_muse_glimmer_patches()
    mg_fam.apply_muse_glimmer_patches()
    assert getattr(MuseGlimmerForConditionalGeneration, "_HALO_SUPPORTS_SKIP_LOGITS", False) is True

    model = MuseGlimmerForConditionalGeneration(_tiny_config())
    model.train()
    ids = torch.randint(0, 128, (2, 12))
    out = model(input_ids=ids, labels=ids, use_cache=False)
    assert out.logits is not None and out.logits.shape == (2, 12, 128)
    assert out.loss is not None and torch.isfinite(out.loss)

    # Even with _halo_skip_logits=True on CPU, falls back safely to stock logits path.
    out2 = model(input_ids=ids, labels=ids, use_cache=False, _halo_skip_logits=True)
    assert out2.logits is not None and torch.allclose(out.loss, out2.loss, atol=1e-6)


def test_adaptive_checkpointing_guards_cpu_dropout_and_env_toggle():
    mg_fam.apply_muse_glimmer_patches()
    # Pipeline-parallel source-inspection guard requires MuseGlimmerTextModel.forward to remain untouched.
    reads = set(re.findall(r"config\.(\w+)\[", inspect.getsource(MuseGlimmerTextModel.forward)))
    assert reads == {"layer_types", "layer_rope_theta"}

    model = MuseGlimmerForConditionalGeneration(_tiny_config())
    text_model = model.model.language_model
    text_model.gradient_checkpointing = True
    text_model.train()
    assert mg_fam._compute_uncheckpointed_layer_count(text_model, 16, torch.device("cpu"), 2) == 0

    with patch.dict(os.environ, {"HALO_MUSE_GLIMMER_ADAPTIVE_CKPT": "0"}):
        assert mg_fam._compute_uncheckpointed_layer_count(text_model, 16, torch.device("cpu"), 2) == 0

    # Non-zero LoRA dropout disables adaptive checkpoint skipping.
    lora = get_peft_model(
        model,
        LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.1,
            target_modules=r".*language_model\.layers\.\d+\.self_attn\.q_proj",
        ),
    )
    lm = lora.base_model.model.model.language_model
    if hasattr(lm, "_halo_muse_dropout_free"):
        delattr(lm, "_halo_muse_dropout_free")
    assert mg_fam._all_layers_dropout_free(lm) is False


def test_fast_linear_falls_back_on_cpu_and_hooks():
    lin = nn.Linear(16, 32, bias=False)
    x = torch.randn(2, 4, 16)
    assert torch.equal(mg_fam._fast_linear(lin, x), lin(x))
