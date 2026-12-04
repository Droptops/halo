"""Unit tests for the FlashAttention sliding-window mask skip and tiled wide-head causal attention tile planner."""

from unittest.mock import patch

import pytest
import torch
from transformers import Gemma2Config, Gemma4TextConfig, Glm4MoeLiteConfig, GptOssConfig, MistralConfig

from halo.kernels.tiled_causal_attention import tile_plan
from halo.models.attention import sdpa_flex_sliding
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG, TINY_GLM4_MOE_LITE_CONFIG


def _gemma4_config(head_dim: int = 256, global_head_dim: int = 512, dropout: float = 0.0) -> Gemma4TextConfig:
    return Gemma4TextConfig(
        **{
            **TINY_GEMMA4_WIDE_HEAD_CONFIG,
            "num_hidden_layers": 4,
            "head_dim": head_dim,
            "global_head_dim": global_head_dim,
            "attention_dropout": dropout,
            "layer_types": ["sliding_attention", "sliding_attention", "full_attention", "full_attention"],
        }
    )


@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("seq", [64, 512, 1024, 2048, 4096, 8192, 16384, 32768])
def test_tile_plan_bounds_scratch_memory_and_aligns(batch, seq):
    heads = 16
    budget = 256 * 1024 * 1024
    batch_chunk, q_tile = tile_plan(batch, heads, seq, max_scores_bytes=budget)
    assert 1 <= batch_chunk <= batch
    assert 1 <= q_tile <= seq
    if seq >= 64:
        assert q_tile % 64 == 0
    if 64 * heads * seq * 4 <= budget:
        assert batch_chunk * q_tile * heads * seq * 4 <= budget


@pytest.mark.parametrize("dims", [(0, 16, 1024), (1, 0, 1024), (1, 16, 0), (-1, 16, 1024)])
def test_tile_plan_rejects_non_positive_dims(dims):
    with pytest.raises(ValueError, match="expected positive"):
        tile_plan(*dims)


def test_config_sliding_uses_flash_across_model_families():
    assert sdpa_flex_sliding._config_sliding_uses_flash(_gemma4_config(head_dim=256, global_head_dim=512)) is True
    assert sdpa_flex_sliding._config_sliding_uses_flash(_gemma4_config(head_dim=512, global_head_dim=512)) is False
    assert sdpa_flex_sliding._config_sliding_uses_flash(_gemma4_config(head_dim=256, dropout=0.1)) is False
    assert sdpa_flex_sliding._config_sliding_uses_flash(MistralConfig(head_dim=128, sliding_window=1024)) is True
    assert sdpa_flex_sliding._config_sliding_uses_flash(Gemma2Config()) is False
    assert sdpa_flex_sliding._config_sliding_uses_flash(GptOssConfig(head_dim=64, sliding_window=128)) is False
    narrow_v = Glm4MoeLiteConfig(**{**TINY_GLM4_MOE_LITE_CONFIG, "v_head_dim": 16})
    assert sdpa_flex_sliding._config_sliding_uses_flash(narrow_v) is False


def test_flex_sliding_mask_skips_only_unpadded_causal_cuda_half_precision():
    cfg = _gemma4_config(head_dim=256, global_head_dim=512)
    fake_kernel = (lambda *a, **k: None, True)

    with (
        patch.object(sdpa_flex_sliding, "_causal_flash_kernel", lambda: fake_kernel),
        patch.object(sdpa_flex_sliding, "sdpa_mask", lambda *a, **k: "SDPA_MASK"),
        patch.object(sdpa_flex_sliding, "prepare_padding_mask", lambda m, *a: m),
        patch.object(sdpa_flex_sliding, "_ignore_causal_mask_sdpa", lambda pm, *a, **k: pm is None or bool(pm.all())),
    ):
        # Unpadded bf16 on CUDA with sliding window -> skips dense 4D mask.
        assert (
            sdpa_flex_sliding.flex_sliding_mask(
                2,
                2048,
                2048,
                local_size=1024,
                allow_is_causal_skip=True,
                dtype=torch.bfloat16,
                config=cfg,
                device="cuda",
            )
            is None
        )
        # All-ones 2D attention_mask (standard unpadded DataCollator) -> skips dense 4D mask.
        ones = torch.ones(2, 2048, dtype=torch.long)
        assert (
            sdpa_flex_sliding.flex_sliding_mask(
                2,
                2048,
                2048,
                attention_mask=ones,
                local_size=1024,
                allow_is_causal_skip=True,
                dtype=torch.bfloat16,
                config=cfg,
                device="cuda",
            )
            is None
        )
        # Padded 2D attention_mask -> keeps dense 4D mask for FlexAttention.
        padded = ones.clone()
        padded[1, -4:] = 0
        assert (
            sdpa_flex_sliding.flex_sliding_mask(
                2,
                2048,
                2048,
                attention_mask=padded,
                local_size=1024,
                allow_is_causal_skip=True,
                dtype=torch.bfloat16,
                config=cfg,
                device="cuda",
            )
            == "SDPA_MASK"
        )
        # Packed or VLM overlay sets allow_is_causal_skip=False -> keeps dense 4D mask.
        assert (
            sdpa_flex_sliding.flex_sliding_mask(
                1,
                2048,
                2048,
                local_size=1024,
                allow_is_causal_skip=False,
                dtype=torch.bfloat16,
                config=cfg,
                device="cuda",
            )
            == "SDPA_MASK"
        )
        # fp32, CPU, single-token decode, or non-zero KV offset -> keeps dense 4D mask.
        for kwargs in (
            {"dtype": torch.float32, "device": "cuda"},
            {"dtype": torch.bfloat16, "device": "cpu"},
            {"q_length": 1, "kv_length": 1, "dtype": torch.bfloat16, "device": "cuda"},
            {"q_length": 16, "kv_length": 32, "dtype": torch.bfloat16, "device": "cuda"},
            {"q_offset": 16, "kv_offset": 16, "dtype": torch.bfloat16, "device": "cuda"},
        ):
            call = {
                "batch_size": 1,
                "q_length": 2048,
                "kv_length": 2048,
                "local_size": 1024,
                "allow_is_causal_skip": True,
                "config": cfg,
                **kwargs,
            }
            assert sdpa_flex_sliding.flex_sliding_mask(**call) == "SDPA_MASK", kwargs


def test_flex_sliding_attention_reconstructs_window_if_flash_unavailable():
    """If an unmasked sliding call falls through to SDPA (e.g. fp32 on CPU), the window is never silently dropped."""
    torch.manual_seed(0)
    module = torch.nn.Module()
    module.is_causal = True
    module.num_key_value_groups = 1
    q = torch.randn(1, 2, 12, 16)
    k = torch.randn(1, 2, 12, 16)
    v = torch.randn(1, 2, 12, 16)
    out, _ = sdpa_flex_sliding.flex_sliding_attention(module, q, k, v, None, scaling=0.25, sliding_window=4)
    pos = torch.arange(12)
    mask = (pos[None] <= pos[:, None]) & (pos[:, None] - pos[None] < 4)
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=0.25).transpose(1, 2)
    full = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, scale=0.25).transpose(1, 2)
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-5)
    assert not torch.allclose(out, full, atol=1e-3)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
