"""Unit tests for pure sliding-window mask detection, cached SDPA bias, tiled causal planner, and fused fallbacks."""

import pytest
import torch

from halo.kernels.fused_rms_norm import gemma_rms_norm
from halo.kernels.fused_rope import fused_single_tensor_rope
from halo.kernels.tiled_causal_attention import tile_plan
from halo.models.attention import sdpa_flex_sliding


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


def test_is_pure_sliding_causal_mask_accepts_only_unpadded_non_packed_masks():
    seq = 64
    pos = torch.arange(seq)
    causal = (pos[None] <= pos[:, None])[None, None].expand(2, 1, seq, seq).contiguous()
    sliding = (
        ((pos[None] <= pos[:, None]) & (pos[:, None] - pos[None] < 16))[None, None].expand(2, 1, seq, seq).clone()
    )

    # Exact full causal and sliding-window causal masks match their window.
    assert sdpa_flex_sliding._is_pure_sliding_causal_mask(causal, None) is True
    assert sdpa_flex_sliding._is_pure_sliding_causal_mask(causal, 64) is True
    assert sdpa_flex_sliding._is_pure_sliding_causal_mask(causal, 128) is True
    assert sdpa_flex_sliding._is_pure_sliding_causal_mask(causal, 16) is False
    assert sdpa_flex_sliding._is_pure_sliding_causal_mask(sliding, 16) is True
    assert sdpa_flex_sliding._is_pure_sliding_causal_mask(sliding, None) is False
    assert sdpa_flex_sliding._is_pure_sliding_causal_mask(sliding, 32) is False

    # Packed two-document mask must be rejected (cannot run dense FlashAttention backward).
    doc = pos >= 32
    packed = ((pos[None] <= pos[:, None]) & (doc[None] == doc[:, None]))[None, None]
    assert sdpa_flex_sliding._is_pure_sliding_causal_mask(packed, None) is False
    packed_sliding = packed & ((pos[:, None] - pos[None] < 16)[None, None])
    assert sdpa_flex_sliding._is_pure_sliding_causal_mask(packed_sliding, 16) is False

    # Padded mask (trailing key/query masked out in batch row 1) must be rejected.
    padded = causal.clone()
    padded[1, 0, -4:, :] = False
    assert sdpa_flex_sliding._is_pure_sliding_causal_mask(padded, None) is False


def test_cached_attn_bias_matches_boolean_mask_and_reuses_buffer():
    pos = torch.arange(16)
    mask = (pos[None] <= pos[:, None])[None, None]
    bias_bf16 = sdpa_flex_sliding._cached_attn_bias(mask, torch.bfloat16)
    assert bias_bf16.dtype == torch.bfloat16
    assert sdpa_flex_sliding._cached_attn_bias(mask, torch.bfloat16) is bias_bf16
    assert (bias_bf16[mask] == 0).all()
    assert torch.isneginf(bias_bf16[~mask]).all()


def test_cpu_fallbacks_for_fused_rope_and_gemma_rms_norm():
    torch.manual_seed(0)
    x = torch.randn(2, 12, 4, 16, requires_grad=True)
    cos = torch.randn(2, 12, 16)
    sin = torch.randn(2, 12, 16)
    out = fused_single_tensor_rope(x, cos, sin, unsqueeze_dim=2)
    half = x.shape[-1] // 2
    expected = (x * cos.unsqueeze(2)) + (torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin.unsqueeze(2))
    torch.testing.assert_close(out, expected)

    h = torch.randn(2, 12, 32, requires_grad=True)
    w = torch.ones(32, requires_grad=True)
    norm_out = gemma_rms_norm(h, w, 1e-6)
    ref_out = torch.nn.functional.rms_norm(h, (32,), w, 1e-6)
    assert torch.equal(norm_out, ref_out)
    assert torch.equal(gemma_rms_norm(h, None, 1e-6), torch.nn.functional.rms_norm(h, (32,), None, 1e-6))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
