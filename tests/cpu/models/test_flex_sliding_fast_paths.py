"""Unit tests for pure sliding-window mask detection, cached SDPA bias, tiled causal planner, and fused fallbacks."""

from unittest.mock import patch

import pytest
import torch
from torch.nn.attention import flex_attention as flex_attention_module
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

from halo.kernels.fused_rms_norm import gemma_rms_norm
from halo.kernels.fused_rope import fused_single_tensor_rope
from halo.kernels.tiled_causal_attention import tile_plan
from halo.models.attention import sdpa_flex_sliding
from tests.common.attention_stubs import causal_attention
from tests.common.flex_sliding import flex_sliding_on_cpu, no_device_check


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


def _causal_bool_mask(batch: int, seq: int, window: int | None = None) -> torch.Tensor:
    pos = torch.arange(seq)
    mask = pos[None] <= pos[:, None]
    if window is not None:
        mask = mask & ((pos[:, None] - pos[None]) < window)
    return mask[None, None].expand(batch, 1, seq, seq).contiguous()


def test_flash_bwd_supports_call_deterministic_boundaries(monkeypatch):
    monkeypatch.delenv("FLASH_ATTENTION_DETERMINISTIC", raising=False)
    for impl in ("fa3", "fa2"):
        for dim in (64, 128, 136, 256):
            assert sdpa_flex_sliding._flash_bwd_supports_call(impl, dim) is True

    monkeypatch.setenv("FLASH_ATTENTION_DETERMINISTIC", "1")
    assert sdpa_flex_sliding._flash_bwd_supports_call("fa3", 64) is True
    assert sdpa_flex_sliding._flash_bwd_supports_call("fa3", 128) is True
    assert sdpa_flex_sliding._flash_bwd_supports_call("fa3", 136) is False
    assert sdpa_flex_sliding._flash_bwd_supports_call("fa3", 256) is False
    assert sdpa_flex_sliding._flash_bwd_supports_call("fa2", 256) is True

    monkeypatch.delenv("FLASH_ATTENTION_DETERMINISTIC", raising=False)
    prev = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        assert sdpa_flex_sliding._flash_bwd_supports_call("fa3", 128) is True
        assert sdpa_flex_sliding._flash_bwd_supports_call("fa3", 256) is False
        assert sdpa_flex_sliding._flash_bwd_supports_call("fa2", 256) is True
    finally:
        torch.use_deterministic_algorithms(prev)


@pytest.mark.parametrize(
    ("batch", "seq", "window", "use_mask", "expected"),
    [
        # Below _EXACT_SDPA_FLASH_BWD_MIN_TOKENS (2048): must stay on matched native SDPA backward.
        (1, 128, 1024, True, False),
        (1, 512, 1024, True, False),
        (1, 1024, 1024, True, False),
        (1, 1024, None, False, False),
        (2, 1016, 1024, True, False),
        (1, 2040, None, False, False),
        # At and above _EXACT_SDPA_FLASH_BWD_MIN_TOKENS (2048): eligible when pure & aligned.
        (2, 1024, 1024, True, True),
        (5, 1024, 1024, True, True),
        (4, 512, 1024, True, True),
        (2, 1024, 1024, False, True),
        (1, 2048, None, False, True),
        # Maskless call past sliding_window (G2): must reject to avoid forward/backward window mismatch.
        (2, 1025, 1024, False, False),
        (2, 2048, 1024, False, False),
        # Masked call with unaligned seq (seq % 8 != 0) even when B * S >= 2048: must reject.
        (3, 1023, 1024, True, False),
    ],
)
def test_sdpa_flash_bwd_serves_boundaries(monkeypatch, batch, seq, window, use_mask, expected):
    monkeypatch.delenv("FLASH_ATTENTION_DETERMINISTIC", raising=False)
    q = torch.empty(batch, 4, seq, 256, dtype=torch.bfloat16)
    k = torch.empty(batch, 2, seq, 256, dtype=torch.bfloat16)
    v = torch.empty(batch, 2, seq, 256, dtype=torch.bfloat16)
    mask = _causal_bool_mask(batch, seq, window) if use_mask else None
    assert sdpa_flex_sliding._sdpa_flash_bwd_serves(q, k, v, mask, window, "fa3") is expected


def test_sdpa_flash_bwd_serves_rejects_bad_shapes_and_packed_or_padded_masks(monkeypatch):
    monkeypatch.delenv("FLASH_ATTENTION_DETERMINISTIC", raising=False)
    # Shape rejections even above token floor
    for q_shape, k_shape, v_shape in (
        ((2048, 4, 1, 256), (2048, 2, 1, 256), (2048, 2, 1, 256)),  # seq == 1
        ((2, 4, 1024, 256), (2, 2, 1025, 256), (2, 2, 1025, 256)),  # q_len != kv_len
        ((2, 4, 1024, 256), (2, 2, 1024, 256), (2, 2, 1024, 128)),  # q_dim != v_dim
        ((2, 4, 1024, 8), (2, 2, 1024, 8), (2, 2, 1024, 8)),  # head_dim < FLEX_MIN_HEAD_DIM
        ((2, 4, 1024, 512), (2, 2, 1024, 512), (2, 2, 1024, 512)),  # head_dim > FLASH_MAX_HEAD_DIM
        ((2, 4, 1024, 20), (2, 2, 1024, 20), (2, 2, 1024, 20)),  # head_dim % 8 != 0
    ):
        q, k, v = (torch.empty(s, dtype=torch.bfloat16) for s in (q_shape, k_shape, v_shape))
        assert sdpa_flex_sliding._sdpa_flash_bwd_serves(q, k, v, None, None, "fa3") is False

    # Packed and padded masks rejected at B=2, S=1024 (B*S = 2048)
    q = torch.empty(2, 4, 1024, 256, dtype=torch.bfloat16)
    k = torch.empty(2, 2, 1024, 256, dtype=torch.bfloat16)
    pos = torch.arange(1024)
    doc = pos >= 512
    packed = ((pos[None] <= pos[:, None]) & (doc[None] == doc[:, None]))[None, None].expand(2, 1, 1024, 1024).clone()
    assert sdpa_flex_sliding._sdpa_flash_bwd_serves(q, k, k, packed, 1024, "fa3") is False
    padded = _causal_bool_mask(2, 1024, 1024).clone()
    padded[1, 0, -8:, :] = False
    assert sdpa_flex_sliding._sdpa_flash_bwd_serves(q, k, k, padded, 1024, "fa3") is False


def test_flex_sliding_attention_routing_boundaries_and_deterministic_fallbacks(monkeypatch):
    """End-to-end routing checks on flex_sliding_attention across CudaLike CPU guard, low-token SDPA fallback,
    high-token _ExactSDPAFwdFlashBwd, maskless sliding-window guard, _ExactFlexFwdFlashBwd, and deterministic fallbacks."""
    monkeypatch.delenv("FLASH_ATTENTION_DETERMINISTIC", raising=False)
    monkeypatch.setattr(sdpa_flex_sliding, "is_hopper_gpu", lambda: True)
    monkeypatch.setattr(sdpa_flex_sliding, "_flash_backward_kernel", lambda: ("fa3", lambda *a, **k: None))
    monkeypatch.setattr(sdpa_flex_sliding, "row_block_masks", lambda mask: ["fake_block_mask"])

    def _route(
        batch: int,
        seq: int,
        dim: int,
        window: int | None,
        use_mask: bool,
        det_env: str = "0",
        *,
        real_cuda_device: bool = True,
    ) -> str:
        seen: list[str] = []
        q = torch.zeros(batch, 4, seq, dim, dtype=torch.bfloat16, requires_grad=True)
        k = torch.zeros(batch, 2, seq, dim, dtype=torch.bfloat16, requires_grad=True)
        v = torch.zeros(batch, 2, seq, dim, dtype=torch.bfloat16, requires_grad=True)
        mask = _causal_bool_mask(batch, seq, window) if use_mask else None
        mod = causal_attention(4, 2, dim, scaling=1.0, sliding_window=window)

        def _ret(tag: str, tensor: torch.Tensor):
            seen.append(tag)
            return tensor.transpose(1, 2)

        device_ctx = (
            patch.object(sdpa_flex_sliding, "_flash_bwd_device_ok", lambda _t: True)
            if real_cuda_device
            else patch.object(sdpa_flex_sliding, "_flash_bwd_device_ok", sdpa_flex_sliding._flash_bwd_device_ok)
        )
        with (
            patch.dict("os.environ", {"FLASH_ATTENTION_DETERMINISTIC": det_env}),
            device_ctx,
            patch.object(sdpa_flex_sliding._ExactFlexFwdFlashBwd, "apply", lambda q_, *a: _ret("flex_flash", q_)),
            patch.object(sdpa_flex_sliding, "_block_sparse_attention", lambda q_, *a: _ret("block_sparse", q_)),
            patch.object(sdpa_flex_sliding._ExactSDPAFwdFlashBwd, "apply", lambda q_, *a: _ret("sdpa_flash", q_)),
            patch.dict(
                sdpa_flex_sliding.ALL_ATTENTION_FUNCTIONS._global_mapping,
                {"sdpa": lambda m_, q_, *a, **kw: (_ret("sdpa", q_), None)},
            ),
        ):
            flex_sliding_on_cpu(mod, q, k, v, mask, scaling=1.0, sliding_window=window)
        assert len(seen) == 1, seen
        return seen[0]

    # Regression: CudaLike CPU tensors (device.type == 'cpu') must NEVER enter CUDA FlashAttention backward even on Hopper.
    assert _route(1, 2048, 256, 1024, True, "0", real_cuda_device=False) == "block_sparse"
    assert _route(2, 1024, 256, 1024, True, "0", real_cuda_device=False) == "sdpa"

    # Low-token short/window-edge causal calls stay on matched native SDPA.
    assert _route(1, 1024, 256, 1024, True, "0") == "sdpa"
    assert _route(1, 512, 256, 1024, True, "0") == "sdpa"
    # High-token calls at/below window enter _ExactSDPAFwdFlashBwd when non-deterministic, else fall back to SDPA.
    assert _route(2, 1024, 256, 1024, True, "0") == "sdpa_flash"
    assert _route(5, 1024, 256, 1024, True, "0") == "sdpa_flash"
    assert _route(2, 1024, 256, 1024, True, "1") == "sdpa"
    assert _route(2, 1024, 128, 1024, True, "1") == "sdpa_flash"
    # Maskless call past sliding_window (G2) falls back to native SDPA.
    assert _route(2, 2048, 256, 1024, False, "0") == "sdpa"
    # Masked call past sliding_window enters _ExactFlexFwdFlashBwd, falling back to _block_sparse_attention on det=1 hdim=256.
    assert _route(1, 2048, 256, 1024, True, "0") == "flex_flash"
    assert _route(1, 2048, 256, 1024, True, "1") == "block_sparse"
    assert _route(1, 2048, 128, 1024, True, "1") == "flex_flash"

    # HALO_FLEX_SLIDING=0 cleanly disables sdpa_flex_sliding at resolution time.
    cfg = Gemma4TextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=256,
        global_head_dim=512,
        num_global_key_value_heads=1,
        sliding_window=1024,
        layer_types=["sliding_attention", "full_attention"],
        enable_moe_block=False,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
    )
    with patch.object(torch.cuda, "is_available", lambda: True):
        monkeypatch.setenv("HALO_FLEX_SLIDING", "0")
        assert sdpa_flex_sliding.resolve_flex_sliding_attn_implementation(cfg, "sdpa") == "sdpa"


def test_warm_flex_sliding_kernels_on_cpu_skips_hopper_lse_warmup(monkeypatch):
    """Regression: calling warm_flex_sliding_kernels(..., device=cpu) on a Hopper host must warm only the 2 standard
    FlexAttention graphs per call (training + forward-only) and never the Hopper-CUDA FA3 return_lse=True graph."""
    cfg = Gemma4TextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        global_head_dim=128,
        num_global_key_value_heads=1,
        sliding_window=32,
        layer_types=["sliding_attention", "full_attention"],
        enable_moe_block=False,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
    )
    cfg._attn_implementation = sdpa_flex_sliding.register_flex_sliding_attention()
    model = Gemma4ForCausalLM(cfg).to(torch.bfloat16).train()
    seen_return_lse: list[bool] = []
    real_flex = flex_attention_module.flex_attention

    def spy_flex(*args, **kwargs):
        seen_return_lse.append(bool(kwargs.get("return_lse", False)))
        return real_flex(*args, **kwargs)

    monkeypatch.setattr(sdpa_flex_sliding, "is_hopper_gpu", lambda: True)
    monkeypatch.setattr(sdpa_flex_sliding, "_flash_backward_kernel", lambda: ("fa3", lambda *a, **k: None))
    with (
        patch.object(flex_attention_module, "_validate_device", no_device_check),
        patch.object(sdpa_flex_sliding, "_compiled_flex", spy_flex),
    ):
        sdpa_flex_sliding.warm_flex_sliding_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))

    expected_calls = 2 * len(sdpa_flex_sliding.flex_attention_calls(model))
    assert expected_calls == 4  # premise: 1 sliding call (hdim=64) + 1 global call (hdim=128), x2 each
    assert len(seen_return_lse) == expected_calls
    assert not any(seen_return_lse), f"unexpected return_lse=True on CPU warmup: {seen_return_lse}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
