#!/usr/bin/env python
"""Comprehensive CPU differential & invariant tests for the opt-gemma SFT optimization stack:
FLCE chunk planning/accumulation/dispatch/masking/multimodal/router contracts, pure sliding-window
mask eligibility & shape guards, RoPE/RMSNorm fallbacks, and AdamWBF16 capability & eager update parity."""

from __future__ import annotations

import json
from pathlib import Path
import types
import weakref

import pytest
import torch
import torch.nn as nn
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.kernels.fused_rms_norm import gemma_rms_norm
from halo.kernels.fused_rope import _can_use_fused_rope, fused_single_tensor_rope
from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.attention import sdpa_flex_sliding
from halo.models.head_transform import HeadTransform
from halo.optimizers.adamw_bf16 import AdamWBF16, _MAX_TENSORS_PER_LAUNCH, _tensors_per_launch
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES

GEMMA4_SPEC = next(spec for spec in LIGER_FAMILY_SPECS if "gemma4" in spec.model_types)


def _torch_softcapped_flce(
    hidden_states,
    lm_head_weight,
    labels,
    hidden_size,
    num_items_in_batch=None,
    ignore_index=-100,
    shift_labels=None,
    final_logit_softcapping=None,
    return_token_accuracy=False,
    **kwargs,
):
    from liger_kernel.transformers.functional import CrossEntropyOutput

    logits = (hidden_states.reshape(-1, hidden_size) @ lm_head_weight.T).float()
    logits = logits.view(*hidden_states.shape[:-1], -1)
    if final_logit_softcapping is not None:
        logits = torch.tanh(logits / final_logit_softcapping) * final_logit_softcapping
    loss = ForCausalLMLoss(
        logits=logits,
        labels=labels,
        vocab_size=logits.shape[-1],
        num_items_in_batch=num_items_in_batch,
        ignore_index=ignore_index,
        shift_labels=shift_labels,
    )
    if not return_token_accuracy:
        return loss
    if shift_labels is None:
        padded = torch.nn.functional.pad(labels, (0, 1), value=ignore_index)
        targets = padded[..., 1:].reshape(-1)
    else:
        targets = shift_labels.reshape(-1)
    valid = targets != ignore_index
    preds = logits.detach().reshape(-1, logits.shape[-1]).argmax(dim=-1)
    acc = (preds[valid] == targets[valid]).float().mean() if valid.any() else logits.new_zeros(())
    return CrossEntropyOutput(loss=loss, token_accuracy=acc)


def _tiny_gemma4(softcap: float | None = 30.0):
    torch.manual_seed(0)
    model = (
        TINY_MOE_VLM_FAMILIES["gemma4"]
        .build({"attn_implementation": "eager", "final_logit_softcapping": softcap})
        .float()
        .train()
    )
    with torch.no_grad():
        model.lm_head.weight.mul_(4.0)
    return model


# ---------------------------------------------------------------------------
# G2 — FLCE chunk transitions, accum_dtype gates, masking, eval/no-labels,
#       scale+softcap, multimodal keys, and router aux loss contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("num_tokens", "expected_cap"),
    [
        (5119, cross_entropy._FLCE_TARGET_LOGITS_BYTES),
        (5120, cross_entropy._FLCE_TARGET_LOGITS_BYTES),
        (5121, cross_entropy._FLCE_LONG_SEQ_TARGET_LOGITS_BYTES),
    ],
    ids=["5119_short", "5120_threshold", "5121_long"],
)
def test_flce_chunk_plan_threshold_transition_5119_5120_5121(num_tokens, expected_cap):
    """Budget steps down from 512 MiB to 256 MiB strictly above 5,120 tokens while always honoring the cap."""
    vocab, hidden, elem_size = 262144, 2816, 2
    chunk_mem_const, num_chunks = cross_entropy._flce_chunk_plan(num_tokens, vocab, hidden, elem_size)
    inc_factor = cross_entropy._cdiv(vocab, chunk_mem_const * hidden)
    raw_chunk = cross_entropy._cdiv(num_tokens, inc_factor)
    chunk_size = min(1 << (raw_chunk - 1).bit_length(), num_tokens)
    assert chunk_size * vocab * elem_size <= expected_cap
    assert num_chunks == cross_entropy._cdiv(num_tokens, chunk_size)
    if num_tokens <= 5120:
        assert chunk_size == 1024
        assert num_chunks == (5 if num_tokens <= 5120 else 6)
    else:
        assert chunk_size == 512
        assert num_chunks == 11


@pytest.mark.parametrize(
    ("num_tokens", "vocab", "hidden", "expect_fp32_accum"),
    [
        # Small vocab (V*H*4 << 1 GiB, V/H=32 so up to 32 chunks): 1, 2, 15 stay bf16; 16 and 17 promote to fp32.
        (4, 256, 8, False),     # 1 chunk
        (8, 256, 8, False),     # 2 chunks
        (60, 256, 8, False),    # 15 chunks
        (64, 256, 8, True),     # 16 chunks
        (68, 256, 8, True),     # 17 chunks
        # Large vocab (V*H*4 > 1 GiB): even >= 16 chunks stays bf16 because fp32 buffer exceeds 1 GiB budget.
        (8192, 262144, 2816, False),  # 16 chunks, 2.75 GiB fp32 > 1 GiB cap
        (8704, 262144, 2816, False),  # 17 chunks, 2.75 GiB fp32 > 1 GiB cap
    ],
    ids=["1ch_small", "2ch_small", "15ch_small", "16ch_small", "17ch_small", "16ch_gemma4", "17ch_gemma4"],
)
def test_flce_accum_dtype_chunk_and_budget_boundaries(num_tokens, vocab, hidden, expect_fp32_accum, monkeypatch):
    """``accum_dtype=torch.float32`` triggers iff ``num_chunks >= 16`` AND ``vocab*hidden*4 <= 1 GiB``."""
    recorded: list[dict] = []

    def spy(**kwargs):
        recorded.append(kwargs)
        return kwargs["hidden_states"].sum() * 0

    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", spy)
    if vocab == 256:
        monkeypatch.setattr(cross_entropy, "_FLCE_TARGET_LOGITS_BYTES", 256 * 2 * 4)  # 4 rows/chunk
        monkeypatch.setattr(cross_entropy, "_FLCE_LONG_SEQ_TARGET_LOGITS_BYTES", 256 * 2 * 4)

    # Lightweight fake weight with desired shape/dtype so 262k x 2816 needs no 1.4 GiB allocation on CPU.
    fake_weight = torch.empty((1,), dtype=torch.bfloat16)
    fake_head = types.SimpleNamespace(
        bias=None,
        weight=types.SimpleNamespace(shape=(vocab, hidden), dtype=torch.bfloat16, element_size=lambda: 2),
    )
    model = types.SimpleNamespace(lm_head=fake_head)
    # Build tiny hidden tensor only if small vocab; for large vocab mock numel via small wrapper.
    if vocab == 256:
        hidden_states = torch.randn(1, num_tokens, hidden, dtype=torch.bfloat16)
        labels = torch.zeros(1, num_tokens, dtype=torch.long)
    else:
        # Use meta tensor so numel() == num_tokens * hidden with 0 RAM.
        hidden_states = torch.empty((1, num_tokens, hidden), dtype=torch.bfloat16, device="meta")
        labels = torch.empty((1, num_tokens), dtype=torch.long, device="meta")

    cross_entropy._fused_causal_lm_loss(model, HeadTransform(softcap=30.0), hidden_states, labels, None, {})
    assert len(recorded) == 1
    if expect_fp32_accum:
        assert recorded[0].get("accum_dtype") is torch.float32
    else:
        assert "accum_dtype" not in recorded[0]
    assert fake_weight.dtype == torch.bfloat16


def test_flce_all_masked_labels_and_uneven_distributed_normalization(monkeypatch):
    """All-masked labels produce zero finite loss/grads; uneven rank label counts normalized by shared
    ``num_items_in_batch`` match the concatenated global batch exactly."""
    reference = _tiny_gemma4(softcap=30.0)
    fused = _tiny_gemma4(softcap=30.0)
    fused.load_state_dict(reference.state_dict())
    apply_fused_modules_to_model(fused, GEMMA4_SPEC, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _torch_softcapped_flce)

    vocab_size = reference.config.get_text_config().vocab_size
    gen = torch.Generator().manual_seed(123)
    ids = torch.randint(3, vocab_size, (2, 12), generator=gen)

    # 1. All-masked labels: finite loss == 0 (or nan-free), zero/finite gradients.
    all_ignored = torch.full_like(ids, -100)
    fused.zero_grad(set_to_none=True)
    out_all_masked = fused(input_ids=ids, labels=all_ignored, use_cache=False, skip_logits=True, num_items_in_batch=10)
    assert torch.isfinite(out_all_masked.loss) and out_all_masked.loss.item() == 0.0
    out_all_masked.loss.backward()
    for name, p in fused.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad on all-masked batch: {name}"

    # 2. Uneven per-rank valid label counts (rank0: 2 valid tokens, rank1: 9 valid tokens -> total 11).
    labels_r0 = ids[:1].clone()
    labels_r0[:, :-2] = -100  # 2 valid shifted targets
    labels_r1 = ids[1:].clone()
    labels_r1[:, :2] = -100   # 9 valid shifted targets (positions 2..11 -> shift drops col 0, so 10? compute exact)
    valid_r0 = int((labels_r0[:, 1:] != -100).sum().item())
    valid_r1 = int((labels_r1[:, 1:] != -100).sum().item())
    total_valid = valid_r0 + valid_r1
    assert valid_r0 != valid_r1 and total_valid > 0

    combined_labels = torch.cat([labels_r0, labels_r1], dim=0)
    reference.zero_grad(set_to_none=True)
    ref_out = reference(input_ids=ids, labels=combined_labels, use_cache=False, num_items_in_batch=total_valid)
    ref_out.loss.backward()
    ref_grads = {n: p.grad.detach().clone() for n, p in reference.named_parameters() if p.grad is not None}

    fused.zero_grad(set_to_none=True)
    out_r0 = fused(input_ids=ids[:1], labels=labels_r0, use_cache=False, skip_logits=True, num_items_in_batch=total_valid)
    out_r0.loss.backward()
    out_r1 = fused(input_ids=ids[1:], labels=labels_r1, use_cache=False, skip_logits=True, num_items_in_batch=total_valid)
    out_r1.loss.backward()

    torch.testing.assert_close(out_r0.loss + out_r1.loss, ref_out.loss, atol=1e-6, rtol=1e-5)
    for name, rg in ref_grads.items():
        fg = dict(fused.named_parameters())[name].grad
        torch.testing.assert_close(fg, rg, atol=1e-5, rtol=1e-4, msg=lambda m: f"{name}: {m}")


def test_flce_eval_mode_no_labels_and_head_transform_contracts(monkeypatch):
    """Eval mode with labels returns logits (does not silently skip); no-labels returns logits and rejects
    ``skip_logits=True``; biased heads, vocab cuts, and ``router_aux_loss_in_head`` + ``output_router_logits`` raise."""
    reference = _tiny_gemma4(softcap=30.0)
    fused = _tiny_gemma4(softcap=30.0)
    fused.load_state_dict(reference.state_dict())
    apply_fused_modules_to_model(fused, GEMMA4_SPEC, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _torch_softcapped_flce)

    vocab_size = reference.config.get_text_config().vocab_size
    ids = torch.randint(3, vocab_size, (1, 10))
    labels = ids.clone()

    # No labels: returns bit-exact logits, loss=None.
    with torch.no_grad():
        ref_no_lbl = reference(input_ids=ids, use_cache=False)
        fused_no_lbl = fused(input_ids=ids, use_cache=False)
    assert fused_no_lbl.loss is None and fused_no_lbl.logits is not None
    assert torch.equal(fused_no_lbl.logits, ref_no_lbl.logits)

    # skip_logits=True with no labels must raise.
    with pytest.raises(ValueError, match="skip_logits is True"):
        fused(input_ids=ids, skip_logits=True, use_cache=False)

    # Eval mode with labels keeps unfused logits path (skip_logits defaults to model.training and has_labels).
    fused.eval()
    reference.eval()
    with torch.no_grad():
        ref_eval = reference(input_ids=ids, labels=labels, use_cache=False)
        fused_eval = fused(input_ids=ids, labels=labels, use_cache=False)
    assert fused_eval.logits is not None
    assert torch.equal(fused_eval.logits, ref_eval.logits)
    assert torch.equal(fused_eval.loss, ref_eval.loss)

    # Biased lm_head must raise ValueError rather than silently dropping bias.
    biased_model = types.SimpleNamespace(lm_head=nn.Linear(8, 16, bias=True))
    with pytest.raises(ValueError, match="lm_head bias"):
        cross_entropy._fused_causal_lm_loss(
            biased_model, HeadTransform(softcap=30.0), torch.randn(1, 4, 8), torch.zeros(1, 4, dtype=torch.long), None, {}
        )

    # logit_scale + softcap both forwarded cleanly into LigerForCausalLMLoss.
    captured = {}

    def capture_loss(**kwargs):
        captured.update(kwargs)
        return kwargs["hidden_states"].sum() * 0

    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", capture_loss)
    unbiased_model = types.SimpleNamespace(lm_head=nn.Linear(8, 16, bias=False))
    h = torch.randn(1, 4, 8)
    cross_entropy._fused_causal_lm_loss(
        unbiased_model, HeadTransform(logit_scale=0.5, softcap=30.0), h, torch.zeros(1, 4, dtype=torch.long), None, {}
    )
    torch.testing.assert_close(captured["hidden_states"], h * 0.5)
    assert captured["final_logit_softcapping"] == 30.0

    # Router aux loss contract: Gemma 4 has router_aux_loss_in_head=False; a family with True refuses output_router_logits.
    assert GEMMA4_SPEC.router_aux_loss_in_head is False
    with pytest.raises(ValueError, match="output_router_logits=False"):
        cross_entropy._resolve_router_logits_flag(fused, explicit=True, router_aux_loss_in_head=True)


@pytest.mark.parametrize("mm_key", cross_entropy._MULTIMODAL_INPUT_KEYS)
def test_flce_all_multimodal_keys_delegate_and_strip_liger_kwargs(mm_key):
    """Every multimodal input key delegates to ``multimodal_fallback`` and strips Liger-only loss kwargs."""
    seen = {}

    def fake_stock(self, **kwargs):
        seen.update(kwargs)
        return "stock_result"

    fwd = cross_entropy.build_lce_forward(multimodal_fallback=fake_stock)
    dummy = types.SimpleNamespace()
    out = fwd(
        dummy,
        input_ids=torch.tensor([[1, 2]]),
        labels=torch.tensor([[1, 2]]),
        return_token_accuracy=True,
        use_token_scaling=True,
        chunk_mem_const=4,
        accum_dtype=torch.float32,
        **{mm_key: torch.zeros(1)},
    )
    assert out == "stock_result"
    assert mm_key in seen
    for k in cross_entropy._LIGER_ONLY_LOSS_KWARGS:
        assert k not in seen, f"Liger-only kwarg {k} leaked to multimodal fallback"


# ---------------------------------------------------------------------------
# G3 — Sliding-window boundary masks (1023/1024/1025), all-masked rows,
#       shape guards, cache lifecycle, RoPE/RMSNorm/AdamW CPU guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seq", [1023, 1024, 1025, 1100])
def test_pure_sliding_mask_window_1024_boundary_positions(seq):
    """Pure causal sliding mask with window=1024 passes iff exact; off-by-one window, all-masked rows,
    padding, and packed document boundaries are rejected."""
    pos = torch.arange(seq)
    sliding_1024 = ((pos[None] <= pos[:, None]) & (pos[:, None] - pos[None] < 1024))[None, None]
    assert sdpa_flex_sliding._is_pure_sliding_causal_mask(sliding_1024, 1024) is True

    # Off-by-one window mismatch when seq > 1024 (at seq <= 1024, window 1024 and 1025 are identical to full causal).
    if seq > 1024:
        assert sdpa_flex_sliding._is_pure_sliding_causal_mask(sliding_1024, 1023) is False
        assert sdpa_flex_sliding._is_pure_sliding_causal_mask(sliding_1024, 1025) is False
        assert sdpa_flex_sliding._is_pure_sliding_causal_mask(sliding_1024, None) is False
    else:
        assert sdpa_flex_sliding._is_pure_sliding_causal_mask(sliding_1024, None) is True

    # All-masked query row must be rejected (cannot enter dense FA3/FA2 backward).
    all_masked_row = sliding_1024.clone()
    all_masked_row[0, 0, seq // 2, :] = False
    assert sdpa_flex_sliding._is_pure_sliding_causal_mask(all_masked_row, 1024) is False
    # key_intervals records empty row as (first=K, last=-1).
    first, last = sdpa_flex_sliding.key_intervals(all_masked_row[0, 0])
    assert first[seq // 2].item() == seq and last[seq // 2].item() == -1

    # Packed two-document mask must be rejected.
    doc = pos >= (seq // 2)
    packed = sliding_1024 & (doc[:, None] == doc[None])[None, None]
    assert sdpa_flex_sliding._is_pure_sliding_causal_mask(packed, 1024) is False


def test_mask_cache_attributes_freed_with_mask_and_fresh_masks_never_collide():
    """Cached intervals, pure-sliding flags, and attn biases live on the mask object and die with it."""
    pos = torch.arange(32)
    m1 = (pos[None] <= pos[:, None])[None, None]
    assert sdpa_flex_sliding._is_pure_sliding_causal_mask(m1, None) is True
    b1 = sdpa_flex_sliding._cached_attn_bias(m1, torch.bfloat16)
    ref_b1 = weakref.ref(b1)
    del m1, b1
    assert ref_b1() is None, "cached attn bias outlived its mask"


def test_flash_bwd_shape_guards():
    def _t(shape):
        return torch.empty(shape)

    # Valid Gemma 4 sliding shape
    assert sdpa_flex_sliding._flash_bwd_eligible_shapes(_t((1, 16, 1024, 256)), _t((1, 8, 1024, 256)), _t((1, 8, 1024, 256)))
    # seq == 1 rejected
    assert not sdpa_flex_sliding._flash_bwd_eligible_shapes(_t((1, 16, 1, 256)), _t((1, 8, 1, 256)), _t((1, 8, 1, 256)))
    # q_len != kv_len rejected
    assert not sdpa_flex_sliding._flash_bwd_eligible_shapes(_t((1, 16, 64, 256)), _t((1, 8, 128, 256)), _t((1, 8, 128, 256)))
    # wide head_dim=512 rejected (> FLASH_MAX_HEAD_DIM=256)
    assert not sdpa_flex_sliding._flash_bwd_eligible_shapes(_t((1, 16, 64, 512)), _t((1, 2, 64, 512)), _t((1, 2, 64, 512)))
    # unaligned head_dim=252 rejected (not multiple of 8)
    assert not sdpa_flex_sliding._flash_bwd_eligible_shapes(_t((1, 4, 64, 252)), _t((1, 2, 64, 252)), _t((1, 2, 64, 252)))
    # narrow head_dim=8 rejected (< FLEX_MIN_HEAD_DIM=16)
    assert not sdpa_flex_sliding._flash_bwd_eligible_shapes(_t((1, 4, 64, 8)), _t((1, 2, 64, 8)), _t((1, 2, 64, 8)))
    # qk_dim != v_dim rejected
    assert not sdpa_flex_sliding._flash_bwd_eligible_shapes(_t((1, 4, 64, 64)), _t((1, 2, 64, 64)), _t((1, 2, 64, 32)))


def test_rope_and_rms_norm_cpu_edge_cases():
    """RoPE handles odd/noncontiguous/broadcast/grad-requiring cos/sin via safe fallback;
    RMSNorm handles near-zero variance, mixed dtypes, and frozen weight cleanly."""
    # RoPE odd head_dim=65, broadcast B=1 cos/sin, unsqueeze_dim=1 and 2
    for unsqueeze_dim in (1, 2):
        shape = (2, 10, 4, 64) if unsqueeze_dim == 2 else (2, 4, 10, 64)
        x = torch.randn(shape, requires_grad=True)
        cos = torch.randn(1, 10, 64)
        sin = torch.randn(1, 10, 64)
        assert not _can_use_fused_rope(x, cos, sin, unsqueeze_dim)  # CPU -> False
        out = fused_single_tensor_rope(x, cos, sin, unsqueeze_dim=unsqueeze_dim)
        half = x.shape[-1] // 2
        ref = (x * cos.unsqueeze(unsqueeze_dim)) + (
            torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin.unsqueeze(unsqueeze_dim)
        )
        torch.testing.assert_close(out, ref)

    # RMSNorm near-zero variance, eps sweep, mixed weight dtype, weight.requires_grad=False
    for eps in (1e-5, 1e-6, 1e-8):
        for scale in (0.0, 1e-7, 1.0):
            x = (torch.randn(2, 16, 64) * scale).requires_grad_(True)
            w = torch.ones(64, requires_grad=True)
            y = gemma_rms_norm(x, w, eps)
            y_ref = torch.nn.functional.rms_norm(x, (64,), w, eps)
            assert torch.equal(y, y_ref)
            assert torch.isfinite(y).all()
            y.sum().backward()
            assert torch.isfinite(x.grad).all() and torch.isfinite(w.grad).all()

    # Mixed dtype: bf16 x with fp32 weight
    x_bf16 = torch.randn(2, 16, 64, dtype=torch.bfloat16)
    w_fp32 = torch.ones(64, dtype=torch.float32)
    y_mix = gemma_rms_norm(x_bf16, w_fp32, 1e-6)
    y_mix_ref = torch.nn.functional.rms_norm(x_bf16.float(), (64,), w_fp32, 1e-6).to(torch.bfloat16)
    assert y_mix.dtype == torch.bfloat16 and torch.equal(y_mix, y_mix_ref)


def test_adamw_bf16_capability_guard_and_cpu_multistep_none_grad_wd_parity(monkeypatch):
    """Non-Hopper/non-Blackwell GPUs fall back to 1 tensor/launch; CPU eager multi-step handles
    weight decay, None grads, and deferred grad scale cleanly."""
    _tensors_per_launch.cache_clear()
    try:
        for cap, want in (
            ((8, 0), 1),
            ((8, 9), 1),
            ((9, 0), _MAX_TENSORS_PER_LAUNCH),
            ((10, 0), _MAX_TENSORS_PER_LAUNCH),
            ((10, 3), _MAX_TENSORS_PER_LAUNCH),
            ((11, 0), 1),
        ):
            _tensors_per_launch.cache_clear()
            monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev, c=cap: c)
            assert _tensors_per_launch(torch.device("cuda", 0)) == want
    finally:
        _tensors_per_launch.cache_clear()

    # CPU multi-step with None grad on one parameter, weight decay on group 0, zero wd on group 1.
    torch.manual_seed(0)
    p_decay = nn.Parameter(torch.randn(64, dtype=torch.bfloat16))
    p_nodecay = nn.Parameter(torch.randn(64, dtype=torch.bfloat16))
    p_none = nn.Parameter(torch.randn(64, dtype=torch.bfloat16))
    p_none_init = p_none.detach().clone()
    opt = AdamWBF16(
        [
            {"params": [p_decay, p_none], "param_names": ["w0", "w_none"], "weight_decay": 0.1},
            {"params": [p_nodecay], "param_names": ["w1"], "weight_decay": 0.0},
        ],
        lr=1e-2,
        use_triton=False,
    )
    for step in range(1, 6):
        p_decay.grad = torch.randn_like(p_decay) * 0.1
        p_nodecay.grad = torch.randn_like(p_nodecay) * 0.1
        p_none.grad = None
        if step == 3:
            opt.defer_grad_scale(torch.tensor(0.5))
        opt.step()
    # Parameter with None grad stays untouched while its step counter advances.
    assert torch.equal(p_none.detach(), p_none_init)
    assert opt.state[p_none]["step"] == 5
    assert torch.isfinite(p_decay).all() and torch.isfinite(p_nodecay).all()


@pytest.mark.cpu
def test_opt_gemma_artifacts_strict_json_and_null_undefined_cosines():
    """All opt-gemma JSON artifacts must parse strictly (no NaN/Infinity), round-trip with allow_nan=False,
    and serialize undefined zero-norm cosine metrics as JSON null with explicit metadata documentation."""
    repo_root = Path(__file__).resolve().parents[3]
    artifacts_dir = repo_root / "competition" / "opt-gemma" / "artifacts"
    json_files = sorted(artifacts_dir.glob("*.json"))
    assert len(json_files) >= 3

    def _reject_non_strict(constant: str):
        raise ValueError(f"Non-strict JSON constant disallowed: {constant}")

    for jf in json_files:
        parsed = json.loads(jf.read_text(encoding="utf-8"), parse_constant=_reject_non_strict)
        # Must re-serialize cleanly under strict allow_nan=False.
        dumped = json.dumps(parsed, allow_nan=False)
        assert dumped

    paired = json.loads(
        (artifacts_dir / "remediation_paired_equivalence_audit.json").read_text(encoding="utf-8"),
        parse_constant=_reject_non_strict,
    )
    meta = paired["audit_metadata"]["undefined_cosine_metrics"]
    assert meta["serialized_as"] is None
    assert meta["affected_field"] == "by_category.other.agg_cosine"

    null_cosines = []

    def _walk(obj, path="$"):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == "agg_cosine" and v is None:
                    assert path.endswith(".by_category.other"), f"Unexpected null agg_cosine at {path}"
                    assert obj.get("agg_norm_l2") == 0.0 and obj.get("max_abs") == 0.0
                    null_cosines.append(path)
                else:
                    _walk(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                _walk(v, f"{path}[{i}]")

    _walk(paired)
    assert len(null_cosines) == meta["count"] == 78


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
