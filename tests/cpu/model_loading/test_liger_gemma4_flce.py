#!/usr/bin/env python
"""Strict numerical loss and gradient parity for Gemma 4's softcapped fused linear cross-entropy path:
``final_logit_softcapping``, ``ignore_index=-100``, ``num_items_in_batch``, ``shift_labels``,
``logits_to_keep``, adaptive chunk planning, and VLM ``pixel_values`` fallback."""

from __future__ import annotations

import inspect
import types

import pytest
import torch
from liger_kernel.transformers.auto_model import MODEL_TYPE_TO_APPLY_LIGER_FN
from liger_kernel.transformers.functional import CrossEntropyOutput
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.models.gemma4 import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig

from halo.model_loading.liger import cross_entropy, dispatch
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from tests.common.composite_rows import composite_model_and_rows
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES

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
    """Pure-PyTorch equivalent of ``LigerForCausalLMLoss`` supporting softcap and token accuracy on CPU."""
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


def _tiny_gemma4(family: str, *, softcap: float | None = 30.0):
    torch.manual_seed(0)
    tiny = TINY_MOE_VLM_FAMILIES["gemma4"] if family == "gemma4" else TINY_MOE_FAMILIES["gemma4_text"]
    model = tiny.build({"attn_implementation": "eager", "final_logit_softcapping": softcap}).float().train()
    # Amplify lm_head / embeddings slightly so even softcap=30.0 exercises non-trivial logit magnitudes.
    with torch.no_grad():
        model.lm_head.weight.mul_(4.0)
    return model


def _masked_batch(vocab_size: int, batch_size: int = 2, seq_len: int = 12) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(7)
    input_ids = torch.randint(3, vocab_size, (batch_size, seq_len), generator=generator)
    labels = input_ids.clone()
    labels[:, :3] = -100
    labels[:, -2:] = -100
    return input_ids, labels


def _run_loss_and_grads(model, **kwargs) -> tuple[object, dict[str, torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    out = model(**kwargs)
    out.loss.backward()
    grads = {name: param.grad.detach().clone() for name, param in model.named_parameters() if param.grad is not None}
    return out, grads


@pytest.mark.parametrize("family", ["gemma4", "gemma4_text"])
@pytest.mark.parametrize("softcap", [30.0, 0.5, None], ids=["softcap_30", "softcap_0.5", "no_softcap"])
def test_gemma4_softcapped_flce_loss_and_gradient_parity(family, softcap, monkeypatch):
    """Fused softcapped loss, token accuracy, and every parameter gradient (tied embeddings included) match
    the stock unfused fp32 forward."""
    reference = _tiny_gemma4(family, softcap=softcap)
    fused = _tiny_gemma4(family, softcap=softcap)
    fused.load_state_dict(reference.state_dict())

    seen_calls: list[dict] = []

    def recording_flce(*args, **kwargs):
        seen_calls.append(kwargs)
        return _torch_softcapped_flce(*args, **kwargs)

    apply_fused_modules_to_model(fused, GEMMA4_SPEC, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", recording_flce)

    vocab_size = reference.config.get_text_config().vocab_size
    input_ids, labels = _masked_batch(vocab_size)

    ref_out, ref_grads = _run_loss_and_grads(reference, input_ids=input_ids, labels=labels, use_cache=False)
    fused_out, fused_grads = _run_loss_and_grads(
        fused,
        input_ids=input_ids,
        labels=labels,
        use_cache=False,
        skip_logits=True,
        return_token_accuracy=True,
        use_token_scaling=False,
    )

    assert fused_out.logits is None, "the fused forward materialized logits"
    assert len(seen_calls) == 1 and seen_calls[0]["final_logit_softcapping"] == softcap
    torch.testing.assert_close(fused_out.loss, ref_out.loss, atol=1e-6, rtol=1e-5)

    # Verify token_accuracy matches exact argmax accuracy over non-ignored shifted positions.
    shift_preds = ref_out.logits[:, :-1].detach().argmax(dim=-1)
    shift_targets = labels[:, 1:]
    valid = shift_targets != -100
    expected_acc = (shift_preds[valid] == shift_targets[valid]).float().mean()
    torch.testing.assert_close(fused_out.token_accuracy, expected_acc, atol=1e-6, rtol=1e-5)

    assert fused_grads.keys() == ref_grads.keys()
    assert any("embed_tokens.weight" in name for name in fused_grads), "tied embedding/lm_head gradient missing"
    for name in ref_grads:
        torch.testing.assert_close(
            fused_grads[name], ref_grads[name], atol=1e-5, rtol=1e-4, msg=lambda m: f"{name}: {m}"
        )

    # Anti-vacuity for saturating softcap: omitting softcap changes the loss substantially.
    if softcap == 0.5:
        uncapped = _tiny_gemma4(family, softcap=None)
        uncapped.load_state_dict(reference.state_dict())
        with torch.no_grad():
            uncapped_loss = uncapped(input_ids=input_ids, labels=labels, use_cache=False).loss
        assert not torch.isclose(fused_out.loss, uncapped_loss, atol=1e-3), "softcap did not affect the loss"

    # Unfused branch (skip_logits=False) matches stock forward bit-for-bit.
    unfused_out, unfused_grads = _run_loss_and_grads(
        fused, input_ids=input_ids, labels=labels, use_cache=False, skip_logits=False
    )
    assert torch.equal(unfused_out.logits, ref_out.logits)
    assert torch.equal(unfused_out.loss, ref_out.loss)
    for name in ref_grads:
        assert torch.equal(unfused_grads[name], ref_grads[name]), f"skip_logits=False grad mismatch on {name}"


@pytest.mark.parametrize(
    "num_items_in_batch",
    [None, 17, torch.tensor(17)],
    ids=["none", "int", "tensor"],
)
def test_gemma4_flce_num_items_in_batch_and_shift_labels_parity(num_items_in_batch, monkeypatch):
    """``num_items_in_batch`` (None, int, Tensor) and explicit ``shift_labels`` match the unfused fp32 reference."""
    reference = _tiny_gemma4("gemma4", softcap=30.0)
    fused = _tiny_gemma4("gemma4", softcap=30.0)
    fused.load_state_dict(reference.state_dict())
    apply_fused_modules_to_model(fused, GEMMA4_SPEC, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _torch_softcapped_flce)

    vocab_size = reference.config.get_text_config().vocab_size
    input_ids, labels = _masked_batch(vocab_size)

    extra = {} if num_items_in_batch is None else {"num_items_in_batch": num_items_in_batch}
    ref_out, ref_grads = _run_loss_and_grads(reference, input_ids=input_ids, labels=labels, use_cache=False, **extra)
    fused_out, fused_grads = _run_loss_and_grads(
        fused, input_ids=input_ids, labels=labels, use_cache=False, skip_logits=True, **extra
    )
    assert fused_out.logits is None
    torch.testing.assert_close(fused_out.loss, ref_out.loss, atol=1e-6, rtol=1e-5)
    for name in ref_grads:
        torch.testing.assert_close(fused_grads[name], ref_grads[name], atol=1e-5, rtol=1e-4)

    # Pre-shifted labels with labels=None must match identically.
    shift_labels = torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:].contiguous()
    shifted_out, shifted_grads = _run_loss_and_grads(
        fused, input_ids=input_ids, labels=None, shift_labels=shift_labels, use_cache=False, skip_logits=True, **extra
    )
    assert shifted_out.logits is None
    torch.testing.assert_close(shifted_out.loss, ref_out.loss, atol=1e-6, rtol=1e-5)
    for name in ref_grads:
        torch.testing.assert_close(shifted_grads[name], ref_grads[name], atol=1e-5, rtol=1e-4)


def test_gemma4_flce_logits_to_keep_noncontiguous_slice(monkeypatch):
    """Non-zero ``logits_to_keep`` with ``batch_size > 1`` slices non-contiguous hidden states without error."""
    reference = _tiny_gemma4("gemma4", softcap=30.0)
    fused = _tiny_gemma4("gemma4", softcap=30.0)
    fused.load_state_dict(reference.state_dict())
    apply_fused_modules_to_model(fused, GEMMA4_SPEC, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _torch_softcapped_flce)

    vocab_size = reference.config.get_text_config().vocab_size
    input_ids, full_labels = _masked_batch(vocab_size, batch_size=2, seq_len=12)
    keep = 6
    kept_labels = full_labels[:, -keep:].contiguous()

    ref_out, ref_grads = _run_loss_and_grads(
        reference, input_ids=input_ids, labels=kept_labels, logits_to_keep=keep, use_cache=False
    )
    fused_out, fused_grads = _run_loss_and_grads(
        fused, input_ids=input_ids, labels=kept_labels, logits_to_keep=keep, use_cache=False, skip_logits=True
    )
    assert fused_out.logits is None
    torch.testing.assert_close(fused_out.loss, ref_out.loss, atol=1e-6, rtol=1e-5)
    for name in ref_grads:
        torch.testing.assert_close(fused_grads[name], ref_grads[name], atol=1e-5, rtol=1e-4)


def test_gemma4_vlm_pixel_values_fallback_matches_stock_bit_for_bit(monkeypatch):
    """When ``pixel_values`` is present, Gemma 4's patched forward delegates to stock
    ``Gemma4ForConditionalGeneration.forward`` (stripping TRL/Liger kwargs), preserving logits, ``image_outputs``,
    and exact vision+language gradients, while text-only calls on the same model stay fused."""
    torch.manual_seed(0)
    reference, image_row, text_row = composite_model_and_rows("gemma4")
    reference = reference.float().train()
    image_row = {k: v.float() if v.is_floating_point() else v for k, v in image_row.items()}
    # Mask image placeholders from the loss, matching real VLM SFT batches.
    image_labels = image_row["labels"].clone()
    image_labels[image_row["input_ids"] == reference.config.image_token_id] = -100
    image_row["labels"] = image_labels

    torch.manual_seed(0)
    patched, _, _ = composite_model_and_rows("gemma4")
    patched = patched.float().train()
    patched.load_state_dict(reference.state_dict())

    # Apply twice to verify idempotency and ensure multimodal fallback never recurses onto itself.
    apply_fused_modules_to_model(patched, GEMMA4_SPEC, {"fused_linear_cross_entropy": True})
    apply_fused_modules_to_model(patched, GEMMA4_SPEC, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _torch_softcapped_flce)

    ref_out, ref_grads = _run_loss_and_grads(reference, **image_row, use_cache=False)
    vlm_out, vlm_grads = _run_loss_and_grads(
        patched,
        **image_row,
        use_cache=False,
        skip_logits=True,
        return_token_accuracy=True,
        use_token_scaling=False,
    )

    assert vlm_out.logits is not None, "VLM image batch did not fall back to stock forward"
    assert getattr(vlm_out, "image_outputs", None) is not None, "image_outputs dropped on VLM fallback"
    assert torch.equal(vlm_out.loss, ref_out.loss)
    assert torch.equal(vlm_out.logits, ref_out.logits)
    assert vlm_grads.keys() == ref_grads.keys()
    assert any("vision_tower" in name for name in vlm_grads), "vision tower received no gradients"
    for name in ref_grads:
        assert torch.equal(vlm_grads[name], ref_grads[name]), f"VLM fallback grad mismatch on {name}"

    # Text-only batch on the exact same model takes the fused path.
    text_ref_out, _ = _run_loss_and_grads(reference, **text_row, use_cache=False)
    text_fused_out, _ = _run_loss_and_grads(
        patched, **text_row, use_cache=False, skip_logits=True, return_token_accuracy=True
    )
    assert text_fused_out.logits is None, "text-only batch on patched VLM did not take fused path"
    assert text_fused_out.token_accuracy is not None
    torch.testing.assert_close(text_fused_out.loss, text_ref_out.loss, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize(
    ("num_tokens", "expected_chunks", "expected_cap_bytes"),
    [
        (1024, 1, cross_entropy._FLCE_TARGET_LOGITS_BYTES),
        (2048, 2, cross_entropy._FLCE_TARGET_LOGITS_BYTES),
        (4096, 4, cross_entropy._FLCE_TARGET_LOGITS_BYTES),
        (5120, 5, cross_entropy._FLCE_TARGET_LOGITS_BYTES),
        (8192, 16, cross_entropy._FLCE_LONG_SEQ_TARGET_LOGITS_BYTES),
        (12000, 24, cross_entropy._FLCE_LONG_SEQ_TARGET_LOGITS_BYTES),
        (16384, 32, cross_entropy._FLCE_LONG_SEQ_TARGET_LOGITS_BYTES),
        (32768, 64, cross_entropy._FLCE_LONG_SEQ_TARGET_LOGITS_BYTES),
    ],
)
def test_flce_chunk_plan_bounds_gemma4_transient_logits(num_tokens, expected_chunks, expected_cap_bytes):
    """At Gemma 4 26B-A4B's shape (V=262144, H=2816, bf16), adaptive chunking keeps 1k single-chunk,
    2k-5k bounded to <=512 MiB, and >=8k bounded to <=256 MiB instead of Liger's default 64 tiny chunks."""
    vocab, hidden, elem_size = 262144, 2816, 2
    chunk_mem_const, num_chunks = cross_entropy._flce_chunk_plan(num_tokens, vocab, hidden, elem_size)
    assert num_chunks == expected_chunks
    # Verify against Liger's exact chunk_size formula.
    inc_factor = cross_entropy._cdiv(vocab, chunk_mem_const * hidden)
    raw_chunk = cross_entropy._cdiv(num_tokens, inc_factor)
    chunk_size = min(1 << (raw_chunk - 1).bit_length(), num_tokens)
    assert chunk_size * vocab * elem_size <= expected_cap_bytes


def test_fused_causal_lm_loss_sets_fp32_accum_only_when_many_small_chunks(monkeypatch):
    """Few-chunk bf16 skips the extra fp32 grad_weight allocation; many small chunks turn it on within budget."""
    recorded: list[dict] = []

    def spy(**kwargs):
        recorded.append(kwargs)
        return kwargs["hidden_states"].sum() * 0

    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", spy)
    monkeypatch.setattr(cross_entropy, "_FLCE_TARGET_LOGITS_BYTES", 128 * 2 * 4)  # 4 rows max at V=128, bf16
    model = types.SimpleNamespace(lm_head=torch.nn.Linear(8, 128, bias=False).to(torch.bfloat16))
    transform = cross_entropy.HeadTransform(softcap=30.0)

    # 16 tokens -> 4 chunks (< 16) -> accum_dtype omitted to avoid doubling lm_head grad memory.
    cross_entropy._fused_causal_lm_loss(
        model, transform, torch.randn(1, 16, 8, dtype=torch.bfloat16), torch.zeros(1, 16, dtype=torch.long), None, {}
    )
    assert "accum_dtype" not in recorded[-1]
    assert recorded[-1]["final_logit_softcapping"] == 30.0

    # 64 tokens -> 16 chunks (>= 16, V/H=16, small vocab within 1 GiB budget) -> accum_dtype=torch.float32 enabled.
    cross_entropy._fused_causal_lm_loss(
        model, transform, torch.randn(1, 64, 8, dtype=torch.bfloat16), torch.zeros(1, 64, dtype=torch.long), None, {}
    )
    assert recorded[-1]["accum_dtype"] is torch.float32
    assert recorded[-1]["final_logit_softcapping"] == 30.0


def test_gemma4_dispatch_defaults_to_flce_and_blocks_upstream_reapplication():
    """Both ``gemma4`` and ``gemma4_text`` resolve to the toolkit spec with FLCE on by default and turn off every
    upstream flag during HF Trainer's re-application."""
    for config in (Gemma4Config(), Gemma4TextConfig()):
        model_type, fallback = dispatch._liger_model_types(config)
        resolved, applier = dispatch._resolve_applier(model_type, fallback)
        assert resolved == model_type
        flags = dispatch._build_liger_config(applier, resolved, {}, frozenset(), wrapper_head=False)
        assert flags == {
            "rope": True,
            "cross_entropy": False,
            "fused_linear_cross_entropy": True,
            "rms_norm": True,
            "swiglu": True,
        }
        reapplied = dispatch.trl_reapplication_config(config, flags)
        upstream_params = set(inspect.signature(MODEL_TYPE_TO_APPLY_LIGER_FN[model_type]).parameters) - {"model"}
        assert all(reapplied[param] is False for param in upstream_params), (
            f"upstream re-application leaked an active flag for {model_type}: {reapplied}"
        )

    # Verify Gemma4ForConditionalGeneration keeps accepts_loss_kwargs=False so HF Trainer scaling stays unchanged.
    assert Gemma4ForConditionalGeneration.accepts_loss_kwargs is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
