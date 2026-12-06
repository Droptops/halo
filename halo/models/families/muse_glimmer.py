"""Muse Glimmer exact-forward / exact-backward training optimizations.

Patches ``MuseGlimmerTextCenteredRMSNorm``, ``MuseGlimmerTextAttention``, ``MuseGlimmerTextMLP``,
``MuseGlimmerTextModel`` (analytical VRAM-budgeted selective checkpointing), and
``MuseGlimmerForConditionalGeneration`` (``-100``-filtered chunked softcapped cross-entropy when the trainer signals
``_halo_skip_logits=True``). Every direct call, eval call, multimodal call, or probe expecting ``outputs.logits``
stays on the stock logits path.
"""

from __future__ import annotations

import contextlib
import functools
import logging
from typing import Any

import torch
import torch.nn as nn
from peft.tuners.lora.layer import Linear as PeftLoraLinear
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
from halo.kernels.fused_glu import is_silu_activation
from halo.kernels.muse_glimmer import (
    muse_attn_gate,
    muse_centered_rms_norm,
    muse_chunked_head_ce,
    muse_head_norm_scale_rope,
    muse_lora_linear,
    muse_swiglu,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

logger = logging.getLogger(__name__)

# Stored upstream forwards for idempotence, fallback, and parity tests.
# MuseGlimmerTextModel.forward is intentionally left untouched so pipeline-parallel source-inspection gates stay exact.
UPSTREAM_CENTERED_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_ATTENTION_FORWARD = modeling_muse_glimmer.MuseGlimmerTextAttention.forward
UPSTREAM_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward
UPSTREAM_COND_GEN_FORWARD = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration.forward

# Conservative VRAM headroom (24 GiB) reserved before uncheckpointing any decoder layer, and hard token cap
# (16,384) so long-context / batch:max probes always keep full activation checkpointing and never OOM.
_ADAPTIVE_CKPT_SAFETY_BYTES = 24 * (1024**3)
_ADAPTIVE_CKPT_MAX_TOKENS = 16384


def _muse_fast_kernels_enabled() -> bool:
    return env_flag("HALO_MUSE_GLIMMER_FAST_KERNELS", True)


def _muse_adaptive_ckpt_enabled() -> bool:
    return env_flag("HALO_MUSE_GLIMMER_ADAPTIVE_CKPT", True)


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
    )


def _fast_linear(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Fused cuBLAS ``addmm_`` LoRA path for plain zero-dropout frozen-base PEFT linears; falls back to ``module(x)``."""
    if (
        type(module) is PeftLoraLinear
        and x.is_cuda
        and x.device.type == "cuda"
        and not getattr(module, "merged", False)
        and not getattr(module, "disable_adapters", False)
        and not _has_hooks(module)
    ):
        active = getattr(module, "active_adapters", ())
        if len(active) == 1:
            adapter = active[0]
            base = module.get_base_layer()
            lora_a = module.lora_A[adapter] if hasattr(module, "lora_A") and adapter in module.lora_A else None
            lora_b = module.lora_B[adapter] if hasattr(module, "lora_B") and adapter in module.lora_B else None
            dropout = (
                module.lora_dropout[adapter]
                if hasattr(module, "lora_dropout") and adapter in module.lora_dropout
                else None
            )
            variants = getattr(module, "lora_variant", None)
            variant = variants[adapter] if variants is not None and adapter in variants else None
            dora_map = getattr(module, "use_dora", None)
            use_dora = bool(dora_map[adapter]) if dora_map is not None and adapter in dora_map else False
            if (
                type(base) is nn.Linear
                and base.bias is None
                and not base.weight.requires_grad
                and type(base.weight) is nn.Parameter
                and not _has_hooks(base)
                and lora_a is not None
                and lora_b is not None
                and type(lora_a) is nn.Linear
                and type(lora_b) is nn.Linear
                and lora_a.bias is None
                and lora_b.bias is None
                and type(lora_a.weight) is nn.Parameter
                and type(lora_b.weight) is nn.Parameter
                and isinstance(dropout, nn.Identity)
                and variant is None
                and not use_dora
                and not _has_hooks(lora_a)
                and not _has_hooks(lora_b)
            ):
                scaling = float(module.scaling[adapter])
                return muse_lora_linear(x, base.weight, lora_a.weight, lora_b.weight, scaling)
    return module(x)


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not _muse_fast_kernels_enabled() or not x.is_cuda or x.device.type != "cuda":
        return UPSTREAM_CENTERED_NORM_FORWARD(self, x)
    if type(self.weight) is not nn.Parameter:
        return UPSTREAM_CENTERED_NORM_FORWARD(self, x)
    return muse_centered_rms_norm(x, self.weight, self.eps)


def _attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    cache=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if (
        not _muse_fast_kernels_enabled()
        or not hidden_states.is_cuda
        or hidden_states.device.type != "cuda"
        or cache is not None
        or getattr(self.qk_norm, "with_scale", True)
        or _has_hooks(self.qk_norm)
    ):
        return UPSTREAM_ATTENTION_FORWARD(
            self,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs,
        )

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    q_raw = _fast_linear(self.q_proj, hidden_states).view(hidden_shape)
    k_raw = _fast_linear(self.k_proj, hidden_states).view(hidden_shape)
    v_states = _fast_linear(self.v_proj, hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings if position_embeddings is not None else (None, None)
    query_states = muse_head_norm_scale_rope(q_raw, cos, sin, self.qk_norm.eps, float(self.qk_scale_factor))
    key_states = muse_head_norm_scale_rope(k_raw, cos, sin, self.qk_norm.eps, 1.0)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        v_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    gate_pre = _fast_linear(self.gate_proj, hidden_states)
    attn_output = muse_attn_gate(attn_output, gate_pre)
    attn_output = _fast_linear(self.o_proj, attn_output)
    return attn_output, attn_weights


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not _muse_fast_kernels_enabled() or not x.is_cuda or x.device.type != "cuda":
        return UPSTREAM_MLP_FORWARD(self, x)
    use_silu = getattr(self, "_halo_muse_silu", None)
    if use_silu is None:
        use_silu = is_silu_activation(self.act_fn)
        self._halo_muse_silu = use_silu
    if not use_silu:
        return UPSTREAM_MLP_FORWARD(self, x)
    gate = _fast_linear(self.gate_proj, x)
    up = _fast_linear(self.up_proj, x)
    return _fast_linear(self.down_proj, muse_swiglu(gate, up))


def _all_layers_dropout_free(model: nn.Module) -> bool:
    """Adaptive checkpoint skipping is strictly bit-exact only when no dropout consumes RNG inside decoder layers."""
    cached = getattr(model, "_halo_muse_dropout_free", None)
    if cached is not None:
        return cached
    cfg = getattr(model, "config", None)
    if getattr(cfg, "attention_dropout", 0.0):
        model._halo_muse_dropout_free = False
        return False
    for mod in model.layers.modules():
        if isinstance(mod, nn.Dropout) and mod.p > 0.0:
            model._halo_muse_dropout_free = False
            return False
    model._halo_muse_dropout_free = True
    return True


def _compute_uncheckpointed_layer_count(
    model: nn.Module,
    tokens: int,
    device: torch.device,
    elem_size: int,
) -> int:
    """Analytical VRAM-budgeted count of trailing layers to run without activation checkpointing.

    Skipping checkpointing on the *trailing* ``n_skip`` layers means their saved activations are freed first during
    backward, before any leading checkpointed layer performs recompute. Uses ``mem_get_info`` plus cached allocator
    headroom (``reserved - allocated``) so the budget stays invariant across steps 1..N, subtracts checkpointed-layer
    input activations, and always returns ``0`` above 16,384 tokens so ``batch: max`` probes never OOM.
    """
    if (
        not _muse_adaptive_ckpt_enabled()
        or not model.training
        or not getattr(model, "gradient_checkpointing", False)
        or device.type != "cuda"
        or not _all_layers_dropout_free(model)
    ):
        return 0

    num_layers = int(model.config.num_hidden_layers)
    if num_layers <= 0 or tokens <= 0 or tokens > _ADAPTIVE_CKPT_MAX_TOKENS or elem_size <= 0:
        return 0

    free_driver, _total_bytes = torch.cuda.mem_get_info(device)
    cached_free = max(0, int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device)))
    hidden = int(model.config.hidden_size)
    intermediate = int(model.config.intermediate_size)
    q_dim = int(model.config.num_attention_heads * model.config.head_dim)
    # Reserve space for all checkpointed layers' saved inputs plus 24 GiB safety headroom.
    base_ckpt_bytes = num_layers * tokens * hidden * elem_size
    available = int(free_driver) + cached_free - base_ckpt_bytes - _ADAPTIVE_CKPT_SAFETY_BYTES
    if available <= 0:
        return 0

    # Saved activations per uncheckpointed layer with fused kernels (~6*H + 3*I + 5.2*Q elems), 1.25x safety factor.
    per_layer_bytes = int(tokens * (6 * hidden + 3 * intermediate + 5.2 * q_dim) * elem_size * 1.25)
    if per_layer_bytes <= 0:
        return 0
    return min(num_layers, max(0, available // per_layer_bytes))


@contextlib.contextmanager
def _adaptive_uncheckpoint(
    cond_gen_model: nn.Module,
    input_ids: torch.Tensor | None,
    inputs_embeds: torch.Tensor | None,
    *,
    use_cache: bool | None,
    cache,
):
    """Temporarily disable activation checkpointing on trailing decoder layers that fit cleanly in VRAM."""
    if not _muse_adaptive_ckpt_enabled() or not cond_gen_model.training or use_cache or cache is not None:
        yield
        return
    text_model = getattr(getattr(cond_gen_model, "model", None), "language_model", None)
    probe = inputs_embeds if inputs_embeds is not None else input_ids
    if text_model is None or probe is None or not probe.is_cuda or probe.ndim < 2:
        yield
        return
    tokens = int(probe.shape[0] * probe.shape[1])
    elem_size = (
        int(inputs_embeds.element_size())
        if inputs_embeds is not None
        else int(text_model.embed_tokens.weight.element_size())
    )
    n_skip = _compute_uncheckpointed_layer_count(text_model, tokens, probe.device, elem_size)
    if n_skip <= 0:
        yield
        return
    num_layers = int(text_model.config.num_hidden_layers)
    unckpt_layers = list(text_model.layers[num_layers - n_skip : num_layers])
    prev_flags = [getattr(layer, "gradient_checkpointing", False) for layer in unckpt_layers]
    try:
        for layer in unckpt_layers:
            layer.gradient_checkpointing = False
        yield
    finally:
        for layer, flag in zip(unckpt_layers, prev_flags, strict=True):
            layer.gradient_checkpointing = flag


def _can_use_chunked_head_ce(
    model: nn.Module,
    hidden_states: torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    logits_to_keep: int | torch.Tensor,
) -> bool:
    if not _muse_fast_kernels_enabled():
        return False
    if not hidden_states.is_cuda or hidden_states.device.type != "cuda":
        return False
    if labels is None and shift_labels is None:
        return False
    if not isinstance(logits_to_keep, int) or logits_to_keep != 0:
        return False
    head = getattr(model, "lm_head", None)
    if (
        type(head) is not nn.Linear
        or type(head.weight) is not nn.Parameter
        or (head.bias is not None and type(head.bias) is not nn.Parameter)
        or _has_hooks(head)
    ):
        return False
    loss_fn = getattr(model, "loss_function", None)
    if getattr(loss_fn, "__name__", "") != "ForCausalLMLoss":
        return False
    return True


@functools.wraps(UPSTREAM_COND_GEN_FORWARD)
def _cond_gen_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.LongTensor | None = None,
    pixel_values_videos: torch.Tensor | None = None,
    video_grid_thw: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    inputs_embeds: torch.Tensor | None = None,
    labels: torch.LongTensor | None = None,
    use_cache: bool | None = None,
    logits_to_keep: int | torch.Tensor = 0,
    mm_encoder_outputs: dict[str, Any] | None = None,
    **kwargs,
):
    skip_logits = bool(kwargs.pop("_halo_skip_logits", False))
    if not (skip_logits and self.training and (labels is not None or kwargs.get("shift_labels") is not None)):
        with _adaptive_uncheckpoint(self, input_ids, inputs_embeds, use_cache=use_cache, cache=cache):
            return UPSTREAM_COND_GEN_FORWARD(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )

    shift_labels = kwargs.pop("shift_labels", None)
    num_items_in_batch = kwargs.pop("num_items_in_batch", None)
    with _adaptive_uncheckpoint(self, input_ids, inputs_embeds, use_cache=use_cache, cache=cache):
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )
    hidden_states = outputs.last_hidden_state
    if not _can_use_chunked_head_ce(self, hidden_states, labels, shift_labels, logits_to_keep):
        hidden_states = modeling_muse_glimmer.slice_logits_to_keep(hidden_states, logits_to_keep)
        logits = self.lm_head(hidden_states)
        logits = logits * self.config.text_config.output_multiplier
        logits = logits / self.config.text_config.final_logit_softcapping
        logits = torch.tanh(logits)
        logits = logits * self.config.text_config.final_logit_softcapping
        loss_kwargs = dict(kwargs)
        if num_items_in_batch is not None:
            loss_kwargs["num_items_in_batch"] = num_items_in_batch
        if shift_labels is not None:
            loss_kwargs["shift_labels"] = shift_labels
        loss = self.loss_function(logits, labels, self.config.text_config.vocab_size, **loss_kwargs)
        return modeling_muse_glimmer.MuseGlimmerCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
        )

    loss, token_accuracy = muse_chunked_head_ce(
        hidden_states,
        self.lm_head.weight,
        self.lm_head.bias,
        labels,
        shift_labels=shift_labels,
        output_multiplier=self.config.text_config.output_multiplier,
        softcap=self.config.text_config.final_logit_softcapping,
        num_items_in_batch=num_items_in_batch,
    )
    result = modeling_muse_glimmer.MuseGlimmerCausalLMOutputWithPast(
        loss=loss,
        logits=None,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        image_outputs=outputs.image_outputs,
        video_outputs=outputs.video_outputs,
    )
    # DistributedSFTTrainer._record_loss_metrics reads token_accuracy when logits is None.
    result.token_accuracy = token_accuracy
    return result


def apply_muse_glimmer_patches() -> None:
    """Install exact-forward/exact-backward Muse Glimmer training kernels (idempotent)."""
    norm_cls = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    if norm_cls.forward is not _centered_rms_norm_forward:
        verify_upstream_parameters(norm_cls.forward, ("self", "x"), "_centered_rms_norm_forward")
        patch_layer_forward(norm_cls, _centered_rms_norm_forward)

    attn_cls = modeling_muse_glimmer.MuseGlimmerTextAttention
    if attn_cls.forward is not _attention_forward:
        verify_upstream_parameters(
            attn_cls.forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
            "_attention_forward",
        )
        patch_layer_forward(attn_cls, _attention_forward)

    mlp_cls = modeling_muse_glimmer.MuseGlimmerTextMLP
    if mlp_cls.forward is not _mlp_forward:
        verify_upstream_parameters(mlp_cls.forward, ("self", "x"), "_mlp_forward")
        patch_layer_forward(mlp_cls, _mlp_forward)

    cg_cls = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration
    if cg_cls.forward is not _cond_gen_forward:
        patch_layer_forward(cg_cls, _cond_gen_forward)
    cg_cls._HALO_SUPPORTS_SKIP_LOGITS = True
