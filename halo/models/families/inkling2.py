"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and the block and message attention residuals as plain matmuls."""

from __future__ import annotations

import contextlib
import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.env import env_flag
from halo.kernels.inkling2 import (
    inkling2_attn_residual,
    inkling2_chunked_head_ce,
    inkling2_dual_norm_cat,
    inkling2_message_mix,
    inkling2_rms_norm,
    inkling2_softcapped_swiglu,
    inkling2_unweighted_rms_norm,
)
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.head_transform import resolve_head_transform
from halo.models.introspection.config_access import text_config
from halo.models.introspection.loops import layer_passes
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _inkling2_fast_kernels_enabled() -> bool:
    return env_flag("HALO_INKLING2_FAST_KERNELS", True)


def _inkling2_adaptive_ckpt_enabled() -> bool:
    return env_flag("HALO_INKLING2_ADAPTIVE_CKPT", True)


_INKLING2_CKPT_SAFETY_BYTES = 28 * (1024**3)


def _select_uncheckpointed_inkling2_layers(backbone: nn.Module, tokens: int, device: torch.device) -> list[nn.Module]:
    """Pass-aware selective uncheckpointing for Inkling-2-Mini's looped decoder (layers 6..17 run 3 passes)."""
    if (
        not _inkling2_adaptive_ckpt_enabled()
        or not backbone.training
        or not getattr(backbone, "gradient_checkpointing", False)
        or device.type != "cuda"
        or not hasattr(backbone, "layers")
    ):
        return []
    layers = list(backbone.layers)
    if len(layers) < 16 or tokens <= 0 or tokens > 8192:
        return []
    cfg = getattr(backbone, "config", None)
    hidden = int(getattr(cfg, "hidden_size", 0))
    moe_inter = int(getattr(cfg, "moe_intermediate_size", 0))
    top_k = int(getattr(cfg, "num_experts_per_tok", 1))
    if hidden <= 0:
        return []
    passes = layer_passes(cfg)
    if len(passes) != len(layers):
        passes = tuple(1 for _ in layers)

    free_driver, _total = torch.cuda.mem_get_info(device)
    cached_free = max(0, int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device)))
    available = int(free_driver) + cached_free - _INKLING2_CKPT_SAFETY_BYTES
    if available <= 0:
        return []

    # Conservative per-pass activation estimate (MoE sorted_tokens + gate/up + gated + expert_out + attn + convs).
    per_pass_bytes = int(tokens * (20 * hidden + 4 * top_k * (hidden + moe_inter)) * 2 * 1.35)
    if per_pass_bytes <= 0:
        return []

    # Prioritize post-loop (1-pass), then looped (3-pass), then pre-loop (1-pass) from deep to shallow.
    order = list(range(len(layers) - 1, -1, -1))
    chosen: list[nn.Module] = []
    budget = available
    for idx in order:
        cost = passes[idx] * per_pass_bytes
        if cost <= budget:
            chosen.append(layers[idx])
            budget -= cost
    return chosen


@contextlib.contextmanager
def _adaptive_uncheckpoint_inkling2(model: nn.Module, input_ids, inputs_embeds):
    if not _inkling2_adaptive_ckpt_enabled() or not model.training:
        yield
        return
    ref = input_ids if input_ids is not None else inputs_embeds
    if ref is None or not ref.is_cuda:
        yield
        return
    tokens = int(ref.shape[0] * ref.shape[1]) if ref.ndim >= 2 else int(ref.numel())
    inner = getattr(model, "model", None)
    backbone = getattr(inner, "language_model", inner)
    if backbone is None:
        yield
        return
    chosen = _select_uncheckpointed_inkling2_layers(backbone, tokens, ref.device)
    if not chosen:
        yield
        return
    prev = [getattr(layer, "gradient_checkpointing", False) for layer in chosen]
    try:
        for layer in chosen:
            layer.gradient_checkpointing = False
        yield
    finally:
        for layer, flag in zip(chosen, prev, strict=True):
            layer.gradient_checkpointing = flag


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
    )


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states. On CUDA runs a single-pass Triton kernel fusing
    concatenation, unweighted RMSNorm, dot products, softmax, and weighted sum; falls back to two matmuls otherwise."""
    if (
        _inkling2_fast_kernels_enabled()
        and block_states.is_cuda
        and partial_block_states.is_cuda
        and self.query.is_cuda
        and type(self.query) is nn.Parameter
        and not _has_hooks(self.norm)
    ):
        eps = float(getattr(self.norm, "eps", 1e-6))
        return inkling2_attn_residual(block_states, partial_block_states, self.query, eps=eps).unbind(-2)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query.float().view(-1, hidden_size)
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. On CUDA fuses the two unweighted norms and concat
    into one Triton pass and the two tanh/mix elementwise ops into one pass."""
    if (
        _inkling2_fast_kernels_enabled()
        and hidden_states.is_cuda
        and message.is_cuda
        and not _has_hooks(self.norm)
        and hasattr(self.down_proj, "weight")
    ):
        eps = float(getattr(self.norm, "eps", 1e-6))
        gate_hidden = inkling2_dual_norm_cat(hidden_states, message, eps, self.down_proj.weight.dtype)
        gate_hidden = self.down_proj(gate_hidden).float()
        forget_pre = _gate_projection(self.forget_gate_proj, gate_hidden)
        message_pre = _gate_projection(self.message_gate_proj, gate_hidden)
        return inkling2_message_mix(hidden_states, message, forget_pre, message_pre)
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries attend over the previous pass's block states."""
    if (
        _inkling2_fast_kernels_enabled()
        and block_states.is_cuda
        and partial_block_states.is_cuda
        and self.query.is_cuda
        and type(self.query) is nn.Parameter
        and not _has_hooks(self.norm)
    ):
        eps = float(getattr(self.norm, "eps", 1e-6))
        return inkling2_attn_residual(block_states, partial_block_states, self.query[loop_layer_idx], eps=eps)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query[loop_layer_idx].float()
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _softcapped_swiglu_forward(upstream):
    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if _inkling2_fast_kernels_enabled() and gate.is_cuda and up.is_cuda:
            return inkling2_softcapped_swiglu(gate, up, self.gate_softcap.softcap, self.up_softcap.softcap)
        return upstream(self, gate, up)

    return forward


def _rms_norm_forward(upstream):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if _inkling2_fast_kernels_enabled() and hidden_states.is_cuda and type(self.weight) is nn.Parameter:
            return inkling2_rms_norm(hidden_states, self.weight, self.variance_epsilon)
        return upstream(self, hidden_states)

    return forward


def _unweighted_rms_norm_forward(upstream):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if _inkling2_fast_kernels_enabled() and hidden_states.is_cuda:
            return inkling2_unweighted_rms_norm(hidden_states, self.eps)
        return upstream(self, hidden_states)

    return forward


def _can_use_chunked_head_ce(model: nn.Module, hidden_states: torch.Tensor, labels, shift_labels, logits_to_keep) -> bool:
    if not _inkling2_fast_kernels_enabled() or not hidden_states.is_cuda or hidden_states.device.type != "cuda":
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
    if getattr(getattr(model, "loss_function", None), "__name__", "") != "ForCausalLMLoss":
        return False
    return True


def _cond_gen_forward(upstream, output_cls):
    @functools.wraps(upstream)
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        image_grid_thw=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        skip_logits = bool(kwargs.pop("_halo_skip_logits", False))
        if not (skip_logits and self.training and (labels is not None or kwargs.get("shift_labels") is not None)):
            return upstream(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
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
        with _adaptive_uncheckpoint_inkling2(self, input_ids, inputs_embeds):
            outputs = self.model(
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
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
            logits = self.lm_head(hidden_states).float()
            logits = self.logit_softcap(logits)
            loss_kwargs = dict(kwargs)
            if num_items_in_batch is not None:
                loss_kwargs["num_items_in_batch"] = num_items_in_batch
            if shift_labels is not None:
                loss_kwargs["shift_labels"] = shift_labels
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=logits.shape[-1], **loss_kwargs)
            return output_cls(
                loss=loss,
                logits=logits,
                cache=outputs.cache,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                image_outputs=outputs.image_outputs,
                video_outputs=outputs.video_outputs,
                router_logits=outputs.router_logits,
            )

        ht = resolve_head_transform(self)
        w_kept, b_kept = ht.kept_rows(self.lm_head.weight, self.lm_head.bias)
        softcap = (
            ht.softcap
            if ht.softcap is not None
            else (float(self.logit_softcap.softcap) if hasattr(self, "logit_softcap") else None)
        )
        loss, token_accuracy = inkling2_chunked_head_ce(
            hidden_states,
            w_kept,
            b_kept,
            labels,
            shift_labels=shift_labels,
            softcap=softcap,
            num_items_in_batch=num_items_in_batch,
        )
        result = output_cls(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
            router_logits=outputs.router_logits,
        )
        result.token_accuracy = token_accuracy
        return result

    return forward


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _short_convolution_forward(upstream):
    """On a packed row, the upstream convolution less the taps that reach into the previous document; a row holding
    one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On a packed row, the upstream convolution with each tap's weight zeroed where it reaches into the previous
    document; a row holding one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))
    swiglu = cls("SoftcappedSwiGLU")
    patch_layer_forward(swiglu, _softcapped_swiglu_forward(swiglu.forward))
    rms = cls("RMSNorm")
    patch_layer_forward(rms, _rms_norm_forward(rms.forward))
    unweighted_rms = cls("UnweightedRMSNorm")
    patch_layer_forward(unweighted_rms, _unweighted_rms_norm_forward(unweighted_rms.forward))
    cg_cls = cls("ForConditionalGeneration")
    out_cls = cls("CausalLMOutputWithPast")
    patch_layer_forward(cg_cls, _cond_gen_forward(cg_cls.forward, out_cls))
    cg_cls._HALO_SUPPORTS_SKIP_LOGITS = True


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
