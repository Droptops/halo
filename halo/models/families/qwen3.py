"""Qwen3 exact-forward / exact-backward Triton kernels (when Liger is off) and VRAM-budgeted adaptive checkpointing."""

from __future__ import annotations

import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3 import modeling_qwen3

from halo.env import env_flag
from halo.kernels.fused_glu import is_silu_activation
from halo.kernels.qwen3 import qwen3_qk_head_norm_rope, qwen3_rms_norm, qwen3_swiglu
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.upstream.upstream_guard import verify_upstream_parameters

UPSTREAM_RMS_NORM_FORWARD = modeling_qwen3.Qwen3RMSNorm.forward
UPSTREAM_ATTENTION_FORWARD = modeling_qwen3.Qwen3Attention.forward
UPSTREAM_MLP_FORWARD = modeling_qwen3.Qwen3MLP.forward

_ADAPTIVE_CKPT_SAFETY_BYTES = 24 * (1024**3)
_ADAPTIVE_CKPT_MAX_TOKENS = 32768


def _is_standard_rms_norm(mod: nn.Module) -> bool:
    if isinstance(mod, modeling_qwen3.Qwen3RMSNorm):
        return type(mod.weight) is nn.Parameter and not _has_hooks(mod)
    if type(mod).__name__ == "LigerRMSNorm":
        return (
            type(getattr(mod, "weight", None)) is nn.Parameter
            and float(getattr(mod, "offset", 0.0)) == 0.0
            and not _has_hooks(mod)
        )
    return False


def _rms_norm_eps(mod: nn.Module) -> float:
    return float(getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6)))


def _qwen3_fast_kernels_enabled() -> bool:
    return env_flag("HALO_QWEN3_FAST_KERNELS", True)


def _adaptive_ckpt_enabled() -> bool:
    return env_flag("HALO_OFFLINE_GRPO_ADAPTIVE_CKPT", True)


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
    )


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if not _qwen3_fast_kernels_enabled() or not hidden_states.is_cuda or hidden_states.device.type != "cuda":
        return UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)
    if type(self.weight) is not nn.Parameter:
        return UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)
    return qwen3_rms_norm(hidden_states, self.weight, self.variance_epsilon)


def _attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    cache=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if (
        not _qwen3_fast_kernels_enabled()
        or not hidden_states.is_cuda
        or hidden_states.device.type != "cuda"
        or cache is not None
        or not _is_standard_rms_norm(self.q_norm)
        or not _is_standard_rms_norm(self.k_norm)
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
    cos, sin = position_embeddings

    q_raw = self.q_proj(hidden_states).view(hidden_shape)
    k_raw = self.k_proj(hidden_states).view(hidden_shape)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    query_states, key_states = qwen3_qk_head_norm_rope(
        q_raw,
        self.q_norm.weight,
        k_raw,
        self.k_norm.weight,
        cos,
        sin,
        _rms_norm_eps(self.q_norm),
        _rms_norm_eps(self.k_norm),
    )

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_qwen3.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not _qwen3_fast_kernels_enabled() or not x.is_cuda or x.device.type != "cuda":
        return UPSTREAM_MLP_FORWARD(self, x)
    use_silu = getattr(self, "_halo_qwen3_silu", None)
    if use_silu is None:
        use_silu = is_silu_activation(self.act_fn)
        self._halo_qwen3_silu = use_silu
    if not use_silu:
        return UPSTREAM_MLP_FORWARD(self, x)
    return self.down_proj(qwen3_swiglu(self.gate_proj(x), self.up_proj(x)))


def _layers_dropout_free(backbone: nn.Module) -> bool:
    cached = getattr(backbone, "_halo_qwen3_dropout_free", None)
    if cached is not None:
        return cached
    cfg = getattr(backbone, "config", None)
    if getattr(cfg, "attention_dropout", 0.0):
        backbone._halo_qwen3_dropout_free = False
        return False
    for mod in backbone.layers.modules():
        if isinstance(mod, nn.Dropout) and mod.p > 0.0:
            backbone._halo_qwen3_dropout_free = False
            return False
    backbone._halo_qwen3_dropout_free = True
    return True


def compute_uncheckpointed_decoder_layers(
    backbone: nn.Module,
    tokens: int,
    device: torch.device,
    elem_size: int,
) -> int:
    """Analytical step-invariant VRAM budget for disabling activation checkpointing on trailing decoder layers."""
    if (
        not _adaptive_ckpt_enabled()
        or not backbone.training
        or not getattr(backbone, "gradient_checkpointing", False)
        or device.type != "cuda"
        or not hasattr(backbone, "layers")
        or not _layers_dropout_free(backbone)
    ):
        return 0
    cfg = getattr(backbone, "config", None)
    num_layers = int(getattr(cfg, "num_hidden_layers", len(backbone.layers)))
    if num_layers <= 0 or tokens <= 0 or tokens > _ADAPTIVE_CKPT_MAX_TOKENS or elem_size <= 0:
        return 0
    hidden = int(getattr(cfg, "hidden_size", 0))
    intermediate = int(getattr(cfg, "intermediate_size", 0))
    n_heads = int(getattr(cfg, "num_attention_heads", 0))
    head_dim = int(getattr(cfg, "head_dim", hidden // max(n_heads, 1)))
    q_dim = n_heads * head_dim
    if hidden <= 0 or intermediate <= 0 or q_dim <= 0:
        return 0

    free_driver, _total = torch.cuda.mem_get_info(device)
    cached_free = max(0, int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device)))
    base_ckpt_bytes = num_layers * tokens * hidden * elem_size
    available = int(free_driver) + cached_free - base_ckpt_bytes - _ADAPTIVE_CKPT_SAFETY_BYTES
    if available <= 0:
        return 0
    per_layer_bytes = int(tokens * (6 * hidden + 3 * intermediate + 5 * q_dim) * elem_size * 1.30)
    if per_layer_bytes <= 0:
        return 0
    return min(num_layers, max(0, available // per_layer_bytes))


@contextlib.contextmanager
def adaptive_uncheckpoint_decoder(model: nn.Module, tokens: int, device: torch.device):
    """Temporarily disables checkpointing on trailing decoder layers that fit cleanly inside free VRAM."""
    if not _adaptive_ckpt_enabled() or not model.training or device.type != "cuda":
        yield
        return
    base = base_transformers_model(model)
    backbone = getattr(base, "model", None)
    if backbone is None or not hasattr(backbone, "layers"):
        yield
        return
    embed = getattr(backbone, "embed_tokens", None)
    elem_size = int(embed.weight.element_size()) if embed is not None and hasattr(embed, "weight") else 2
    n_skip = compute_uncheckpointed_decoder_layers(backbone, tokens, device, elem_size)
    if n_skip <= 0:
        yield
        return
    num_layers = len(backbone.layers)
    unckpt = list(backbone.layers[num_layers - n_skip : num_layers])
    prev = [getattr(layer, "gradient_checkpointing", False) for layer in unckpt]
    try:
        for layer in unckpt:
            layer.gradient_checkpointing = False
        yield
    finally:
        for layer, flag in zip(unckpt, prev, strict=True):
            layer.gradient_checkpointing = flag


@contextlib.contextmanager
def scoped_packed_flash_attention(model: nn.Module, flash_impl: str):
    """Temporarily set ``_attn_implementation = flash_impl`` for a packed varlen forward, including during
    backward recomputation of any decoder layer that remained gradient-checkpointed."""
    base = base_transformers_model(model)
    cfg = getattr(base, "config", None)
    if cfg is None:
        yield
        return
    cfg_objs = [cfg]
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None and text_cfg is not cfg:
        cfg_objs.append(text_cfg)
    prev_impls = [getattr(c, "_attn_implementation", None) for c in cfg_objs]
    if all(p == flash_impl for p in prev_impls):
        yield
        return

    def _wrap_recompute(orig_ckpt_fn):
        def _ckpt(func, *args, **kwargs):
            def _wrapped(*f_args, **f_kwargs):
                saved = [getattr(c, "_attn_implementation", None) for c in cfg_objs]
                try:
                    for c in cfg_objs:
                        c._attn_implementation = flash_impl
                    return func(*f_args, **f_kwargs)
                finally:
                    for c, s in zip(cfg_objs, saved, strict=True):
                        c._attn_implementation = s

            return orig_ckpt_fn(_wrapped, *args, **kwargs)

        return _ckpt

    backbone = getattr(base, "model", None)
    wrapped_layers: list[tuple[nn.Module, object]] = []
    if backbone is not None and hasattr(backbone, "layers") and model.training:
        for layer in backbone.layers:
            if getattr(layer, "gradient_checkpointing", False) and hasattr(layer, "_gradient_checkpointing_func"):
                orig = layer._gradient_checkpointing_func
                wrapped_layers.append((layer, orig))
                layer._gradient_checkpointing_func = _wrap_recompute(orig)
    try:
        for c in cfg_objs:
            c._attn_implementation = flash_impl
        yield
    finally:
        for layer, orig in wrapped_layers:
            layer._gradient_checkpointing_func = orig
        for c, prev in zip(cfg_objs, prev_impls, strict=True):
            c._attn_implementation = prev


@contextlib.contextmanager
def scoped_native_rms_norm(model: nn.Module):
    """Temporarily route standard LigerRMSNorm decoder norms through native C++ F.rms_norm to eliminate Python
    autograd.Function + Triton launch overhead on packed small-batch Offline GRPO steps."""
    if not _qwen3_fast_kernels_enabled():
        yield
        return
    base = base_transformers_model(model)
    backbone = getattr(base, "model", None)
    if backbone is None or not hasattr(backbone, "layers"):
        yield
        return
    targets: list[nn.Module] = []
    for layer in backbone.layers:
        for attr in ("input_layernorm", "post_attention_layernorm"):
            mod = getattr(layer, attr, None)
            if mod is not None and type(mod).__name__ == "LigerRMSNorm" and _is_standard_rms_norm(mod):
                targets.append(mod)
    final_norm = getattr(backbone, "norm", None)
    if final_norm is not None and type(final_norm).__name__ == "LigerRMSNorm" and _is_standard_rms_norm(final_norm):
        targets.append(final_norm)
    if not targets:
        yield
        return

    saved: list[tuple[nn.Module, object, bool]] = []

    def _make_fast_fwd(mod: nn.Module):
        eps = _rms_norm_eps(mod)
        norm_shape = (int(mod.weight.shape[0]),)

        def _fast_fwd(x: torch.Tensor) -> torch.Tensor:
            return F.rms_norm(x, norm_shape, mod.weight, eps)

        return _fast_fwd

    try:
        for module in targets:
            had_inst = "forward" in module.__dict__
            prev = module.__dict__.get("forward")
            saved.append((module, prev, had_inst))
            module.forward = _make_fast_fwd(module)
        yield
    finally:
        for module, prev, had_inst in saved:
            if had_inst:
                module.__dict__["forward"] = prev
            else:
                module.__dict__.pop("forward", None)


def apply_qwen3_patches() -> None:
    """Install exact-forward/exact-backward Qwen3 Triton kernels (idempotent; respects Liger if installed)."""
    norm_cls = modeling_qwen3.Qwen3RMSNorm
    if norm_cls.forward is UPSTREAM_RMS_NORM_FORWARD:
        verify_upstream_parameters(norm_cls.forward, ("self", "hidden_states"), "_rms_norm_forward")
        patch_layer_forward(norm_cls, _rms_norm_forward)

    attn_cls = modeling_qwen3.Qwen3Attention
    if attn_cls.forward is UPSTREAM_ATTENTION_FORWARD:
        verify_upstream_parameters(
            attn_cls.forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
            "_attention_forward",
        )
        patch_layer_forward(attn_cls, _attention_forward)

    mlp_cls = modeling_qwen3.Qwen3MLP
    if mlp_cls.forward is UPSTREAM_MLP_FORWARD:
        verify_upstream_parameters(mlp_cls.forward, ("self", "x"), "_mlp_forward")
        patch_layer_forward(mlp_cls, _mlp_forward)
