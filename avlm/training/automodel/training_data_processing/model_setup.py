# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NeMo AutoModel VLM setup and compatibility helpers."""

from __future__ import annotations

import inspect
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)

_MAMBA_KERNEL_NAME = "mamba_split_conv1d_scan_combined"
_MAMBA_PATCHED = "_avlm_mamba_out_proj_lora"
_MAMBA_OUT_PROJ: ContextVar[torch.nn.Module | None] = ContextVar(
    "avlm_mamba_out_proj_lora", default=None
)


def _has_lora(module: torch.nn.Module | None) -> bool:
    return module is not None and hasattr(module, "lora_A") and hasattr(module, "lora_B")


def _call_mamba_without_out_proj(kernel, args, kwargs):
    """Run the fused Mamba kernel without its output projection."""
    try:
        bound = inspect.signature(kernel).bind(*args, **kwargs)
    except (TypeError, ValueError):
        bound = None
    if bound is not None and "outproj_weight" in bound.signature.parameters:
        if bound.arguments.get("outproj_weight") is None:
            return kernel(*args, **kwargs), False
        bound.arguments["outproj_weight"] = None
        bound.arguments["outproj_bias"] = None
        return kernel(*bound.args, **bound.kwargs), True
    if kwargs.get("outproj_weight") is None:
        return kernel(*args, **kwargs), False
    kwargs = dict(kwargs)
    kwargs["outproj_weight"] = None
    kwargs["outproj_bias"] = None
    return kernel(*args, **kwargs), True


def _enable_mamba_out_proj_lora(_model: torch.nn.Module) -> int:
    """Make fused Mamba training call an attached ``out_proj`` LoRA adapter."""
    from mamba_ssm.ops.triton import ssd_combined
    from nemo_automodel.components.models.nemotron_v3.layers import NemotronV3Mamba2Mixer

    forward = NemotronV3Mamba2Mixer.forward
    if getattr(forward, _MAMBA_PATCHED, False):
        return 1
    kernel = getattr(ssd_combined, _MAMBA_KERNEL_NAME, None)
    if not callable(kernel) or _MAMBA_KERNEL_NAME not in forward.__code__.co_names:
        return 0

    def kernel_without_out_proj(*args, **kwargs):
        out_proj = _MAMBA_OUT_PROJ.get()
        if out_proj is None:
            return kernel(*args, **kwargs)
        result, stripped = _call_mamba_without_out_proj(kernel, args, kwargs)
        return out_proj(result) if stripped else result

    def forward_with_out_proj_lora(self, *args, **kwargs):
        out_proj = getattr(self, "out_proj", None)
        if not _has_lora(out_proj):
            return forward(self, *args, **kwargs)
        token = _MAMBA_OUT_PROJ.set(out_proj)
        try:
            return forward(self, *args, **kwargs)
        finally:
            _MAMBA_OUT_PROJ.reset(token)

    setattr(kernel_without_out_proj, _MAMBA_PATCHED, True)
    ssd_combined.mamba_split_conv1d_scan_combined = kernel_without_out_proj
    setattr(forward_with_out_proj_lora, _MAMBA_PATCHED, True)
    NemotronV3Mamba2Mixer.forward = forward_with_out_proj_lora
    logger.info("Enabled Mamba out_proj LoRA path.")
    return 1


def _configure_nemotron_omni_vision_and_checkpoint() -> None:
    """Register NemotronOmni vision layers for full-layer AC and allow CPU-offloaded RADIO DTensor save."""
    try:
        from nemo_automodel.components.distributed import parallelizer as dist_parallelizer

        orig_get_specs = getattr(dist_parallelizer, "_get_model_layer_group_specs", None)
        if orig_get_specs is not None and not getattr(orig_get_specs, "_avlm_omni_vision_ac", False):
            _omni_layers = {
                "language": ["language_model.model.layers", "model.layers"],
                "vision": ["vision_model.encoder.layer", "vision_model.radio_model.model.blocks"],
                "audio": ["sound_encoder.layers"],
            }

            def _get_specs():
                specs = dict(orig_get_specs())
                specs.setdefault("FSDPNemotronOmniForConditionalGeneration", _omni_layers)
                specs.setdefault("NemotronOmniForConditionalGeneration", _omni_layers)
                return specs

            _get_specs._avlm_omni_vision_ac = True
            dist_parallelizer._get_model_layer_group_specs = _get_specs
    except Exception:
        pass

    try:
        from nemo_automodel.components.distributed import activation_checkpointing as ac_mod

        orig_sub_ac = getattr(ac_mod, "apply_submodule_checkpointing", None)
        if orig_sub_ac is not None and not getattr(orig_sub_ac, "_avlm_full_layer_vision_ac", False):

            def _apply_vision_layer_ac(layers, has_kv_sharing=False, *, context_fn=None):
                if not has_kv_sharing and layers and type(layers[0]).__name__ in ("RadioLayer", "Block"):
                    for layer in layers:
                        if not hasattr(layer, "_avlm_ac_wrapped"):
                            layer._avlm_ac_wrapped = True
                            orig_fwd = layer.forward

                            def _ckpt_fwd(*args, _fn=orig_fwd, _ctx=context_fn, **kwargs):
                                if not torch.is_grad_enabled():
                                    return _fn(*args, **kwargs)
                                ckpt_kwargs = {"use_reentrant": False, "preserve_rng_state": True}
                                if _ctx is not None:
                                    ckpt_kwargs["context_fn"] = _ctx
                                return torch.utils.checkpoint.checkpoint(_fn, *args, **ckpt_kwargs, **kwargs)

                            layer.forward = _ckpt_fwd
                    logger.info("Applied full-layer activation checkpointing to %d vision layers", len(layers))
                    return
                return orig_sub_ac(layers, has_kv_sharing=has_kv_sharing, context_fn=context_fn)

            _apply_vision_layer_ac._avlm_full_layer_vision_ac = True
            ac_mod.apply_submodule_checkpointing = _apply_vision_layer_ac
    except Exception:
        pass

    try:
        from torch.distributed.tensor import DTensor
        from nemo_automodel.components.models.nemotron_omni import state_dict_adapter as omni_sda

        orig_to_legacy = getattr(omni_sda, "_radio_native_to_legacy", None)
        if orig_to_legacy is None or getattr(orig_to_legacy, "_avlm_cpu_dtensor_patched", False):
            return

        qkv_targets = getattr(
            omni_sda,
            "_RADIO_QKV_SPLIT_TARGETS",
            ("attention.attention.query", "attention.attention.key", "attention.attention.value"),
        )

        def _to_device(t: Any, device: str, placements: Any = None) -> Any:
            if not isinstance(t, DTensor) or t._local_tensor.device.type == device:
                return t
            if device == "cpu" and placements is not None and t.placements != placements:
                t = t.redistribute(t.device_mesh, placements)
            return DTensor.from_local(
                t._local_tensor.to(device),
                t.device_mesh,
                t.placements,
                run_check=False,
                shape=t.size(),
                stride=t.stride(),
            )

        def _radio_native_to_legacy_cpu_safe(vision_sub_dict):
            offloaded = next(
                (
                    v.placements
                    for k, v in vision_sub_dict.items()
                    if any(t in k for t in qkv_targets) and isinstance(v, DTensor) and v._local_tensor.is_cpu
                ),
                None,
            )
            if offloaded is None:
                return orig_to_legacy(vision_sub_dict)
            inp = {
                k: (_to_device(v, "cuda") if any(t in k for t in qkv_targets) else v)
                for k, v in vision_sub_dict.items()
            }
            out = orig_to_legacy(inp)
            return {k: (_to_device(v, "cpu", offloaded) if "attn.qkv" in k else v) for k, v in out.items()}

        _radio_native_to_legacy_cpu_safe._avlm_cpu_dtensor_patched = True
        omni_sda._radio_native_to_legacy = _radio_native_to_legacy_cpu_safe
    except Exception:
        pass


def apply_never_grad_param_freeze_patch() -> None:
    """Freeze the unused RADIO patch embedder before optimizer construction and configure model setup."""
    from nemo_automodel.recipes.vlm.finetune import FinetuneRecipeForVLM as _FinetuneRecipeForVLM

    _configure_nemotron_omni_vision_and_checkpoint()
    setup_globals = _FinetuneRecipeForVLM.setup.__globals__
    if getattr(setup_globals["build_model"], "_avlm_never_grad_freeze", False):
        return
    orig_build_model = setup_globals["build_model"]

    def build_model_freezing_never_grad(*args, **kwargs):
        _configure_nemotron_omni_vision_and_checkpoint()
        model = orig_build_model(*args, **kwargs)
        enabled = _enable_mamba_out_proj_lora(model)
        peft = kwargs.get("cfg_peft", args[2] if len(args) > 2 else None)
        if peft is not None and "*mixer.out_proj*" not in peft.exclude_modules and not enabled:
            raise RuntimeError("Mamba out_proj LoRA was requested but its training path was not enabled")
        # The unused 2D image patch embedder receives no gradients on video-only data
        # and has no optimizer state to restore (both legacy timm RADIO and native RADIO).
        for name, param in model.named_parameters():
            if name in (
                "vision_model.radio_model.model.patch_generator.embedder.weight",
                "vision_model.embeddings.patch_projection.weight",
            ):
                param.requires_grad = False
        return model

    build_model_freezing_never_grad._avlm_never_grad_freeze = True
    setup_globals["build_model"] = build_model_freezing_never_grad


@torch.no_grad()
def materialize_fused_adam_restore_state(optimizer, metadata, prefix=("optim",)):
    """Create checkpoint-declared lazy state so DCP can restore it.

    A fresh FusedAdam state_dict lacks moments and group ``step``; DCP otherwise
    silently skips them. TE's initializer preserves DTensor layouts and master
    remainders without taking an update. Metadata keeps zero-update checkpoints
    uninitialized.
    """
    prefix = tuple(map(str, prefix))
    planner_data = getattr(metadata, "planner_data", None) or {}
    paths = {
        tuple(map(str, planner_data.get(key, key.split("."))))
        for key in metadata.state_dict_metadata
    }
    names_by_prefix = {}
    for path in paths:
        if path:
            names_by_prefix.setdefault(path[:-1], set()).add(path[-1])
    # Bypass TE's state conversion: only parameter IDs are needed here.
    groups = torch.optim.Optimizer.state_dict(optimizer)["param_groups"]
    required = {"exp_avg", "exp_avg_sq"}
    if optimizer.master_weights:
        required.add("master_param")
    plans = []
    for index, (group, saved_group) in enumerate(zip(optimizer.param_groups, groups)):
        has_step = prefix + ("param_groups", str(index), "step") in paths
        for param, param_id in zip(group["params"], saved_group["params"]):
            state_prefix = prefix + ("state", str(param_id))
            names = names_by_prefix.get(state_prefix, set())
            if not names:
                continue
            if names != required or not has_step:
                raise RuntimeError(
                    f"Incomplete or incompatible FusedAdam checkpoint at {state_prefix}: "
                    f"state keys={sorted(names)}, expected={sorted(required)}, "
                    f"group step present={has_step}. Cannot restore optimizer history."
                )
            existing = optimizer.state.get(param, {})
            if existing and set(existing) != required:
                raise RuntimeError(
                    f"Partially initialized FusedAdam state for parameter {param_id}; "
                    "restore into a fresh optimizer."
                )
            plans.append((param, not bool(existing)))
    # Validate all layouts before modifying the optimizer.
    for index, group in enumerate(optimizer.param_groups):
        if prefix + ("param_groups", str(index), "step") in paths and "step" not in group:
            group["step"] = (
                torch.zeros(1, dtype=torch.int32, device=optimizer._dummy_overflow_buf.device)
                if optimizer.capturable else 0
            )
    count = 0
    for param, initialize in plans:
        if initialize:
            optimizer.initialize_state(
                param,
                store_param_remainders=(
                    optimizer.store_param_remainders and param.dtype == torch.bfloat16
                ),
            )
            count += 1
    return count


@contextmanager
def native_fused_adam_checkpoint_restore(checkpointer):
    """Prepare native PEFT FusedAdam state only during this checkpoint restore."""
    if checkpointer is None:
        yield
        return
    original = checkpointer.load_optimizer
    had_override = "load_optimizer" in vars(checkpointer)
    previous_override = vars(checkpointer).get("load_optimizer")

    @wraps(original)
    def load_optimizer(optimizer, model, weights_path, scheduler=None, **kwargs):
        from nemo_automodel.components.checkpoint.stateful_wrappers import OptimizerState
        from torch.distributed.checkpoint import FileSystemReader

        # AutoModel releases differ in their optional topology arguments.
        options = {
            "is_peft": checkpointer.config.is_peft,
            "cpu_offload": checkpointer.config.cpu_offload,
            "has_expert_parallelism": getattr(checkpointer, "moe_mesh", None) is not None,
            "optimizer_part_ids": kwargs.get("optimizer_part_ids"),
        }
        supported = inspect.signature(OptimizerState).parameters
        state = OptimizerState(
            model, optimizer, scheduler,
            **{key: value for key, value in options.items() if key in supported},
        )
        if getattr(state, "_use_native_optimizer_state", False):
            try:
                from transformer_engine.pytorch.optimizers.fused_adam import FusedAdam
            except ImportError:
                FusedAdam = None
            optimizers = state.optimizer
            targets = [
                (index, opt) for index, opt in enumerate(optimizers)
                if FusedAdam is not None and isinstance(opt, FusedAdam)
            ]
            if targets:
                metadata = FileSystemReader(str(Path(weights_path) / "optim")).read_metadata()
                part_ids = getattr(state, "optimizer_part_ids", None)
                if part_ids is None and len(optimizers) != 1:
                    raise RuntimeError("Native multi-optimizer restore requires optimizer part IDs.")
                for index, opt in targets:
                    prefix = (
                        ("optim",) if part_ids is None
                        else ("optim", "optimizer_parts", f"stage_{part_ids[index]}")
                    )
                    count = materialize_fused_adam_restore_state(opt, metadata, prefix)
                    logger.info(
                        "Prepared native FusedAdam checkpoint restore: "
                        "%d lazy parameter states; saved step/moments will be loaded by DCP",
                        count,
                    )
        return original(optimizer, model, weights_path, scheduler, **kwargs)

    checkpointer.load_optimizer = load_optimizer
    try:
        yield
    finally:
        if had_override:
            checkpointer.load_optimizer = previous_override
        else:
            del checkpointer.load_optimizer
