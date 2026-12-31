# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared HF AutoModel VLM inference helpers (checkpoint load, LoRA merge)."""

from __future__ import annotations

import os

import torch

PROCESSOR_METADATA_KEYS = ("num_patches", "num_tokens", "imgs_sizes")
DIST_ENV_VARS = ("WORLD_SIZE", "RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")


def training_video_messages(messages, video_token="<|video_pad|>"):
    """Use training's bare Qwen video marker without mutating caller messages."""
    result = []
    for message in messages:
        content = message.get("content")
        if message.get("role") != "system":
            if isinstance(content, list):
                content = [
                    {"type": "text", "text": video_token}
                    if isinstance(part, dict) and part.get("type") == "video" else part
                    for part in content
                ]
            elif isinstance(content, str):
                content = content.replace(
                    f"<|vision_start|>{video_token}<|vision_end|>", video_token,
                )
        result.append({**message, "content": content})
    return result


def env_bool(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return default

    value = value.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off", ""}:
        return False

    raise ValueError(f"{name} must be boolean-like, got {os.environ[name]!r}")


def translate(fqn):
    """NeMo Nemotron PEFT: language_model.model.* vs language_model.backbone.*."""
    if fqn.startswith("language_model.model."):
        return "language_model.backbone." + fqn[len("language_model.model.") :]
    return fqn


def lora_merge_param_names(wrapper_fqn):
    names = []
    for fqn in (wrapper_fqn, translate(wrapper_fqn)):
        names.append(f"{fqn}.weight")
    if wrapper_fqn.startswith("language_model.backbone."):
        model_fqn = "language_model.model." + wrapper_fqn[len("language_model.backbone.") :]
        names.append(f"{model_fqn}.weight")
    return list(dict.fromkeys(names))


def resolve_lora_weight(named_params, named_modules, wrapper_fqn):
    for name in lora_merge_param_names(wrapper_fqn):
        param = named_params.get(name)
        if param is not None:
            return param
        module_name = name[: -len(".weight")]
        module = named_modules.get(module_name)
        weight = getattr(module, "weight", None) if module is not None else None
        if isinstance(weight, torch.Tensor):
            return weight
    return None