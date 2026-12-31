# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Entry point for vLLM OpenAI api_server (see vllm_server.sh for flags)."""

from __future__ import annotations

import importlib.util
import os
import runpy
import sys
from functools import cache, wraps
from pathlib import Path


def _register_hub_checkpoint_video_loader() -> None:
    loader = (
        Path(__file__).resolve().parent / "utils" / "hub_checkpoint_video_loader.py"
    )
    spec = importlib.util.spec_from_file_location(
        "vllm_deploy_hub_checkpoint_video_loader", loader
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"failed to load {loader}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


def _install_qwen_video_prompt() -> None:
    """Normalize Qwen template inputs after vLLM has extracted the media."""
    from vllm.renderers import hf

    from avlm.inference.common.models.hf_vlm_common import training_video_messages

    original = hf.safe_apply_chat_template
    if getattr(original, "_avlm_video_prompt", False):
        return

    @wraps(original)
    def apply(model_config, tokenizer, conversation, **kwargs):
        if model_config.hf_config.model_type in {"qwen3_5", "qwen3_5_moe"}:
            conversation = training_video_messages(
                conversation, getattr(tokenizer, "video_token", "<|video_pad|>"),
            )
        return original(model_config, tokenizer, conversation, **kwargs)

    apply._avlm_video_prompt = True
    hf.safe_apply_chat_template = apply


def _install_nemotron_video_geometry() -> None:
    """Honor the checkpoint processor's video sizing, as stock inference does."""
    from vllm.model_executor.models.nano_nemotron_vl import NanoNemotronVLProcessingInfo
    from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

    original = NanoNemotronVLProcessingInfo.get_hf_processor
    if getattr(original, "_avlm_video_geometry", False):
        return

    @cache
    def settings(model, revision):
        config = get_hf_file_to_dict("processor_config.json", model, revision) or {}
        return config.get("image_processor", {})

    @wraps(original)
    def get_processor(self, **kwargs):
        processor = original(self, **kwargs)
        config = self.ctx.model_config
        video_settings = settings(config.model, config.revision)
        for key in ("video_target_num_patches", "video_maintain_aspect_ratio"):
            if key in video_settings:
                setattr(processor, key, video_settings[key])
        return processor

    get_processor._avlm_video_geometry = True
    NanoNemotronVLProcessingInfo.get_hf_processor = get_processor


def _install_nemotron_vision_norm() -> None:
    """Keep checkpointed vision normalization before spatial downsampling."""
    import torch
    from vllm.model_executor.models.nano_nemotron_vl import NemotronH_Nano_VL_V2 as Model

    load_weights = Model.load_weights
    if getattr(load_weights, "_avlm_vision_norm", False):
        return
    pixel_shuffle = Model.pixel_shuffle
    prefix = "vision_projector.vision_final_layernorm."

    @wraps(load_weights)
    def load(self, weights):
        enabled = any(
            self.model_config.multimodal_config.get_limit_per_prompt(kind) != 0
            for kind in ("image", "video", "audio")
        )
        seen = set()

        def remaining():
            for name, weight in weights:
                if not enabled or not name.startswith(prefix):
                    yield name, weight
                    continue
                if getattr(self, "_avlm_vision_norm", None) is None:
                    reference = next(self.mlp1.parameters())
                    self._avlm_vision_norm = torch.nn.LayerNorm(
                        self.config.vit_hidden_size,
                        eps=self.config.vision_config.layer_norm_eps,
                        device=reference.device, dtype=reference.dtype,
                    )
                key = name.removeprefix(prefix)
                self._avlm_vision_norm.load_state_dict({key: weight}, strict=False)
                seen.add(key)

        result = load_weights(self, remaining())
        if seen and seen != {"weight", "bias"}:
            raise ValueError("Checkpoint has an incomplete final vision LayerNorm")
        return result

    @wraps(pixel_shuffle)
    def shuffle(self, features, *args, **kwargs):
        norm = getattr(self, "_avlm_vision_norm", None)
        return pixel_shuffle(self, norm(features) if norm is not None else features, *args, **kwargs)

    load._avlm_vision_norm = True
    Model.load_weights = load
    Model.pixel_shuffle = shuffle


def _initialize_process() -> None:
    """Install deployment hooks in the API process and spawned engine/workers."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    # Load NVDEC before vLLM imports other FFmpeg bindings.
    if os.environ.get("VLLM_VIDEO_DECODE", "auto").lower() == "nvdec":
        importlib.import_module("avlm.utils.nvdec").load_nvdec()
    _register_hub_checkpoint_video_loader()
    if os.environ.get("VLLM_MODEL_FAMILY") == "qwen3_5":
        _install_qwen_video_prompt()
    else:
        _install_nemotron_video_geometry()
        _install_nemotron_vision_norm()
    if os.environ.get("VLLM_VIDEO_DECODE", "auto").lower() == "nvdec":
        nvdec_processor = importlib.import_module(
            "avlm.deployment.vLLM.utils.nvdec_processor"
        )
        nvdec_processor.install_nvdec_processor()
        nvdec_processor.install_nvdec_media_cache_hash()


def main() -> None:
    _initialize_process()
    # Keep this wrapper as sys.modules["__main__"]: multiprocessing.spawn then
    # re-executes it as __mp_main__ before unpickling vLLM's process target.
    runpy.run_module(
        "vllm.entrypoints.openai.api_server", run_name="__main__", alter_sys=False,
    )


if __name__ == "__main__":
    main()
elif __name__ == "__mp_main__":
    # Profiling builds processors in fresh engine/worker interpreters too.
    _initialize_process()
