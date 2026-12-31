# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoModel, AutoProcessor
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from avlm.inference.common.models import InferenceModel
from avlm.inference.common.utils.video_io import (
    load_hf_frames,
    local_video_path,
    validate_video_decode,
)
from avlm.training.automodel.training_data_processing.video_sound_utils import (
    video_has_audio_stream,
)
from avlm.utils.nvdec_processor import nvdec_processor


PROCESSOR_METADATA_KEYS = ("num_patches", "num_tokens", "imgs_sizes")
DIST_ENV_VARS = ("WORLD_SIZE", "RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")


# NeMo PEFT wrappers use language_model.model.*; checkpoints use language_model.backbone.*
def translate(fqn):
    if fqn.startswith("language_model.model."):
        return "language_model.backbone." + fqn[len("language_model.model.") :]
    return fqn


def lora_merge_param_names(wrapper_fqn):
    """Map adapter module paths to possible HF parameter names (weight suffix added)."""
    names = []
    for fqn in (
        wrapper_fqn,
        translate(wrapper_fqn),
    ):
        names.append(f"{fqn}.weight")
    if wrapper_fqn.startswith("language_model.backbone."):
        model_fqn = (
            "language_model.model." + wrapper_fqn[len("language_model.backbone.") :]
        )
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


@contextmanager
def lora_merge_weight(named_modules, wrapper_fqn):
    """Merge into resident storage or the CPU storage used by an offload hook."""
    # Hooks replace Parameter objects when they materialize/offload a block.
    param = resolve_lora_weight({}, named_modules, wrapper_fqn)
    if param is None or not param.is_meta:
        yield param
        return

    for name in lora_merge_param_names(wrapper_fqn):
        module_name = name.rsplit(".", 1)[0]
        if getattr(named_modules.get(module_name), "weight", None) is not param:
            continue
        parts = name.split(".")
        # A preload hook can own a whole parent block rather than the leaf.
        for depth in range(len(parts) - 1, -1, -1):
            owner = named_modules[".".join(parts[:depth])]
            local_name = ".".join(parts[depth:])
            pending = [getattr(owner, "_hf_hook", None)]
            while pending:
                hook = pending.pop()
                pending.extend(getattr(hook, "hooks", ()))
                weights = getattr(hook, "weights_map", None)
                if not getattr(hook, "offload", False) or weights is None or local_name not in weights:
                    continue
                backing = weights[local_name]
                if backing.is_meta:
                    raise RuntimeError(f"Offload storage is still meta for {name}")
                yield backing
                expected = backing.detach().clone()
                if not torch.equal(weights[local_name], expected):
                    raise RuntimeError(f"LoRA update did not persist in offload storage for {name}")
                # Exercise the same materialization used before inference, then
                # restore offloading. Checking the meta parameter itself is not enough.
                hook.pre_forward(owner)
                try:
                    live = owner.get_parameter(local_name)
                    if live.is_meta or not torch.equal(live, expected.to(live.device)):
                        raise RuntimeError(f"Inference hook did not load the merged LoRA weight for {name}")
                finally:
                    hook.post_forward(owner, None)
                return
    raise RuntimeError(f"Cannot find offload storage for LoRA weight {wrapper_fqn}")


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


def checkpoint_model_loader(config, model_path, local_files_only):
    """Keep Super-VL's saved vision norm when SFT disables language-model MTP."""
    model_ref = config.auto_map["AutoModel"]
    if not model_ref.endswith(".NemotronH_Omni_Reasoning_V3"):
        return AutoModel
    if getattr(config.llm_config, "num_nextn_predict_layers", 0):
        return AutoModel

    index = Path(model_path) / "model.safetensors.index.json"
    weights = Path(model_path) / "model.safetensors"
    if index.is_file():
        keys = json.loads(index.read_text())["weight_map"]
    elif weights.is_file():
        with safe_open(str(weights), framework="pt") as f:
            keys = set(f.keys())
    else:
        return AutoModel
    norm_keys = {
        "vision_projector.vision_final_layernorm.weight",
        "vision_projector.vision_final_layernorm.bias",
    }
    if not norm_keys.intersection(keys):
        return AutoModel
    if not norm_keys.issubset(keys):
        raise ValueError("Super-VL checkpoint has an incomplete final vision LayerNorm")

    model_class = get_class_from_dynamic_module(
        model_ref, model_path, local_files_only=local_files_only
    )

    class SuperVLWithVisionNorm(model_class):
        def __init__(self, config):
            super().__init__(config)
            if self.vision_projector.vision_final_layernorm is None:
                self.vision_projector.vision_final_layernorm = torch.nn.LayerNorm(
                    config.vit_hidden_size, eps=config.vision_config.layer_norm_eps
                )

    return SuperVLWithVisionNorm


# will fail if audio is included and OMP_NUM_THREADS=1 is not set
class NemotronHF(InferenceModel):
    def __init__(
        self,
        model_path,
        hf_model_path,
        reasoning=False,
        include_audio=True,
        include_video_metadata=True,
        adapter_path=None,
        single_line=False,
        resize=False,
        device_map=None,
        video_pruning_rate=0.0,
        video_decode="decord",
        **kwargs,
    ):
        if not model_path:
            raise ValueError("Model path must be set")

        validate_video_decode(video_decode, resize)
        self.video_decode = video_decode

        if device_map is not None and int(os.environ.get("LOCAL_WORLD_SIZE", 1)) != 1:
            raise ValueError(
                "Sharded HF inference requires NPROC_PER_NODE=1 so one process can use "
                "all GPUs through device_map"
            )

        consolidated_path = os.path.join(model_path, "model", "consolidated")
        if os.path.exists(consolidated_path):
            model_path = consolidated_path

        if adapter_path and "consolidated" in model_path:
            raise ValueError(f"LoRA should used based model, not: {model_path}")

        if adapter_path:
            adapter_model_path = os.path.join(adapter_path, "model")
            if os.path.exists(adapter_model_path):
                adapter_path = adapter_model_path

        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        global_rank = int(os.environ.get("RANK", "0"))
        torch.cuda.set_device(local_rank)
        self.device = torch.device(f"cuda:{local_rank}")

        local_files_only = env_bool("LOCAL_FILES_ONLY", False)

        time.sleep(local_rank * 5)

        env_backup = {}
        for var in DIST_ENV_VARS:
            if var in os.environ:
                env_backup[var] = os.environ.pop(var)
        try:
            # Transformers incorrectly stages only direct imports for local
            # `trust_remote_code` models, omitting transitive files such as
            # configuration_radio.py from HF_MODULES_CACHE. Use hf_model_path
            # for model code while loading the converted config and weights
            # from model_path.
            base_config = AutoConfig.from_pretrained(
                hf_model_path,
                trust_remote_code=True,
                local_files_only=local_files_only,
            )

            config = type(base_config).from_pretrained(
                model_path,
                trust_remote_code=True,
                local_files_only=local_files_only,
            )

            config.auto_map["AutoModel"] = (
                f"{hf_model_path}--{base_config.auto_map['AutoModel']}"
            )

            if video_pruning_rate is not None:
                config.video_pruning_rate = float(video_pruning_rate)

            model_loader = checkpoint_model_loader(config, model_path, local_files_only)
            self.model = model_loader.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
                device_map=device_map,
                config=config,
                low_cpu_mem_usage=True,
                local_files_only=local_files_only,
            )

            self.processor = AutoProcessor.from_pretrained(
                model_path,
                trust_remote_code=True,
                local_files_only=local_files_only,
            )

            # LoRA loads the processor from the base model, which carries the
            # stock video resolution. Take the resolution the adapter was
            # actually trained at instead.
            if adapter_path:
                adapter_processor_config = os.path.join(
                    adapter_path, "processor_config.json"
                )
                if os.path.exists(adapter_processor_config):
                    with open(adapter_processor_config) as f:
                        trained_num_patches = json.load(f).get(
                            "image_processor", {}
                        ).get("video_target_num_patches")
                    if trained_num_patches:
                        self.processor.image_processor.video_target_num_patches = (
                            trained_num_patches
                        )

            self.tokenizer = self.processor.tokenizer

            # necessary else device side assert errors
            if hasattr(self.model, "vision_model") and hasattr(
                self.model.vision_model, "radio_model"
            ):
                self.model.vision_model.radio_model.summary_idxs = None

            if device_map is None:
                self.model.to(self.device)
            else:
                self.device = next(self.model.parameters()).device

            if adapter_path:
                cfg = json.loads(
                    (Path(adapter_path) / "adapter_config.json").read_text()
                )
                scale = cfg["lora_alpha"] / cfg["r"]
                pairs = {}
                with safe_open(
                    str(Path(adapter_path) / "adapter_model.safetensors"),
                    framework="pt",
                ) as f:
                    for k in f.keys():
                        match = re.match(
                            r"^base_model\.model\.(.+)\.lora_(A|B)\.weight$", k
                        )
                        if match:
                            pairs.setdefault(match.group(1), {})[
                                match.group(2)
                            ] = f.get_tensor(k)

                named_params = dict(self.model.named_parameters())
                named_modules = dict(self.model.named_modules())
                merged = 0
                with torch.no_grad():
                    for wrapper_fqn, ab in pairs.items():
                        if "A" not in ab or "B" not in ab:
                            continue
                        with lora_merge_weight(named_modules, wrapper_fqn) as param:
                            if param is None:
                                continue
                            lora_a = ab["A"].to(
                                device=param.device, dtype=torch.float32
                            )
                            lora_b = ab["B"].to(
                                device=param.device, dtype=torch.float32
                            )
                            delta = ((lora_b @ lora_a) * scale).to(
                                dtype=param.dtype, device=param.device
                            )
                            param.add_(delta)
                        merged += 1

                if merged == 0:
                    sample_param = next(iter(named_params))
                    sample_lora = next(iter(pairs))
                    raise RuntimeError(
                        f"LoRA merge applied 0/{len(pairs)} modules from {adapter_path}; "
                        f"example adapter fqn={sample_lora!r}, "
                        f"example model param={sample_param!r}, "
                        f"tried={lora_merge_param_names(sample_lora)!r}"
                    )
                if global_rank == 0:
                    print(
                        f"[lora] merged {merged}/{len(pairs)} modules from {adapter_path}",
                        flush=True,
                    )

            self.model.eval()
        finally:
            for var, value in env_backup.items():
                os.environ[var] = value

        self.reasoning = reasoning
        self.include_audio = include_audio
        self.include_video_metadata = include_video_metadata

        video_tok = self.processor.video_token
        if self.include_audio:
            audio_tok = self.processor.audio_token
            if single_line:
                self.media_tok = f"{video_tok}{audio_tok}"
            else:
                self.media_tok = f"{video_tok}\n{audio_tok}\n"
        else:
            self.media_tok = video_tok

        self.resize = resize

    def _prepare_input(
        self,
        question,
        video_path,
        video_fps,
        max_video_frames,
        audio_sampling_rate=16000,
    ):
        with local_video_path(video_path) as local_video:
            use_nvdec = self.video_decode == "nvdec" and local_video is not None
            frames, video_metadata = load_hf_frames(
                local_video or video_path, video_fps, max_video_frames,
                use_nvdec=use_nvdec, resize=self.resize,
            )

            use_audio = (
                self.include_audio
                and local_video is not None
                and video_has_audio_stream(local_video)
            )
            media_tok = (
                self.media_tok if use_audio else self.processor.video_token
            )
            messages = [
                {"role": "user", "content": f"{media_tok}{question}"},
            ]

            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.reasoning,
            )

            processor_kwargs = {
                "text": [prompt],
                "videos": frames,
                "return_tensors": "pt",
                "do_sample_frames": False,
            }

            if self.include_video_metadata:
                processor_kwargs["videos_kwargs"] = {
                    "video_metadata": video_metadata
                }

            if use_audio:
                processor_kwargs["audio"] = [local_video]
                processor_kwargs["audio_kwargs"] = {
                    "sampling_rate": audio_sampling_rate
                }

            with nvdec_processor(self.processor, use_nvdec):
                inputs = self.processor(**processor_kwargs)

        return inputs, messages

    def _generate(
        self,
        inputs,
        max_new_tokens,
        repetition_penalty=None,
        no_repeat_ngram_size=None,
    ):
        for key in PROCESSOR_METADATA_KEYS:
            inputs.pop(key, None)
        inputs = {
            key: value.to(self.device)
            if isinstance(value, torch.Tensor)
            else value
            for key, value in inputs.items()
        }

        generate_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "return_dict_in_generate": False,
            "output_hidden_states": False,
        }
        if repetition_penalty is not None:
            generate_kwargs["repetition_penalty"] = repetition_penalty
        if no_repeat_ngram_size is not None:
            generate_kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                **generate_kwargs,
            )

        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
        ]

        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        return [text.strip() for text in output_text]

    def predict(
        self,
        question,
        video_path,
        video_fps,
        max_video_frames,
        max_new_tokens,
        audio_sampling_rate=16000,
        repetition_penalty=None,
        no_repeat_ngram_size=None,
        **kwargs,
    ):
        inputs, messages = self._prepare_input(
            question,
            video_path,
            video_fps,
            max_video_frames,
            audio_sampling_rate,
        )
        output_text = self._generate(
            inputs,
            max_new_tokens,
            repetition_penalty,
            no_repeat_ngram_size,
        )
        return output_text[0], messages

    def predict_batch(
        self,
        questions,
        video_paths,
        video_fps,
        max_video_frames,
        max_new_tokens,
        audio_sampling_rate=16000,
        repetition_penalty=None,
        no_repeat_ngram_size=None,
        **kwargs,
    ):
        if len(questions) != len(video_paths):
            raise ValueError("questions and video_paths must have the same length")

        def sequential():
            return [
                self.predict(
                    question,
                    video_path,
                    video_fps,
                    max_video_frames,
                    max_new_tokens,
                    audio_sampling_rate,
                    repetition_penalty,
                    no_repeat_ngram_size,
                )
                for question, video_path in zip(questions, video_paths)
            ]

        if len(questions) <= 1:
            return sequential()

        # Audio batching and EVS pruning need per-sample media boundaries that
        # the upstream HF model does not expose.
        if self.include_audio or float(getattr(self.model, "video_pruning_rate", 0.0)) > 0:
            return sequential()

        prepared = [
            self._prepare_input(
                question,
                video_path,
                video_fps,
                max_video_frames,
                audio_sampling_rate,
            )
            for question, video_path in zip(questions, video_paths)
        ]
        inputs_list = [item[0] for item in prepared]
        messages = [item[1] for item in prepared]
        videos = [inputs.get("pixel_values_videos") for inputs in inputs_list]

        if (
            any(not isinstance(video, torch.Tensor) for video in videos)
            or len({tuple(video.shape[1:]) for video in videos}) != 1
        ):
            return sequential()

        temporal_patch_dim = int(
            getattr(self.processor, "video_temporal_patch_dim", 2)
        )
        model_temporal_patch_dim = int(
            self.model.vision_projector.video_temporal_patch_dim
        )
        if temporal_patch_dim != model_temporal_patch_dim:
            raise ValueError(
                "Processor and model video temporal patch dimensions differ: "
                f"{temporal_patch_dim} != {model_temporal_patch_dim}"
            )

        padded_videos = []
        for inputs, video in zip(inputs_list, videos):
            expected_tokens = (
                (video.shape[0] + temporal_patch_dim - 1)
                // temporal_patch_dim
                * int(inputs["num_tokens"][0])
            )
            actual_tokens = int(
                (inputs["input_ids"] == self.model.img_context_token_id).sum()
            )
            if actual_tokens != expected_tokens:
                raise ValueError(
                    "Video placeholder count does not match video embeddings: "
                    f"{actual_tokens} != {expected_tokens}"
                )

            remainder = video.shape[0] % temporal_patch_dim
            if remainder:
                video = torch.cat(
                    [
                        video,
                        video[-1:].expand(
                            temporal_patch_dim - remainder, -1, -1, -1
                        ),
                    ],
                    dim=0,
                )
            padded_videos.append(video)

        text_features = [
            {
                key: inputs[key][0]
                for key in ("input_ids", "attention_mask", "token_type_ids")
                if key in inputs
            }
            for inputs in inputs_list
        ]
        batch_inputs = self.tokenizer.pad(
            text_features,
            padding=True,
            return_tensors="pt",
        )
        batch_inputs["pixel_values_videos"] = torch.cat(padded_videos, dim=0)

        output_text = self._generate(
            batch_inputs,
            max_new_tokens,
            repetition_penalty,
            no_repeat_ngram_size,
        )
        return list(zip(output_text, messages))
