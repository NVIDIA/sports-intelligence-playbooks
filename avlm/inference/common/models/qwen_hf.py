# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.5 (and future Qwen VL) AutoModel HF inference."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
from transformers.feature_extraction_utils import BatchFeature

from avlm.inference.common.models import InferenceModel
from avlm.inference.common.models.hf_vlm_common import (
    DIST_ENV_VARS,
    PROCESSOR_METADATA_KEYS,
    env_bool,
    lora_merge_param_names,
    resolve_lora_weight,
    training_video_messages,
)
from avlm.inference.common.utils.video_io import (
    load_hf_frames,
    local_video_path,
    validate_video_decode,
)


class QwenHF(InferenceModel):
    def __init__(
        self,
        model_path,
        hf_model_path,
        adapter_path=None,
        resize=False,
        device_map=None,
        reasoning=False,
        cap_pixels_per_frame=None,
        video_decode="decord",
        **kwargs,
    ):
        del kwargs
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
            raise ValueError(f"LoRA should use base model, not: {model_path}")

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
            load_kw = {"trust_remote_code": True, "local_files_only": local_files_only}
            base_config = AutoConfig.from_pretrained(hf_model_path, **load_kw)
            config = type(base_config).from_pretrained(model_path, **load_kw)

            self.model = AutoModelForImageTextToText.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                device_map=device_map,
                config=config,
                low_cpu_mem_usage=True,
                **load_kw,
            )
            self.processor = AutoProcessor.from_pretrained(model_path, **load_kw)
            self.tokenizer = self.processor.tokenizer
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            # Decoder-only batched generate requires left-padded prompts.
            self.tokenizer.padding_side = "left"

            if device_map is None:
                self.model.to(self.device)
            else:
                self.device = next(self.model.parameters()).device

            if adapter_path:
                self._merge_lora(adapter_path, global_rank)

            self.model.eval()
        finally:
            for var, value in env_backup.items():
                os.environ[var] = value

        self.resize = resize
        self.reasoning = bool(reasoning)
        self.cap_pixels_per_frame = cap_pixels_per_frame

    def _merge_lora(self, adapter_path, global_rank: int) -> None:
        cfg = json.loads((Path(adapter_path) / "adapter_config.json").read_text())
        scale = cfg["lora_alpha"] / cfg["r"]
        pairs: dict[str, dict[str, torch.Tensor]] = {}
        with safe_open(
            str(Path(adapter_path) / "adapter_model.safetensors"),
            framework="pt",
        ) as f:
            for k in f.keys():
                match = re.match(r"^base_model\.model\.(.+)\.lora_(A|B)\.weight$", k)
                if match:
                    pairs.setdefault(match.group(1), {})[match.group(2)] = f.get_tensor(k)

        named_params = dict(self.model.named_parameters())
        named_modules = dict(self.model.named_modules())
        merged = 0
        with torch.no_grad():
            for wrapper_fqn, ab in pairs.items():
                if "A" not in ab or "B" not in ab:
                    continue
                param = resolve_lora_weight(named_params, named_modules, wrapper_fqn)
                if param is None:
                    continue
                lora_a = ab["A"].to(device=param.device, dtype=torch.float32)
                lora_b = ab["B"].to(device=param.device, dtype=torch.float32)
                delta = ((lora_b @ lora_a) * scale).to(dtype=param.dtype, device=param.device)
                param.add_(delta)
                merged += 1

        if merged == 0:
            sample_lora = next(iter(pairs))
            raise RuntimeError(
                f"LoRA merge applied 0/{len(pairs)} modules from {adapter_path}; "
                f"example adapter fqn={sample_lora!r}, "
                f"tried={lora_merge_param_names(sample_lora)!r}"
            )
        if global_rank == 0:
            print(f"[lora] merged {merged}/{len(pairs)} modules from {adapter_path}", flush=True)

    def _prepare_frames_and_prompt(self, question, video_path, video_fps, max_video_frames):
        with local_video_path(video_path) as local_video:
            use_nvdec = self.video_decode == "nvdec" and local_video is not None
            frames, video_metadata = load_hf_frames(
                local_video or video_path, video_fps, max_video_frames,
                use_nvdec=use_nvdec, resize=self.resize,
                as_images=True,  # Qwen's processor handles resizing and normalization.
            )

            video_ref = local_video if local_video is not None else video_path
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": video_ref},
                        {"type": "text", "text": question},
                    ],
                }
            ]
            prompt = self.tokenizer.apply_chat_template(
                training_video_messages(messages, self.processor.video_token),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.reasoning,
            )
        return frames, video_metadata, messages, prompt

    def _processor_encode(self, prompts, videos_per_sample, video_metadatas):
        batch = isinstance(prompts, list)
        texts = prompts if batch else [prompts]
        videos = videos_per_sample if batch else [videos_per_sample]
        processor_kwargs = {
            "text": texts,
            "videos": videos,
            "return_tensors": "pt",
            "padding": batch,
        }
        videos_kwargs = {"do_sample_frames": False}
        if self.cap_pixels_per_frame is not None:
            processor_kwargs["cap_pixels_per_frame"] = bool(self.cap_pixels_per_frame)
        if batch:
            meta_list = list(video_metadatas or [])
            if any(m is not None for m in meta_list):
                videos_kwargs["video_metadata"] = meta_list
        elif video_metadatas is not None:
            videos_kwargs["video_metadata"] = video_metadatas
        processor_kwargs["videos_kwargs"] = videos_kwargs
        outputs = self.processor(**processor_kwargs)
        return self._ensure_processor_tensors(outputs)

    def _ensure_processor_tensors(self, outputs):
        if isinstance(outputs, BatchFeature):
            if not isinstance(outputs.get("input_ids"), torch.Tensor):
                outputs = outputs.convert_to_tensors(tensor_type="pt")
        return outputs

    def _tensorize_processor_outputs(self, inputs):
        inputs = self._ensure_processor_tensors(inputs)
        inputs = dict(inputs)

        for key in PROCESSOR_METADATA_KEYS:
            inputs.pop(key, None)

        if isinstance(inputs.get("input_ids"), list):
            text_feats = {"input_ids": inputs["input_ids"]}
            for key in ("attention_mask", "mm_token_type_ids"):
                if isinstance(inputs.get(key), list):
                    text_feats[key] = inputs[key]
            padded = self.tokenizer.pad(
                text_feats,
                padding=True,
                return_tensors="pt",
            )
            for key, value in padded.items():
                inputs[key] = value

        for key, value in list(inputs.items()):
            if isinstance(value, torch.Tensor):
                continue
            if isinstance(value, list) and value and isinstance(value[0], torch.Tensor):
                if value[0].dim() >= 3:
                    inputs[key] = torch.cat(value, dim=0)
                else:
                    inputs[key] = torch.stack(value, dim=0)
                continue
            inputs.pop(key)

        return {key: value.to(self.device) for key, value in inputs.items()}

    def _prepare_input(self, question, video_path, video_fps, max_video_frames):
        frames, video_metadata, messages, prompt = self._prepare_frames_and_prompt(
            question, video_path, video_fps, max_video_frames
        )
        inputs = self._processor_encode(prompt, frames, video_metadata)
        return inputs, messages

    def _generate(self, inputs, max_new_tokens, repetition_penalty=None, no_repeat_ngram_size=None):
        inputs = self._tensorize_processor_outputs(inputs)
        if inputs["input_ids"].dim() == 1:
            inputs["input_ids"] = inputs["input_ids"].unsqueeze(0)
            for key in ("attention_mask", "mm_token_type_ids"):
                if key in inputs and inputs[key].dim() == 1:
                    inputs[key] = inputs[key].unsqueeze(0)
        if inputs["input_ids"].dim() != 2:
            raise TypeError(
                "Qwen generate requires 2D input_ids; "
                f"got shape {tuple(inputs['input_ids'].shape)}"
            )
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        generate_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "return_dict_in_generate": False,
            "output_hidden_states": False,
        }
        if repetition_penalty is not None:
            generate_kwargs["repetition_penalty"] = repetition_penalty
        if no_repeat_ngram_size is not None:
            generate_kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size

        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, **generate_kwargs)

        prompt_len = inputs["input_ids"].shape[1]
        if generated_ids.dim() == 1:
            new_tokens = generated_ids[prompt_len:]
            generated_ids_trimmed = [new_tokens]
        else:
            generated_ids_trimmed = [
                out_ids[prompt_len:] for out_ids in generated_ids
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
        repetition_penalty=None,
        no_repeat_ngram_size=None,
        **kwargs,
    ):
        del kwargs
        inputs, messages = self._prepare_input(
            question, video_path, video_fps, max_video_frames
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
        repetition_penalty=None,
        no_repeat_ngram_size=None,
        **kwargs,
    ):
        del kwargs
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
                    repetition_penalty,
                    no_repeat_ngram_size,
                )
                for question, video_path in zip(questions, video_paths)
            ]

        if len(questions) <= 1:
            return sequential()

        prepared = [
            self._prepare_frames_and_prompt(
                question, video_path, video_fps, max_video_frames
            )
            for question, video_path in zip(questions, video_paths)
        ]
        prompts = [item[3] for item in prepared]
        videos = [item[0] for item in prepared]
        metadatas = [item[1] for item in prepared]
        messages = [item[2] for item in prepared]

        try:
            inputs = self._processor_encode(prompts, videos, metadatas)
            if os.environ.get("RANK", "0") == "0":
                print(
                    f"[qwen_hf] predict_batch n={len(questions)} (batched encode)",
                    flush=True,
                )
            output_text = self._generate(
                inputs,
                max_new_tokens,
                repetition_penalty,
                no_repeat_ngram_size,
            )
        except Exception as exc:
            if os.environ.get("RANK", "0") == "0":
                print(
                    f"[qwen_hf] predict_batch failed ({exc!r}); "
                    "falling back to sequential",
                    flush=True,
                )
            return sequential()
        if len(output_text) != len(messages):
            return sequential()
        return list(zip(output_text, messages))