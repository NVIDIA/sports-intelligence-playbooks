# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pretokenize generic HF video VLMs (e.g. Qwen3.5) for neat sequence packing.

Kept separate from ``pretokenize.py`` (Nemotron video-sound / Omni path) so packing
can swap wrappers without branching sound tokens, ffmpeg audio, or ``_preload_media``.
"""

from __future__ import annotations

import copy
import logging
import random
from typing import Any

import torch
from nemo_automodel.components.datasets.vlm.collate_fns import _ensure_rgb, build_labels_from_template
from nemo_automodel.components.datasets.vlm.datasets import PreTokenizedDatasetWrapper
from nemo_automodel.components.datasets.vlm.fake_image import (
    _conversation_has_media,
    inject_fake_image_into_conversation,
    mask_fake_vision_tokens_single,
)

from avlm.training.automodel.training_data_processing.hf_vlm_collate import (
    prepare_hf_vlm_example,
    register_qwen_processor_for_template_labels,
    run_hf_vlm_processor_on_conversation,
)
from avlm.training.automodel.training_data_processing.pretokenize import (
    DEFAULT_VIDEO_SAMPLE_FPS,
    SampleTooLongError,
    _init_pretokenized_parent,
    validate_video_decode,
)
from avlm.utils.batch_memory import release_vlm_batch

logger = logging.getLogger(__name__)


def processor_result_to_pretokenized_sample(
    result: dict[str, Any],
    conversation: list[dict[str, Any]],
    processor,
    *,
    idx: int,
    max_length: int | None,
    truncate: bool,
    injected_fake: bool,
    has_audio: bool,
) -> dict[str, Any]:
    """Map a processor batch (B=1) to a single-sample dict for neat packing."""
    input_ids = result["input_ids"][0]
    seq_len = int(input_ids.shape[0])

    if max_length is not None and seq_len > max_length:
        if not truncate:
            raise SampleTooLongError(idx, seq_len, int(max_length))
        if has_audio:
            raise ValueError(
                "truncate=True is not supported for video-sound samples "
                "(token truncation desynchronizes media tensors)",
            )

    labels = build_labels_from_template(
        result["input_ids"],
        [conversation],
        processor,
    )[0]

    if truncate and max_length is not None and seq_len > max_length:
        ml = int(max_length)
        input_ids = input_ids[:ml]
        labels = labels[:ml]
        result = {
            k: (
                v[:, :ml]
                if isinstance(v, torch.Tensor) and v.dim() == 2 and v.shape[1] == seq_len
                else v[:ml]
                if isinstance(v, torch.Tensor) and v.dim() == 1 and v.shape[0] == seq_len
                else v
            )
            for k, v in result.items()
        }
        seq_len = ml

    output: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": result["attention_mask"][0],
        "labels": labels,
    }

    for key in (
        "pixel_values",
        "pixel_values_videos",
        "image_grid_thw",
        "video_grid_thw",
        "second_per_grid_ts",
        "image_position_ids",
        "mm_token_type_ids",
        "sound_clips",
    ):
        if key in result and result[key] is not None:
            val = result[key]
            if isinstance(val, torch.Tensor) and key in ("image_grid_thw", "video_grid_thw"):
                # Qwen3.5 get_rope_index indexes [num_media, 3]. A single video is [1, 3], not [3].
                if val.dim() == 1:
                    val = val.unsqueeze(0)
                elif val.dim() == 3 and val.shape[0] == 1:
                    val = val.squeeze(0)
            elif isinstance(val, torch.Tensor) and key == "second_per_grid_ts":
                if val.dim() == 0:
                    val = val.unsqueeze(0)
                elif val.dim() == 2 and val.shape[0] == 1:
                    val = val.squeeze(0)
            elif isinstance(val, torch.Tensor) and val.dim() > 0 and val.shape[0] == 1:
                val = val.squeeze(0)
            output[key] = val

    if injected_fake:
        mask_fake_vision_tokens_single(output, processor)

    return output


class HfVlmPreTokenizedDatasetWrapper(PreTokenizedDatasetWrapper):
    """Video-only pretokenize for Qwen-style processors (collate-aligned decode kwargs)."""

    def __init__(
        self,
        dataset,
        processor,
        max_length=None,
        max_retries=10,
        truncate=False,
        post_tokenize_hook=None,
        max_video_frames: int = 8,
        video_sample_fps: float | None = DEFAULT_VIDEO_SAMPLE_FPS,
        video_decode: str = "decord",
        **pretokenize_kwargs: Any,
    ):
        _init_pretokenized_parent(
            self,
            dataset,
            processor,
            max_length=max_length,
            max_retries=max_retries,
            truncate=truncate,
            post_tokenize_hook=post_tokenize_hook,
            **pretokenize_kwargs,
        )
        self.max_video_frames = max_video_frames
        self.video_sample_fps = video_sample_fps
        validate_video_decode(video_decode)
        self.video_decode = video_decode
        self._qwen_labels_registered = False

    def _ensure_qwen_template_labels(self) -> None:
        if self._qwen_labels_registered:
            return
        register_qwen_processor_for_template_labels(self.processor)
        self._qwen_labels_registered = True

    def __getitem__(self, idx):
        validate_video_decode(self.video_decode)
        self._ensure_qwen_template_labels()
        for attempt in range(self.max_retries):
            example = None
            conversation = None
            result = None
            try:
                example = copy.deepcopy(self.dataset[idx])
                example = prepare_hf_vlm_example(
                    example,
                    self.processor,
                    max_video_frames=self.max_video_frames,
                    video_sample_fps=self.video_sample_fps,
                    video_decode=self.video_decode,
                )
                conversation = example["conversation"]

                injected_fake = not _conversation_has_media(conversation)
                if injected_fake:
                    conversation = inject_fake_image_into_conversation(conversation)
                    example["conversation"] = conversation

                conversation = _ensure_rgb([conversation])[0]
                example["conversation"] = conversation
                had_media = _conversation_has_media(conversation)
                result = run_hf_vlm_processor_on_conversation(conversation, self.processor)

                if self.post_tokenize_hook is not None:
                    result = self.post_tokenize_hook(result, self.processor)

                if self.max_length is not None and not self.truncate and had_media:
                    seq_len = int(result["input_ids"].shape[-1])
                    if seq_len > self.max_length:
                        raise SampleTooLongError(idx, seq_len, int(self.max_length))

                return processor_result_to_pretokenized_sample(
                    result,
                    conversation,
                    self.processor,
                    idx=idx,
                    max_length=self.max_length,
                    truncate=self.truncate,
                    injected_fake=injected_fake,
                    has_audio=False,
                )

            except SampleTooLongError:
                raise
            except Exception as exc:
                if self.video_decode == "nvdec":
                    raise
                logger.warning(
                    "Error processing HF VLM sample %d (attempt %d/%d): %s",
                    idx,
                    attempt + 1,
                    self.max_retries,
                    exc,
                )
                idx = random.randint(0, len(self.dataset) - 1)
            finally:
                release_vlm_batch(result)
                example = conversation = result = None

        raise RuntimeError(f"Failed to load a valid HF VLM sample after {self.max_retries} retries")