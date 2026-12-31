# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HF video-VLM data path for Qwen3.5 (decode, processor, unpacked batch collate).

Shared helpers below are used by ``hf_vlm_pretokenize`` (neat packing) and by
``vlm_default_collate_fn`` (``use_sequence_packing: false``).
"""

from __future__ import annotations

import inspect
import logging
import os
import time
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Optional, Sequence

import torch
from nemo_automodel.components.datasets.vlm.collate_fns import (
    _ensure_rgb,
    build_labels_from_template,
    mask_fake_vision_tokens_batch,
    pad_collate_fn,
)

from avlm.training.automodel.training_data_processing.pretokenize import (
    DEFAULT_VIDEO_SAMPLE_FPS,
    SampleTooLongError,
    _conversation_to_processor_inputs,
    _decode_videos_in_example,
    attach_video_metadata_to_examples,
    validate_video_decode,
)
from avlm.utils.batch_memory import release_decode_intermediates

logger = logging.getLogger(__name__)


def _qwen_frame_pixel_cap_mode(processor) -> str:
    """Return ``explicit``, ``default``, or ``unsupported`` for the Qwen frame cap."""
    if not type(processor).__name__.startswith("Qwen"):
        return "unsupported"

    video_processor = getattr(processor, "video_processor", None)
    for method_name in ("preprocess", "_preprocess"):
        method = getattr(video_processor, method_name, None)
        if method is None:
            continue
        try:
            if "cap_pixels_per_frame" in inspect.signature(method).parameters:
                return "explicit"
        except (TypeError, ValueError):
            pass

    # Qwen3-VL accepts this option through ProcessorMixin's typed **kwargs, so
    # it is absent from the concrete video preprocess signature in 5.18.
    # It becomes the default and the compatibility option is removed in 5.22.
    try:
        parts = version("transformers").split("+", 1)[0].split(".")
        major_minor = tuple(int(part) for part in parts[:2])
    except (PackageNotFoundError, ValueError):
        return "unsupported"
    if (5, 18) <= major_minor < (5, 22):
        return "explicit"
    if major_minor >= (5, 22):
        return "default"
    return "unsupported"


def _supports_qwen_frame_pixel_cap(processor) -> bool:
    """Whether the Qwen processor accepts an explicit cap setting."""
    return _qwen_frame_pixel_cap_mode(processor) == "explicit"


def _qwen_frame_pixel_cap_enabled(processor) -> bool:
    """Whether processing effectively caps pixels per frame."""
    mode = _qwen_frame_pixel_cap_mode(processor)
    if mode == "default":
        return True
    env_cap = os.environ.get("AVLM_PACK_CAP_PIXELS_PER_FRAME", "1").strip().lower()
    return mode == "explicit" and env_cap not in ("0", "false", "no")


def register_qwen_processor_for_template_labels(processor) -> None:
    """Ensure ``build_labels_from_template`` uses the fast Qwen im_start marker path."""
    import nemo_automodel.components.datasets.vlm.collate_fns as collate_mod

    name = type(processor).__name__
    if not name.startswith("Qwen"):
        return
    if name in collate_mod._IMSTART_TEMPLATE_PROCESSORS:
        return
    collate_mod._IMSTART_TEMPLATE_PROCESSORS = frozenset(collate_mod._IMSTART_TEMPLATE_PROCESSORS | {name})


def strip_nemotron_fields_from_hf_vlm_examples(examples: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop Nemotron-only keys before generic HF VLM collate or decode."""
    prepared: list[dict[str, Any]] = []
    for example in examples:
        ex = dict(example)
        ex.pop("audio_video_path", None)
        prepared.append(ex)
    return prepared


def prepare_hf_vlm_example(
    example: dict[str, Any],
    processor,
    *,
    max_video_frames: int,
    video_sample_fps: float | None,
    video_decode: str = "decord",
) -> dict[str, Any]:
    """Decode one sample and attach ``VideoMetadata`` (caller may ``deepcopy`` first)."""
    example.pop("audio_video_path", None)
    example = _decode_videos_in_example(
        example,
        max_video_frames,
        video_sample_fps=video_sample_fps,
        processor=processor,
        video_decode=video_decode,
        as_images=True,
    )
    return attach_video_metadata_to_examples([example])[0]  # type: ignore[return-value]


def decode_hf_vlm_examples(
    examples: Sequence[dict[str, Any]],
    processor,
    *,
    max_video_frames: int,
    video_sample_fps: float | None,
    video_decode: str = "decord",
) -> list[dict[str, Any]]:
    """Decode file paths so HF processors skip torchvision/PyAV."""
    validate_video_decode(video_decode)
    loaded: list[dict[str, Any]] = []
    for example in examples:
        ex = _decode_videos_in_example(
            example,
            max_video_frames,
            video_sample_fps=video_sample_fps,
            processor=processor,
            video_decode=video_decode,
            as_images=True,
        )
        loaded.append(ex)
    return attach_video_metadata_to_examples(loaded)  # type: ignore[return-value]


def run_hf_vlm_processor_on_conversation(
    conversation: list[dict[str, Any]],
    processor,
) -> dict[str, Any]:
    """One-sample processor call (text + optional images/videos + ``videos_kwargs`` metadata)."""
    text, images, video, _ = _conversation_to_processor_inputs(conversation, processor, None)
    processor_kwargs: dict[str, Any] = {
        "text": text,
        "return_tensors": "pt",
        "padding": True,
        "truncation": False,
    }
    is_qwen = type(processor).__name__.startswith("Qwen")
    if not is_qwen:
        processor_kwargs["do_sample_frames"] = False
    if images:
        processor_kwargs["images"] = images
    if video is not None:
        frames, metadata = video
        processor_kwargs["videos"] = frames
        videos_kwargs: dict[str, Any] = {}
        if is_qwen:
            # Transformers 5.8 only forwards this through the nested video kwargs.
            videos_kwargs["do_sample_frames"] = False
        if _supports_qwen_frame_pixel_cap(processor):
            # Match the packing estimator and qwen-vl-utils reference behavior.
            # Transformers 5.18 otherwise leaves frames uncapped, so materialized
            # sequences can be much longer than the metadata-only packing plan.
            processor_kwargs["cap_pixels_per_frame"] = _qwen_frame_pixel_cap_enabled(processor)
        if metadata is not None:
            videos_kwargs["video_metadata"] = metadata
        if videos_kwargs:
            processor_kwargs["videos_kwargs"] = videos_kwargs
    try:
        return processor(**processor_kwargs)
    finally:
        release_decode_intermediates(processor_kwargs, images, video)


def _cast_hf_vlm_processor_media_to_bf16(batch: dict[str, Any]) -> None:
    if "pixel_values" in batch:
        pixel_values = batch["pixel_values"]
        if isinstance(pixel_values, torch.Tensor):
            batch["pixel_values"] = pixel_values.to(torch.bfloat16)
        elif isinstance(pixel_values, list):
            batch["pixel_values"] = [
                value.to(torch.bfloat16) if isinstance(value, torch.Tensor) else value for value in pixel_values
            ]
    if "pixel_values_videos" in batch:
        pixel_values_videos = batch["pixel_values_videos"]
        if isinstance(pixel_values_videos, torch.Tensor):
            batch["pixel_values_videos"] = pixel_values_videos.to(torch.bfloat16)
        elif isinstance(pixel_values_videos, list):
            batch["pixel_values_videos"] = [
                value.to(torch.bfloat16) if isinstance(value, torch.Tensor) else value for value in pixel_values_videos
            ]


def _hf_vlm_processor_output_to_pad_example(
    processor_out: dict[str, Any],
    conversation: list[dict[str, Any]],
    processor,
) -> dict[str, Any]:
    """One Qwen processor batch (B=1) -> ``pad_collate_fn`` sample dict."""
    labels = build_labels_from_template(processor_out["input_ids"], [conversation], processor)[0]
    ex: dict[str, Any] = {
        "input_ids": processor_out["input_ids"][0],
        "attention_mask": processor_out["attention_mask"][0],
        "labels": labels,
    }
    seq_len = int(ex["input_ids"].shape[0])
    input_shape = processor_out["input_ids"].shape
    for key, value in processor_out.items():
        if key in ex or value is None:
            continue
        if isinstance(value, torch.Tensor) and value.shape == input_shape:
            ex[key] = value[0]
        elif isinstance(value, torch.Tensor) and value.dim() > 0 and value.shape[0] == 1 and value.shape != input_shape:
            squeezed = value.squeeze(0)
            if squeezed.shape[0] == seq_len:
                ex[key] = squeezed
            else:
                ex[key] = value
        else:
            ex[key] = value
    return ex


def _hf_vlm_collate_decoded(
    examples: Sequence[dict[str, Any]],
    processor,
    max_length: Optional[int] = None,
) -> dict[str, Any]:
    """Collate sampled frames for Qwen3-VL (collapsed template + per-sample processor)."""
    profile = os.environ.get("AVLM_PROFILE_COLLATE", "").strip().lower() in {"1", "true", "yes"}
    t0 = time.perf_counter() if profile else 0.0

    register_qwen_processor_for_template_labels(processor)
    conversations = _ensure_rgb([example["conversation"] for example in examples])

    pad_examples: list[dict[str, Any]] = []
    try:
        for conversation in conversations:
            processor_out = run_hf_vlm_processor_on_conversation(conversation, processor)
            _cast_hf_vlm_processor_media_to_bf16(processor_out)
            pad_examples.append(_hf_vlm_processor_output_to_pad_example(processor_out, conversation, processor))
            processor_out.clear()

        if profile:
            seq_lens = [int(ex["input_ids"].shape[0]) for ex in pad_examples]
            logger.info(
                "AVLM_PROFILE_COLLATE processor+template %.2fs (n=%s, seq_lens=%s)",
                time.perf_counter() - t0,
                len(pad_examples),
                seq_lens,
            )

        batch = pad_collate_fn(pad_examples, processor, max_length=None)

        fake_indices = [i for i, ex in enumerate(examples) if ex.get("_injected_fake")]
        if fake_indices:
            mask_fake_vision_tokens_batch(batch, processor, fake_indices)

        return batch
    finally:
        from avlm.utils.batch_memory import release_collate_examples

        release_collate_examples(pad_examples)


def vlm_default_collate_fn(
    examples: Sequence[dict[str, Any]],
    processor,
    max_length: Optional[int] = None,
    max_video_frames: int = 8,
    video_sample_fps: float | None = DEFAULT_VIDEO_SAMPLE_FPS,
    video_decode: str = "decord",
) -> dict[str, Any]:
    """AVLM collate for generic HF video VLMs (Qwen3.5 today).

    Decodes clips with Decord or NVDEC using recipe ``max_video_frames`` / ``video_sample_fps``,
    then runs the Qwen processor with ``do_sample_frames=False``. NVDEC frames are returned
    as RGB images so the Qwen processor keeps its own resize and patch layout.

    Do **not** use for Nemotron Nano Omni / Super-VL — use ``video_sound_collate_fn``.
    """
    validate_video_decode(video_decode)
    prepared = strip_nemotron_fields_from_hf_vlm_examples(examples)
    try:
        t_decode = time.perf_counter() if os.environ.get("AVLM_PROFILE_COLLATE", "").strip().lower() in {"1", "true", "yes"} else 0.0
        prepared = decode_hf_vlm_examples(
            prepared,
            processor,
            max_video_frames=max_video_frames,
            video_sample_fps=video_sample_fps,
            video_decode=video_decode,
        )
        if t_decode:
            logger.info("AVLM_PROFILE_COLLATE %s_decode %.2fs", video_decode, time.perf_counter() - t_decode)
        batch = _hf_vlm_collate_decoded(prepared, processor, max_length=max_length)
        if max_length is not None:
            seq_len = int(batch["input_ids"].shape[-1])
            if seq_len > max_length:
                raise SampleTooLongError(-1, seq_len, max_length)
        return batch
    finally:
        from avlm.utils.batch_memory import release_collate_prepared_examples

        release_collate_prepared_examples(prepared)