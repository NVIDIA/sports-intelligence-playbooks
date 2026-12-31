# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Release CPU/GPU tensor references held by VLM training batches."""

from __future__ import annotations

import gc
from typing import Any

import torch


def release_tensor_tree(obj: Any) -> None:
    """Drop references inside nested batch structures (dict / list / tuple)."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return
    if isinstance(obj, torch.Tensor):
        return
    if isinstance(obj, dict):
        for key in list(obj.keys()):
            val = obj.pop(key, None)
            release_tensor_tree(val)
            del val
        return
    if isinstance(obj, list):
        while obj:
            val = obj.pop()
            release_tensor_tree(val)
            del val
        return
    if isinstance(obj, tuple):
        for val in obj:
            release_tensor_tree(val)


def release_vlm_batch(batch: dict[str, Any] | None) -> None:
    """Clear a collated / packed VLM batch dict so large CPU tensors can be freed."""
    if not batch:
        return
    for key in list(batch.keys()):
        val = batch.pop(key, None)
        release_tensor_tree(val)
        del val


def release_collate_examples(examples: list[dict[str, Any]] | None) -> None:
    """Drop per-sample collate dicts (pad_examples) after ``pad_collate_fn``."""
    if not examples:
        return
    for ex in examples:
        release_vlm_batch(ex)
    examples.clear()


def release_grad_accum_batches(batches: list[dict[str, Any]] | None) -> None:
    """Clear all microbatches from one optimizer step."""
    if not batches:
        return
    for batch in batches:
        release_vlm_batch(batch)
    batches.clear()


def _maybe_malloc_trim() -> None:
    import os

    if os.environ.get("AVLM_MALLOC_TRIM", "1").strip().lower() in ("0", "false", "no", "off"):
        return
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def post_optimizer_cpu_gc() -> None:
    """Run a full Python GC after an optimizer step (all generations)."""
    gc.collect()
    _maybe_malloc_trim()


def _release_decoded_conversation_media(example: dict[str, Any]) -> None:
    """Drop PIL / numpy held under ``conversation`` on collate-side example copies."""
    example.pop("audio", None)
    for message in example.get("conversation", []) or []:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "video" and isinstance(item.get("video"), list):
                item["video"] = None
            elif item.get("type") == "image" and item.get("image") is not None:
                item["image"] = None
            item.pop("metadata", None)
            item.pop("_video_fps", None)
            item.pop("_frame_indices", None)


def release_collate_prepared_examples(examples: list[dict[str, Any]] | None) -> None:
    """Release decoded media on per-batch example copies (not the backing dataset)."""
    if not examples:
        return
    for ex in examples:
        if isinstance(ex, dict):
            _release_decoded_conversation_media(ex)
    examples.clear()


def release_decode_intermediates(*objs: Any) -> None:
    """Drop references to decode / pretokenize temporaries (best-effort)."""
    for obj in objs:
        if obj is None:
            continue
        if isinstance(obj, dict):
            release_vlm_batch(obj)
        elif isinstance(obj, list):
            obj.clear()
        elif isinstance(obj, tuple) and len(obj) == 2:
            frames, _metadata = obj
            if isinstance(frames, list):
                frames.clear()


def maybe_gc_after_pack() -> None:
    """Optional GC after materializing one pack (``GC_AFTER_PACK=1``)."""
    import os

    if os.environ.get("GC_AFTER_PACK", "0") in ("1", "true", "yes"):
        gc.collect()
