# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU video preprocessing for the checkpoint's Nemotron Omni image processor."""

from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace

import torch
from transformers.image_processing_base import BatchFeature

from avlm.utils.nvdec import resize_normalize_video


def _preprocess_video(image_processor, original, images, return_tensors=None, **kwargs):
    if not (
        image_processor._is_video_mode and isinstance(images, list) and images
        and isinstance(images[0], torch.Tensor) and images[0].is_cuda
    ):
        return original(images, return_tensors=return_tensors, **kwargs)
    height, width = images[0].shape[:2]
    frame_size = SimpleNamespace(width=width, height=height)
    wp, hp = image_processor._compute_target_patches_video(frame_size)
    size = (hp * image_processor.patch_size, wp * image_processor.patch_size)
    pixels = resize_normalize_video(
        torch.stack(images), size, image_processor.norm_mean, image_processor.norm_std,
    )
    count = len(images)
    tokens = wp * hp // image_processor._downsample_factor**2
    return BatchFeature(
        data={
            "pixel_values": pixels, "num_patches": [1] * count,
            "num_tokens": [tokens] * count, "imgs_sizes": [size] * count,
        },
        tensor_type=return_tensors,
    )


@contextmanager
def nvdec_processor(processor, enabled: bool):
    """Temporarily enable GPU video preprocessing, then restore the processor so it can be saved."""
    if not enabled:
        yield
        return
    image_processor = processor.image_processor
    if not hasattr(image_processor, "_compute_target_patches_video"):
        raise ValueError("NVDEC requires the Nemotron Omni dynamic-resolution processor")
    original = image_processor.preprocess
    had_override = "preprocess" in vars(image_processor)
    image_processor.preprocess = partial(
        _preprocess_video, image_processor, original,
    )
    try:
        yield
    finally:
        if had_override:
            image_processor.preprocess = original
        else:
            del image_processor.preprocess
