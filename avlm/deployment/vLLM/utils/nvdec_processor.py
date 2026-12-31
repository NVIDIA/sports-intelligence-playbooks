# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Use Nemotron's existing video sizing with GPU resize and normalization."""

import torch
from vllm.transformers_utils.processors import nano_nemotron_vl as processor

from avlm.utils.nvdec import resize_normalize_video

_cpu_video_to_pixel_values = processor.video_to_pixel_values


def video_to_pixel_values(
    video,
    *,
    input_size: int,
    video_target_num_patches: int | None = None,
    video_maintain_aspect_ratio: bool = False,
    patch_size: int = 16,
    downsample_ratio: float = 0.5,
    norm_mean=None,
    norm_std=None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Preprocess CUDA frames on GPU; use vLLM's original processor for other inputs."""
    if not isinstance(video, torch.Tensor) or not video.is_cuda:
        return _cpu_video_to_pixel_values(
            video, input_size=input_size,
            video_target_num_patches=video_target_num_patches,
            video_maintain_aspect_ratio=video_maintain_aspect_ratio,
            patch_size=patch_size, downsample_ratio=downsample_ratio,
            norm_mean=norm_mean, norm_std=norm_std, dtype=dtype,
        )
    height, width = video.shape[1:3]
    target_width = target_height = input_size
    if video_target_num_patches is not None:
        target_width, target_height, _ = processor.get_video_target_size_and_feature_size(
            width, height, video_target_num_patches, video_maintain_aspect_ratio,
            patch_size, downsample_ratio,
        )
    return resize_normalize_video(
        video, (target_height, target_width), norm_mean, norm_std, dtype,
    )


def install_nvdec_processor() -> None:
    """Replace vLLM's video preprocessing function with the GPU-aware wrapper."""
    processor.video_to_pixel_values = video_to_pixel_values


def install_nvdec_media_cache_hash() -> None:
    """Let vLLM cache NVDEC frames the same way it caches Decord frames.

    vLLM 0.29 hashes ``MediaWithBytes`` from the original file only when the
    decoded media is a NumPy array. NVDEC returns a CUDA tensor, so the hasher
    pickled that wrapper and the multimodal cache missed on every request.
    """
    import torch
    from vllm.multimodal.hasher import MultiModalHasher
    from vllm.multimodal.media import MediaWithBytes

    original = MultiModalHasher.serialize_item.__func__

    def serialize_item(cls, obj):
        if isinstance(obj, MediaWithBytes) and isinstance(obj.media, torch.Tensor):
            frames = obj.media
            if frames.nbytes < len(obj.original_bytes):
                return cls.iter_item_to_bytes("video", frames)
            return cls.iter_item_to_bytes("video", obj.original_bytes)
        return original(cls, obj)

    MultiModalHasher.serialize_item = classmethod(serialize_item)
