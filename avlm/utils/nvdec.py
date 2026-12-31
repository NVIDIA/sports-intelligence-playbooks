# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NVDEC frames stay on the GPU until resizing and normalization finish."""

from __future__ import annotations

import importlib
from typing import Sequence

import torch
import torch.nn.functional as F
from packaging.version import Version


def load_nvdec():
    """Load the optional codec only when GPU decoding is selected."""
    try:
        codec = importlib.import_module("PyNvVideoCodec")
        if Version(codec.__version__) < Version("2.0.4"):
            raise ImportError("NVDEC requires PyNvVideoCodec 2.0.4 or newer")
        return codec
    except ImportError as exc:
        raise ImportError(
            "video_decode=nvdec requires PyNvVideoCodec>=2.0.4; "
            "install it in the runtime or select video_decode=decord"
        ) from exc


def nvdec_reader(source: str | bytes, *, gpu_id: int = 0):
    """Create an RGB decoder on the selected GPU using PyTorch's current CUDA stream."""
    nvc = load_nvdec()
    return nvc.SimpleDecoder(
        source,
        gpu_id=gpu_id,
        cuda_context=0,
        cuda_stream=int(torch.cuda.current_stream(gpu_id).cuda_stream),
        use_device_memory=True,
        output_color_type=nvc.OutputColorType.RGBP,
    )


def nvdec_frames(decoder, indices: Sequence[int]) -> torch.Tensor:
    """Copy selected frames into a GPU tensor so they remain valid after decoder cleanup."""
    frames = decoder.get_batch_frames_by_index([int(i) for i in indices])
    if len(frames) != len(indices) or not frames:
        raise ValueError("NVDEC did not return all requested video frames")
    tensors = [torch.from_dlpack(frame) for frame in frames]
    if not all(frame.is_cuda for frame in tensors):
        raise ValueError("NVDEC must return CUDA frames for GPU preprocessing")
    result = torch.stack(tensors).permute(0, 2, 3, 1)
    torch.cuda.current_stream(result.device).synchronize()
    return result


def resize_normalize_video(
    frames: torch.Tensor,
    size: tuple[int, int] | None,
    norm_mean,
    norm_std,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Resize and normalize frames in GPU batches of 16, then return CPU tensors."""
    if not frames.is_cuda:
        raise ValueError("GPU video preprocessing requires CUDA frames")
    mean = std = None
    if norm_mean is not None and norm_std is not None:
        mean = torch.as_tensor(norm_mean, device=frames.device).reshape(3, 1, 1)
        std = torch.as_tensor(norm_std, device=frames.device).reshape(3, 1, 1)
    output = []
    for batch in frames.split(16):
        pixels = batch.permute(0, 3, 1, 2).float()
        if size is not None and pixels.shape[-2:] != size:
            pixels = F.interpolate(
                pixels, size=size, mode="bicubic", align_corners=False, antialias=True,
            )
        pixels = pixels / 255.0
        if mean is not None:
            pixels = (pixels - mean) / std
        output.append(pixels.to(dtype=dtype).contiguous().cpu())
    return torch.cat(output)
