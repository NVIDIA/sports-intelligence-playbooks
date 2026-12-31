# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Gotten from 
# https://huggingface.co/unsloth/NVIDIA-Nemotron-3-Nano-Omni-30B-A3B-Reasoning/blob/f8f1bb79ab6fd77d3c34046bd93dc16b0c7bb996/video_io.py

import base64
import io
import mimetypes
import os
import tempfile
from contextlib import contextmanager

import numpy as np
import torch
from PIL import Image
from transformers.video_utils import VideoMetadata

from avlm.utils.nvdec import nvdec_frames, nvdec_reader


def encode_pil_to_jpeg_data_url(pil_image):
    buf = io.BytesIO()
    pil_image.save(buf, format="JPEG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def _sample_indices(total_frames, video_fps, fps, nframe, nframe_max):
    """Select the same uniformly spaced source frames for either decoder."""
    if total_frames < 1:
        raise ValueError("Video contains no frames")
    if fps > 0 and video_fps > 0:
        desired = max(1, int(total_frames / max(1e-6, video_fps) * fps))
    else:
        desired = max(1, int(nframe) if nframe and nframe > 0 else 8)
    if nframe_max > 0:
        desired = min(desired, nframe_max)
    if desired >= total_frames:
        return list(range(total_frames))
    return np.unique(np.round(np.linspace(0, total_frames - 1, desired)).astype(int)).tolist()


def sample_video_frames_nvdec(video_path_local, fps=1, nframe=0, nframe_max=-1, *, as_images=False):
    """Return sampled RGB frames as CUDA tensors or PIL images, with source timing."""
    reader = nvdec_reader(video_path_local, gpu_id=torch.cuda.current_device())
    try:
        video_fps = float(reader.get_stream_metadata().average_fps)
        indices = _sample_indices(len(reader), video_fps, fps, nframe, nframe_max)
        pixels = nvdec_frames(reader, indices)
    finally:
        del reader
    if as_images:
        frames = [Image.fromarray(frame) for frame in pixels.cpu().numpy()]
    else:
        frames = list(pixels.unbind())
    return frames, VideoMetadata(
        total_num_frames=len(indices), fps=video_fps, frames_indices=indices,
    )


def sample_video_frames_decord(video_path_local, fps=1, nframe=0, nframe_max=-1):
    """Return training-style RGB PIL frames and their original source timing."""
    # Decord is optional when callers select the GPU decoder.
    import decord

    reader = decord.VideoReader(video_path_local)
    video_fps = reader.get_avg_fps()
    indices = _sample_indices(len(reader), video_fps, fps, nframe, nframe_max)
    images = [Image.fromarray(frame).convert("RGB") for frame in reader.get_batch(indices).asnumpy()]
    metadata = VideoMetadata(
        total_num_frames=len(indices), fps=video_fps, frames_indices=indices,
    )
    return images, metadata


def sample_video_frames_to_data_urls(video_path_local, fps=1, nframe=0, nframe_max=-1,
                                     include_metadata=True):
    """Serialize sampled frames for callers explicitly requesting JPEG data URLs."""
    images, metadata = sample_video_frames_decord(video_path_local, fps, nframe, nframe_max)
    return [encode_pil_to_jpeg_data_url(image) for image in images], metadata if include_metadata else None


@contextmanager
def local_video_path(path_or_url):
    """Yield a filesystem path for local ``.mp4`` files or ``data:video/mp4`` URLs.

    HTTP(S) URLs and other non-video inputs yield ``None``. Temporary files are removed
    when the context exits. Batch JSONL inference only uses local paths under ``video_root``.
    """
    val = str(path_or_url or "")
    low = val.lower()

    if low.startswith("data:"):
        if not low.startswith("data:video/mp4"):
            yield None
            return
        _, _, b64part = val.partition(",")
        if not b64part:
            yield None
            return
        tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        try:
            tmp.write(base64.b64decode(b64part))
            tmp.flush()
            tmp.close()
            yield tmp.name
        finally:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass
        return

    if os.path.exists(val):
        mime, _ = mimetypes.guess_type(val)
        if mime == "video/mp4" or (mime is None and val.lower().endswith(".mp4")):
            yield val
            return

    yield None


def maybe_path_or_url_to_data_urls(path_or_url, fps=1, nframe=0, nframe_max=-1,
                                   include_metadata=True):
    """
    Convert a local path or ``data:`` URL to frame data URLs (images or sampled video).

    HTTP(S) video URLs are not downloaded; the input is returned unchanged with no metadata.
    
    Args:
        path_or_url: Local filesystem path or data URL
        fps: Target frames per second for video sampling (if > 0, uses fps-based sampling)
        nframe: Number of frames to sample from video (used if fps <= 0)
        nframe_max: Maximum number of frames to sample
    
    Returns:
        tuple: (data_urls, metadata)
        - data_urls: List of base64-encoded data URLs
        - metadata: VideoMetadata dataclass with video metadata or None for images
    """
    val = str(path_or_url or "")
    low = val.lower()

    if low.startswith("http://") or low.startswith("https://"):
        raise ValueError(
            "Remote HTTP(S) media URLs are not supported for batch inference. "
            "Use a local .mp4 path (JSONL paths are resolved under video_root)."
        )

    if low.startswith("data:") and not low.startswith("data:video/mp4"):
        return [val], None

    with local_video_path(path_or_url) as local:
        if local is not None:
            return sample_video_frames_to_data_urls(
                local,
                fps=fps,
                nframe=nframe,
                nframe_max=nframe_max,
                include_metadata=include_metadata,
            )

    if os.path.exists(val):
        mime, _ = mimetypes.guess_type(val)
        if mime and mime.startswith("image/"):
            with open(val, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")
            return [f"data:{mime};base64,{b64}"], None
        with open(val, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        return [f"data:image/jpeg;base64,{b64}"], None

    return [val], None


def pil_image_from_base64(b64_str: str) -> Image.Image:
    # Handle data URLs like "data:image/png;base64,...."
    if b64_str.startswith('data:'):
        b64_str = b64_str.split(',', 1)[1]
    img_bytes = base64.b64decode(b64_str)
    return Image.open(io.BytesIO(img_bytes))


def validate_video_decode(video_decode, resize):
    if video_decode not in {"decord", "nvdec"}:
        raise ValueError("video_decode must be decord or nvdec")
    if video_decode == "nvdec" and resize:
        raise ValueError("video_decode=nvdec requires resize: false")


def load_hf_frames(path, video_fps, max_video_frames, *, use_nvdec, resize, as_images=False):
    """Decode video to training-style RGB; preserve image/data-URL and NVDEC inputs."""
    fps = max(0, float(video_fps))
    limit = int(max_video_frames)
    nframe = limit if limit > 0 else 0
    if use_nvdec:
        return sample_video_frames_nvdec(
            path, fps=fps, nframe=nframe, nframe_max=limit, as_images=as_images,
        )

    with local_video_path(path) as local:
        if local is not None:
            frames, metadata = sample_video_frames_decord(
                local, fps=fps, nframe=nframe, nframe_max=limit,
            )
        else:
            urls, metadata = maybe_path_or_url_to_data_urls(path, fps=fps, nframe_max=limit)
            frames = [pil_image_from_base64(url) for url in urls]
    if resize:
        frames = [frame.convert("RGB").resize((512, 512)) for frame in frames]
    return frames, metadata
