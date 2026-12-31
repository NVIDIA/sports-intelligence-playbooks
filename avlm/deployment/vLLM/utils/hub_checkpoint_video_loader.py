# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Training-style RGB video loading for vLLM (video_backend=hub_checkpoint).

Matches training frame selection:
  - int(duration * fps) frame budget (then cap num_frames)
  - np.unique(np.round(np.linspace(...))) indices
  - VideoMetadata-style dict: total_num_frames = len(sampled), do_sample_frames = False
  - Batched Decord RGB decode, without lossy frame serialization.
  - Explicit decode=nvdec uses GPU decoding with the same frame selection.

Decord is imported from the serve interpreter. Only decode=auto permits OpenCV fallback.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import threading
from collections import OrderedDict
from contextlib import ExitStack
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import torch
from packaging.version import Version

from vllm.logger import init_logger
from vllm.multimodal.video import (
    VIDEO_LOADER_REGISTRY,
    VideoBackend,
    VideoSourceMetadata,
    VideoTargetMetadata,
)

from avlm.utils.nvdec import load_nvdec, nvdec_frames, nvdec_reader

logger = init_logger(__name__)
_nvdec_worker = threading.local()
_decoded_frame_lock = threading.Lock()
_decoded_frames: OrderedDict[tuple, tuple] = OrderedDict()
_DECODED_FRAME_CACHE_ENTRIES = 2


def _decoded_frame_cache_enabled() -> bool:
    return os.environ.get("VLLM_ENABLE_MEDIA_CACHE", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _decoded_frame_key(data: bytes, num_frames: int, fps: float, max_duration: float, mode: str) -> tuple:
    return (hashlib.sha256(data).digest(), int(num_frames), float(fps), float(max_duration), mode)


def _decord_available() -> bool:
    try:
        import decord  # noqa: F401

        return True
    except ImportError:
        return False


@VIDEO_LOADER_REGISTRY.register("hub_checkpoint")
class HubCheckpointVideoBackend(VideoBackend):
    """Uniform source-frame sampling and raw RGB decoding."""

    @classmethod
    def compute_frames_index_to_sample(
        cls,
        source: VideoSourceMetadata,
        target: VideoTargetMetadata,
        **kwargs,
    ) -> list[int]:
        total_frames = source.total_frames_num
        total_duration = source.duration
        target_fps = target.fps
        nframe_max = target.num_frames

        if total_frames <= 0:
            raise ValueError("Video contains no frames")
        if target_fps > 0 and source.original_fps > 0:
            required_frames = int(total_duration * target_fps)
            desired_frames = max(1, required_frames)
            if nframe_max > 0 and desired_frames > nframe_max:
                desired_frames = nframe_max
            if desired_frames >= total_frames:
                indices = list(range(total_frames))
            elif desired_frames == 1:
                indices = [0]
            else:
                raw_indices = np.linspace(0, total_frames - 1, desired_frames)
                indices = list(np.unique(np.round(raw_indices).astype(int)))
            return [int(i) for i in indices]

        count = min(total_frames, nframe_max) if nframe_max > 0 else total_frames
        return np.unique(np.round(np.linspace(0, total_frames - 1, count)).astype(int)).tolist()

    @classmethod
    def create_hf_metadata(
        cls,
        source: VideoSourceMetadata,
        valid_frame_indices: list[int],
        video_backend: str,
    ) -> dict[str, Any]:
        sampled = len(valid_frame_indices)
        return {
            "total_num_frames": sampled,
            "fps": source.original_fps,
            "duration": source.duration,
            "video_backend": video_backend,
            "frames_indices": [int(i) for i in valid_frame_indices],
            "do_sample_frames": False,
        }

    @classmethod
    def _load_bytes_decord(
        cls,
        data: bytes,
        num_frames: int,
        fps: float,
        max_duration: int,
        **kwargs,
    ) -> tuple[npt.NDArray, dict[str, Any]]:
        import decord

        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
                tmp.write(data)
                tmp_path = tmp.name

            vr = decord.VideoReader(tmp_path)
            total, source_fps = len(vr), float(vr.get_avg_fps())
            source = VideoSourceMetadata(
                total_frames_num=total, original_fps=source_fps,
                duration=total / source_fps if source_fps > 0 else 0.0,
            )
            target = VideoTargetMetadata(
                num_frames=num_frames, fps=fps, max_duration=max_duration
            )
            frame_idx = cls.compute_frames_index_to_sample(
                source=source, target=target, **kwargs
            )
            if not frame_idx:
                raise ValueError("decord produced no frames")
            frames = vr.get_batch(frame_idx).asnumpy()
            valid = [int(i) for i in frame_idx]
            return frames, cls.create_hf_metadata(
                source=source,
                video_backend="decord",
                valid_frame_indices=valid,
            )
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    @classmethod
    def _load_bytes_nvdec(
        cls, data: bytes, num_frames: int, fps: float, max_duration: int, **kwargs,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        # Each worker reuses its own stream instead of sharing the default stream.
        if not hasattr(_nvdec_worker, "stream"):
            _nvdec_worker.stream = torch.cuda.Stream(device=0)
        with torch.cuda.stream(_nvdec_worker.stream), ExitStack() as files:
            source_data: str | bytes = data
            if Version(load_nvdec().__version__) < Version("2.2.1"):
                # Older codecs need a file that stays open until decoding finishes.
                video_file = files.enter_context(tempfile.NamedTemporaryFile(suffix=".mp4"))
                video_file.write(data)
                video_file.flush()
                source_data = video_file.name
            reader = nvdec_reader(source_data)
            try:
                info = reader.get_stream_metadata()
                total, source_fps = len(reader), float(info.average_fps)
                source = VideoSourceMetadata(
                    total_frames_num=total, original_fps=source_fps,
                    duration=total / source_fps if source_fps > 0 else 0.0,
                )
                target = VideoTargetMetadata(
                    num_frames=num_frames, fps=fps, max_duration=max_duration,
                )
                indices = cls.compute_frames_index_to_sample(source, target, **kwargs)
                frames = nvdec_frames(reader, indices)
            finally:
                # SimpleDecoder releases native resources when its reference is dropped.
                del reader
            return frames, cls.create_hf_metadata(source, indices, "nvdec")

    @classmethod
    def load_bytes(
        cls,
        data: bytes,
        num_frames: int = -1,
        fps: float = -1,
        max_duration: int = 300,
        frame_recovery: bool = False,
        *,
        backend: Literal["opencv", "pyav"] = "opencv",
        decode: str | None = None,
        **kwargs,
    ) -> tuple[npt.NDArray | torch.Tensor, dict[str, Any]]:
        """Select nvdec explicitly, or retain the existing CPU decoder behavior.

        When ``enable_media_cache`` is on, a repeated clip with the same sampling
        settings returns the frames from the previous decode and does not start
        NVDEC or a CPU decoder.
        """
        mode = (decode or os.environ.get("VLLM_VIDEO_DECODE", "auto")).lower()
        cache_key = None
        if _decoded_frame_cache_enabled():
            cache_key = _decoded_frame_key(data, num_frames, fps, max_duration, mode)
            with _decoded_frame_lock:
                cached = _decoded_frames.get(cache_key)
                if cached is not None:
                    _decoded_frames.move_to_end(cache_key)
            if cached is not None:
                logger.info("hub_checkpoint: reused decoded frames (%s)", mode)
                (stored_frames, stored_metadata), cuda = cached
                if cuda:
                    frames = stored_frames.to(device="cuda")
                elif isinstance(stored_frames, torch.Tensor):
                    frames = stored_frames.clone()
                else:
                    frames = np.array(stored_frames, copy=True)
                metadata = dict(stored_metadata) if isinstance(stored_metadata, dict) else stored_metadata
                return frames, metadata
        frames, metadata = cls._load_bytes_uncached(
            data,
            num_frames=num_frames,
            fps=fps,
            max_duration=max_duration,
            frame_recovery=frame_recovery,
            backend=backend,
            decode=decode,
            **kwargs,
        )
        if cache_key is not None:
            cuda = isinstance(frames, torch.Tensor) and frames.is_cuda
            stored_frames = (
                frames.detach().to(device="cpu").contiguous()
                if isinstance(frames, torch.Tensor)
                else np.array(frames, copy=True)
            )
            stored_metadata = dict(metadata) if isinstance(metadata, dict) else metadata
            with _decoded_frame_lock:
                _decoded_frames[cache_key] = ((stored_frames, stored_metadata), cuda)
                _decoded_frames.move_to_end(cache_key)
                while len(_decoded_frames) > _DECODED_FRAME_CACHE_ENTRIES:
                    _decoded_frames.popitem(last=False)
        return frames, metadata

    @classmethod
    def _load_bytes_uncached(
        cls,
        data: bytes,
        num_frames: int = -1,
        fps: float = -1,
        max_duration: int = 300,
        frame_recovery: bool = False,
        *,
        backend: Literal["opencv", "pyav"] = "opencv",
        decode: str | None = None,
        **kwargs,
    ) -> tuple[npt.NDArray | torch.Tensor, dict[str, Any]]:
        mode = (decode or os.environ.get("VLLM_VIDEO_DECODE", "auto")).lower()
        if mode == "nvdec":
            return cls._load_bytes_nvdec(data, num_frames, fps, max_duration, **kwargs)
        if mode == "decord":
            return cls._load_bytes_decord(data, num_frames, fps, max_duration, **kwargs)
        if mode not in {"opencv", "auto"}:
            raise ValueError(f"Unknown video decode backend: {mode}")
        if mode == "auto" and _decord_available():
            try:
                return cls._load_bytes_decord(
                    data,
                    num_frames=num_frames,
                    fps=fps,
                    max_duration=max_duration,
                    **kwargs,
                )
            except Exception as exc:
                logger.warning(
                    "hub_checkpoint: decord load failed (%s); falling back to opencv",
                    exc,
                )

        frames, metadata = super().load_bytes(
            data,
            num_frames=num_frames,
            fps=fps,
            max_duration=max_duration,
            frame_recovery=frame_recovery,
            backend=backend,
            **kwargs,
        )
        if isinstance(metadata, dict):
            metadata = dict(metadata)
            metadata["video_backend"] = f"opencv{cls._sampling_suffix}"
        return frames, metadata
