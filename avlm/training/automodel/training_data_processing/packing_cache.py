# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Disk cache for neat-packing knapsack bins (train split only).

Supports Qwen HF-VLM and Nemotron Omni / video-sound estimators via ``cache_profile``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import torch

logger = logging.getLogger(__name__)
_CACHE_SYNC_TIMEOUT = timedelta(hours=2)

# Bump the matching profile when estimation logic changes (see ``packing.py`` patches).
CACHE_PROFILES: dict[str, dict[str, str]] = {
    "hf_qwen": {
        "estimator_version": "avlm_hf_qwen_v10",
        "dirname": "qwen35_neat_packing_cache",
    },
    "omni_video_sound": {
        "estimator_version": "avlm_omni_video_sound_v1",
        "dirname": "nemotron_omni_neat_packing_cache",
    },
}


@dataclass(frozen=True)
class DatasetSource:
    jsonl_path: str
    video_metadata_path: str | None
    split: str
    sample_ratio: float


# Track the active train dataset list so ``neat_pack_dataset_vlm`` can locate its JSONL source.
_TRAIN_SOURCE: tuple[list, DatasetSource] | None = None


def _packing_cache_env(primary: str, legacy: str, default: str | None = None) -> str | None:
    for key in (primary, legacy):
        val = os.environ.get(key, "").strip()
        if val:
            return val
    return default


def _enabled() -> bool:
    val = _packing_cache_env("AVLM_PACKING_CACHE", "QWEN_PACKING_CACHE", "1")
    assert val is not None
    return val not in ("0", "false", "False", "no")


def _rebuild() -> bool:
    val = _packing_cache_env("AVLM_PACKING_CACHE_REBUILD", "QWEN_PACKING_CACHE_REBUILD", "") or ""
    return val in ("1", "true", "True", "yes")


def _dist_active() -> bool:
    try:
        import torch.distributed as dist

        return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    except Exception:
        return False


def _rank0() -> bool:
    if _dist_active():
        import torch.distributed as dist

        return dist.get_rank() == 0
    return int(os.environ.get("RANK", "0")) == 0


def _gloo_group():
    if not _dist_active():
        return None
    import torch.distributed as dist

    try:
        return dist.new_group(backend="gloo", timeout=_CACHE_SYNC_TIMEOUT)
    except Exception:
        return None


def _barrier(group=None) -> None:
    if not _dist_active():
        return
    import torch.distributed as dist

    try:
        if group is not None:
            dist.monitored_barrier(group=group, timeout=_CACHE_SYNC_TIMEOUT)
        else:
            dist.barrier()
    except Exception as exc:
        logger.warning("AVLM packing cache barrier failed: %s", exc)


def register_raw_dataset(
    examples: list,
    *,
    jsonl_path: str,
    video_metadata_path: str | None,
    split: str,
    sample_ratio: float,
) -> None:
    global _TRAIN_SOURCE
    if split != "train":
        return
    source = DatasetSource(
        jsonl_path=os.path.abspath(jsonl_path),
        video_metadata_path=os.path.abspath(video_metadata_path) if video_metadata_path else None,
        split=split,
        sample_ratio=float(sample_ratio),
    )
    _TRAIN_SOURCE = (examples, source)


def _lookup_source(ds_raw: Any) -> DatasetSource | None:
    if _TRAIN_SOURCE is None or ds_raw is None:
        return None
    registered, source = _TRAIN_SOURCE
    if registered is ds_raw:
        return source
    # Same train list, different object (e.g. re-instantiation): match on length only.
    if isinstance(registered, list) and isinstance(ds_raw, list) and len(registered) == len(ds_raw):
        return source
    return None


def _file_stat(path: str | None) -> dict[str, Any] | None:
    if not path:
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    # String, not a JSON number: ns timestamps exceed float64 precision.
    return {"path": path, "size": st.st_size, "mtime_ns": str(st.st_mtime_ns)}


def _processor_fingerprint(processor: Any) -> dict[str, Any] | None:
    if processor is None:
        return None
    model_id = None
    tok = getattr(processor, "tokenizer", None)
    for obj in (tok, processor):
        if obj is None:
            continue
        for attr in ("name_or_path", "pretrained_model_name_or_path"):
            val = getattr(obj, attr, None)
            if val:
                model_id = str(val)
                break
        if model_id:
            break

    video_cfg = None
    try:
        from nemo_automodel.components.datasets.vlm.samplers import LengthGroupedSampler

        video_cfg = LengthGroupedSampler._extract_video_config(processor)
    except Exception:
        vp = getattr(processor, "video_processor", None)
        if vp is not None:
            video_cfg = {
                k: getattr(vp, k, None)
                for k in ("patch_size", "merge_size", "temporal_patch_size", "min_pixels", "max_pixels", "min_frames", "max_frames")
            }
    return {"model_id": model_id, "video_cfg": video_cfg}


def _cache_dir(source: DatasetSource, dirname: str, manifest: dict[str, Any]) -> str:
    override = _packing_cache_env("AVLM_PACKING_CACHE_DIR", "QWEN_PACKING_CACHE_DIR", "") or ""
    if override:
        return os.path.abspath(override)
    processor = manifest.get("processor") or {}
    model_id = str(processor.get("model_id") or "unknown").rsplit("/", 1)[-1]
    model_slug = "".join(ch.lower() if ch.isalnum() else "-" for ch in model_id).strip("-") or "unknown"
    cache_key = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()[:12]
    suffix = f"_pack{manifest['pack_size']}_{cache_key}"
    slug_byte_limit = 255 - len(suffix.encode("utf-8"))
    model_slug = model_slug.encode("utf-8")[:slug_byte_limit].decode("utf-8", errors="ignore").rstrip("-") or "unknown"
    variant = f"{model_slug}{suffix}"
    return os.path.join(os.path.dirname(source.jsonl_path), dirname, variant)


def _build_manifest(
    source: DatasetSource,
    ds_raw: list,
    *,
    estimator_version: str,
    cache_profile: str,
    pack_size: int,
    packing_ratio: float,
    drop_long_samples: bool,
    balance_media_tokens: bool,
    max_video_frames: int | None,
    video_sample_fps: float | None,
    tokens_per_video_frame: int | None,
    processor: Any,
    max_packs: int | None,
    text_estimate: str | None = None,
    length_headroom: float | None = None,
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "cache_profile": cache_profile,
        "estimator_version": estimator_version,
        "processor": _processor_fingerprint(processor),
        "jsonl": _file_stat(source.jsonl_path),
        "video_metadata": _file_stat(source.video_metadata_path),
        "sample_ratio": source.sample_ratio,
        "pack_size": int(pack_size),
        "packing_ratio": float(packing_ratio),
        "drop_long_samples": bool(drop_long_samples),
        "balance_media_tokens": bool(balance_media_tokens),
        "max_packs": max_packs,
        "max_video_frames": max_video_frames,
        "video_sample_fps": video_sample_fps,
        "tokens_per_video_frame": tokens_per_video_frame,
        "num_examples": len(ds_raw),
    }
    if text_estimate is not None:
        manifest["text_estimate"] = text_estimate
    if length_headroom is not None:
        manifest["length_headroom"] = float(length_headroom)
    return manifest


def _read_bins_if_fresh(cache_dir: str, expected: dict[str, Any], num_examples: int) -> list[list[int]] | None:
    manifest_path = os.path.join(cache_dir, "manifest.json")
    bins_path = os.path.join(cache_dir, "pack_bins.pt")
    if not os.path.isfile(manifest_path) or not os.path.isfile(bins_path):
        return None
    try:
        with open(manifest_path, encoding="utf-8") as fh:
            saved = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("AVLM packing cache: unreadable manifest: %s", exc)
        return None
    for key, val in expected.items():
        if saved.get(key) != val:
            if _rank0():
                logger.info("AVLM packing cache stale (%s); rebuilding.", key)
            return None

    try:
        payload = torch.load(bins_path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(bins_path, map_location="cpu")
    except Exception as exc:
        logger.warning("AVLM packing cache: could not load bins: %s", exc)
        return None
    bins = payload.get("bins") if isinstance(payload, dict) else None
    if not isinstance(bins, list) or not bins:
        return None
    if any(
        not isinstance(pack, list) or any(not isinstance(i, int) or i < 0 or i >= num_examples for i in pack)
        for pack in bins
    ):
        logger.warning("AVLM packing cache: bins out of range for %d examples; rebuilding.", num_examples)
        return None

    if _rank0():
        logger.info(
            "AVLM packing cache hit: %s (%d packs, built %s).",
            cache_dir,
            len(bins),
            saved.get("built_at", "?"),
        )
    return [[int(i) for i in pack] for pack in bins]


def _write_bins(cache_dir: str, manifest: dict[str, Any], bins: list[list[int]]) -> None:
    manifest = dict(manifest)
    manifest["built_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest["num_packs"] = len(bins)
    os.makedirs(cache_dir, exist_ok=True)
    manifest_path = os.path.join(cache_dir, "manifest.json")
    bins_path = os.path.join(cache_dir, "pack_bins.pt")
    tmp_m = f"{manifest_path}.{os.getpid()}.tmp"
    tmp_b = f"{bins_path}.{os.getpid()}.tmp"
    with open(tmp_m, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")
    torch.save({"bins": bins}, tmp_b)
    # Write bins before manifest so readers that check manifest last see complete bins.
    os.replace(tmp_b, bins_path)
    os.replace(tmp_m, manifest_path)
    logger.info("AVLM packing cache saved: %s (%d packs).", cache_dir, len(bins))


def get_or_build_packed_dataset(
    build_fn,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    wrapper_cls,
    max_video_frames: int | None,
    video_sample_fps: float | None,
    cache_profile: str = "hf_qwen",
    tokens_per_video_frame: int | None = None,
):
    """Return a ``PackedDatasetWrapper`` from disk cache, or build once on rank 0 and share."""
    profile = CACHE_PROFILES.get(cache_profile)
    if profile is None:
        raise ValueError(f"Unknown packing cache profile: {cache_profile!r}")
    ds_raw = kwargs.get("ds_raw")
    source = _lookup_source(ds_raw) if ds_raw is not None else None
    # NeMo ``PackedSequenceConfig.build`` calls ``neat_pack_dataset_vlm`` with kwargs only (empty *args).
    inner = args[0] if args else kwargs.get("dataset")
    if not _enabled():
        return build_fn(*args, **kwargs)
    if source is None or source.split != "train" or inner is None:
        if _rank0() and source is None and ds_raw is not None:
            logger.warning(
                "AVLM packing cache skipped: could not match ds_raw to registered train set "
                "(len(ds_raw)=%s).",
                len(ds_raw) if hasattr(ds_raw, "__len__") else "?",
            )
        return build_fn(*args, **kwargs)
    pack_size = int(args[1] if len(args) > 1 else kwargs["pack_size"])
    padding_idx = int(args[2] if len(args) > 2 else kwargs.get("padding_idx", 0))
    drop_long_samples = bool(args[3] if len(args) > 3 else kwargs.get("drop_long_samples", False))
    max_packs = args[4] if len(args) > 4 else kwargs.get("max_packs")
    get_rope_index = args[5] if len(args) > 5 else kwargs.get("get_rope_index")
    text_estimate = None
    length_headroom = None
    if cache_profile == "hf_qwen":
        from avlm.training.automodel.training_data_processing.packing import (
            hf_vlm_pack_length_headroom,
            hf_vlm_pack_text_estimate_mode,
        )

        text_estimate = hf_vlm_pack_text_estimate_mode()
        length_headroom = hf_vlm_pack_length_headroom()
    expected = _build_manifest(
        source,
        ds_raw,
        estimator_version=profile["estimator_version"],
        cache_profile=cache_profile,
        pack_size=pack_size,
        packing_ratio=float(kwargs.get("packing_ratio", 1.0)),
        drop_long_samples=drop_long_samples,
        balance_media_tokens=bool(kwargs.get("balance_media_tokens", True)),
        max_video_frames=max_video_frames,
        video_sample_fps=video_sample_fps,
        tokens_per_video_frame=tokens_per_video_frame,
        processor=kwargs.get("processor"),
        max_packs=max_packs,
        text_estimate=text_estimate,
        length_headroom=length_headroom,
    )
    if cache_profile == "hf_qwen":
        from avlm.training.automodel.training_data_processing.hf_vlm_collate import (
            _qwen_frame_pixel_cap_enabled,
        )

        expected["cap_pixels_per_frame"] = _qwen_frame_pixel_cap_enabled(kwargs.get("processor"))
    cache_dir = _cache_dir(source, profile["dirname"], expected)

    def _wrap(bins: list[list[int]]):
        return wrapper_cls(
            inner_dataset=inner,
            bins=bins,
            pack_size=pack_size,
            padding_idx=padding_idx,
            get_rope_index=get_rope_index,
        )

    if not _rebuild():
        bins = _read_bins_if_fresh(cache_dir, expected, len(ds_raw))
        if bins is not None:
            return _wrap(bins)

    if not _dist_active():
        result = build_fn(*args, **kwargs)
        if hasattr(result, "bins"):
            try:
                _write_bins(cache_dir, expected, result.bins)
            except Exception as exc:
                logger.warning("AVLM packing cache write failed: %s", exc)
        return result

    # Distributed miss: create a Gloo group collectively first, then let rank 0 estimate +
    # pack + write while non-0 ranks wait on Gloo (avoids 8x CPU/RAM and NCCL watchdog).
    import torch.distributed as dist

    gloo = _gloo_group()
    try:
        if _rank0():
            try:
                result = build_fn(*args, **kwargs)
                if hasattr(result, "bins"):
                    try:
                        _write_bins(cache_dir, expected, result.bins)
                    except Exception as exc:
                        logger.warning("AVLM packing cache write failed: %s", exc)
            finally:
                _barrier(gloo)
            return result
        _barrier(gloo)
    finally:
        if gloo is not None:
            try:
                dist.destroy_process_group(gloo)
            except Exception:
                pass

    bins = _read_bins_if_fresh(cache_dir, expected, len(ds_raw))
    if bins is not None:
        return _wrap(bins)
    return build_fn(*args, **kwargs)