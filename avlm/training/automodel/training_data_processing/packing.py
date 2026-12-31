# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runtime patches so video-sound VLM data can use neat packing without editing nemo_automodel.

Imported by ``avlm.training.automodel.training_data_processing.training_recipe`` before training starts.
"""

from __future__ import annotations

import logging
import math
import os
from functools import lru_cache
from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence

from avlm.training.automodel.training_data_processing.video_sound_utils import (
    video_path_from_content_item,
)

logger = logging.getLogger(__name__)

_PATCHED = False
_pack_hf_vlm: bool = False
_pack_video_max_frames: int | None = None
_pack_video_sample_fps: float | None = None
_pack_processor: Any = None

# Per-frame video token budget for the packing length estimator, scaled from the 135 measured at
# the model's default 1024 patches/frame. Rounded up: under-estimating overfills packs and drops
# samples as overlong, while over-estimating only under-fills them.
_REFERENCE_VIDEO_TARGET_NUM_PATCHES = 1024
_DEFAULT_TOKENS_PER_VIDEO_FRAME = 135
# Legacy fallback when mm_inputs_meta lacks height/width (prefer metadata regen instead).
_DEFAULT_HF_VLM_TOKENS_PER_VIDEO_FRAME = 96
_pack_tokens_per_video_frame: int = _DEFAULT_TOKENS_PER_VIDEO_FRAME
_pack_video_temporal_patch_size: int = 2

def _packing_log_warning(msg: str, *args: Any) -> None:
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
            return
    except Exception:
        pass
    logger.warning(msg, *args)


def _recipe_video_cfg(video_cfg: dict) -> dict:
    """Apply recipe ``max_video_frames`` / ``video_sample_fps`` to NeMo smart_resize video_cfg."""
    cfg = dict(video_cfg)
    if _pack_video_max_frames is not None:
        cfg["max_frames"] = int(_pack_video_max_frames)
    if _pack_video_sample_fps is not None:
        cfg["fps"] = float(_pack_video_sample_fps)
    return cfg


def hf_vlm_pack_text_estimate_mode() -> str:
    """``exact`` when a pack processor is available; override with ``AVLM_PACK_EXACT_TEXT_TOKENS``."""
    val = os.environ.get("AVLM_PACK_EXACT_TEXT_TOKENS", "").strip()
    if val in ("0", "false", "False", "no"):
        return "approx"
    if val in ("1", "true", "True", "yes"):
        return "exact"
    return "exact" if _pack_processor is not None else "approx"


def hf_vlm_pack_length_headroom() -> float:
    """Optional scale on planned lengths (default 1.0). Set ``AVLM_PACK_LENGTH_HEADROOM`` if needed."""
    env = os.environ.get("AVLM_PACK_LENGTH_HEADROOM", "").strip()
    if env:
        return max(1.0, float(env))
    return 1.0


_QWEN_VTIMESTAMP_TOKENS_PER_GRID_T: int | None = None


def _hf_vlm_approx_text_tokens(example: dict) -> int:
    total_chars = 0
    for msg in example.get("conversation", []):
        content = msg.get("content", [])
        if isinstance(content, str):
            total_chars += len(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    total_chars += len(item.get("text", ""))
    return total_chars // 3


def _hf_vlm_text_tokens(example: dict) -> int:
    precomputed = example.get("_text_tokens")
    if precomputed is not None:
        return int(precomputed)
    if hf_vlm_pack_text_estimate_mode() != "exact":
        return _hf_vlm_approx_text_tokens(example)
    processor = _pack_processor
    if processor is not None:
        tokenizer = getattr(processor, "tokenizer", processor)
        try:
            conversation = example.get("conversation")
            if not conversation:
                raise ValueError("empty conversation")
            text = processor.apply_chat_template(
                [conversation],
                tokenize=False,
                add_generation_prompt=False,
            )
            if isinstance(text, list):
                text = text[0]
            return len(tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            pass
    return _hf_vlm_approx_text_tokens(example)


def _count_hf_vlm_video_slots(example: dict) -> int:
    n = 0
    for msg in example.get("conversation", []):
        content = msg.get("content", [])
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "video":
                    n += 1
    return n


_QWEN_COMPACT_VIDEO_SPAN_TOKENS: int | None = None


def _qwen_video_block_wrapper_tokens() -> int:
    """Non-pad tokens in one Qwen video block: ``<t seconds><|vision_start|><|vision_end|>``."""
    global _QWEN_VTIMESTAMP_TOKENS_PER_GRID_T
    if _QWEN_VTIMESTAMP_TOKENS_PER_GRID_T is not None:
        return _QWEN_VTIMESTAMP_TOKENS_PER_GRID_T
    processor = _pack_processor
    if processor is None:
        _QWEN_VTIMESTAMP_TOKENS_PER_GRID_T = 12
        return _QWEN_VTIMESTAMP_TOKENS_PER_GRID_T
    tokenizer = getattr(processor, "tokenizer", processor)
    vision_start = getattr(processor, "vision_start_token", "<|vision_start|>")
    vision_end = getattr(processor, "vision_end_token", "<|vision_end|>")
    try:
        # ``<100.0 seconds>`` is at least as long as the timestamps these clips use.
        block = f"<100.0 seconds>{vision_start}{vision_end}"
        _QWEN_VTIMESTAMP_TOKENS_PER_GRID_T = len(tokenizer.encode(block, add_special_tokens=False))
    except Exception:
        _QWEN_VTIMESTAMP_TOKENS_PER_GRID_T = 12
    return _QWEN_VTIMESTAMP_TOKENS_PER_GRID_T


def _qwen_compact_video_span_tokens() -> int:
    """Tokens the chat template spends on one video before the processor expands it."""
    global _QWEN_COMPACT_VIDEO_SPAN_TOKENS
    if _QWEN_COMPACT_VIDEO_SPAN_TOKENS is not None:
        return _QWEN_COMPACT_VIDEO_SPAN_TOKENS
    processor = _pack_processor
    if processor is None:
        _QWEN_COMPACT_VIDEO_SPAN_TOKENS = 3
        return _QWEN_COMPACT_VIDEO_SPAN_TOKENS
    tokenizer = getattr(processor, "tokenizer", processor)
    vision_start = getattr(processor, "vision_start_token", "<|vision_start|>")
    vision_end = getattr(processor, "vision_end_token", "<|vision_end|>")
    video_token = getattr(processor, "video_token", "<|video_pad|>")
    try:
        span = f"{vision_start}{video_token}{vision_end}"
        _QWEN_COMPACT_VIDEO_SPAN_TOKENS = len(tokenizer.encode(span, add_special_tokens=False))
    except Exception:
        _QWEN_COMPACT_VIDEO_SPAN_TOKENS = 3
    return _QWEN_COMPACT_VIDEO_SPAN_TOKENS


def _hf_vlm_video_geometry(vid_meta: list, video_cfg: dict) -> tuple[int, int, int, int]:
    """``(nframes, grid_t, resized_h, resized_w)`` aligned with training collation."""
    from nemo_automodel.components.datasets.vlm.neat_packing_vlm import _smart_resize_video

    from avlm.training.automodel.training_data_processing.pretokenize import compute_video_frame_indices

    total_frames = int(vid_meta[0])
    height = int(vid_meta[1])
    width = int(vid_meta[2])
    fps = float(vid_meta[3])
    duration = float(vid_meta[4])

    if total_frames == 0 and fps > 0:
        total_frames = int(duration * fps)

    sampled = compute_video_frame_indices(
        total_frames,
        fps,
        max_video_frames=int(video_cfg["max_frames"]),
        video_sample_fps=float(video_cfg["fps"]),
        temporal_patch_size=int(video_cfg["temporal_patch_size"]),
    )
    nframes = len(sampled)
    nframes = min(total_frames, int(video_cfg["max_frames"]), nframes)
    nframes = max(int(video_cfg["min_frames"]), nframes)

    tp = int(video_cfg["temporal_patch_size"])
    if nframes % tp != 0:
        nframes = ((nframes + tp - 1) // tp) * tp

    factor = int(video_cfg["factor"])
    min_pixels = int(video_cfg["min_pixels"])
    max_pixels = int(video_cfg["max_pixels"])
    from avlm.training.automodel.training_data_processing.hf_vlm_collate import (
        _qwen_frame_pixel_cap_enabled,
    )

    use_cap = _qwen_frame_pixel_cap_enabled(_pack_processor)
    if use_cap:
        vp = getattr(_pack_processor, "video_processor", None) if _pack_processor is not None else None
        max_video_tokens = int(getattr(vp, "max_video_tokens", None) or video_cfg.get("max_video_tokens") or 128)
        frame_cap = max_video_tokens * factor * factor
        pixels_per_frame = max(min(frame_cap, max_pixels // max(1, nframes)), int(min_pixels * 1.05))
        max_pixels = pixels_per_frame * nframes

    resized_h, resized_w = _smart_resize_video(
        nframes,
        height,
        width,
        temporal_factor=tp,
        factor=factor,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    grid_t = nframes // tp
    return nframes, grid_t, resized_h, resized_w


def _hf_vlm_frame_block_tokens(vid_meta: list, video_cfg: dict) -> tuple[int, int]:
    """``(grid_t, spatial_tokens)`` after temporal patching and the per-frame pixel cap."""
    _nframes, grid_t, resized_h, resized_w = _hf_vlm_video_geometry(vid_meta, video_cfg)
    merge_length = int(video_cfg["merge_size"]) ** 2
    spatial = (resized_h // video_cfg["patch_size"]) * (resized_w // video_cfg["patch_size"]) // merge_length
    return grid_t, max(1, spatial)


def _estimate_hf_vlm_video_tokens(vid_meta: list, video_cfg: dict) -> int:
    """Vision pad count: one spatial block per temporal tubelet."""
    grid_t, spatial = _hf_vlm_frame_block_tokens(vid_meta, video_cfg)
    return grid_t * spatial


def _hf_vlm_qwen_video_placeholder_tokens(vid_meta: list, video_cfg: dict) -> tuple[int, int]:
    """Expanded video tokens: pads plus one timestamp/vision wrapper per temporal tubelet."""
    vcfg = _recipe_video_cfg(video_cfg)
    grid_t, spatial = _hf_vlm_frame_block_tokens(vid_meta, vcfg)
    pads = grid_t * spatial
    expansion = pads + grid_t * _qwen_video_block_wrapper_tokens()
    return expansion, pads


def hf_vlm_planned_pack_length(example: dict, video_cfg: dict) -> tuple[int, int]:
    """Planned ``input_ids`` length: exact chat template + tokenized Qwen video expansion (no decode)."""
    mm_meta = example.get("mm_inputs_meta")
    videos_meta = (mm_meta or {}).get("videos_meta") if mm_meta else None
    if not videos_meta:
        text_only = _hf_vlm_text_tokens(example)
        total = int(max(1, text_only) * hf_vlm_pack_length_headroom())
        return total, 0

    vcfg = _recipe_video_cfg(video_cfg)
    text_tokens = _hf_vlm_text_tokens(example)
    media_tokens = 0
    expansion_total = 0
    for vid_meta in videos_meta:
        if vid_meta is None:
            continue
        part_exp, part_media = _hf_vlm_qwen_video_placeholder_tokens(vid_meta, vcfg)
        expansion_total += part_exp
        media_tokens += part_media

    if hf_vlm_pack_text_estimate_mode() == "exact" and _pack_processor is not None:
        compact = _count_hf_vlm_video_slots(example) * _qwen_compact_video_span_tokens()
        total = text_tokens - compact + expansion_total
    else:
        total = text_tokens + media_tokens
    total = int(max(1, total) * hf_vlm_pack_length_headroom())
    return total, media_tokens


def _tokens_per_video_frame(cfg_processor) -> int:
    """Scale the video token budget by spatial and temporal patch size."""
    # The reference budget uses two frames per temporal patch.
    temporal = cfg_processor.get("video_temporal_patch_dim", 2) if cfg_processor is not None else 2
    target = cfg_processor.get("video_target_num_patches") if cfg_processor is not None else None
    if not target:
        return math.ceil(_DEFAULT_TOKENS_PER_VIDEO_FRAME * 2 / temporal)
    return math.ceil(_DEFAULT_TOKENS_PER_VIDEO_FRAME * int(target) * 2 / (_REFERENCE_VIDEO_TARGET_NUM_PATCHES * temporal))


def _tokens_per_video_frame_hf_vlm(cfg_processor) -> int:
    """Per-frame vision token budget for HF VLMs (Qwen3.5) when estimating pack fill."""
    import os

    env = os.environ.get("PACK_TOKENS_PER_VIDEO_FRAME", "").strip()
    if env:
        return max(1, int(env))
    if isinstance(cfg_processor, dict):
        override = cfg_processor.get("packing_tokens_per_video_frame")
        if override is not None:
            return max(1, int(override))
    return _DEFAULT_HF_VLM_TOKENS_PER_VIDEO_FRAME


def recipe_uses_hf_vlm_collate(cfg: Any) -> bool:
    """True when the recipe collate target is generic HF VLM (Qwen), not Nemotron video-sound."""

    def _get(node: Any, key: str) -> Any:
        if node is None:
            return None
        if isinstance(node, dict):
            return node.get(key)
        if hasattr(node, "get"):
            try:
                return node.get(key)
            except TypeError:
                pass
        return getattr(node, key, None)

    dataloader = _get(cfg, "dataloader")
    collate_fn = _get(dataloader, "collate_fn")
    target = _get(collate_fn, "_target_") or ""
    return "vlm_default_collate_fn" in str(target)


@lru_cache(maxsize=None)
def _read_video_metadata(video_path: str) -> tuple[float, int, float]:
    """Read duration/frame count/FPS once per process."""
    import decord

    video_reader = decord.VideoReader(video_path, num_threads=1)
    try:
        total_frames = len(video_reader)
        fps = float(video_reader.get_avg_fps())
        duration = total_frames / max(fps, 1e-6)
    finally:
        del video_reader
    return duration, total_frames, fps


def apply_vlm_packing_patches(*, hf_vlm: bool = False, cfg_processor: Any = None) -> None:
    """Patch AutoModel VLM finetune + neat packing once per process."""
    global _PATCHED, _pack_hf_vlm, _pack_tokens_per_video_frame
    if _PATCHED:
        return
    _pack_hf_vlm = hf_vlm
    if hf_vlm:
        _pack_tokens_per_video_frame = _tokens_per_video_frame_hf_vlm(cfg_processor)
    _patch_build_dataloader()
    _patch_video_sound_packing()
    _patch_fused_linear_ce_for_vlm()
    if not hf_vlm:
        _patch_nemotron_sound_alignment()
    _PATCHED = True
    logger.info("Applied avlm %s packing patches.", "hf-vlm" if hf_vlm else "video-sound")


def apply_video_sound_packing_patches() -> None:
    """Nemotron Omni / video-sound neat packing (pretokenize + optional audio)."""
    apply_vlm_packing_patches(hf_vlm=False)


def apply_hf_vlm_packing_patches(cfg_processor: Any = None) -> None:
    """Qwen / generic HF VLM neat packing (video-only pretokenize, no Nemotron sound patch)."""
    apply_vlm_packing_patches(hf_vlm=True, cfg_processor=cfg_processor)


def _patch_fused_linear_ce_for_vlm() -> None:
    """Let VLM wrappers use ``FusedLinearCrossEntropy`` for long packed sequences.

    ``FinetuneRecipeForVLM`` checks ``_supports_logits_to_keep`` on the top-level
    VLM wrapper, but some models forward ``logits_to_keep`` to ``language_model``
    via ``**kwargs``. Without this patch, setup downgrades to ``MaskedCrossEntropy``,
    materializing a full ``[B, S, vocab]`` logits tensor (~10 GiB for 20k tokens).
    """
    import nemo_automodel.components.utils.model_utils as model_utils
    import nemo_automodel.recipes.vlm.finetune as finetune_mod

    if getattr(model_utils._supports_logits_to_keep, "_avlm_vlm_fused_ce_patched", False):
        return

    _orig = model_utils._supports_logits_to_keep

    def _supports_logits_to_keep(model) -> bool:
        if _orig(model):
            return True
        language_model = getattr(model, "language_model", None)
        return language_model is not None and _orig(language_model)

    _supports_logits_to_keep._avlm_vlm_fused_ce_patched = True  # type: ignore[attr-defined]
    model_utils._supports_logits_to_keep = _supports_logits_to_keep
    finetune_mod._supports_logits_to_keep = _supports_logits_to_keep

# replaces legacy _split_masks_for_hybrid_attention
def _ensure_packed_seq_ids(result: dict[str, Any], batch: list[dict]) -> None:
    """Restore indexed IDs AutoModel omits for all-singleton 4D-mask batches."""

    # If more than one sample per back automodel should
    # already pass _packed_seq_ids
    if "_packed_seq_ids" in result:
        return

    attention_mask = result.get("attention_mask")
    input_ids = result.get("input_ids")

    # Cannot determine attention mask - from legacy implementation
    if attention_mask is None:
        return

    # No input ids return - from legacy implementation
    if input_ids is None:
        return

    # If not 4D then Flash attention, do not need
    if attention_mask.dim() != 4:
        return

    if input_ids.dim() != 2 or input_ids.shape[0] != len(batch):
        raise ValueError("Packed input_ids must have shape [batch, sequence]")

    # Preserve pre-padding sequence ownership; EOS and padding may share a token ID.
    indexed = torch.zeros_like(input_ids, dtype=torch.long)
    for row, item in enumerate(batch):
        sample_ids = torch.as_tensor(item["attention_mask"], dtype=torch.long, device=indexed.device)
        if sample_ids.dim() != 1 or sample_ids.numel() > indexed.shape[1]:
            raise ValueError("Packed sequence IDs must be 1D and fit the collated sequence length")
        indexed[row, : sample_ids.numel()] = sample_ids
    result["_packed_seq_ids"] = indexed

def _patch_nemotron_sound_alignment() -> None:
    """Remove per-clip audio padding before sound embeddings are flattened."""
    from nemo_automodel.components.models.nemotron_omni.model import (
        NemotronOmniForConditionalGeneration,
    )

    original = NemotronOmniForConditionalGeneration.extract_sound_feature
    if getattr(original, "_avlm_packed_sound_alignment", False):
        return

    def extract_sound_feature(self, input_features, attention_mask=None):
        sound_embeds = original(self, input_features, attention_mask)
        if sound_embeds.dim() != 3 or sound_embeds.shape[0] <= 1 or attention_mask is None:
            return sound_embeds

        # ParakeetFeatureExtractor's mask omits the final center-padded STFT frame.
        input_lengths = attention_mask.sum(dim=-1) + 1
        output_lengths = self.sound_encoder._get_subsampling_output_length(input_lengths).tolist()
        compact = torch.cat(
            [sound_embeds[i, : int(length)] for i, length in enumerate(output_lengths)],
            dim=0,
        )
        return compact.unsqueeze(0)

    extract_sound_feature._avlm_packed_sound_alignment = True  # type: ignore[attr-defined]
    NemotronOmniForConditionalGeneration.extract_sound_feature = extract_sound_feature

def _patch_build_dataloader() -> None:
    import inspect

    import nemo_automodel.recipes.vlm.finetune as finetune_mod

    if getattr(finetune_mod.build_dataloader, "_avlm_build_dataloader_patched", False):
        return

    _original = finetune_mod.build_dataloader
    _accepts_model = "model" in inspect.signature(_original).parameters

    def build_dataloader(*args: Any, **kwargs: Any):
        cfg_ds = kwargs.get("cfg_ds") if "cfg_ds" in kwargs else (args[0] if args else None)
        use_custom_pretokenize = False
        if cfg_ds is not None:
            use_custom_pretokenize = bool(
                cfg_ds.get(
                    "use_custom_pretokenize",
                    cfg_ds.get("custom_pretokenize_wrapper", cfg_ds.get("video_sound_pretokenize", False)),
                )
            )
        if use_custom_pretokenize:
            # 4th positional arg of build_dataloader; carries the recipe's ``processor:`` block.
            cfg_processor = (
                kwargs.get("cfg_processor") if "cfg_processor" in kwargs else (args[3] if len(args) > 3 else None)
            )
            return _build_dataloader_with_video_sound_pretokenize(_original, cfg_ds, cfg_processor, *args, **kwargs)
        return _original(*args, **kwargs)

    build_dataloader._avlm_build_dataloader_patched = True  # type: ignore[attr-defined]
    build_dataloader._avlm_accepts_model = _accepts_model  # type: ignore[attr-defined]
    finetune_mod.build_dataloader = build_dataloader

    try:
        import nemo_automodel.components.datasets.vlm.loader as vlm_loader_mod

        if not getattr(vlm_loader_mod.VlmDataloaderConfig.build, "_avlm_vlm_loader_patched", False):
            _orig_loader_build = vlm_loader_mod.VlmDataloaderConfig.build

            def _vlm_loader_build(self, *args: Any, **kwargs: Any):
                if _pack_video_max_frames is not None:
                    return _orig_loader_build(self, *args, **kwargs)
                ds_kwargs = getattr(self.dataset_config, "kwargs", None) or {}
                proc_kwargs = getattr(self.processor_config, "kwargs", None) or {}
                use_custom = bool(
                    ds_kwargs.get(
                        "use_custom_pretokenize",
                        ds_kwargs.get("custom_pretokenize_wrapper", ds_kwargs.get("video_sound_pretokenize", False)),
                    )
                )
                if use_custom and self.pretokenization is not None:
                    return _build_dataloader_with_video_sound_pretokenize(
                        _orig_loader_build, ds_kwargs, proc_kwargs, self, *args, **kwargs
                    )
                return _orig_loader_build(self, *args, **kwargs)

            _vlm_loader_build._avlm_vlm_loader_patched = True  # type: ignore[attr-defined]
            vlm_loader_mod.VlmDataloaderConfig.build = _vlm_loader_build  # type: ignore[method-assign]
    except ImportError:
        pass


def _build_dataloader_with_video_sound_pretokenize(original, cfg_ds, cfg_processor, *args: Any, **kwargs: Any):
    """Swap in AVLM pretokenize wrapper for neat packing (Nemotron or HF VLM)."""
    global _pack_video_max_frames, _pack_video_sample_fps, _pack_tokens_per_video_frame
    global _pack_video_temporal_patch_size

    import nemo_automodel.components.datasets.vlm.datasets as vlm_datasets
    from avlm.training.automodel.training_data_processing.hf_vlm_pretokenize import (
        HfVlmPreTokenizedDatasetWrapper,
    )
    from avlm.training.automodel.training_data_processing.pretokenize import (
        DEFAULT_VIDEO_SAMPLE_FPS,
        VideoSoundPreTokenizedDatasetWrapper,
    )

    video_decode = cfg_ds.get("video_decode", "decord")
    max_video_frames = int(cfg_ds.get("max_video_frames", 8))
    video_sample_fps = cfg_ds.get("video_sample_fps", DEFAULT_VIDEO_SAMPLE_FPS)
    if video_sample_fps is not None:
        video_sample_fps = float(video_sample_fps)
    saved_cls = vlm_datasets.PreTokenizedDatasetWrapper
    _pack_video_max_frames = max_video_frames
    _pack_video_sample_fps = video_sample_fps
    if _pack_hf_vlm:
        _pack_tokens_per_video_frame = _tokens_per_video_frame_hf_vlm(cfg_processor)
    else:
        _pack_tokens_per_video_frame = _tokens_per_video_frame(cfg_processor)
    _pack_video_temporal_patch_size = (
        int(cfg_processor.get("video_temporal_patch_dim", 2)) if isinstance(cfg_processor, dict) else 2
    )

    _wrapper_base = (
        HfVlmPreTokenizedDatasetWrapper if _pack_hf_vlm else VideoSoundPreTokenizedDatasetWrapper
    )

    class _AvlmPretokenizedWrapper(_wrapper_base):
        def __init__(
            self,
            dataset,
            processor,
            max_length=None,
            max_retries=10,
            truncate=False,
            post_tokenize_hook=None,
            **pretokenize_kwargs: Any,
        ):
            pretokenize_kwargs["video_decode"] = video_decode
            super().__init__(
                dataset,
                processor,
                max_length=max_length,
                max_retries=max_retries,
                truncate=truncate,
                post_tokenize_hook=post_tokenize_hook,
                max_video_frames=max_video_frames,
                video_sample_fps=video_sample_fps,
                **pretokenize_kwargs,
            )

    vlm_datasets.PreTokenizedDatasetWrapper = _AvlmPretokenizedWrapper
    try:
        return original(*args, **kwargs)
    finally:
        vlm_datasets.PreTokenizedDatasetWrapper = saved_cls
        _pack_video_max_frames = None
        _pack_video_sample_fps = None

def _patch_video_sound_packing() -> None:
    import nemo_automodel.components.datasets.vlm.collate_fns as collate_mod
    import nemo_automodel.components.datasets.vlm.neat_packing_vlm as packing_mod

    if getattr(packing_mod._shift_sample, "_avlm_sound_packing_patched", False):
        return

    _orig_shift = packing_mod._shift_sample
    _orig_build = packing_mod._build_packed_vlm_sample
    _orig_collate = collate_mod.neat_packed_vlm_collater
    _orig_est_video = packing_mod._estimate_video_tokens
    _orig_est_sample = packing_mod._estimate_sample_length
    _orig_neat_pack_dataset_vlm = packing_mod.neat_pack_dataset_vlm

    def neat_pack_dataset_vlm(*args: Any, **kwargs: Any):
        global _pack_processor
        prior = _pack_processor
        _pack_processor = kwargs.get("processor")
        try:
            from avlm.training.automodel.training_data_processing.packing_cache import (
                get_or_build_packed_dataset,
            )

            cache_profile = "hf_qwen" if _pack_hf_vlm else "omni_video_sound"
            return get_or_build_packed_dataset(
                _orig_neat_pack_dataset_vlm,
                args,
                kwargs,
                wrapper_cls=packing_mod.PackedDatasetWrapper,
                max_video_frames=_pack_video_max_frames,
                video_sample_fps=_pack_video_sample_fps,
                cache_profile=cache_profile,
                tokens_per_video_frame=None if _pack_hf_vlm else _pack_tokens_per_video_frame,
            )
        finally:
            _pack_processor = prior

    # Vision tokens per frame come from the module-level ``_pack_tokens_per_video_frame``, read at
    # call time since this patch runs before build_dataloader sets it.
    # audio is budgeted separately at 256 per frame
    _SOUND_TOKEN_BUDGET = 256

    def _video_path(example: dict) -> str | None:
        audio_video_path = example.get("audio_video_path")
        if isinstance(audio_video_path, str):
            return audio_video_path
        for message in example.get("conversation", []):
            content = message.get("content", [])
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "video":
                        video = video_path_from_content_item(item)
                        if video is not None:
                            return video
        return None

    # now estimate media tokens instead of assuming max
    # future TODO esimate audio tokens
    def _estimated_sampled_frames(
        video_path: str,
        metadata: Any,
        max_video_frames: int,
        video_sample_fps: float | None,
    ) -> int:
        from avlm.training.automodel.training_data_processing.pretokenize import (
            compute_video_frame_indices,
        )

        try:
            if metadata is None:
                _, total_frames, video_fps = _read_video_metadata(video_path)
            else:
                _, total_frames, video_fps = metadata
                total_frames = int(total_frames)
                video_fps = float(video_fps)
        except Exception as exc:
            raise RuntimeError(f"Could not read video metadata for {video_path}") from exc
        return len(
            compute_video_frame_indices(
                total_frames,
                video_fps,
                max_video_frames=max_video_frames,
                video_sample_fps=video_sample_fps,
            )
        )

    def _estimate_sample_length(
        example,
        image_cfg=None,
        video_cfg=None,
        return_media_tokens=False,
    ):
        if _pack_hf_vlm and video_cfg is not None:
            mm_meta = example.get("mm_inputs_meta")
            videos_meta = (mm_meta or {}).get("videos_meta") if mm_meta else None
            if videos_meta:
                total, media_tokens = hf_vlm_planned_pack_length(example, video_cfg)
                if return_media_tokens:
                    return total, media_tokens
                return total

        video_path = _video_path(example)
        if _pack_video_max_frames is not None and video_path is not None and not _pack_hf_vlm:
            precomputed = example.get("_text_tokens")
            if precomputed is not None:
                text_tokens = int(precomputed)
            else:
                total_chars = 0
                for msg in example.get("conversation", []):
                    content = msg.get("content", [])
                    if isinstance(content, str):
                        total_chars += len(content)
                    elif isinstance(content, list):
                        for item in content:
                            if isinstance(item, dict) and item.get("type") == "text":
                                total_chars += len(item.get("text", ""))
                text_tokens = total_chars // 3
            sampled_frames = _estimated_sampled_frames(
                video_path,
                example.get("_video_metadata"),
                _pack_video_max_frames,
                _pack_video_sample_fps,
            )
            media_tokens = sampled_frames * _pack_tokens_per_video_frame
            if example.get("audio_video_path"):
                media_tokens += _SOUND_TOKEN_BUDGET
            total = text_tokens + media_tokens
            if return_media_tokens:
                return total, media_tokens
            return total
        if _pack_hf_vlm and video_cfg is not None:
            return _orig_est_sample(
                example,
                image_cfg=image_cfg,
                video_cfg=_recipe_video_cfg(video_cfg),
                return_media_tokens=return_media_tokens,
            )
        return _orig_est_sample(
            example,
            image_cfg=image_cfg,
            video_cfg=video_cfg,
            return_media_tokens=return_media_tokens,
        )

    def _materialize_pack(self, pack_idx: int) -> dict:
        from avlm.training.automodel.training_data_processing.pretokenize import SampleTooLongError
        from avlm.utils.batch_memory import maybe_gc_after_pack, release_vlm_batch

        if not self.bins:
            raise RuntimeError("Cannot materialize a pack from an empty packed dataset")

        # A bin can become empty when the estimator under-counts media tokens and
        # every sample is rejected after real tokenization. Never return the old
        # padding-only fallback: on FSDP, that lets one rank skip the vision tower
        # while its peers enter its all-gather, permanently desynchronizing them.
        max_attempts = min(max(int(self.max_retries), 1), len(self.bins))
        # Bins are sorted by visual-token load, so adjacent bins tend to fail
        # together when the estimator under-counts the largest videos. Spread
        # retries across the full packed dataset instead of walking to the next
        # equally oversized bin.
        replacement_stride = max(len(self.bins) // max_attempts, 1)
        for attempt in range(max_attempts):
            candidate_idx = (pack_idx + attempt * replacement_stride) % len(self.bins)
            shifted_samples: list[dict] = []
            shifted_sample_indices: list[int] = []

            for sample_idx in self.bins[candidate_idx]:
                try:
                    sample = self.inner[sample_idx]
                except SampleTooLongError as exc:
                    _packing_log_warning(
                        "Pack %d: skipping overlong sample %d (%d tokens > max_length %d)",
                        candidate_idx,
                        exc.idx,
                        exc.seq_len,
                        exc.max_length,
                    )
                    continue

                if self.has_mrope and self.get_rope_index is not None:
                    mrope_pos = packing_mod._compute_mrope_position_ids(sample, self.get_rope_index)
                    if mrope_pos is not None:
                        sample["position_ids"] = mrope_pos

                shifted = _shift_sample(sample, has_mrope=self.has_mrope)
                seq_len = shifted["input_ids"].shape[0]

                if seq_len > self.pack_size:
                    _packing_log_warning(
                        "Pack %d: sample %d has %d tokens (> pack_size %d), skipping.",
                        candidate_idx,
                        sample_idx,
                        seq_len,
                        self.pack_size,
                    )
                    release_vlm_batch(shifted)
                    continue

                shifted_samples.append(shifted)
                shifted_sample_indices.append(sample_idx)

            total = 0
            kept: list[dict] = []
            for sample_idx, sample in zip(shifted_sample_indices, shifted_samples, strict=True):
                seq_len = sample["input_ids"].shape[0]
                if total + seq_len <= self.pack_size:
                    kept.append(sample)
                    total += seq_len
                else:
                    _packing_log_warning(
                        "Pack %d: overflow sample %d (%d tokens, %d/%d used); skipping.",
                        candidate_idx,
                        sample_idx,
                        seq_len,
                        total,
                        self.pack_size,
                    )

            if kept:
                packed = _build_packed_vlm_sample(
                    kept,
                    self.pack_size,
                    self.padding_idx,
                    has_mrope=self.has_mrope,
                )
                for sample in shifted_samples:
                    release_vlm_batch(sample)
                shifted_samples.clear()
                maybe_gc_after_pack()
                if attempt:
                    _packing_log_warning(
                        "Pack %d was empty after materialization; using pack %d.",
                        pack_idx,
                        candidate_idx,
                    )
                return packed

            for sample in shifted_samples:
                release_vlm_batch(sample)
            shifted_samples.clear()
            _packing_log_warning(
                "Pack %d: no valid samples after materialization; trying a replacement pack.",
                candidate_idx,
            )
            maybe_gc_after_pack()

        raise RuntimeError(
            f"Could not materialize a non-empty pack after {max_attempts} attempts starting at pack {pack_idx}"
        )

    def _estimate_video_tokens(vid_meta, video_cfg):
        vcfg = dict(video_cfg)
        if _pack_video_max_frames is not None:
            vcfg["max_frames"] = _pack_video_max_frames
        if _pack_hf_vlm:
            _exp, pads = _hf_vlm_qwen_video_placeholder_tokens(vid_meta, _recipe_video_cfg(vcfg))
            return pads
        return _orig_est_video(vid_meta, vcfg)

    def robust_collate(self, collate_fn):
        """Re-sample packs from ``PackedDatasetWrapper``, not inner pretokenized samples."""
        from nemo_automodel.components.datasets.vlm.collate_fns import make_robust_collate

        return make_robust_collate(self, collate_fn, self.max_retries)

    def _shift_sample(sample: dict, has_mrope: bool = False) -> dict:
        out = _orig_shift(sample, has_mrope=has_mrope)
        for key in ("sound_features", "sound_attention_mask"):
            if key in sample and sample[key] is not None:
                out[key] = sample[key]
        return out

    def _build_packed_vlm_sample(
        samples: list[dict],
        pack_size: int,
        padding_idx: int,
        has_mrope: bool = False,
    ) -> dict:
        aligned_samples: list[dict] = []
        for sample in samples:
            pixels = sample.get("pixel_values_videos")
            if pixels is not None and pixels.shape[0] > 0:
                # Preserve per-video tubelet boundaries before concatenation. The model
                # normally pads each standalone odd-length video by repeating its last frame.
                pad_frames = (-pixels.shape[0]) % _pack_video_temporal_patch_size
                if pad_frames:
                    sample = dict(sample)
                    padding = pixels[-1:].expand(pad_frames, *pixels.shape[1:])
                    sample["pixel_values_videos"] = torch.cat((pixels, padding), dim=0)
            aligned_samples.append(sample)

        packed = _orig_build(aligned_samples, pack_size, padding_idx, has_mrope=has_mrope)
        sound_features_list: list[torch.Tensor] = []
        sound_mask_list: list[torch.Tensor] = []
        for sample in aligned_samples:
            if "sound_features" in sample and sample["sound_features"] is not None:
                sf = sample["sound_features"]
                sf = sf[0] if sf.dim() == 3 else sf
                sound_features_list.append(sf)
                sm = sample.get("sound_attention_mask")
                if sm is None:
                    sm = torch.ones(sf.shape[0], dtype=torch.long, device=sf.device)
                elif sm.dim() == 2:
                    sm = sm[0]
                sound_mask_list.append(sm)
        if sound_features_list:
            packed["sound_features"] = pad_sequence(sound_features_list, batch_first=True)
            packed["sound_attention_mask"] = pad_sequence(sound_mask_list, batch_first=True)
        return packed

    def neat_packed_vlm_collater(
        batch: list[dict],
        padding_idx: int = 0,
        max_length: int | None = None,
        attn_implementation: str = "sdpa",
        **collate_kwargs: Any,
    ) -> dict:
        result = _orig_collate(
            batch,
            padding_idx=padding_idx,
            max_length=max_length,
            attn_implementation=attn_implementation,
            **collate_kwargs,
        )
        _ensure_packed_seq_ids(result, batch)
        for key in ("sound_features", "sound_attention_mask"):
            tensors = [x[key] for x in batch if key in x and x[key] is not None]
            if tensors:
                result[key] = torch.cat(tensors, dim=0)
        return result

    _shift_sample._avlm_sound_packing_patched = True  # type: ignore[attr-defined]
    packing_mod._shift_sample = _shift_sample
    packing_mod._build_packed_vlm_sample = _build_packed_vlm_sample
    packing_mod._estimate_video_tokens = _estimate_video_tokens
    packing_mod._estimate_sample_length = _estimate_sample_length
    packing_mod.neat_pack_dataset_vlm = neat_pack_dataset_vlm
    packing_mod.PackedDatasetWrapper.__getitem__ = _materialize_pack
    packing_mod.PackedDatasetWrapper.robust_collate = robust_collate
    collate_mod.neat_packed_vlm_collater = neat_packed_vlm_collater
    try:
        import nemo_automodel.components.datasets.vlm.loader as vlm_loader_mod

        vlm_loader_mod.neat_packed_vlm_collater = neat_packed_vlm_collater
    except ImportError:
        pass
