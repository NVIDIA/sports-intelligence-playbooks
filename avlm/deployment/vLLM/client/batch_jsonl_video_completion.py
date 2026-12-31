#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batch video chat completions over a running vLLM server (JSONL in → predictions.jsonl out).

Rows match AutoModel inference: ``conversation`` with user video ``path`` + text question.
Output records match ``avlm/inference/common/run_inference.py`` ``to_record`` for MCQ eval.

Usage (repo root, 8× DP server already up):

  SERVE_CONFIG=avlm/deployment/vLLM/configs/vllm_server_params_nano_omni_fp8.yaml \\
    VLLM_BATCH_JSONL=/path/to/tennis_mcq_qa_test_unseen_videos_sample.jsonl \\
    VLLM_BATCH_VIDEO_ROOT=/path/to/extracted_segments \\
    VLLM_BATCH_OUTPUT_DIR=avlm/inference/outputs/vllm_fp8_new_data_v5_sample \\
    python3 avlm/deployment/vLLM/client/batch_jsonl_video_completion.py

Optional: ``VLLM_BATCH_CONCURRENCY`` (default 32), ``VLLM_BATCH_MAX_TOKENS`` (Qwen: serve YAML; otherwise 512),
``VLLM_BATCH_MAX_SAMPLES``, ``VLLM_CHAT_MODEL`` (defaults from serve YAML).

Resume checks input identity (including legacy outputs) and retains saved rows outside
the current sample limit. Use a new output directory for changed inputs, or explicitly
set ``VLLM_BATCH_RESUME=0`` to replace results. Results append as completed and are
sorted atomically on exit; an interrupted, incomplete final append is retried.

Audio (default on for Nemotron, off/unsupported for Qwen):

  ``VLLM_BATCH_USE_AUDIO_IN_VIDEO=1`` — extract 16 kHz WAV with ffmpeg, send ``audio_url``
  + ``video_url`` (``use_audio_in_video: false``). Cached under ``.cache/vllm_batch_audio/``.
  Set ``VLLM_BATCH_USE_AUDIO_IN_VIDEO=0`` for video-only. Legacy MP4-embedded decode:
  ``VLLM_BATCH_EXTRACT_AUDIO_WAV=0`` (often fails on AAC-in-MP4 for this vLLM build).
  ``VLLM_BATCH_AUDIO_REQUIRED=1`` cancels queued rows on extraction failure, saves
  already-running results, then exits with the audio error.

``VLLM_AUDIO_TOKEN`` defaults to ``<so_embedding>`` (Nemotron Omni).
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from pathlib import Path

# Reuse serve helpers from stress_video_completion (same directory).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stress_video_completion import (  # noqa: E402
    _base_url,
    _check_health,
    _int_env,
    _is_qwen,
    _load_serve_scalars,
    _repo_root,
    _serve_config_path,
)


def _hf_content_text(content) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "\n".join(
        part.get("text", "")
        for part in content
        if isinstance(part, dict) and part.get("type") == "text" and part.get("text")
    )


def _parse_qa(row: dict) -> tuple[str, str]:
    # Saved stock predictions use "conversations" with the same role/content messages.
    if "conversation" in row or any("role" in turn for turn in row.get("conversations", [])):
        question, answer = "", ""
        for turn in row.get("conversation") or row.get("conversations", []):
            role = turn.get("role")
            if role == "user":
                question = _hf_content_text(turn.get("content", ""))
            elif role == "assistant":
                answer = _hf_content_text(turn.get("content", ""))
        return question.strip(), (answer or row.get("ground_truth") or "").strip()
    question, answer = "", ""
    for turn in row.get("conversations", []):
        if turn.get("from") == "human":
            question = turn.get("value", "")
        elif turn.get("from") == "gpt":
            answer = turn.get("value", "")
    question = question.replace("<video-sound>", "").strip()
    return question, answer


def _video_rel(row: dict) -> str | None:
    rel = row.get("video-sound") or row.get("video")
    if rel:
        return rel
    for turn in row.get("conversation") or row.get("conversations", []):
        content = turn.get("content", [])
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") in {"video", "video-sound", "video_sound"}:
                return part.get("path") or part.get("video") or part.get("video-sound")
    return None


def _resolve_video_path(row: dict, video_root: str) -> Path:
    rel = _video_rel(row)
    if not rel:
        raise ValueError(f"no video path in row id={row.get('id')}")
    if os.path.isabs(rel):
        return Path(rel).resolve()
    return (Path(video_root) / rel).resolve()


def split_thinking(response: str) -> tuple[str, str]:
    reasoning_trace = response
    marker = "</think>"
    last = response.rfind(marker)
    if last != -1:
        prediction = response[last + len(marker) :].lstrip("\n").strip()
    else:
        prediction = response
    return prediction, reasoning_trace


def to_record(
    row: dict,
    pred: str,
    idx: int,
    ground_truth: str,
    conversations,
    reasoning_trace: str,
    video_rel: str | None = None,
) -> dict:
    return {
        "index": idx,
        "id": row.get("id"),
        "class": row.get("class"),
        "super_category": row.get("super_category"),
        "fine_category": row.get("fine_category"),
        "evaluation_type": row.get("evaluation_type"),
        "video-sound": video_rel or row.get("video-sound") or row.get("video"),
        "start_time": row.get("start_time"),
        "end_time": row.get("end_time"),
        "ground_truth": ground_truth,
        "prediction": pred,
        "inference_status": "success",
        "conversations": conversations,
        "reasoning_trace": reasoning_trace,
        "metadata": row.get("metadata"),
        "input_sha256": _input_fingerprint(row),
    }


def _input_fingerprint(row: dict) -> str:
    return hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _same_input(record: dict, row: dict, idx: int) -> bool:
    if record.get("input_sha256"):
        return record["input_sha256"] == _input_fingerprint(row)
    # Older outputs have no fingerprint; compare all input fields they retained.
    _, answer = _parse_qa(row)
    expected = to_record(
        row, "", idx, answer, row.get("conversation") or row.get("conversations"), "",
        video_rel=_video_rel(row),
    )
    generated = {"prediction", "reasoning_trace", "inference_status", "input_sha256"}
    return all(record.get(key) == value for key, value in expected.items() if key not in generated)


def _truthy(raw: str) -> bool:
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _batch_include_audio() -> bool:
    is_qwen = _is_qwen()
    for key in ("VLLM_BATCH_USE_AUDIO_IN_VIDEO", "VLLM_CHAT_USE_AUDIO_IN_VIDEO"):
        val = os.environ.get(key, "").strip()
        if val:
            if is_qwen and _truthy(val):
                raise ValueError("Qwen3.5 is video-only; set VLLM_BATCH_USE_AUDIO_IN_VIDEO=0")
            return _truthy(val)
    return not is_qwen


def _batch_extract_wav() -> bool:
    if not _batch_include_audio():
        return False
    raw = os.environ.get("VLLM_BATCH_EXTRACT_AUDIO_WAV", "").strip()
    if raw:
        return _truthy(raw)
    return True


def _media_single_line() -> bool:
    return _truthy(os.environ.get("VLLM_BATCH_MEDIA_SINGLE_LINE", "0"))


def _audio_sampling_rate() -> int:
    return _int_env("VLLM_BATCH_AUDIO_SAMPLING_RATE", 16000)


def _ffmpeg_candidates() -> list[str]:
    """Prefer imageio-ffmpeg before PATH ffmpeg (static builds often lack AAC decode)."""
    seen: set[str] = set()
    ordered: list[str] = []
    override = os.environ.get("VLLM_BATCH_FFMPEG", "").strip()
    if override:
        ordered.append(override)
    try:
        import imageio_ffmpeg

        ordered.append(imageio_ffmpeg.get_ffmpeg_exe())
    except ImportError:
        pass
    path_ff = shutil.which("ffmpeg")
    if path_ff:
        ordered.append(path_ff)
    result: list[str] = []
    for exe in ordered:
        if exe and exe not in seen:
            seen.add(exe)
            result.append(exe)
    return result


def _ffmpeg_stderr_tail(stderr: str, max_chars: int = 800) -> str:
    text = stderr.strip()
    if len(text) <= max_chars:
        return text
    return text[-max_chars:]


_audio_fallback_warned: set[str] = set()
_audio_fallback_warned_lock = threading.Lock()


def _video_has_audio_stream(video_path: Path) -> bool:
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "a",
                "-show_entries",
                "stream=index",
                "-of",
                "csv=p=0",
                str(video_path),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            return bool(proc.stdout.strip())
    cands = _ffmpeg_candidates()
    ffmpeg = cands[0] if cands else shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    probe = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(video_path)],
        capture_output=True,
        text=True,
    )
    stderr = probe.stderr or ""
    return any(line.strip().startswith("Stream") and " Audio:" in line for line in stderr.splitlines())


_wav_extract_locks: dict[str, threading.Lock] = {}
_wav_extract_locks_guard = threading.Lock()


def _lock_for_path(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _wav_extract_locks_guard:
        if key not in _wav_extract_locks:
            _wav_extract_locks[key] = threading.Lock()
        return _wav_extract_locks[key]


def _wav_cache_path(video: Path, cache_root: Path, sampling_rate: int) -> Path:
    stat = video.stat()
    digest = hashlib.sha256(
        f"{video.resolve()}:{stat.st_mtime_ns}:{stat.st_size}:{sampling_rate}".encode()
    ).hexdigest()
    return cache_root / digest[:2] / f"{digest}.wav"


def _extract_wav_to_cache(video: Path, cache_root: Path, sampling_rate: int) -> Path:
    cache_root.mkdir(parents=True, exist_ok=True)
    out = _wav_cache_path(video, cache_root, sampling_rate)
    if out.is_file() and out.stat().st_size > 0:
        return out
    lock = _lock_for_path(out)
    with lock:
        if out.is_file() and out.stat().st_size > 0:
            return out
        out.parent.mkdir(parents=True, exist_ok=True)
        candidates = _ffmpeg_candidates()
        if not candidates:
            raise RuntimeError(
                "no ffmpeg found; install ffmpeg, pip install imageio-ffmpeg, "
                "or set VLLM_BATCH_FFMPEG"
            )
        # Threads share the lock; separate processes need distinct temporary files.
        with tempfile.NamedTemporaryFile(dir=out.parent, suffix=".wav", delete=False) as stream:
            tmp = Path(stream.name)
        errors: list[str] = []
        try:
            for ffmpeg in candidates:
                try:
                    subprocess.run(
                        [
                            ffmpeg,
                            "-nostdin",
                            "-y",
                            "-i",
                            str(video),
                            "-vn",
                            "-acodec",
                            "pcm_s16le",
                            "-ar",
                            str(sampling_rate),
                            "-ac",
                            "1",
                            "-f",
                            "wav",
                            str(tmp),
                        ],
                        check=True,
                        capture_output=True,
                    )
                except (subprocess.CalledProcessError, OSError) as exc:
                    tmp.unlink(missing_ok=True)
                    stderr = getattr(exc, "stderr", None)
                    stderr = stderr.decode("utf-8", errors="replace") if stderr else str(exc)
                    errors.append(f"{ffmpeg}: {_ffmpeg_stderr_tail(stderr)}")
                    continue
                tmp.replace(out)
                return out
        finally:
            tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"ffmpeg audio extract failed for {video} (tried {len(candidates)} binary/binaries):\n"
            + "\n---\n".join(errors)
        )
    return out


def _audio_cache_root() -> Path:
    raw = os.environ.get("VLLM_BATCH_AUDIO_CACHE", "").strip()
    if raw:
        root = Path(raw).expanduser()
        return root if root.is_absolute() else _repo_root() / root
    return _repo_root() / ".cache" / "vllm_batch_audio"


def _audio_required() -> bool:
    return _truthy(os.environ.get("VLLM_BATCH_AUDIO_REQUIRED", "0"))


class AudioRequiredError(RuntimeError):
    """An explicitly required audio input could not be prepared."""


def _resolve_audio_wav(video_path: Path) -> Path | None:
    if not _batch_include_audio():
        return None
    if not _batch_extract_wav():
        return None
    try:
        if not _video_has_audio_stream(video_path):
            return None
        rate = _audio_sampling_rate()
        return _extract_wav_to_cache(video_path, _audio_cache_root(), rate)
    except (RuntimeError, OSError) as exc:
        if _audio_required():
            raise AudioRequiredError(str(exc)) from exc
        key = str(video_path.resolve())
        with _audio_fallback_warned_lock:
            first = key not in _audio_fallback_warned
            if first:
                _audio_fallback_warned.add(key)
        if first:
            print(
                f"[WARN] audio extract failed for {video_path.name}; "
                f"continuing video-only for this clip. ({exc})\n"
                "  Fix: pip install imageio-ffmpeg, use a full ffmpeg with AAC, "
                "or set VLLM_BATCH_FFMPEG. Set VLLM_BATCH_AUDIO_REQUIRED=1 to fail hard.",
                file=sys.stderr,
            )
        return None


def _load_jsonl(path: Path, *, recover_tail: bool = False) -> list[dict]:
    rows: list[dict] = []
    with path.open("rb") as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    if not recover_tail or line.endswith(b"\n"):
                        raise
                    print(f"warning: ignoring interrupted final record in {path}", file=sys.stderr)
    return rows


def _write_predictions(path: Path, done: dict[int, dict]) -> None:
    """Atomically compact the append-only results, retaining out-of-range rows."""
    tmp = path.with_suffix(".jsonl.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as stream:
            for idx in sorted(done):
                stream.write(json.dumps(done[idx], ensure_ascii=False) + "\n")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _user_text_with_media_tokens(message: str, *, with_audio: bool) -> str:
    if _is_qwen():
        return message
    video_token = os.environ.get("VLLM_VIDEO_TOKEN", "<video>")
    audio_token = os.environ.get("VLLM_AUDIO_TOKEN", "<so_embedding>")
    if with_audio:
        if _media_single_line():
            prefix = f"{video_token}{audio_token}"
        else:
            prefix = f"{video_token}\n{audio_token}\n"
    else:
        prefix = video_token
    if with_audio and message.startswith(prefix):
        return message
    if message.startswith(video_token):
        rest = message[len(video_token) :].lstrip("\n")
        return prefix + rest if rest else prefix + message
    if message.startswith(prefix):
        return message
    return prefix + message


def _payload(
    video: Path,
    message: str,
    max_tokens: int,
    model: str,
    audio_wav: Path | None = None,
) -> dict:
    use_embedded_audio = (
        _batch_include_audio() and audio_wav is None and not _batch_extract_wav()
    )
    with_audio = audio_wav is not None or use_embedded_audio
    user_text = _user_text_with_media_tokens(message, with_audio=with_audio)
    enable_thinking = os.environ.get("VLLM_CHAT_ENABLE_THINKING", "0").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    mm_kwargs: dict = {"use_audio_in_video": use_embedded_audio}
    if audio_wav is not None:
        # Separate audio_url; do not pass audio_kwargs (unsupported on this vLLM build).
        mm_kwargs["use_audio_in_video"] = False
    content: list[dict] = [
        {"type": "video_url", "video_url": {"url": video.as_uri()}},
    ]
    if audio_wav is not None:
        content.append({"type": "audio_url", "audio_url": {"url": audio_wav.as_uri()}})
    content.append({"type": "text", "text": user_text})
    payload: dict = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": float(os.environ.get("VLLM_CHAT_TEMPERATURE", "0")),
        "top_p": float(os.environ.get("VLLM_CHAT_TOP_P", "1")),
        "top_k": int(os.environ.get("VLLM_CHAT_TOP_K", "1")),
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "mm_processor_kwargs": mm_kwargs,
        "messages": [{"role": "user", "content": content}],
    }
    rep = os.environ.get("VLLM_CHAT_REPETITION_PENALTY", "").strip()
    if rep:
        payload["repetition_penalty"] = float(rep)
    if _is_qwen():
        if audio_wav is not None:
            raise ValueError("Qwen3.5 does not support audio")
        del payload["mm_processor_kwargs"]
    return payload


def _completion_text(body: bytes) -> str:
    parsed = json.loads(body)
    choices = parsed.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text") or "")
        return "".join(parts)
    return str(content or "")


def _one_request(base_url: str, payload: dict, timeout: float) -> tuple[bool, str, str]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
        if resp.status != 200:
            return False, "", f"HTTP {resp.status}"
        return True, _completion_text(body), ""
    except urllib.error.HTTPError as exc:
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
        except (OSError, http.client.HTTPException) as read_error:
            return False, "", f"HTTP {exc.code}: {read_error}"
        return False, "", f"HTTP {exc.code}: {err_body[:500]}"
    except urllib.error.URLError as exc:
        return False, "", str(exc.reason)
    except (OSError, http.client.HTTPException, ValueError) as exc:
        return False, "", str(exc)


def _run_row(
    idx: int,
    row: dict,
    video_root: str,
    base_url: str,
    model: str,
    max_tokens: int,
    timeout: float,
) -> tuple[int, dict | None, str]:
    question, ground_truth = _parse_qa(row)
    if not question:
        return idx, None, "empty question"
    video_rel = _video_rel(row)
    try:
        video_path = _resolve_video_path(row, video_root)
    except ValueError as exc:
        return idx, None, str(exc)
    if not video_path.is_file():
        return idx, None, f"video not found: {video_path}"

    audio_wav: Path | None = None
    if _batch_include_audio():
        audio_wav = _resolve_audio_wav(video_path)

    ok, raw, err = _one_request(
        base_url,
        _payload(video_path, question, max_tokens, model, audio_wav=audio_wav),
        timeout,
    )
    if not ok:
        return idx, None, err or "request failed"

    pred, reasoning_trace = split_thinking(raw)
    if not pred.strip():
        return idx, None, "empty response"
    conversations = row.get("conversation") or row.get("conversations")
    rec = to_record(
        row,
        pred,
        idx,
        ground_truth,
        conversations,
        reasoning_trace,
        video_rel=video_rel,
    )
    return idx, rec, ""


def main() -> int:
    cfg_path = _serve_config_path()
    cfg = _load_serve_scalars(cfg_path)
    base_url = _base_url(cfg)
    model = (
        os.environ.get("VLLM_CHAT_MODEL", "").strip()
        or cfg.get("served_model_name", "")
        or "nemotron_3_nano_omni"
    )

    jsonl_raw = os.environ.get("VLLM_BATCH_JSONL", "").strip()
    if not jsonl_raw:
        raise SystemExit("error: set VLLM_BATCH_JSONL to the input .jsonl path")
    jsonl_path = Path(jsonl_raw)
    if not jsonl_path.is_absolute():
        jsonl_path = _repo_root() / jsonl_path
    if not jsonl_path.is_file():
        raise SystemExit(f"error: JSONL not found: {jsonl_path}")

    video_root = os.environ.get("VLLM_BATCH_VIDEO_ROOT", "").strip()
    if not video_root:
        raise SystemExit("error: set VLLM_BATCH_VIDEO_ROOT (prefix for relative video paths)")
    video_root = str(Path(video_root).expanduser())

    out_raw = os.environ.get("VLLM_BATCH_OUTPUT_DIR", "").strip()
    if not out_raw:
        raise SystemExit("error: set VLLM_BATCH_OUTPUT_DIR (directory for predictions.jsonl)")
    out_dir = Path(out_raw)
    if not out_dir.is_absolute():
        out_dir = _repo_root() / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "predictions.jsonl"

    default_tokens = int(cfg.get("max_tokens") or 256) if _is_qwen() else 512
    max_tokens = _int_env("VLLM_BATCH_MAX_TOKENS", _int_env("VLLM_DEFAULT_MAX_TOKENS", default_tokens))
    timeout = float(os.environ.get("VLLM_BATCH_TIMEOUT", "600"))
    concurrency = _int_env("VLLM_BATCH_CONCURRENCY", 32)
    max_samples = _int_env("VLLM_BATCH_MAX_SAMPLES", 0)
    _batch_include_audio()  # Reject unsupported Qwen audio before sending requests.

    _check_health(base_url, timeout=30.0)

    rows = _load_jsonl(jsonl_path)
    if max_samples > 0:
        rows = rows[:max_samples]

    done: dict[int, dict] = {}
    if out_jsonl.is_file() and os.environ.get("VLLM_BATCH_RESUME", "1").strip().lower() not in {
        "0",
        "false",
        "no",
    }:
        for rec in _load_jsonl(out_jsonl, recover_tail=True):
            if rec.get("index") is not None:
                idx = int(rec["index"])
                if 0 <= idx < len(rows):
                    prediction = rec.get("prediction")
                    if (rec.get("inference_status") != "success"
                            or not isinstance(prediction, str) or not prediction.strip()):
                        continue
                    if not _same_input(rec, rows[idx], idx):
                        raise ValueError(
                            f"Resume input differs at index {idx}; use a new output directory "
                            "or VLLM_BATCH_RESUME=0 to intentionally replace these results."
                        )
                done[idx] = rec
        completed = sum(i in done for i in range(len(rows)))
        print(f"Resume: {completed} current rows already in {out_jsonl}")

    pending = [(i, row) for i, row in enumerate(rows) if i not in done]
    # Normalize an interrupted trailing append before writing any new records.
    _write_predictions(out_jsonl, done)
    if not pending:
        (out_dir / "batch_errors.txt").unlink(missing_ok=True)
        print(f"Nothing to do; {len(rows)} rows already complete.")
        return 0

    if _batch_include_audio():
        if _batch_extract_wav():
            audio_mode = f"extracted WAV @ {_audio_sampling_rate()} Hz → audio_url"
        else:
            audio_mode = "embedded use_audio_in_video (MP4)"
    else:
        audio_mode = "video-only"
    print(
        f"Batch vLLM: model={model} url={base_url}/v1 "
        f"rows={len(pending)}/{len(rows)} concurrency={concurrency} audio={audio_mode}"
    )

    errors: list[str] = []
    abort_error = None
    t0 = time.perf_counter()

    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = {
                pool.submit(
                    _run_row, idx, row, video_root, base_url, model, max_tokens, timeout
                ): idx
                for idx, row in pending
            }
            for n, fut in enumerate(as_completed(futures), start=1):
                try:
                    idx, rec, err = fut.result()
                except CancelledError:
                    continue
                except AudioRequiredError as exc:
                    abort_error = abort_error or exc
                    errors.append(f"index={futures[fut]}: {exc}")
                    # Stop queued work, but collect/persist all already-running results.
                    for remaining in futures:
                        remaining.cancel()
                    continue
                except (OSError, http.client.HTTPException) as exc:
                    idx, rec, err = futures[fut], None, str(exc)
                if rec is None:
                    errors.append(f"index={idx}: {err}")
                    continue
                done[idx] = rec
                # Persist each result once; compact/sort only at the end.
                with out_jsonl.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
                rid = rec.get("id", idx)
                print(f"[{n}/{len(pending)}] ok index={idx} id={rid}")
    finally:
        _write_predictions(out_jsonl, done)
        err_path = out_dir / "batch_errors.txt"
        if errors:
            err_path.write_text("\n".join(errors) + "\n", encoding="utf-8")
        else:
            err_path.unlink(missing_ok=True)

    if abort_error is not None:
        raise abort_error
    elapsed = time.perf_counter() - t0
    completed = sum(i in done for i in range(len(rows)))
    print(f"Wrote {completed}/{len(rows)} current rows to {out_jsonl} in {elapsed:.1f}s")

    if errors:
        print(f"warning: {len(errors)} failures (see {err_path})", file=sys.stderr)
    return int(completed < len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
