# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import decord

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None  # type: ignore[misc, assignment]


def _video_key(row):
    video = row.get("video-sound") or row.get("video")
    if isinstance(video, str):
        return video

    for message in row.get("conversation") or []:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict) or item.get("type") != "video":
                continue
            for key in ("video", "path"):
                video = item.get(key)
                if isinstance(video, str):
                    return video

    return None


def _worker_init() -> None:
    decord.bridge.set_bridge("native")


def _read_video_metadata(args):
    video_key, video_root = args
    video_path = video_key if os.path.isabs(video_key) else os.path.join(video_root, video_key)

    video_reader = decord.VideoReader(video_path, num_threads=1)
    try:
        total_frames = len(video_reader)
        fps = float(video_reader.get_avg_fps())
        duration = total_frames / max(fps, 1e-6)
        if total_frames > 0:
            frame = video_reader[0].asnumpy()
            height, width = int(frame.shape[0]), int(frame.shape[1])
        else:
            height, width = 0, 0
    finally:
        del video_reader
    return video_key, [duration, total_frames, fps, height, width]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", required=True)
    parser.add_argument("--video_root", required=True)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    source_path = Path(args.dataset_path)
    output_dir = Path(args.output_dir) if args.output_dir else source_path.parent
    output_path = output_dir / f"{source_path.stem}_video_metadata.json"

    video_keys = []
    seen = set()
    with source_path.open("r", encoding="utf-8") as jsonl_file:
        lines = jsonl_file
        if tqdm is not None:
            lines = tqdm(lines, desc="Scanning JSONL", unit=" lines", file=sys.stderr)
        for line in lines:
            row = json.loads(line)
            video_key = _video_key(row)
            if video_key is None or video_key in seen:
                continue
            seen.add(video_key)
            video_keys.append(video_key)

    work = [(video_key, args.video_root) for video_key in video_keys]
    workers = args.workers

    if workers is None or workers <= 1:
        iterable = work
        if tqdm is not None:
            iterable = tqdm(work, desc="Reading videos", unit=" video", file=sys.stderr)
        items = [_read_video_metadata(item) for item in iterable]
    else:
        workers = min(workers, len(work))
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers, initializer=_worker_init) as pool:
            results = pool.imap_unordered(_read_video_metadata, work, chunksize=1)
            if tqdm is not None:
                items = list(
                    tqdm(
                        results,
                        total=len(work),
                        desc="Reading videos",
                        unit=" video",
                        file=sys.stderr,
                    )
                )
            else:
                items = list(results)

    output_dir.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as metadata_file:
        json.dump(dict(items), metadata_file)
    print(f"Wrote {len(items)} videos to {output_path}")


if __name__ == "__main__":
    main()