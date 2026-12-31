# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Slurm allocation remaining time for graceful training exit."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import time
from datetime import datetime

logger = logging.getLogger(__name__)


def exit_mins_before_slurm_limit() -> float | None:
    """``EXIT_MINS_BEFORE_LIMIT`` env (minutes of Slurm time reserved before exit)."""
    raw = os.environ.get("EXIT_MINS_BEFORE_LIMIT", "").strip()
    if not raw:
        return None
    try:
        mins = float(raw)
    except (TypeError, ValueError):
        return None
    return mins if mins > 0 else None

_RUN_TIME_RE = re.compile(r"\bRunTime=([^\s]+)")
_TIME_LIMIT_RE = re.compile(r"\bTimeLimit=([^\s]+)")
_END_TIME_RE = re.compile(r"\bEndTime=([^\s]+)")


def _slurm_duration_to_seconds(text: str) -> int | None:
    text = (text or "").strip()
    if not text or text.upper() in {"UNLIMITED", "NOT_SET", "NONE", "N/A", "INVALID"}:
        return None
    days = 0
    if "-" in text:
        days_part, rest = text.split("-", 1)
        try:
            days = int(days_part)
        except ValueError:
            return None
        text = rest
    parts = text.split(":")
    try:
        if len(parts) == 3:
            hours, minutes, secs = (int(p) for p in parts)
            return days * 86_400 + hours * 3_600 + minutes * 60 + secs
        if len(parts) == 2:
            minutes, secs = (int(p) for p in parts)
            return days * 86_400 + minutes * 60 + secs
        if len(parts) == 1 and parts[0].isdigit():
            return days * 86_400 + int(parts[0]) * 60
    except ValueError:
        return None
    return None


def _remaining_from_scontrol_end_time(stdout: str) -> int | None:
    match = _END_TIME_RE.search(stdout)
    if not match:
        return None
    end_epoch = _parse_slurm_end_time(match.group(1))
    if end_epoch is None:
        return None
    return max(0, end_epoch - int(time.time()))


def _parse_slurm_end_time(text: str) -> int | None:
    end_text = (text or "").strip()
    if not end_text or end_text.upper() in {"NONE", "UNKNOWN", "N/A"}:
        return None
    try:
        return int(datetime.strptime(end_text, "%Y-%m-%dT%H:%M:%S").timestamp())
    except ValueError:
        return None


def _timelimit_to_seconds(raw: str) -> int | None:
    raw = (raw or "").strip()
    if not raw:
        return None
    if raw.isdigit():
        return int(raw) * 60
    return _slurm_duration_to_seconds(raw)


def _remaining_from_env_end_time() -> int | None:
    end_epoch = _parse_slurm_end_time(os.environ.get("SLURM_JOB_END_TIME", ""))
    if end_epoch is None:
        return None
    return max(0, end_epoch - int(time.time()))


def _remaining_from_slurm_env() -> int | None:
    start_s = os.environ.get("SLURM_JOB_START_TIME")
    limit_raw = os.environ.get("SLURM_TIMELIMIT")
    if not start_s or not limit_raw:
        return None
    try:
        job_start = int(start_s)
    except ValueError:
        return None
    limit_seconds = _timelimit_to_seconds(str(limit_raw))
    if limit_seconds is None:
        return None
    return max(0, job_start + limit_seconds - int(time.time()))


def slurm_job_remaining_seconds() -> int | None:
    """Seconds left in the current Slurm allocation, or None if not in Slurm / unknown.

    The limit clock starts when the job enters RUNNING (batch start), not at the first
    training step. ``RunTime`` and ``SLURM_JOB_START_TIME`` reflect that allocation start,
    so container bring-up, model load, and warmup all count toward the 4h.
    """
    end_remaining = _remaining_from_env_end_time()
    if end_remaining is not None:
        return end_remaining

    job_id = os.environ.get("SLURM_JOB_ID")
    scontrol = shutil.which("scontrol")
    if job_id and scontrol:
        try:
            proc = subprocess.run(
                [scontrol, "show", "job", job_id, "-o"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                run_m = _RUN_TIME_RE.search(proc.stdout)
                limit_m = _TIME_LIMIT_RE.search(proc.stdout)
                if run_m and limit_m:
                    limit_s = _slurm_duration_to_seconds(limit_m.group(1))
                    run_s = _slurm_duration_to_seconds(run_m.group(1))
                    if limit_s is not None and run_s is not None:
                        return max(0, limit_s - run_s)
                end_remaining = _remaining_from_scontrol_end_time(proc.stdout)
                if end_remaining is not None:
                    return end_remaining
        except (OSError, subprocess.SubprocessError) as exc:
            logger.debug("scontrol remaining time failed: %s", exc)

    return _remaining_from_slurm_env()
