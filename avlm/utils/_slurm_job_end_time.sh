#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Pyxis containers often lack scontrol; read EndTime on the batch host and export for training.

export_slurm_job_end_time_from_host() {
  SLURM_JOB_END_TIME=""
  if command -v scontrol &>/dev/null && [[ -n "${SLURM_JOB_ID:-}" ]]; then
    local _job_show
    _job_show="$(scontrol show job "${SLURM_JOB_ID}" -o 2>/dev/null || true)"
    if [[ -n "${_job_show}" ]]; then
      SLURM_JOB_END_TIME="$(printf '%s' "${_job_show}" | sed -n 's/.*EndTime=\([^ ]*\).*/\1/p' | head -n 1)"
      if [[ "${SLURM_JOB_END_TIME}" == "None" || "${SLURM_JOB_END_TIME}" == "N/A" ]]; then
        SLURM_JOB_END_TIME=""
      fi
    fi
  fi
  export SLURM_JOB_END_TIME
}
