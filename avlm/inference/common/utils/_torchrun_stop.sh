#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Teardown for background torchrun (Ctrl+C / scancel TERM). Sourced by _torchrun_inference.sh.

_avlm_ptree_signal_descendants() {
  local sig="${1:?}" root="${2:?}" pid
  local -a queue=() kids=()
  mapfile -t queue < <(pgrep -P "${root}" 2>/dev/null || true)
  while ((${#queue[@]} > 0)); do
    pid="${queue[0]}"
    queue=("${queue[@]:1}")
    [[ -n "${pid}" ]] || continue
    kill "-${sig}" "${pid}" 2>/dev/null || true
    mapfile -t kids < <(pgrep -P "${pid}" 2>/dev/null || true)
    queue+=("${kids[@]}")
  done
}

_AVLM_TORCHRUN_USE_SETSID=0

_avlm_torchrun_alive() {
  local root="$1"
  if [[ "${_AVLM_TORCHRUN_USE_SETSID}" == "1" ]]; then
    kill -0 "-${root}" 2>/dev/null && return 0
    return 1
  fi
  kill -0 "${root}" 2>/dev/null && return 0
  pgrep -P "${root}" >/dev/null 2>&1
}

avlm_stop_process_tree() {
  local root="${1:?}" sig steps i
  _avlm_torchrun_alive "${root}" || return 0
  for sig in INT TERM KILL; do
    [[ "${sig}" == KILL ]] && echo "[WARN] torchrun pid ${root}: SIGKILL" >&2
    kill "-${sig}" "-${root}" 2>/dev/null || kill "-${sig}" "${root}" 2>/dev/null || true
    _avlm_ptree_signal_descendants "${sig}" "${root}"
    case "${sig}" in INT) steps=25 ;; TERM) steps=15 ;; *) steps=10 ;; esac
    for ((i = 0; i < steps; i++)); do
      _avlm_torchrun_alive "${root}" || return 0
      sleep 0.2
    done
  done
}

avlm_torchrun_bg() {
  if command -v setsid >/dev/null 2>&1; then
    _AVLM_TORCHRUN_USE_SETSID=1
    setsid torchrun "$@" &
  else
    _AVLM_TORCHRUN_USE_SETSID=0
    torchrun "$@" &
  fi
}

avlm_wait_torchrun_pids() {
  local -a roots=("$@")
  local handled=0 p

  _avlm_stop_roots() {
    for p in "${roots[@]}"; do
      avlm_stop_process_tree "${p}"
    done
    wait "${roots[@]}" 2>/dev/null || true
  }

  _avlm_on_interrupt() {
    (( handled )) && return
    handled=1
    trap '' INT TERM
    echo "[INFO] Stopping inference (${#roots[@]} torchrun job(s))..." >&2
    _avlm_stop_roots
    trap - INT TERM
    return 130
  }

  trap _avlm_on_interrupt INT TERM

  if ((${#roots[@]} == 1)); then
    wait "${roots[0]}"
  else
    local p
    for p in "${roots[@]}"; do
      if ! wait "${p}"; then
        _avlm_stop_roots
        trap - INT TERM
        return 1
      fi
    done
  fi

  local rc=$?
  trap - INT TERM
  if (( rc == 130 || rc == 143 || rc == 137 )); then
    return 130
  fi
  return "${rc}"
}
