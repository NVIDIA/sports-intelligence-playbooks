#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Launch run_inference.py with torchrun, including multi-replica-per-node (Super-VL).
#
# Environment:
#   MODEL_REPLICAS_PER_NODE  default 1; each replica uses GPUS_PER_NODE / replicas GPUs
#   GPUS_PER_NODE            required when MODEL_REPLICAS_PER_NODE > 1
#   NPROC_PER_NODE           used only when MODEL_REPLICAS_PER_NODE=1
#   SLURM_NNODES, SLURM_PROCID, MASTER_ADDR, MASTER_PORT  multi-node sbatch
#
# Usage: avlm_torchrun_run_inference /path/to/run_inference.py [run_inference.py args...]

_TORCHRUN_UTILS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_torchrun_stop.sh
source "${_TORCHRUN_UTILS_DIR}/_torchrun_stop.sh"

avlm_torchrun_run_inference() {
  local run_py="${1:?run_inference.py path required}"
  shift

  local model_replicas="${MODEL_REPLICAS_PER_NODE:-1}"
  local gpus_per_node="${GPUS_PER_NODE:-}"
  local slurm_nnodes="${SLURM_NNODES:-1}"
  local slurm_procid="${SLURM_PROCID:-0}"
  local nproc_per_node="${NPROC_PER_NODE:-1}"
  local master_addr="${MASTER_ADDR:-127.0.0.1}"
  local master_port="${MASTER_PORT:-29500}"

  if [[ "${model_replicas}" == "1" ]]; then
    local -a torchrun_args=()
    if [[ -n "${SLURM_JOB_ID:-}" ]]; then
      torchrun_args=(
        --nnodes="${slurm_nnodes}"
        --nproc_per_node="${nproc_per_node}"
        --node_rank="${slurm_procid}"
        --master_addr="${master_addr}"
        --master_port="${master_port}"
      )
    else
      torchrun_args=(--nproc_per_node="${nproc_per_node}")
    fi
    avlm_torchrun_bg "${torchrun_args[@]}" "${run_py}" "$@"
    avlm_wait_torchrun_pids "$!"
    return $?
  fi

  if [[ -z "${gpus_per_node}" ]]; then
    echo "error: GPUS_PER_NODE must be set when MODEL_REPLICAS_PER_NODE > 1" >&2
    return 2
  fi
  if ! [[ "${model_replicas}" =~ ^[1-9][0-9]*$ ]] || ((gpus_per_node % model_replicas != 0)); then
    echo "error: MODEL_REPLICAS_PER_NODE must divide GPUS_PER_NODE evenly" >&2
    return 2
  fi

  local gpus_per_replica=$((gpus_per_node / model_replicas))
  local total_nnodes=$((slurm_nnodes * model_replicas))
  local base_rank=$((slurm_procid * model_replicas))
  local -a pids=()
  local replica first_gpu last_gpu replica_devices global_node_rank

  for ((replica = 0; replica < model_replicas; replica++)); do
    first_gpu=$((replica * gpus_per_replica))
    last_gpu=$((first_gpu + gpus_per_replica - 1))
    replica_devices="$(seq -s, "${first_gpu}" "${last_gpu}")"
    global_node_rank=$((base_rank + replica))
    echo "[INFO] slurm node ${slurm_procid}/${slurm_nnodes} replica ${replica}/${model_replicas}: node_rank=${global_node_rank}/${total_nnodes} CUDA_VISIBLE_DEVICES=${replica_devices}"
    CUDA_VISIBLE_DEVICES="${replica_devices}" \
      avlm_torchrun_bg \
        --nnodes="${total_nnodes}" \
        --nproc_per_node=1 \
        --node_rank="${global_node_rank}" \
        --master_addr="${master_addr}" \
        --master_port="${master_port}" \
        "${run_py}" "$@"
    pids+=("$!")
  done

  avlm_wait_torchrun_pids "${pids[@]}"
  return $?
}
