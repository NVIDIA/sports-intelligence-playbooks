#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Slurm batch script: containerized multi-node AutoModel inference.

#SBATCH -t 4:00:00
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --overcommit

set -euo pipefail

export MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
export MASTER_PORT="${MASTER_PORT:-29500}"

: "${REPO_ROOT:?REPO_ROOT must be set}"
: "${LOGS_DIR:?LOGS_DIR must be set}"
: "${CONTAINER_IMAGE:?CONTAINER_IMAGE must be set}"
: "${CONTAINER_MOUNTS:?CONTAINER_MOUNTS must be set}"
: "${NPROC_PER_NODE:?NPROC_PER_NODE must be set}"
: "${INFERENCE_CONFIG:?INFERENCE_CONFIG must be set}"

LOG_FILE="${LOGS_DIR}/${SLURM_JOB_NAME}_${SLURM_JOB_ID}_$(date +%Y%m%d-%H%M%S).log"

echo "============================================"
echo "SLURM Job Info"
echo "============================================"
echo "SLURM_JOB_ID       = ${SLURM_JOB_ID}"
echo "SLURM_JOB_NODELIST = ${SLURM_JOB_NODELIST}"
echo "SLURM_NNODES       = ${SLURM_NNODES}"
echo "GPUS_PER_NODE      = ${GPUS_PER_NODE:-unset}"
echo "MODEL_REPLICAS_PER_NODE = ${MODEL_REPLICAS_PER_NODE:-1}"
echo "NPROC_PER_NODE     = ${NPROC_PER_NODE}"
echo "MASTER_ADDR        = ${MASTER_ADDR}"
echo "MASTER_PORT        = ${MASTER_PORT}"
echo "REPO_ROOT          = ${REPO_ROOT}"
echo "LOGS_DIR           = ${LOGS_DIR}"
echo "============================================"

srun --nodes="${SLURM_NNODES}" \
  --ntasks="${SLURM_NNODES}" \
  --ntasks-per-node=1 \
  -l \
  --container-image="${CONTAINER_IMAGE}" \
  --container-mounts="${CONTAINER_MOUNTS}" \
  --container-workdir="${AVLM_BASE_REPO_ROOT:-${REPO_ROOT}}" \
  bash -c '
    set -euo pipefail

    export LD_LIBRARY_PATH=/opt/hpcx/ucx/lib:${LD_LIBRARY_PATH:-}
    export TMPDIR=/tmp TEMP=/tmp TMP=/tmp
    export PYTHONUNBUFFERED=1
    export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
    export HF_ENABLE_PARALLEL_LOADING="${HF_ENABLE_PARALLEL_LOADING:-true}"
    export HF_PARALLEL_LOADING_WORKERS="${HF_PARALLEL_LOADING_WORKERS:-2}"
    export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
    export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
    export LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
    export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
    export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
    # High-resolution video prefill is one large allocation; avoids fragmentation OOM.
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

    if [[ -f "${REPO_ROOT}/avlm/utils/_source_params.sh" ]]; then
      # shellcheck source=/dev/null
      source "${REPO_ROOT}/avlm/utils/_source_params.sh"
      # Use the container nemo_automodel source + /opt/venv env (same as training).
      if resolve_automodel_code_root; then
        export PYTHONPATH="${AUTOMODEL_CODE_ROOT}:${PYTHONPATH:-}"
      else
        echo "[WARN] nemo_automodel resolve failed; AUTOMODEL_CODE_ROOT not set" >&2
      fi
      ensure_inference_vlm_deps || echo "[WARN] VLM python deps install skipped or failed" >&2
    fi

    infer_args=(
      --config "${INFERENCE_CONFIG}"
    )

    [[ -n "${MAX_INFERENCE_SAMPLES:-}" ]] && infer_args+=(--max-inference-samples "${MAX_INFERENCE_SAMPLES}")
    [[ -n "${MAX_INFERENCE_SAMPLES_SEED:-}" ]] && infer_args+=(--max-inference-samples-seed "${MAX_INFERENCE_SAMPLES_SEED}")
    [[ -n "${INFERENCE_NAME_OVERRIDE:-}" ]] && infer_args+=(--inference-name "${INFERENCE_NAME_OVERRIDE}")
    [[ -n "${BASE_OUTPUT_DIR_OVERRIDE:-}" ]] && infer_args+=(--base-output-dir "${BASE_OUTPUT_DIR_OVERRIDE}")
    [[ -n "${DATA_PATH_OVERRIDE:-}" ]] && infer_args+=(--data-path "${DATA_PATH_OVERRIDE}")
    [[ -n "${MODEL_PATH_OVERRIDE:-}" && "${MODEL_PATH_OVERRIDE}" != "null" ]] && infer_args+=(--model-path "${MODEL_PATH_OVERRIDE}")
    [[ -n "${ADAPTER_PATH_OVERRIDE:-}" && "${ADAPTER_PATH_OVERRIDE}" != "null" ]] && infer_args+=(--adapter-path "${ADAPTER_PATH_OVERRIDE}")
    [[ "${RESUME_OVERRIDE:-0}" == "1" || "${RESUME_OVERRIDE:-0}" == "true" || "${RESUME_OVERRIDE:-0}" == "True" || "${RESUME_OVERRIDE:-0}" == "TRUE" ]] && infer_args+=(--resume)

    # shellcheck source=/dev/null
    source "${REPO_ROOT}/avlm/inference/common/utils/_torchrun_inference.sh"
    avlm_torchrun_run_inference \
      "${REPO_ROOT}/avlm/inference/common/run_inference.py" \
      "${infer_args[@]}"
  ' &> "${LOG_FILE}"
