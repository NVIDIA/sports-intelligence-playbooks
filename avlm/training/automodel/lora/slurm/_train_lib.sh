# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Shared VLM LoRA launch (NeMo AutoModel). Sourced by interactive/train_interactive.sh and sbatch/srun.sh.

# shellcheck shell=bash
[[ -n "${_TRAIN_LIB_LOADED:-}" && $(type -t lora_train 2>/dev/null) == function ]] && return 0
_TRAIN_LIB_LOADED=1

_LORA_LIB_DIR="$(cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../_train_common.sh
source "${_LORA_LIB_DIR}/../../_train_common.sh"

# Load training knobs from the NeMo recipe YAML (always; not overridable from launch_local.yaml).
lora_load_recipe_env() {
  local recipe_yaml="${1:?recipe YAML path required}"
  local _py _yaml_params _recipe_tp=1 _recipe_pp=1 _recipe_cp=1
  if [[ $(type -t apply_yaml_exports_preserving_cli 2>/dev/null) != function ]]; then
    # shellcheck source=../../../../utils/_source_params.sh
    source "${_LORA_LIB_DIR}/../../../../utils/_source_params.sh"
  fi
  if [[ $(type -t training_cli_commit_recipe_overrides 2>/dev/null) == function ]]; then
    training_cli_commit_recipe_overrides
  fi
  if [[ $(type -t training_cli_pin_slurm_recipe_env 2>/dev/null) == function ]]; then
    training_cli_pin_slurm_recipe_env
  fi
  _py=/opt/venv/bin/python3
  [[ -x "${_py}" ]] || _py=$(command -v python3)
  _yaml_params="$("${_py}" "${_LORA_LIB_DIR}/../../../../utils/_load_params_yaml.py" "${recipe_yaml}" \
    _recipe_tp=distributed.tp_size \
    _recipe_pp=distributed.pp_size \
    _recipe_cp=distributed.cp_size \
    EP=distributed.ep_size \
    GLOBAL_BATCH_SIZE=step_scheduler.global_batch_size \
    LOCAL_BATCH_SIZE=step_scheduler.local_batch_size \
    USE_SEQUENCE_PACKING=dataloader.use_sequence_packing \
    PACK_SIZE=dataloader.packed_sequence.pack_size \
    GC_EVERY_STEPS=step_scheduler.gc_every_steps \
    CKPT_EVERY_STEPS=step_scheduler.ckpt_every_steps \
    VAL_EVERY_STEPS=step_scheduler.val_every_steps \
    DISPATCHER=model.backend.dispatcher \
    COLLATE_MAX_LENGTH=dataloader.collate_fn.max_length \
    MAX_VIDEO_FRAMES=dataset.max_video_frames \
    VAL_SAMPLE_RATIO=validation_dataset.sample_ratio \
    LOSS_FN_TARGET=loss_fn._target_ \
    "${INFERENCE_VALIDATION_YAML_SELECTOR_ARGS[@]}")"
  apply_yaml_exports_preserving_cli "${_yaml_params}"
  inference_validation_apply_defaults
  finalize_wandb_mode_env "${recipe_yaml}"
  if [[ "${_recipe_tp}" != "${AUTOMODEL_NEMOTRON_OMNI_PARALLELISM[tp]}" ||
        "${_recipe_pp}" != "${AUTOMODEL_NEMOTRON_OMNI_PARALLELISM[pp]}" ||
        "${_recipe_cp}" != "${AUTOMODEL_NEMOTRON_OMNI_PARALLELISM[cp]}" ]]; then
    echo "error: Nemotron Omni AutoModel requires TP=${AUTOMODEL_NEMOTRON_OMNI_PARALLELISM[tp]}, PP=${AUTOMODEL_NEMOTRON_OMNI_PARALLELISM[pp]}, CP=${AUTOMODEL_NEMOTRON_OMNI_PARALLELISM[cp]} (recipe has TP=${_recipe_tp}, PP=${_recipe_pp}, CP=${_recipe_cp})" >&2
    return 1
  fi
  : "${EP:?distributed.ep_size missing in ${recipe_yaml}}"
  : "${GLOBAL_BATCH_SIZE:?step_scheduler.global_batch_size missing in ${recipe_yaml}}"
  : "${USE_SEQUENCE_PACKING:?dataloader.use_sequence_packing missing in ${recipe_yaml}}"
  training_normalize_bool USE_SEQUENCE_PACKING
  : "${GC_EVERY_STEPS:?step_scheduler.gc_every_steps missing in ${recipe_yaml}}"
  : "${CKPT_EVERY_STEPS:?step_scheduler.ckpt_every_steps missing in ${recipe_yaml}}"
  : "${VAL_EVERY_STEPS:?step_scheduler.val_every_steps missing in ${recipe_yaml}}"
  : "${DISPATCHER:?model.backend.dispatcher missing in ${recipe_yaml}}"
  : "${VAL_SAMPLE_RATIO:?validation_dataset.sample_ratio missing in ${recipe_yaml}}"
  : "${MAX_VIDEO_FRAMES:?dataset.max_video_frames missing in ${recipe_yaml}}"
  if [[ "${USE_SEQUENCE_PACKING}" == "1" ]]; then
    : "${PACK_SIZE:?dataloader.packed_sequence.pack_size missing in ${recipe_yaml} (required when use_sequence_packing: true)}"
  else
    : "${COLLATE_MAX_LENGTH:?dataloader.collate_fn.max_length missing in ${recipe_yaml} (required when use_sequence_packing: false)}"
  fi
  export VAL_SAMPLE_RATIO USE_SEQUENCE_PACKING PACK_SIZE GC_EVERY_STEPS CKPT_EVERY_STEPS VAL_EVERY_STEPS
  export DISPATCHER COLLATE_MAX_LENGTH MAX_VIDEO_FRAMES LOSS_FN_TARGET
}

lora_validate_parallelism_layout() {
  local nodes="${1:?nodes required}"
  local gpus_per_node="${2:?gpus_per_node required}"
  local _world=$((nodes * gpus_per_node))
  local _tp="${AUTOMODEL_NEMOTRON_OMNI_PARALLELISM[tp]}"
  local _pp="${AUTOMODEL_NEMOTRON_OMNI_PARALLELISM[pp]}"
  local _cp="${AUTOMODEL_NEMOTRON_OMNI_PARALLELISM[cp]}"
  local _non_pp=$((_world / _pp))

  if [[ -n "${TP:-}" && "${TP}" != "${_tp}" ]]; then
    echo "warn: TP=${TP} requested but Nemotron Omni AutoModel only supports TP=${_tp}" >&2
  fi
  if ((EP > 8)); then
    echo "warn: EP=${EP} > 8 needs DeepEP NVSHMEM (Hopper+); pre-hopper A100 wheels require EP≤8" >&2
  fi
  if ((_non_pp % EP != 0)); then
    echo "error: EP=${EP} must divide non_pp=${_non_pp} (nodes=${nodes}, GPUs/node=${gpus_per_node}, PP=${_pp})" >&2
    exit 1
  fi
  if ((_world % (_tp * _cp * _pp) != 0)); then
    echo "error: world_size=${_world} must be divisible by TP×PP×CP (${_tp}×${_pp}×${_cp})" >&2
    exit 1
  fi
}

lora_resolve_output_dirs() {
  local _nodes="${SLURM_NNODES:-${num_nodes:-1}}"
  local _gpus="${NPROC_PER_NODE:-${GPUS_PER_NODE:?GPUS_PER_NODE must be set}}"
  lora_validate_parallelism_layout "${_nodes}" "${_gpus}"
  : "${MODEL_NAME:?Set MODEL_NAME in launch_local.yaml}"
  local _layout_nodes="${SLURM_NNODES:-${num_nodes:-1}}"
  export CKPT_LAYOUT_TAG="${CKPT_LAYOUT_TAG:-n${_layout_nodes}_tp${AUTOMODEL_NEMOTRON_OMNI_PARALLELISM[tp]}_pp${AUTOMODEL_NEMOTRON_OMNI_PARALLELISM[pp]}_ep${EP}}"
  export OUTPUT_BASE="${OUTPUT_BASE:-${_LORA_LIB_DIR}/outputs}"
  export OUTPUT="${OUTPUT:-${OUTPUT_BASE}/${MODEL_NAME}}"
  export CHECKPOINT_DIR="${CHECKPOINT_DIR:-${OUTPUT}/checkpoints_${CKPT_LAYOUT_TAG}}"
  export WANDB_DIR="${WANDB_DIR:-${OUTPUT}/wandb}"
  mkdir -p "${OUTPUT}" "${CHECKPOINT_DIR}"
  [[ "${WANDB_MODE:-disabled}" == "disabled" ]] || mkdir -p "${WANDB_DIR}"
  echo "info: checkpoint_dir=${CHECKPOINT_DIR}" >&2
}

lora_launch_automodel() {
  local -a _torchrun_args=(--nproc_per_node="${NPROC_PER_NODE}")
  local _automodel_bin _rdzv_id

  _automodel_bin="$(command -v automodel)"
  if [[ "${SLURM_NNODES:-1}" -gt 1 ]]; then
    : "${MASTER_ADDR:?MASTER_ADDR must be set for multi-node Slurm}"
    export MASTER_PORT="${MASTER_PORT:-29500}"
    _rdzv_id="${SLURM_JOB_ID:-${RDZV_ID:-lora_train}}"
    _torchrun_args+=(
      --nnodes="${SLURM_NNODES}"
      --rdzv_backend=c10d
      --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}"
      --rdzv_id="${_rdzv_id}"
    )
    echo "info: torchrun → automodel (${_automodel_bin}) nnodes=${SLURM_NNODES} nproc_per_node=${NPROC_PER_NODE} rdzv=${MASTER_ADDR}:${MASTER_PORT}" >&2
  else
    _torchrun_args+=(--nnodes=1)
    echo "info: torchrun → automodel (${_automodel_bin}) nproc_per_node=${NPROC_PER_NODE}" >&2
  fi

  train_run_with_interrupt torchrun "${_torchrun_args[@]}" \
    "${_automodel_bin}" \
    "${CONFIG_YAML}" \
    --nproc-per-node "${NPROC_PER_NODE}" \
    "${_extra_args[@]}"
}

lora_train() {
  training_require_config_path
  : "${NPROC_PER_NODE:?NPROC_PER_NODE must be set}"
  : "${GPUS_PER_NODE:?GPUS_PER_NODE must be set}"
  _TRAIN_SCRIPT_DIR="${_LORA_LIB_DIR}"
  # shellcheck source=../../../../utils/_train_env.sh
  source "${_LORA_LIB_DIR}/../../../../utils/_train_env.sh"

  lora_load_recipe_env "${CONFIG_YAML}"
  ensure_vlm_training_deps
  _train_prepare_deepep

  automodel_export_cpu_memory_env
  lora_resolve_output_dirs
  automodel_print_batch_layout cluster

  local -a _extra_args=(
    --step_scheduler.global_batch_size="${GLOBAL_BATCH_SIZE}"
    --dataset.max_video_frames="${MAX_VIDEO_FRAMES}"
    --validation_dataset.max_video_frames="${MAX_VIDEO_FRAMES}"
  )
  training_append_dataloader_mode_args _extra_args
  training_append_automodel_step_scheduler_args _extra_args always
  training_append_automodel_optional_cli_args _extra_args
  automodel_log_dataloader_mode 0
  automodel_log_loss_fn_mode
  cd "${AUTOMODEL_CODE_ROOT}"

  if [[ "${NPROC_PER_NODE}" -gt 1 ]] || [[ "${SLURM_NNODES:-1}" -gt 1 ]]; then
    lora_launch_automodel
    return $?
  fi

  automodel "${CONFIG_YAML}" --nproc-per-node "${NPROC_PER_NODE}" "${_extra_args[@]}"
}

lora_init_launch() {
  local _mode_dir="${1:?mode dir required}"
  local _launch_kind="${2:-interactive}"

  export CLUSTER_PARAMS="${CLUSTER_PARAMS:-${_mode_dir}/launch_local.yaml}"
  [[ "${CLUSTER_PARAMS}" == /* ]] || CLUSTER_PARAMS="${_mode_dir}/${CLUSTER_PARAMS#"${_mode_dir}"/}"
  export CLUSTER_PARAMS
  # shellcheck source=../../../../utils/_source_params.sh
  source "${_mode_dir}/../../../../utils/_source_params.sh"
  if [[ "${_launch_kind}" == "interactive" ]]; then
    # Capture command-prefix overrides (MODEL_NAME=foo bash train_interactive.sh) before
    # dropping inherited exports from the long-lived interactive shell.
    training_cli_commit_env_overrides "${_mode_dir}" "${SBATCH_CLI_OVERRIDE_KEYS[@]}" "${SBATCH_ENV_ONLY_KEYS[@]}"
    unset MODEL_NAME CONFIG_YAML CONFIG_YAML_REL OUTPUT CHECKPOINT_DIR WANDB_DIR CKPT_LAYOUT_TAG
    unset AUTOMODEL_CODE_ROOT AUTOMODEL_GIT_BOOTSTRAP AUTOMODEL_GIT_REF AUTOMODEL_GIT_DIR AUTOMODEL_SUPER_VL_REGISTRY_PATCH HF_HUB_OFFLINE
    unset '_AVLM_BASHRC_FALLBACK[MODEL_NAME]' 2>/dev/null || true
    # Do not clear CONFIG_YAML* bashrc here; apply_yaml_exports_preserving_cli needs it after launch YAML reload.
  else
    training_cli_commit_env_overrides "${_mode_dir}" "${SBATCH_CLI_OVERRIDE_KEYS[@]}" "${SBATCH_ENV_ONLY_KEYS[@]}"
  fi
  source_cluster_params "${_mode_dir}"
  training_reconcile_config_yaml_after_cli_overrides

  training_require_config_path
  : "${MODEL_NAME:?Set MODEL_NAME in launch_local.yaml}"
  : "${GPUS_PER_NODE:?Set GPUS_PER_NODE in launch_local.yaml}"
  export NPROC_PER_NODE="${NPROC_PER_NODE:-${GPUS_PER_NODE}}"

  if [[ "${_launch_kind}" == "interactive" ]]; then
    export num_nodes=1
    export RUN_TIMESTAMP="${RUN_TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"
    export WANDB_NAME="${WANDB_NAME:-${MODEL_NAME}_${RUN_TIMESTAMP}}"
    WANDB_OVERRIDES=()
    [[ -n "${WANDB_NAME:-}" ]] && WANDB_OVERRIDES+=(--wandb.name="${WANDB_NAME}")
    [[ -n "${WANDB_RUN_ID:-}" ]] && WANDB_OVERRIDES+=(--wandb.id="${WANDB_RUN_ID}")
    [[ -n "${WANDB_RESUME:-}" ]] && WANDB_OVERRIDES+=(--wandb.resume="${WANDB_RESUME}")
    export TRAIN_LAUNCH_KIND=interactive
  else
    if [[ "${SLURM_NNODES:-0}" -gt 0 ]]; then
      export num_nodes="${SLURM_NNODES}"
    else
      export num_nodes=1
    fi
    WANDB_OVERRIDES=()
    [[ -n "${WANDB_NAME:-}" ]] && WANDB_OVERRIDES+=(--wandb.name="${WANDB_NAME}")
    [[ -n "${WANDB_RUN_ID:-}" ]] && WANDB_OVERRIDES+=(--wandb.id="${WANDB_RUN_ID}")
    [[ -n "${WANDB_RESUME:-}" ]] && WANDB_OVERRIDES+=(--wandb.resume="${WANDB_RESUME}")
    export TRAIN_LAUNCH_KIND=batch
  fi
  export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
}
