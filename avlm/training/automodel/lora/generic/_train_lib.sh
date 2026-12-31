# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Generic AutoModel LoRA launcher helpers.

# shellcheck shell=bash
[[ -n "${_LORA_GENERIC_TRAIN_LIB_LOADED:-}" && $(type -t lora_generic_train 2>/dev/null) == function ]] && return 0
_LORA_GENERIC_TRAIN_LIB_LOADED=1

_LORA_GENERIC_LIB_DIR="$(cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_AVLM_UTILS_DIR="$(cd -- "${_LORA_GENERIC_LIB_DIR}/../../../../utils" && pwd)"
# shellcheck source=../../_train_common.sh
source "${_LORA_GENERIC_LIB_DIR}/../../_train_common.sh"

lora_generic_load_recipe_env() {
  local recipe_yaml="${1:?recipe YAML path required}"
  local _py _yaml_params _recipe_tp=1 _recipe_pp=1 _recipe_cp=1
  if [[ $(type -t apply_yaml_exports_preserving_cli 2>/dev/null) != function ]]; then
    # shellcheck source=../../../../utils/_source_params.sh
    source "${_AVLM_UTILS_DIR}/_source_params.sh"
  fi
  if [[ $(type -t training_cli_commit_recipe_overrides 2>/dev/null) == function ]]; then
    training_cli_commit_recipe_overrides
  fi
  if [[ $(type -t training_cli_pin_slurm_recipe_env 2>/dev/null) == function ]]; then
    training_cli_pin_slurm_recipe_env
  fi
  _py=/opt/venv/bin/python3
  [[ -x "${_py}" ]] || _py=$(command -v python3)
  _yaml_params="$("${_py}" "${_AVLM_UTILS_DIR}/_load_params_yaml.py" "${recipe_yaml}" \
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
    LOSS_FN_TARGET=loss_fn._target_)"
  apply_yaml_exports_preserving_cli "${_yaml_params}"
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

lora_generic_validate_parallelism_layout() {
  local num_gpus="${1:?num_gpus required}"
  local _world="${num_gpus}"
  local _tp="${AUTOMODEL_NEMOTRON_OMNI_PARALLELISM[tp]}"
  local _pp="${AUTOMODEL_NEMOTRON_OMNI_PARALLELISM[pp]}"
  local _cp="${AUTOMODEL_NEMOTRON_OMNI_PARALLELISM[cp]}"
  local _non_pp=$((_world / _pp))

  if [[ -n "${TP:-}" && "${TP}" != "${_tp}" ]]; then
    echo "warn: TP=${TP} requested but Nemotron Omni AutoModel only supports TP=${_tp}" >&2
  fi
  if ((EP > num_gpus)); then
    echo "error: recipe EP=${EP} exceeds visible GPUs (${num_gpus})" >&2
    echo "hint: recipe requires EP=${EP} GPUs; only ${num_gpus} visible — use an ${EP}-GPU node or lower EP in the recipe" >&2
    exit 1
  fi
  if ((EP > 8)); then
    echo "warn: EP=${EP} > 8 needs DeepEP NVSHMEM (Hopper+); pre-hopper A100 wheels require EP≤8" >&2
  fi
  if ((_non_pp % EP != 0)); then
    echo "error: EP=${EP} must divide non_pp=${_non_pp} (GPUs=${num_gpus}, PP=${_pp})" >&2
    exit 1
  fi
  if ((_world % (_tp * _cp * _pp) != 0)); then
    echo "error: world_size=${_world} must be divisible by TP×PP×CP (${_tp}×${_pp}×${_cp})" >&2
    exit 1
  fi
}

lora_generic_resolve_output_dirs() {
  lora_generic_validate_parallelism_layout "${NPROC_PER_NODE}"
  : "${MODEL_NAME:?Set MODEL_NAME in launch_local.yaml}"
  export CKPT_LAYOUT_TAG="${CKPT_LAYOUT_TAG:-n1_tp${AUTOMODEL_NEMOTRON_OMNI_PARALLELISM[tp]}_pp${AUTOMODEL_NEMOTRON_OMNI_PARALLELISM[pp]}_ep${EP}}"
  export OUTPUT_BASE="${OUTPUT_BASE:-${_LORA_GENERIC_LIB_DIR}/outputs}"
  export OUTPUT="${OUTPUT:-${OUTPUT_BASE}/${MODEL_NAME}}"
  export CHECKPOINT_DIR="${CHECKPOINT_DIR:-${OUTPUT}/checkpoints_${CKPT_LAYOUT_TAG}}"
  export WANDB_DIR="${WANDB_DIR:-${OUTPUT}/wandb}"
  mkdir -p "${OUTPUT}" "${CHECKPOINT_DIR}"
  [[ "${WANDB_MODE:-disabled}" == "disabled" ]] || mkdir -p "${WANDB_DIR}"
  echo "info: checkpoint_dir=${CHECKPOINT_DIR}" >&2
}

lora_generic_launch_automodel() {
  local _automodel_bin
  _automodel_bin="$(command -v automodel)"
  echo "info: torchrun → automodel (${_automodel_bin}) nproc_per_node=${NPROC_PER_NODE}" >&2
  train_run_with_interrupt torchrun --nproc_per_node="${NPROC_PER_NODE}" --nnodes=1 \
    "${_automodel_bin}" \
    "${CONFIG_YAML}" \
    --nproc-per-node "${NPROC_PER_NODE}" \
    "${_extra_args[@]}"
}

lora_generic_init_launch() {
  export CLUSTER_PARAMS="${CLUSTER_PARAMS:-${_LORA_GENERIC_LIB_DIR}/launch_local.yaml}"
  [[ "${CLUSTER_PARAMS}" == /* ]] || CLUSTER_PARAMS="${_LORA_GENERIC_LIB_DIR}/${CLUSTER_PARAMS#"${_LORA_GENERIC_LIB_DIR}"/}"
  export CLUSTER_PARAMS
  # shellcheck source=../../../../utils/_source_params.sh
  source "${_AVLM_UTILS_DIR}/_source_params.sh"
  training_cli_commit_env_overrides "${_LORA_GENERIC_LIB_DIR}" "${GENERIC_CLI_OVERRIDE_KEYS[@]}"
  source_cluster_params "${_LORA_GENERIC_LIB_DIR}"

  training_require_config_path
  : "${MODEL_NAME:?Set MODEL_NAME in launch_local.yaml}"
  generic_resolve_num_gpus
  export num_nodes=1
  WANDB_OVERRIDES=()
  [[ -n "${WANDB_NAME:-}" ]] && WANDB_OVERRIDES+=(--wandb.name="${WANDB_NAME}")

  export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
  export TRAIN_LAUNCH_KIND=local
  lora_generic_export_cpu_memory_env
}

lora_generic_train() {
  training_require_config_path
  : "${NPROC_PER_NODE:?NPROC_PER_NODE must be set}"

  # slurm/ path keeps _train_env repo-root resolution compatible with training_utils.
  _TRAIN_SCRIPT_DIR="$(cd -- "${_LORA_GENERIC_LIB_DIR}/../slurm" && pwd)"
  # shellcheck source=../../../../utils/_train_env.sh
  source "${_AVLM_UTILS_DIR}/_train_env.sh"

  lora_generic_load_recipe_env "${CONFIG_YAML}"
  ensure_vlm_training_deps
  lora_generic_prepare_deepep
  lora_generic_resolve_output_dirs
  automodel_print_batch_layout local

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

  if [[ "${NPROC_PER_NODE}" -gt 1 ]]; then
    lora_generic_launch_automodel
    return $?
  fi

  automodel "${CONFIG_YAML}" --nproc-per-node "${NPROC_PER_NODE}" "${_extra_args[@]}"
}
