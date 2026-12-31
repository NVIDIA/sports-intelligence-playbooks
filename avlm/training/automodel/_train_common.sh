# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Shared Automodel VLM launch helpers (LoRA/SFT, slurm + generic).

# shellcheck shell=bash
[[ -n "${_AUTOMODEL_TRAIN_COMMON_LOADED:-}" ]] && return 0
_AUTOMODEL_TRAIN_COMMON_LOADED=1

automodel_export_cpu_memory_env() {
  export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
  export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
  export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
  export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
}

# Neat-packing knapsack bins on disk (see packing_cache.py). Default: use cache when manifest matches.
# Force a full knapsack rebuild: AVLM_PACKING_CACHE_REBUILD=1 bash .../train_interactive.sh
automodel_export_packing_cache_env() {
  export AVLM_PACKING_CACHE="${AVLM_PACKING_CACHE:-1}"
  case "${AVLM_PACKING_CACHE_REBUILD:-}" in
    1|true|True|yes)
      echo "info: AVLM_PACKING_CACHE_REBUILD=1 — rebuild knapsack bins this run (then write cache)" >&2
      ;;
  esac
}

automodel_train_prepare_deepep() {
  if [[ "${DISPATCHER:-deepep}" != "deepep" ]]; then
    echo "info: skip DeepEP install (model.backend.dispatcher=${DISPATCHER})" >&2
    return 0
  fi
  ensure_deepep
  [[ "${SKIP_DEEPEP_WHEEL_CHECK:-0}" == "1" ]] || {
    local _py=/opt/venv/bin/python3
    [[ -x "${_py}" ]] || _py=$(command -v python3)
    "${_py}" "${REPO_ROOT}/wheels/deepep/check_deepep_wheel.py" --pretrain
  }
}

# scope=cluster counts SLURM_NNODES (slurm launchers). scope=local counts this process only
# (generic launchers). local_batch_size defaults to LOCAL_BATCH_SIZE, else 1; SFT passes 1
# because those recipes do not export LOCAL_BATCH_SIZE.
automodel_print_batch_layout() {
  local _scope="${1:-cluster}"
  local _local_bs="${2:-${LOCAL_BATCH_SIZE:-1}}"
  local _nodes=1
  if [[ "${_scope}" == "cluster" ]]; then
    _nodes="${SLURM_NNODES:-${num_nodes:-1}}"
  fi
  local _world=$((NPROC_PER_NODE * (_nodes > 0 ? _nodes : 1)))
  local _tp="${AUTOMODEL_NEMOTRON_OMNI_PARALLELISM[tp]}"
  local _pp="${AUTOMODEL_NEMOTRON_OMNI_PARALLELISM[pp]}"
  local _cp="${AUTOMODEL_NEMOTRON_OMNI_PARALLELISM[cp]}"
  local _dp=$((_world / (_tp * _cp * _pp)))
  local _ga=0
  if [[ "${_dp}" -gt 0 && "${GLOBAL_BATCH_SIZE}" -gt 0 ]]; then
    _ga=$((GLOBAL_BATCH_SIZE / (_local_bs * _dp)))
  fi
  echo "info: global_batch_size=${GLOBAL_BATCH_SIZE} (DP=${_dp}, ${_world} GPU ranks)" >&2
  echo "info: grad_accum_steps=${_ga} (local_batch_size=${_local_bs} × dp_size=${_dp})" >&2
}

training_recipe_uses_fused_linear_ce() {
  [[ "${LOSS_FN_TARGET:-}" == *FusedLinearCrossEntropy* ]]
}

training_sequence_unpacking_extra_args() {
  local -n _dest="${1:?bash array name required}"
  _dest+=(
    --packed_sequence.pack_size=0
    --packed_sequence.max_length=0
    --dataloader.use_sequence_packing=false
    --dataloader.collate_fn.max_length="${COLLATE_MAX_LENGTH}"
    --dataloader.collate_fn.max_video_frames="${MAX_VIDEO_FRAMES}"
    --validation_dataloader.collate_fn.max_length="${COLLATE_MAX_LENGTH}"
    --validation_dataloader.collate_fn.max_video_frames="${MAX_VIDEO_FRAMES}"
  )
  if training_recipe_uses_fused_linear_ce; then
    _dest+=(
      --model.llm_config.output_hidden_states=true
      --loss_fn._target_=nemo_automodel.components.loss.linear_ce.FusedLinearCrossEntropy
    )
  else
    _dest+=(
      --model.llm_config.output_hidden_states=false
      --loss_fn._target_=nemo_automodel.components.loss.masked_ce.MaskedCrossEntropy
    )
  fi
}

training_sequence_packing_extra_args() {
  local -n _dest="${1:?bash array name required}"
  local pack_size="${2:?pack size required}"
  # Same packed overrides as before, plus custom pretokenize so Qwen uses the HF
  # wrapper. packing_format and pretokenize stay in the recipe YAML.
  _dest+=(
    --dataloader.use_sequence_packing=true
    --dataloader.packed_sequence.max_length="${pack_size}"
    --dataloader.packed_sequence.pack_size="${pack_size}"
    --dataloader.packed_sequence.collate_max_length="${pack_size}"
    --dataset.use_custom_pretokenize=true
    --validation_dataset.use_custom_pretokenize=true
    --model.llm_config.output_hidden_states=true
    --loss_fn._target_=nemo_automodel.components.loss.linear_ce.FusedLinearCrossEntropy
  )
  if [[ -n "${DATALOADER_NUM_WORKERS:-}" ]]; then
    _dest+=(--dataloader.num_workers="${DATALOADER_NUM_WORKERS}")
  fi
}

training_append_dataloader_mode_args() {
  local _array_name="${1:?bash array name required}"
  if [[ "${USE_SEQUENCE_PACKING}" == "1" ]]; then
    training_sequence_packing_extra_args "${_array_name}" "${PACK_SIZE}"
  else
    training_sequence_unpacking_extra_args "${_array_name}"
  fi
}

# val_every_policy: always (LoRA) | if_set (SFT may omit val_every_steps in YAML).
training_append_automodel_step_scheduler_args() {
  local -n _dest="${1:?bash array name required}"
  local val_every_policy="${2:?val_every_policy required (always|if_set)}"
  _dest+=(
    --step_scheduler.gc_every_steps="${GC_EVERY_STEPS}"
    --step_scheduler.ckpt_every_steps="${CKPT_EVERY_STEPS}"
  )
  if [[ "${val_every_policy}" == "if_set" ]]; then
    [[ -n "${VAL_EVERY_STEPS:-}" ]] && _dest+=(--step_scheduler.val_every_steps="${VAL_EVERY_STEPS}")
  else
    _dest+=(--step_scheduler.val_every_steps="${VAL_EVERY_STEPS}")
  fi
}

training_append_automodel_optional_cli_args() {
  local -n _dest="${1:?bash array name required}"
  if [[ ${#WANDB_OVERRIDES[@]} -gt 0 ]]; then
    _dest+=("${WANDB_OVERRIDES[@]}")
  fi
  if [[ -n "${WANDB_MODE:-}" ]]; then
    _dest+=(--wandb.mode="${WANDB_MODE}")
  fi
  if [[ -n "${CHECKPOINT_DIR:-}" ]]; then
    _dest+=(--checkpoint.checkpoint_dir="${CHECKPOINT_DIR}")
  fi
  if [[ -n "${MAX_STEPS:-}" ]]; then
    _dest+=(--step_scheduler.max_steps="${MAX_STEPS}")
  fi
  if [[ -n "${DISPATCHER:-}" ]]; then
    _dest+=(--model.backend.dispatcher="${DISPATCHER}")
  fi
  if [[ "${FAKE_BALANCED_GATE:-0}" == "1" ]]; then
    _dest+=(--model.backend.fake_balanced_gate=true)
  fi
  if [[ -n "${VAL_SAMPLE_RATIO:-}" ]]; then
    _dest+=(--validation_dataset.sample_ratio="${VAL_SAMPLE_RATIO}")
  fi
  if [[ -n "${VAL_MAX_PACKS:-}" ]]; then
    _dest+=(--validation_dataloader.packed_sequence.max_packs="${VAL_MAX_PACKS}")
  fi
}

# strict_pack_size=1 (SFT): log enabled only when PACK_SIZE is non-empty.
automodel_log_dataloader_mode() {
  local strict_pack_size="${1:-0}"
  if [[ "${USE_SEQUENCE_PACKING}" == "1" ]]; then
    if [[ "${strict_pack_size}" == "1" && -z "${PACK_SIZE:-}" ]]; then
      echo "info: sequence packing disabled (collate max_length=${COLLATE_MAX_LENGTH}, frames=${MAX_VIDEO_FRAMES})" >&2
      return 0
    fi
    echo "info: sequence packing enabled (pack_size=${PACK_SIZE})" >&2
    return 0
  fi
  echo "info: sequence packing disabled (collate max_length=${COLLATE_MAX_LENGTH}, frames=${MAX_VIDEO_FRAMES})" >&2
}

automodel_log_loss_fn_mode() {
  if [[ "${USE_SEQUENCE_PACKING}" == "1" ]]; then
    echo "info: loss_fn=FusedLinearCrossEntropy (sequence packing)" >&2
    return 0
  fi
  if training_recipe_uses_fused_linear_ce; then
    echo "info: loss_fn=FusedLinearCrossEntropy (recipe YAML, unpacked)" >&2
    return 0
  fi
  echo "info: loss_fn=MaskedCrossEntropy (unpacked default)" >&2
}

lora_export_cpu_memory_env() { automodel_export_cpu_memory_env; }
sft_export_cpu_memory_env() { automodel_export_cpu_memory_env; }
lora_generic_export_cpu_memory_env() { automodel_export_cpu_memory_env; }
generic_export_cpu_memory_env() { automodel_export_cpu_memory_env; }
sft_print_batch_layout() { automodel_print_batch_layout cluster 1; }
_train_prepare_deepep() { automodel_train_prepare_deepep; }
lora_generic_prepare_deepep() { automodel_train_prepare_deepep; }
generic_prepare_deepep() { automodel_train_prepare_deepep; }