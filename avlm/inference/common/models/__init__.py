# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import resource
import warnings
from abc import abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class InferenceDistribution:
    data_rank: int
    data_world_size: int
    writes_results: bool = True
    requires_lockstep: bool = False


class InferenceModel():
    @abstractmethod
    def predict(self, question, video_path, **kwargs):
        raise NotImplementedError

    def inference_distribution(self, rank, world_size):
        return InferenceDistribution(rank, world_size)


def get_model(model_name, **kwargs):
    # Check before importing model backends or initializing CUDA.
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft != resource.RLIM_INFINITY and soft < 32768:
        warnings.warn(
            f"Open-file limit is {soft} (hard: {hard}), below the tested "
            "inference setting of 32768. Run `ulimit -Sn 32768` if the hard "
            "limit permits, or recreate the Docker container with "
            "`--ulimit=nofile=32768:1048576`.",
            stacklevel=2,
        )
    if model_name in {"nemotron_omni_hf", "nemotron_super_vl_hf"}:
        from avlm.inference.common.models.nemotron_hf import NemotronHF
        return NemotronHF(**kwargs)
    if model_name in {"qwen_hf", "qwen35_hf"}:
        from avlm.inference.common.models.qwen_hf import QwenHF
        return QwenHF(**kwargs)
    elif model_name == "nemotron_omni_mbridge":
        from avlm.inference.common.models.nemotron_omni_mbridge import NemotronOmniMBridge
        return NemotronOmniMBridge(**kwargs)
        
    raise ValueError(f"unknown model: {model_name}")
