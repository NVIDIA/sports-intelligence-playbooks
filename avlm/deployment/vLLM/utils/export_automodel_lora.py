# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge an AutoModel LoRA adapter without renaming HF checkpoint keys.

CPU-only, one safetensors shard at a time. BASE must be the original, local,
sharded HF checkpoint (not a model reserialized with save_pretrained).
ADAPTER must contain adapter_config.json and adapter_model.safetensors;
raw Megatron-Bridge distributed checkpoints are not supported.
Currently tested with Super-VL; other models require validation.
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from avlm.inference.common.models.hf_vlm_common import lora_merge_param_names


INDEX = "model.safetensors.index.json"
SIDECARS = (
    "processor_config.json", "preprocessor_config.json", "chat_template.jinja",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json",
)


def merge(base, adapter, output, verify_only=False):
    base, adapter, output = (Path(path).resolve() for path in (base, adapter, output))
    index = json.loads((base / INDEX).read_text())
    weight_map = index["weight_map"]
    config = json.loads((adapter / "adapter_config.json").read_text())
    if config.get("peft_type") != "LORA" or config.get("bias", "none") != "none":
        raise ValueError("Expected a plain AutoModel LoRA adapter with bias=none")
    for option in (
        "use_dora", "use_rslora", "fan_in_fan_out", "modules_to_save",
        "rank_pattern", "alpha_pattern",
    ):
        if config.get(option):
            raise ValueError(f"Unsupported LoRA option: {option}")
    rank = config["r"]
    if not isinstance(rank, int) or rank <= 0:
        raise ValueError("Invalid LoRA rank")
    scale = config["lora_alpha"] / rank
    if not math.isfinite(scale):
        raise ValueError("Invalid LoRA rank/alpha")
    if not verify_only and output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    by_shard = defaultdict(list)
    for name, shard in weight_map.items():
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"Expected a flat sharded safetensors checkpoint: {shard}")
        by_shard[shard].append(name)

    with safe_open(str(adapter / "adapter_model.safetensors"), framework="pt") as lora:
        pairs = defaultdict(dict)
        for key in lora.keys():
            match = re.fullmatch(
                r"base_model\.model\.(.+)\.lora_([AB])(?:\.default)?\.weight", key
            )
            if not match:
                raise ValueError(f"Unsupported adapter tensor (would be skipped): {key}")
            module, which = match.groups()
            if which in pairs[module]:
                raise ValueError(f"Duplicate adapter tensor: {key}")
            pairs[module][which] = key
        if not pairs:
            raise ValueError("No LoRA tensors found")
        targets = {}
        for module, pair in pairs.items():
            if set(pair) != {"A", "B"}:
                raise ValueError(f"Incomplete LoRA pair: {module}")
            matches = [name for name in lora_merge_param_names(module) if name in weight_map]
            if len(matches) != 1 or matches[0] in targets:
                raise ValueError(f"Expected exactly one original checkpoint weight for {module}")
            targets[matches[0]] = pair

        def process(destination):
            if verify_only:
                if json.loads((destination / INDEX).read_text())["weight_map"] != weight_map:
                    raise ValueError("Exported weight names/shard mapping differ from the base")
            for shard, names in sorted(by_shard.items()):
                changed = set(names).intersection(targets)
                with safe_open(str(base / shard), framework="pt") as source:
                    if set(source.keys()) != set(names):
                        raise ValueError(f"Base index does not match shard: {shard}")
                    tensors = {}
                    if not verify_only and changed:
                        tensors = {name: source.get_tensor(name) for name in names}
                    for name in changed:
                        pair = targets[name]
                        a, b = (lora.get_tensor(pair[key]).float() for key in ("A", "B"))
                        weight = source.get_tensor(name)
                        if (
                            a.ndim != 2 or b.ndim != 2 or a.shape[0] != rank
                            or b.shape[1] != rank
                            or tuple(weight.shape) != (b.shape[0], a.shape[1])
                            or not weight.is_floating_point()
                        ):
                            raise ValueError(f"Incompatible LoRA/base shapes or dtype: {name}")
                        # Match the playbook's HF inference merge: cast delta to
                        # the base dtype before adding it to the base weight.
                        expected = weight + ((b @ a) * scale).to(weight.dtype)
                        if not torch.isfinite(expected).all():
                            raise ValueError(f"Non-finite merged weight: {name}")
                        tensors[name] = expected
                    if not verify_only:
                        if changed:
                            save_file(tensors, str(destination / shard), metadata=source.metadata())
                        else:
                            shutil.copyfile(base / shard, destination / shard)
                    # Check the real serialized headers, not just the index.
                    with safe_open(str(destination / shard), framework="pt") as saved:
                        if set(saved.keys()) != set(names):
                            raise ValueError(f"Exported shard has missing/renamed weights: {shard}")
                        for name in names:
                            original, exported = source.get_slice(name), saved.get_slice(name)
                            if (
                                original.get_shape() != exported.get_shape()
                                or original.get_dtype() != exported.get_dtype()
                            ):
                                raise ValueError(f"Exported shape/dtype changed: {name}")
                        for name in changed:
                            if not torch.equal(saved.get_tensor(name), tensors[name]):
                                raise ValueError(f"Serialized LoRA merge mismatch: {name}")
                print(f"{shard}: verified {len(names)} names, merged {len(changed)}", flush=True)

        if verify_only:
            process(output)
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            # Publish only a complete export; exceptions clean up partial files.
            with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as tmp:
                destination = Path(tmp) / "checkpoint"
                destination.mkdir()
                process(destination)
                for path in base.iterdir():
                    if path.is_file() and path.suffix in {
                        ".json", ".py", ".jinja", ".txt", ".model", ".tiktoken",
                    }:
                        shutil.copyfile(path, destination / path.name)
                for name in SIDECARS:
                    if (adapter / name).is_file():
                        shutil.copyfile(adapter / name, destination / name)
                # Write the original index last, without rebuilding model.state_dict().
                shutil.copyfile(base / INDEX, destination / INDEX)
                destination.rename(output)
    print(f"PASS: {len(targets)}/{len(pairs)} LoRA modules; "
          f"{len(weight_map)}/{len(weight_map)} original weight names preserved; {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path, help="Original local HF snapshot")
    parser.add_argument("--adapter", required=True, type=Path, help="AutoModel checkpoint's model directory")
    parser.add_argument("--output", required=True, type=Path, help="New merged checkpoint directory")
    parser.add_argument("--verify-only", action="store_true", help="Recheck an existing export, including every LoRA update")
    args = parser.parse_args()
    merge(args.base, args.adapter, args.output, args.verify_only)
