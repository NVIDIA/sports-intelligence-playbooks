# Multimodal training

Choose the training backend and container from the model table below, then use
the corresponding SFT or LoRA runbook.

## Compatible Container

| Model | Backend | Compatible container | Training guides |
|-------|---------|----------------------|-----------------|
| Nemotron-3-Nano-Omni-30B-A3B | AutoModel | `nemo-automodel:26.06.00` | [SFT](automodel/sft/SFT_GUIDE.MD) · [LoRA](automodel/lora/LORA_GUIDE.MD) |
| Nemotron-3-Nano-Omni-30B-A3B | Megatron-Bridge | `nemo:26.06.00` | [SFT](megatron-bridge/sft/SFT_GUIDE.MD) · [LoRA](megatron-bridge/lora/LORA_GUIDE.MD) |
| NVIDIA-Nemotron-3.5-Super-VL-120B-A12B | AutoModel | `nemo-automodel:26.06.00` | [SFT](automodel/sft/SFT_GUIDE.MD) · [LoRA](automodel/lora/LORA_GUIDE.MD) |
| Qwen3.5-4B | AutoModel | `nemo-automodel:26.10.00` | [SFT](automodel/sft/SFT_GUIDE.MD) · [LoRA](automodel/lora/LORA_GUIDE.MD) |
| Qwen3.5-9B | AutoModel | `nemo-automodel:26.10.00` | [SFT](automodel/sft/SFT_GUIDE.MD) · [LoRA](automodel/lora/LORA_GUIDE.MD) |

The provided Qwen recipes use the 26.10 processor behavior and packed compact
Transformer Engine attention. Qwen training is not supported with the 26.06
container in these playbooks.

## Runbooks

- [AutoModel SFT](automodel/sft/SFT_GUIDE.MD)
- [AutoModel LoRA](automodel/lora/LORA_GUIDE.MD)
- [Megatron-Bridge SFT](megatron-bridge/sft/SFT_GUIDE.MD)
- [Megatron-Bridge LoRA](megatron-bridge/lora/LORA_GUIDE.MD)
- [HF ↔ Megatron conversion](megatron-bridge/hf_megatron_conversion/MODEL_CONVERSION.MD)
