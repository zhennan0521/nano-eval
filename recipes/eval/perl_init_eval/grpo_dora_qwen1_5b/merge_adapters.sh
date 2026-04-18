#!/usr/bin/env bash
# Merge all LoRA checkpoints into full models.
# Run this BEFORE sweep evaluation.
#
# Usage:
#   bash recipes/eval/runs/grpo_dora_qwen1_5b/merge_adapters.sh
set -euo pipefail

BASE_MODEL="/mnt/llm-train-5p/shenzhennan/models/DeepSeek-R1-Distill-Qwen-1.5B"
CKPT_DIR="/mnt/llm-train-5p/shenzhennan/PeRL/outputs/grpo_dora_qwen1_5b_8gpu_20260417_093730"
MERGED_DIR="/mnt/llm-train-5p/shenzhennan/PeRL/outputs/grpo_dora_qwen1_5b_8gpu_20260417_093730_merged"

python -c "
import os, sys
from pathlib import Path
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_model_path = '${BASE_MODEL}'
ckpt_dir = '${CKPT_DIR}'
merged_dir = '${MERGED_DIR}'

ckpt_names = sorted(
    [d for d in os.listdir(ckpt_dir)
     if d.startswith('checkpoint-') and os.path.isdir(os.path.join(ckpt_dir, d))],
    key=lambda x: int(x.split('-')[1]),
)

print(f'Found {len(ckpt_names)} checkpoints to merge')

for name in ckpt_names:
    adapter_path = os.path.join(ckpt_dir, name)
    out_path = os.path.join(merged_dir, name)

    if os.path.exists(out_path) and os.path.exists(os.path.join(out_path, 'config.json')):
        print(f'[skip] {name} already merged')
        continue

    print(f'[merge] {name} ...')
    tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        base_model_path, trust_remote_code=True, torch_dtype='auto',
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    model = model.merge_and_unload()

    os.makedirs(out_path, exist_ok=True)
    model.save_pretrained(out_path)
    tokenizer.save_pretrained(out_path)
    print(f'[done] {name} -> {out_path}')

print('All checkpoints merged.')
"
