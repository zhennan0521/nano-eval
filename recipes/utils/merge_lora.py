"""Batch-merge LoRA adapters into full models.

Usage::

    python recipes/utils/merge_lora.py \
        --base-model /path/to/base \
        --ckpt-dir /path/to/adapters \
        --output-dir /path/to/merged \
        --ckpt-pattern "checkpoint-*"
"""

import argparse
import fnmatch
import os
import re


def merge_single(base_model_path: str, adapter_path: str, output_path: str) -> None:
    """Merge a single LoRA adapter into the base model and save."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        base_model_path, trust_remote_code=True, torch_dtype="auto",
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    model = model.merge_and_unload()

    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)


def merge_all(
    base_model_path: str,
    ckpt_dir: str,
    output_dir: str,
    ckpt_pattern: str = "checkpoint-*",
    skip_existing: bool = True,
) -> list[str]:
    """Merge all matching LoRA checkpoints under *ckpt_dir*.

    Returns list of merged output paths.
    """
    ckpt_names = sorted(
        [d for d in os.listdir(ckpt_dir)
         if os.path.isdir(os.path.join(ckpt_dir, d)) and fnmatch.fnmatch(d, ckpt_pattern)],
        key=lambda x: int(re.search(r"(\d+)", x).group(1)) if re.search(r"(\d+)", x) else 0,
    )
    print(f"Found {len(ckpt_names)} checkpoints to merge")

    merged: list[str] = []
    for name in ckpt_names:
        adapter_path = os.path.join(ckpt_dir, name)
        out_path = os.path.join(output_dir, name)

        if skip_existing and os.path.exists(os.path.join(out_path, "config.json")):
            print(f"[skip] {name} already merged")
            merged.append(out_path)
            continue

        print(f"[merge] {name} ...")
        merge_single(base_model_path, adapter_path, out_path)
        print(f"[done] {name} -> {out_path}")
        merged.append(out_path)

    print(f"All {len(merged)} checkpoints merged.")
    return merged


def main():
    p = argparse.ArgumentParser(description="Batch-merge LoRA adapters into full models")
    p.add_argument("--base-model", type=str, required=True,
                   help="Path to base model (HF format)")
    p.add_argument("--ckpt-dir", type=str, required=True,
                   help="Directory containing LoRA adapter checkpoints")
    p.add_argument("--output-dir", type=str, required=True,
                   help="Output directory for merged models")
    p.add_argument("--ckpt-pattern", type=str, default="checkpoint-*",
                   help="Glob pattern to match checkpoint sub-directories (default: 'checkpoint-*')")
    p.add_argument("--no-skip-existing", action="store_true",
                   help="Re-merge even if output already exists")
    args = p.parse_args()

    merge_all(
        base_model_path=args.base_model,
        ckpt_dir=args.ckpt_dir,
        output_dir=args.output_dir,
        ckpt_pattern=args.ckpt_pattern,
        skip_existing=not args.no_skip_existing,
    )


if __name__ == "__main__":
    main()
