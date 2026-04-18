"""Sweep evaluation across multiple checkpoints and report to W&B.

Scans a directory of training checkpoints (e.g. ``step_500/``,
``iter_0000127-hf/``, ``checkpoint-1000/``), evaluates each one using the
standard NanoEval three-stage pipeline, and logs the per-task metrics to a
Weights & Biases project with training step as the x-axis.

Usage::

    python recipes/eval/run_sweep.py \
        --ckpt-dir /path/to/checkpoints \
        --wandb-project my-eval-curves \
        --tasks "aime2025@8,math500@1" \
        --task-dir outputs/nano_eval \
        --output-dir outputs/sweep_run \
        --backend offline --tp-size 8 --num-actors 4
"""

import argparse
import fnmatch
import json
import logging
import os
import re
import sys
from pathlib import Path

import ray

from nanoeval.ray import init_ray
from nanoeval.ray.actors import (
    OfflineInferenceActor,
    OnlineInferenceActor,
    PreprocessActor,
    ScoringActor,
)
from nanoeval.ray.utils import merge_jsonl, shard_jsonl
from nanoeval.utils.wandb import finish_wandb, init_wandb, log_metrics


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stderr,
)
log = logging.getLogger(__name__)

# Patterns to extract step number from checkpoint directory names.
# Tries each pattern in order; first match wins.
_STEP_PATTERNS = [
    re.compile(r"iter[_-]?0*(\d+)", re.IGNORECASE),         # iter_0000127-hf
    re.compile(r"step[_-]?0*(\d+)", re.IGNORECASE),         # step_500
    re.compile(r"checkpoint[_-]?0*(\d+)", re.IGNORECASE),   # checkpoint-1000
    re.compile(r"global[_-]?step[_-]?0*(\d+)", re.IGNORECASE),  # global_step1000
    re.compile(r"(\d+)"),                                     # fallback: first number
]


def extract_step(dirname: str) -> int | None:
    """Extract training step from a checkpoint directory name."""
    for pattern in _STEP_PATTERNS:
        m = pattern.search(dirname)
        if m:
            return int(m.group(1))
    return None


def discover_checkpoints(
    ckpt_dir: str,
    pattern: str = "*",
) -> list[tuple[int, str]]:
    """Return ``[(step, abs_path), ...]`` sorted by step."""
    ckpt_dir = os.path.abspath(ckpt_dir)
    if not os.path.isdir(ckpt_dir):
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")

    results: list[tuple[int, str]] = []
    for name in os.listdir(ckpt_dir):
        full = os.path.join(ckpt_dir, name)
        if not os.path.isdir(full):
            continue
        if not fnmatch.fnmatch(name, pattern):
            continue
        step = extract_step(name)
        if step is None:
            log.warning("Skipping '%s': cannot extract step number", name)
            continue
        results.append((step, full))

    results.sort(key=lambda x: x[0])
    return results


# ---------------------------------------------------------------------------
# Single-checkpoint evaluation (mirrors run.py logic)
# ---------------------------------------------------------------------------

def run_single_eval(args: argparse.Namespace, model_path: str, output_dir: str) -> dict:
    """Run the full preprocess → inference → score pipeline for one checkpoint.

    Returns the metrics dict from the scoring stage.
    """
    os.makedirs(output_dir, exist_ok=True)
    prepared = os.path.join(output_dir, "prepared.jsonl")
    inference_out = os.path.join(output_dir, "inference.jsonl")
    score_out = os.path.join(output_dir, "score.jsonl")
    final_out = os.path.join(output_dir, "final_eval.jsonl")

    from nanoeval.utils import parse_task_pass_k

    task_names, pass_k_by_task = parse_task_pass_k(
        tasks_arg=args.tasks,
        task_dir=args.task_dir,
        default_pass_k=args.pass_k,
    )
    chat_template_path = args.chat_template_model_path or model_path

    # ── Preprocess ──
    log.info("[preprocess] preparing eval input...")
    prep_actor = PreprocessActor.options(num_cpus=1).remote()
    summary = ray.get(prep_actor.run.remote(
        task_names=task_names,
        task_dir=str(args.task_dir),
        pass_k_by_task=pass_k_by_task,
        output_path=prepared,
        chat_template_model_path=chat_template_path,
        system_prompt=args.system_prompt,
        max_examples=args.max_examples,
    ))
    log.info("[preprocess] done: %s", summary)

    # ── Inference ──
    sampling: dict = {
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    for key, val in [
        ("top_p", args.top_p),
        ("top_k", args.top_k),
        ("min_p", args.min_p),
        ("presence_penalty", args.presence_penalty),
        ("repetition_penalty", args.repetition_penalty),
        ("reasoning_effort", args.reasoning_effort),
    ]:
        if val is not None:
            sampling[key] = val
    if args.enable_thinking is not None:
        sampling["chat_template_kwargs"] = {
            "enable_thinking": args.enable_thinking.lower() in ("1", "true", "yes"),
        }
    if args.system_prompt and args.backend == "online":
        sampling["__system_prompt"] = args.system_prompt

    shards_dir = os.path.join(output_dir, "shards")
    shard_inputs = shard_jsonl(prepared, args.num_actors, os.path.join(shards_dir, "input"))
    log.info("[inference] split into %d actor(s)", len(shard_inputs))

    shard_out_dir = os.path.join(shards_dir, "output")
    os.makedirs(shard_out_dir, exist_ok=True)

    futures = []
    if args.backend == "offline":
        num_gpus = args.tp_size * args.dp_size
        for i, si in enumerate(shard_inputs):
            so = os.path.join(shard_out_dir, f"shard_{i:05d}.jsonl")
            actor = OfflineInferenceActor.options(num_gpus=num_gpus).remote(
                model_path=model_path,
                tp_size=args.tp_size,
                dp_size=args.dp_size,
                max_inflight=args.max_inflight,
                mem_fraction_static=args.mem_fraction_static,
                enable_dp_attention=args.enable_dp_attention,
            )
            futures.append(actor.run.remote(si, so, sampling, resume=args.resume))
    elif args.backend == "online":
        if not args.api_key or not args.base_url or not args.model:
            raise ValueError("--api-key, --base-url, --model required for online backend")
        for i, si in enumerate(shard_inputs):
            so = os.path.join(shard_out_dir, f"shard_{i:05d}.jsonl")
            actor = OnlineInferenceActor.options(num_cpus=1).remote(
                api_key=args.api_key,
                base_url=args.base_url,
                model=args.model,
                concurrency=args.concurrency,
            )
            futures.append(actor.run.remote(si, so, sampling))

    log.info("[inference] dispatched %d actors, waiting...", len(futures))
    shard_outputs = ray.get(futures)
    total = merge_jsonl(shard_outputs, inference_out)
    log.info("[inference] merged %d lines -> %s", total, inference_out)

    # ── Score ──
    log.info("[score] evaluating...")
    scorer = ScoringActor.options(num_cpus=args.n_proc).remote(n_proc=args.n_proc)
    metrics = ray.get(scorer.run.remote(
        eval_output_file=inference_out,
        score_output_file=score_out,
        final_eval_output_file=final_out,
        final_eval_csv_output_file=str(Path(final_out).with_suffix(".csv")),
    ))
    for task, m in metrics.items():
        log.info("  %s: avg_k=%.4f  pass_k=%.4f",
                 task, m.get("avg_k", 0), m.get("pass_k", 0))

    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Sweep evaluation across checkpoints and report to W&B",
    )

    # ── Sweep-specific ──
    p.add_argument("--ckpt-dir", type=str, required=True,
                   help="Root directory containing checkpoint sub-directories")
    p.add_argument("--ckpt-pattern", type=str, default="*",
                   help="Glob pattern to filter checkpoint sub-directories (default: '*')")

    # ── W&B ──
    p.add_argument("--wandb-project", type=str, required=True,
                   help="W&B project name")
    p.add_argument("--wandb-entity", type=str, default=None,
                   help="W&B entity (team or user)")
    p.add_argument("--wandb-run-name", type=str, default=None,
                   help="W&B run name (default: ckpt-dir basename)")

    # ── Data / task (same as run.py) ──
    p.add_argument("--tasks", type=str, default="all")
    p.add_argument("--task-dir", type=Path, default=Path("outputs/nano_eval"))
    p.add_argument("--pass-k", type=int, default=1)
    p.add_argument("--output-dir", type=str, required=True)

    # Preprocess
    p.add_argument("--chat-template-model-path", type=str, default=None)
    p.add_argument("--system-prompt", type=str, default=None)

    # Backend
    p.add_argument("--backend", type=str, required=True,
                   choices=["offline", "online"])

    # Offline inference
    p.add_argument("--tp-size", type=int, default=8)
    p.add_argument("--dp-size", type=int, default=1)
    p.add_argument("--max-inflight", type=int, default=512)
    p.add_argument("--mem-fraction-static", type=float, default=0.90)
    p.add_argument("--enable-dp-attention", action="store_true")

    # Online inference
    p.add_argument("--api-key", type=str, default=None)
    p.add_argument("--base-url", type=str, default=None)
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--concurrency", type=int, default=32)

    # Sampling
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--min-p", type=float, default=None)
    p.add_argument("--presence-penalty", type=float, default=None)
    p.add_argument("--repetition-penalty", type=float, default=None)
    p.add_argument("--reasoning-effort", type=str, default=None,
                   choices=["low", "medium", "high"])
    p.add_argument("--enable-thinking", type=str, default=None)

    # Ray / sharding
    p.add_argument("--num-actors", type=int, default=1)
    p.add_argument("--ray-address", type=str, default="auto")
    p.add_argument("--resume", action="store_true")

    # Debug
    p.add_argument("--max-examples", type=int, default=None)

    # Score
    p.add_argument("--n-proc", type=int, default=32)

    return p


def main():
    args = build_parser().parse_args()

    # ── Discover checkpoints ──
    checkpoints = discover_checkpoints(args.ckpt_dir, args.ckpt_pattern)
    if not checkpoints:
        log.error("No valid checkpoints found in %s (pattern=%s)",
                  args.ckpt_dir, args.ckpt_pattern)
        sys.exit(1)

    log.info("Found %d checkpoint(s): %s",
             len(checkpoints),
             ", ".join(f"step {s}" for s, _ in checkpoints))

    # ── Init Ray ──
    init_ray(address=args.ray_address)

    # ── Init W&B ──
    run_name = args.wandb_run_name or Path(args.ckpt_dir).name
    config = {
        "ckpt_dir": args.ckpt_dir,
        "tasks": args.tasks,
        "backend": args.backend,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "num_actors": args.num_actors,
        "tp_size": args.tp_size,
        "dp_size": args.dp_size,
    }
    wb_run = init_wandb(
        project=args.wandb_project,
        run_name=run_name,
        config=config,
        entity=args.wandb_entity,
    )

    # ── Sweep ──
    try:
        for step, ckpt_path in checkpoints:
            step_output_dir = os.path.join(args.output_dir, f"step_{step}")
            log.info("=" * 60)
            log.info("Evaluating step %d: %s", step, ckpt_path)
            log.info("  output -> %s", step_output_dir)
            log.info("=" * 60)

            metrics = run_single_eval(args, model_path=ckpt_path, output_dir=step_output_dir)
            log_metrics(wb_run, metrics, step=step)

            # Also dump a per-step summary for convenience
            summary_path = os.path.join(step_output_dir, "wandb_logged_metrics.json")
            with open(summary_path, "w") as f:
                json.dump({"step": step, "ckpt": ckpt_path, "metrics": metrics}, f, indent=2)

    finally:
        finish_wandb(wb_run)
        ray.shutdown()

    log.info("[done] All %d checkpoints evaluated and reported to W&B.", len(checkpoints))


if __name__ == "__main__":
    main()
