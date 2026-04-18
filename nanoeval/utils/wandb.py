"""Lightweight W&B integration for logging evaluation metrics.

Provides thin wrappers around ``wandb.init`` / ``wandb.log`` so that any
evaluation pipeline can report metrics to Weights & Biases with minimal
boilerplate.  The ``log_metrics`` helper flattens the nested
``{task: {metric: value}}`` dict returned by
:func:`nanoeval.reward.score._calculate_metrics` into ``task/metric`` keys
suitable for W&B panel grouping.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def init_wandb(
    project: str,
    run_name: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    entity: Optional[str] = None,
    **kwargs: Any,
) -> Any:
    """Initialise a W&B run and return the ``wandb.Run`` object.

    Parameters
    ----------
    project:
        W&B project name.
    run_name:
        Human-readable run name (shows in the dashboard).
    config:
        Arbitrary config dict logged alongside metrics.
    entity:
        W&B team / user entity.  ``None`` uses the default entity.
    **kwargs:
        Forwarded to ``wandb.init``.
    """
    import wandb

    run = wandb.init(
        project=project,
        name=run_name,
        config=config,
        entity=entity,
        **kwargs,
    )
    # Use "train_step" as custom x-axis so checkpoint steps render correctly
    wandb.define_metric("train_step")
    wandb.define_metric("*", step_metric="train_step")
    logger.info("W&B run initialised: %s/%s (%s)", project, run.name, run.url)
    return run


def log_metrics(
    run: Any,
    metrics: Dict[str, Dict[str, float]],
    step: int,
    prefix: str = "",
) -> None:
    """Flatten *metrics* and log them to the W&B *run* at the given *step*.

    ``metrics`` is expected to have the shape returned by
    ``_calculate_metrics``, e.g.::

        {
            "aime2025": {"avg_k": 0.72, "pass_k": 0.85, ...},
            "overall":  {"avg_k": 0.68, "pass_k": 0.80, ...},
        }

    This is flattened to::

        {"aime2025/avg_k": 0.72, "aime2025/pass_k": 0.85,
         "overall/avg_k": 0.68, ...}
    """
    flat: Dict[str, float] = {}
    for task_name, task_metrics in metrics.items():
        for metric_name, value in task_metrics.items():
            key = f"{prefix}{metric_name}/{task_name}" if prefix else f"{metric_name}/{task_name}"
            flat[key] = value

    flat["train_step"] = step
    run.log(flat)
    logger.info("Logged %d metrics at train_step %d", len(flat) - 1, step)


def finish_wandb(run: Any) -> None:
    """Finish the W&B *run*."""
    run.finish()
    logger.info("W&B run finished.")
