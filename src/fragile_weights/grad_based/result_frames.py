"""Tidy pandas views of serialized fragile-weight launch results."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from fragile_weights.grad_based.results import FragileWeightsLaunchResult


@dataclass(frozen=True)
class ResultFrames:
    """Iteration- and parameter-level tables for a set of launches."""

    iterations: pd.DataFrame
    removals: pd.DataFrame


def load_result_frames(
    paths: Sequence[Path], *, include_activations: bool = False
) -> ResultFrames:
    """Load launch files and normalize their histories into tidy tables."""
    iteration_rows: list[dict[str, Any]] = []
    removal_rows: list[dict[str, Any]] = []

    for path in paths:
        result = FragileWeightsLaunchResult.load(path)
        config = result.config
        common = {
            "path": path,
            "launch": path.stem,
            "model": str(config.get("model", path.stem)),
            "model_type": str(config.get("mode", "")),
            "score": str(config.get("score", "")),
            "variant": str(config.get("mask_variant", "usual")),
            "seed": config.get("seed"),
            "dense_fraction": config.get("dense_fraction_per_iter"),
        }
        selected = set(result.selected_parameter_names)
        cumulative_removed = 0

        for step in sorted(result.history, key=lambda item: item.iteration):
            step_removed = 0
            if step.rm_param_stats is not None:
                for name, removal in step.rm_param_stats.rm_info.items():
                    step_removed += removal.n_removed
                    removal_rows.append(
                        {
                            **common,
                            "iteration": step.iteration,
                            "parameter": name,
                            "layer_type": removal.parameter_info.physical_role.value,
                            "selected": name in selected,
                            "n_removed": removal.n_removed,
                            "n_weights": removal.parameter_info.numel,
                        }
                    )
            cumulative_removed += step_removed
            max_activation = None
            if include_activations and step.act_collector is not None:
                topk = step.act_collector.get_topk_global()
                max_activation = topk[0].value if topk else None
            iteration_rows.append(
                {
                    **common,
                    "iteration": step.iteration,
                    "n_removed": step_removed,
                    "cumulative_removed": cumulative_removed,
                    "eval_result": step.eval_result,
                    "max_activation": max_activation,
                }
            )

    return ResultFrames(
        iterations=pd.DataFrame.from_records(iteration_rows),
        removals=pd.DataFrame.from_records(removal_rows),
    )
