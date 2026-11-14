"""Shared serialized results for selected and randomized weight-removal runs."""

from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, Field

from fragile_weights.common.util import load_json, log
from fragile_weights.grad_based.base.act_helpers import ActivationTopKCollector
from fragile_weights.grad_based.base.grad_helpers import (
    MaskArtifact,
    ParameterRemovalInfo,
    WeightInfo,
)


class FragileWeightsIterationResult(BaseModel):
    iteration: int
    sparse_removed_params: list[WeightInfo] | None
    dense_removed_params: MaskArtifact | None
    act_collector: ActivationTopKCollector | None
    rm_param_stats: ParameterRemovalInfo | None
    eval_result: dict[str, Any] | None

    def short_summary(self) -> str:
        total_removed = (
            sum(info.n_removed for info in self.rm_param_stats.rm_info.values())
            if self.rm_param_stats is not None
            else 0
        )
        summary = f"removed {total_removed} params"
        if self.act_collector is not None:
            topk_act = self.act_collector.get_topk_global()
            summary += f", topk act: {topk_act}"
        if self.eval_result is not None:
            summary += f", eval: {self.eval_result}"
        return summary


class FragileWeightsLaunchResult(BaseModel):
    config: dict[str, Any]
    # Default keeps launch files written before this metadata was added readable.
    selected_parameter_names: list[str] = Field(default_factory=list)
    history: list[FragileWeightsIterationResult]

    @classmethod
    def load(cls, path: Path) -> Self:
        """Load and validate a serialized launch result."""
        return cls.model_validate(load_json(path))

    @staticmethod
    def load_config(path: Path) -> dict[str, Any]:
        """Load only a result's config without validating its large history."""
        config = load_json(path).get("config")
        if not isinstance(config, dict):
            raise ValueError(f"launch result has no config object: {path}")
        return config

    def validate_for_replay(
        self, *, iterations: int | None = None
    ) -> Literal["sparse", "dense"]:
        """Require ordered history and replayable removals; return the mode.

        Metrics-only results remain valid models, but cannot be replayed.
        Warn if fewer/different iterations were saved than expected (defaults
        to config.iterations), but allow replay of the available history.
        Relative artifact paths are resolved against the working directory.
        """
        if not self.history or any(
            step.iteration != i for i, step in enumerate(self.history)
        ):
            raise ValueError(
                "source history must be contiguous, starting at iteration 0"
            )
        expected = (
            iterations if iterations is not None else self.config.get("iterations")
        )
        completed = self.history[-1].iteration
        if expected is not None and completed != expected:
            log.warning(
                "source has %d saved iterations (expected %s); "
                "replaying available history only",
                completed,
                expected,
            )
        dense = self.config.get("dense_fraction_per_iter", 0) > 0 or any(
            step.dense_removed_params is not None for step in self.history
        )
        for step in self.history[1:]:
            if not dense:
                if not step.sparse_removed_params:
                    raise ValueError(
                        f"iteration {step.iteration} has no sparse removals"
                    )
                continue
            if step.sparse_removed_params:
                raise ValueError("mixed sparse and dense removals are not supported")
            artifact = step.dense_removed_params
            if artifact is None or artifact.directory is None:
                raise ValueError(f"iteration {step.iteration} has no saved dense mask")
            if self.selected_parameter_names:
                expected_names = set(self.selected_parameter_names)
                artifact_names = set(artifact.record_dict)
                if artifact_names != expected_names:
                    missing = sorted(expected_names - artifact_names)
                    extra = sorted(artifact_names - expected_names)
                    raise ValueError(
                        f"iteration {step.iteration} dense mask does not cover the "
                        f"selected parameter scope; missing={missing}, extra={extra}"
                    )
            directory = Path(artifact.directory)
            filenames = [
                "manifest",
                *(record.mask_filename for record in artifact.record_dict.values()),
            ]
            for filename in filenames:
                if not (directory / filename).is_file():
                    raise FileNotFoundError(
                        f"missing saved dense-mask file: {directory / filename}"
                    )
        return "dense" if dense else "sparse"

    @classmethod
    def load_completed(cls, path: Path, iterations: int) -> Self | None:
        """Load a complete replayable result, or None if it needs to be rerun."""
        try:
            result = cls.load(path)
            completed = result.history[-1].iteration if result.history else None
            if completed != iterations:
                log.info(
                    "result is incomplete: %s (completed iteration %s, expected %d)",
                    path,
                    completed,
                    iterations,
                )
                return None
            result.validate_for_replay(iterations=iterations)
        except (ValueError, FileNotFoundError) as error:
            # Interrupted JSON writes, incomplete history, or missing mask files.
            log.warning("result cannot be reused: %s (%s)", path, error)
            return None
        return result
