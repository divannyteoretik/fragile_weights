"""Reevaluate the sparse-intervention accuracy tables at iteration 50.

Table 1 combines activation- and gradient-based methods at MLP-DOWN. Table 2
compares the gradient methods across parameter scopes. Both use the same job
and completion-record format, so Table 2 reuses Table 1's baselines and
MLP-DOWN evaluations instead of evaluating them again.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GRAD_CACHE = Path("assets/derived/grad_based/sparse_experiments.csv.gz")
DEFAULT_ACT_CACHE = Path("assets/derived/act_based/exp_03_breaking_models.csv.gz")
DEFAULT_OUT_DIR = Path("results/reevaluated_sparse")
DEFAULT_MLP_ASSET = Path("assets/derived/sparse_reevaluations/mlp_down.csv.gz")
DEFAULT_SCOPE_ASSET = Path(
    "assets/derived/sparse_reevaluations/gradient_scope_comparison.csv.gz"
)
MLP_DOWN_SCOPE = "mlp_down"
SCOPES = (
    MLP_DOWN_SCOPE,
    "transformer_block_linear_no_bias",
    "transformer_block",
    "all",
)
ITERATION = 50
# Keep abs_grad_x_w first: its fresh model also produces the shared baseline.
GRAD_METHODS = ("abs_grad_x_w", "neg_grad_x_w", "abs_w")
ACT_METHODS = ("swi", "mwi")
METHOD_ORDER = {method: i for i, method in enumerate((*GRAD_METHODS, *ACT_METHODS))}

# Full model IDs are canonical. Display names match Table 1 in the paper.
TABLE_MODELS = {
    "gemma-2-2b": "google/gemma-2-2b",
    "gemma-2-9b": "google/gemma-2-9b",
    "gpt-oss-20b": "openai/gpt-oss-20b",
    "gpt2": "gpt2",
    "llama-2-13b-hf": "meta-llama/llama-2-13b-hf",
    "llama-2-7b-hf": "meta-llama/llama-2-7b-hf",
    "Meta-Llama-3-8B": "meta-llama/Meta-Llama-3-8B",
    "Mistral-7B-v0.1": "mistralai/Mistral-7B-v0.1",
    "Muse-Glimmer-30B": "meta-models/Muse-Glimmer-30B",
    "phi-3-medium-4k-instruct": "microsoft/phi-3-medium-4k-instruct",
    "phi-3-mini-4k-instruct": "microsoft/phi-3-mini-4k-instruct",
}
ACT_MODELS = {
    "gemma-2-2b",
    "gemma-2-9b",
    "llama-2-13b-hf",
    "llama-2-7b-hf",
    "Meta-Llama-3-8B",
    "Mistral-7B-v0.1",
    "phi-3-medium-4k-instruct",
    "phi-3-mini-4k-instruct",
}
_MODEL_ALIASES = {
    display.lower(): display for display in TABLE_MODELS
} | {
    model_id.lower(): display for display, model_id in TABLE_MODELS.items()
}


@dataclass(frozen=True)
class SourceJob:
    model: str
    model_id: str
    method: str
    scope: str
    kind: Literal["gradient", "activation"]
    source_path: Path


@dataclass(frozen=True)
class RuntimeJob:
    source: SourceJob
    source_sha256: str
    canonical_source_path: Path
    canonical_source_sha256: str
    adapter_config: dict[str, Any]
    evaluation_config: dict[str, Any]
    job_id: str
    output_path: Path
    baseline_job_id: str
    baseline_output_path: Path


def display_model(value: str) -> str:
    """Normalize a full model ID or Table 1 display name."""
    candidate = str(value).rstrip("/")
    display = _MODEL_ALIASES.get(candidate.lower())
    if display is None:
        display = _MODEL_ALIASES.get(candidate.rsplit("/", 1)[-1].lower())
    if display is None:
        raise ValueError(f"model is not present in Table 1: {value!r}")
    return display


def _required_columns(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = columns - set(frame.columns)
    if missing:
        raise ValueError(f"{label} CSV is missing columns: {sorted(missing)}")


def _unique_source(
    selected: pd.DataFrame,
    *,
    model: str,
    method: str,
    label: str,
) -> Path:
    paths = sorted(set(selected["source_path"].dropna().astype(str)))
    if len(paths) != 1:
        raise ValueError(
            f"expected exactly one {label} source for {(model, method)!r}; "
            f"found {len(paths)}: {paths}"
        )
    iterations = set(
        pd.to_numeric(selected["iteration"], errors="raise").astype(int).tolist()
    )
    if ITERATION not in iterations:
        raise ValueError(f"{paths[0]} does not contain iteration {ITERATION}")
    return Path(paths[0])


def discover_source_jobs(
    gradient: pd.DataFrame,
    activation: pd.DataFrame | None = None,
    *,
    models: Sequence[str] | None = None,
    calib_samples: int = 8,
    scopes: Sequence[str] = (MLP_DOWN_SCOPE,),
    include_activation: bool = True,
) -> list[SourceJob]:
    """Map the requested table cells to exactly one source launch each."""
    unknown_scopes = set(scopes) - set(SCOPES)
    if unknown_scopes:
        raise ValueError(f"unsupported reevaluation scopes: {sorted(unknown_scopes)}")
    if include_activation and MLP_DOWN_SCOPE not in scopes:
        raise ValueError("activation methods are available only for mlp_down")
    if include_activation and activation is None:
        raise ValueError("activation CSV is required for the MLP-DOWN table")
    _required_columns(
        gradient,
        {
            "source_path",
            "model",
            "config.filter",
            "config.score",
            "config.datasets.calibration.n_samples",
            "iteration",
        },
        "gradient",
    )
    if include_activation:
        assert activation is not None
        method_column = (
            "param_name.get_weights_fn"
            if "param_name.get_weights_fn" in activation.columns
            else "param.get_weights_fn"
        )
        layer_column = (
            "param_name.la_layer_type"
            if "param_name.la_layer_type" in activation.columns
            else "param.la_layer_type"
        )
        calib_column = (
            "param.calib_samples"
            if "param.calib_samples" in activation.columns
            else "param_name.calib_samples"
        )
        _required_columns(
            activation,
            {
                "source_path",
                "model",
                method_column,
                layer_column,
                calib_column,
                "iteration",
            },
            "activation",
        )

    selected_models = list(TABLE_MODELS)
    if models:
        selected = {display_model(model) for model in models}
        selected_models = [model for model in TABLE_MODELS if model in selected]

    grad = gradient.loc[
        gradient["config.filter"].isin(scopes)
        & gradient["config.score"].isin(GRAD_METHODS)
        & pd.to_numeric(
            gradient["config.datasets.calibration.n_samples"], errors="coerce"
        ).eq(calib_samples)
    ].copy()
    if "replay_randomize" in grad.columns:
        grad = grad.loc[grad["replay_randomize"].eq(False)]
    grad["_display_model"] = grad["model"].map(
        lambda value: _MODEL_ALIASES.get(str(value).rstrip("/").lower())
        or _MODEL_ALIASES.get(str(value).rstrip("/").rsplit("/", 1)[-1].lower())
    )

    if include_activation:
        assert activation is not None
        act = activation.loc[
            activation[method_column].isin(ACT_METHODS)
            & activation[layer_column].astype(str).str.lower().eq("mlpdown")
            & pd.to_numeric(activation[calib_column], errors="coerce").eq(calib_samples)
        ].copy()
        if "randomized" in act.columns:
            act = act.loc[act["randomized"].eq(False)]
        act["_display_model"] = act["model"].map(
            lambda value: _MODEL_ALIASES.get(str(value).rstrip("/").lower())
            or _MODEL_ALIASES.get(str(value).rstrip("/").rsplit("/", 1)[-1].lower())
        )

    jobs: list[SourceJob] = []
    for model in selected_models:
        model_id = TABLE_MODELS[model]
        for scope in scopes:
            for method in GRAD_METHODS:
                rows = grad.loc[
                    grad["_display_model"].eq(model)
                    & grad["config.filter"].eq(scope)
                    & grad["config.score"].eq(method)
                ]
                jobs.append(
                    SourceJob(
                        model=model,
                        model_id=model_id,
                        method=method,
                        scope=scope,
                        kind="gradient",
                        source_path=_unique_source(
                            rows,
                            model=model,
                            method=f"{scope}/{method}",
                            label="gradient",
                        ),
                    )
                )
        if include_activation and model in ACT_MODELS:
            for method in ACT_METHODS:
                rows = act.loc[
                    act["_display_model"].eq(model)
                    & act[method_column].eq(method)
                ]
                jobs.append(
                    SourceJob(
                        model=model,
                        model_id=model_id,
                        method=method,
                        scope=MLP_DOWN_SCOPE,
                        kind="activation",
                        source_path=_unique_source(
                            rows, model=model, method=method, label="activation"
                        ),
                    )
                )
    model_order = {model: index for index, model in enumerate(TABLE_MODELS)}
    scope_order = {scope: index for index, scope in enumerate(SCOPES)}
    return sorted(
        jobs,
        key=lambda job: (
            model_order[job.model],
            scope_order[job.scope],
            METHOD_ORDER[job.method],
        ),
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_hash(payload: Mapping[str, Any], length: int = 16) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()[:length]


def make_job_id(
    *,
    model_id: str,
    method: str,
    source_path: str,
    source_sha256: str,
    iteration: int,
    dtype: str,
    evaluation_config: Mapping[str, Any],
) -> str:
    """Build a machine-independent identity for one completion record."""
    return _stable_hash(
        {
            "model": model_id,
            "method": method,
            "source_path": source_path,
            "source_sha256": source_sha256,
            "iteration": iteration,
            "dtype": dtype,
            "evaluation": evaluation_config,
        }
    )


def _relative_source(path: Path) -> str:
    absolute = path if path.is_absolute() else PROJECT_ROOT / path
    try:
        return absolute.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError as error:
        raise ValueError(f"source must be inside the project: {path}") from error


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-")


def evaluation_adapter_config(
    source_config: Mapping[str, Any],
    *,
    eval_samples: int,
    dtype: str | None,
    device_map: str | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return runtime adapter config and stable evaluation identity."""
    config = copy.deepcopy(dict(source_config))
    datasets = config.get("datasets")
    if not isinstance(datasets, dict):
        raise ValueError("canonical gradient source has no datasets config")
    evaluation = datasets.get("evaluation")
    if not isinstance(evaluation, list) or not evaluation:
        raise ValueError("canonical gradient source has no evaluation datasets")
    for dataset in evaluation:
        if not isinstance(dataset, dict):
            raise ValueError("evaluation dataset config must be a mapping")
    # Accuracy uses the larger confirmation set. Keep the existing perplexity
    # dataset sizes: PPL is supporting evidence, not the quantity being confirmed.
    config["accuracy_samples"] = eval_samples
    datasets["activations"] = None
    config["act_topk_k"] = None
    if dtype is not None:
        config["dtype"] = dtype
    if device_map is not None:
        config["device_map"] = device_map
    identity = {
        "accuracy_tasks": list(config.get("accuracy_tasks", [])),
        "datasets": copy.deepcopy(evaluation),
        "samples_per_task": eval_samples,
    }
    return config, identity


def _load_gradient_config(path: Path) -> dict[str, Any]:
    if path.suffix == ".zst":
        import zstandard

        stream = zstandard.open(path, "rt", encoding="utf-8")
    else:
        stream = path.open(encoding="utf-8")
    with stream:
        config = json.load(stream).get("config")
    if not isinstance(config, dict):
        raise ValueError(f"launch result has no config object: {path}")
    return config


def materialize_jobs(
    source_jobs: Sequence[SourceJob],
    *,
    out_dir: Path,
    eval_samples: int,
    dtype: str | None,
    device_map: str | None,
) -> list[RuntimeJob]:
    """Attach source fingerprints, evaluation configs, IDs, and output paths."""
    canonical = {
        job.model: job
        for job in source_jobs
        if (
            job.kind == "gradient"
            and job.scope == MLP_DOWN_SCOPE
            and job.method == "abs_grad_x_w"
        )
    }
    jobs: list[RuntimeJob] = []
    for job in source_jobs:
        source_path = (
            job.source_path
            if job.source_path.is_absolute()
            else PROJECT_ROOT / job.source_path
        )
        canonical_job = canonical.get(job.model)
        if canonical_job is None:
            raise ValueError(f"no canonical abs_grad_x_w source for {job.model}")
        canonical_path = (
            canonical_job.source_path
            if canonical_job.source_path.is_absolute()
            else PROJECT_ROOT / canonical_job.source_path
        )
        for path in (source_path, canonical_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        source_sha = file_sha256(source_path)
        canonical_sha = file_sha256(canonical_path)
        adapter_config, eval_config = evaluation_adapter_config(
            _load_gradient_config(canonical_path),
            eval_samples=eval_samples,
            dtype=dtype,
            device_map=device_map,
        )
        runtime_dtype = str(adapter_config.get("dtype", ""))
        source_relative = _relative_source(source_path)
        canonical_relative = _relative_source(canonical_path)
        job_id = make_job_id(
            model_id=job.model_id,
            method=job.method,
            source_path=source_relative,
            source_sha256=source_sha,
            iteration=ITERATION,
            dtype=runtime_dtype,
            evaluation_config=eval_config,
        )
        baseline_id = make_job_id(
            model_id=job.model_id,
            method="baseline",
            source_path=canonical_relative,
            source_sha256=canonical_sha,
            iteration=0,
            dtype=runtime_dtype,
            evaluation_config=eval_config,
        )
        prefix = _safe_name(job.model)
        # Preserve Table 1's existing filenames so completed MLP-DOWN records
        # are found without migration. Broader scopes need an extra component.
        scope_component = (
            "" if job.scope == MLP_DOWN_SCOPE else f"__{job.scope}"
        )
        jobs.append(
            RuntimeJob(
                source=replace(job, source_path=source_path),
                source_sha256=source_sha,
                canonical_source_path=canonical_path,
                canonical_source_sha256=canonical_sha,
                adapter_config=adapter_config,
                evaluation_config=eval_config,
                job_id=job_id,
                output_path=out_dir
                / f"{prefix}{scope_component}__{job.method}__{job_id}.json",
                baseline_job_id=baseline_id,
                baseline_output_path=out_dir
                / f"{prefix}__baseline__{baseline_id}.json",
            )
        )
    return jobs


def _atomic_json_write(record: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _has_accuracy_metrics(record: Mapping[str, Any]) -> bool:
    eval_result = record.get("eval_result")
    if not (
        isinstance(eval_result, Mapping)
        and isinstance(eval_result.get("acc"), Mapping)
        and bool(eval_result["acc"])
    ):
        return False
    requested = record.get("evaluation_samples_per_task")
    if not isinstance(requested, int):
        return False
    return all(
        isinstance(result, Mapping) and result.get("n_samples") == requested
        for result in eval_result["acc"].values()
    )


def _load_completion(path: Path, expected_job_id: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if (
        not isinstance(record, dict)
        or record.get("job_id") != expected_job_id
        or not _has_accuracy_metrics(record)
    ):
        return None
    return record


def _completion_record(
    job: RuntimeJob,
    *,
    method: str,
    iteration: int,
    job_id: str,
    source_path: Path,
    source_sha256: str,
    eval_result: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "job_id": job_id,
        "scope": MLP_DOWN_SCOPE if method == "baseline" else job.source.scope,
        "model": job.source.model,
        "model_id": job.source.model_id,
        "method": method,
        "iteration": iteration,
        "evaluation_samples_per_task": job.evaluation_config["samples_per_task"],
        "evaluation_config": job.evaluation_config,
        "dtype": str(job.adapter_config.get("dtype", "")),
        "device_map": str(job.adapter_config.get("device_map", "")),
        "source_path": _relative_source(source_path),
        "source_sha256": source_sha256,
        "eval_result": dict(eval_result),
    }


def _apply_gradient_source(model: Any, job: SourceJob) -> None:
    from fragile_weights.grad_based.base.grad_helpers import apply_sparse_removals
    from fragile_weights.grad_based.results import FragileWeightsLaunchResult

    source = FragileWeightsLaunchResult.load(job.source_path)
    if (
        source.config.get("filter") != job.scope
        or source.config.get("score") != job.method
        or display_model(str(source.config.get("model"))) != job.model
    ):
        raise ValueError(f"gradient source metadata does not match job: {job}")
    mode = source.validate_for_replay(iterations=ITERATION)
    if mode != "sparse" or source.history[-1].iteration < ITERATION:
        raise ValueError(
            f"source is not a complete sparse launch: {job.source_path}"
        )
    for step in source.history[1 : ITERATION + 1]:
        apply_sparse_removals(model, step.sparse_removed_params or [])


def _activation_weight_info(record: Mapping[str, Any]) -> Any:
    from fragile_weights.act_based.core import WeightInfo

    values = dict(record)
    if isinstance(values.get("idx"), list):
        values["idx"] = tuple(values["idx"])
    return WeightInfo(**values)


def _apply_activation_source(model: Any, job: SourceJob) -> None:
    from fragile_weights.act_based.model_wrapper import ModelWrapper
    from fragile_weights.common import util

    source = util.load_lz4_msgpack_obj(job.source_path)
    info = source.get("info", {})
    params = info.get("experiment_params", {})
    names = info.get("experiment_params_names", {})
    method = names.get("get_weights_fn", params.get("get_weights_fn"))
    layer_type = names.get("la_layer_type", params.get("la_layer_type"))
    source_model = names.get("model", params.get("model"))
    if (
        method != job.method
        or str(layer_type).lower() != "mlpdown"
        or display_model(str(source_model)) != job.model
    ):
        raise ValueError(f"activation source metadata does not match job: {job}")
    history = source.get("inference_infos")
    if not isinstance(history, list) or len(history) <= ITERATION:
        raise ValueError(f"activation source does not reach iteration {ITERATION}")
    wrapper = ModelWrapper(model)
    for position, step in enumerate(history[1 : ITERATION + 1], start=1):
        if int(step.get("iteration", position)) != position:
            raise ValueError(
                f"non-contiguous activation history: {job.source_path}"
            )
        removals = [
            _activation_weight_info(record)
            for record in (step.get("weights_removed") or [])
        ]
        if not removals:
            raise ValueError(f"activation iteration {position} has no removals")
        wrapper.remove_weights(removals)


def run_job(job: RuntimeJob) -> None:
    """Run one intervention, piggybacking the model baseline on abs_grad_x_w."""
    from fragile_weights.common import util
    from fragile_weights.grad_based.model_adapter_dict import MODEL_ADAPTER_DICT

    completed = _load_completion(job.output_path, job.job_id)
    baseline = _load_completion(job.baseline_output_path, job.baseline_job_id)
    if completed is not None:
        if baseline is None:
            raise ValueError(
                f"intervention is complete but baseline is missing: {job.output_path}"
            )
        util.log.info("reusing completed reevaluation: %s", job.output_path)
        return
    if baseline is None and job.source.method != "abs_grad_x_w":
        raise ValueError(
            f"baseline must be created by abs_grad_x_w before {job.source.method}: "
            f"{job.source.model}"
        )

    adapter_type = job.adapter_config.get("type", job.adapter_config.get("mode", "llm"))
    if adapter_type != "llm":
        raise ValueError(
            f"reevaluation supports only LLM adapters, got {adapter_type!r}"
        )
    adapter = MODEL_ADAPTER_DICT[adapter_type].from_config(job.adapter_config)
    expected_samples = job.evaluation_config["samples_per_task"]
    adapter_config = getattr(adapter, "config", None)
    if adapter_config is None or not hasattr(adapter_config, "accuracy_samples"):
        raise RuntimeError("LLM adapter does not expose accuracy_samples")
    configured_samples = adapter_config.accuracy_samples
    if configured_samples != expected_samples:
        raise RuntimeError(
            f"adapter uses accuracy_samples={configured_samples}, expected "
            f"{expected_samples}; stop rather than writing an invalid reevaluation"
        )
    util.log.info("reevaluating accuracy with %d samples per task", configured_samples)
    try:
        if baseline is None:
            baseline_eval = adapter.evaluate()
            if not isinstance(baseline_eval, Mapping):
                raise RuntimeError("baseline evaluation returned no metrics")
            record = _completion_record(
                job,
                method="baseline",
                iteration=0,
                job_id=job.baseline_job_id,
                source_path=job.canonical_source_path,
                source_sha256=job.canonical_source_sha256,
                eval_result=baseline_eval,
            )
            _atomic_json_write(record, job.baseline_output_path)

        if job.source.kind == "gradient":
            _apply_gradient_source(adapter.target_model, job.source)
        else:
            _apply_activation_source(adapter.target_model, job.source)
        eval_result = adapter.evaluate()
        if not isinstance(eval_result, Mapping):
            raise RuntimeError("intervention evaluation returned no metrics")
        record = _completion_record(
            job,
            method=job.source.method,
            iteration=ITERATION,
            job_id=job.job_id,
            source_path=job.source.source_path,
            source_sha256=job.source_sha256,
            eval_result=eval_result,
        )
        _atomic_json_write(record, job.output_path)
    finally:
        del adapter
        util.free_accelerator_memory()


def _flatten_metrics(eval_result: Mapping[str, Any]) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    accuracy = eval_result.get("acc")
    if isinstance(accuracy, Mapping):
        values = []
        for task, result in accuracy.items():
            if isinstance(result, Mapping):
                value = result.get("value")
                if value is None:
                    continue
                metrics[f"accuracy.{task}"] = float(value)
                if result.get("stderr") is not None:
                    metrics[f"accuracy_stderr.{task}"] = float(result["stderr"])
                if result.get("n_samples") is not None:
                    metrics[f"accuracy_n_samples.{task}"] = int(result["n_samples"])
            else:
                value = result
                metrics[f"accuracy.{task}"] = float(value)
            values.append(float(value))
        if values:
            metrics["accuracy"] = sum(values) / len(values)
    perplexity = eval_result.get("ppl")
    if isinstance(perplexity, Mapping):
        values = []
        for dataset, value in perplexity.items():
            metrics[f"perplexity.{dataset}"] = float(value)
            values.append(float(value))
        if values:
            metrics["perplexity"] = sum(values) / len(values)
    return metrics


def completion_records(out_dir: Path) -> list[dict[str, Any]]:
    records = []
    for path in sorted(out_dir.glob("*.json")):
        try:
            record = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if (
            isinstance(record, dict)
            and record.get("scope") in SCOPES
            and isinstance(record.get("job_id"), str)
            and _has_accuracy_metrics(record)
        ):
            records.append(record)
    return records


def write_derived_asset(
    out_dir: Path,
    asset_path: Path,
    *,
    expected_job_ids: set[str] | None = None,
) -> pd.DataFrame:
    """Regenerate the scope CSV atomically from valid completion records."""
    rows = []
    for record in completion_records(out_dir):
        if expected_job_ids is not None and record["job_id"] not in expected_job_ids:
            continue
        rows.append(
            {
                key: value
                for key, value in record.items()
                if key not in {"eval_result", "evaluation_config"}
            }
            | _flatten_metrics(record["eval_result"])
        )
    frame = pd.DataFrame.from_records(rows)
    if not frame.empty:
        frame = frame.sort_values(["model", "method"], kind="stable").reset_index(
            drop=True
        )
    asset_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        dir=asset_path.parent, prefix=f".{asset_path.name}.", suffix=".tmp.gz"
    )
    os.close(fd)
    try:
        frame.to_csv(
            temporary,
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, asset_path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--table",
        choices=("mlp-down", "scope-comparison", "all"),
        default="all",
        help="job matrix to run; 'all' updates both paper tables",
    )
    parser.add_argument("--grad-cache", type=Path, default=DEFAULT_GRAD_CACHE)
    parser.add_argument("--act-cache", type=Path, default=DEFAULT_ACT_CACHE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--mlp-asset", type=Path, default=DEFAULT_MLP_ASSET)
    parser.add_argument("--scope-asset", type=Path, default=DEFAULT_SCOPE_ASSET)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--eval-samples", type=int, default=1000)
    parser.add_argument("--calib-samples", type=int, default=8)
    parser.add_argument("--device-map", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--list-only", action="store_true")
    return parser.parse_args()


def _job_ids(jobs: Sequence[RuntimeJob]) -> set[str]:
    return {
        job_id
        for job in jobs
        for job_id in (job.job_id, job.baseline_job_id)
    }


def _write_assets(
    out_dir: Path,
    *,
    table: str,
    mlp_asset: Path,
    scope_asset: Path,
    mlp_jobs: Sequence[RuntimeJob],
    gradient_jobs: Sequence[RuntimeJob],
) -> None:
    if table in {"mlp-down", "all"}:
        write_derived_asset(
            out_dir, mlp_asset, expected_job_ids=_job_ids(mlp_jobs)
        )
    if table in {"scope-comparison", "all"}:
        write_derived_asset(
            out_dir, scope_asset, expected_job_ids=_job_ids(gradient_jobs)
        )


def main() -> None:
    args = parse_args()
    if args.eval_samples < 1:
        raise SystemExit("--eval-samples must be positive")
    gradient = pd.read_csv(args.grad_cache, low_memory=False)
    include_activation = args.table in {"mlp-down", "all"}
    requested_scopes = (
        (MLP_DOWN_SCOPE,) if args.table == "mlp-down" else SCOPES
    )
    activation = (
        pd.read_csv(args.act_cache, low_memory=False)
        if include_activation
        else None
    )
    source_jobs = discover_source_jobs(
        gradient,
        activation,
        calib_samples=args.calib_samples,
        scopes=requested_scopes,
        include_activation=include_activation,
    )
    all_jobs = materialize_jobs(
        source_jobs,
        out_dir=args.out_dir,
        eval_samples=args.eval_samples,
        dtype=args.dtype,
        device_map=args.device_map,
    )
    mlp_jobs = [
        job for job in all_jobs if job.source.scope == MLP_DOWN_SCOPE
    ]
    gradient_jobs = [job for job in all_jobs if job.source.kind == "gradient"]
    if args.table == "mlp-down":
        table_jobs = mlp_jobs
    elif args.table == "scope-comparison":
        table_jobs = gradient_jobs
    else:
        table_jobs = all_jobs

    selected_models = (
        {display_model(model) for model in args.models}
        if args.models
        else set(TABLE_MODELS)
    )
    jobs = [job for job in table_jobs if job.source.model in selected_models]
    for job in jobs:
        status = (
            "complete"
            if _load_completion(job.output_path, job.job_id)
            else "pending"
        )
        print(
            f"{status:8} {job.source.model:28} {job.source.scope:34} "
            f"{job.source.method:16} iteration={ITERATION} "
            f"accuracy_samples={job.evaluation_config['samples_per_task']} "
            f"id={job.job_id} source={job.source.source_path}"
        )
    if args.list_only:
        return

    for job in jobs:
        run_job(job)
        _write_assets(
            args.out_dir,
            table=args.table,
            mlp_asset=args.mlp_asset,
            scope_asset=args.scope_asset,
            mlp_jobs=mlp_jobs,
            gradient_jobs=gradient_jobs,
        )
    _write_assets(
        args.out_dir,
        table=args.table,
        mlp_asset=args.mlp_asset,
        scope_asset=args.scope_asset,
        mlp_jobs=mlp_jobs,
        gradient_jobs=gradient_jobs,
    )


if __name__ == "__main__":
    main()
