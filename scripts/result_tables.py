"""Cached, iteration-level tables for experiment result files."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable: Any, **_: Any) -> Any:
        return iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_METADATA_COLUMNS = (
    "source_path",
    "source_size",
    "source_mtime_ns",
    "source_digest",
)


def _source_path(path: Path) -> str:
    """Return a path relative to the repository root."""
    return path.resolve().relative_to(PROJECT_ROOT).as_posix()


def _source_digest(path: Path) -> str:
    """Return a portable content fingerprint for a result file."""
    digest = hashlib.blake2b(digest_size=16)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_metadata(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "source_path": _source_path(path),
        "source_size": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        "source_digest": _source_digest(path),
    }


def _portable_string(value: str) -> str:
    """Remove host-specific prefixes from serialized absolute paths."""
    path = Path(value)
    if not path.is_absolute():
        return value
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        # Historical results may have been produced in another checkout. Keep
        # the repository-relative suffix when it has a recognizable anchor.
        for anchor in ("results", "assets"):
            if anchor in path.parts:
                return Path(*path.parts[path.parts.index(anchor) :]).as_posix()
        return path.name


def _json_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return _portable_string(value)
    if isinstance(value, Path):
        return _portable_string(str(value))
    if isinstance(value, Mapping) or isinstance(value, (list, tuple, set)):
        return json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))
    return str(value)


def _flatten_mapping(
    mapping: Mapping[str, Any], prefix: str, output: dict[str, Any]
) -> None:
    for key, value in mapping.items():
        column = f"{prefix}.{key}"
        if isinstance(value, Mapping):
            _flatten_mapping(value, column, output)
        else:
            output[column] = _json_scalar(value)


def _numeric_mean(values: Sequence[Any]) -> float | None:
    numbers: list[float] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            numbers.append(number)
    return sum(numbers) / len(numbers) if numbers else None


def _grad_n_params(history: Any) -> int | None:
    """Read the model parameter count from iteration-zero metadata."""
    if not isinstance(history, list):
        return None
    baselines = [step for step in history if step.get("iteration", 0) == 0]
    if len(baselines) != 1:
        return None
    rm_stats = baselines[0].get("rm_param_stats")
    rm_info = rm_stats.get("rm_info") if isinstance(rm_stats, Mapping) else None
    if not isinstance(rm_info, Mapping) or not rm_info:
        return None
    total = 0
    for removal in rm_info.values():
        parameter_info = (
            removal.get("parameter_info") if isinstance(removal, Mapping) else None
        )
        shape = (
            parameter_info.get("shape")
            if isinstance(parameter_info, Mapping)
            else None
        )
        if not isinstance(shape, list) or not all(
            isinstance(dimension, int) and dimension >= 0 for dimension in shape
        ):
            return None
        total += math.prod(shape)
    return total


def _grad_metrics(eval_result: Any) -> dict[str, float]:
    if not isinstance(eval_result, Mapping):
        return {}
    metrics: dict[str, float] = {}
    accuracy = eval_result.get("acc")
    if isinstance(accuracy, Mapping):
        values = []
        for task, result in accuracy.items():
            value = result.get("value") if isinstance(result, Mapping) else result
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            metrics[f"accuracy.{task}"] = number
            values.append(number)
        mean = _numeric_mean(values)
        if mean is not None:
            metrics["accuracy"] = mean
    else:
        try:
            metrics["accuracy"] = float(eval_result["accuracy"])
        except (KeyError, TypeError, ValueError):
            pass

    perplexity = eval_result.get("ppl")
    if isinstance(perplexity, Mapping):
        values = []
        for dataset, value in perplexity.items():
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            metrics[f"perplexity.{dataset}"] = number
            values.append(number)
        mean = _numeric_mean(values)
        if mean is not None:
            metrics["perplexity"] = mean
    elif perplexity is not None:
        try:
            metrics["perplexity"] = float(perplexity)
        except (TypeError, ValueError):
            pass
    return metrics


def _act_metrics(eval_result: Any) -> dict[str, float]:
    if not isinstance(eval_result, Mapping):
        return {}
    metrics: dict[str, float] = {}
    accuracy = eval_result.get("acc")
    if isinstance(accuracy, Mapping):
        task_results = accuracy.get("results", accuracy)
        if isinstance(task_results, Mapping):
            values = []
            for task, result in task_results.items():
                value = (
                    result.get("acc,none", result.get("acc", result.get("value")))
                    if isinstance(result, Mapping)
                    else result
                )
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    continue
                metrics[f"accuracy.{task}"] = number
                values.append(number)
            mean = _numeric_mean(values)
            if mean is not None:
                metrics["accuracy"] = mean

    perplexity = eval_result.get("ppl")
    if isinstance(perplexity, Mapping):
        values = []
        for dataset, value in perplexity.items():
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            metrics[f"perplexity.{dataset}"] = number
            values.append(number)
        mean = _numeric_mean(values)
        if mean is not None:
            metrics["perplexity"] = mean
    elif perplexity is not None:
        try:
            metrics["perplexity"] = float(perplexity)
        except (TypeError, ValueError):
            pass
    return metrics


def _build_gradient_result_table(paths: Sequence[Path]) -> pd.DataFrame:
    """Parse gradient-based launches into one row per iteration."""
    from fragile_weights.common import util

    rows: list[dict[str, Any]] = []
    for path in paths:
        result = util.load_json(path)
        config = result.get("config")
        if not isinstance(config, Mapping):
            raise ValueError(f"launch result has no config object: {path}")
        model_type = str(config.get("mode") or config.get("type") or "")
        replay = config.get("replay")
        seed = (
            replay.get("seed", config.get("seed"))
            if isinstance(replay, Mapping)
            else config.get("seed")
        )
        history = result.get("history")
        if not isinstance(history, list):
            raise ValueError(f"launch result has no history list: {path}")
        common: dict[str, Any] = {
            **_source_metadata(path),
            "launch": path.stem,
            "model": _portable_string(str(config.get("model", path.stem))),
            "model_type": model_type,
            "seed": seed,
            "replay_randomize": (
                bool(replay.get("randomize", False))
                if isinstance(replay, Mapping)
                else False
            ),
            "replay_x_factor": (
                replay.get("x_factor") if isinstance(replay, Mapping) else None
            ),
            "n_params": _grad_n_params(history),
        }
        _flatten_mapping(config, "config", common)
        cumulative_removed = 0
        for step in sorted(history, key=lambda item: item.get("iteration", 0)):
            rm_stats = step.get("rm_param_stats")
            rm_info = (
                rm_stats.get("rm_info", {}) if isinstance(rm_stats, Mapping) else {}
            )
            step_removed = sum(
                int(removal.get("n_removed", 0))
                for removal in rm_info.values()
                if isinstance(removal, Mapping)
            )
            cumulative_removed += step_removed
            row = {
                **common,
                "iteration": step.get("iteration", 0),
                "removed_weights_step": step_removed,
                "removed_weights": cumulative_removed,
                **_grad_metrics(step.get("eval_result")),
            }
            collector = step.get("act_collector")
            modules = (
                collector.get("topk_per_module")
                if isinstance(collector, Mapping)
                else None
            )
            if isinstance(modules, Mapping):
                values = [
                    activation.get("value")
                    for activations in modules.values()
                    if isinstance(activations, list)
                    for activation in activations
                    if isinstance(activation, Mapping)
                    and activation.get("value") is not None
                ]
                maximum = max((float(value) for value in values), default=None)
                if maximum is not None:
                    row["max_activation"] = maximum
            rows.append(row)
    return pd.DataFrame.from_records(rows).convert_dtypes(convert_integer=False)


def _act_max_activation(activation_info: Any) -> float | None:
    if not isinstance(activation_info, Mapping):
        return None
    topk = activation_info.get("transformer_block_topk")
    if not isinstance(topk, list) or not topk or not isinstance(topk[0], Mapping):
        return None
    value = topk[0].get("value")
    return abs(float(value)) if value is not None else None


def _build_activation_result_table(paths: Sequence[Path]) -> pd.DataFrame:
    """Parse activation-based launches into one row per iteration."""
    from fragile_weights.common import util

    rows: list[dict[str, Any]] = []
    for path in paths:
        experiment = util.load_lz4_msgpack_obj(path)
        info = experiment.get("info", {})
        params = info.get("experiment_params", {})
        names = info.get("experiment_params_names", {})
        model = str(names.get("model", params.get("model", path.stem)))
        common: dict[str, Any] = {
            **_source_metadata(path),
            "launch": path.stem,
            "model": model,
            "model_type": "llm",
            "seed": params.get("seed"),
            "randomized": bool(
                params.get("rand_d1")
                or params.get("rand_d2")
                or params.get("randomize_x_factor")
            ),
        }
        if isinstance(params, Mapping):
            _flatten_mapping(params, "param", common)
        if isinstance(names, Mapping):
            _flatten_mapping(names, "param_name", common)

        cumulative_removed = 0
        for position, inference in enumerate(experiment.get("inference_infos", [])):
            removed = len(inference.get("weights_removed") or [])
            cumulative_removed += removed
            row = {
                **common,
                "iteration": inference.get("iteration", position),
                "removed_weights_step": removed,
                "removed_weights": cumulative_removed,
                **_act_metrics(inference.get("eval_results")),
            }
            maximum = _act_max_activation(inference.get("activation_info"))
            if maximum is not None:
                row["max_activation"] = maximum
            rows.append(row)
    return pd.DataFrame.from_records(rows).convert_dtypes(convert_integer=False)


def _parse_result_file(path: Path, *, builder: Any) -> list[dict[str, Any]]:
    """Return compact rows only, never the full decoded launch."""
    try:
        return builder([path]).to_dict(orient="records")
    except Exception as exc:
        raise RuntimeError(f"Failed to parse result file: {path}") from exc


def _build_result_table(
    paths: Sequence[Path], *, builder: Any, workers: int | None
) -> pd.DataFrame:
    if workers is not None and workers < 1:
        raise ValueError("workers must be a positive integer")
    if not paths:
        return builder(paths)
    if workers == 1 or len(paths) == 1:
        rows = [
            row
            for path in paths
            for row in _parse_result_file(path, builder=builder)
        ]
        return pd.DataFrame.from_records(rows).convert_dtypes(convert_integer=False)
    rows: list[dict[str, Any]] = []
    # map preserves input order; only the parent constructs and writes the cache.
    with ProcessPoolExecutor(max_workers=workers) as executor:
        batches = executor.map(partial(_parse_result_file, builder=builder), paths)
        for batch in tqdm(batches, total=len(paths), desc="Parsing results", unit="file"):
            rows.extend(batch)
    return pd.DataFrame.from_records(rows).convert_dtypes(convert_integer=False)


def build_gradient_result_table(
    paths: Sequence[Path], *, workers: int | None = None
) -> pd.DataFrame:
    """Parse launches in parallel; None uses the executor's CPU-count default."""
    return _build_result_table(paths, builder=_build_gradient_result_table, workers=workers)


def build_activation_result_table(
    paths: Sequence[Path], *, workers: int | None = None
) -> pd.DataFrame:
    """Parse activation launches in parallel, or sequentially with workers=1."""
    return _build_result_table(paths, builder=_build_activation_result_table, workers=workers)


def _write_cache(frame: pd.DataFrame, cache_path: Path) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if not frame.empty:
        sort_columns = [
            column for column in ("source_path", "iteration") if column in frame.columns
        ]
        frame = frame.sort_values(sort_columns, kind="stable").reset_index(drop=True)
        ordered_columns = [
            *CACHE_METADATA_COLUMNS,
            *sorted(set(frame.columns) - set(CACHE_METADATA_COLUMNS)),
        ]
        frame = frame.loc[:, ordered_columns]
    temporary = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp.gz")
    frame.to_csv(
        temporary,
        compression={"method": "gzip", "mtime": 0},
        index=False,
    )
    temporary.replace(cache_path)


def _load_or_build_table(
    paths: Sequence[Path],
    cache_path: Path,
    *,
    builder: Any,
    rebuild: bool,
    workers: int | None = None,
    required_columns: Sequence[str] = (),
) -> pd.DataFrame:
    if workers is not None and workers < 1:
        raise ValueError("workers must be a positive integer")
    requested_paths = {_source_path(Path(path)): Path(path).resolve() for path in paths}
    existing_paths = {
        source: path for source, path in requested_paths.items() if path.is_file()
    }

    if rebuild or not cache_path.is_file():
        missing = set(requested_paths) - set(existing_paths)
        if missing:
            raise FileNotFoundError(f"source result files do not exist: {sorted(missing)}")
        if not existing_paths:
            raise FileNotFoundError(f"result cache does not exist: {cache_path}")
        frame = builder(sorted(existing_paths.values()), workers=workers)
        _write_cache(frame, cache_path)
        return frame

    frame = pd.read_csv(cache_path, compression="gzip")
    missing_columns = set(CACHE_METADATA_COLUMNS) - set(frame.columns)
    if missing_columns:
        raise ValueError(
            f"result cache is missing metadata columns: {sorted(missing_columns)}; "
            "rebuild the cache with --rebuild-cache"
        )
    if not requested_paths:
        return frame

    cached_metadata = (
        frame.loc[:, CACHE_METADATA_COLUMNS]
        .drop_duplicates("source_path")
        .set_index("source_path")
    )
    changed_paths = []
    missing_required_columns = set(required_columns) - set(frame.columns)
    force_rebuild_sources = set(existing_paths) if missing_required_columns else {
        source
        for source in existing_paths
        if source in cached_metadata.index
        and any(
            frame.loc[frame["source_path"].eq(source), column].isna().all()
            for column in required_columns
        )
    }
    metadata_updates: dict[str, dict[str, Any]] = {}
    for source, path in existing_paths.items():
        if source in force_rebuild_sources:
            changed_paths.append(path)
            continue
        stat = path.stat()
        if source not in cached_metadata.index:
            changed_paths.append(path)
            continue
        metadata = cached_metadata.loc[source]
        same_size = int(metadata["source_size"]) == stat.st_size
        same_mtime = int(metadata["source_mtime_ns"]) == stat.st_mtime_ns
        if same_size and same_mtime:
            continue

        cached_digest = metadata["source_digest"]
        current_digest = _source_digest(path) if same_size else None
        if (
            current_digest is not None
            and pd.notna(cached_digest)
            and str(cached_digest) == current_digest
        ):
            metadata_updates[source] = {
                "source_size": stat.st_size,
                "source_mtime_ns": stat.st_mtime_ns,
                "source_digest": current_digest,
            }
        else:
            changed_paths.append(path)

    if changed_paths:
        changed_sources = {_source_path(path) for path in changed_paths}
        retained = frame.loc[~frame["source_path"].isin(changed_sources)]
        updated = builder(sorted(changed_paths), workers=workers)
        frame = pd.concat([retained, updated], ignore_index=True, sort=False)

    if metadata_updates:
        for source, values in metadata_updates.items():
            mask = frame["source_path"].eq(source)
            for column, value in values.items():
                frame.loc[mask, column] = value

    if changed_paths or metadata_updates:
        _write_cache(frame, cache_path)

    selected = frame.loc[frame["source_path"].isin(requested_paths)].copy()
    missing = set(requested_paths) - set(selected["source_path"])
    if missing:
        raise ValueError(f"result cache contains no rows for: {sorted(missing)}")
    return selected


def cached_source_paths(cache_path: Path) -> list[Path]:
    """Return the unique source paths recorded in a derived result table."""
    if not cache_path.is_file():
        return []
    frame = pd.read_csv(cache_path, compression="gzip", usecols=["source_path"])
    return sorted(Path(path) for path in frame["source_path"].drop_duplicates())


def load_or_build_gradient_result_table(
    paths: Sequence[Path], cache_path: Path, *, rebuild: bool = False,
    workers: int | None = None,
) -> pd.DataFrame:
    return _load_or_build_table(
        paths,
        cache_path,
        builder=build_gradient_result_table,
        rebuild=rebuild,
        workers=workers,
        required_columns=("n_params",),
    )


def load_or_build_activation_result_table(
    paths: Sequence[Path], cache_path: Path, *, rebuild: bool = False,
    workers: int | None = None,
) -> pd.DataFrame:
    return _load_or_build_table(
        paths,
        cache_path,
        builder=build_activation_result_table,
        rebuild=rebuild,
        workers=workers,
    )


def filter_result_table(
    frame: pd.DataFrame,
    filters: Sequence[tuple[str, Any]],
    *,
    prefixes: Sequence[str],
) -> pd.DataFrame:
    """Filter a cached table by flattened experiment/config parameters."""
    if not filters:
        return frame.copy()
    filtered = frame
    for key, expected in filters:
        columns = [f"{prefix}.{key}" for prefix in prefixes]
        columns = [column for column in columns if column in filtered.columns]
        if not columns:
            filtered = filtered.iloc[0:0]
            break
        expected_values = expected if isinstance(expected, list) else [expected]
        mask = pd.Series(False, index=filtered.index)
        for column in columns:
            for value in expected_values:
                mask |= filtered[column].eq(value)
        filtered = filtered.loc[mask]
    if filtered.empty:
        criteria = " ".join(f"{key}={value!r}" for key, value in filters)
        raise ValueError(f"no result rows match filters: {criteria}")
    return filtered.copy()
