import math
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Generator, Literal

import numpy as np
import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from fragile_weights.common import util
from fragile_weights.common.util import log
from fragile_weights.grad_based.base.parameter_filters import (
    ParameterInfo,
    get_parameter_infos,
)


class SingleParameterRemovalInfo(BaseModel):
    parameter_info: ParameterInfo
    n_removed: int


class ParameterRemovalInfo(BaseModel):
    rm_info: dict[str, SingleParameterRemovalInfo] = Field(default_factory=dict)


class WeightInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    parameter_info: ParameterInfo
    index: tuple[int, ...]
    # Random removals have no computed score or gradient.
    score: float | None
    gradient: float | None
    weight_before: float

    @property
    def parameter_name(self) -> str:
        return self.parameter_info.parameter_name


def get_sparse_param_removal_info(
    weight_info_arr: list[WeightInfo],
) -> ParameterRemovalInfo:
    parameter_removal_info = ParameterRemovalInfo()
    for weight_info in weight_info_arr:
        param_name = weight_info.parameter_name
        if param_name not in parameter_removal_info.rm_info:
            parameter_removal_info.rm_info[param_name] = SingleParameterRemovalInfo(
                parameter_info=weight_info.parameter_info,
                n_removed=0,
            )
        parameter_removal_info.rm_info[param_name].n_removed += 1
    return parameter_removal_info


def collect_loss_gradients(
    model: nn.Module,
    grad_fn: Callable[[nn.Module, dict[str, Any]], torch.Tensor],
    batches: Iterable[dict[str, Any]],
    parameter_names: tuple[str, ...],
    *,
    all_grads_on_collection: bool = False,
) -> None:
    """Accumulate gradients from an iterable of already-collated batches."""
    parameters = dict(model.named_parameters())
    previous_requires_grad = {
        name: parameter.requires_grad for name, parameter in parameters.items()
    }
    wanted = set(parameter_names)
    try:
        for name, parameter in parameters.items():
            if all_grads_on_collection:
                parameter.requires_grad_(True)
            else:
                parameter.requires_grad_(name in wanted)
        model.eval()
        model.zero_grad(set_to_none=True)
        for m_idx, input_data in enumerate(batches, 1):
            start = time.perf_counter()
            loss = grad_fn(model, input_data)
            log.info(
                "micro-batch %d forward complete in %.2fs",
                m_idx,
                time.perf_counter() - start,
            )
            start = time.perf_counter()
            loss.backward()
            log.info(
                "micro-batch %d backward complete in %.2fs",
                m_idx,
                time.perf_counter() - start,
            )
    except Exception:
        model.zero_grad(set_to_none=True)
        raise
    finally:
        for name, parameter in parameters.items():
            parameter.requires_grad_(previous_requires_grad[name])


def select_sparse_global_topk(
    model: nn.Module,
    parameter_names: tuple[str, ...],
    score_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    k: int,
    chunk_size: int = 4_000_000,
    gradient_required: bool = True,
) -> list[WeightInfo]:
    """Chunked exact global top-k with O(k * number-of-chunks) candidates."""
    parameters = dict(model.named_parameters())
    parameter_infos = get_parameter_infos(model)
    candidates: list[tuple[torch.Tensor, torch.Tensor, str]] = []
    for name, chunk_start, chunk_end, scores, eligible in _iter_eligible_scores(
        model,
        parameter_names,
        score_fn,
        chunk_size,
        gradient_required=gradient_required,
    ):
        eligible_count = int(eligible.sum())
        if eligible_count == 0:
            continue

        masked_scores = scores.masked_fill(~eligible, -torch.inf)
        # taking min so we don't get non-eligible candidates
        local_k = min(k, eligible_count)
        values, indices = torch.topk(masked_scores, local_k)
        candidates.append(
            (
                values.cpu(),
                (indices + chunk_start).cpu(),
                name,
            )
        )
    if not candidates:
        raise RuntimeError("no eligible gradient scores were produced")

    # topk returns _ordered_ results, and we use that to
    # take the max (the first elem) of top-k scores from all parameters
    values = torch.cat([candidate[0] for candidate in candidates])

    # taking (sorted) top-k scores across the above maximums
    # and building an offset list to map back to the original parameter and index
    global_k = min(k, values.numel())
    top_values, top_positions = torch.topk(values, global_k)
    offsets = []
    current = 0
    for candidate_values, _, _ in candidates:
        offsets.append((current, current + candidate_values.numel()))
        current += candidate_values.numel()

    selected: list[WeightInfo] = []
    for score, candidate_position in zip(top_values.tolist(), top_positions.tolist()):
        for candidate_index, (start, end) in enumerate(offsets):
            if start <= candidate_position < end:
                candidate_values, candidate_indices, name = candidates[candidate_index]
                local = candidate_position - start
                flat_index = int(candidate_indices[local])
                parameter = parameters[name]
                gradient = parameter.grad
                if gradient_required and gradient is None:
                    raise RuntimeError("grad disappeared")
                selected.append(
                    WeightInfo(
                        parameter_info=parameter_infos[name],
                        index=tuple(
                            map(int, np.unravel_index(flat_index, parameter.shape))
                        ),
                        score=float(score),
                        gradient=(
                            float(gradient.reshape(-1)[flat_index])
                            if gradient is not None
                            else None
                        ),
                        weight_before=float(parameter.detach().reshape(-1)[flat_index]),
                    )
                )
                break
    selected.sort(
        key=lambda item: item.score if item.score is not None else -math.inf,
        reverse=True,
    )
    return selected


def apply_sparse_removals_randomized(
    model: nn.Module,
    selected: Sequence[WeightInfo],
    x_factor: int,
    *,
    removed_weights: list[WeightInfo] | None = None,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, int]:
    """Replace selected removals with random ones; optionally record their values."""
    if x_factor < 1:
        raise ValueError("x_factor must be at least 1")
    if seed is not None and rng is not None:
        raise ValueError("seed and rng cannot both be provided")
    if rng is None and seed is not None:
        rng = np.random.default_rng(seed)

    selected_param_names = {w.parameter_name for w in selected}
    n_zeroed_dict = {}
    for param_name in selected_param_names:
        parameter = model.get_parameter(param_name)
        n_zeroed_dict[param_name] = parameter.numel() - int(
            torch.count_nonzero(parameter).item()
        )

    counts: dict[str, int] = {}
    with torch.no_grad():
        for item in selected:
            parameter_name = item.parameter_name
            parameter = model.get_parameter(parameter_name)
            param_numel = parameter.numel()
            n_zeroed = n_zeroed_dict[parameter_name]
            available = param_numel - n_zeroed
            if x_factor > available:
                raise ValueError(
                    f"cannot randomly remove {x_factor} weights from {parameter_name}: "
                    f"only {available} eligible weights remain"
                )

            flat_parameter = parameter.reshape(-1)

            # it's inefficient since we remove weights one by one
            # use dense removal if you want to to remove huge amounts of weights
            random_idxs: list[int] = []
            while len(random_idxs) < x_factor:
                idx = int(
                    rng.integers(param_numel)
                    if rng is not None
                    else np.random.randint(param_numel)
                )

                if flat_parameter[idx] != 0:
                    # random_idxs.add(idx)
                    prev_val = float(flat_parameter[idx])
                    flat_parameter[idx] = 0
                    n_zeroed_dict[parameter_name] += 1
                    random_idxs.append(idx)

                    # a hack to make random remval results compatible with
                    # usual removal results
                    if removed_weights is not None:
                        removed_weights.append(
                            WeightInfo(
                                parameter_info=item.parameter_info,
                                index=tuple(
                                    map(int, np.unravel_index(idx, parameter.shape))
                                ),
                                score=None,
                                gradient=None,
                                weight_before=prev_val,
                            )
                        )

            random_idxs.sort()
            counts[parameter_name] = counts.get(parameter_name, 0) + len(random_idxs)

            log.info(
                "randomly removed weights %s from parameter %s (%d removed "
                "out of %d elements)",
                sorted(random_idxs),
                parameter_name,
                len(random_idxs),
                param_numel,
            )
    return counts


def apply_sparse_removals(
    model: nn.Module,
    selected: Sequence[WeightInfo],
) -> dict[str, int]:
    log.info(f"removing {selected}")
    parameters = dict(model.named_parameters())
    counts: dict[str, int] = {}
    grouped: dict[str, list[tuple[int, ...]]] = {}
    for item in selected:
        grouped.setdefault(item.parameter_name, []).append(item.index)
    with torch.no_grad():
        for name, indices in grouped.items():
            parameter = parameters[name]
            log.info(f"removing weight {indices} from parameter {name}")

            for index in indices:
                parameter[index] = 0
            counts[name] = len(indices)
    return counts


class MaskTensorRecord(BaseModel):
    """Metadata for one mask, optionally with its data cached in memory."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    parameter_info: ParameterInfo

    # we remove only a small part of the weights (0.001 to 0.01) and we
    # do it via
    # weight[mask] = 0
    # We set mask to 1 on elements we want to remove ("remove" semantics)
    # to avoid unnecessary "flip" operation, i.e., computing ~mask.
    # Previous version used "keep" semantics, and we set mask_semantics
    # to "keep" for backward compatibility
    mask_semantics: Literal["keep", "remove"] = "keep"

    # Runtime representations are excluded from the JSON manifest. Neither is
    # present on a disk-backed record; both may never be present together.
    mask: np.ndarray | None = Field(default=None, exclude=True)
    compressed_mask: bytes | None = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def check_storage_representation(self) -> "MaskTensorRecord":
        if self.mask is not None and self.compressed_mask is not None:
            raise ValueError("mask and compressed_mask cannot both be present")
        return self

    @computed_field
    @property
    def mask_filename(self) -> str:
        return f"{self.parameter_info.parameter_name}.mask.msgpack.lz4"

    @property
    def parameter_name(self) -> str:
        return self.parameter_info.parameter_name

    @property
    def shape(self) -> tuple[int, ...]:
        return self.parameter_info.shape

    @property
    def numel(self) -> int:
        return self.parameter_info.numel

    def get_mask(self, directory: str | Path | None = None) -> np.ndarray:
        if self.mask is not None:
            return self.mask
        if self.compressed_mask is not None:
            return util.unpack_array_compressed(self.compressed_mask)
        if directory is None:
            raise ValueError(
                f"mask {self.parameter_name!r} is not cached; a directory is required"
            )
        compressed_mask = (Path(directory) / self.mask_filename).read_bytes()
        return util.unpack_array_compressed(compressed_mask)

    def to_compressed(self, directory: str | Path | None = None) -> "MaskTensorRecord":
        """Return an equivalent record with its mask cached as compressed bytes."""
        if self.compressed_mask is not None:
            return self
        return MaskTensorRecord(
            parameter_info=self.parameter_info,
            mask_semantics=self.mask_semantics,
            compressed_mask=util.pack_array_compressed(self.get_mask(directory)),
        )

    def save_mask(self, directory: str | Path) -> None:
        """Write only the compressed array data; metadata lives in the manifest."""
        if self.mask is None and self.compressed_mask is None:
            raise ValueError(f"mask {self.parameter_name!r} is not cached")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if self.compressed_mask is not None:
            compressed_mask = self.compressed_mask
        else:
            mask = self.mask
            assert mask is not None
            compressed_mask = util.pack_array_compressed(mask)
        (directory / self.mask_filename).write_bytes(compressed_mask)

    def apply(
        self,
        model: nn.Module,
        inverse: bool = False,
        *,
        directory: str | Path | None = None,
        chunk_size: int = 64_000_000,
    ) -> ParameterRemovalInfo:
        """Apply the mask in bounded-size device chunks and return statistics."""
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        mask = np.ascontiguousarray(self.get_mask(directory)).reshape(-1)
        if mask.dtype != np.bool_:
            raise TypeError(f"mask {self.parameter_name!r} must have boolean dtype")
        if mask.size != self.numel:
            raise ValueError(
                f"mask {self.parameter_name!r} has {mask.size} elements; "
                f"expected {self.numel}"
            )

        with torch.no_grad():
            parameter = model.get_parameter(self.parameter_name)
            if tuple(parameter.shape) != self.shape:
                raise ValueError(
                    f"shape mismatch for {self.parameter_name}: model has "
                    f"{tuple(parameter.shape)}, mask expects {self.shape}"
                )
            drop_set_bits = self.mask_semantics == "remove"
            if inverse:
                drop_set_bits = not drop_set_bits
            n_set = int(np.count_nonzero(mask))
            n_removed = n_set if drop_set_bits else self.numel - n_set

            if parameter.is_contiguous():
                flat_parameter = parameter.view(-1)
                for start in range(0, self.numel, chunk_size):
                    end = min(start + chunk_size, self.numel)
                    drop = torch.from_numpy(mask[start:end])
                    if not drop_set_bits:
                        drop = torch.logical_not(drop)
                    drop = drop.to(device=parameter.device)
                    flat_parameter[start:end].masked_fill_(drop, 0)
            else:
                # operate on full parameter (takes more memory)
                # when the param is non-contiguous
                drop = torch.from_numpy(mask.reshape(self.shape))
                if not drop_set_bits:
                    drop = torch.logical_not(drop)
                drop = drop.to(device=parameter.device)
                parameter.masked_fill_(drop, 0)

            return ParameterRemovalInfo(
                rm_info={
                    self.parameter_name: SingleParameterRemovalInfo(
                        parameter_info=self.parameter_info,
                        n_removed=n_removed,
                    )
                }
            )

    def randomized_apply(
        self,
        model: nn.Module,
        inverse: bool = False,
        x_factor: float = 1,
        *,
        directory: str | Path | None = None,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> ParameterRemovalInfo:
        """Randomize the base mask, optionally invert it, and apply it.

        ``x_factor`` scales the base mask's removal count before inversion.
        Pass ``seed`` for a reproducible standalone application. ``rng`` lets a
        mask artifact share one random stream across all of its tensor records.
        Matching seeds with opposite ``inverse`` values produce complementary
        masks.
        """
        if seed is not None and rng is not None:
            raise ValueError("seed and rng cannot both be provided")
        if rng is None:
            rng = np.random.default_rng(seed)

        with torch.no_grad():
            parameter = model.get_parameter(self.parameter_name)
            if tuple(parameter.shape) != self.shape:
                raise ValueError(
                    f"shape mismatch for {self.parameter_name}: model has "
                    f"{tuple(parameter.shape)}, mask expects {self.shape}"
                )
            source_mask = self.get_mask(directory).reshape(-1)
            if source_mask.dtype != np.bool_:
                raise TypeError(f"mask {self.parameter_name!r} must have boolean dtype")
            # Randomize the base mask first. Inversion is deliberately applied
            # only after x_factor has scaled the base removal count, so matching
            # normal/inverse runs are exact complements.
            n_set = int(source_mask.sum())
            source_removal_count = (
                n_set if self.mask_semantics == "remove" else self.numel - n_set
            )
            n_to_remove = int(source_removal_count * x_factor)

            flat_parameter = parameter.detach().reshape(-1)
            already_zero_device = flat_parameter.eq(0)
            has_zeros = bool(already_zero_device.any().item())
            if has_zeros:
                already_zero = already_zero_device.cpu().numpy()
                del already_zero_device
                population: int | np.ndarray = np.flatnonzero(~already_zero)
                n_eligible = int(population.size)
            else:
                del already_zero_device
                # Avoid transferring a numel-sized boolean array and creating
                # a nearly numel-sized int64 array when all weights are nonzero.
                population = self.numel
                n_eligible = self.numel
            if n_to_remove > n_eligible:
                raise ValueError(
                    f"cannot remove {n_to_remove} weights from "
                    f"{self.parameter_name}: only {n_eligible} "
                    "nonzero weights remain"
                )

            random_drop = np.zeros(self.numel, dtype=bool)
            random_indices = rng.choice(
                population,
                size=n_to_remove,
                replace=False,
                shuffle=False,
            )
            random_drop[random_indices] = True
            random_record = MaskTensorRecord(
                parameter_info=self.parameter_info,
                mask_semantics="remove",
                mask=random_drop.reshape(self.shape),
            )
            return random_record.apply(model, inverse=inverse)


class MaskArtifact(BaseModel):
    """A manifest of mask metadata plus an optional mask-file directory."""

    model_config = ConfigDict(frozen=True)

    directory: Path | str | None
    record_dict: dict[str, MaskTensorRecord]

    @model_validator(mode="after")
    def check_record_names(self) -> "MaskArtifact":
        for name, record in self.record_dict.items():
            if name != record.parameter_name:
                raise ValueError(
                    f"record key {name!r} does not match parameter "
                    f"{record.parameter_name!r}"
                )
        return self

    def apply(self, model: nn.Module, inverse: bool = False) -> ParameterRemovalInfo:
        """Apply every mask and return per-parameter removal statistics."""
        removal_info = ParameterRemovalInfo()
        for record in self.record_dict.values():
            result = record.apply(model, inverse, directory=self.directory)
            removal_info.rm_info.update(result.rm_info)
        return removal_info

    def randomized_apply(
        self,
        model: nn.Module,
        inverse: bool = False,
        x_factor: float = 1,
        *,
        seed: int | None = None,
    ) -> ParameterRemovalInfo:
        """Apply randomized masks and return per-parameter removal statistics."""
        if not math.isfinite(x_factor) or x_factor < 0:
            raise ValueError("x_factor must be a finite, non-negative number")
        rng = np.random.default_rng(seed)
        removal_info = ParameterRemovalInfo()
        for record in self.record_dict.values():
            result = record.randomized_apply(
                model, inverse, x_factor, directory=self.directory, rng=rng
            )
            removal_info.rm_info.update(result.rm_info)
        return removal_info

    def save(self) -> None:
        if self.directory is None:
            raise ValueError("an artifact directory is required to save masks")
        directory = Path(self.directory)
        directory.mkdir(parents=True, exist_ok=True)

        semantics = {record.mask_semantics for record in self.record_dict.values()}
        if len(semantics) > 1:
            raise ValueError("all masks in an artifact must use the same semantics")
        mask_semantics = next(iter(semantics), "remove")

        for record in self.record_dict.values():
            mask_path = directory / record.mask_filename
            if record.mask is not None or record.compressed_mask is not None:
                record.save_mask(directory)
            elif not mask_path.is_file():
                raise FileNotFoundError(f"disk-backed mask does not exist: {mask_path}")

        # Runtime mask fields are excluded; parameter_info and the computed
        # mask_filename are included automatically. Version 1 had no format or
        # semantics fields and always stored keep masks.
        manifest = {
            "format_version": 2,
            "mask_semantics": mask_semantics,
            "record_dict": {
                name: record.model_dump(mode="json")
                for name, record in self.record_dict.items()
            },
        }
        util.write_json(manifest, directory / "manifest")

    @classmethod
    def from_masktensor_generator(
        cls,
        generator: Generator[MaskTensorRecord, None, None],
        keep_in_memory: bool = False,
        save_directory: str | Path | None = None,
        compressed: bool = False,
    ) -> "MaskArtifact":
        if compressed and not keep_in_memory:
            raise ValueError("compressed is only relevant when keep_in_memory is True")
        if not keep_in_memory and save_directory is None:
            raise ValueError("save_directory is required when keep_in_memory is False")

        directory = Path(save_directory) if save_directory is not None else None
        record_dict: dict[str, MaskTensorRecord] = {}
        for record in generator:
            if directory is not None and not keep_in_memory:
                # Persist before advancing the generator to bound memory use.
                record.save_mask(directory)
            if keep_in_memory:
                stored_record = record.to_compressed() if compressed else record
            else:
                stored_record = MaskTensorRecord(
                    parameter_info=record.parameter_info,
                    mask_semantics=record.mask_semantics,
                )
            record_dict[record.parameter_name] = stored_record

        artifact = cls(directory=directory, record_dict=record_dict)
        if directory is not None:
            artifact.save()
        return artifact

    @classmethod
    def load(
        cls,
        directory: str | Path,
        keep_in_memory: bool = False,
        compressed: bool = False,
    ) -> "MaskArtifact":
        if compressed and not keep_in_memory:
            raise ValueError("compressed is only relevant when keep_in_memory is True")

        directory = Path(directory)
        manifest = util.load_json(directory / "manifest")
        format_version = manifest.get("format_version", 1)
        if format_version == 1:
            # Legacy manifests did not declare their polarity.
            mask_semantics = "keep"
        elif format_version == 2:
            mask_semantics = manifest.get("mask_semantics")
            if mask_semantics not in ("keep", "remove"):
                raise ValueError(
                    "version 2 mask manifest must declare valid mask_semantics"
                )
        else:
            raise ValueError(f"unsupported mask manifest version: {format_version}")

        records: dict[str, MaskTensorRecord] = {}
        for name, record_data in manifest["record_dict"].items():
            record_semantics = record_data.get("mask_semantics", mask_semantics)
            if record_semantics != mask_semantics:
                raise ValueError(
                    f"mask semantics for {name!r} disagree with the manifest"
                )
            record = MaskTensorRecord(
                parameter_info=ParameterInfo.from_serializable(
                    record_data["parameter_info"]
                ),
                mask_semantics=record_semantics,
            )
            stored_filename = record_data.get("mask_filename")
            if stored_filename != record.mask_filename:
                raise ValueError(
                    f"invalid mask filename for {name!r}: {stored_filename!r}"
                )
            records[name] = record
        if keep_in_memory:
            records = {
                name: (
                    record.to_compressed(directory)
                    if compressed
                    else MaskTensorRecord(
                        parameter_info=record.parameter_info,
                        mask_semantics=record.mask_semantics,
                        mask=record.get_mask(directory),
                    )
                )
                for name, record in records.items()
            }
        return cls(directory=directory, record_dict=records)


def _iter_eligible_scores(
    model: nn.Module,
    parameter_names: tuple[str, ...],
    score_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    chunk_size: int,
    *,
    gradient_required: bool = True,
):
    """Yield `(name, start, end, scores, eligible)` per chunk.

    Raise ValueError on non-finite scores (the result is invalid anyway in this case).

    Zero weights are ineligible. Scores are recomputed on
    each scan, so nothing but one chunk is ever held in memory.
    """
    parameters = dict(model.named_parameters())
    for name in parameter_names:
        parameter = parameters[name]
        if gradient_required and parameter.grad is None:
            continue
        weight = parameter.detach().reshape(-1)
        # Gradient-free score functions ignore their first argument. Reusing the
        # weight view avoids allocating a model-sized dummy gradient.
        grad = (
            parameter.grad.detach().reshape(-1)
            if parameter.grad is not None
            else weight
        )
        numel = parameter.numel()
        for start in range(0, numel, chunk_size):
            end = min(start + chunk_size, numel)
            scores = score_fn(grad[start:end], weight[start:end]).detach().float()

            # log.info("torch.sum(scores): %d", torch.sum(scores))
            finite = torch.isfinite(scores)
            if not finite.all():
                nonfinite_indices = (~finite).nonzero(as_tuple=False).flatten()
                raise ValueError(
                    f"non-finite scores for {name} at local indices "
                    f"{nonfinite_indices[:20].tolist()}"
                )
            # log.info("torch.sum(finite): %d", torch.sum(finite))
            # log.info("torch.numel(scores): %d", torch.numel(scores))

            # already-removed weights are zeroed, so treat any w==0 as ineligible.
            # this prevents them from being re-selected (and, for scores whose
            # maximum is attained at w==0 such as neg_abs_grad_x_w, avoids a
            # huge tie pile at the top-k threshold).
            # Yes, it makes more sense to set a different (non-zero) value for
            # "removing" a weight on some layers (e.g., in gemma norms)
            # and it also makes even more sense to simply add grads instead of
            # zeroing weights. We remove weights to make this work similar to
            # "super weights" and "massive weights" and don't add custom logic
            # per layers to keep it simple
            eligible = weight[start:end] != 0
            yield name, start, end, scores, eligible


def get_global_topk_threshold(
    model: nn.Module,
    *,
    parameter_names: tuple[str, ...],
    score_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    k: int,
    chunk_size: int = 4_000_000,
    n_bins: int = 1 << 16,
    max_rounds: int = 64,
    gradient_required: bool = True,
) -> float:
    """Exact k-th largest score via bounded-memory histogram refinement.

    A single parameter fits in memory but the whole model does not, so we never hold
    all scores at once. Each round rescans the (recomputed) scores, bins the values that
    fall inside the current `[lo, hi]` bracket into `n_bins` integer counters, and
    narrows the bracket to the bin (plus one neighbour each side, for edge safety) that
    contains the k-th largest value. A final pass resolves the exact attained value.

    Integer bin indices + `bincount` are used instead of `torch.histc` because the
    latter returns floats and loses precision once a bin exceeds ~16M entries. Since
    bins are equally spaced, indices are computed arithmetically in constant time.
    """

    def scan():
        return _iter_eligible_scores(
            model,
            parameter_names,
            score_fn,
            chunk_size,
            gradient_required=gradient_required,
        )

    n_finite = 0
    lo = math.inf
    hi = -math.inf
    for _, _, _, scores, valid in scan():
        s = scores[valid]
        if s.numel():
            n_finite += int(s.numel())
            lo = min(lo, float(s.min()))
            hi = max(hi, float(s.max()))
    if not 0 < k <= n_finite:
        raise ValueError(
            f"requested k={k}, but only {n_finite} finite eligible scores exist"
        )
    if k == n_finite:
        return lo  # every finite score is selected

    for _ in range(max_rounds):
        if hi <= lo:
            break
        width = (hi - lo) / n_bins
        scale = n_bins / (hi - lo)
        counts = torch.zeros(n_bins, dtype=torch.int64)
        n_above = 0
        for _, _, _, scores, valid in scan():
            s = scores[valid]
            if not s.numel():
                continue
            n_above += int((s > hi).sum())
            inside = s[(s >= lo) & (s <= hi)].float().cpu()
            if inside.numel():
                # bins are equally spaced, so compute their indices directly
                bin_indices = ((inside - lo) * scale).to(torch.int64)
                # clamp is for edge values and for potential float errors
                bin_indices.clamp_(0, n_bins - 1)
                counts += torch.bincount(bin_indices, minlength=n_bins)
        target = k - n_above  # 1-indexed rank of tau within [lo, hi]
        cum = 0
        chosen = None
        for b in range(n_bins - 1, -1, -1):
            cum += int(counts[b])
            if cum >= target:
                chosen = b
                break
        if chosen is None:
            break  # invariant broken; finalize on the current bracket
        new_lo = lo + max(chosen - 1, 0) * width
        new_hi = lo + min(chosen + 2, n_bins) * width
        if new_lo <= lo and new_hi >= hi:
            break  # bracket no longer shrinks (dense ties at one value)
        lo, hi = new_lo, new_hi
        if hi - lo <= max(abs(lo), abs(hi), 1.0) * 4 * 2**-23:
            break  # below a few float32 ULPs: a final pass now pins the exact value

    log.info("thresholds: %f, %f", lo, hi)
    value_counts: dict[float, int] = {}
    n_above = 0
    for _, _, _, scores, valid in scan():
        s = scores[valid]
        if not s.numel():
            continue
        n_above += int((s > hi).sum())
        inside = s[(s >= lo) & (s <= hi)]
        if inside.numel():
            uniq, cnt = torch.unique(inside, return_counts=True)
            for value, count in zip(uniq.tolist(), cnt.tolist()):
                value_counts[value] = value_counts.get(value, 0) + int(count)

    remaining = k - n_above
    if remaining <= 0:
        raise RuntimeError("threshold bracketing failed: rank falls above the bracket")
    for value in sorted(value_counts, reverse=True):
        count = value_counts[value]
        if remaining <= count:
            return float(value)
        remaining -= count
    raise RuntimeError("threshold bracketing failed: rank falls below the bracket")


# produces non-compressed masks ready to be applied
def make_dense_global_topk_mask_generator(
    model: nn.Module,
    *,
    parameter_names: tuple[str, ...],
    score_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    k: int,
    select: str = "keep",
    chunk_size: int = 4_000_000,
    gradient_required: bool = True,
    # dir_suffix: str = "",
) -> Generator[MaskTensorRecord, None, None]:
    """
    `select='keep'` keeps the top-k (zeros everything else on `apply`);
    `select='remove'` zeros the top-k. Equal boundary scores are broken
    deterministically by parameter order then flat index, so the artifact holds
    exactly `k` selected entries.
    """
    if select not in ("keep", "remove"):
        raise ValueError("select must be 'keep' or 'remove'")

    tau = get_global_topk_threshold(
        model,
        parameter_names=parameter_names,
        score_fn=score_fn,
        k=k,
        chunk_size=chunk_size,
        gradient_required=gradient_required,
    )

    greater = 0
    for _, _, _, scores, valid in _iter_eligible_scores(
        model,
        parameter_names,
        score_fn,
        chunk_size,
        gradient_required=gradient_required,
    ):
        s = scores[valid]
        if s.numel():
            greater += int((s > tau).sum())
    remaining_ties = k - greater
    if remaining_ties < 0:
        raise RuntimeError("threshold produced more than k strictly-greater scores")
    else:
        log.info(f"can remove {k} weights, proceeding")

    parameters = dict(model.named_parameters())
    parameter_infos = get_parameter_infos(model)
    selected_total = 0

    for name in parameter_names:
        parameter = parameters[name]
        numel = parameter.numel()
        # WARNING: we emit a record even when this calibration pass produced
        # no gradient to get true inverse over the selected parameter scope.
        selected = np.zeros(numel, dtype=bool)
        if parameter.grad is not None or not gradient_required:
            weight = parameter.detach().reshape(-1)
            grad = (
                parameter.grad.detach().reshape(-1)
                if parameter.grad is not None
                else weight
            )
            ties: torch.Tensor | None = None
            for start in range(0, numel, chunk_size):
                end = min(start + chunk_size, numel)
                scores = score_fn(grad[start:end], weight[start:end]).detach().float()
                valid = torch.isfinite(scores)
                # `valid` rule is identical to _iter_eligible_scores
                valid &= weight[start:end] != 0
                chosen = valid & (scores > tau)
                if remaining_ties > 0:
                    ties = (valid & (scores == tau)).nonzero(as_tuple=False).flatten()
                    if ties.numel():
                        take = min(remaining_ties, int(ties.numel()))
                        chosen[ties[:take]] = True
                        remaining_ties -= take
                selected[start:end] = chosen.cpu().numpy()

            # try uncommenting it if you need a bit more memory
            # del grad, scores, valid, chosen, ties
            # parameter.grad = None

        selected_total += int(selected.sum())
        drop = ~selected if select == "keep" else selected
        record = MaskTensorRecord(
            parameter_info=parameter_infos[name],
            mask_semantics="remove",
            mask=drop.reshape(tuple(parameter.shape)),
        )
        yield record

    if selected_total != k:
        raise RuntimeError(f"selected {selected_total} entries, expected exactly {k}")


# We know how many elements we removed only after mask application
# (it depends on the `inverse` flag)
# Thus, we have to compute stats during mask application
# and return ParameterRemovalInfo with MaskArtifact
@dataclass
class GlobalTopKMaskApplicationResult:
    mask_artifact: MaskArtifact
    parameter_removal_info: ParameterRemovalInfo


# there are three options for storing the masks:
# 1. keep mask in memory as is, usable only for small models
# 2. compress masks and keep them in memory. Should work for large models
#    when the mask has a highly skewed boolean distribution
# 3. compress masks and save them to disk. Should work for large models
#    with only restriction that a single parameter must fit in memory
# setting keep_in_memory=False and mask_artifact_save_dir=None (default)
# is useful for quick experiments where we discard all masks right after
# appliction, and don't need to store or re-use them later
# Even though lz4 is fast, it's not free and it might slow down such experiments
# on large models
def apply_global_topk_masks(
    model: nn.Module,
    mask_generator: Generator[MaskTensorRecord, None, None],
    *,
    inverse: bool = False,
    keep_in_memory: bool = False,
    mask_artifact_save_dir: str | Path | None,
    show_lz4_stats: bool = False,
) -> GlobalTopKMaskApplicationResult:
    """Apply generated masks and optionally retain them in memory or on disk."""

    if not keep_in_memory and not mask_artifact_save_dir:
        log.warning(
            "both keep_in_memory and mask_artifact_save_dir are false; "
            "the returned artifact contains metadata only"
        )

    save_dir = mask_artifact_save_dir
    if save_dir:
        save_dir = Path(save_dir)
        log.info("directory: %s; dir len: %d", save_dir, len(str(save_dir)))
        save_dir.mkdir(parents=True, exist_ok=True)

    total_mask_bytes = 0
    total_lz4_bytes = 0

    record_dict: dict[str, MaskTensorRecord] = {}

    parameter_removal_info = ParameterRemovalInfo()
    for record in mask_generator:
        name = record.parameter_name
        mask = record.get_mask()

        if save_dir and not keep_in_memory:
            # Write each mask before advancing the generator so only one
            # uncompressed parameter mask needs to be resident at a time.
            record.save_mask(save_dir)

        record_dict[name] = (
            record
            if keep_in_memory
            else MaskTensorRecord(
                parameter_info=record.parameter_info,
                mask_semantics=record.mask_semantics,
            )
        )

        if show_lz4_stats:
            # estimate the cost of the two in-memory representations.
            mask_bytes = int(mask.nbytes)
            lz4_bytes = len(util.pack_array_compressed(mask))
            total_mask_bytes += mask_bytes
            total_lz4_bytes += lz4_bytes
            log.debug(
                "mask %s: full=%d B lz4=%d B ratio=%.1fx",
                name,
                mask_bytes,
                lz4_bytes,
                mask_bytes / max(lz4_bytes, 1),
            )
        result = record.apply(model, inverse)
        parameter_removal_info.rm_info.update(result.rm_info)

    if show_lz4_stats:
        log.info(
            "mask sizes (all scoped params): full=%.2f MiB lz4=%.2f MiB ratio=%.1fx",
            total_mask_bytes / 2**20,
            total_lz4_bytes / 2**20,
            total_mask_bytes / max(total_lz4_bytes, 1),
        )

    artifact = MaskArtifact(directory=save_dir, record_dict=record_dict)
    if save_dir:
        artifact.save()

    return GlobalTopKMaskApplicationResult(
        mask_artifact=artifact,
        parameter_removal_info=parameter_removal_info,
    )
