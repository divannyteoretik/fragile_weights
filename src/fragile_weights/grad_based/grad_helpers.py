import hashlib
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Generator

import lz4.frame
import numpy as np
import torch
import torch.nn as nn

from fragile_weights.common import util
from fragile_weights.common.eval_util import NNInputs
from fragile_weights.common.util import log
from fragile_weights.grad_based.parameter_filters import (
    ParameterInfo,
    get_parameter_infos,
)


@dataclass
class WeightInfo:
    parameter_info: ParameterInfo
    flat_index: int
    score: float
    gradient: float
    weight_before: float

    @property
    def parameter_name(self) -> str:
        return self.parameter_info.parameter_name


def _weight_field(item: WeightInfo | dict[str, Any], name: str) -> Any:
    """Read current typed records and JSON-loaded records."""
    if isinstance(item, dict):
        if name == "parameter_name" and "parameter_info" in item:
            return item["parameter_info"]["parameter_name"]
        return item[name]
    return getattr(item, name)


def collect_loss_gradients(
    model: nn.Module,
    grad_fn: Callable,
    nn_inputs: NNInputs,
    parameter_names: tuple[str, ...],
    *,
    micro_bs: int,
    all_grads_on_collection: bool = False,
) -> None:
    """Accumulate gradients in ordinary ``parameter.grad`` tensors."""
    parameters = dict(model.named_parameters())
    previous_requires_grad = {
        name: parameter.requires_grad for name, parameter in parameters.items()
    }
    wanted = set(parameter_names)
    device = next(model.parameters()).device
    try:
        for name, parameter in parameters.items():
            if all_grads_on_collection:
                parameter.requires_grad_(True)
            else:
                parameter.requires_grad_(name in wanted)
        model.eval()
        model.zero_grad(set_to_none=True)
        for m_idx, input_data in enumerate(nn_inputs.iterate(micro_bs, device), 1):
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
    already_removed: dict[str, set[int]],
    chunk_size: int = 4_000_000,
) -> list[WeightInfo]:
    """Chunked exact global top-k with O(k × number-of-chunks) candidates."""
    parameters = dict(model.named_parameters())
    parameter_infos = get_parameter_infos(model)
    candidates: list[tuple[torch.Tensor, torch.Tensor, str]] = []
    for name in parameter_names:
        parameter = parameters[name]
        if parameter.grad is None:
            continue
        weight = parameter.detach().reshape(-1)
        grad = parameter.grad.detach().reshape(-1)
        removed = already_removed.get(name, set())
        for chunk_start in range(0, parameter.numel(), chunk_size):
            chunk_end = min(chunk_start + chunk_size, parameter.numel())
            scores = (
                score_fn(grad[chunk_start:chunk_end], weight[chunk_start:chunk_end])
                .detach()
                .float()
            )
            if removed:
                local_removed = [
                    index - chunk_start
                    for index in removed
                    if chunk_start <= index < chunk_end
                ]
                if local_removed:
                    scores[
                        torch.tensor(
                            local_removed, device=scores.device, dtype=torch.long
                        )
                    ] = -torch.inf
            local_k = min(k, scores.numel())
            values, indices = torch.topk(scores, local_k)
            finite = torch.isfinite(values)
            if finite.any():
                candidates.append(
                    (
                        values[finite].cpu(),
                        (indices[finite] + chunk_start).cpu(),
                        name,
                    )
                )
    if not candidates:
        raise RuntimeError("no finite gradient scores were produced")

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
                assert gradient is not None, "grad disappeared"
                selected.append(
                    WeightInfo(
                        parameter_info=parameter_infos[name],
                        flat_index=flat_index,
                        score=float(score),
                        gradient=float(gradient.reshape(-1)[flat_index]),
                        weight_before=float(parameter.detach().reshape(-1)[flat_index]),
                    )
                )
                break
    selected.sort(key=lambda item: item.score, reverse=True)
    return selected


def apply_sparse_removals_randomized(
    model: nn.Module,
    selected: list[WeightInfo | dict[str, Any]],
    already_removed: dict[str, set[int]],
    x_factor: int,
) -> dict[str, int]:
    """Replace each selected removal with ``x_factor`` random flat removals."""
    if x_factor < 1:
        raise ValueError("x_factor must be at least 1")

    selected_by_parameter: dict[str, set[int]] = {}
    for item in selected:
        selected_by_parameter.setdefault(
            _weight_field(item, "parameter_name"), set()
        ).add(_weight_field(item, "flat_index"))

    counts: dict[str, int] = {}
    with torch.no_grad():
        for item in selected:
            parameter_name = _weight_field(item, "parameter_name")
            parameter = model.get_parameter(parameter_name)
            param_numel = parameter.numel()
            removed = already_removed.setdefault(parameter_name, set())
            excluded = removed | selected_by_parameter[parameter_name]
            available = param_numel - len(excluded)
            if x_factor > available:
                raise ValueError(
                    f"cannot randomly remove {x_factor} weights from {parameter_name}: "
                    f"only {available} eligible weights remain"
                )

            # Rejection sampling avoids materializing every index of large tensors.
            random_idxs: set[int] = set()
            while len(random_idxs) < x_factor:
                idx = int(np.random.randint(param_numel))
                if idx not in excluded and idx not in random_idxs:
                    random_idxs.add(idx)

            flat_parameter = parameter.reshape(-1)
            index_tensor = torch.tensor(
                sorted(random_idxs), device=parameter.device, dtype=torch.long
            )
            flat_parameter[index_tensor] = 0
            removed.update(random_idxs)
            counts[parameter_name] = counts.get(parameter_name, 0) + len(random_idxs)

            log.info(
                "randomly removed weights %s from parameter %s (%d removed total "
                "out of %d elements)",
                sorted(random_idxs),
                parameter_name,
                len(removed),
                param_numel,
            )
    return counts


def apply_sparse_removals(
    model: nn.Module,
    selected: list[WeightInfo | dict[str, Any]],
    already_removed: dict[str, set[int]],
) -> dict[str, int]:
    parameters = dict(model.named_parameters())
    counts: dict[str, int] = {}
    grouped: dict[str, list[int]] = {}
    for item in selected:
        grouped.setdefault(_weight_field(item, "parameter_name"), []).append(
            _weight_field(item, "flat_index")
        )
    with torch.no_grad():
        for name, indices in grouped.items():
            parameter = parameters[name]
            index_tensor = torch.tensor(
                indices, device=parameter.device, dtype=torch.long
            )
            log.info(f"removing weight {indices} from parameter {name}")

            parameter.reshape(-1)[index_tensor] = 0
            already_removed.setdefault(name, set()).update(indices)
            counts[name] = len(indices)
    return counts


def _safe_file_name(parameter_name: str) -> str:
    return hashlib.sha256(parameter_name.encode()).hexdigest()[:20] + ".mask"


@dataclass(frozen=True)
class MaskTensorRecord:
    parameter_info: ParameterInfo
    # Boolean array with shape == parameter_info.shape.
    mask: np.ndarray
    convention: str = "true_is_keep"

    @property
    def parameter_name(self) -> str:
        return self.parameter_info.parameter_name

    @property
    def shape(self) -> tuple[int, ...]:
        return self.parameter_info.shape

    @property
    def numel(self) -> int:
        return self.parameter_info.numel

    def to_serializable(self) -> dict:
        return {
            "parameter_info": self.parameter_info.to_serializable(),
            "mask": util.pack_array(np.ascontiguousarray(self.mask)),
            "convention": self.convention,
        }

    def save(self, path: str | Path) -> None:
        util.save_lz4_msgpack_obj(self.to_serializable(), path)

    @classmethod
    def load(cls, path: str | Path) -> "MaskTensorRecord":
        obj = util.load_lz4_msgpack_obj(Path(path))
        return cls(
            parameter_info=ParameterInfo.from_serializable(obj["parameter_info"]),
            mask=util.unpack_array(obj["mask"]),
            convention=obj["convention"],
        )

    # applies the mask, and returns the number of modified elements
    def apply(self, model: nn.Module, inverse: bool = False) -> int:
        with torch.no_grad():
            parameter = model.get_parameter(self.parameter_name)
            if tuple(parameter.shape) != self.shape:
                raise ValueError(
                    f"shape mismatch for {self.parameter_name}: model has "
                    f"{tuple(parameter.shape)}, mask expects {self.shape}"
                )
            mask = self.mask
            if isinstance(mask, np.ndarray):
                mask = torch.from_numpy(np.ascontiguousarray(mask))
            mask = mask.to(device=parameter.device).reshape(parameter.shape).bool()
            # convention names which side of the mask is *kept*; zero the other side.
            drop = ~mask if self.convention == "true_is_keep" else mask
            if inverse:
                drop = ~drop
            # prev_data = parameter.data.clone()
            parameter.data[drop] = 0
            # assert (parameter.data != prev_data).any()
            n_modified = int(drop.sum())
            return n_modified


# @dataclass(frozen=True)
# class MaskArtifact:
#     directory: Path

#     # small models keep records in memory; large models store per-parameter file names
#     record_dict: dict[str, "MaskTensorRecord | str"]

#     def _resolve(self, record: "MaskTensorRecord | str") -> MaskTensorRecord:
#         if isinstance(record, str):
#             return MaskTensorRecord.load(self.directory / record)
#         return record

#     def apply(self, model: nn.Module, inverse: bool = False) -> int:
#         n_modified = 0
#         for _, record in self.record_dict.items():
#             record = self._resolve(record)
#             n_modified += record.apply(model, inverse)
#         return n_modified

#     def save(self) -> None:
#         self.directory.mkdir(parents=True, exist_ok=True)
#         record_files: dict[str, str] = {}
#         for name, record in self.record_dict.items():
#             if isinstance(record, str):
#                 record_files[name] = record
#             else:
#                 filename = _safe_file_name(name)
#                 record.save(self.directory / filename)
#                 record_files[name] = filename
#         util.save_lz4_msgpack_obj(
#             {"record_dict": record_files}, self.directory / "manifest"
#         )

#     @classmethod
#     def load(cls, directory: str | Path) -> "MaskArtifact":
#         directory = Path(directory)
#         manifest = util.load_lz4_msgpack_obj(directory / "manifest")
#         return cls(directory=directory, record_dict=dict(manifest["record_dict"]))


def _iter_finite_scores(
    model: nn.Module,
    parameter_names: tuple[str, ...],
    score_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    chunk_size: int,
    excluded: dict[str, set[int]] | None,
):
    """Yield ``(name, start, end, scores, valid)`` per chunk; ``valid`` excludes
    non-finite scores and any ``excluded`` flat indices. Scores are recomputed on
    each scan, so nothing but one chunk is ever held in memory."""
    parameters = dict(model.named_parameters())
    for name in parameter_names:
        parameter = parameters[name]
        if parameter.grad is None:
            continue
        weight = parameter.detach().reshape(-1)
        grad = parameter.grad.detach().reshape(-1)
        banned = excluded.get(name, set()) if excluded else set()
        numel = parameter.numel()
        for start in range(0, numel, chunk_size):
            end = min(start + chunk_size, numel)
            scores = score_fn(grad[start:end], weight[start:end]).detach().float()

            # log.info("torch.sum(scores): %d", torch.sum(scores))
            valid = torch.isfinite(scores)
            # log.info("torch.sum(valid): %d", torch.sum(valid))
            # log.info("torch.numel(scores): %d", torch.numel(scores))

            # already-removed weights are zeroed, so treat any w==0 as ineligible.
            # this prevents them from being re-selected (and, for scores whose
            # maximum is attained at w==0 such as neg_abs_grad_x_w, avoids a
            # huge tie pile at the top-k threshold).
            valid &= weight[start:end] != 0
            if banned:
                local = [i - start for i in banned if start <= i < end]
                if local:
                    valid[
                        torch.tensor(local, device=valid.device, dtype=torch.long)
                    ] = False
            yield name, start, end, scores, valid


def get_global_topk_threshold(
    model: nn.Module,
    *,
    parameter_names: tuple[str, ...],
    score_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    k: int,
    chunk_size: int = 4_000_000,
    excluded: dict[str, set[int]] | None = None,
    n_bins: int = 1 << 16,
    max_rounds: int = 64,
) -> float:
    """Exact k-th largest score via bounded-memory histogram refinement (no bit tricks).

    A single parameter fits in memory but the whole model does not, so we never hold
    all scores at once. Each round rescans the (recomputed) scores, bins the values that
    fall inside the current ``[lo, hi]`` bracket into ``n_bins`` integer counters, and
    narrows the bracket to the bin (plus one neighbour each side, for edge safety) that
    contains the k-th largest value. A final pass resolves the exact attained value.

    Integer ``bucketize`` + ``bincount`` are used instead of ``torch.histc`` because the
    latter returns floats and loses precision once a bin exceeds ~16M entries.
    """

    def scan():
        return _iter_finite_scores(
            model, parameter_names, score_fn, chunk_size, excluded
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
        boundaries = torch.linspace(
            lo + width, hi - width, n_bins - 1, dtype=torch.float64
        )
        counts = torch.zeros(n_bins, dtype=torch.int64)
        n_above = 0
        for _, _, _, scores, valid in scan():
            s = scores[valid]
            if not s.numel():
                continue
            n_above += int((s > hi).sum())
            inside = s[(s >= lo) & (s <= hi)].float().cpu()
            if inside.numel():
                counts += torch.bincount(
                    torch.bucketize(inside, boundaries), minlength=n_bins
                )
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


def make_dense_global_topk_mask_generator(
    model: nn.Module,
    *,
    parameter_names: tuple[str, ...],
    score_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    k: int,
    select: str = "keep",
    chunk_size: int = 4_000_000,
    excluded: dict[str, set[int]] | None = None,
    # dir_suffix: str = "",
) -> Generator[MaskTensorRecord, None, None]:
    """
    ``select='keep'`` keeps the top-k (zeros everything else on ``apply``); ``select='remove'``
    zeros the top-k. Equal boundary scores are broken deterministically by parameter order
    then flat index, so the artifact holds exactly ``k`` selected entries.
    """
    if select not in ("keep", "remove"):
        raise ValueError("select must be 'keep' or 'remove'")
    # directory = Path(directory) / dir_suffix
    # log.info("directory: %s; dir len: %d", directory, len(str(directory)))
    # directory.mkdir(parents=True, exist_ok=True)

    tau = get_global_topk_threshold(
        model,
        parameter_names=parameter_names,
        score_fn=score_fn,
        k=k,
        chunk_size=chunk_size,
        excluded=excluded,
    )

    greater = 0
    for _, _, _, scores, valid in _iter_finite_scores(
        model, parameter_names, score_fn, chunk_size, excluded
    ):
        s = scores[valid]
        if s.numel():
            greater += int((s > tau).sum())
    remaining_ties = k - greater
    if remaining_ties < 0:
        raise RuntimeError("threshold produced more than k strictly-greater scores")

    parameters = dict(model.named_parameters())
    parameter_infos = get_parameter_infos(model)
    record_dict: dict[str, str] = {}
    selected_total = 0
    total_mask_bytes = 0
    total_lz4_bytes = 0
    for name in parameter_names:
        parameter = parameters[name]
        if parameter.grad is None:
            continue
        numel = parameter.numel()
        weight = parameter.detach().reshape(-1)
        grad = parameter.grad.detach().reshape(-1)
        banned = excluded.get(name, set()) if excluded else set()
        # A single parameter's boolean mask fits in memory (1 byte/elem, < the param itself).
        selected = np.zeros(numel, dtype=bool)
        for start in range(0, numel, chunk_size):
            end = min(start + chunk_size, numel)
            scores = score_fn(grad[start:end], weight[start:end]).detach().float()
            valid = torch.isfinite(scores)
            # keep this eligibility rule identical to _iter_finite_scores so the
            # threshold and this selection pass agree on exactly k entries
            valid &= weight[start:end] != 0
            if banned:
                local = [i - start for i in banned if start <= i < end]
                if local:
                    valid[
                        torch.tensor(local, device=valid.device, dtype=torch.long)
                    ] = False
            chosen = valid & (scores > tau)
            if remaining_ties > 0:
                ties = (valid & (scores == tau)).nonzero(as_tuple=False).flatten()
                if ties.numel():
                    take = min(remaining_ties, int(ties.numel()))
                    chosen[ties[:take]] = True
                    remaining_ties -= take
            selected[start:end] = chosen.cpu().numpy()

        selected_total += int(selected.sum())
        keep = selected if select == "keep" else ~selected
        record = MaskTensorRecord(
            parameter_info=parameter_infos[name],
            mask=keep.reshape(tuple(parameter.shape)),
            convention="true_is_keep",
        )
        # estimate in-memory cost of caching this mask uncompressed (1 byte/elem
        # numpy bool) vs lz4-compressed (dense masks are mostly runs of a single
        # value, so they compress heavily)
        mask_bytes = int(record.mask.nbytes)
        lz4_bytes = len(lz4.frame.compress(np.ascontiguousarray(record.mask).tobytes()))
        total_mask_bytes += mask_bytes
        total_lz4_bytes += lz4_bytes
        log.debug(
            "mask %s: full=%d B lz4=%d B ratio=%.1fx",
            name,
            mask_bytes,
            lz4_bytes,
            mask_bytes / max(lz4_bytes, 1),
        )
        yield record

    log.info(
        "mask sizes (all scoped params): full=%.2f MiB lz4=%.2f MiB ratio=%.1fx",
        total_mask_bytes / 2**20,
        total_lz4_bytes / 2**20,
        total_mask_bytes / max(total_lz4_bytes, 1),
    )

    if selected_total != k:
        raise RuntimeError(f"selected {selected_total} entries, expected exactly {k}")


# def get_all_global_topk_masks(
#     model: nn.Module,
#     *,
#     parameter_names: tuple[str, ...],
#     score_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
#     k: int,
#     directory: str | Path,
#     select: str = "keep",
#     chunk_size: int = 4_000_000,
#     excluded: dict[str, set[int]] | None = None,
#     dir_suffix: str = "",
#     save_to_disk: bool = False,
# ) -> MaskArtifact:
#     """Select exactly the global top-``k`` scores
#     Write a keep-mask ``MaskArtifact`` if ``save_to_disk`` is True.
#     """
#     mask_generator = make_global_topk_mask_generator(
#         model,
#         parameter_names=parameter_names,
#         score_fn=score_fn,
#         k=k,
#         directory=directory,
#         select=select,
#         chunk_size=chunk_size,
#         excluded=excluded,
#         dir_suffix=dir_suffix,
#     )

#     record_dict: dict[str, str] = {}
#     for record in mask_generator:
#         name = record.parameter_name
#         filename = _safe_file_name(name)
#         record.save(directory / filename)
#         record_dict[name] = filename

#     artifact = MaskArtifact(directory=directory, record_dict=record_dict)
#     artifact.save()
#     return artifact
