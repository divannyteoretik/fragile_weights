"""Modality adapters for the gradient-based fragile-weight experiment."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any, Protocol

import torch
import torch.nn as nn

from fragile_weights.common.llm_util import transformer_dim_reduction
from fragile_weights.common.util import log
from fragile_weights.grad_based.base.act_helpers import (
    ActivationForwardFn,
    ActivationTopKCollector,
    DimReductionFn,
)
from fragile_weights.grad_based.base.grad_helpers import collect_loss_gradients
from fragile_weights.grad_based.base.parameter_filters import ParamFilter

Batch = Any
GradLossFn = Callable[[Any, Batch], torch.Tensor]


class ModelAdapter(Protocol):
    """Interface consumed by the modality-independent experiment runner."""

    # full_model performs complete inference; target_model owns the parameters
    # inspected and modified by the experiment. They may be the same object.
    full_model: Any
    target_model: nn.Module
    parameter_names: tuple[str, ...]

    def collect_topk_act(self) -> ActivationTopKCollector | None: ...

    def collect_grads(self) -> None: ...

    def evaluate(self) -> dict[str, Any] | None: ...


class BaseModelAdapter:
    """Shared activation and gradient collection implementation.

    Batch iterables must be reusable because the runner traverses them once per
    fragile-weight iteration. ``torch.utils.data.DataLoader`` satisfies this
    requirement; a one-shot generator does not.
    """

    def __init__(
        self,
        full_model: Any,
        *,
        param_filter: ParamFilter,
        grad_dataloader: Iterable[Batch],
        grad_loss_fn: GradLossFn,
        target_model: nn.Module | None = None,
        act_dataloader: Iterable[Batch] | None = None,
        act_topk_k: int | None = 10,
        act_dim_reduction_fn: DimReductionFn = transformer_dim_reduction,
        act_forward_fn: ActivationForwardFn | None = None,
        all_grads_on_collection: bool = False,
    ) -> None:
        if target_model is None:
            if not isinstance(full_model, nn.Module):
                raise TypeError(
                    "target_model is required when full_model is not an nn.Module"
                )
            target_model = full_model
        if act_topk_k is not None and act_topk_k < 1:
            raise ValueError("act_topk_k must be positive")

        self.full_model = full_model
        self.target_model = target_model
        self.param_filter = param_filter
        self.grad_dataloader = grad_dataloader
        self.grad_loss_fn = grad_loss_fn
        self.act_dataloader = act_dataloader
        self.act_topk_k = act_topk_k
        self.act_dim_reduction_fn = act_dim_reduction_fn
        if act_forward_fn is None and full_model is not target_model:

            def forward_full_model(_target: nn.Module, batch: Batch) -> Any:
                if isinstance(batch, Mapping):
                    return self.full_model(**batch)
                return self.full_model(batch)

            act_forward_fn = forward_full_model
        self.act_forward_fn = act_forward_fn
        self.all_grads_on_collection = all_grads_on_collection

        self.parameter_names = self.param_filter.resolve(self.target_model)
        if not self.parameter_names:
            raise ValueError("parameter scope is empty")

    def collect_topk_act(self) -> ActivationTopKCollector | None:
        if self.act_dataloader is None:
            return None

        log.info("collecting large activations")
        act_collector = ActivationTopKCollector(
            topk_k_to_collect=self.act_topk_k,
            model=self.target_model,
            dim_reduction_fn=self.act_dim_reduction_fn,
            forward_fn=self.act_forward_fn,
        )
        for batch in self.act_dataloader:
            act_collector.collect(batch)
        log.info("global top-k activations: %s", act_collector.get_topk_global())
        return act_collector

    def collect_grads(self) -> None:
        log.info("collecting gradients")

        # A target can be a submodule of the object used for the forward pass.
        # Freeze parameters outside that target so backward does not allocate or
        # accumulate gradients that the experiment will never inspect.
        external_parameters: list[tuple[nn.Parameter, bool]] = []
        full_model_was_training: bool | None = None
        if (
            isinstance(self.full_model, nn.Module)
            and self.full_model is not self.target_model
        ):
            target_parameter_ids = {
                id(parameter) for parameter in self.target_model.parameters()
            }
            external_parameters = [
                (parameter, parameter.requires_grad)
                for parameter in self.full_model.parameters()
                if id(parameter) not in target_parameter_ids
            ]
            for parameter, _ in external_parameters:
                parameter.requires_grad_(False)
                parameter.grad = None
            full_model_was_training = self.full_model.training
            self.full_model.eval()

        try:
            collect_loss_gradients(
                self.target_model,
                grad_fn=lambda _target_model, batch: self.grad_loss_fn(
                    self.full_model, batch
                ),
                batches=self.grad_dataloader,
                parameter_names=self.parameter_names,
                all_grads_on_collection=self.all_grads_on_collection,
            )
        finally:
            for parameter, requires_grad in external_parameters:
                parameter.requires_grad_(requires_grad)
            if full_model_was_training is not None:
                self.full_model.train(full_model_was_training)

    def evaluate(self) -> dict[str, Any] | None:
        return None
