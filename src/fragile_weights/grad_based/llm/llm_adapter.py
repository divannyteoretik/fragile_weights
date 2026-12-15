"""LLM adapter for the gradient-based fragile-weight experiment."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch.nn as nn
from transformers import (
    AutoTokenizer,
    PreTrainedTokenizer,
    PreTrainedTokenizerFast,
)

from fragile_weights.common import llm_util, util
from fragile_weights.common.dataloader_params import LLMDataloaderParams
from fragile_weights.common.llm_util import (
    eval_tasks_cached,
    get_llm_input_device,
    llm_loss,
    make_llama_perplexity_batches,
    make_llm_padded_dataloader,
    perplexity,
    transformer_dim_reduction,
)
from fragile_weights.common.util import log
from fragile_weights.grad_based.base.model_adapter import BaseModelAdapter
from fragile_weights.grad_based.base.parameter_filters import ParamFilter


@dataclass(frozen=True)
class LLMModelAdapterConfig:
    """LLM dataset and collection settings."""

    all_grads_on_collection: bool
    calib_dataloader_params: LLMDataloaderParams

    act_topk_k: int | None
    act_dataloader_params: LLMDataloaderParams | None
    eval_ppl_dataloader_params: tuple[LLMDataloaderParams, ...]
    accuracy_tasks: tuple[str, ...]
    accuracy_samples: int | None
    ppl_metrics: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.act_topk_k is None and self.act_dataloader_params is not None:
            raise ValueError("act_topk_k must be set if act_dataloader_params is set")

    # this function requires all values to be set in the config
    @classmethod
    def from_config(cls, config: Mapping[str, Any] | object) -> "LLMModelAdapterConfig":
        """Create a config from a mapping, Namespace, or SimpleNamespace."""

        values = util.config_to_dict(config)
        datasets = values["datasets"]
        calibration = datasets["calibration"]
        if calibration is None:
            raise ValueError("calibration dataset cannot be disabled")
        activation = datasets["activations"]
        evaluation = datasets["evaluation"]
        if not isinstance(evaluation, list):
            raise TypeError("LLM evaluation datasets must be a list")

        calib_params = LLMDataloaderParams.from_config(calibration)
        act_params = (
            None if activation is None else LLMDataloaderParams.from_config(activation)
        )
        eval_params = tuple(
            LLMDataloaderParams.from_config(item) for item in evaluation
        )
        accuracy_tasks = tuple(values["accuracy_tasks"])
        configured_accuracy_samples = values.get("accuracy_samples")
        accuracy_samples = (
            int(configured_accuracy_samples)
            if configured_accuracy_samples is not None
            else (eval_params[0].n_samples if eval_params else None)
        )
        if accuracy_samples is not None and accuracy_samples < 1:
            raise ValueError("accuracy_samples must be positive")
        if not eval_params:
            accuracy_tasks = ()
        ppl_metrics = tuple(values.get("ppl_metrics", ("ppl", "ppl_llama")))
        unsupported_metrics = set(ppl_metrics) - {"ppl", "ppl_llama"}
        if unsupported_metrics:
            raise ValueError(
                f"unsupported perplexity metrics: {sorted(unsupported_metrics)}"
            )

        res = cls(
            act_dataloader_params=act_params,
            calib_dataloader_params=calib_params,
            eval_ppl_dataloader_params=eval_params,
            accuracy_tasks=accuracy_tasks,
            accuracy_samples=accuracy_samples,
            ppl_metrics=ppl_metrics,
            act_topk_k=values["act_topk_k"],
            all_grads_on_collection=values["all_grads_on_collection"],
        )
        log.info(f"LLMModelAdapterConfig: {res}")
        return res


def compact_accuracy_results(
    raw_results: Mapping[str, Any],
    tasks: tuple[str, ...],
    requested_samples: int | None,
) -> dict[str, dict[str, Any]]:
    """Retain aggregate accuracy, uncertainty, and effective sample count."""
    task_results = raw_results["results"]
    sample_counts = raw_results.get("n-samples", {})
    compact = {}
    for task in tasks:
        metrics = task_results[task]
        task_sample_counts = sample_counts.get(task, {})
        compact[task] = {
            "value": metrics["acc,none"],
            "stderr": metrics.get("acc_stderr,none"),
            "n_samples": task_sample_counts.get("effective", requested_samples),
        }
    return compact


class LLMModelAdapter(BaseModelAdapter):
    """Adapter for Hugging Face causal language models."""

    def __init__(
        self,
        model: nn.Module,
        param_filter: ParamFilter,
        config: LLMModelAdapterConfig,
    ) -> None:
        self.config = config

        model_name = getattr(model, "name_or_path", None) or getattr(
            getattr(model, "config", None), "_name_or_path", None
        )
        if not model_name:
            raise ValueError("cannot infer the tokenizer: model has no name_or_path")

        loaded_tokenizer = AutoTokenizer.from_pretrained(model_name)
        if not isinstance(
            loaded_tokenizer, (PreTrainedTokenizer, PreTrainedTokenizerFast)
        ):
            raise TypeError(
                f"unsupported tokenizer type: {type(loaded_tokenizer).__name__}"
            )
        self.tokenizer = loaded_tokenizer

        input_device = get_llm_input_device(model)
        grad_dataloader = make_llm_padded_dataloader(
            self.config.calib_dataloader_params,
            self.tokenizer,
            device=input_device,
        )
        act_dataloader = None
        if self.config.act_dataloader_params is not None:
            act_dataloader = make_llm_padded_dataloader(
                self.config.act_dataloader_params,
                self.tokenizer,
                device=input_device,
            )

        self.eval_ppl_dataloader_arr = []
        self.eval_ppl_llama_batches_arr = []
        if self.config.eval_ppl_dataloader_params is not None:
            self.eval_ppl_dataloader_arr = [
                make_llm_padded_dataloader(
                    task,
                    self.tokenizer,
                    device=input_device,
                )
                for task in self.config.eval_ppl_dataloader_params
            ]
            self.eval_ppl_llama_batches_arr = [
                make_llama_perplexity_batches(
                    dataloader,
                    self.tokenizer,
                    scored_length=task.max_length,
                )
                for task, dataloader in zip(
                    self.config.eval_ppl_dataloader_params,
                    self.eval_ppl_dataloader_arr,
                    strict=True,
                )
            ]

        super().__init__(
            full_model=model,
            target_model=model,
            param_filter=param_filter,
            grad_dataloader=grad_dataloader,
            grad_loss_fn=llm_loss,
            act_dataloader=act_dataloader,
            act_topk_k=self.config.act_topk_k,
            act_dim_reduction_fn=transformer_dim_reduction,
            all_grads_on_collection=self.config.all_grads_on_collection,
        )

    def evaluate(self) -> dict[str, Any] | None:
        if (
            not self.config.eval_ppl_dataloader_params
            and not self.config.accuracy_tasks
        ):
            return None
        ppl_results = {}
        ppl_llama_results = {}
        for task, dataloader, llama_batches in zip(
            self.config.eval_ppl_dataloader_params,
            self.eval_ppl_dataloader_arr,
            self.eval_ppl_llama_batches_arr,
            strict=True,
        ):
            task_name = task.path
            if "ppl" in self.config.ppl_metrics:
                ppl_results[task_name] = perplexity(self.full_model, dataloader)
            if "ppl_llama" in self.config.ppl_metrics:
                ppl_llama_results[task_name] = perplexity(
                    self.full_model,
                    llama_batches,
                    protocol="ppl_llama",
                )
        mean_ppl = sum(ppl_results.values()) / len(ppl_results) if ppl_results else None
        mean_ppl_llama = (
            sum(ppl_llama_results.values()) / len(ppl_llama_results)
            if ppl_llama_results
            else None
        )
        log.info(f"============= mean_ppl: {mean_ppl}")
        log.info(f"============= mean_ppl_llama: {mean_ppl_llama}")

        acc_results_short: dict[str, dict[str, Any]] = {}
        if self.config.accuracy_tasks:
            log.info(f"evaluating accuracy tasks: {self.config.accuracy_tasks}")
            acc_results = eval_tasks_cached(
                self.full_model,
                tokenizer=self.tokenizer,
                tasks=self.config.accuracy_tasks,
                limit=self.config.accuracy_samples,
                log_samples=False,
            )
            if acc_results is None:
                raise RuntimeError("accuracy evaluation returned no results")
            acc_results_short = compact_accuracy_results(
                acc_results,
                self.config.accuracy_tasks,
                self.config.accuracy_samples,
            )
            mean_acc = sum(
                task_result["value"] for task_result in acc_results_short.values()
            ) / len(acc_results_short)
            log.info(f"============= mean_acc: {mean_acc}")
        result: dict[str, Any] = {"acc": acc_results_short}
        if "ppl" in self.config.ppl_metrics:
            result["ppl"] = ppl_results
        if "ppl_llama" in self.config.ppl_metrics:
            result["ppl_llama"] = ppl_llama_results
        return result

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | object) -> "LLMModelAdapter":
        values = util.config_to_dict(config)
        model = llm_util.load_model(values)
        param_filter = ParamFilter.from_config(values)
        config = LLMModelAdapterConfig.from_config(values)
        return cls(model, param_filter, config)
