"""LLM adapter for the gradient-based fragile-weight experiment."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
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
    make_llm_padded_dataloader,
    perplexity,
)
from fragile_weights.common.util import log
from fragile_weights.config.dataset_configs import (
    ACT_CODEPARROT_PARAMS,
    CALIB_CODEPARROT_PARAMS,
    LLM_EVAL_ACC_TASKS,
    LLM_EVAL_PPL_TASKS,
)
from fragile_weights.grad_based.base.act_helpers import transformer_dim_reduction
from fragile_weights.grad_based.base.model_adapter import BaseModelAdapter
from fragile_weights.grad_based.base.parameter_filters import ParamFilter


@dataclass(frozen=True)
class LLMModelAdapterConfig:
    """LLM dataset and collection settings."""

    all_grads_on_collection: bool
    calib_dataloader_params: LLMDataloaderParams

    act_topk_k: int | None
    act_dataloader_params: LLMDataloaderParams | None = ACT_CODEPARROT_PARAMS

    eval_ppl_dataloader_params: tuple[LLMDataloaderParams, ...] = tuple(
        LLM_EVAL_PPL_TASKS
    )
    accuracy_tasks: tuple[str, ...] = tuple(LLM_EVAL_ACC_TASKS)
    accuracy_samples: int | None = None

    def __post_init__(self) -> None:
        if self.act_topk_k is None and self.act_dataloader_params is not None:
            raise ValueError("act_topk_k must be set if act_dataloader_params is set")

    # this function requires all values to be set in the config
    @classmethod
    def from_config(cls, config: Mapping[str, Any] | object) -> "LLMModelAdapterConfig":
        """Create a config from a mapping, Namespace, or SimpleNamespace."""

        values = util.config_to_dict(config)

        act_params = ACT_CODEPARROT_PARAMS
        new_max_length = int(values["act_max_length"])
        new_n_samples = int(values["act_samples"])
        if new_n_samples > 0:
            act_params = replace(
                ACT_CODEPARROT_PARAMS,
                n_samples=new_n_samples,
                max_length=new_max_length,
            )
        else:
            act_params = None

        calib_params = CALIB_CODEPARROT_PARAMS
        new_max_length = int(values["calib_max_length"])
        new_n_samples = int(values["calib_samples"])
        if new_n_samples > 0:
            calib_params = replace(
                CALIB_CODEPARROT_PARAMS,
                n_samples=new_n_samples,
                max_length=new_max_length,
            )
        else:
            raise ValueError("calib_samples must be positive")

        eval_params = tuple(LLM_EVAL_PPL_TASKS)
        new_max_length = int(values["eval_max_length"])
        new_n_samples = int(values["eval_samples"])
        accuracy_tasks = tuple(values["accuracy_tasks"])
        accuracy_samples = None
        if new_n_samples > 0:
            eval_params = tuple(
                replace(
                    task,
                    n_samples=new_n_samples,
                    max_length=new_max_length,
                )
                for task in LLM_EVAL_PPL_TASKS
            )
            accuracy_samples = new_n_samples
        else:
            eval_params = ()
            accuracy_tasks = ()

        res = cls(
            act_dataloader_params=act_params,
            calib_dataloader_params=calib_params,
            eval_ppl_dataloader_params=eval_params,
            accuracy_tasks=accuracy_tasks,
            accuracy_samples=accuracy_samples,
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
        if self.config.eval_ppl_dataloader_params is not None:
            self.eval_ppl_dataloader_arr = [
                make_llm_padded_dataloader(
                    task,
                    self.tokenizer,
                    device=input_device,
                )
                for task in self.config.eval_ppl_dataloader_params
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
        for task, dataloader in zip(
            self.config.eval_ppl_dataloader_params, self.eval_ppl_dataloader_arr
        ):
            task_name = task.path
            ppl_results[task_name] = perplexity(self.full_model, dataloader)
        mean_ppl = sum(ppl_results.values()) / len(ppl_results) if ppl_results else None
        log.info(f"============= mean_ppl: {mean_ppl}")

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
        return {
            "ppl": ppl_results,
            "acc": acc_results_short,
        }

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | object) -> "LLMModelAdapter":
        values = util.config_to_dict(config)
        model = llm_util.load_model(values)
        param_filter = ParamFilter.from_config(values)
        config = LLMModelAdapterConfig.from_config(values)
        return cls(model, param_filter, config)
