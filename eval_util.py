from __future__ import annotations

import itertools
import json
import logging
import os
import random
import time
from collections import defaultdict
from typing import TYPE_CHECKING, List, Optional, Union, Any

import numpy as np
import torch


# lm-eval related code is mostly copied from https://github.com/EleutherAI/lm-evaluation-harness/blob/95d580638385578c1c07fa554cf16ad7f5b5f460/lm_eval/evaluator.py
# originally licensed under the MIT License.
"""
MIT License

Copyright (c) 2020 EleutherAI

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

import lm_eval.api.metrics
import lm_eval.api.registry
import lm_eval.api.task
import lm_eval.models
import lm_eval.models.huggingface
from lm_eval.caching.cache import delete_cache
from lm_eval.evaluator_utils import (
    _log_selected_tasks,
    run_task_tests,
)
from lm_eval.defaults import DEFAULT_OTHER_SEED, DEFAULT_RANDOM_SEED, LMEVAL_HASHMM
from lm_eval.loggers import EvaluationTracker
from lm_eval.loggers.utils import add_env_info, add_tokenizer_info, get_git_commit_hash
from lm_eval.tasks import TaskManager
from lm_eval.utils import (
    positional_deprecated,
    setup_logging,
    simple_parse_args_string,
    set_torch_seed,
    # wrap_text,
)

from lm_eval import evaluate

from datasets import load_dataset
from lm_eval import simple_evaluate
import lm_eval

if TYPE_CHECKING:
    from lm_eval.api.group import Group
    from lm_eval.api.model import LM
    from lm_eval.api.task import Task
    from lm_eval.loggers import EvaluationTracker
    from lm_eval.result_schema import EvalResults
    from lm_eval.tasks.manager import TaskDict

    _NestedDict = dict[Group, dict[str, Task] | Group] | dict[str, Task]

from util import log

eval_logger = logging.getLogger(__name__)


# helper function to recursively apply config overrides to leaf subtasks, skipping their constituent groups.
# (setting of num_fewshot ; bypassing metric calculation ; setting fewshot seed)
def _adjust_config(
    task_dict,
    predict_only=False,
    num_fewshot=None,
    gen_kwargs=None,
    fewshot_random_seed=None,
):
    for task_name, task_obj in task_dict["tasks"].items():
        if task_obj.get_config("output_type") == "generate_until":
            if gen_kwargs is not None:
                task_obj.set_config(
                    key="generation_kwargs", value=gen_kwargs, update=True
                )
            eval_logger.info(
                f"{task_obj.config.task}: Using gen_kwargs: {task_obj.config.generation_kwargs}"
            )

        if predict_only:
            eval_logger.info(
                f"Processing {task_name} in output-only mode. Metrics will not be calculated!"
            )
            # we have to change the class properties post-hoc. This is pretty hacky.
            task_obj.override_metric(metric_name="bypass")

        # override tasks' fewshot values to the provided num_fewshot arg value
        # except if tasks have it set to 0 manually in their configs--then we should never overwrite that
        if num_fewshot is not None:
            if (default_num_fewshot := task_obj.get_config("num_fewshot")) == 0:
                eval_logger.info(
                    f"num_fewshot has been set to 0 for {task_name} in its config. Manual configuration will be ignored."
                )
            else:
                eval_logger.warning(
                    f"Overwriting default num_fewshot of {task_name} from {default_num_fewshot} to {num_fewshot}"
                )
                task_obj.set_config(key="num_fewshot", value=num_fewshot)
        else:
            # if num_fewshot not provided, and the task does not define a default one, default to 0
            if (default_num_fewshot := task_obj.get_config("num_fewshot")) is None:
                task_obj.set_config(key="num_fewshot", value=0)
        # fewshot_random_seed set for tasks, even with a default num_fewshot (e.g. in the YAML file)
        task_obj.set_fewshot_seed(seed=fewshot_random_seed)


def adjust_taskdict_config(task_dict):
    return _adjust_config(task_dict)


@positional_deprecated
def almost_simple_evaluate(
    model: str | LM,
    model_args: str | dict[str, str | int | float] | None = None,
    tasks: list[str | dict[str, Any] | Task] | None = None,
    num_fewshot: int | None = None,
    batch_size: int | str | None = None,
    max_batch_size: int | None = None,
    device: str | None = None,
    use_cache: str | None = None,
    cache_requests: bool = False,
    rewrite_requests_cache: bool = False,
    delete_requests_cache: bool = False,
    limit: int | float | None = None,
    samples: dict[str, list[int]] | None = None,
    bootstrap_iters: int = 100000,
    check_integrity: bool = False,
    write_out: bool = False,
    log_samples: bool = True,
    evaluation_tracker: EvaluationTracker | None = None,
    system_instruction: str | None = None,
    apply_chat_template: bool | str = False,
    fewshot_as_multiturn: bool = True,
    gen_kwargs: str | dict[str, str | float | int] | None = None,
    task_manager: TaskManager | None = None,
    verbosity=None,
    predict_only: bool = False,
    random_seed: int = DEFAULT_RANDOM_SEED,
    numpy_random_seed: int = DEFAULT_OTHER_SEED,
    torch_random_seed: int = DEFAULT_OTHER_SEED,
    fewshot_random_seed: int = DEFAULT_OTHER_SEED,
    confirm_run_unsafe_code: bool = False,
    metadata: dict[str, Any] | None = None,
    task_dict: TaskDict | None = None,
) -> EvalResults | None:
    """Instantiate and evaluate a model on a list of tasks.

    Args:
        model (str | LM): Name of model or LM object. See
            lm_eval.models.__init__.py for available aliases.
        model_args: String or dict arguments for each model class, e.g.,
            "pretrained=EleutherAI/pythia-1.3B,revision=main" or {"pretrained": "EleutherAI/pythia-1.3B"}.
            Ignored if ``model`` argument is a LM object.
        tasks (list[str | dict | Task]): List of task names or Task objects.
            Task objects will be taken to have name task.EVAL_HARNESS_NAME if defined
            and type(task).__name__ otherwise.
        num_fewshot (int): Number of examples in few-shot context.
        batch_size (int | str | None): Batch size for model.
        max_batch_size (int | None): Maximal batch size to try with automatic
            batch size detection.
        device (str | None): PyTorch device (e.g. "cpu" or "cuda:0") for running
            models.
        use_cache (str | None): A path to a sqlite db file for caching model
            responses. `None` if not caching.
        cache_requests (bool): Speed up evaluation by caching the building of
            dataset requests (inputs). `None` if not caching.
        rewrite_requests_cache (bool): Rewrites all the request cache if set to
            `True`. `None` if not desired.
        delete_requests_cache (bool): Deletes all the request cache if set to
            `True`. `None` if not desired.
        limit (int | float | None): Limit the number of examples per task (only
            use this for testing). If <1, limit is a percentage of the total
            number of examples.
        samples (dict | None): Dictionary indicating which examples should be
            tested in each task, e.g.,
            {"mmlu_astronomy": [0, 3, 6], "mmlu_anatomy": [1, 4, 7, 10]}.
            Incompatible with `limit`.
        bootstrap_iters (int): Number of iterations for bootstrap statistics, used
            when calculating stderrs. Set to 0 for no stderr calculations to be
            performed.
        check_integrity (bool): Whether to run the relevant part of the test suite
            for the tasks.
        write_out (bool): If True, write out an example document and model input
            for checking task integrity.
        log_samples (bool): If True, write out all model outputs and documents for
            per-sample measurement and post-hoc analysis.
        evaluation_tracker (EvaluationTracker | None): Tracker for logging
            experiment configuration and results.
        system_instruction (str | None): System instruction to be applied to the
            prompt.
        apply_chat_template (bool | str): Specifies whether to apply a chat
            template to the prompt. If set to True, the default chat template is
            applied. If set to a string, applies the specified chat template by
            name. Defaults to False (no chat template applied).
        fewshot_as_multiturn (bool): Whether to provide the fewshot examples as a
            multiturn conversation or a single user turn.
        gen_kwargs (dict | str | None): Arguments for model generation. Ignored
            for all tasks with loglikelihood output_type.
        task_manager (TaskManager | None): Task manager instance to use.
        verbosity (str | None): Verbosity level for logging.
        predict_only (bool): If True, only model outputs will be generated and
            returned. Metrics will not be evaluated.
        random_seed (int): Random seed for python's random module. If set to None,
            the seed will not be set.
        numpy_random_seed (int): Random seed for numpy. If set to None, the seed
            will not be set.
        torch_random_seed (int): Random seed for torch. If set to None, the seed
            will not be set.
        fewshot_random_seed (int): Random seed for fewshot sampler random generator.
            If set to None, the seed of generator will be set to None.
        confirm_run_unsafe_code (bool): Whether to confirm running tasks marked
            as unsafe (e.g. code execution tasks).
        metadata (dict | None): Additional metadata to be added to the task
            manager. Will get passed to the download function of the task.

    Returns:
        dict | None: Dictionary of results, or None if not on rank 0.
    """
    if verbosity is not None:
        eval_logger.info("Setting verbosity through simple_evaluate is deprecated.")
    start_date = time.time()

    if limit is not None and samples is not None:
        raise ValueError(
            "Either 'limit' or 'samples' must be None, but both are not None."
        )

    _NEEDS_CHAT_TEMPLATE = ("inst", "chat")
    if (
        (
            isinstance(model_args, str)
            and any(kw in model_args.lower() for kw in _NEEDS_CHAT_TEMPLATE)
        )
        or (
            isinstance(model_args, dict)
            and any(
                any(kw in str(v).lower() for kw in _NEEDS_CHAT_TEMPLATE)
                for v in model_args.values()
            )
        )
    ) and not apply_chat_template:
        eval_logger.warning(
            wrap_text(
                f"""pretrained={model_args.get("pretrained") if isinstance(model_args, dict) else model_args} appears to be an
                instruct or chat variant but chat template is not applied.
                Recommend setting `apply_chat_template` (optionally `fewshot_as_multiturn`).""",
            )
        )

    if delete_requests_cache:
        eval_logger.info("Deleting requests cache...")
        delete_cache()

    seed_message = []
    if random_seed is not None:
        # See https://github.com/EleutherAI/lm-evaluation-harness/pull/1412
        seed_message.append(f"Setting random seed to {random_seed}")
        random.seed(random_seed)

    if numpy_random_seed is not None:
        seed_message.append(f"Setting numpy seed to {numpy_random_seed}")
        np.random.seed(numpy_random_seed)

    if torch_random_seed is not None:
        seed_message.append(f"Setting torch manual seed to {torch_random_seed}")
        set_torch_seed(torch_random_seed)

    if fewshot_random_seed is not None:
        seed_message.append(f"Setting fewshot manual seed to {fewshot_random_seed}")

    if seed_message:
        eval_logger.info(" | ".join(seed_message))

    if tasks is None:
        tasks = []
    if len(tasks) == 0:
        raise ValueError(
            "No tasks specified, or no tasks found. Please verify the task names."
        )

    if gen_kwargs:
        if isinstance(gen_kwargs, str):
            gen_kwargs = simple_parse_args_string(gen_kwargs)
        eval_logger.warning(
            f"generation_kwargs: {gen_kwargs} specified through cli, these settings will update set parameters in yaml tasks. "
            "Ensure 'do_sample=True' for non-greedy decoding!"
        )
        if not gen_kwargs:
            gen_kwargs = None

    if isinstance(model, str):
        if model_args is None:
            eval_logger.warning("model_args not specified. Using defaults.")
            model_args = ""

        if isinstance(model_args, dict):
            eval_logger.info(
                f"Initializing {model} model, with arguments: {model_args}"
            )
            lm = lm_eval.api.registry.get_model(model).create_from_arg_obj(
                model_args,
                {
                    "batch_size": batch_size,
                    "max_batch_size": max_batch_size,
                    "device": device,
                },
            )

        else:
            eval_logger.info(
                wrap_text(
                    f"Initializing {model} model, with arguments: {simple_parse_args_string(model_args)}"
                )
            )
            lm = lm_eval.api.registry.get_model(model).create_from_arg_string(
                model_args,
                {
                    "batch_size": batch_size,
                    "max_batch_size": max_batch_size,
                    "device": device,
                },
            )
    else:
        if not isinstance(model, lm_eval.api.model.LM):
            raise TypeError(
                f"The value of `model` passed to simple_evaluate() was of type {type(model)}, but is required to be a subclass of lm_eval.api.model.LM . This may be because you are passing an initialized Hugging Face PreTrainedModel without having wrapped it in `lm_eval.models.huggingface.HFLM(pretrained=my_model)` first."
            )
        eval_logger.info("Using pre-initialized model")
        lm = model

    # Under TP launchers (torchrun) every rank reports lm.rank==0; fall back to
    # LOCAL_RANK so each process gets its own cache db and only LOCAL_RANK==0
    # performs final result aggregation / I/O.
    cache_rank = lm.rank or int(os.environ.get("LOCAL_RANK", "0"))
    if use_cache is not None:
        eval_logger.info(
            f"Using cache at {use_cache + '_rank' + str(cache_rank) + '.db'}"
        )
        lm = lm_eval.api.model.CachingLM(
            lm,
            use_cache
            # each rank receives a different cache db.
            # necessary to avoid multiple writes to cache at once
            + "_rank"
            + str(cache_rank)
            + ".db",
        )

    if task_manager is None:
        metadata = (
            simple_parse_args_string(model_args)
            if isinstance(model_args, str)
            else model_args
            if isinstance(model_args, dict)
            else {}
        ) | (metadata or {})
        task_manager = TaskManager(metadata=metadata)

    # Load tasks - returns {"tasks":.., "groups":..}
    if task_dict is None:
        loaded = task_manager.load(tasks)
        _adjust_config(loaded)
    else:
        loaded = task_dict

    # Log selected tasks with hierarchy
    _log_selected_tasks(loaded["tasks"], loaded["groups"], task_manager)

    if check_integrity:
        run_task_tests(task_list=tasks)

    if evaluation_tracker is not None:
        evaluation_tracker.general_config_tracker.log_experiment_args(
            model_source=model if isinstance(model, str) else "CUSTOM",
            model_args=model_args or "",
            system_instruction=system_instruction,
            chat_template=lm.chat_template(apply_chat_template)
            if apply_chat_template
            else None,
            fewshot_as_multiturn=fewshot_as_multiturn,
        )

    results = evaluate(
        lm=lm,
        task_dict=loaded,
        limit=limit,
        samples=samples,
        cache_requests=cache_requests,
        rewrite_requests_cache=rewrite_requests_cache,
        bootstrap_iters=bootstrap_iters,
        write_out=write_out,
        log_samples=True if predict_only else log_samples,
        system_instruction=system_instruction,
        apply_chat_template=apply_chat_template,
        fewshot_as_multiturn=fewshot_as_multiturn,
        verbosity=verbosity,
        confirm_run_unsafe_code=confirm_run_unsafe_code,
    )
    if verbosity is not None:
        setup_logging(verbosity=verbosity)

    # `lm.rank == 0` covers DP / single-process; `LOCAL_RANK == 0` covers TP
    # (torchrun), where every rank reports rank==0 but only one process should
    # build/return results so callers don't duplicate file writes.
    if lm.rank == 0 and int(os.environ.get("LOCAL_RANK", "0")) == 0:
        if isinstance(model, str):
            model_name = model
        elif hasattr(model, "config") and hasattr(model.config, "_name_or_path"):
            model_name = model.config._name_or_path
        else:
            model_name = type(model).__name__

        # add info about the model and few shot config
        results["config"] = {
            "model": model_name,
            "model_args": model_args,
        }
        # add more detailed model info if available
        if hasattr(lm, "get_model_info"):
            results["config"].update(lm.get_model_info())  # type: ignore
        # add info about execution
        results["config"].update(
            {
                "batch_size": batch_size,
                "batch_sizes": (
                    list(lm.batch_sizes.values()) if hasattr(lm, "batch_sizes") else []  # type: ignore
                ),
                "device": device,
                "use_cache": use_cache,
                "limit": limit,
                "bootstrap_iters": bootstrap_iters,
                "gen_kwargs": gen_kwargs,
                "random_seed": random_seed,
                "numpy_seed": numpy_random_seed,
                "torch_seed": torch_random_seed,
                "fewshot_seed": fewshot_random_seed,
            }
        )
        results["git_hash"] = get_git_commit_hash()
        results["date"] = start_date
        add_env_info(results)  # additional environment info to results
        add_tokenizer_info(results, lm)  # additional info about tokenizer
        return results
    else:
        return None


# WARNING: this function assumes that we run the same tasks over and over again
# Global cache variables
TASK_DICT_CACHE = None
TASK_MGR_CACHE = None


def eval_tasks_cached(
    model,
    tasks,
    limit=None,
):
    global TASK_DICT_CACHE, TASK_MGR_CACHE

    model_eval_wrapped = lm_eval.models.huggingface.HFLM(pretrained=model)
    if TASK_MGR_CACHE is None:
        start = time.time()
        TASK_MGR_CACHE = TaskManager()
        end = time.time()
        # takes ~2.6 seconds on my machine
        print(f"TaskManager created in {end - start} seconds")
    if TASK_DICT_CACHE is None:
        start = time.time()
        # get_task_dict() is deprecated in lm_eval 0.4.12 (PR #3549)
        TASK_DICT_CACHE = TASK_MGR_CACHE.load(tasks)
        end = time.time()
        # takes ~30 seconds on my machine
        print(f"TaskDict created in {end - start} seconds")
        start = time.time()
        _adjust_config(TASK_DICT_CACHE)
        end = time.time()
        print(f"TaskDict adjusted in {end - start} seconds")

    results = almost_simple_evaluate(
        model=model_eval_wrapped,
        tasks=tasks,
        task_manager=TASK_MGR_CACHE,
        task_dict=TASK_DICT_CACHE,
        cache_requests=True,
        # num_fewshot=0,
        limit=limit,
    )
    return results


# It's simple and it works. But it reinitializes task_manager and task_dict every time.
# task_manager initialization takes 2-3 seconds, and task_dict initialization takes 15-30
# seconds. It doesn't seem a lot until we repeat evaluation hundreds of times.
# Thus, we use `eval_tasks_cached`.
def eval_tasks(model, tasks, limit=None):
    model_eval_wrapped = lm_eval.models.huggingface.HFLM(pretrained=model)
    results = simple_evaluate(
        model=model_eval_wrapped,
        tasks=tasks,
        cache_requests=True,
        # num_fewshot=0,
        limit=limit,
    )
    return results


# taken from https://github.com/huggingface/evaluate/blob/main/measurements/perplexity/perplexity.py#L193
PPL_DATASET_CACHE = {}


def compute_perplexity(
    model,
    tokenizer,
    dataset_name,
    dataset_subset=None,
    dataset_field="text",
    dataset_partition="test",
    seed=0,
    limit=None,
    batch_size=2,
    max_length=512,
    add_start_token=True,
    use_dataloader=False,
    n_dataloader_workers=2,
):
    dataset_params = (
        dataset_name,
        dataset_subset,
        dataset_field,
        dataset_partition,
        limit,
        max_length,
        add_start_token,
        seed,
    )

    if dataset_params not in PPL_DATASET_CACHE:
        log.info(f"Loading dataset: {dataset_name} {dataset_subset}")
        dataset = load_dataset(dataset_name, dataset_subset)[dataset_partition]
        log.info(f"dataset: {dataset}")
        if limit is not None and dataset.num_rows > limit:
            dataset = dataset.train_test_split(test_size=limit, seed=seed)["test"]
        if limit is not None and dataset.num_rows < limit:
            n_rows = dataset.num_rows
            # TODO: we could cache via (dataset_name, dataset_subset, dataset_partition, n_used_rows)
            # and save some memory, but it's not worth it for now
            log.warning(
                f"dataset.num_rows < limit, using only {n_rows} rows. dataset.num_rows: {n_rows}, limit: {limit}"
            )
        PPL_DATASET_CACHE[dataset_params] = dataset
    else:
        dataset = PPL_DATASET_CACHE[dataset_params]

    raw_data = dataset[dataset_field]
    data = [x for x in raw_data if isinstance(x, str) and x.strip()]
    if len(data) < len(raw_data):
        log.warning(
            f"Filtered out {len(raw_data) - len(data)} non-string/empty rows from `{dataset_field}`."
        )
    if len(data) == 0:
        raise ValueError(
            f"No valid text rows found in dataset field `{dataset_field}`."
        )

    # TODO: fix `The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...`
    if use_dataloader:

        def collate_fn(batch):
            texts = [item[dataset_field] for item in batch]
            encodings = tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                return_attention_mask=True,
            )
            return encodings

        data = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            pin_memory=True,
            num_workers=n_dataloader_workers,
        )

    device = next(model.parameters()).device.type

    # if batch_size > 1 (which generally leads to padding being required), and
    # if there is not an already assigned pad_token, assign an existing
    # special token to also be the padding token
    if tokenizer.pad_token is None and batch_size > 1:
        if hasattr(tokenizer, "special_tokens_map_extended"):
            raw_special = list(tokenizer.special_tokens_map_extended.values())
        else:
            stm = getattr(tokenizer, "special_tokens_map", None) or {}
            raw_special = list(stm.values())
        existing_special_tokens = [t for t in raw_special if t is not None]
        if (
            not existing_special_tokens
            and getattr(tokenizer, "eos_token", None) is not None
        ):
            existing_special_tokens = [tokenizer.eos_token]

        # check that the model already has at least one special token defined
        assert len(existing_special_tokens) > 0, (
            "If batch_size > 1, model must have at least one special token to use for padding. Please use a different model or set batch_size=1."
        )
        # assign one of the special tokens to also be the pad token
        tokenizer.add_special_tokens({"pad_token": existing_special_tokens[0]})

    if add_start_token and max_length:
        # leave room for <BOS> token to be added:
        # assert (
        #     tokenizer.bos_token is not None
        # ), "Input model must already have a BOS token if using add_start_token=True. Please use a different model, or set add_start_token=False"
        max_tokenized_len = max_length - 1
        if tokenizer.bos_token is None:
            log.warning("tokenizer.bos_token is None, setting add_start_token=False")
            add_start_token = False
    else:
        max_tokenized_len = max_length

    if use_dataloader:
        data_iter = data
    else:
        encodings = tokenizer(
            data,
            add_special_tokens=False,
            padding=True,
            truncation=True if max_tokenized_len else False,
            max_length=max_tokenized_len,
            return_tensors="pt",
            return_attention_mask=True,
        ).to(device)

        encoded_texts = encodings["input_ids"]
        attn_masks = encodings["attention_mask"]
        data_iter = range(0, len(encoded_texts), batch_size)

        # check that each input is long enough:
        if add_start_token:
            assert torch.all(torch.ge(attn_masks.sum(1), 1)), (
                "Each input text must be at least one token long."
            )
        else:
            assert torch.all(torch.ge(attn_masks.sum(1), 2)), (
                "When add_start_token=False, each input text must be at least two tokens long. Run with add_start_token=True if inputting strings of only one token, and remove all empty input strings."
            )

    ppls = []
    loss_fct = torch.nn.CrossEntropyLoss(reduction="none")

    total_loss = np.float64(0.0)
    n_tokens = np.int64(0)

    for iter in data_iter:
        if not use_dataloader:
            end_index = min(iter + batch_size, len(encoded_texts))
            encoded_batch = encoded_texts[iter:end_index]
            attn_mask = attn_masks[iter:end_index]
        else:
            iter = {k: v.to(device) for k, v in iter.items()}
            encoded_batch = iter["input_ids"]
            attn_mask = iter["attention_mask"]

        if add_start_token:
            bos_tokens_tensor = torch.tensor(
                [[tokenizer.bos_token_id]] * encoded_batch.size(dim=0)
            ).to(device)
            encoded_batch = torch.cat([bos_tokens_tensor, encoded_batch], dim=1)
            attn_mask = torch.cat(
                [
                    torch.ones(bos_tokens_tensor.size(), dtype=torch.int64).to(device),
                    attn_mask,
                ],
                dim=1,
            )

        labels = encoded_batch

        with torch.no_grad():
            out_logits = model(encoded_batch, attention_mask=attn_mask).logits

        shift_logits = out_logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        shift_attention_mask_batch = attn_mask[..., 1:].contiguous()

        loss_batch = (
            loss_fct(shift_logits.transpose(1, 2), shift_labels)
            * shift_attention_mask_batch
        ).sum(1)

        # .numpy() doesn't work with bfloat16, so we use float() on tensor directly
        total_loss += float(loss_batch.sum().cpu())

        n_tokens += shift_attention_mask_batch.sum().cpu().numpy()
    return np.exp(total_loss / n_tokens)


def eval_ppl_and_acc(
    model, tokenizer, n_samples, acc_tasks: list[str], ppl_tasks: list[str]
):
    log.info("performing evaluation")
    start_time = time.time()
    ppl_results = {}
    for task in ppl_tasks:
        ppl_results[task["dataset_name"]] = compute_perplexity(
            model, tokenizer, limit=n_samples, **task
        )

    log.info(f"============= ppl_results: {ppl_results}")
    mean_ppl = sum(ppl_results.values()) / len(ppl_results)
    log.info(f"============= mean_ppl: {mean_ppl}")

    mean_acc = None
    acc_results = {}
    acc_results_short = {}
    if acc_tasks:
        acc_results = eval_tasks_cached(model, acc_tasks, limit=n_samples)
        acc_results_short = {
            t: acc_results["results"][t]["acc,none"] for t in acc_tasks
        }
        mean_acc = sum(acc_results_short.values()) / len(acc_results_short)
    res_short = {
        "ppl": mean_ppl,
        "acc": acc_results_short,
    }
    log.info(f"============= mean_acc: {mean_acc}")
    end_time = time.time()
    log.info(f"============= eval time: {end_time - start_time} seconds")
    log.info(f"============= eval results summary: {res_short}")

    res = {
        "ppl": ppl_results,
        "acc": acc_results,
    }
    return res
