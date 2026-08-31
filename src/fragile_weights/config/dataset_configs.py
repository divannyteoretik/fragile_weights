from dataclasses import replace

from fragile_weights.common.dataloader_params import LLMDataloaderParams

PPL_ACT_PARAMS = {"offset": 2000, "n_samples": 10}
PPL_EVAL_PARAMS = {"offset": 1000, "n_samples": 25}
PPL_CALIB_PARAMS = {"offset": 0, "n_samples": 8}

CODEPARROT_PARAMS = LLMDataloaderParams(
    path="codeparrot/codeparrot-clean-valid",
    column="content",
    split="train",
    max_length=512,
)

EMOZILLA_PG19_PARAMS = LLMDataloaderParams(
    path="emozilla/pg19",
    column="text",
    config="en",
    split="train",
    max_length=512,
)

TINY_SHAKESPEARE_PARAMS = LLMDataloaderParams(
    path="karpathy/tiny_shakespeare",
    column="text",
    split="train",
    max_length=512,
)

EVAL_CODEPARROT_PARAMS = replace(CODEPARROT_PARAMS, **PPL_EVAL_PARAMS)
EVAL_EMOZILLA_PG19_PARAMS = replace(EMOZILLA_PG19_PARAMS, **PPL_EVAL_PARAMS)
EVAL_TINY_SHAKESPEARE_PARAMS = replace(TINY_SHAKESPEARE_PARAMS, **PPL_EVAL_PARAMS)

CALIB_CODEPARROT_PARAMS = replace(CODEPARROT_PARAMS, **PPL_CALIB_PARAMS)

ACT_CODEPARROT_PARAMS = replace(CODEPARROT_PARAMS, **PPL_ACT_PARAMS)

LLM_EVAL_DATASETS = [
    EVAL_CODEPARROT_PARAMS,
    # EVAL_EMOZILLA_PG19_PARAMS,
    # EVAL_TINY_SHAKESPEARE_PARAMS
]

# tasks from the "House of cards: Massive weights..." paper
LLM_EVAL_ACC_TASKS = ["arc_challenge", "arc_easy", "piqa", "winogrande", "boolq"]
# C4 and PG19 are also from the "House of cards: Massive weights..." paper
# codeparrot just for testing (it's small)

LLM_EVAL_PPL_TASKS = [
    EVAL_CODEPARROT_PARAMS,
    # EVAL_EMOZILLA_PG19_PARAMS,
    # EVAL_TINY_SHAKESPEARE_PARAMS,
]
