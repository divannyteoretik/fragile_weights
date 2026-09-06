from dataclasses import replace

from fragile_weights.common.dataloader_params import (
    ImageClassificationDataloaderParams,
    LLMDataloaderParams,
)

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
    name="en",
    split="train",
    max_length=512,
)

TINY_SHAKESPEARE_PARAMS = LLMDataloaderParams(
    path="karpathy/tiny_shakespeare",
    column="text",
    split="train",
    max_length=512,
    is_single_document=True,
)

EVAL_CODEPARROT_PARAMS = replace(CODEPARROT_PARAMS, **PPL_EVAL_PARAMS)
EVAL_EMOZILLA_PG19_PARAMS = replace(EMOZILLA_PG19_PARAMS, **PPL_EVAL_PARAMS)
EVAL_TINY_SHAKESPEARE_PARAMS = replace(
    replace(TINY_SHAKESPEARE_PARAMS, **PPL_EVAL_PARAMS), offset=0
)

CALIB_CODEPARROT_PARAMS = replace(CODEPARROT_PARAMS, **PPL_CALIB_PARAMS)

ACT_CODEPARROT_PARAMS = replace(CODEPARROT_PARAMS, **PPL_ACT_PARAMS)


# tasks from the "House of cards: Massive weights..." paper
LLM_EVAL_ACC_TASKS = ["arc_challenge", "arc_easy", "piqa", "winogrande", "boolq"]
# C4 and PG19 are also from the "House of cards: Massive weights..." paper
# codeparrot just for testing (it's small)
LLM_EVAL_PPL_TASKS = [
    EVAL_CODEPARROT_PARAMS,
    # EVAL_EMOZILLA_PG19_PARAMS,
    EVAL_TINY_SHAKESPEARE_PARAMS,
]


MNISTMLP_TRAIN_PARAMS = {}  # taking full train without changes


MNISTMLP_CALIB_NSAMPLES = 2000  # 1k works slightly worse, 4k doesn't make a difference
MNISTMLP_ACT_NSAMPLES = 1000

MNISTMLP_CALIB_PARAMS = {
    "split": "test",
    "offset": 0,
    "n_samples": MNISTMLP_CALIB_NSAMPLES,
}
MNISTMLP_ACT_PARAMS = {
    "split": "test",
    "offset": MNISTMLP_CALIB_NSAMPLES,
    "n_samples": MNISTMLP_ACT_NSAMPLES,
}
MNISTMLP_EVAL_PARAMS = {
    "split": "test",
    "offset": MNISTMLP_CALIB_NSAMPLES + MNISTMLP_ACT_NSAMPLES,
    # the test part of mnist is 10k samples, so we should have 7k left for evaluation
}

MNISTMLP_PARAMS = ImageClassificationDataloaderParams(
    path="ylecun/mnist", split="train"
)

MNISTMLP_CALIB_PARAMS = replace(MNISTMLP_PARAMS, **MNISTMLP_CALIB_PARAMS)
MNISTMLP_ACT_PARAMS = replace(MNISTMLP_PARAMS, **MNISTMLP_ACT_PARAMS)
MNISTMLP_EVAL_PARAMS = replace(MNISTMLP_PARAMS, **MNISTMLP_EVAL_PARAMS)
