SAVE_LA_INPUTS_AND_WEIGHTS = False

# We select K1 topk activations first, then K2 topk weights based on those activations
# We might want to use K1 > K2 when K2 is small (say, K2=1). For example, if we take
# top-k weights based on their influence, some smaller activation (not the largest one) might
# have weights with larger influence.
# I don't know which selection strategy is better: remove weights from largest activations,
# or remove weights with largest influcence, but the below parameter was intended to be used
# as K1
TOPK_ACTIVATIONS_PER_ITER = 100

# max activations removed in total, over N_ITERATIONS
# TODO: add this to the grid search params, so we have it in fname?
TOPK_MAX_ACTIVATIONS_REMOVED = 10000

# dumb check so we don't get a wrong dimension
# For example, if we have activation layer with shape [1, 22, 1152]
# and we take the last dimension as tokens, we will get an error.
# `102` because we might have something like [eos] + range(100) + [bos]
MAX_TOKENS_TO_CHECK = 102

# file sizes might be quite large when we save activation layers for all tokens
SAVE_MAXTOKEN_DATA_ONLY = True


USE_COMPILED_MODEL = False


EVAL_ACC = True
# tasks from the "House of cards: Massive weights..." paper
EVAL_ACC_TASKS = ["arc_challenge", "arc_easy", "piqa", "winogrande", "boolq"]
# C4 and PG19 are also from the "House of cards: Massive weights..." paper
# codeparrot just for testing (it's small)
EVAL_PPL_TASKS = [
    {"dataset_name": "emozilla/pg19", "dataset_field": "text"},
    # {"dataset_name": "allenai/c4", "dataset_subset": "en", "dataset_field": "text"},
    {
        "dataset_name": "codeparrot/codeparrot-clean-valid",
        "dataset_field": "content",
        "dataset_partition": "train",
    },
]


# show max activation across all layers in the logs
# WARNING: it might slow down the algorithm since we compute
# maximums across all layers and blocks, not just on the
# layers where we select large activations and modify
# weights
# You can disable this setting if you don't check the logs: all
# activation info is saved in the experiment data,
# you can analyze activations using this data
LOG_MAX_ACTIVATION_INFO = True
