import enum

from fragile_weights.common.eval_util import (
    LLMDatasetParams,
    build_llm_inputs,
)
from fragile_weights.config.dataset_configs import CALIB_CODEPARROT_PARAMS


class InputTokensType(enum.Enum):
    BOS_OR_0 = enum.auto()
    BOS_OR_0_THEN_RANGE20_THEN_EOS_OR_0 = enum.auto()
    CODEPARROT_DATASET = enum.auto()


def get_calib_input_tokens(
    tokenizer,
    input_tokens_type: InputTokensType,
    llm_dataset_params: LLMDatasetParams | None = None,
):

    if llm_dataset_params is not None:
        inp = build_llm_inputs(tokenizer, llm_dataset_params)
        return inp.encoded_texts

    bos_or_0 = tokenizer.bos_token_id or 0
    eos_or_0 = tokenizer.eos_token_id or 0

    if input_tokens_type == InputTokensType.BOS_OR_0:
        input_tokens = [bos_or_0]
    elif input_tokens_type == InputTokensType.BOS_OR_0_THEN_RANGE20_THEN_EOS_OR_0:
        input_tokens = [bos_or_0] + [*range(20)] + [eos_or_0]
    elif input_tokens_type == InputTokensType.CODEPARROT_DATASET:
        inp = build_llm_inputs(tokenizer, CALIB_CODEPARROT_PARAMS)
        input_tokens = inp.encoded_texts
    else:
        raise ValueError(f"Unsupported input tokens type: {input_tokens_type}")
    return input_tokens
