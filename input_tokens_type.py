import enum

from global_config import MAX_TOKENS_TO_CHECK


class InputTokensType(enum.Enum):
    BOS_OR_0 = enum.auto()
    BOS_OR_EOS_OR_0 = enum.auto()
    BOS_OR_0_THEN_BOS_OR_0 = enum.auto()
    BOS_OR_0_THEN_EOS_OR_0 = enum.auto()
    BOS_OR_0_THEN_EOS_OR_0_THEN_RANGE20 = enum.auto()
    BOS_OR_0_THEN_RANGE20_THEN_EOS_OR_0 = enum.auto()


def get_input_tokens(tokenizer, input_tokens_type: InputTokensType):
    bos_or_0 = tokenizer.bos_token_id or 0
    eos_or_0 = tokenizer.eos_token_id or 0
    bos_or_eos_or_0 = tokenizer.bos_token_id or tokenizer.eos_token_id or 0

    if input_tokens_type == InputTokensType.BOS_OR_0:
        input_tokens = [bos_or_0]
    elif input_tokens_type == InputTokensType.BOS_OR_EOS_OR_0:
        input_tokens = [bos_or_eos_or_0]
    elif input_tokens_type == InputTokensType.BOS_OR_0_THEN_BOS_OR_0:
        input_tokens = [bos_or_0, bos_or_0]
    elif input_tokens_type == InputTokensType.BOS_OR_0_THEN_EOS_OR_0:
        input_tokens = [bos_or_0, eos_or_0]
    elif input_tokens_type == InputTokensType.BOS_OR_0_THEN_EOS_OR_0_THEN_RANGE20:
        input_tokens = [bos_or_0, eos_or_0] + [*range(20)]
    elif input_tokens_type == InputTokensType.BOS_OR_0_THEN_RANGE20_THEN_EOS_OR_0:
        input_tokens = [bos_or_0] + [*range(20)] + [eos_or_0]
    else:
        raise ValueError(f"Unsupported input tokens type: {input_tokens_type}")
    assert len(input_tokens) <= MAX_TOKENS_TO_CHECK, (
        f"input_tokens: {input_tokens}; len(input_tokens): {len(input_tokens)}"
    )
    return input_tokens
