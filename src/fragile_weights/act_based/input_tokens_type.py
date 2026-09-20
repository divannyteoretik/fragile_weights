import enum
from dataclasses import replace

import torch

from fragile_weights.common.dataloader_params import LLMDataloaderParams
from fragile_weights.common.llm_util import make_llm_padded_dataloader
from fragile_weights.config.dataset_configs import CALIB_CODEPARROT_PARAMS


def _build_llm_inputs(tokenizer, dsp: LLMDataloaderParams):
    """Build the CPU tensors needed by the legacy activation-based API."""
    batch_size = dsp.n_samples if dsp.n_samples is not None else 1
    batches = make_llm_padded_dataloader(
        replace(dsp, batch_size=batch_size), tokenizer, device="cpu"
    )
    batch = next(iter(batches))
    return batch["input_ids"], batch["attention_mask"]


class InputTokensType(enum.Enum):
    BOS_OR_0 = enum.auto()
    BOS_OR_0_THEN_RANGE20_THEN_EOS_OR_0 = enum.auto()
    CODEPARROT_DATASET = enum.auto()


# Since the first experiments were not supposed to run on batch size > 1
# we take only the first sequence
# It's kind of comparable with the grad-based experiments: you
# can set --calib-samples=1 and see that the grad-based approach
# does work on a single sequence. Verified it on
# uv run -m fragile_weights.grad_based.run_simple_fragile_weights --model HuggingFaceTB/SmolLM2-135M --accuracy-tasks  --iterations 100  --filter all --calib-samples 1  # noqa: E501
def _first_unpadded_sequence(input_ids, attention_mask) -> list[int]:
    """Convert a tokenized dataset to the single sequence used by LA runs."""
    if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
        raise ValueError(
            "input_ids and attention_mask must be equally sized 2D tensors"
        )
    if input_ids.shape[0] == 0:
        raise ValueError("tokenized dataset must contain at least one sequence")
    return input_ids[0][attention_mask[0].bool()].tolist()


def get_calib_model_inputs(
    tokenizer,
    input_tokens_type: InputTokensType,
    llm_dataloader_params: LLMDataloaderParams | None = None,
) -> dict[str, torch.Tensor]:
    """Return a possibly batched calibration input for activation collection."""
    if llm_dataloader_params is not None:
        input_ids, attention_mask = _build_llm_inputs(tokenizer, llm_dataloader_params)
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    if input_tokens_type == InputTokensType.CODEPARROT_DATASET:
        input_ids, attention_mask = _build_llm_inputs(
            tokenizer, CALIB_CODEPARROT_PARAMS
        )
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    bos_or_0 = tokenizer.bos_token_id or 0
    eos_or_0 = tokenizer.eos_token_id or 0

    if input_tokens_type == InputTokensType.BOS_OR_0:
        input_tokens = [bos_or_0]
    elif input_tokens_type == InputTokensType.BOS_OR_0_THEN_RANGE20_THEN_EOS_OR_0:
        input_tokens = [bos_or_0, *range(20), eos_or_0]
    else:
        raise ValueError(f"Unsupported input tokens type: {input_tokens_type}")

    input_ids = torch.tensor([input_tokens], dtype=torch.long)
    return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
