import torch

from fragile_weights.act_based.input_tokens_type import _first_unpadded_sequence


def test_first_unpadded_sequence_returns_one_plain_token_list() -> None:
    input_ids = torch.tensor([[10, 11, 0], [20, 21, 22]])
    attention_mask = torch.tensor([[1, 1, 0], [1, 1, 1]])

    assert _first_unpadded_sequence(input_ids, attention_mask) == [10, 11]


def test_first_unpadded_sequence_supports_left_padding() -> None:
    input_ids = torch.tensor([[0, 10, 11]])
    attention_mask = torch.tensor([[0, 1, 1]])

    assert _first_unpadded_sequence(input_ids, attention_mask) == [10, 11]
