import torch
import torch.nn as nn

from fragile_weights.common.eval_util import make_llm_dataloader


class TinyLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(16, 4)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embedding


def test_llm_dataloader_is_reiterable() -> None:
    input_ids = torch.arange(15).reshape(5, 3)
    attention_mask = torch.ones_like(input_ids)
    loader = make_llm_dataloader(
        TinyLM(),
        (input_ids, attention_mask),
        batch_size=2,
    )

    first_pass = list(loader)
    second_pass = list(loader)

    assert [len(batch["input_ids"]) for batch in first_pass] == [2, 2, 1]
    assert torch.equal(first_pass[0]["input_ids"], input_ids[:2])
    assert torch.equal(first_pass[2]["attention_mask"], attention_mask[4:])
    assert all(
        torch.equal(first["input_ids"], second["input_ids"])
        for first, second in zip(first_pass, second_pass)
    )
