import torch
import torch.nn as nn

from fragile_weights.common.llm_util import (
    transformer_dim_reduction,
    transformer_reduction_dims,
    transformer_token_dim,
)
from fragile_weights.grad_based.base.act_helpers import ActivationTopKCollector


def test_transformer_dim_reduction_covers_supported_transformer_layouts():
    assert transformer_token_dim("gpt2", 2) == 0
    assert transformer_token_dim("gpt2", 3) == 1
    assert transformer_token_dim("gemma3_text", 4) == 2

    two_dimensional = torch.arange(3 * 4).reshape(3, 4).float()
    reduced = transformer_dim_reduction("gpt2", "projection", two_dimensional)
    assert transformer_reduction_dims("gpt2", "projection", two_dimensional) == (0,)
    assert reduced.shape == (4,)
    assert torch.equal(reduced, two_dimensional.abs().amax(dim=0))

    three_dimensional = torch.arange(2 * 3 * 4).reshape(2, 3, 4).float()
    reduced = transformer_dim_reduction("gpt2", "projection", three_dimensional)
    assert reduced.shape == (4,)
    assert torch.equal(reduced, three_dimensional.abs().amax(dim=(0, 1)))

    gemma = torch.arange(2 * 3 * 5 * 4).reshape(2, 3, 5, 4).float()
    reduced = transformer_dim_reduction("gemma3_text", "q_norm", gemma)
    assert transformer_reduction_dims("gemma3_text", "q_norm", gemma) == (0, 2)
    assert reduced.shape == (3, 4)
    assert torch.equal(reduced, gemma.abs().amax(dim=(0, 2)))

    qwen = torch.arange(2 * 5 * 3 * 4).reshape(2, 5, 3, 4).float()
    reduced = transformer_dim_reduction("qwen3", "q_norm", qwen)
    assert transformer_reduction_dims("qwen3", "q_norm", qwen) == (0, 1)
    assert reduced.shape == (3, 4)
    assert torch.equal(reduced, qwen.abs().amax(dim=(0, 1)))


def test_collector_uses_custom_reduction_and_deduplicates_coordinates():
    calls = []

    def reduction(
        model_name: str, module_name: str, activations: torch.Tensor
    ) -> torch.Tensor:
        calls.append((model_name, module_name))
        return activations.abs().amax(dim=0)

    linear = nn.Linear(2, 2, bias=False)
    model = nn.Sequential(linear)
    with torch.no_grad():
        linear.weight.copy_(torch.eye(2))

    collector = ActivationTopKCollector(
        model=model,
        topk_k_to_collect=2,
        dim_reduction_fn=reduction,
    )
    collector.collect({"input": torch.tensor([[1.0, 2.0]])})
    collector.collect({"input": torch.tensor([[3.0, 1.0]])})

    assert calls == [("Sequential", "0"), ("Sequential", "0")]
    assert len(collector.topk_per_module["0"]) == 2
    topk = collector.get_topk_global()
    assert [(activation.index, activation.value) for activation in topk] == [
        ((0,), 3.0),
        ((1,), 2.0),
    ]
