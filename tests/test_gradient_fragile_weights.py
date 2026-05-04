import unittest

import torch
import torch.nn as nn

import gradient_fragile_weights as gfw


class ChunkedSelectorTest(unittest.TestCase):
    def test_chunked_selector_zeroes_sparse_flat_indices(self):
        model = nn.Sequential(
            nn.Linear(8, 4, bias=False),
            nn.Linear(4, 2, bias=False),
        )
        for _, p in model.named_parameters():
            p.grad = torch.arange(p.numel(), dtype=p.dtype, device=p.device).view_as(p)

        selected, thresh = gfw._select_topk_zero_mask(
            model,
            lambda name, p: True,
            gfw._score_fn("abs_grad_x_w"),
            k=5,
            already_zero_indices={},
            score_chunk_size=7,
        )

        zeroed = {}
        n_zeroed = gfw._apply_zeros(model, selected, zeroed)

        self.assertEqual(n_zeroed, 5)
        self.assertEqual(sum(len(indices) for indices in zeroed.values()), 5)
        self.assertTrue(torch.isfinite(torch.tensor(thresh)))

        selected_after_zeroing, _ = gfw._select_topk_zero_mask(
            model,
            lambda name, p: True,
            gfw._score_fn("abs_grad_x_w"),
            k=5,
            already_zero_indices=zeroed,
            score_chunk_size=7,
        )

        self.assertTrue(selected_after_zeroing)
        for name, indices in selected_after_zeroing.items():
            self.assertTrue(set(indices).isdisjoint(zeroed[name]))


if __name__ == "__main__":
    unittest.main()
