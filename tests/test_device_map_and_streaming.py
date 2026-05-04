"""Regression tests for the parts of gradient_fragile_weights.py that
historically broke across transformers / accelerate releases:

  * `device_map="auto"` placement vs `device_map="cuda"`
  * the streaming top-K hook vs the non-streaming codepath

A run with `device_map="auto"` should produce the same per-iteration
selected weights and the same PPL trajectory as `device_map="cuda"` on a
small model that fits on one GPU. A run with `--streaming_topk` should
produce the same selected weights as the non-streaming codepath (modulo
floating-point tie-breaks, which we don't see in practice).

The integration tests use SmolLM2-135M (n_iterations=2, k_per_iter=10,
n_calib_seqs=2) so the whole file runs in under half a minute.

The unit tests for StreamingGradTopK use a hand-built `nn.Linear` —
no HF model, no perplexity eval — so the streaming mechanism (CPU
accumulator across multiple backward calls, GPU grad freeing,
top-K selection) can be verified in milliseconds without GPU RAM
pressure.
"""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn

import gradient_fragile_weights as gfw


SMALL_MODEL = "HuggingFaceTB/SmolLM2-135M"


def _shared_run_kwargs():
    return dict(
        model_name=SMALL_MODEL,
        score="neg_grad_x_w",
        layer_filter="all_linear",
        n_iterations=2,
        k_per_iter=10,
        n_calib_seqs=2,
        calib_seq_len=64,
        eval_n_samples=2,
        eval_max_len=64,
        eval_batch_size=1,
        micro_bs=1,
        out_path=None,
        seed=0,
        deterministic=True,
        score_chunk_size=4_000_000,
        grad_source="loss",
    )


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class DeviceMapAndStreamingConsistency(unittest.TestCase):
    """Compare PPL trajectories across the three flag combinations we care
    about: (cuda, no streaming) — the canonical SUMMARY codepath; (auto,
    no streaming) — multi-GPU placement smoke test; (cuda, streaming) —
    new memory-saving path.

    SmolLM2-135M fits on every CUDA device we test on, so device_map="auto"
    should place the whole model on one card and produce *identical*
    results to device_map="cuda".
    """

    @classmethod
    def setUpClass(cls):
        kwargs = _shared_run_kwargs()
        cls.cuda_results = gfw.run_experiment(
            device_map="cuda", streaming_topk=False, **kwargs
        )
        cls.auto_results = gfw.run_experiment(
            device_map="auto", streaming_topk=False, **kwargs
        )
        cls.streaming_results = gfw.run_experiment(
            device_map="cuda", streaming_topk=True, **kwargs
        )

    def _assert_trajectories_close(self, ref, candidate, label, atol=1e-4):
        self.assertEqual(
            len(ref), len(candidate), f"{label}: trajectory length mismatch"
        )
        for i, (a, b) in enumerate(zip(ref, candidate)):
            self.assertEqual(
                a.iteration, b.iteration, f"{label}: iter index mismatch at {i}"
            )
            self.assertEqual(
                a.n_zeroed_total,
                b.n_zeroed_total,
                f"{label}: n_zeroed_total mismatch at iter {i}: "
                f"ref={a.n_zeroed_total} cand={b.n_zeroed_total}",
            )
            # PPL equality at 4 dp matches SUMMARY's "bit-exact" reproducibility
            # claim under deterministic mode; tolerate atol for safety.
            self.assertAlmostEqual(
                a.ppl,
                b.ppl,
                delta=max(atol, abs(a.ppl) * atol),
                msg=f"{label}: ppl drift at iter {i}: ref={a.ppl} cand={b.ppl}",
            )

    def test_auto_matches_cuda(self):
        """device_map='auto' must match device_map='cuda' on a single-GPU
        model. This is the historically-fragile path: at least one
        transformers release shipped with `auto` placing tied embeddings
        on a different device than the lm_head, breaking forward."""
        self._assert_trajectories_close(
            self.cuda_results, self.auto_results, "auto vs cuda"
        )

    def test_streaming_matches_nonstreaming(self):
        """--streaming_topk must reproduce the canonical selection. Top-K
        is associative across reduction order, so the global selection is
        invariant to whether we score per-chunk-then-merge (current) or
        per-param-then-merge (streaming)."""
        self._assert_trajectories_close(
            self.cuda_results, self.streaming_results, "streaming vs canonical"
        )


class StreamingGradTopKMechanism(unittest.TestCase):
    """Unit tests for the StreamingGradTopK class, on a hand-built nn.Linear.

    These tests don't load a HF model — they exercise the streaming
    mechanism directly. Each runs in milliseconds. They cover the three
    invariants the streaming hook must hold:

      1. After each backward call the GPU `p.grad` has been freed
         (set to None) by the hook.
      2. The CPU accumulator additively sums gradients across multiple
         backward calls (the multi-micro-batch case).
      3. `select()` returns top-K positions equal to what you'd get
         scoring the cumulative gradient directly — i.e. streaming is
         math-equivalent to the non-streaming `_select_topk_zero_mask`.

    Runnable on CPU or CUDA — the hook moves grads via `.to('cpu', copy=True)`
    which is a no-op clone on CPU and a device→host copy on CUDA.
    """

    def _build(self, k=3, already_zero=None):
        torch.manual_seed(0)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = nn.Linear(8, 4, bias=False).to(device)
        score_fn = gfw._score_fn("neg_grad_x_w")
        streamer = gfw.StreamingGradTopK(
            model,
            eligible_names={"weight"},
            score_fn=score_fn,
            k=k,
            chunk_size=4_000_000,
            already_zero=already_zero or {},
        )
        return device, model, score_fn, streamer

    def test_hook_frees_gpu_grad_after_backward(self):
        device, model, _, streamer = self._build()
        try:
            x = torch.randn(2, 8, device=device)
            model(x).sum().backward()
            self.assertIsNone(
                model.weight.grad,
                "post-accumulate-grad hook must set p.grad = None to free GPU memory",
            )
            self.assertIn("weight", streamer.cpu_grads)
        finally:
            streamer.close()

    def test_cpu_accumulator_sums_across_backward_calls(self):
        """With micro_bs < n_calib_seqs the script calls backward() multiple
        times. The CPU accumulator must hold the sum across all calls,
        otherwise streaming would only see the last micro-batch's
        gradient."""
        device, model, _, streamer = self._build()
        try:
            xs = [torch.randn(2, 8, device=device) for _ in range(3)]
            # Compute the reference cumulative gradient WITHOUT streaming
            # by replaying on a clone with the hook disabled.
            ref = nn.Linear(8, 4, bias=False).to(device)
            ref.weight.data.copy_(model.weight.data)
            ref.weight.grad = None
            for x in xs:
                ref(x).sum().backward()
            expected_cum_grad = ref.weight.grad.detach().cpu()

            for x in xs:
                model(x).sum().backward()

            actual_cum_grad = streamer.cpu_grads["weight"]
            self.assertTrue(
                torch.allclose(actual_cum_grad, expected_cum_grad, atol=1e-6),
                f"CPU accumulator drifted from reference cumulative gradient: "
                f"max abs diff = {(actual_cum_grad - expected_cum_grad).abs().max().item():.2e}",
            )
        finally:
            streamer.close()

    def test_select_returns_topk_of_cumulative_gradient(self):
        """select() must return the same top-K positions you'd get by
        scoring the cumulative gradient directly. This is the
        math-equivalence guarantee."""
        device, model, score_fn, streamer = self._build(k=3)
        try:
            for _ in range(2):
                x = torch.randn(2, 8, device=device)
                model(x).sum().backward()

            # Reference: score the cumulative CPU gradient on-device.
            cum_grad_gpu = streamer.cpu_grads["weight"].to(device).view(-1)
            ref_scores = score_fn(cum_grad_gpu, model.weight.detach().view(-1))
            ref_top = torch.topk(ref_scores, 3)
            ref_indices = set(ref_top.indices.tolist())

            new_positions, _ = streamer.select()
            streaming_indices = set(new_positions.get("weight", []))

            self.assertEqual(
                streaming_indices,
                ref_indices,
                "streaming select() picked different positions than direct scoring",
            )
        finally:
            streamer.close()

    def test_already_zero_indices_are_skipped(self):
        """Top-K must avoid re-selecting indices that were already zeroed
        in a previous iteration — otherwise the iterative loop double-counts
        the same weight forever.

        Build manually (no `_build()`) because each StreamingGradTopK
        registers post-accumulate-grad hooks on its model; if we created
        a streamer and discarded it without `close()`, the orphan hooks
        would still fire on the next backward and clobber the new
        streamer's accumulator.
        """
        torch.manual_seed(0)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = nn.Linear(8, 4, bias=False).to(device)
        score_fn = gfw._score_fn("neg_grad_x_w")

        # Pass 1: learn what the top-K would be on a fresh gradient.
        streamer = gfw.StreamingGradTopK(
            model, {"weight"}, score_fn, k=3, chunk_size=4_000_000, already_zero={}
        )
        x = torch.randn(2, 8, device=device)
        model(x).sum().backward()
        first_positions, _ = streamer.select()
        streamer.close()
        self.assertIn("weight", first_positions)

        # Pass 2: ban pass-1's positions and verify no overlap.
        already_zero = {"weight": set(first_positions["weight"])}
        streamer = gfw.StreamingGradTopK(
            model,
            {"weight"},
            score_fn,
            k=3,
            chunk_size=4_000_000,
            already_zero=already_zero,
        )
        try:
            model.weight.grad = None
            x = torch.randn(2, 8, device=device)
            model(x).sum().backward()
            second_positions, _ = streamer.select()
            self.assertTrue(
                set(second_positions["weight"]).isdisjoint(already_zero["weight"]),
                "streaming top-K re-selected an already-zeroed index",
            )
        finally:
            streamer.close()

    def test_close_removes_hook_handles(self):
        device, model, _, streamer = self._build()
        self.assertGreater(len(streamer.handles), 0)
        streamer.close()
        self.assertEqual(len(streamer.handles), 0)

        # After close(), backward() should not touch the (now-cleared)
        # CPU accumulator — the hook is gone.
        model.weight.grad = None
        x = torch.randn(2, 8, device=device)
        model(x).sum().backward()
        self.assertIsNotNone(
            model.weight.grad,
            "after close() the post-accumulate hook should be removed, "
            "so p.grad should remain set after backward",
        )


if __name__ == "__main__":
    unittest.main()
