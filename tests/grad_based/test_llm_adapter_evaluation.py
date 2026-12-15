from types import SimpleNamespace

import fragile_weights.grad_based.llm.llm_adapter as llm_adapter


def make_adapter(
    *,
    ppl_tasks=(),
    accuracy_tasks=(),
    accuracy_samples=None,
    ppl_metrics=("ppl", "ppl_llama"),
):
    adapter = object.__new__(llm_adapter.LLMModelAdapter)
    adapter.config = SimpleNamespace(
        eval_ppl_dataloader_params=ppl_tasks,
        accuracy_tasks=accuracy_tasks,
        accuracy_samples=accuracy_samples,
        ppl_metrics=ppl_metrics,
    )
    adapter.eval_ppl_dataloader_arr = [object() for _ in ppl_tasks]
    adapter.eval_ppl_llama_batches_arr = [object() for _ in ppl_tasks]
    adapter.full_model = object()
    adapter.tokenizer = object()
    return adapter


def test_evaluate_supports_perplexity_only(monkeypatch):
    task = SimpleNamespace(path="wikitext")
    adapter = make_adapter(ppl_tasks=(task,))

    def fake_perplexity(model, data, *, protocol="ppl"):
        return 15.0 if protocol == "ppl_llama" else 12.5

    monkeypatch.setattr(llm_adapter, "perplexity", fake_perplexity)

    assert adapter.evaluate() == {
        "ppl": {"wikitext": 12.5},
        "ppl_llama": {"wikitext": 15.0},
        "acc": {},
    }


def test_evaluate_supports_accuracy_only_and_compacts_results(monkeypatch):
    adapter = make_adapter(accuracy_tasks=("arc_easy", "boolq"), accuracy_samples=25)
    raw_results = {
        "results": {
            "arc_easy": {"acc,none": 0.6, "acc_stderr,none": 0.1},
            "boolq": {"acc,none": 0.7, "acc_stderr,none": 0.09},
        },
        "n-samples": {
            "arc_easy": {"original": 2376, "effective": 25},
        },
        "samples": {"arc_easy": [{"large": "record"}]},
    }
    calls = []

    def fake_eval(*args, **kwargs):
        calls.append((args, kwargs))
        return raw_results

    monkeypatch.setattr(llm_adapter, "eval_tasks_cached", fake_eval)

    assert adapter.evaluate() == {
        "ppl": {},
        "ppl_llama": {},
        "acc": {
            "arc_easy": {
                "value": 0.6,
                "stderr": 0.1,
                "n_samples": 25,
            },
            "boolq": {
                "value": 0.7,
                "stderr": 0.09,
                "n_samples": 25,
            },
        },
    }
    assert calls[0][1]["log_samples"] is False
