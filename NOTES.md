# Personal Notes

## SWI/MWI vs Grad Based

Previous work showed that some models are fragile to a few removals of weights. Still, some models were quite robust to removals

Here is our attempt to reproduce Super Weights. Gemma models and Phi-3-Medium are almost not affected by removals

![Accuracy during fragile-weight removal](assets/plot_act_removed_weights_vs_eval_swi.png)

We tried different act-based weight selection and algorithm selection algorithms (see notebooks/act_based/experiment_02_analysis.ipynb). This included extension to non-MLP layers, and norms. We haven't found any method breaking all tested networks with small amount of removals (~10-50 weights).

Then, we moved on to grad-based removals and figured out that they work, and work well. For example, if we remove weights on the same scope (MLP_DOWN) via `abs(grad*weight)`, accuracy on Gemma-2B is reduced, and Phi-3-Medium is completely broken

![Accuracy during fragile-weight removal](assets/plot_grad_removed_weights_vs_eval_mlp_down_abs.png)

As a result, we have a simple and "natural" method for finding fragile params that doesn't depend on outliers. Previos research has shown fragility of outlier activations (basically equivalent to removal of the corresponding norm weights) or fragility of their weights in MLP_DOWN/MLP_UP/MLP_GATE. Our work can be agnostic to all of that: just compute grads, combine them with weights and remove top-K.

Previous work, like https://arxiv.org/abs/1906.10771 already used `abs(grad*w)` for weight importance estimation. We just showed that top-K  `abs(grad*weight)` weights are fragile, and slightly modified selecction to `-grad*w` for weights that are usually even more fragile to zeroing.

Now, the question was "how act-based and grad-based methods are related"? Firstly, I planned to collect activation info simultaneously with grads, then run grad based algorithms and see whether collected weights "belong" to the top X% of activations. I vibe-coded it, and it kind of worked, but the code was horrifying. Then I thought about measuring connection between grad-based weights and outliers indirectly, and that turned out into "fixed fraction intervention" experiments: we remove or retain only selected weights and see what happens with outliers.

The most interesting part of "fixed fraction interventions" for me is MNIST experiments (see tables in the appendix of our paper)

1. They differ from the rest experiments on all `-grad*weight` and on 0.1% and 1% `abs(grad*weight)` removals: "top removed" values are often larger than "random removed". However, the results are similar to the rest experiments on 5% of removals on `abs(grad*weight)`.
2. They clearly show the difference between Adam and SGD
3. "Top retained" is consistent with the rest of the experiments, both on SGD and Adam, which shows that this phenomenon occur on the most basic network architecture (no norms, only 300K params) with the most basic training (pure SGD)


## Fragile Weights and Outliers

In "Massive Weights" Figure 4, some models are completely destroyed right away, while some are quite robust to removal. After I saw it, I had the following questions:

1. Does it mean that some models are more robust than others?
2. Does it mean that act-based methods don't perform well on some fragile models?
3. What happens with outliers when model is broken?
4. Can we reduce outliers on "stable" models (without hurting their performance) by removing some of their weights?
5. Is fragility correlated with outliers? In other words, if we somehow reduce outliers, do we automatically get more stable models?


I don't have exact answers, but here is my opinion:

1. Yes, for example early Llamas are very fragile, while Muse Glimmer is quite stable. There is a possibility that all methods we tried are not general and they simply can't find "true" fragile weights, but we tried a bunch of act-based methods, grad-based methods, and |w| baseline, and that's evidence for assuming that some models are more fragile than others.
2. Yes, again. When compared on MLP-down only, Superweights and Massive Weight do not break phi-3-medium-4k-instruct. Accuracy is lower and perplexity (ppl) is higher than on act-based methods even on the |w| baseline (check with `uv run -m scripts.print_sparse_accuracy_tables --llm-acc-selection last-iter`). Also check ppl on gemma models, and keep in mind that MWI removes hundreds of thousands of weights, so the budget is not matched there.
3. I don't know. Often, they are reduced, even after a few removals (see Figure 12 in the appendix of our paper). Sometimes, they go up (that's why we clip the y axis). Sometimes, they stay almost the same. A completely broken model can have almost the same maxabs, see `results/grad_based/gemma-4-31B__sparse_0001__filter_all__n_iters_0050__seed_0__09fcc1bf685229b8.json.zst`
4. In theory, we can do that. For example, we might try to remove non-fragile weights on large activations. However, it's hard to believe it will work on "good" models where outliers are already reduced, like Muse-Glimmer-30B.
5. I was going to say that models with larger initial maxabs are more fragile after I saw gpt-oss-20b, Muse-Glimmer-30B, and Inkling-2-Mini results. However, the full picture is more complicated. Below is the table that shows how many param removals are necessary to reach averaged accuracy 0.45 (slightly above random). Even if we focus on ~20-30B models, we see that gemma-4-31B is more stable than Qwen3.8-27B even though Qwen has lower maxabs. It might be the case that some outlier-reduction techniques make models more robust, since Muse-Glimmer-30B and Inkling-2-Mini are very stable relative to other tested models of similar size, but our research doesn't prove/disprove that. Also, I have to mention that we remove different number of weights per iteration in the below results, and, strictly speaking, they can't be used for fair comparison. That's for a reason: we evaluate accuracy on each iteration and remove 10 weight per iter in some cases to break more of them within a limited compute budged.

| model                    |        n params | method       | initial maxabs | n_removed_total | n_rm_per_iter |
| :----------------------- | --------------: | :----------- | -------------: | --------------: | ------------: |
| gpt2                     |     124,439,808 | neg_grad_x_w |           2576 |               0 |             1 |
| gemma-2-2b               |   2,614,341,888 | neg_grad_x_w |            500 |              28 |             1 |
| phi-3-mini-4k-instruct   |   3,821,079,552 | neg_grad_x_w |           7488 |               7 |             1 |
| llama-2-7b-hf            |   6,738,415,616 | abs_grad_x_w |           2432 |               2 |             1 |
| Mistral-7B-v0.1          |   7,241,732,096 | neg_grad_x_w |            428 |               4 |             1 |
| Meta-Llama-3-8B          |   8,030,261,248 | abs_grad_x_w |            316 |               7 |             1 |
| gemma-2-9b               |   9,241,705,984 | neg_grad_x_w |            524 |              25 |             1 |
| llama-2-13b-hf           |  13,015,864,320 | abs_grad_x_w |           1200 |               7 |             1 |
| phi-3-medium-4k-instruct |  13,960,238,080 | abs_grad_x_w |          19328 |              12 |             1 |
| gpt-oss-20b              |  20,914,757,184 | neg_grad_x_w |          41984 |              36 |             1 |
| Inkling-2-Mini           |  26,386,412,544 | neg_grad_x_w |            200 |             480 |            10 |
| Qwen3.8-27B              |  26,895,998,464 | neg_grad_x_w |           1200 |               1 |             1 |
| Muse-Glimmer-30B         |  29,776,626,688 | neg_grad_x_w |            326 |             250 |            10 |
| gemma-4-31B              |  31,273,086,512 | neg_grad_x_w |           4096 |              40 |             1 |
| gpt-oss-120b             | 116,829,156,672 | neg_grad_x_w |          87552 |             150 |            10 |
