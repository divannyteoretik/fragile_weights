# Fragile Weights

Finding 'weak points' in neural networks and showing how they are related to outliers.

Paper: https://arxiv.org/abs/2612.08980

This project is closely related to and was inspired by:

- The Super Weight in Large Language Models https://arxiv.org/abs/2411.07191
- House of Cards: Massive Weights in LLMs https://arxiv.org/abs/2410.01866
- "Deep Inside Convolutional Networks": Visualising Image Classification Models and Saliency Maps https://arxiv.org/pdf/1312.6034
- Intriguing properties of neural networks https://arxiv.org/pdf/1312.6199

Here, we denote by 'weight' any trainable parameter scalar, including scalars in norms. Also, when we say 'maxabs activation', we mean the global maximum absolute activation measured on PyTorch module outputs (i.e., we don't monitor everything that's going on inside of torch modules, like multiplications in MoE experts).


## TLDR

We iteratively remove (zero out) weights with the largest first-order Taylor loss impact `abs(grad * weight)`, focusing in particular on the loss-increasing direction identified by `-grad * weight`. Often, a few iterations are enough to "break" a model.

Example of weight removal with the `-grad * weight` selection criterion: the number of removed parameters vs average accuracy of five LLM benchmarks.

![Accuracy during fragile-weight removal](assets/plot_grad_removed_weights_vs_eval_all_neg.png)

<details>
<summary>Disclaimer</summary>

In this plot, we select weights from all trainable parameters, including norm layers.
The repository supports a wide range of parameter filters. Check `uv run --extra notebook -m scripts.experiment_plots` for more plots, including MLP_DOWN-only results.

</details>


Weights with high `abs(grad * weight)` scores are connected to outliers: removing even the top 0.1% of such weights usually decreases global maxabs activation more than the corresponding random removals, while retaining only those top weights usually produces higher maximum activations than the corresponding random retention.

Check [informal research notes](NOTES.md) for motivation, summary, and some additional results not included in the paper. These notes are a companion discussion, and the paper and generated result tables are authoritative.


## Breaking models

The Super Weight paper breaks several transformer models with a few weight removals. Massive Weights uses a similar method and shows that some models are robust to removals (see figure 4 in the paper).

We propose a simple fragile weights search algorithm for any differentiable function for which we can compute loss, and show its effectiveness on networks of different sizes and types. For example, reaching approximately random accuracy takes

- 1 weight removal on Qwen/Qwen3.8-27B (~3.3e-11 of all parameters)
  - Result: `results/grad_based/Qwen3.8-27B__sparse_0001__filter_all__n_iters_0015__seed_0__563267ae0f9dacf2.json.zst`
- ~300 weight removals on meta-models/Muse-Glimmer-30B (~1e-8 of all parameters)
  - Result: `results/grad_based/Muse-Glimmer-30B__sparse_0010__filter_all__n_iters_0050__seed_0__b57d4732d4ec3463.json.zst` (10 removals per iteration; accuracy evaluated on 25 examples per task).
- ~15 weight removals on facebook/deit-small-patch16-224 (~7e-7 of all parameters)
  - Result: `results/grad_based/sparse_experiments/deit-small-patch16-224__sparse_0001__filter_all__n_iters_0050__seed_0__e46eb7048c34dd30.json.zst` (see iteration 15).
- ~50 weight removals on microsoft/resnet-34 (~2e-6 of all parameters)
  - Result: `results/grad_based/sparse_experiments/resnet-34__sparse_0001__filter_all__n_iters_0050__seed_0__d8cb5c078a00c2dc.json.zst` (see iteration 50).
- several percent of weights on MNIST MLP (~1e-2 of all parameters)

The four linked sparse runs use `neg_grad_x_w` with all parameters eligible. You can download the result files from the [Hugging Face dataset](https://huggingface.co/datasets/divannyteoretik/fragile_weights/tree/main/results), and inspect them without loading a model:

```shell
uv run -m scripts.print_grad_based_results <result-file.json.zst>  # --aggregate-removals # might be useful on Muse-Glimmer-30B to skip full idxs and scores

uv run --extra notebook -m scripts.summarize_launch_result <result-file.json.zst>
```


Our method was inspired by basic adversarial attacks from "Intriguing properties..." (see figure 5 in that paper). The difference is that we modify weights of the model instead of the input, and we make sparse modifications (remove several weights) instead of adding imperceptible noise to all parameters.

### Weight selection

We compute a score for each weight and then choose the top-k weights for removal.

The default score function is `-(grad * weight)`, or `neg_grad_x_w` in code. As an analogy, you can think of it as an optimization step in the opposite direction (gradient ascent, we increase the loss) on top-k critical weights: if weight and grad have opposite signs, adding them moves the weight toward zero (or beyond zero), so setting weight to zero is equivalent to adding grad with some positive coefficient.

If we choose `abs(grad * weight)`, the approach can be interpreted as "inverse pruning". The most straightforward way to prune a network is to compute "importance" of weights, e.g., via `abs(grad * weight)`, and then remove everything except a small subset of weights with the highest importance. Here, we do the opposite: take a few weights with highest importance and remove them.

The repo is focused on weight removals and we only set weights to zero, so the  `-(grad * weight)` selection is often more efficient. For arbitrary perturbations proportional to the original weight magnitudes, selecting by abs(grad * weight) and moving selected weights in the gradient-ascent direction might be more destructive than zeroing them. If perturbation size is independent of weight magnitude, weights with the largest `abs(grad)` may be the most destructive to perturb.

## Relation to outliers

The proposed algorithm for finding fragile weights has to work: we remove the most "important" weights (scored by `abs(grad * weight)`) and the network breaks, at least eventually. But how are weights with high `abs(grad * weight)` scores related to Super/Massive weights chosen based on activation outliers?

We show that outliers are connected to the "core" of the network, i.e., weights with the highest `abs(grad * weight)` scores.

We perform two interventions: remove weights with the highest `abs(grad * weight)` scores, and retain them. Each intervention has the corresponding random control where we remove/retain the same number of weights from each parameter tensor.

The results are:
- for removal, the maxabs activation is lower on target removals (when target weights are removed, outliers decrease more than under random removal)
- for retention, the maxabs activation is higher on target retention (when target weights are retained, outliers are larger than under random retention)

The table below shows maximum activations for the `abs(grad * weight)` selection with a 0.1% top-score mask.

There are 5 random control launches. Random controls are matched per parameter tensor (we remove the same number of scalars in the same tensors). For each seed, "Random retained" is the complement of "Random removed". Bold marks a target removal that is not below the random median or a target retention that is not above the random median. Random results are reported as "median [minimum--maximum]"

| Model                    | Baseline | Top removed |        Random removed | Top retained |      Random retained |
| :----------------------- | -------: | ----------: | --------------------: | -----------: | -------------------: |
| gemma-2-2b               |      502 |       41.25 |        206 [145--288] |          520 |       202 [179--203] |
| gemma-2-9b               |      524 |        84.5 |        224 [161--264] |      **308** |       544 [502--564] |
| gpt2                     |    2 576 |         213 |    1 064 [166--1 912] |        1 224 |       31 [17--51.75] |
| Meta-Llama-3-8B          |      316 |        8.44 |    9.38 [8.81--11.62] |          204 | 32.75 [22.75--34.25] |
| llama-2-13b-hf           |    1 200 |        3.02 |     7.59 [4.81--17.5] |        4 416 |    20.38 [18--20.88] |
| llama-2-7b-hf            |    2 432 |    **6.25** |     6.19 [5.72--7.62] |          358 |        35 [32.5--39] |
| Muse-Glimmer-30B         |      326 |        77.5 |        165 [135--250] |          414 |       274 [253--290] |
| phi-3-medium-4k-instruct |   19 328 |       10.62 |     18.75 [14.94--29] |        4 000 | 20.62 [11.88--35.75] |
| phi-3-mini-4k-instruct   |    7 552 |   **13.62** |      13.19 [9.75--36] |        4 448 |     44.5 [40.75--49] |
| Mistral-7B-v0.1          |      428 |       20.12 |   37.5 [27.12--54.25] |          169 |    26.75 [24.38--46] |
| gpt-oss-20b              |   41 984 |       2 224 | 5 152 [3 392--20 736] |        9 920 |       204 [190--252] |
| resnet-34                |    63.55 |       27.25 |  101.4 [70.83--150.3] |        38.12 |  12.18 [9.48--13.34] |
| deit-small-patch16-224   |     35.5 |       16.54 |  24.38 [21.81--28.23] |        27.65 | 17.11 [12.16--27.01] |

Note that:

1. When we remove 1% of parameters instead of 0.1%, llama-2-7b-hf and phi-3-mini-4k-instruct are no longer exceptions.
2. Gemma-2 computes normalization via `out * (1 + w)` instead of `out * w`, so zeroing a normalization parameter does not necessarily decrease its layer output.


## Launch it

Install uv first

```
pip3 install uv
```

Clone the repo and change to its directory.

### Getting pre-computed results

We uploaded the results to a Hugging Face dataset so you can verify or replay them. This is especially useful for the gradient-based methods because computing gradients for large models is expensive.

A replay loads the original model, applies the recorded removals iteratively, and evaluates each resulting model state. Depending on the adapter, evaluation may include perplexity, benchmarks, or generated images.

You can download precomputed results from Hugging Face and then:
- replay an experiment with the same config: `uv run -m fragile_weights.grad_based.replay_fragile_weights --launch-result-file some_result_file.json.zst`
- run other lm-eval benchmarks: `uv run -m fragile_weights.grad_based.llm.replay_llm_benchmarks --launch-result-file some_result_file.json.zst --accuracy-tasks arc_easy boolq hellaswag`
- chat with an LLM across recorded removal iterations: `uv run -m fragile_weights.grad_based.llm.llm_chat --launch-result-file some_result_file.json.zst`

Here is a quick start
```
# install hf cli
uv tool install huggingface-hub

# we have to get the necessary results
# the sparse experiments reported in the paper are in `results/grad_based/sparse_experiments/`
# the results that are not reported in the paper, including gpt-oss-120b, are in `results/grad_based/`
# let's download files from `results/grad_based/sparse_experiments`
hf download divannyteoretik/fragile_weights --repo-type dataset --include 'results/grad_based/sparse_experiments/*.json.zst' --local-dir .

# now we can replay results or chat with a model across removal iterations
uv run -m fragile_weights.grad_based.llm.llm_chat \
  --launch-result-file results/grad_based/sparse_experiments/gpt-oss-20b__sparse_0001__filter_all__n_iters_0050__seed_0__d1ed402480d7ff4b.json.zst
```

### Grad-based

Feel free to set `--iterations 100` or higher even if you don't plan to run them all. The result is written to disk after every iteration.

**Warning**: act/calib/eval datasets are placed next to each other on all adapters except LLMs, meaning the selected samples may depend on other dataset sample sizes. For example, we take different calibration samples for stable diffusion when act-samples=0 and act-samples=10, and they produce different results.

#### LLM

Let's break a small model first:

```shell
uv run -m fragile_weights.grad_based.run_simple_fragile_weights --model google/gemma-3-1b-it --iterations 5 --calib-max-length 256  --act-samples 0 --score neg_grad_x_w --filter all
```

Then you can chat with it:

```shell
# target removals
uv run -m fragile_weights.grad_based.llm.llm_chat --launch-result-file <filename printed at the beginning of the previous command>

# remove weights with random indexes
uv run -m fragile_weights.grad_based.llm.llm_chat --launch-result-file <filename printed at the beginning of the previous command> --randomize --randomize-x-factor 1
```

Type any text, `rm`, or `rm <N>`, where `<N>` is the number of iterations you want to go through.

<details>
   <summary>Chat example</summary>

```text
uv run -m fragile_weights.grad_based.llm.llm_chat --launch-result-file results/grad_based/gemma-3-1b-it__sparse_0001__filter_all__n_iters_0005__seed_0__e5cefab531c2ade8.json.zst

...

====================================================================================================
n removed weights: 0  ppl: {'codeparrot/codeparrot-clean-valid': 17.046373787079762, 'karpathy/tiny_shakespeare': 97.63636341468617}
====================================================================================================
Enter a message or type 'rm' to remove weights

>what's the capital of great britain
----------------------------------------------------------------------------------------------------

The capital of Great Britain is **London**.

It’s important to note that Great Britain is a collection of countries – England, Scotland, and Wales – and London is the capital of England.
====================================================================================================
n removed weights: 0  ppl: {'codeparrot/codeparrot-clean-valid': 17.046373787079762, 'karpathy/tiny_shakespeare': 97.63636341468617}
====================================================================================================
Enter a message or type 'rm' to remove weights

>rm
----------------------------------------------------------------------------------------------------

2026-11-03 16:46:52,294 INFO grad_helpers apply_sparse_removals removing [WeightInfo(parameter_info=ParameterInfo(parameter_name='model.layers.3.post_attention_layernorm.weight', module_name='model.layers.3.post_attention_layernorm', shape=(1152,), physical_role=<PhysicalRole.NORM: 'norm'>, attributes=TransformerParameterAttributes(in_transformer_block=True, block_index=3, is_router=False, is_expert=False, kind='transformer')), index=(1038,), score=498.0, gradient=-6.1875, weight_before=80.5)]
2026-11-03 16:46:52,299 INFO grad_helpers apply_sparse_removals removing weight [(1038,)] from parameter model.layers.3.post_attention_layernorm.weight
====================================================================================================
n removed weights: 1  ppl: {'codeparrot/codeparrot-clean-valid': 25.814529698053498, 'karpathy/tiny_shakespeare': 120.15108589868238}
====================================================================================================
Enter a message or type 'rm' to remove weights

>what's the capital of great britain
----------------------------------------------------------------------------------------------------

Great Britain doesn’t have a capital city! It’s a country comprised of four countries: England, Scotland, Wales, and Northern Ireland.

However, if you're asking about the *largest* city within the UK, that would be **London**.

It’s worth noting that there’s a lot of debate about which city is the "capital" – London is the most populous and economically significant, while Westminster is often considered the political center.
====================================================================================================
n removed weights: 1  ppl: {'codeparrot/codeparrot-clean-valid': 25.814529698053498, 'karpathy/tiny_shakespeare': 120.15108589868238}
====================================================================================================
Enter a message or type 'rm' to remove weights

>rm
----------------------------------------------------------------------------------------------------

2026-11-03 16:47:15,130 INFO grad_helpers apply_sparse_removals removing [WeightInfo(parameter_info=ParameterInfo(parameter_name='model.layers.0.post_attention_layernorm.weight', module_name='model.layers.0.post_attention_layernorm', shape=(1152,), physical_role=<PhysicalRole.NORM: 'norm'>, attributes=TransformerParameterAttributes(in_transformer_block=True, block_index=0, is_router=False, is_expert=False, kind='transformer')), index=(768,), score=2160.0, gradient=-82.0, weight_before=26.375)]
2026-11-03 16:47:15,134 INFO grad_helpers apply_sparse_removals removing weight [(768,)] from parameter model.layers.0.post_attention_layernorm.weight
====================================================================================================
n removed weights: 2  ppl: {'codeparrot/codeparrot-clean-valid': 1480.299927584545, 'karpathy/tiny_shakespeare': 3511.32943092663}
====================================================================================================
Enter a message or type 'rm' to remove weights

>what's the capital of great britain
----------------------------------------------------------------------------------------------------

I'm feeling, but I'll do it again.
I'm feeling, but the kitchen my.
I'll be, but the kitchen won't win.
I've been a little bit.
I've been a little bit.
I'm feeling, been feeling, but I'm not sure.
I'm not sure I'm not sure I'm not sure.

I'm feeling, but I'm not sure I'm not sure I'm not sure.

I've been feeling, but I'm not sure I'm not sure I'm not sure.

I've been feeling, but I'm not sure I'm not sure I'm not sure.

I've been feeling, but I'm not sure I'm not sure I'm not sure.

I've been feeling, but I'm not sure I'm not sure I'm not sure.

I've been feeling, but I'm not sure I'm not sure I'm not sure.

I've been feeling, but I'm not sure I'm not sure I'm not sure.

```
</details>


#### Stable Diffusion

These Stable Diffusion examples are additional repository demos and are not experiments reported in the paper.

All layers, removing one weight at a time. It should break the model after ~30 iterations.

```shell
 uv run -m fragile_weights.grad_based.run_simple_fragile_weights     --mode stable-diffusion     --model sd-legacy/stable-diffusion-v1-5     --dataset reach-vb/pokemon-blip-captions   --dataset-split train     --image-column image     --caption-column text     --streaming  --calib-samples 8     --act-samples 0     --eval-samples 16     --iterations 50  --sparse-k-per-iter 1
 ```

The same command with `--sparse-k-per-iter 10` gives noisier results.

Removing from all layers except norms (gives huge artifacts):

```shell
 uv run -m fragile_weights.grad_based.run_simple_fragile_weights     --mode stable-diffusion     --model sd-legacy/stable-diffusion-v1-5     --dataset reach-vb/pokemon-blip-captions   --dataset-split train     --image-column image     --caption-column text     --streaming  --calib-samples 8     --act-samples 0     --eval-samples 16     --iterations 100  --sparse-k-per-iter 10 --filter all_norms --filter-inverse
 ```

Repeating removal history on a prompt:

```shell
uv run -m fragile_weights.grad_based.text_to_image.replay_images --launch-result-file <launch_file>  --prompt "4K studio photograph of a dumbbell with black plates"
```

The results of replaying the “one weight at a time from all layers” experiment (the first command in this section) are below. The same prompt and image seed are used for every frame. Left shows targeted removal, right is random control.

"4K studio photograph of a dumbbell with black plates"

![Stable Diffusion dynamics, dumbbell](assets/stable_diffusion_target_vs_random_dumbbell.webp)


"black cat on a white bench in a park"

![Stable Diffusion dynamics, cat](assets/stable_diffusion_target_vs_random_cat.webp)



### Activation-based

These are quick demos and do not exactly reproduce the paper's activation-based protocol, which uses eight fixed CodeParrot calibration samples.

Removing whole rows (similar to the "Massive Weights") only from MLP_DOWN layers.
One row is 8192 weights in this case. The network breaks on the fourth iteration (ppl > 6000), after 32768 weights have been removed.

```shell
uv run -m fragile_weights.act_based.run_la_weights --model meta-llama/Llama-3.2-1B --accuracy-tasks --layer-type MLP_DOWN --wgt-fn massive --act-topk 1
```

"Zeroing" MLP_DOWN activations, i.e., removing the minimum number of weights needed to make the target activation 0. The network breaks on the fourth iteration (ppl > 6000), after 274 weights have been removed.

```shell
uv run -m fragile_weights.act_based.run_la_weights --model meta-llama/Llama-3.2-1B --accuracy-tasks --layer-type MLP_DOWN --wgt-fn zeroing --act-topk 1
```

Removing one weight at a time only from MLP_DOWN layers, selecting the weight by its influence on the top 10 largest activations (default; no additional arguments). The network breaks on the fourth iteration (ppl > 5000), after 4 weights have been removed.

```shell
uv run -m fragile_weights.act_based.run_la_weights --model meta-llama/Llama-3.2-1B --accuracy-tasks --layer-type MLP_DOWN --wgt-fn topk_influential --wgt-topk 1
```

Compare and contrast the results with the grad-based algorithm without layer restrictions which also chooses mostly MLP_DOWN layers even though it usually "prefers" norms. It breaks the network with 6 removed weights, ppl > 8000.

```shell
uv run -m fragile_weights.grad_based.run_simple_fragile_weights --model meta-llama/Llama-3.2-1B --iterations 100 --calib-max-length 255 --act-samples 10 --accuracy-tasks --score neg_grad_x_w --filter all
```

The same commands will produce similar results with `allenai/OLMo-1B-0724-hf`


## Misc

Printing result summary without activations stats:

```shell
# gradient-based
uv run -m scripts.print_grad_based_results some_result_file.json.zst

# activation-based
uv run -m scripts.print_act_based_results some_result_file.msgpack.lz4
```

Printing removals stats of a gradient-based result

```shell
uv run --extra notebook -m scripts.summarize_launch_result some_result_file.json.zst
```



## CPU-only mode

Use the following command to install the CPU version of PyTorch:

```shell
UV_TORCH_BACKEND=cpu uv pip install -e . --group dev --extra notebook
```

Then add `UV_NO_SYNC=1` before each command, e.g.:

```shell
# sparse removals tables reported in the paper, 1000 samples per task
UV_NO_SYNC=1 uv run --extra notebook -m scripts.print_reevaluated_sparse_tables

# corresponding tables on 25 samples per task
UV_NO_SYNC=1 uv run --extra notebook -m scripts.print_sparse_accuracy_tables

# dense removals (fixed fraction removals) reported in the paper
UV_NO_SYNC=1 uv run --extra notebook -m scripts.print_dense_mask_results_table
```
