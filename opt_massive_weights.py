import numpy as np
import torch
import torch.nn as nn
import json
from torch.utils.data import DataLoader
from datasets import load_dataset

from transformers import AutoModelForCausalLM, AutoTokenizer

from massive_weights import (
    get_topk_activations,
    get_topk_maxinput_weights,
    get_topk_influential_weights,
    get_topk_massive_weights,
    remove_weights_from_model,
    restore_weights_to_model,
)


def collate_fn_codeparrot(batch):
    texts = [item["content"] for item in batch]
    encodings = tokenizer(
        texts, return_tensors="pt", padding=True, truncation=True, max_length=512
    )
    # Labels = input_ids for causal LM
    encodings["labels"] = encodings["input_ids"].clone()
    return encodings


def compute_perplexity(model, dataset, collate_fn):
    dataloader = DataLoader(
        dataset,
        batch_size=2,  # Tune based on GPU memory
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=2,  # Increase if CPU has more cores
    )

    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for batch in dataloader:
            # batch = {k: v.to(model.device) for k, v in batch.items()}
            batch = {k: v for k, v in batch.items()}

            outputs = model(**batch)
            loss = outputs.loss

            # Approximate: batch loss is averaged per example, multiply by # tokens
            total_loss += loss.item() * batch["input_ids"].size(0)
            total_tokens += batch["input_ids"].size(0)

    avg_loss = total_loss / total_tokens
    perplexity = np.exp(avg_loss)

    return perplexity


# require access to the model
# checkpoint = "meta-llama/Llama-3.2-1B"
# checkpoint = "mistralai/Mistral-7B-v0.1"
# checkpoint = "google/gemma-7b"


# don't require access to the model
# checkpoint = "HuggingFaceTB/SmolLM2-135M"
# checkpoint = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
# checkpoint = "facebook/opt-125m"
# checkpoint = "facebook/opt-1.3b"
checkpoint = "gpt2"
# checkpoint = "Qwen/Qwen3-1.7B"
# checkpoint = "allenai/OLMo-1B-0724-hf"
# checkpoint = "allenai/OLMo-7B-0724-hf"
# checkpoint = "microsoft/Phi-3-mini-4k-instruct"

DEVICE = "cuda"

tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForCausalLM.from_pretrained(
    checkpoint,
    # torch_dtype=torch.float16,
    device_map="auto",
)
# Remove DataParallel since we're using device_map="auto"
# model = torch.nn.DataParallel(model)
model.eval()

# Disable gradient tracking completely (reduces memory usage and computation)
model.requires_grad_(False)

if (
    "gpt2" in checkpoint.lower() or "smol" in checkpoint.lower()
) and not tokenizer.pad_token:
    print("Setting GPT2 pad_token to eos_token")
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = model.config.eos_token_id


device = next(model.parameters()).device
print("working on ", device)
N_TOPK_WEIGHTS = 1500
# input_tokens = [*reversed(range(20))] + [tokenizer.bos_token_id]
bos_or_eos_or_0 = tokenizer.bos_token_id or tokenizer.eos_token_id or 0
# input_tokens = [bos_or_eos_or_0] + [*range(20)]
# input_tokens = tokenizer.encode("Hello, how are you?") + [bos_or_eos_or_0]
input_tokens = [bos_or_eos_or_0]
# input_tokens = [0]
input_tokens = torch.tensor([input_tokens])  # .to(DEVICE)
inputs = {"input_ids": input_tokens}
for t in inputs["input_ids"][0]:
    print(tokenizer.decode(t))
print()
activations_info = get_topk_activations(model, inputs, N_TOPK_WEIGHTS)
print("topk maxinput weights:")
maxinput_weights = get_topk_maxinput_weights(activations_info, N_TOPK_WEIGHTS)
print(maxinput_weights)
print("topk influential weights:")
influential_weights = get_topk_influential_weights(activations_info, N_TOPK_WEIGHTS)
print(influential_weights)
massive_weights = get_topk_massive_weights(activations_info, 1)

dataset = load_dataset("codeparrot/codeparrot-clean-valid")["train"]
eval_dataset = dataset.train_test_split(test_size=100, seed=42)["test"]


print(dataset)

# prompt = "Hello, how are you?"
# inputs = tokenizer(prompt, return_tensors="pt", padding=True)

# output = model.generate(inputs.input_ids,
#                         attention_mask=inputs.attention_mask,
#                         max_new_tokens=50
#                         )

# print("output (before): ", tokenizer.decode(output[0], skip_special_tokens=True))


perplexity_before = compute_perplexity(model, eval_dataset, collate_fn_codeparrot)
print(f"Perplexity before: {perplexity_before:.2f}")

remove_weights_from_model(model, maxinput_weights)

# output = model.generate(inputs.input_ids,
#                         attention_mask=inputs.attention_mask,
#                         max_new_tokens=50
#                         )
# print("output (after): ", tokenizer.decode(output[0], skip_special_tokens=True))
perplexity_after = compute_perplexity(model, eval_dataset, collate_fn_codeparrot)
print(f"Perplexity after removing maxinput weights: {perplexity_after:.2f}")

restore_weights_to_model(model, maxinput_weights)

remove_weights_from_model(model, influential_weights)
perplexity_after = compute_perplexity(model, eval_dataset, collate_fn_codeparrot)
print(f"Perplexity after removing influential weights: {perplexity_after:.2f}")

restore_weights_to_model(model, influential_weights)

remove_weights_from_model(model, massive_weights)
perplexity_after = compute_perplexity(model, eval_dataset, collate_fn_codeparrot)
print(f"Perplexity after removing massive weights: {perplexity_after:.2f}")

restore_weights_to_model(model, massive_weights)

perplexity_after = compute_perplexity(model, eval_dataset, collate_fn_codeparrot)
print(f"Perplexity after restoring weights: {perplexity_after:.2f}")
