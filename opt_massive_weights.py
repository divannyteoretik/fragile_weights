import numpy as np
import torch
import torch.nn as nn
import json

from datasets import load_dataset

from transformers import AutoModelForCausalLM, AutoTokenizer

from massive_weights import (
    get_topk_activations,
    get_topk_maxinput_weights,
    get_topk_influential_weights,
    remove_weights_from_model,
)


# require access to the model
# checkpoint = "meta-llama/Llama-3.2-1B"
# checkpoint = "mistralai/Mistral-7B-v0.1"
# checkpoint = "google/gemma-7b"


# don't require access to the model
# checkpoint = "HuggingFaceTB/SmolLM2-135M"
# checkpoint = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
# checkpoint = "facebook/opt-125m"
# checkpoint = "facebook/opt-1.3b"
# checkpoint = "gpt2"
# checkpoint = "Qwen/Qwen3-1.7B"
checkpoint = "allenai/OLMo-1B-0724-hf"
# checkpoint = "allenai/OLMo-7B-0724-hf"
# checkpoint = "microsoft/Phi-3-mini-4k-instruct"

DEVICE = "cuda"

tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForCausalLM.from_pretrained(
    checkpoint, torch_dtype=torch.float16, device_map="auto"
)
model = torch.nn.DataParallel(model)
# model = model.to(DEVICE)

device = next(model.parameters()).device
print("working on ", device)
N_TOPK_WEIGHTS = 10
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

dataset = load_dataset("codeparrot/codeparrot-clean-valid")["train"]
print(dataset)

prompt = "Hello, how are you?"
inputs = tokenizer(prompt, return_tensors="pt", padding=True)
inputs = inputs  # .to(DEVICE)

# If model is wrapped in DataParallel, get the base model for generation
if isinstance(model, torch.nn.DataParallel):
    generating_model = model.module
else:
    generating_model = model

output = generating_model.generate(
    inputs.input_ids, attention_mask=inputs.attention_mask, max_new_tokens=50
)

print("output (before): ", tokenizer.decode(output[0], skip_special_tokens=True))
remove_weights_from_model(model, maxinput_weights)

output = generating_model.generate(
    inputs.input_ids, attention_mask=inputs.attention_mask, max_new_tokens=50
)
print("output (after): ", tokenizer.decode(output[0], skip_special_tokens=True))
