import os
import torch
from transformers import AutoModel, AutoTokenizer, Gemma3ForCausalLM

from torchinfo import summary
import dotenv

dotenv.load_dotenv()


def get_model_summary(model_name):
    # Clear CUDA cache if available
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Load model and tokenizer
    # model = AutoModel.from_pretrained(model_name,
    #                                   torch_dtype=torch.float16,
    #                                   )

    if "gemma-3" in model_name:
        model = Gemma3ForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
        )
    else:
        model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            #   device_map="auto",
        )

    model = model.to("cpu")

    batch_size = 1
    seq_length = 10

    model_summary = summary(
        model,
        input_size=(batch_size, seq_length),  # Shape of input_ids
        dtypes=[torch.long],  # input_ids are always long (integer) tensors
        verbose=2,  # Increase for more details
        col_names=[
            "input_size",
            "output_size",
            "num_params",
            "kernel_size",
            "mult_adds",
        ],
        device="cpu",
    )

    return model_summary


if __name__ == "__main__":
    # model_name = sys.argv[1]
    model_name_arr = [
        "HuggingFaceTB/SmolLM2-135M",
        "HuggingFaceTB/SmolLM2-1.7B",
        "facebook/opt-125m",
        "facebook/opt-1.3b",
        "gpt2",
        "Qwen/Qwen3-1.7B",
        "allenai/OLMo-1B-0724-hf",
        "microsoft/Phi-3-mini-4k-instruct",
        # # require license
        "meta-llama/Llama-3.2-1B",
        "mistralai/Mistral-7B-v0.1",
        "google/gemma-7b",
        "google/gemma-3-1b-it",
        "google/gemma-3-1b-pt-qat-q4_0-gguf",
    ]
    # model_name = model_name_arr[0]
    # visualize_model(model_name)
    for model_name in model_name_arr:
        get_model_summary(model_name)
