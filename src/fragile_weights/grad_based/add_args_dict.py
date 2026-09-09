from fragile_weights.grad_based.image_classification.image_classification_args import (
    add_huggingface_image_classification_args,
    add_mnistmlp_args,
)
from fragile_weights.grad_based.llm.llm_args import add_llm_args
from fragile_weights.grad_based.text_to_image.stable_diffusion_args import (
    add_stable_diffusion_args,
)

ADD_ARGS_DICT = {
    "llm": add_llm_args,
    "mnistmlp": add_mnistmlp_args,
    "resnet": add_huggingface_image_classification_args,
    "stable-diffusion": add_stable_diffusion_args,
    "vit": add_huggingface_image_classification_args,
}
