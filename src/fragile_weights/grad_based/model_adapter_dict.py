from fragile_weights.grad_based.image_classification.mnistmlp_adapter import (
    MNISTMLPModelAdapter,
)
from fragile_weights.grad_based.image_classification.resnet_adapter import (
    ResNetModelAdapter,
)
from fragile_weights.grad_based.image_classification.vit_adapter import ViTModelAdapter
from fragile_weights.grad_based.llm.llm_adapter import LLMModelAdapter
from fragile_weights.grad_based.text_to_image.stable_diffusion_adapter import (
    StableDiffusionModelAdapter,
)

MODEL_ADAPTER_DICT = {
    "llm": LLMModelAdapter,
    "mnistmlp": MNISTMLPModelAdapter,
    "resnet": ResNetModelAdapter,
    "stable-diffusion": StableDiffusionModelAdapter,
    "vit": ViTModelAdapter,
}
