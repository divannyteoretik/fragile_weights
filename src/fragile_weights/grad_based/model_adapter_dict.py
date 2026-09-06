from fragile_weights.grad_based.image_classification.mnistmlp_adapter import (
    MNISTMLPModelAdapter,
)
from fragile_weights.grad_based.image_classification.resnet_adapter import (
    ResNetModelAdapter,
)
from fragile_weights.grad_based.image_classification.vit_adapter import ViTModelAdapter
from fragile_weights.grad_based.llm.llm_adapter import LLMModelAdapter

MODEL_ADAPTER_DICT = {
    "llm": LLMModelAdapter,
    "mnistmlp": MNISTMLPModelAdapter,
    "resnet": ResNetModelAdapter,
    "vit": ViTModelAdapter,
}
