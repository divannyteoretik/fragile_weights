"""ResNet image-classification adapter."""

from .image_classification_adapter import ImageClassificationModelAdapter


class ResNetModelAdapter(ImageClassificationModelAdapter):
    """Adapter for Hugging Face ResNet image classifiers."""

    expected_model_types = frozenset({"resnet"})
