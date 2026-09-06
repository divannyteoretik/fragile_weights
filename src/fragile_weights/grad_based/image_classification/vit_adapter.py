"""Vision-transformer image-classification adapter."""

from .image_classification_adapter import ImageClassificationModelAdapter


class ViTModelAdapter(ImageClassificationModelAdapter):
    """Adapter for Hugging Face ViT-family image classifiers."""

    expected_model_types = frozenset(
        {"beit", "deit", "dinov2", "swin", "swinv2", "vit"}
    )
