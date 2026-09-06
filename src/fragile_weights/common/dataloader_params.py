from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, kw_only=True)
class DataloaderParams:
    path: str
    split: str = "test"
    offset: int | None = None
    n_samples: int | None = None

    # used only when n_samples is provided without setting offset
    seed: int = 0

    batch_size: int = 1

    streaming: bool = False
    streaming_cache_dir: Path = Path(".dataset_cache")


@dataclass(frozen=True, kw_only=True)
class ImageClassificationDataloaderParams(DataloaderParams):
    """Dataset coordinates for an image-classification batch loader."""

    name: str | None = None
    image_column: str = "image"
    label_column: str = "label"


@dataclass(frozen=True, kw_only=True)
class LLMDataloaderParams(DataloaderParams):
    name: str | None = None
    column: str = "text"
    max_length: int = 512
    is_single_document: bool = False
