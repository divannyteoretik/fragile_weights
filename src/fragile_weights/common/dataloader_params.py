from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Self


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
    streaming_cache_rounding: int = 1000

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        """Build from a complete serialized config, rejecting omitted fields."""
        field_names = {item.name for item in fields(cls)}
        missing = field_names - config.keys()
        if missing:
            raise ValueError(f"incomplete {cls.__name__}: missing {sorted(missing)}")
        values = {name: config[name] for name in field_names}
        values["streaming_cache_dir"] = Path(values["streaming_cache_dir"])
        return cls(**values)

    def __post_init__(self) -> None:
        if self.offset is not None and self.offset < 0:
            raise ValueError("offset cannot be negative")
        if self.n_samples is not None and self.n_samples < 0:
            raise ValueError("n_samples cannot be negative")
        if self.streaming_cache_rounding <= 0:
            raise ValueError("streaming_cache_rounding must be positive")


@dataclass(frozen=True, kw_only=True)
class ImageClassificationDataloaderParams(DataloaderParams):
    """Dataset coordinates for an image-classification batch loader."""

    name: str | None = None
    image_column: str = "image"
    label_column: str = "label"


@dataclass(frozen=True, kw_only=True)
class TextToImageDataloaderParams(DataloaderParams):
    """Dataset coordinates for image-caption diffusion batches."""

    name: str | None = None
    image_column: str = "image"
    caption_column: str = "text"


@dataclass(frozen=True, kw_only=True)
class LLMDataloaderParams(DataloaderParams):
    name: str | None = None
    column: str = "text"
    max_length: int = 512
    is_single_document: bool = False
