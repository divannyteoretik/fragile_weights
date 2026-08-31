from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class DataloaderParams:
    path: str
    split: str = "test"
    offset: int | None = None
    n_samples: int | None = None

    # used only when n_samples is provided without setting offset
    seed: int = 0

    batch_size: int = 1


@dataclass(frozen=True, kw_only=True)
class LLMDataloaderParams(DataloaderParams):
    config: str | None = None
    column: str = "text"
    max_length: int = 512
