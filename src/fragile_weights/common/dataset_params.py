from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class DatasetParams:
    path: str
    split: str = "test"
    offset: int | None = None
    n_samples: int | None = None

    # used only when n_samples is provided without setting offset
    seed: int = 0


@dataclass(frozen=True, kw_only=True)
class LLMDatasetParams(DatasetParams):
    config: str | None = None
    column: str = "text"
    max_length: int = 512
