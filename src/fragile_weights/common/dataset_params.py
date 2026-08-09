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
    split: str | None = None
    config: str | None = None
    column: str = "text"
    max_length: int = 512
    # Code/data rows can be megabytes long. Tokenizers must generally scan the
    # full Python string before applying token truncation, so this cap prevents
    # a tiny sample count from appearing to hang on a pathological row.
    max_text_chars: int | None = None
    add_start_token: bool = True
