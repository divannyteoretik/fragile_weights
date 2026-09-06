import argparse
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from fragile_weights.common.util import dataclass_from_config


@dataclass
class ExampleConfig:
    required: int
    optional: str = "default"
    values: list[int] = field(default_factory=list)
    derived: int = field(default=7, init=False)


def test_dataclass_from_namespace_ignores_extra_values() -> None:
    source = SimpleNamespace(required=3, optional="set", unrelated=True)

    result = dataclass_from_config(ExampleConfig, source)

    assert result == ExampleConfig(required=3, optional="set")


def test_dataclass_from_config_preserves_defaults_for_missing_values() -> None:
    result = dataclass_from_config(ExampleConfig, argparse.Namespace(required=3))

    assert result.optional == "default"
    assert result.values == []
    assert result.derived == 7


def test_dataclass_from_config_accepts_mappings() -> None:
    result = dataclass_from_config(ExampleConfig, {"required": 3, "extra": 4})

    assert result.required == 3


def test_dataclass_from_config_rejects_non_dataclass_types() -> None:
    with pytest.raises(TypeError, match="expected a dataclass type"):
        dataclass_from_config(dict, SimpleNamespace())
