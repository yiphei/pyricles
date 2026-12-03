# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

import tomllib
from typing import TYPE_CHECKING, Self

from pydantic import ConfigDict

from pyricles.util.pydantic import NonFrozenDefaultBaseModel

if TYPE_CHECKING:
    from pathlib import Path


class NonFrozenLaxDefaultBaseModel(NonFrozenDefaultBaseModel):
    """tau2's `BaseModelNoExtra`. Lax because the environment is loaded from TOML and
    mutated by tool calls whose arguments arrive as raw JSON."""

    model_config = ConfigDict(strict=False)


class DB(NonFrozenLaxDefaultBaseModel):
    @classmethod
    def load(cls, path: Path) -> Self:
        with path.open("rb") as f:
            return cls.model_validate(tomllib.load(f))
