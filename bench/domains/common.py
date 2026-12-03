# Copyright 2025 Sierra Research
# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0 AND MIT

"""Stand-ins for the parts of tau2's `environment` package the copied modules use,
under tau2's names so those modules need only their import lines changed.
"""

import json
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime
from enum import StrEnum
from typing import cast

from pydantic import BaseModel

from bench.domains.db import DB


class ToolType(StrEnum):
    """Evaluator replay re-executes only `WRITE` tools."""

    READ = "read"
    WRITE = "write"
    GENERIC = "generic"


_TOOL_TYPE_BY_FUNCTION: dict[object, ToolType] = {}


def is_tool[F: Callable[..., object]](tool_type: ToolType) -> Callable[[F], F]:
    def decorator(func: F) -> F:
        _TOOL_TYPE_BY_FUNCTION[func] = tool_type
        return func

    return decorator


class ToolKitBase[DBT: DB]:
    def __init__(self, db: DBT) -> None:
        self.db: DBT = db

    @classmethod
    def tool_type_by_name(cls) -> dict[str, ToolType]:
        """The name and kind of every tool defined directly on this class."""
        return {
            name: _TOOL_TYPE_BY_FUNCTION[attr]
            for name, attr in cast("Mapping[str, object]", vars(cls)).items()
            if attr in _TOOL_TYPE_BY_FUNCTION
        }

    def get_method_by_name(self, name: str) -> Callable[..., object]:
        """Any method by name, tool or helper: tasks call helpers by name."""
        attr: object = getattr(self, name)  # pyright: ignore[reportAny]
        if not callable(attr):
            raise TypeError(f"{name} is not a function")
        return attr

    def use_tool(self, tool_name: str, **kwargs: object) -> object:
        if tool_name not in self.tool_type_by_name():
            raise ValueError(f"Tool '{tool_name}' not found.")
        return self.get_method_by_name(tool_name)(**kwargs)


def _process(resp: object) -> object:  # noqa: PLR0911 -- one branch per type
    if isinstance(resp, BaseModel):
        return resp.model_dump()
    if resp is None or isinstance(resp, str):
        return resp
    if isinstance(resp, (int, float, bool)):
        return str(resp)
    if isinstance(resp, list):
        return [_process(item) for item in cast(Sequence[object], resp)]
    if isinstance(resp, tuple):
        return tuple(_process(item) for item in cast(Sequence[object], resp))
    if isinstance(resp, dict):
        return {k: _process(v) for k, v in cast(Mapping[object, object], resp).items()}
    if isinstance(resp, (datetime, date)):
        return resp.isoformat()
    raise ValueError(f"Unsupported type: {type(resp)}")


def to_json_str(resp: object) -> str:
    """tau2's `Environment.to_json_str`: a tool result as the string the model sees."""
    if isinstance(resp, str):
        return resp
    return json.dumps(_process(resp), default=str)
