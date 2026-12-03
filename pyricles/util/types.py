# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Mapping, Sequence
from typing import TypeIs

type JsonValue = (
    bool | int | float | str | Sequence[JsonValue] | Mapping[str, JsonValue] | None
)
type JsonObject = Mapping[str, JsonValue]


def is_json_object(value: JsonValue) -> TypeIs[JsonObject]:
    """Sound only because the input is already a `JsonValue`, whose only Mapping form
    is a `JsonObject`; it does not validate arbitrary objects."""
    return isinstance(value, Mapping)


def parse_json_value(s: str | bytes | bytearray) -> JsonValue:
    # json.loads is typed as returning Any, but it only ever produces JSON values.
    parsed: JsonValue = json.loads(s)  # pyright: ignore[reportAny]
    return parsed


def parse_json_object(s: str | bytes | bytearray) -> JsonObject:
    parsed = parse_json_value(s)
    if not is_json_object(parsed):
        raise ValueError(f"JSON value must be an object, got {type(parsed).__name__}")
    return parsed
