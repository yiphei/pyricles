# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

import warnings

from pydantic import BaseModel, ConfigDict


def allow_schema_field_name() -> None:
    """Silence pydantic's warning for a field named `schema`, and only that field.

    pydantic supports the name (the field replaces the deprecated `BaseModel.schema()`)
    but warns at every class definition. pytest resets the warning filters between its
    phases, so pyproject's `filterwarnings` repeats this filter for the test runs.
    """
    warnings.filterwarnings(
        "ignore",
        message=r'Field name "schema" in ".*" shadows an attribute in parent',
        category=UserWarning,
    )


allow_schema_field_name()


class DefaultBaseModel(BaseModel):
    """Project-wide pydantic base model. Subclass this over the native BaseModel."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class NonFrozenDefaultBaseModel(DefaultBaseModel):
    model_config = ConfigDict(frozen=False)


class LaxDefaultBaseModel(DefaultBaseModel):
    """Frozen and closed like DefaultBaseModel, but coerces types.

    For records an LLM fills in from JSON it copied out of tool output, where strict
    mode would reject `"Active"` for a `StrEnum` field.
    """

    model_config = ConfigDict(strict=False)


class ArbitraryDefaultBaseModel(DefaultBaseModel):
    """DefaultBaseModel that accepts field types with no pydantic schema."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
