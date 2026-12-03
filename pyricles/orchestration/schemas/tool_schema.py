# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""A tool as the model sees it: the definition, without what runs it.

What runs a tool is bound to a conversation's environment, so it is supplied at runtime
(`Conversation.executor_by_tool_name`), one callable per definition here.
"""

from collections.abc import Sequence
from typing import Literal

from pyricles.util.long_text import LimitedString
from pyricles.util.pydantic import DefaultBaseModel
from pyricles.util.types import JsonObject, is_json_object

type ToolDescriptionMaxChars = Literal[400]


class ToolSchema(DefaultBaseModel):
    name: str
    description: LimitedString[ToolDescriptionMaxChars]
    parameters: JsonObject

    # A `properties` that is not a mapping, or a `required` that is not a list of
    # names, is not valid JSON schema: the tool then declares, or requires, no argument.

    @property
    def declared_argument_names(self) -> list[str]:
        properties = self.parameters.get("properties", {})
        return list(properties) if is_json_object(properties) else []

    @property
    def required_argument_names(self) -> list[str]:
        raw_required = self.parameters.get("required", [])
        if not isinstance(raw_required, Sequence) or isinstance(raw_required, str):
            return []
        return [name for name in raw_required if isinstance(name, str)]
