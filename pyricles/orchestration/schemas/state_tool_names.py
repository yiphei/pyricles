# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""How a state tool is named: `update_state_<field>`, one per state field the model
sets. No other tool may take such a name (`RootGraphSchema` checks)."""

from typing import Final

_PREFIX: Final = "update_state_"


def get_state_tool_name(field_name: str) -> str:
    return _PREFIX + field_name


def is_state_tool_name(tool_name: str) -> bool:
    return tool_name.startswith(_PREFIX)


def get_state_field_name(tool_name: str) -> str:
    return tool_name.removeprefix(_PREFIX)
