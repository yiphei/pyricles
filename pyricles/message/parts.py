# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""Tool call and result parts that carry a pyricles tool call id next to the
provider's.

Pyricles logic identifies a call, and pairs a result with it, by
`pyricles_tool_call_id`, never by `tool_call_id`, which the provider may reuse.
"""

from dataclasses import KW_ONLY, dataclass, field, fields
from itertools import count
from typing import TYPE_CHECKING, Final, Literal

from pydantic_ai.messages import ToolCallPart, ToolReturnContent, ToolReturnPart

if TYPE_CHECKING:
    from collections.abc import Callable

# Process-wide, so ids never repeat across concurrent conversations either.
_pyricles_tool_call_ids: Final = count()


@dataclass(repr=False)
class PyriclesToolCallPart(ToolCallPart):
    _: KW_ONLY
    pyricles_tool_call_id: int = field(
        default_factory=lambda: next(_pyricles_tool_call_ids)
    )


@dataclass(repr=False)
class PyriclesToolReturnPart(ToolReturnPart):
    _: KW_ONLY
    pyricles_tool_call_id: int


def make_pyricles_return(
    call: PyriclesToolCallPart,
    content: ToolReturnContent,
    *,
    outcome: Literal["success", "failed"] = "success",
    metadata: object = None,
) -> PyriclesToolReturnPart:
    """`metadata` is kept on the part and never sent to the model."""
    return PyriclesToolReturnPart(
        tool_name=call.tool_name,
        content=content,
        tool_call_id=call.tool_call_id,
        outcome=outcome,
        metadata=metadata,
        pyricles_tool_call_id=call.pyricles_tool_call_id,
    )


def _copy_as[T: ToolCallPart | ToolReturnPart](
    part: ToolCallPart | ToolReturnPart,
    part_class: Callable[..., T],
    **extra_fields: object,
) -> T:
    """Every init field is copied rather than each named, so a field a Pydantic AI
    upgrade adds is carried too."""
    return part_class(
        **{f.name: getattr(part, f.name) for f in fields(part) if f.init},
        **extra_fields,
    )


def to_pyricles_call(part: ToolCallPart) -> PyriclesToolCallPart:
    return _copy_as(part, PyriclesToolCallPart)


def to_pyricles_return(
    part: ToolReturnPart, call: PyriclesToolCallPart
) -> PyriclesToolReturnPart:
    return _copy_as(
        part, PyriclesToolReturnPart, pyricles_tool_call_id=call.pyricles_tool_call_id
    )
