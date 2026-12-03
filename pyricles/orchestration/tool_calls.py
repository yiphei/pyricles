# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pyricles.orchestration.write_counter import WriteCounter
from pyricles.util.undefined import UNDEFINED, Undefinable, is_defined

if TYPE_CHECKING:
    from collections.abc import Mapping


# A dataclass, not a model: building one validates nothing, so recording a failed call
# can never raise in place of the tool's own error.
@dataclass(frozen=True)
class ToolCallRecord:
    """One tool call: executed, or canned by an automation (`AutoToolCall`), whose
    output then stands as the tool's."""

    tool_name: str
    # As the model sent them (tools do not validate their arguments), except that
    # stringified objects are decoded (`JsonStringArgsToolset`).
    arguments: Mapping[str, object]
    # What the tool returned, or the canned output; `UNDEFINED` if the tool raised.
    output: Undefinable[object] = UNDEFINED

    @property
    def succeeded(self) -> bool:
        return is_defined(self.output)


@dataclass
class ToolCallLog:
    """The tool calls its owner ran, in order, and the latest of each tool.

    `write_counter` counts each tool's successful calls as its writes, and as its
    changes those whose arguments or output differ (`!=`) from the previous successful
    call's; the first successful call counts as a change.
    """

    # Only `record` fills `_calls` and the fields after it, all together, so comparing
    # `_calls` alone compares them all.
    _calls: list[ToolCallRecord] = field(
        init=False, default_factory=list[ToolCallRecord]
    )
    _latest_by_tool_name: dict[str, ToolCallRecord] = field(
        init=False, repr=False, compare=False, default_factory=dict[str, ToolCallRecord]
    )
    _latest_successful_by_tool_name: dict[str, ToolCallRecord] = field(
        init=False, repr=False, compare=False, default_factory=dict[str, ToolCallRecord]
    )
    write_counter: WriteCounter = field(
        init=False, repr=False, compare=False, default_factory=WriteCounter
    )

    def record(self, call: ToolCallRecord) -> None:
        tool_name = call.tool_name
        self._calls.append(call)
        self._latest_by_tool_name[tool_name] = call
        if not call.succeeded:
            return
        previous_successful_call = self._latest_successful_by_tool_name.get(tool_name)
        self._latest_successful_by_tool_name[tool_name] = call
        self.write_counter.record(
            tool_name,
            changed=previous_successful_call is None
            or (previous_successful_call.arguments, previous_successful_call.output)
            != (call.arguments, call.output),
        )

    @property
    def calls(self) -> tuple[ToolCallRecord, ...]:
        return tuple(self._calls)

    def get_latest_call(self, tool_name: str) -> ToolCallRecord | None:
        return self._latest_by_tool_name.get(tool_name)

    def get_latest_successful_call(self, tool_name: str) -> ToolCallRecord | None:
        return self._latest_successful_by_tool_name.get(tool_name)


# Receives each executed tool call as it ends.
type ToolCallRecorder = Callable[[ToolCallRecord], None]
