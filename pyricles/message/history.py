# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)

from pyricles.message.entries import MessageEntry, NodeEntered, SystemPrompt
from pyricles.message.parts import PyriclesToolCallPart, PyriclesToolReturnPart
from pyricles.message.system_reminder import ReminderLifetime
from pyricles.message.task_boundary import make_task_boundary

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Sequence

    from pydantic_ai.messages import ModelMessage, ModelResponsePart

    from pyricles.message.entries import Entry


# Which tool calls of a node's responses a request shows, by tool name; `None` shows
# the responses whole, text sent along with a tool call included.
type ToolNameFilter = Callable[[str], bool] | None


class History:
    """An append-only log of everything that happened in one conversation, and the
    views of it a reader needs.

    Nothing stored is ever removed or mutated, except that a reply never delivered is
    replaced by a copy of itself flagged `archived`. A view never mutates a stored
    message: a message it changes is a `replace`d copy.
    """

    def __init__(self) -> None:
        self._entries: list[Entry] = []
        self._node_entered_markers: list[NodeEntered] = []
        self._system_prompt: str | None = None
        # Log index of the last reply not archived, the model's or automated. It ended
        # a turn, so a turn-scoped reminder before it has expired.
        self._last_reply_index: int | None = None

    @property
    def entries(self) -> Sequence[Entry]:
        return self._entries

    def get_delivered_entries(self) -> list[Entry]:
        return [
            entry
            for entry in self._entries
            if not (isinstance(entry, MessageEntry) and entry.archived)
        ]

    def append(
        self,
        message: ModelMessage,
        *,
        automated: bool = False,
        reminder_lifetime: ReminderLifetime | None = None,
    ) -> int:
        """Append `message` and return its log index.

        A result must never be stored without its call, and no view repairs a call
        left without a result: the provider rejects every later request that shows it.
        """
        if not self._node_entered_markers:
            raise RuntimeError("A message was appended before any node was entered")
        _check_pyricles_parts(message)
        index = len(self._entries)
        self._entries.append(
            MessageEntry(
                message=message,
                automated=automated,
                reminder_lifetime=reminder_lifetime,
            )
        )
        if _is_reply(message):
            self._last_reply_index = index
        return index

    def add_user_prompt(self, text: str) -> int:
        return self.append(ModelRequest.user_text_prompt(text))

    def add_tool_results(
        self, results: Sequence[PyriclesToolReturnPart], *, automated: bool = False
    ) -> int:
        return self.append(ModelRequest(parts=results), automated=automated)

    def archive(self, index: int) -> None:
        """Record that the reply at log `index` was never delivered."""
        entry = self._entries[index] if 0 <= index < len(self._entries) else None
        if not isinstance(entry, MessageEntry) or not _is_reply(entry.message):
            raise ValueError(f"Log index {index} is not a reply")
        if entry.archived:
            raise ValueError(f"The reply at log index {index} is already archived")
        self._entries[index] = entry.model_copy(update={"archived": True})
        if index == self._last_reply_index:
            self._last_reply_index = next(
                (
                    reply_index
                    for (
                        reply_index,
                        _,
                        delivered_entry,
                    ) in self._iter_delivered_message_entries(reverse=True)
                    if _is_reply(delivered_entry.message)
                ),
                None,
            )

    def enter_node(self, node_schema_id: int) -> None:
        """Every message appended until the next node is entered belongs to this
        instance of the node schema."""
        marker = NodeEntered(node_schema_id=node_schema_id)
        self._entries.append(marker)
        self._node_entered_markers.append(marker)

    def set_system_prompt(self, text: str) -> None:
        self._entries.append(SystemPrompt(text=text))
        self._system_prompt = text

    @property
    def system_prompt(self) -> str | None:
        """The latest version: a node entered without a new prompt keeps the previous
        node's text."""
        return self._system_prompt

    def build_node_messages(
        self, get_tool_name_filter: Callable[[int], ToolNameFilter]
    ) -> list[ModelMessage]:
        """The main agent's request: the conversation minus the tool traffic the
        current node does not see.

        The current node instance keeps everything. Every other instance keeps what
        `get_tool_name_filter` says of its node schema (`ToolNameFilter`). A response
        reduced to its shown calls loses its text, and one left with none of its calls
        is dropped entirely, since its text alone would read as if it had been said.
        A system reminder is kept for its lifetime, in the node instance that made it
        only. Past the first node, a task boundary is placed where the current node
        instance was entered. The latest system prompt is set on the last request as
        `instructions`.

        The result may hold consecutive same-role messages, which providers accept.
        """
        hidden_tool_call_ids: set[int] = set()
        messages: list[ModelMessage] = []
        is_boundary_pending = self._current_node_instance_index > 0
        for index, node_instance_index, entry in self._iter_delivered_message_entries():
            if (
                is_boundary_pending
                and node_instance_index == self._current_node_instance_index
            ):
                messages.append(make_task_boundary())
                is_boundary_pending = False
            message = entry.message
            kept_message: ModelMessage | None
            if (lifetime := entry.reminder_lifetime) is not None:
                is_shown = (
                    node_instance_index == self._current_node_instance_index
                    and (
                        lifetime is ReminderLifetime.NODE_VISIT
                        or self._last_reply_index is None
                        or index > self._last_reply_index
                    )
                )
                kept_message = message if is_shown else None
            elif isinstance(message, ModelRequest):
                # Decided by the call's node, not the request's: the result of a tool
                # call that triggered a transition is appended after the next marker.
                kept_message = _drop_hidden_results(message, hidden_tool_call_ids)
            else:
                tool_name_filter = (
                    None
                    if node_instance_index == self._current_node_instance_index
                    else get_tool_name_filter(
                        self._node_entered_markers[node_instance_index].node_schema_id
                    )
                )
                kept_message = (
                    message
                    if tool_name_filter is None
                    else _reduce_to_shown_parts(
                        message, tool_name_filter, hidden_tool_call_ids
                    )
                )
            if kept_message is not None:
                messages.append(kept_message)
        if is_boundary_pending:
            messages.append(make_task_boundary())
        return _attach_instructions(messages, self._system_prompt)

    @property
    def _current_node_instance_index(self) -> int:
        return len(self._node_entered_markers) - 1

    def _iter_delivered_message_entries(
        self, *, reverse: bool = False
    ) -> Iterator[tuple[int, int, MessageEntry]]:
        """Each message not archived, with its log index and the index in
        `_node_entered_markers` of the node instance it belongs to."""
        indexes = range(len(self._entries))
        node_instance_index = self._current_node_instance_index if reverse else -1
        for index in reversed(indexes) if reverse else indexes:
            entry = self._entries[index]
            if isinstance(entry, NodeEntered):
                node_instance_index += -1 if reverse else 1
            elif isinstance(entry, MessageEntry) and not entry.archived:
                yield index, node_instance_index, entry


def _check_pyricles_parts(message: ModelMessage) -> None:
    for part in message.parts:
        if isinstance(part, ToolCallPart | ToolReturnPart) and not isinstance(
            part, PyriclesToolCallPart | PyriclesToolReturnPart
        ):
            raise TypeError(
                f"A tool call or result without a pyricles tool call id: {part!r}"
            )


def _is_reply(message: ModelMessage) -> bool:
    """Whether `message` is a response that ended a turn: text and no tool calls. A
    response that made tool calls said nothing, as its text was never delivered."""
    return (
        isinstance(message, ModelResponse)
        and not any(isinstance(part, ToolCallPart) for part in message.parts)
        and bool(message.text and message.text.strip())
    )


def _reduce_to_shown_parts(
    response: ModelResponse,
    is_tool_shown: Callable[[str], bool],
    hidden_tool_call_ids: set[int],
) -> ModelResponse | None:
    """The parts of `response` left to show, or `None` when nothing is left: a response
    with calls had all of them hidden, or one without calls has no text. Hidden calls
    are added to `hidden_tool_call_ids` so that their results are dropped too."""
    calls = [part for part in response.parts if isinstance(part, PyriclesToolCallPart)]
    newly_hidden_call_ids = {
        part.pyricles_tool_call_id
        for part in calls
        if not is_tool_shown(part.tool_name)
    }
    hidden_tool_call_ids.update(newly_hidden_call_ids)

    def is_shown(part: ModelResponsePart) -> bool:
        if isinstance(part, PyriclesToolCallPart):
            return part.pyricles_tool_call_id not in newly_hidden_call_ids
        if isinstance(part, TextPart):
            # Text sent along with a tool call never reached the user.
            return not calls
        # Thinking stays with the calls only: a provider may require the reasoning
        # signature next to a function call it is replayed with.
        return bool(calls)

    parts = [part for part in response.parts if is_shown(part)]
    if calls:
        if len(newly_hidden_call_ids) == len(calls):
            return None
    elif not any(part.content.strip() for part in parts if isinstance(part, TextPart)):
        return None
    if len(parts) == len(response.parts):
        return response
    return replace(response, parts=parts)


def _drop_hidden_results(
    request: ModelRequest, hidden_tool_call_ids: Collection[int]
) -> ModelRequest | None:
    parts = [
        part
        for part in request.parts
        if not (
            isinstance(part, PyriclesToolReturnPart)
            and part.pyricles_tool_call_id in hidden_tool_call_ids
        )
    ]
    if not parts:
        return None
    if len(parts) == len(request.parts):
        return request
    return replace(request, parts=parts)


def _attach_instructions(
    messages: list[ModelMessage], system_prompt: str | None
) -> list[ModelMessage]:
    if system_prompt is None:
        return messages
    for index in reversed(range(len(messages))):
        message = messages[index]
        if isinstance(message, ModelRequest):
            messages[index] = replace(message, instructions=system_prompt)
            break
    return messages
