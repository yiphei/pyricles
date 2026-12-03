# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""The agent under test: the telecom graph on the orchestration runtime."""

from functools import cache
from typing import TYPE_CHECKING

from bench.domains.telecom.data_model import TelecomDB, get_db
from bench.domains.telecom.toolsets import (
    RecordToolFailures,
    ToolDeps,
    build_canned_call_recorder,
    tool_executors_for,
    tool_schemas_for,
)
from bench.domains.telecom.utils import get_today
from bench.metrics import tally_responses, tally_tool_call_failures
from bench.types import Requestor, Turn
from data.telecom.graph import build_telecom_graph_schema
from data.telecom.model_guidelines import MODEL_GUIDELINES_BY_SLUG
from pyricles.message.entries import MessageEntry, SystemPrompt
from pyricles.orchestration import Conversation
from pyricles.util.pydantic import DefaultBaseModel

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pydantic_ai.messages import ModelMessage

    from bench.domains.telecom.environment import TelecomEnvironment
    from bench.types import ResponseTally, ToolCallFailureTally
    from pyricles.llm import LLMConfig, ModelFactory
    from pyricles.message.entries import Entry
    from pyricles.orchestration import RootGraphSchema
    from pyricles.util.types import JsonObject


class DatabaseRecords(DefaultBaseModel):
    """The line records of a database, for the graph's state checks.

    The graph is built once per run and shared by every trial, so it checks against
    the task-independent database, not a trial's live copy. That holds only while the
    checks read fields that neither a task's setup nor an agent tool ever changes: a
    line's phone number.
    """

    db: TelecomDB

    def find_line_record(self, line_id: str) -> JsonObject | None:
        for line in self.db.lines:
            if line.line_id == line_id:
                return line.model_dump(mode="json")
        return None


@cache
def telecom_graph_schema() -> RootGraphSchema:
    """Built once, so every trial of a run walks the same graph, ids included."""
    return build_telecom_graph_schema(
        records=DatabaseRecords(db=get_db()),
        tool_schemas=tool_schemas_for(Requestor.ASSISTANT),
        today=get_today(),
    )


class PyriclesAgent:
    def __init__(
        self,
        *,
        llm: LLMConfig,
        model_factory: ModelFactory,
        env: TelecomEnvironment,
    ) -> None:
        self.env = env
        self.conversation = Conversation[ToolDeps](
            schema=telecom_graph_schema(),
            llm=llm,
            model_guidelines_by_slug=MODEL_GUIDELINES_BY_SLUG,
            model_factory=model_factory,
            executor_by_tool_name=tool_executors_for(Requestor.ASSISTANT),
            canned_call_recorder=build_canned_call_recorder(Requestor.ASSISTANT),
            capability=RecordToolFailures(Requestor.ASSISTANT),
        )

    async def respond(self, text: str, *, max_requests: int) -> Turn:
        deps = ToolDeps(env=self.env)
        reply = await self.conversation.respond(
            text, deps=deps, max_requests=max_requests
        )
        return Turn(text=reply, tool_calls=deps.tool_calls)

    def get_tally(self) -> ResponseTally:
        """The conversation's automated responses included; a turn cut short still
        counts what it completed."""
        return tally_responses(self._get_delivered_messages())

    def get_tool_call_failures(self) -> ToolCallFailureTally:
        return tally_tool_call_failures(self._get_delivered_messages())

    def get_history(self) -> list[Entry]:
        """The conversation's whole log, including replies that were never delivered."""
        return list(self.conversation.history.entries)

    def _get_delivered_messages(self) -> Iterator[ModelMessage | SystemPrompt]:
        return (
            entry.message if isinstance(entry, MessageEntry) else entry
            for entry in self.conversation.history.get_delivered_entries()
            if isinstance(entry, MessageEntry | SystemPrompt)
        )
