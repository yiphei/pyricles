# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

from pydantic_ai.messages import ModelMessage

from pyricles.message.system_reminder import ReminderLifetime
from pyricles.util.pydantic import DefaultBaseModel


class MessageEntry(DefaultBaseModel):
    message: ModelMessage
    # Made by an automation rather than by the model. Only the trace uses it; no view
    # reads it.
    automated: bool = False
    # Set only on a system reminder's entry: how long the views keep it.
    reminder_lifetime: ReminderLifetime | None = None
    # A reply never delivered because a later node's automated reply in the same turn
    # superseded it. The views leave it out.
    archived: bool = False


class NodeEntered(DefaultBaseModel):
    """Marks the start of a node instance; never sent to a model."""

    # Every visit to the same node schema has the same id.
    node_schema_id: int


class SystemPrompt(DefaultBaseModel):
    """A version of the node system prompt; readers use the latest."""

    text: str


type Entry = MessageEntry | NodeEntered | SystemPrompt
