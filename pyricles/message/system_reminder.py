# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""System reminders: instructions the conversation sends the model mid-conversation, in
band, which the customer never sees.

A reminder is a user-role message whose whole content is a closed `<system-reminder>`
block, which the node system prompt explains. User role because a request may not end
on an assistant message: Anthropic's newer models and Gemini refuse one outright, and
others take it as a prefill to continue.
"""

from enum import StrEnum
from typing import Final

from pydantic_ai.messages import ModelRequest, UserPromptPart


class ReminderLifetime(StrEnum):
    """How long a reminder stays in the model's requests."""

    # Until the turn's reply to the customer (the model's or an automated one), or the
    # end of the node instance that made it, whichever comes first.
    TURN = "turn"
    # Until the node instance that made it is left. Earlier visits of the same schema
    # show none, unlike their tool calls.
    NODE_VISIT = "node_visit"


SYSTEM_REMINDER_TAG: Final = "system-reminder"


def wrap_system_reminder(text: str) -> str:
    return f"<{SYSTEM_REMINDER_TAG}>\n{text}\n</{SYSTEM_REMINDER_TAG}>"


def make_system_reminder(text: str) -> ModelRequest:
    return ModelRequest(parts=[UserPromptPart(wrap_system_reminder(text))])
