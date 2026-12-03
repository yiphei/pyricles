# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""The task boundary: a message in the model's requests that marks where the current
node was entered.

The history's views add it to the requests; it is never stored, since the log already
records where each node was entered. Like a system reminder (see `system_reminder` for
why user role), it is a user-role message whose whole content is a closed tag block.
"""

from typing import Final

from pydantic_ai.messages import ModelRequest

TASK_BOUNDARY_TAG: Final = "task_boundary"

_TASK_BOUNDARY_TEXT: Final = (
    "The past tasks end here. They have fully dealt with every message before this"
    " one, the customer's last message included: nothing before it is waiting for an"
    " answer from you.\n"
    "<current_task> starts here. Only the messages after this one are part of it, so"
    " begin it from its start, as <instructions> describes."
)


def make_task_boundary() -> ModelRequest:
    return ModelRequest.user_text_prompt(
        f"<{TASK_BOUNDARY_TAG}>\n{_TASK_BOUNDARY_TEXT}\n</{TASK_BOUNDARY_TAG}>"
    )
