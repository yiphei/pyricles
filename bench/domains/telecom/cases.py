# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""The telecom `base` split: the 114 tasks of the fork's `tasks.json`, kept as the
fork ships it, with the scenario text fixed on load. `Case.name` is the tau2 task id.
"""

import re
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter
from pydantic_evals import Case

from bench.domains.telecom.case_spec import CaseSpec
from bench.domains.telecom.data_model import TelecomDB
from bench.domains.telecom.utils import TELECOM_DB_PATH, TELECOM_TASKS_PATH
from bench.types import (
    CaseInputs,
    EvaluationCriteria,
    InitialState,
    UserInstructions,
    UserScenario,
)
from pyricles.util.pydantic import DefaultBaseModel
from pyricles.util.types import JsonValue

if TYPE_CHECKING:
    from pathlib import Path

    from bench.types import TelecomCase

# The fields typed `None` are ones this harness does not support: a task that sets one
# fails to load rather than run without it. `description` and `ticket` reach neither
# the agent, the user simulator nor the grader.


class _InitialState(InitialState):
    initialization_data: None
    message_history: None


class _EvaluationCriteria(EvaluationCriteria):
    nl_assertions: None
    communicate_info: None


# Each fix of the fork's scenario text is anchored on the exact text it changes and
# raises when the anchor is missing, so a task set with different text fails to load
# rather than run half-fixed.

# The fork's MMS instructions name no check that marks the issue resolved, and the
# customer has no tool that sends an MMS, so it insists on sending one and ends the
# call out of scope.
_FRUSTRATION: Final = (
    "follow their guidance but express mild frustration after the first unsuccessful"
    " attempt."
)
_MMS_RESOLVED: Final = (
    " You will consider the issue resolved when the `can_send_mms` check on your phone"
    " reports that your messaging app can send MMS messages."
)
# The environment keeps the service customer at home (no `set_user_location`), but
# the fork's scenario does not say so, and a customer who is asked where they are makes
# something up.
_SERVICE_LOCATION: Final = " You are currently at home in the United States."
# The fork's grounding example names a tool the customer does not have.
_WRONG_STATUS_BAR_TOOL: Final = "`get_status_bar`"
_STATUS_BAR_TOOL: Final = "`check_status_bar`"
# The policy lets the agent look a customer up by full name and date of birth, but the
# fork's scenario gives no date: add the one from the customer's record.
_IDENTITY: Final = re.compile(
    r"^You are (?P<name>[^,.]+) with phone number (?P<phone>[\d-]+)\."
)
# Read only to look customers up; each case runs on its own copy of the database.
_DB: Final = TelecomDB.load(TELECOM_DB_PATH)


class ScenarioTextError(ValueError):
    """A task's scenario text is not the one a fix expects."""


def get_identity(name: str, phone_number: str) -> str:
    line = next((line for line in _DB.lines if line.phone_number == phone_number), None)
    if line is None:
        raise ValueError(f"No line has the phone number {phone_number}")
    customer = next(c for c in _DB.customers if line.line_id in c.line_ids)
    return (
        f"You are {name}, born on {customer.date_of_birth},"
        f" with phone number {phone_number}."
    )


def fix_scenario_text(task_id: str, instructions: UserInstructions) -> UserInstructions:
    issue = CaseSpec.from_task_id(task_id).issue
    task_instructions = instructions.task_instructions
    known_info = instructions.known_info
    if task_instructions.count(_WRONG_STATUS_BAR_TOOL) != 1:
        raise ScenarioTextError(f"{task_id}: expected one {_WRONG_STATUS_BAR_TOOL}")
    task_instructions = task_instructions.replace(
        _WRONG_STATUS_BAR_TOOL, _STATUS_BAR_TOOL
    )
    if known_info is None or (identity := _IDENTITY.match(known_info)) is None:
        raise ScenarioTextError(
            f"{task_id}: expected known info to open with the customer's name and"
            " phone number"
        )
    known_info = known_info.replace(
        identity[0], get_identity(identity["name"], identity["phone"]), 1
    )
    if issue == "mms_issue":
        if task_instructions.count(_FRUSTRATION) != 1:
            raise ScenarioTextError(f"{task_id}: expected one frustration sentence")
        task_instructions = task_instructions.replace(
            _FRUSTRATION, _FRUSTRATION + _MMS_RESOLVED
        )
    if issue == "service_issue":
        if not known_info.endswith("."):
            raise ScenarioTextError(
                f"{task_id}: expected known info ending in a period"
            )
        known_info += _SERVICE_LOCATION
    return instructions.model_copy(
        update={"task_instructions": task_instructions, "known_info": known_info}
    )


class Tau2Task(DefaultBaseModel):
    id: str
    description: JsonValue
    ticket: str
    user_scenario: UserScenario
    initial_state: _InitialState
    evaluation_criteria: _EvaluationCriteria

    def to_case(self) -> TelecomCase:
        criteria = self.evaluation_criteria
        scenario = self.user_scenario.model_copy(
            update={
                "instructions": fix_scenario_text(
                    self.id, self.user_scenario.instructions
                )
            }
        )
        return Case(
            name=self.id,
            inputs=CaseInputs(
                user_scenario=scenario,
                initial_state=InitialState(
                    initialization_actions=self.initial_state.initialization_actions
                ),
                evaluation_criteria=EvaluationCriteria(
                    actions=criteria.actions,
                    env_assertions=criteria.env_assertions,
                    reward_basis=criteria.reward_basis,
                ),
            ),
        )


_TASKS: Final = TypeAdapter(list[Tau2Task])


def load_cases(path: Path = TELECOM_TASKS_PATH) -> list[TelecomCase]:
    return [task.to_case() for task in _TASKS.validate_json(path.read_bytes())]


CASES: Final = load_cases()
