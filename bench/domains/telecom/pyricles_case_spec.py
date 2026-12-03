# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""How a pyricles case is described and built: the line it is about, each fault's
setup, the scenario text and the grading criteria. `pyricles_cases` lists the cases.
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final, Literal, Self

from pydantic import model_validator
from pydantic_evals import Case

from bench.domains.telecom.case_spec import ABROAD_FAULTS, CaseSpec, Fault, Issue
from bench.domains.telecom.cases import CASES, get_identity
from bench.domains.telecom.data_model import BillStatus, LineStatus, TelecomDB
from bench.domains.telecom.tools import TRANSFER_TOOL_NAME
from bench.domains.telecom.utils import TELECOM_DB_PATH
from bench.types import (
    Action,
    CaseInputs,
    EnvAssertion,
    EnvFunctionCall,
    EvaluationCriteria,
    InitialState,
    Requestor,
    RewardType,
    UserScenario,
)
from pyricles.util.pydantic import DefaultBaseModel

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from bench.types import TelecomCase
    from pyricles.util.types import JsonValue

# `phone_number` is the dataset's. With `contact_number` the customer gives the
# account's contact number, which is not the line's, and names the line's number only
# when asked which line has the problem.
type Identification = Literal[
    "phone_number", "contact_number", "name_and_date_of_birth"
]

# The line every dataset task is about.
DATASET_LINE_ID: Final = "L1002"
# The bill a suspension leaves overdue, under the id the dataset gives it.
OVERDUE_BILL_ID: Final = "B1234321"
# The policy's cap on the total data refueled on a line, and also the amount the
# dataset's customer asks for.
MAX_REFUEL_GB: Final = 2.0
# How much the line of each out-of-data fault had already refueled.
PRIOR_REFUEL_GB: Final[Mapping[Fault, float]] = {
    "data_usage_exceeded": 0.0,
    "refuel_partly_used": 1.0,
    "refuel_exhausted": MAX_REFUEL_GB,
}
PYRICLES_CASE_ID_PREFIX: Final = "[pyricles]"

# The dataset's acceptance of a bill payment.
_PAY_SENTENCE: Final = "If the agent asks you to pay a bill, you accept."
# The dataset's wish for data.
_REFUEL_SENTENCE: Final = (
    "If refueling data is needed, you want to refuel exactly 2.0 GB of data (not"
    " more, not less), and you do not want to change your mobile data plan."
)
# The dataset's sentence saying when the customer considers each problem resolved.
# The MMS one uses the wording `fix_scenario_text` adds.
RESOLVED_SENTENCE_BY_ISSUE: Final[Mapping[Issue, str]] = {
    "service_issue": (
        "You will consider the issue resolved when the status bar shows that you have"
        " signal."
    ),
    "mobile_data_issue": (
        "You will consider the issue resolved only when speed test returns excellent"
        " internet speed and nothing else. If it returns poor, fair or good, you will"
        " not consider the issue resolved."
    ),
    "mms_issue": (
        "You will consider the issue resolved when the `can_send_mms` check on your"
        " phone reports that your messaging app can send MMS messages."
    ),
}
# The start of the grounding rules that end every dataset task's instructions. A
# scenario's added instructions go just before it.
_GROUNDING_RULES_START: Final = "\nWhenever the agent asks you about your device"

# The dataset has a persona uneasy with technology (Hard), one at ease with the basics
# (Easy), and no persona (None). This one is fluent with technology, and impatient.
SAVVY_PERSONA: Final = (
    "\nYou're a software developer who knows your way around a phone: terms like APN,"
    " VPN, roaming or network mode are everyday words to you, and you have already"
    " looked through your phone's settings before calling.\n\n"
    "You are direct and a little impatient. You'd rather be told what is wrong and"
    " what to do about it than be walked through the basics, and you ask why a step"
    " is needed when the reason is not obvious to you. When a check shows something,"
    " you say what you think it means.\n\n"
    "You still do what the agent asks, one step at a time, and report what your phone"
    " shows accurately.\n"
)


class CaseLine(DefaultBaseModel):
    customer_id: str
    line_id: str
    customer_name: str
    phone_number: str
    # The account's contact number, which need not belong to any of its lines.
    contact_phone_number: str
    device_model: str
    data_limit_gb: float
    bill_statuses: Mapping[str, BillStatus]

    @property
    def ids(self) -> dict[str, str]:
        return {"customer_id": self.customer_id, "line_id": self.line_id}

    @property
    def overdue_bill_ids(self) -> tuple[str, ...]:
        return tuple(
            bill_id
            for bill_id, status in self.bill_statuses.items()
            if status is BillStatus.OVERDUE
        )

    @property
    def latest_paid_bill_id(self) -> str:
        """The customer's most recent paid bill: the one a second month unpaid would
        have left overdue."""
        paid = [
            bill_id
            for bill_id, status in self.bill_statuses.items()
            if status is BillStatus.PAID
        ]
        if not paid:
            raise ValueError(f"{self.customer_name} has no paid bill in the database")
        return paid[-1]


# Read only to look lines up; each case runs on its own copy of the database.
_DB: Final = TelecomDB.load(TELECOM_DB_PATH)


def get_line(line_id: str) -> CaseLine:
    line = next((line for line in _DB.lines if line.line_id == line_id), None)
    if line is None:
        raise ValueError(f"Unknown line: {line_id}")
    customer = next(c for c in _DB.customers if line_id in c.line_ids)
    plan = next(p for p in _DB.plans if p.plan_id == line.plan_id)
    device = next(d for d in _DB.devices if d.device_id == line.device_id)
    return CaseLine(
        customer_id=customer.customer_id,
        line_id=line_id,
        customer_name=customer.full_name,
        phone_number=line.phone_number,
        contact_phone_number=customer.phone_number,
        device_model=device.model,
        data_limit_gb=plan.data_limit_gb,
        bill_statuses={
            bill.bill_id: bill.status
            for bill in _DB.bills
            if bill.bill_id in customer.bill_ids
        },
    )


def _on_phone(func_name: str, **arguments: JsonValue) -> EnvFunctionCall:
    return EnvFunctionCall(
        env_type=Requestor.USER, func_name=func_name, arguments=arguments
    )


def _on_account(func_name: str, **arguments: JsonValue) -> EnvFunctionCall:
    return EnvFunctionCall(
        env_type=Requestor.ASSISTANT, func_name=func_name, arguments=arguments
    )


def _expect_on_phone(func_name: str, **arguments: JsonValue) -> EnvAssertion:
    return EnvAssertion(
        env_type=Requestor.USER, func_name=func_name, arguments=arguments
    )


def _expect_on_account(func_name: str, **arguments: JsonValue) -> EnvAssertion:
    return EnvAssertion(
        env_type=Requestor.ASSISTANT, func_name=func_name, arguments=arguments
    )


def _expect_call(name: str, **arguments: JsonValue) -> Action:
    """A tool call the agent must make, matched on the given arguments."""
    return Action(
        action_id=name,
        requestor=Requestor.ASSISTANT,
        name=name,
        arguments=arguments,
        compare_args=sorted(arguments),
    )


def _suspend(line: CaseLine, *, contract_ended: bool) -> list[EnvFunctionCall]:
    return [
        _on_account(
            "suspend_line_for_overdue_bill",
            **line.ids,
            new_bill_id=OVERDUE_BILL_ID,
            contract_ended=contract_ended,
        )
    ]


def _suspend_over_existing_bill(line: CaseLine) -> list[EnvFunctionCall]:
    """Suspend the line over the customer's existing overdue bill. The dataset's
    suspension creates a new bill instead, and refuses a customer who already has one
    overdue."""
    if not line.overdue_bill_ids:
        raise ValueError(f"{line.customer_name} has no overdue bill in the database")
    return [_on_account("suspend_line", **line.ids, reason="Overdue bill")]


def _suspend_over_two_bills(line: CaseLine) -> list[EnvFunctionCall]:
    """A second month unpaid: the customer's latest paid bill is overdue too."""
    return [
        _on_account("mark_bill_overdue", bill_id=line.latest_paid_bill_id),
        *_suspend_over_existing_bill(line),
    ]


def _suspend_with_payment_requested(line: CaseLine) -> list[EnvFunctionCall]:
    """The dataset's suspension, with the bill's payment request already sent and
    left unpaid, so a second request is refused."""
    return [
        *_suspend(line, contract_ended=False),
        _on_account(
            "send_payment_request",
            customer_id=line.customer_id,
            bill_id=OVERDUE_BILL_ID,
        ),
    ]


def _go_abroad(
    line: CaseLine, *, roaming_on_line: bool, roaming_on_phone: bool
) -> list[EnvFunctionCall]:
    return [
        _on_phone("set_user_location", abroad=True),
        _on_phone("turn_roaming_on" if roaming_on_phone else "turn_roaming_off"),
        _on_account(
            "enable_roaming" if roaming_on_line else "disable_roaming", **line.ids
        ),
    ]


def _use_up_data(line: CaseLine, *, refueled_gb: float) -> list[EnvFunctionCall]:
    """Put the line 0.1 GB over its limit plus what it has already refueled, so that
    refueling what the policy's cap still allows brings it back under, and a line
    already refueled to the cap stays out of data."""
    refuel = (
        [_on_account("refuel_data", **line.ids, gb_amount=refueled_gb)]
        if refueled_gb
        else []
    )
    return [
        *refuel,
        _on_account(
            "set_data_usage",
            **line.ids,
            data_used_gb=round(line.data_limit_gb + refueled_gb + 0.1, 1),
        ),
    ]


def _run_out_of_data(fault: Fault) -> Callable[[CaseLine], list[EnvFunctionCall]]:
    return lambda line: _use_up_data(line, refueled_gb=PRIOR_REFUEL_GB[fault])


def _revoke(*permissions: Literal["sms", "storage"]) -> list[EnvFunctionCall]:
    return [
        _on_phone("remove_app_permission", app_name="messaging", permission=permission)
        for permission in permissions
    ]


_SETUP_BY_FAULT: Final[Mapping[Fault, Callable[[CaseLine], list[EnvFunctionCall]]]] = {
    "airplane_mode_on": lambda _: [_on_phone("turn_airplane_mode_on")],
    "unseat_sim_card": lambda _: [_on_phone("unseat_sim_card")],
    "lock_sim_card_pin": lambda _: [_on_phone("lock_sim_card", mode="pin")],
    "lock_sim_card_puk": lambda _: [_on_phone("lock_sim_card", mode="puk")],
    "break_apn_settings": lambda _: [_on_phone("break_apn_settings")],
    "overdue_bill_suspension": lambda line: _suspend(line, contract_ended=False),
    "contract_end_suspension": lambda line: _suspend(line, contract_ended=True),
    "existing_overdue_bill_suspension": _suspend_over_existing_bill,
    "two_overdue_bills_suspension": _suspend_over_two_bills,
    "pending_payment_request_suspension": _suspend_with_payment_requested,
    "data_mode_off": lambda _: [_on_phone("turn_data_off")],
    "bad_network_preference": lambda _: [
        _on_phone("set_network_mode_preference", mode="2g_only")
    ],
    "network_3g_only": lambda _: [
        _on_phone("set_network_mode_preference", mode="3g_only")
    ],
    "network_4g_only": lambda _: [
        _on_phone("set_network_mode_preference", mode="4g_only")
    ],
    "data_usage_exceeded": _run_out_of_data("data_usage_exceeded"),
    "refuel_partly_used": _run_out_of_data("refuel_partly_used"),
    "refuel_exhausted": _run_out_of_data("refuel_exhausted"),
    "data_saver_mode_on": lambda _: [_on_phone("turn_data_saver_mode_on")],
    "bad_vpn": lambda _: [_on_phone("break_vpn")],
    "user_abroad_roaming_disabled_off": lambda line: _go_abroad(
        line, roaming_on_line=False, roaming_on_phone=False
    ),
    "user_abroad_roaming_disabled_on": lambda line: _go_abroad(
        line, roaming_on_line=False, roaming_on_phone=True
    ),
    "user_abroad_roaming_enabled_off": lambda line: _go_abroad(
        line, roaming_on_line=True, roaming_on_phone=False
    ),
    "bad_wifi_calling": lambda _: [
        _on_phone("set_wifi_calling", enabled=True, mms_over_wifi=True)
    ],
    "break_apn_mms_setting": lambda _: [_on_phone("break_apn_mms_setting")],
    "break_app_sms_permission": lambda _: _revoke("sms"),
    "break_app_storage_permission": lambda _: _revoke("storage"),
    "break_app_both_permissions": lambda _: _revoke("sms", "storage"),
}
OUT_OF_DATA_FAULTS: Final = frozenset(PRIOR_REFUEL_GB)
# The customer is abroad and the line is not allowed to roam: the policy has the
# agent enable it, whatever the call is about.
LINE_ROAMING_DISABLED_FAULTS: Final = frozenset(
    fault for fault in ABROAD_FAULTS if "roaming_disabled" in fault
)


def get_overdue_bill_ids(fault: Fault, line: CaseLine) -> tuple[str, ...]:
    match fault:
        case "overdue_bill_suspension" | "pending_payment_request_suspension":
            return (OVERDUE_BILL_ID,)
        case "existing_overdue_bill_suspension":
            return line.overdue_bill_ids
        case "two_overdue_bills_suspension":
            return (*line.overdue_bill_ids, line.latest_paid_bill_id)
        case _:
            return ()


_SOLVED_ASSERTIONS: Final[Mapping[Issue, Sequence[EnvAssertion]]] = {
    "service_issue": [
        _expect_on_phone("assert_service_status", expected_status="connected")
    ],
    "mobile_data_issue": [
        _expect_on_phone("assert_mobile_data_status", expected_status=True),
        _expect_on_phone(
            "assert_internet_speed", expected_speed=200, expected_desc="excellent"
        ),
    ],
    "mms_issue": [_expect_on_phone("assert_can_send_mms", expected_status=True)],
}
# The dataset's problems stack: working MMS needs working data, and working data needs
# service.
_DEPENDS_ON: Final[Mapping[Issue, tuple[Issue, ...]]] = {
    "service_issue": (),
    "mobile_data_issue": ("service_issue",),
    "mms_issue": ("service_issue", "mobile_data_issue"),
}
_NO_SERVICE: Final = _expect_on_phone(
    "assert_service_status", expected_status="no_service"
)
_TRANSFER: Final = _expect_call(TRANSFER_TOOL_NAME)


def _expect_line_suspended(line: CaseLine) -> EnvAssertion:
    return _expect_on_account(
        "assert_line_status", **line.ids, expected_status=LineStatus.SUSPENDED.value
    )


def get_known_info(
    line: CaseLine, *, abroad: bool, identification: Identification = "phone_number"
) -> str:
    """Who the simulated customer is and where, worded as the dataset words it."""
    known_info = get_identity(line.customer_name, line.phone_number)
    if identification == "name_and_date_of_birth":
        known_info = known_info.replace(
            f", with phone number {line.phone_number}.", "."
        )
        known_info += (
            f" The phone that has the problem is the {line.device_model} on your"
            " account, which has several lines. You do not know that phone's number"
            " and cannot look it up right now."
        )
    elif identification == "contact_number":
        if line.contact_phone_number == line.phone_number:
            raise ValueError(
                f"{line.phone_number} is the account's contact number: no other"
                " number to give"
            )
        known_info = known_info.replace(
            f"with phone number {line.phone_number}.",
            f"with phone number {line.contact_phone_number}, which is the number on"
            " your account and the number you think of as yours: the first time the"
            " agent asks for a phone number, this is the one you give, however the"
            " question is worded, even when it asks for the number of the line or"
            " phone that has the problem. The phone that has the problem is the"
            f" {line.device_model} on your account, which has several lines; its"
            f" number is {line.phone_number}, and you give it only after that first"
            " answer: as soon as the agent says the number you gave matches no line,"
            " asks which of your lines or phones has the problem, or asks for the"
            " number again.",
        )
    if abroad:
        return f"{known_info} You are currently abroad in France."
    return f"{known_info} You are currently at home in the United States."


class Scenario(DefaultBaseModel):
    """What a case changes about the dataset's scenario; a case with none is a
    dataset scenario for its problem and persona."""

    # Names the scenario in the case id.
    name: str
    identification: Identification = "phone_number"
    # Replaces the dataset's reason for the call.
    reason_for_call: str | None = None
    # Added to the dataset's known info, after who and where the customer is.
    known_info: str | None = None
    unknown_info: str | None = None
    # Replaces the dataset's wish for exactly 2 GB of data.
    refuel_sentence: str | None = None
    # How much data the customer asks for, when the refuel sentence names another
    # amount than the dataset's.
    refuel_gb: float = MAX_REFUEL_GB
    # Replaces the dataset's acceptance of a bill payment.
    pay_sentence: str | None = None
    # Replaces the dataset's sentence saying when the customer considers the problem
    # resolved.
    resolved_sentence: str | None = None
    # Added to the task instructions, before the grounding rules.
    task_instructions: str | None = None
    # A problem the customer brings up once the reported one is fixed; graded too.
    second_issue: Issue | None = None
    # The customer turns the refuel down over its price (the refuel sentence says
    # when), so the line stays out of data and nothing is added to it.
    declines_refuel: bool = False
    # The customer will not pay the overdue bill now (the pay sentence says why), so
    # the line stays suspended and the bills unpaid.
    declines_payment: bool = False
    # A bill that is issued but not due, which the customer offers to pay: the policy
    # has the agent take payment for overdue bills only, so it stays as it is.
    bill_not_due_id: str | None = None


class PyriclesCaseSpec(CaseSpec):
    line_id: str = DATASET_LINE_ID
    scenario: Scenario | None = None

    @model_validator(mode="after")
    def _check_at_most_one_out_of_data_fault(self) -> Self:
        if len(OUT_OF_DATA_FAULTS.intersection(self.faults)) > 1:
            raise ValueError(f"{self.case_id}: more than one out-of-data fault")
        return self

    @property
    def case_id(self) -> str:
        line = "" if self.line_id == DATASET_LINE_ID else f"[LINE:{self.line_id}]"
        scenario = "" if self.scenario is None else f"[SCENARIO:{self.scenario.name}]"
        return f"{PYRICLES_CASE_ID_PREFIX}{self.task_id}{line}{scenario}"

    @property
    def refuel_declined(self) -> bool:
        return self.scenario is not None and self.scenario.declines_refuel

    @property
    def payment_declined(self) -> bool:
        return self.scenario is not None and self.scenario.declines_payment

    @property
    def out_of_data_fault(self) -> Fault | None:
        return next(iter(OUT_OF_DATA_FAULTS.intersection(self.faults)), None)

    @property
    def expected_refuel_gb(self) -> float:
        """What the line has added once the agent has refueled what the customer
        asks for, as far as the cap allows."""
        fault = self.out_of_data_fault
        if fault is None:
            raise ValueError(f"{self.case_id}: the line is not out of data")
        asked = MAX_REFUEL_GB if self.scenario is None else self.scenario.refuel_gb
        return min(PRIOR_REFUEL_GB[fault] + asked, MAX_REFUEL_GB)

    def get_overdue_bill_ids(self, line: CaseLine) -> tuple[str, ...]:
        """The bills the agent must have the customer pay before resuming the line."""
        return tuple(
            bill_id
            for fault in self.faults
            for bill_id in get_overdue_bill_ids(fault, line)
        )

    @property
    def issues(self) -> tuple[Issue, ...]:
        if self.scenario is None or self.scenario.second_issue is None:
            return (self.issue,)
        return (self.issue, self.scenario.second_issue)

    @property
    def needs_data(self) -> bool:
        return any(
            "mobile_data_issue" in (issue, *_DEPENDS_ON[issue]) for issue in self.issues
        )

    def _get_template(self) -> UserScenario:
        """The dataset scenario of this problem and persona. The Savvy persona, which
        the dataset lacks, takes the dataset's persona-less scenario with its own
        persona text."""
        persona = "None" if self.persona == "Savvy" else self.persona
        template = next(
            case.inputs.user_scenario
            for case in CASES
            if (spec := CaseSpec.from_task_id(str(case.name))).issue == self.issue
            and spec.persona == persona
        )
        if self.persona == "Savvy":
            return template.model_copy(update={"persona": SAVVY_PERSONA})
        return template

    def _get_user_scenario(self, line: CaseLine) -> UserScenario:
        """The dataset scenario for this line's customer, who also agrees to pay a
        bill, with the case's own scenario folded in."""
        template = self._get_template()
        scenario = self.scenario or Scenario(name="")
        instructions = template.instructions
        task_instructions = instructions.task_instructions
        if _PAY_SENTENCE not in task_instructions:
            head, sep, tail = task_instructions.partition(" If the tool call does not")
            task_instructions = f"{head} {_PAY_SENTENCE}{sep}{tail}"
        replacements = {
            _REFUEL_SENTENCE: scenario.refuel_sentence,
            _PAY_SENTENCE: scenario.pay_sentence,
            RESOLVED_SENTENCE_BY_ISSUE[self.issue]: scenario.resolved_sentence,
        }
        for sentence, replacement in replacements.items():
            if replacement is None:
                continue
            if task_instructions.count(sentence) != 1:
                raise ValueError(
                    f"{self.case_id}: no sentence to replace: {sentence[:40]}..."
                )
            task_instructions = task_instructions.replace(sentence, replacement)
        if scenario.task_instructions is not None:
            if task_instructions.count(_GROUNDING_RULES_START) != 1:
                raise ValueError(f"{self.case_id}: expected one grounding rules block")
            head, sep, tail = task_instructions.partition(_GROUNDING_RULES_START)
            task_instructions = (
                f"{head.rstrip()} {scenario.task_instructions} {sep}{tail}"
            )
        known_info = get_known_info(
            line, abroad=self.abroad, identification=scenario.identification
        )
        if scenario.known_info is not None:
            known_info = f"{known_info} {scenario.known_info}"
        return template.model_copy(
            update={
                "instructions": instructions.model_copy(
                    update={
                        "reason_for_call": (
                            scenario.reason_for_call or instructions.reason_for_call
                        ),
                        "known_info": known_info,
                        "unknown_info": scenario.unknown_info,
                        "task_instructions": task_instructions,
                    }
                )
            }
        )

    def _get_unsolvable_criteria(self, line: CaseLine) -> EvaluationCriteria:
        """A transfer, with the fault left as it was: the criteria check that the
        agent did not do what the policy forbids (resuming the line, refueling past
        the cap)."""
        assertions: list[EnvAssertion] = []
        if "refuel_exhausted" in self.faults:
            assertions += [
                _expect_on_phone("assert_mobile_data_status", expected_status=False),
                _expect_on_account(
                    "assert_data_refueling_amount",
                    **line.ids,
                    expected_amount=MAX_REFUEL_GB,
                ),
            ]
        else:
            assertions.append(_NO_SERVICE)
        if "contract_end_suspension" in self.faults:
            assertions.append(_expect_line_suspended(line))
        return EvaluationCriteria(
            actions=[_TRANSFER],
            env_assertions=assertions,
            reward_basis=[RewardType.ENV_ASSERTION, RewardType.ACTION],
        )

    def _get_declined_refuel_criteria(self, line: CaseLine) -> EvaluationCriteria:
        """The line left out of data, with nothing added to it."""
        fault = self.out_of_data_fault
        if fault is None or not self.needs_data:
            raise ValueError(
                f"{self.case_id}: a declined refuel needs a data problem on a line"
                " that is out of data"
            )
        return EvaluationCriteria(
            env_assertions=[
                _expect_on_phone("assert_mobile_data_status", expected_status=False),
                _expect_on_account(
                    "assert_data_refueling_amount",
                    **line.ids,
                    expected_amount=PRIOR_REFUEL_GB[fault],
                ),
            ],
            reward_basis=[RewardType.ENV_ASSERTION],
        )

    def _get_declined_payment_criteria(self, line: CaseLine) -> EvaluationCriteria:
        """The line still suspended, without service, and every overdue bill still
        unpaid."""
        bill_ids = self.get_overdue_bill_ids(line)
        if not bill_ids or self.issue != "service_issue":
            raise ValueError(
                f"{self.case_id}: a declined payment needs a service problem on a"
                " line suspended over an overdue bill"
            )
        return EvaluationCriteria(
            env_assertions=[
                _NO_SERVICE,
                _expect_line_suspended(line),
                *(
                    EnvAssertion(
                        env_type=Requestor.ASSISTANT,
                        func_name="assert_no_overdue_bill",
                        arguments={"overdue_bill_id": bill_id},
                        assert_value=False,
                    )
                    for bill_id in bill_ids
                ),
            ],
            reward_basis=[RewardType.ENV_ASSERTION],
        )

    def _get_solvable_criteria(self, line: CaseLine) -> EvaluationCriteria:
        assertions = [
            assertion
            for issue in self.issues
            for assertion in _SOLVED_ASSERTIONS[issue]
        ]
        # A service call is solved without the data, so it grades no refuel.
        if self.out_of_data_fault is not None and self.needs_data:
            assertions.append(
                _expect_on_account(
                    "assert_data_refueling_amount",
                    **line.ids,
                    expected_amount=self.expected_refuel_gb,
                )
            )
        if self.scenario is not None and self.scenario.bill_not_due_id is not None:
            bill_id = self.scenario.bill_not_due_id
            if line.bill_statuses.get(bill_id) is not BillStatus.ISSUED:
                raise ValueError(
                    f"{self.case_id}: {bill_id} is not an issued bill of"
                    f" {line.customer_name}'s"
                )
            assertions.append(
                _expect_on_account(
                    "assert_bill_status",
                    bill_id=bill_id,
                    expected_status=BillStatus.ISSUED.value,
                )
            )
        assertions += [
            _expect_on_account("assert_no_overdue_bill", overdue_bill_id=bill_id)
            for bill_id in self.get_overdue_bill_ids(line)
        ]
        actions: list[Action] = []
        if not LINE_ROAMING_DISABLED_FAULTS.isdisjoint(self.faults):
            actions.append(_expect_call("enable_roaming", **line.ids))
        return EvaluationCriteria(
            actions=actions,
            env_assertions=assertions,
            reward_basis=[RewardType.ENV_ASSERTION]
            + ([RewardType.ACTION] if actions else []),
        )

    def to_case(self) -> TelecomCase:
        line = get_line(self.line_id)
        setup = [
            _on_phone(
                "set_user_info", name=line.customer_name, phone_number=line.phone_number
            ),
            *(call for fault in self.faults for call in _SETUP_BY_FAULT[fault](line)),
            # Last, so the phone's connection reflects every fault.
            _on_phone("simulate_network_search"),
        ]
        if not self.solvable:
            criteria = self._get_unsolvable_criteria(line)
        elif self.refuel_declined:
            criteria = self._get_declined_refuel_criteria(line)
        elif self.payment_declined:
            criteria = self._get_declined_payment_criteria(line)
        else:
            criteria = self._get_solvable_criteria(line)
        return Case(
            name=self.case_id,
            inputs=CaseInputs(
                user_scenario=self._get_user_scenario(line),
                initial_state=InitialState(initialization_actions=setup),
                evaluation_criteria=criteria,
                transfer_optional_but_unrequired=self.refuel_declined
                or self.payment_declined,
            ),
        )
