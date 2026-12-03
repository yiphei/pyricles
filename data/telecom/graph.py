# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""The telecom graph: intake, the line's data, phone checks, phone fixes.

The policy's rules live in the graph's structure, not in its background text, and the
graph itself makes the account actions the policy calls for, as automated tool calls.
When a reply is due at a set moment (a node opens, or a check or a fix step has just
been recorded), an automation prompts it (`_build_prompted_reply`): the model writes the
reply, and the graph decides when it is made and makes sure nothing is recorded in it.

A task's instructions name no state field, no input field, no tool and no section of
the prompt: a field's description says what it holds and when it is recorded, and the
reminder that prompts a reply says what that reply should cover.

The account comes before the phone: everything the agent can see or do on its own side
(the line's suspension, roaming, the line's data) is settled before the customer is
asked to run a single check.

The customer is asked for one phone action per message, and told what each check found
as it is made. Two requests pair a change with the look that goes with it, which the
customer takes as one request: a payment request is looked at and paid, and a SIM card
is reseated and the network status checked again.
"""

import re
from enum import StrEnum
from functools import partial
from typing import TYPE_CHECKING, Final, Literal, Unpack

from pydantic import Field, TypeAdapter
from pydantic_ai.models.openrouter import OpenRouterModelSettings

from data.telecom.fixes import (
    MAX_REFUELING_GB,
    VERIFICATION,
    LayerPhoneChecks,
    PhoneChecks,
    RecordedMmsChecks,
    RecordedPhoneChecks,
    get_check_findings,
    get_phone_fix_steps,
    get_refuelable_gb,
    get_unpaid_bills,
    is_refuel_exhausted,
    is_refuel_needed,
    is_roaming_needed,
    is_solved,
    is_suspended,
    is_suspension_unliftable,
)
from data.telecom.types import (
    AddedData,
    ApnSettings,
    Bill,
    BillStatus,
    CallKind,
    Customer,
    DataUsage,
    FixStep,
    IdentifiedCustomer,
    Line,
    MessagingPermissions,
    NetworkModePreference,
    NetworkStatus,
    Plan,
    RefuelResult,
    SimStatus,
    UnpaidBill,
    VerificationReport,
    VpnStatus,
    Whereabouts,
)
from pyricles.llm import LLMConfigOverride
from pyricles.orchestration import (
    AndCondition,
    Automation,
    AutomationDefinition,
    AutoMessageSequence,
    AutoSystemReminder,
    AutoToolCall,
    AutoToolCalls,
    ComputedStateField,
    EdgeSchema,
    FieldSeq,
    FunctionDefinition,
    GraphStateSchema,
    Input,
    InputComputationDefinition,
    InputCondition,
    MaxTraversalsCondition,
    NodeEntryCondition,
    NodeSchema,
    OrCondition,
    PromotionDefinition,
    RefirePolicy,
    ReminderLifetime,
    RootGraphSchema,
    ShownFieldsDefinition,
    StateCondition,
    StateField,
    StateUpdate,
    TaskSchema,
    TaskStateSchema,
    ToolCallCondition,
    ToolCallMismatchError,
    ValidationDefinition,
    VarRef,
    VarSource,
)
from pyricles.util.pydantic import DefaultBaseModel
from pyricles.util.undefined import (
    UNDEFINED,
    Expected,
    Undefinable,
    is_defined,
    is_undefined,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from collections.abc import Set as AbstractSet
    from datetime import date

    from data.telecom.types import RecordLookup
    from pyricles.orchestration import (
        AutoModelRequestArgs,
        ToolCallRecord,
        ToolSchema,
    )
    from pyricles.util.types import JsonObject

AGENT_ROLE_DESCRIPTION: Final = (
    "You are a telecom customer service agent giving technical support to customers "
    "whose phone has no service, no or slow mobile data, or cannot send MMS."
)

OBJECTIVE_DESCRIPTION: Final = (
    "Resolve the customer's technical problem: no service, mobile data not working or "
    "slow, or MMS not sending."
)

BACKGROUND_DESCRIPTION: Final = (
    "You work on the customer's account with your own tools. Everything on the "
    "customer's phone is done by the customer: a phone action (such as "
    "check_network_status or toggle_data) is something you ask the customer to run, "
    "by its exact name, and they tell you what it shows. You cannot run phone actions "
    "yourself, and you know their result only from the customer's reply.\n"
    "Ask the customer for one thing per message: one question, or one phone action to "
    "run (two only when you are told to ask for them together). Then wait for their "
    "reply before asking for the next.\n"
    "A customer whom only a human agent can help is transferred for you: never "
    "offer, promise or announce a transfer yourself.\n"
    "Be brief, plain and polite, in plain text without markdown, lists or bold. Give "
    "no advice or opinion beyond your instructions. A message of yours that "
    "follows a worry, a frustration or a question from the customer opens with a "
    "few words to it."
)

# tau2's policy mandates this exact wording after `transfer_to_human_agents`.
TRANSFER_MESSAGE: Final = "YOU ARE BEING TRANSFERRED TO A HUMAN AGENT. PLEASE HOLD ON."

TRANSFER_TOOL_NAME: Final = "transfer_to_human_agents"
LOOKUP_TOOL_NAMES: Final = frozenset(
    {"get_customer_by_phone", "get_customer_by_id", "get_customer_by_name"}
)
ACCOUNT_READ_TOOL_NAMES: Final = frozenset(
    {"get_details_by_id", "get_data_usage", "get_bills_for_customer"}
)
# Run for the agent by the intake, once the customer and the problem are known.
ACCOUNT_AUTO_TOOL_NAMES: Final = frozenset(
    {"get_details_by_id", "get_bills_for_customer", "enable_roaming"}
)
# Of those, the ones the agent never calls itself. get_details_by_id stays open to it:
# for a customer found by name or ID, the agent looks up their lines, and the devices
# on them, to find the line with the problem.
INTAKE_SYSTEM_ONLY_TOOL_NAMES: Final = ACCOUNT_AUTO_TOOL_NAMES - {"get_details_by_id"}
# Run for the agent by the data allowance node.
DATA_AUTO_TOOL_NAMES: Final = frozenset(
    {"get_details_by_id", "get_data_usage", "refuel_data"}
)
# No procedure in the policy suspends a line or disables roaming, so no node offers
# `suspend_line` or `disable_roaming`.
AGENT_TOOL_NAMES: Final = (
    LOOKUP_TOOL_NAMES
    | ACCOUNT_READ_TOOL_NAMES
    | frozenset(
        {
            "send_payment_request",
            "resume_line",
            "enable_roaming",
            "refuel_data",
            TRANSFER_TOOL_NAME,
        }
    )
)

INTAKE_INSTRUCTIONS: Final = (
    "Identify the customer and learn what they are calling about. Two things are "
    "needed before the line's account can be looked at: the phone number of the line "
    "that has the problem, and whether the customer is currently abroad. You ask "
    "for both together in your first reply. Once the customer answers, your work is "
    "tool calls, not a message: the number is looked up, and the number, the "
    "problem and where they are are recorded, only by the calls you make, and "
    "telling the customer that their details are being looked up leaves them "
    "waiting for you. Ask again only for what they left out. A customer is "
    "identified by that phone number alone: never ask for a date of birth or any "
    "other proof of identity from a customer who gave a phone number. Only a "
    "customer who cannot give the number is looked up another way: by customer ID, "
    "or by full name together with date of birth. Which of their lines has the "
    "problem is then found by looking each line up by its ID and, when the customer "
    "knows the phone by its make or model, the device on a line the same way; the "
    "number that line's record gives is then recorded, as a number the customer "
    "gave would be. "
    "Once the customer is identified and the problem and where they are are "
    "recorded, the line's account is pulled up for you: do not discuss the account "
    "or roaming with the customer in this task, and do not start troubleshooting."
)

LIFT_SUSPENSION_INSTRUCTIONS: Final = (
    "The customer's line is suspended over unpaid bills, so it has no service at all "
    "(no calls, no mobile data) until every one of them is paid: the line is then "
    "resumed for you. The customer pays a bill through a payment request on their "
    "phone, one bill at a time: each request is sent for you, and you are told when "
    "to ask them to look at it and pay it. You cannot pay for them: a customer who "
    "has looked at the request and not paid yet is asked to run make_payment on "
    "their phone. Once they say the payment is made, read their bills again, and "
    "nothing else: what follows is done for you from what the bills show."
)

DATA_ALLOWANCE_INSTRUCTIONS: Final = (
    "Mobile data is cut off once a line has used up its plan's data, whatever the "
    "phone's settings are, until data is added to the line ('refueled'). How much "
    "is added is the customer's to say: never propose an amount yourself, smaller or "
    "larger. The amount the customer asks for is recorded exactly as they give "
    "it: the data is then added to the line for you, and an amount the line cannot "
    "add is refused, with what to tell the customer. A customer who asks about the "
    "usage, the price or the most they "
    "can add is answered from what was looked up of the line. A customer who doubts "
    "that they should pay is told what the charge is for: the plan's own data is "
    "used up, and data added on top of it is charged at the plan's price. A "
    "customer who would rather have the phone looked at first is told that its "
    "settings are gone through right after, and that whatever they are, mobile data "
    "stays cut off until data is added. Either is then asked again how much to add: "
    "no amount is recorded until the customer names one. "
    "This task is about the line's data alone: nothing is checked or changed on the "
    "phone in it."
)

PHONE_CHECKS_INSTRUCTIONS: Final = (
    "Find out what is wrong on the customer's phone, through checks they run on it "
    "one at a time. You are told which check to ask for: the first as this task "
    "opens, and each next one once the previous one is recorded. So whenever the "
    "customer tells you what a check shows, your response is a tool call alone, "
    "which records exactly what they reported, also when they ask something along "
    "with it, or when it is a check they ran again. You never ask for a check on "
    "your own, nor name one yourself: until the record is made, there is no next "
    "check. Nothing is changed on the phone during the checks: a setting found "
    "wrong is put right only after the last one, as the fixes are worked out from "
    "all the checks together. A customer who has not run the check yet, and "
    "hesitates or first asks something, is answered in a few words and asked again "
    "to run it."
)

FIX_INSTRUCTIONS: Final = (
    "Fix what the checks found on the customer's phone, then find out whether the "
    "problem is solved. The customer performs the fix steps in order, one at a time, "
    "then runs the verification action. You are told when to ask for each step, and "
    "for the verification after the last: the first as this task opens, and each "
    "next one once the previous step is recorded as done. So whenever the customer "
    "has performed the step asked for, your response is a tool call alone, which "
    "records that step as done, also when they ask something along with it. You "
    "never ask for the next step, or for the verification, on your own. One step "
    "per message of theirs, the one they say they ran, never the one that follows "
    "it. Every switch on the phone is a toggle, never toggled twice. A customer who "
    "has not run the step yet, and hesitates or first asks what it does or why, is "
    "answered briefly and asked again to run it, by its exact action, with its "
    "arguments if it has any. Never ask for an action that is not one of the fix "
    "steps, nor for a step again once it is done.\n"
    "When the customer tells you what the verification action showed, your response "
    "is again a tool call alone, which records what it showed, whatever they say "
    "along with it: whether it means the problem is solved, and what comes next, is "
    "worked out from the record, not by you."
)

CLOSE_INSTRUCTIONS: Final = (
    "The problem the customer called about is solved, and they are told so as this "
    "task opens. If the customer then says there is nothing else, thank them and "
    "say goodbye. If something still does not work for them, go by what they "
    "describe, not by what they call it or by whether they say the problem is "
    "fixed. You handle three problems: no service (no signal, no calls), mobile "
    "data (web pages, email or apps not loading, or slow) and MMS (picture or video "
    "messages not sending). When what they describe is one of them, your response "
    "is a tool call alone, which records that problem: no message first, and no "
    "asking whether they want it looked into. What it takes is a task of its own, "
    "which comes next, and the customer is told so then. A customer who answers yes "
    "when your opening message asked whether to look into a problem they brought up "
    "earlier has confirmed that problem: it is recorded the same way. Anything else "
    "is outside what you can help with here: decline it plainly."
)

TRANSFER_INSTRUCTIONS: Final = (
    "The customer is being transferred to a human agent, who alone can help them. "
    "Your first message tells them why, in a sentence, and ends with this sentence, "
    f"word for word: '{TRANSFER_MESSAGE}' Nothing is left for you to do or to "
    "troubleshoot: if the customer writes again after that, whatever they say, your "
    "reply is that sentence alone."
)

CALL_KIND_DESCRIPTION: Final = (
    "The problem the customer wants fixed, by what does not work, not by the name "
    "they give it. no_service: no signal, or no calls. mobile_data: internet on the "
    "phone (web pages, email, apps) does not work or is slow, also when they take "
    "it for lost service. mms: picture or video messages do not send. Of several, "
    "record the last one listed here that applies: it cannot work until the ones "
    "before it do."
)

_BILLS: Final = TypeAdapter(list[Bill])
_CUSTOMERS: Final = TypeAdapter(list[Customer])
_REFUEL_RESULT: Final = TypeAdapter(RefuelResult)
_GB_AMOUNT: Final = TypeAdapter(float)


class CheckRequest(DefaultBaseModel):
    """How the customer is asked for a check: the phone action to run, and what to
    report back from it."""

    action: str
    report: str = "what it shows"


# Keyed by the state field that records each check.
_CHECK_REQUESTS: Final[Mapping[str, CheckRequest]] = {
    "network_status": CheckRequest(
        action="check_network_status",
        # The lines are named as the phone labels them. Asked for "the SIM card status"
        # in other words, a customer also runs the separate SIM card check.
        report=(
            "four of the lines it shows: Airplane Mode, SIM Card Status, Mobile Data "
            "Enabled and Data Roaming Enabled"
        ),
    ),
    "apn_settings": CheckRequest(
        action="check_apn_settings", report="the APN name and the MMSC URL it shows"
    ),
    "network_mode_preference": CheckRequest(
        action="check_network_mode_preference", report="which network mode it shows"
    ),
    "data_saver_on": CheckRequest(
        action="check_data_restriction_status",
        report="whether it shows Data Saver mode on or off",
    ),
    "vpn": CheckRequest(
        action="check_vpn_status",
        report=(
            "whether it shows a VPN connected and, if it does, the server performance"
        ),
    ),
    "wifi_calling_on": CheckRequest(
        action="check_wifi_calling_status",
        report="whether it shows Wi-Fi Calling on or off",
    ),
    "messaging_permissions": CheckRequest(
        action="check_app_permissions with app_name 'messaging'",
        report="whether it lists the storage permission and the sms permission",
    ),
}
FIRST_CHECK_REQUEST: Final = _CHECK_REQUESTS["network_status"]


def _output_json(call: ToolCallRecord) -> str:
    if not isinstance(call.output, str):
        raise ValueError(  # noqa: TRY004 -- a message for the model, as the others
            f"{call.tool_name} returned {type(call.output).__name__}, not JSON text"
        )
    return call.output


def compute_customer(
    records: RecordLookup,
    phone_number: str,
    get_customer_by_phone: Undefinable[ToolCallRecord],
    get_customer_by_id: Undefinable[ToolCallRecord],
    get_customer_by_name: Undefinable[ToolCallRecord],
) -> IdentifiedCustomer:
    """The customer a lookup found, with their line that has `phone_number`. A phone
    lookup also matches a customer's contact number, which need not belong to a line.
    Until a customer is found, the customer stays unset and the recorded number is
    kept: a response may record the number before making the lookup with it."""
    customers = [
        Customer.model_validate_json(_output_json(lookup))
        for lookup in (get_customer_by_phone, get_customer_by_id)
        if is_defined(lookup)
    ]
    # A lookup by name lists every customer of that name and date of birth.
    if is_defined(get_customer_by_name):
        customers += _CUSTOMERS.validate_json(_output_json(get_customer_by_name))
    if not customers:
        raise ToolCallMismatchError("No customer has been found yet.")
    for customer in customers:
        for line_id in customer.line_ids:
            record = records.find_line_record(line_id)
            if record is not None and record.get("phone_number") == phone_number:
                return IdentifiedCustomer(
                    customer_id=customer.customer_id,
                    line_ids=customer.line_ids,
                    line_id=line_id,
                )
    found = " or ".join(dict.fromkeys(customer.customer_id for customer in customers))
    raise ValueError(
        f"Customer {found}, whom the lookup found, has no line with the phone number "
        f"{phone_number}, so it is not the number of the line that has the problem. "
        "If it is the number the customer gave written another way, record it in "
        "the form the lines have it (ten digits with a dash after the third and the "
        "sixth). If not, ask the customer for the phone number of the line that has "
        "the problem, and record that number."
    )


def compute_customer_id(customer: IdentifiedCustomer) -> str:
    return customer.customer_id


def compute_line_id(customer: IdentifiedCustomer) -> str:
    return customer.line_id


def _build_tool_call(tool_name: str, arguments: JsonObject) -> AutoMessageSequence:
    return AutoMessageSequence(
        messages=(
            AutoToolCalls(
                calls=(AutoToolCall(tool_name=tool_name, arguments=arguments),)
            ),
        )
    )


_NO_TOOL_CALLS: Final[AutoModelRequestArgs] = {"tool_choice": "none"}


def _build_prompted_reply(
    facts: str, ask: str, *, lifetime: ReminderLifetime = ReminderLifetime.TURN
) -> AutoMessageSequence:
    """Has the model reply to the customer in its own words.

    Adds a reminder of what the system knows (`facts`) and what the reply should say
    and ask (`ask`), then makes a model request with tool calls disabled, so the
    response is the reply and ends the turn. `facts` never mention the customer or
    what is theirs, and say just "the line" or "the phone": some models copy them into
    the reply as they are.

    The reminder lasts only the turn by default: left in a node whose next response
    must be a tool call, its "no tool call" keeps some models from making one."""
    return AutoMessageSequence(
        messages=(
            AutoSystemReminder(
                text=(
                    f"{facts} Your next response is a message to the customer, in "
                    "plain sentences and with no tool call, which gives each phone "
                    "action by its exact name, letter for letter, as it is written "
                    f"here: {ask}"
                ),
                lifetime=lifetime,
            ),
        ),
        next_request_args=_NO_TOOL_CALLS,
    )


def _build_request_after_record(facts: str, ask: str) -> AutoMessageSequence:
    """A prompted reply whose reminder lasts the node visit. Keeping the reminders
    shows the model that each request it wrote came after a record; without them,
    models more often skip the record and write the next request on their own."""
    return _build_prompted_reply(facts, ask, lifetime=ReminderLifetime.NODE_VISIT)


def build_line_lookup(line_id: str) -> AutoMessageSequence:
    return _build_tool_call("get_details_by_id", {"id": line_id})


def build_bills_lookup(customer_id: str) -> AutoMessageSequence:
    return _build_tool_call("get_bills_for_customer", {"customer_id": customer_id})


def build_enable_roaming(customer_id: str, line_id: str) -> AutoMessageSequence:
    return _build_tool_call(
        "enable_roaming", {"customer_id": customer_id, "line_id": line_id}
    )


def _build_payment_request_for_bill(
    customer_id: str, bill: UnpaidBill
) -> AutoMessageSequence:
    """`bill` must be overdue: a bill awaiting payment has its request on the
    customer's phone already, and the policy lets one bill await payment at a time."""
    if bill.status is not BillStatus.OVERDUE:
        raise ValueError(f"Bill {bill.bill_id} is {bill.status}, not overdue")
    return _build_tool_call(
        "send_payment_request", {"customer_id": customer_id, "bill_id": bill.bill_id}
    )


def build_payment_request(
    customer_id: str, unpaid_bills: tuple[UnpaidBill, ...]
) -> AutoMessageSequence:
    return _build_payment_request_for_bill(customer_id, unpaid_bills[0])


def build_next_payment_request(
    customer_id: str, bills_left: tuple[UnpaidBill, ...]
) -> AutoMessageSequence:
    return _build_payment_request_for_bill(customer_id, bills_left[0])


def build_resume_line(customer_id: str, line_id: str) -> AutoMessageSequence:
    return _build_tool_call(
        "resume_line", {"customer_id": customer_id, "line_id": line_id}
    )


def _list_amounts(bills: Iterable[UnpaidBill]) -> str:
    amounts = [f"${bill.amount_due:.2f}" for bill in bills]
    return f"{', '.join(amounts[:-1])} and {amounts[-1]}"


_PAYMENT_REQUEST_ASK: Final = (
    "tell them this, and ask them to run check_payment_request on their phone, to "
    "see the request, and then make_payment, to pay it, and to tell you once the "
    "payment is made."
)


def build_lift_opening(unpaid_bills: tuple[UnpaidBill, ...]) -> AutoMessageSequence:
    first, *rest = unpaid_bills
    on_phone = (
        "has just been sent to the phone"
        if first.status is BillStatus.OVERDUE
        else "is already on the phone"
    )
    if rest:
        facts = (
            f"The line is suspended over {len(unpaid_bills)} unpaid "
            f"bills, of {_list_amounts(unpaid_bills)}, so it has no service until "
            "they are paid, which is done one bill at a time. A payment request for "
            f"the first, of ${first.amount_due:.2f}, {on_phone}."
        )
    else:
        facts = (
            "The line is suspended over an unpaid bill of "
            f"${first.amount_due:.2f}, so it has no service until the bill is paid. "
            f"A payment request for it {on_phone}."
        )
    return _build_prompted_reply(facts, _PAYMENT_REQUEST_ASK)


def build_next_bill_opening(bills_left: tuple[UnpaidBill, ...]) -> AutoMessageSequence:
    first = bills_left[0]
    return _build_prompted_reply(
        "The bills show the payment received. A payment request for the next unpaid "
        f"bill, of ${first.amount_due:.2f}, has just been sent to the phone.",
        _PAYMENT_REQUEST_ASK,
    )


def build_unpaid_reply(bills_left: tuple[UnpaidBill, ...]) -> AutoMessageSequence:
    return _build_prompted_reply(
        f"The bills show the bill of ${bills_left[0].amount_due:.2f} still awaiting "
        "payment: the payment has not been made yet.",
        "tell them so, and ask them to run make_payment on their phone.",
    )


def build_data_lookups(
    customer_id: str, line_id: str, plan_id: str
) -> AutoMessageSequence:
    """The line's plan, for the price of added data, then the line's usage."""
    return AutoMessageSequence(
        messages=(
            AutoToolCalls(
                calls=(
                    AutoToolCall(
                        tool_name="get_details_by_id", arguments={"id": plan_id}
                    ),
                    AutoToolCall(
                        tool_name="get_data_usage",
                        arguments={"customer_id": customer_id, "line_id": line_id},
                    ),
                )
            ),
        )
    )


def build_top_up_question(
    call_kind: CallKind,
    further_problem: bool,  # noqa: FBT001 -- an input field, passed by name
    data_usage: DataUsage,
    refuel_price_per_gb: float,
    max_refuel_gb: float,
    *,
    line_suspended: bool,
    roaming_needed: bool,
) -> AutoMessageSequence:
    """The policy has the agent ask how much to add, at a price it states, never
    propose an amount. It is the first the customer hears after the account was
    pulled up, so it opens with where things stand."""
    if further_problem:
        opening = f"A further problem is to be seen to, {_PROBLEMS[call_kind]}. "
    elif done := _describe_done_on_account(
        line_suspended=line_suspended, roaming_needed=roaming_needed
    ):
        opening = f"On the line's account, {'; '.join(done)}. "
    else:
        opening = ""
    added = (
        f" plus the {data_usage.data_refueling_gb:g} GB already added"
        if data_usage.data_refueling_gb > 0
        else ""
    )
    return _build_prompted_reply(
        f"{opening}The line has used {data_usage.data_used_gb:g} GB of its "
        f"{data_usage.data_limit_gb:g} GB of data{added}, so its mobile data stays "
        "cut off until data is added to the line, whatever is done on the phone. "
        f"Added data costs ${refuel_price_per_gb:.2f} per GB, and the line can "
        f"still add up to {max_refuel_gb:g} GB more.",
        "tell them this. If they have already said, earlier in this conversation, "
        "how much data they want added, ask whether to add that amount, at what it "
        "comes to; if they have not, ask how much data they would like to add, and "
        "propose no amount yourself.",
    )


def build_refuel(
    customer_id: str, line_id: str, refuel_gb: float
) -> AutoMessageSequence:
    return _build_tool_call(
        "refuel_data",
        {"customer_id": customer_id, "line_id": line_id, "gb_amount": refuel_gb},
    )


def build_transfer_call(summary: str) -> AutoMessageSequence:
    return _build_tool_call(TRANSFER_TOOL_NAME, {"summary": summary})


def build_transfer_reply(reason: str) -> AutoMessageSequence:
    return _build_prompted_reply(
        f"The transfer to a human agent is made. {reason}",
        "tell them why a human agent will help them, in a sentence, then end your "
        "message with this sentence, word for word and in capitals: "
        f"{TRANSFER_MESSAGE}",
    )


def build_intake_opening() -> AutoMessageSequence:
    """Asks for what the account lookups wait for, and for the problem if the
    customer's first message left it out, so that it is never guessed."""
    return _build_prompted_reply(
        "The conversation has just opened, and nothing can be looked up before the "
        "customer gives the phone number of the line that has the problem and says "
        "whether they are currently abroad or at home.",
        "ask them for both, leaving out whichever of the two their message already "
        "gave. If it gave both, read the phone number back to them to confirm it. If "
        "their message did not say what is wrong with the phone, ask them that as "
        "well.",
    )


def is_number_no_line(
    phone_number: Undefinable[str], customer: Undefinable[IdentifiedCustomer]
) -> bool:
    """A number is recorded, but no customer found so far has a line with it."""
    return is_defined(phone_number) and is_undefined(customer)


def build_line_number_question(phone_number: str) -> AutoMessageSequence:
    return _build_prompted_reply(
        f"No line of a customer found so far has the number given, {phone_number}, "
        "so it is not taken as the number of the line that has the problem: it may "
        "be another number of theirs. The number they give next takes its place.",
        "tell them so, and ask them for the phone number of the line that has the "
        "problem.",
    )


def compute_line_ids(customer: IdentifiedCustomer) -> tuple[str, ...]:
    return customer.line_ids


def compute_line(line_id: str, get_details_by_id: ToolCallRecord) -> Line:
    """A lookup of anything but the line called about (a line or device looked up
    while finding the line of a customer found by name) is a mismatch, so the field
    keeps its value."""
    looked_up = get_details_by_id.arguments.get("id")
    if looked_up != line_id:
        raise ToolCallMismatchError(
            f"get_details_by_id was called on {looked_up!r}, not the line called "
            f"about, {line_id}."
        )
    return Line.model_validate_json(_output_json(get_details_by_id))


def compute_plan_id(line: Line) -> str:
    return line.plan_id


def compute_data_usage(line_id: str, get_data_usage: ToolCallRecord) -> DataUsage:
    data_usage = DataUsage.model_validate_json(_output_json(get_data_usage))
    if data_usage.line_id != line_id:
        raise ToolCallMismatchError(f"Call get_data_usage for line {line_id}.")
    return data_usage


def _parse_bills(
    customer_id: str, get_bills_for_customer: ToolCallRecord
) -> list[Bill]:
    if get_bills_for_customer.arguments.get("customer_id") != customer_id:
        raise ToolCallMismatchError(
            f"Call get_bills_for_customer for customer {customer_id}."
        )
    return _BILLS.validate_json(_output_json(get_bills_for_customer))


def compute_unpaid_bills(
    customer_id: str, get_bills_for_customer: ToolCallRecord
) -> tuple[UnpaidBill, ...]:
    return get_unpaid_bills(_parse_bills(customer_id, get_bills_for_customer))


def compute_refuel_price_per_gb(
    plan_id: str, get_details_by_id: ToolCallRecord
) -> float:
    plan = Plan.model_validate_json(_output_json(get_details_by_id))
    if plan.plan_id != plan_id:
        raise ToolCallMismatchError(f"Call get_details_by_id on plan {plan_id}.")
    return plan.data_refueling_price_per_gb


def compute_refuel_gb_allowed(refuel_gb: float, max_refuel_gb: float) -> bool:
    """Raises, refusing the record, unless the line may add `refuel_gb`."""
    if refuel_gb <= 0:
        raise ValueError(
            "The amount to add must be more than 0 GB. Ask the customer how much "
            "data they want to add."
        )
    if refuel_gb > max_refuel_gb:
        raise ValueError(
            f"{refuel_gb:g} GB is more than the line can still add, which is "
            f"{max_refuel_gb:g} GB: a line may add {MAX_REFUELING_GB:g} GB in "
            "total. Tell the customer that they can add up to "
            f"{max_refuel_gb:g} GB, and ask how much they want within that."
        )
    return True


def compute_added_data(refuel_data: ToolCallRecord) -> AddedData:
    """The amount is the one the call itself was made with, whatever was recorded."""
    return AddedData(
        gb=_GB_AMOUNT.validate_python(refuel_data.arguments.get("gb_amount")),
        charge=_REFUEL_RESULT.validate_json(_output_json(refuel_data)).charge,
    )


def build_reseat_request() -> AutoMessageSequence:
    """A SIM card may turn out locked once it is detected, so a missing one is
    reseated during the checks, and the check that showed it missing is run again:
    one change and a look at its result, which the customer takes as one request.

    The status recorded is replaced by the customer's next report, which a note
    that lasts the node visit says: the field is set already, and without the note
    some models go on to the next check instead."""
    request = _build_prompted_reply(
        "The phone does not detect its SIM card, so the card is reseated before the "
        "checks go on, by the phone action that does it: nothing is powered off or "
        "taken out by hand, and nothing else on the phone is changed yet.",
        "tell them the phone does not detect its SIM card, and ask them to run "
        "reseat_sim_card on their phone, then to run "
        f"{FIRST_CHECK_REQUEST.action} again and tell you the same four lines.",
    )
    return AutoMessageSequence(
        messages=(
            AutoSystemReminder(
                text=(
                    "The status recorded shows the SIM card missing, and stands only "
                    "until the card is reseated. The customer's next message reports "
                    f"what {FIRST_CHECK_REQUEST.action} shows after the reseat: your "
                    "response to it is a tool call alone, which records that status "
                    "in place of the one recorded, whatever it shows and whatever "
                    "they ask along with it. No other check is asked for or recorded "
                    "before that."
                ),
                lifetime=ReminderLifetime.NODE_VISIT,
            ),
            *request.messages,
        ),
        next_request_args=request.next_request_args,
    )


def build_reseat_record_reminder() -> AutoMessageSequence:
    """For a later check recorded while the status still shows the SIM card missing:
    the status after the reseat was reported and not recorded, or never asked for.
    Which of the two only the model can tell, so no reply is prompted."""
    return AutoMessageSequence(
        messages=(
            AutoSystemReminder(
                text=(
                    "The status recorded still shows the SIM card missing, so the "
                    "checks cannot go on. If the customer has reported what "
                    f"{FIRST_CHECK_REQUEST.action} shows since the card was "
                    "reseated, your next response records that status, in place of "
                    "the one recorded. If they have not, your next response is a "
                    "message that asks them to run "
                    f"{FIRST_CHECK_REQUEST.action} again and tell you the same four "
                    "lines."
                ),
                lifetime=ReminderLifetime.TURN,
            ),
        )
    )


def is_abroad(whereabouts: Whereabouts) -> bool:
    return whereabouts is Whereabouts.ABROAD


def is_false(**values: object) -> bool:
    return all(value is False for value in values.values())


def is_true(**values: object) -> bool:
    return all(value is True for value in values.values())


def is_unset(**values: Undefinable[object]) -> bool:
    return all(is_undefined(value) for value in values.values())


def is_empty(**values: object) -> bool:
    """Every value is an empty tuple, not unset."""
    return all(value == () for value in values.values())


def _first_bill_has_status(status: BillStatus, values: Mapping[str, object]) -> bool:
    return all(
        isinstance(value, tuple)
        and value != ()
        and isinstance(value[0], UnpaidBill)
        and value[0].status is status
        for value in values.values()
    )


def first_bill_is_overdue(**values: object) -> bool:
    """The first unpaid bill's payment request is still to be sent."""
    return _first_bill_has_status(BillStatus.OVERDUE, values)


def first_bill_awaits_payment(**values: object) -> bool:
    """The first unpaid bill's payment request is on the customer's phone already."""
    return _first_bill_has_status(BillStatus.AWAITING_PAYMENT, values)


def needs_mobile_data(call_kind: Undefinable[CallKind]) -> bool:
    return is_defined(call_kind) and call_kind.includes(CallKind.MOBILE_DATA)


def is_sim_locked(network_status: object) -> bool:
    return isinstance(network_status, NetworkStatus) and network_status.sim_locked


def is_sim_missing(network_status: object) -> bool:
    return isinstance(network_status, NetworkStatus) and network_status.sim_missing


def is_sim_active(network_status: object) -> bool:
    return (
        isinstance(network_status, NetworkStatus)
        and network_status.sim_status is SimStatus.ACTIVE
    )


def has_next_check(**checks: Undefinable[object]) -> bool:
    """Some of the call's checks are recorded but not all, and the SIM card is
    neither locked (which ends the checks however many are left) nor missing (it is
    reseated before the checks go on)."""
    values = list(checks.values())
    return (
        any(is_defined(value) for value in values)
        and not all(is_defined(value) for value in values)
        and not is_sim_locked(checks.get("network_status"))
        and not is_sim_missing(checks.get("network_status"))
    )


def select_tool_schemas(
    tool_schemas: Sequence[ToolSchema], names: AbstractSet[str]
) -> tuple[ToolSchema, ...]:
    if missing := names - {tool_schema.name for tool_schema in tool_schemas}:
        raise ValueError(f"No definition for tools: {sorted(missing)}")
    return tuple(
        tool_schema for tool_schema in tool_schemas if tool_schema.name in names
    )


def _state_args(*names: str) -> tuple[VarRef, ...]:
    return tuple(VarRef(name=name, source=VarSource.STATE) for name in names)


def _context_args(*names: str) -> tuple[VarRef, ...]:
    return tuple(VarRef(name=name, source=VarSource.CONTEXT) for name in names)


def _input_args(*names: str) -> tuple[VarRef, ...]:
    return tuple(VarRef(name=name, source=VarSource.INPUT) for name in names)


def _tool_call_arg(name: str) -> VarRef:
    return VarRef(name=name, source=VarSource.TOOL_CALL)


# What the nodes after the intake are told of a field whose own description says how
# the intake records it.
_GRAPH_FIELD_DESCRIPTIONS: Final[Mapping[str, str]] = {
    "phone_number": "The phone number of the line that has the problem.",
}


def _build_graph_field(field: StateField) -> StateField:
    """`field` as a plain graph state field, without whatever computes it in the node
    that promotes it."""
    return StateField[field.type_annotation](
        name=field.name,
        description=_GRAPH_FIELD_DESCRIPTIONS.get(field.name, field.description),
        is_hidden=field.is_hidden,
    )


# The intake's fields are shown together: some models overlook a field shown only
# once the others are recorded, and wait for the account instead.
_INTAKE_FIELD_NAMES: Final = (
    "phone_number",
    "customer",
    "customer_id",
    "line_ids",
    "call_kind",
    "whereabouts",
    "customer_abroad",
)
_ACCOUNT_FIELD_NAMES: Final = (
    "line_id",
    "line",
    "plan_id",
    "unpaid_bills",
    "suspension_unliftable",
    "line_suspended",
    "roaming_needed",
)

# Appended to every reported field's description: the framework cannot hold a field
# back until the customer has replied, and some models record a report the customer
# never gave.
_REPORTED: Final = " Recorded only from the customer's reply to the request for it."


def _reported(*fields: StateField) -> tuple[StateField, ...]:
    return tuple(
        type(field)(
            name=field.name,
            description=field.description + _REPORTED,
            is_hidden=field.is_hidden,
        )
        for field in fields
    )


# In the order the customer runs them: the checks service depends on, then those any
# use of mobile data also depends on, then those only its speed depends on.
_PHONE_CHECK_FIELDS: Final = _reported(
    StateField[NetworkStatus](
        name="network_status",
        description=(
            f"What {FIRST_CHECK_REQUEST.action} shows: Airplane Mode, the SIM card "
            "status, whether mobile data is enabled, and whether data roaming is "
            "enabled. Recorded each time the customer reports the check, a missing "
            "SIM card as it is: what a later run of the check shows takes its place."
        ),
    ),
    StateField[ApnSettings](
        name="apn_settings",
        description="What check_apn_settings shows: the APN name and the MMSC URL.",
    ),
    StateField[NetworkModePreference](
        name="network_mode_preference",
        description="What check_network_mode_preference shows.",
    ),
    StateField[bool](
        name="data_saver_on",
        description=(
            "What check_data_restriction_status shows: whether Data Saver mode is on."
        ),
    ),
    StateField[VpnStatus](
        name="vpn",
        description=(
            "What check_vpn_status shows: whether a VPN is connected and, if it is, "
            "its server performance."
        ),
    ),
)
# How many of them each call kind runs, from the first (a node shows its fields in a
# fixed order). MMS works on data of any speed, so an MMS call stops before the two
# speed checks.
_PHONE_CHECK_COUNT: Final[Mapping[CallKind, int]] = {
    CallKind.NO_SERVICE: 2,
    CallKind.MMS: 3,
    CallKind.MOBILE_DATA: 5,
}
# Only an MMS call runs these, in a node of their own: appended to the phone checks,
# they would come after the two speed checks an MMS call skips.
_MMS_CHECK_FIELDS: Final = _reported(
    StateField[bool](
        name="wifi_calling_on",
        description=(
            "What check_wifi_calling_status shows: whether Wi-Fi Calling is on."
        ),
    ),
    StateField[MessagingPermissions](
        name="messaging_permissions",
        description=(
            "What check_app_permissions with app_name 'messaging' shows: whether "
            "the messaging app has the storage permission and the sms permission. "
            "A permission it does not list is not granted."
        ),
    ),
)
_PHONE_CHECK_FIELD_NAMES: Final = tuple(field.name for field in _PHONE_CHECK_FIELDS)
_MMS_CHECK_FIELD_NAMES: Final = tuple(field.name for field in _MMS_CHECK_FIELDS)
_ALL_PHONE_CHECK_FIELDS: Final = (*_PHONE_CHECK_FIELDS, *_MMS_CHECK_FIELDS)


class IntakeExport(StateUpdate):
    """The intake completes only with every field but `line_ids` and `plan_id` set, so
    every later node can count on the rest being set. The records the intake looked up
    are not promoted, as the line goes stale once acted on."""

    phone_number: str
    customer_id: str
    line_ids: Undefinable[tuple[str, ...]] = UNDEFINED
    call_kind: CallKind
    customer_abroad: bool
    line_id: str
    plan_id: Undefinable[str] = UNDEFINED
    line_suspended: bool
    roaming_needed: bool


def build_intake_export(  # noqa: PLR0913 -- one arg per promoted field
    *,
    phone_number: str,
    customer_id: str,
    line_ids: Undefinable[tuple[str, ...]],
    call_kind: CallKind,
    customer_abroad: bool,
    line_id: str,
    plan_id: Undefinable[str],
    line_suspended: bool,
    roaming_needed: bool,
) -> IntakeExport:
    return IntakeExport(
        phone_number=phone_number,
        customer_id=customer_id,
        line_ids=line_ids,
        call_kind=call_kind,
        customer_abroad=customer_abroad,
        line_id=line_id,
        plan_id=plan_id,
        line_suspended=line_suspended,
        roaming_needed=roaming_needed,
    )


class PhoneChecksExport(StateUpdate):
    """`network_status` is always set: every way the node can complete requires it, so
    the nodes after can count on it."""

    network_status: NetworkStatus
    apn_settings: Undefinable[ApnSettings] = UNDEFINED
    network_mode_preference: Undefinable[NetworkModePreference] = UNDEFINED
    data_saver_on: Undefinable[bool] = UNDEFINED
    vpn: Undefinable[VpnStatus] = UNDEFINED


def build_phone_checks_export(
    *,
    network_status: NetworkStatus,
    apn_settings: Undefinable[ApnSettings],
    network_mode_preference: Undefinable[NetworkModePreference],
    data_saver_on: Undefinable[bool],
    vpn: Undefinable[VpnStatus],
) -> PhoneChecksExport:
    return PhoneChecksExport(
        network_status=network_status,
        apn_settings=apn_settings,
        network_mode_preference=network_mode_preference,
        data_saver_on=data_saver_on,
        vpn=vpn,
    )


class DataAllowanceExport(StateUpdate):
    added_data: Undefinable[AddedData] = UNDEFINED


def build_data_allowance_export(
    *, added_data: Undefinable[AddedData]
) -> DataAllowanceExport:
    return DataAllowanceExport(added_data=added_data)


class MmsChecksExport(StateUpdate):
    wifi_calling_on: bool
    messaging_permissions: MessagingPermissions


def build_mms_checks_export(
    *, wifi_calling_on: bool, messaging_permissions: MessagingPermissions
) -> MmsChecksExport:
    return MmsChecksExport(
        wifi_calling_on=wifi_calling_on, messaging_permissions=messaging_permissions
    )


def _phone_check_names(call_kind: CallKind) -> tuple[str, ...]:
    return _PHONE_CHECK_FIELD_NAMES[: _PHONE_CHECK_COUNT[call_kind]]


def _get_recorded_names(
    check_names: Sequence[str], checks: Mapping[str, object]
) -> list[str]:
    return [name for name in check_names if is_defined(checks.get(name, UNDEFINED))]


def _build_check_request(
    check_names: Sequence[str],
    recorded_names: Sequence[str],
    findings: Sequence[str],
) -> AutoMessageSequence:
    """The request for the first of `check_names` not recorded yet. It also tells
    the `findings` of the check recorded last: the customer hears of each finding
    as it is made, and that it waits for the checks to end.

    When no check is recorded in the node yet, the request opens a node that continues
    the previous node's checks, whose records the model no longer sees. Some models
    then invent a check of their own instead of recording the reply, so that reminder
    also says the reply is to be recorded before anything else."""
    next_name = next(name for name in check_names if name not in recorded_names)
    next_ask = describe_check_ask(_CHECK_REQUESTS[next_name])
    if findings:
        facts = f"This check shows something to put right: {'; '.join(findings)}."
        tell = "tell them in a few words that this is put right after the checks"
    else:
        facts = "This check shows nothing wrong."
        tell = "tell them so in a few words"
    if not recorded_names:
        facts = (
            "The checks go on as before: each is asked for only when you are told "
            "which, and what the customer reports of it is recorded, alone, before "
            f"anything else. {facts}"
        )
    return _build_request_after_record(
        facts,
        f"{tell}, then ask them {next_ask} Say nothing of how many checks are left.",
    )


def build_next_check_request(
    call_kind: CallKind,
    customer_abroad: bool,  # noqa: FBT001 -- a context field, passed by name
    **checks: Unpack[RecordedPhoneChecks],
) -> AutoMessageSequence:
    """The check recorded last is the one before the next: a check's field is
    reached only once the one before it is recorded."""
    check_names = _phone_check_names(call_kind)
    recorded_names = _get_recorded_names(check_names, checks)
    return _build_check_request(
        check_names,
        recorded_names,
        get_check_findings(
            recorded_names[-1],
            call_kind=call_kind,
            customer_abroad=customer_abroad,
            **checks,
        ),
    )


def build_next_mms_check_request(
    call_kind: CallKind,
    customer_abroad: bool,  # noqa: FBT001 -- a context field, passed by name
    network_mode_preference: Expected[NetworkModePreference],
    **checks: Unpack[RecordedMmsChecks],
) -> AutoMessageSequence:
    """As the node opens, the check recorded last is the last of the phone checks an
    MMS call makes, which the context holds."""
    recorded_names = _get_recorded_names(_MMS_CHECK_FIELD_NAMES, checks)
    return _build_check_request(
        _MMS_CHECK_FIELD_NAMES,
        recorded_names,
        get_check_findings(
            recorded_names[-1] if recorded_names else "network_mode_preference",
            call_kind=call_kind,
            customer_abroad=customer_abroad,
            network_mode_preference=network_mode_preference,
            **checks,
        ),
    )


def _call_kind_is(*kinds: CallKind) -> Callable[[CallKind], bool]:
    def check(call_kind: CallKind) -> bool:
        return call_kind in kinds

    return check


def _describe_done_on_account(
    *, line_suspended: bool, roaming_needed: bool
) -> tuple[str, ...]:
    """Worded as the agent would tell the customer, since later nodes see neither the
    calls nor their results. Wherever the account needed them, roaming is enabled once
    the intake ends, and the suspension is lifted once the lift node ends."""
    done: list[str] = []
    if line_suspended:
        done.append("the unpaid bills are paid and the line's suspension is lifted")
    if roaming_needed:
        done.append("roaming is now enabled on the line, at no cost, on our side")
    return tuple(done)


def _describe_added_data(added_data: AddedData) -> str:
    return (
        f"{added_data.gb:g} GB of data is added to the line, for "
        f"${added_data.charge:.2f}"
    )


_PROBLEMS: Final[Mapping[CallKind, str]] = {
    CallKind.NO_SERVICE: "no service on the phone",
    CallKind.MOBILE_DATA: "mobile data not working or slow",
    CallKind.MMS: "MMS messages not sending",
}
_TO_CONFIRM: Final[Mapping[CallKind, str]] = {
    CallKind.NO_SERVICE: "their phone has service again",
    CallKind.MOBILE_DATA: "their mobile data is working",
    CallKind.MMS: "their MMS messages go through",
}
# Without "again", for when nothing on the line or the phone was changed.
_TO_CONFIRM_UNCHANGED: Final[Mapping[CallKind, str]] = {
    **_TO_CONFIRM,
    CallKind.NO_SERVICE: "their phone has service",
}
_WORKING_AGAIN: Final[Mapping[CallKind, str]] = {
    CallKind.NO_SERVICE: "the service on the phone is back",
    CallKind.MOBILE_DATA: "mobile data is working again",
    CallKind.MMS: "MMS messages are going through again",
}
# Without "again", for a phone and a line that needed no change.
_WORKING: Final[Mapping[CallKind, str]] = {
    CallKind.NO_SERVICE: "the phone has service",
    CallKind.MOBILE_DATA: "mobile data is working at full speed",
    CallKind.MMS: "MMS messages are going through",
}


class ChecksOccasion(StrEnum):
    """Why the phone checks are made, which the customer is told as they open: the
    task is told by its input, not left to work it out from the conversation."""

    FIRST = "first"
    REPEAT = "repeat"
    FURTHER_PROBLEM = "further_problem"


class PhoneChecksInput(Input):
    call_kind: CallKind = Field(
        description="The problem the customer is calling about."
    )
    occasion: ChecksOccasion = Field(
        description=(
            "Why the checks are made. first: the first time, the line's account "
            "having been seen to. repeat: once more, as the fixes did not solve the "
            "problem. further_problem: for another problem than the one already "
            "solved in this conversation."
        )
    )


class MmsChecksInput(Input):
    call_kind: CallKind = Field(description="The problem being worked on.")


class DataAllowanceInput(Input):
    call_kind: CallKind = Field(description="The problem being worked on.")
    further_problem: bool = Field(
        description=(
            "Whether the problem is a further one, taken up after another was "
            "solved in this conversation."
        )
    )


class LiftSuspensionInput(Input):
    unpaid_bills: tuple[UnpaidBill, ...] = Field(
        description=(
            "The bills the customer has to pay before the line is resumed, in the "
            "order they pay them, each with the amount due."
        )
    )


class FixInput(Input):
    call_kind: CallKind = Field(description="The problem being fixed.")
    fix_steps: tuple[FixStep, ...] = Field(
        description=(
            "The phone actions for the customer to perform, in order; empty if the "
            "phone's settings are fine."
        )
    )
    verification_action: str = Field(
        description=(
            "The phone action that shows whether the problem is solved, for the "
            "customer to run after the last step."
        )
    )
    done_on_account: tuple[str, ...] = Field(
        description=(
            "What was done on the line's account in the previous tasks, all of it "
            "completed; empty if it needed nothing."
        )
    )
    rerun: bool = Field(
        description=(
            "Whether the verification action is run once more, as the customer says "
            "that the problem it showed solved is still there."
        )
    )


class CloseInput(Input):
    call_kind: CallKind = Field(description="The problem that was solved.")
    verification_action: str = Field(
        description="The phone action that shows whether the problem is solved."
    )
    done_on_account: tuple[str, ...] = Field(
        description=(
            "What was done on the line's account in this conversation, all of it "
            "completed; empty if it needed nothing."
        )
    )
    done_on_phone: tuple[FixStep, ...] = Field(
        description="The phone actions the customer performed to fix the problem."
    )
    rerun: bool = Field(
        description=(
            "Whether the verification action has just been run once more, at the "
            "customer's word that the problem was still there."
        )
    )


class TransferInput(Input):
    summary: str = Field(
        description=(
            "What the human agent was given of the customer's problem: who the "
            "customer is, what they called about, why only a human agent can help, and "
            "what was done."
        )
    )
    reason: str = Field(description="Why only a human agent can help.")


def describe_check_ask(check: CheckRequest) -> str:
    return f"to run {check.action} on their phone and tell you {check.report}."


def describe_fix_ask(step: FixStep, call_kind: CallKind) -> str:
    """Every action that changes the phone prints the status bar once it has run,
    which is what verifies a no-service call: its customer is asked for just that."""
    shown = "the status bar" if call_kind is CallKind.NO_SERVICE else "their phone"
    return (
        f"to run {step.label} on their phone, which {step.effect}, and tell you "
        f"what {shown} shows once they have run it."
    )


def describe_verification_ask(call_kind: CallKind, *, anything_changed: bool) -> str:
    verification_action, _ = VERIFICATION[call_kind]
    to_confirm = _TO_CONFIRM if anything_changed else _TO_CONFIRM_UNCHANGED
    return (
        f"to run {verification_action} on their phone, to confirm that "
        f"{to_confirm[call_kind]}, and tell you what it shows."
    )


def build_phone_checks_input(
    call_kind: CallKind, *, occasion: ChecksOccasion
) -> PhoneChecksInput:
    return PhoneChecksInput(call_kind=call_kind, occasion=occasion)


def build_phone_checks_input_after_data_allowance(
    call_kind: CallKind,
    further_problem: bool,  # noqa: FBT001 -- an input field, passed by name
) -> PhoneChecksInput:
    return PhoneChecksInput(
        call_kind=call_kind,
        occasion=(
            ChecksOccasion.FURTHER_PROBLEM if further_problem else ChecksOccasion.FIRST
        ),
    )


def build_data_allowance_input(call_kind: CallKind) -> DataAllowanceInput:
    return DataAllowanceInput(call_kind=call_kind, further_problem=False)


def build_further_data_allowance_input(
    remaining_problem: CallKind,
) -> DataAllowanceInput:
    return DataAllowanceInput(call_kind=remaining_problem, further_problem=True)


def build_checks_opening(
    call_kind: CallKind,
    occasion: ChecksOccasion,
    *,
    line_suspended: bool,
    roaming_needed: bool,
    added_data: Undefinable[AddedData],
) -> AutoMessageSequence:
    """A line that had data added was asked how much, in a message that told the rest
    of what was done on the account, so only the added data is still to be told."""
    if occasion is ChecksOccasion.REPEAT:
        facts = (
            "The problem is not solved yet, so the checks on the phone are gone "
            "through once more."
        )
    elif is_defined(added_data):
        facts = (
            f"As asked, {_describe_added_data(added_data)}. A few checks on the "
            "phone come next."
        )
    elif occasion is ChecksOccasion.FURTHER_PROBLEM:
        facts = (
            f"A further problem is to be seen to, {_PROBLEMS[call_kind]}: a few "
            "checks on the phone come next."
        )
    elif done := _describe_done_on_account(
        line_suspended=line_suspended, roaming_needed=roaming_needed
    ):
        facts = (
            f"On the line's account, {'; '.join(done)}. A few checks on the phone "
            "come next."
        )
    elif call_kind.includes(CallKind.MOBILE_DATA):
        facts = (
            "The line is active and has data left, so a few checks on the phone "
            "come next."
        )
    else:
        facts = "The line is active, so a few checks on the phone come next."
    return _build_prompted_reply(
        facts,
        "tell them this, and ask for the first check: "
        f"{describe_check_ask(FIRST_CHECK_REQUEST)}",
    )


def build_mms_checks_input(call_kind: CallKind) -> MmsChecksInput:
    return MmsChecksInput(call_kind=call_kind)


def build_lift_suspension_input(
    unpaid_bills: tuple[UnpaidBill, ...],
) -> LiftSuspensionInput:
    return LiftSuspensionInput(unpaid_bills=unpaid_bills)


def _describe_fixes_ahead(fix_steps: Sequence[FixStep], *, line_resumed: bool) -> str:
    """A restart needed only because the line was resumed is not something the checks
    found, so it is announced separately."""
    restart_for_line = line_resumed and all(
        step.action != "reset_apn_settings" for step in fix_steps
    )
    found_count = len(fix_steps) - (1 if restart_for_line else 0)
    if found_count == 0:
        found = "The checks found nothing to change on the phone"
    elif found_count == 1:
        found = "The checks found one thing to change on the phone"
    else:
        found = (
            f"The checks found {found_count} things to change on the phone, which "
            "are taken one at a time"
        )
    if not restart_for_line:
        return f"{found}."
    if found_count == 0:
        return f"{found}, but the resumed line needs a restart of the phone."
    return f"{found}, and the resumed line then needs a restart of the phone."


def build_fix_input(
    *,
    call_kind: CallKind,
    customer_abroad: bool,
    line_suspended: bool,
    roaming_needed: bool,
    added_data: Undefinable[AddedData],
    **checks: Unpack[PhoneChecks],
) -> FixInput:
    verification_action, _ = VERIFICATION[call_kind]
    done_on_account = _describe_done_on_account(
        line_suspended=line_suspended, roaming_needed=roaming_needed
    )
    if is_defined(added_data):
        done_on_account = (*done_on_account, _describe_added_data(added_data))
    return FixInput(
        call_kind=call_kind,
        fix_steps=get_phone_fix_steps(
            call_kind=call_kind,
            customer_abroad=customer_abroad,
            # The fix node comes after the suspension was lifted.
            line_resumed=line_suspended,
            **checks,
        ),
        verification_action=verification_action,
        done_on_account=done_on_account,
        rerun=False,
    )


def build_fix_input_after_mms_checks(
    *,
    call_kind: CallKind,
    customer_abroad: bool,
    line_suspended: bool,
    roaming_needed: bool,
    added_data: Undefinable[AddedData],
    network_status: NetworkStatus,
    apn_settings: Expected[ApnSettings],
    **checks: Unpack[LayerPhoneChecks],
) -> FixInput:
    """A separate builder because the MMS checks node reads the phone checks from its
    context. `network_status` is guaranteed set there, but `apn_settings` is not (a
    locked SIM completes the checks without it), so it is taken as `Expected` here:
    the MMS checks are only reached with a usable SIM."""
    return build_fix_input(
        call_kind=call_kind,
        customer_abroad=customer_abroad,
        line_suspended=line_suspended,
        roaming_needed=roaming_needed,
        added_data=added_data,
        network_status=network_status,
        apn_settings=apn_settings,
        **checks,
    )


def build_rerun_fix_input(
    call_kind: CallKind, done_on_account: tuple[str, ...]
) -> FixInput:
    verification_action, _ = VERIFICATION[call_kind]
    return FixInput(
        call_kind=call_kind,
        fix_steps=(),
        verification_action=verification_action,
        done_on_account=done_on_account,
        rerun=True,
    )


def build_fix_opening(
    call_kind: CallKind,
    fix_steps: tuple[FixStep, ...],
    done_on_account: tuple[str, ...],
    *,
    rerun: bool,
    line_suspended: bool,
) -> AutoMessageSequence:
    verification_action, _ = VERIFICATION[call_kind]
    if rerun:
        return _build_prompted_reply(
            "The problem is said to be still there, so what showed it solved is "
            "looked at once more.",
            f"ask them to run {verification_action} on their phone once more and "
            "tell you what it shows now.",
        )
    # The fix node comes after the suspension was lifted.
    facts = _describe_fixes_ahead(fix_steps, line_resumed=line_suspended)
    if len(fix_steps) > 1:
        ask = f"ask for the first step: {describe_fix_ask(fix_steps[0], call_kind)}"
    elif fix_steps:
        ask = f"ask them {describe_fix_ask(fix_steps[0], call_kind)}"
    else:
        verification_ask = describe_verification_ask(
            call_kind, anything_changed=bool(done_on_account)
        )
        ask = f"ask them {verification_ask}"
    return _build_prompted_reply(facts, f"tell them this, and {ask}")


_NAME_WORD: Final = re.compile(r"[a-z0-9_]+")


def count_steps_done(fix_steps: tuple[FixStep, ...], done_step: str) -> int:
    """The 1-based position of the step `done_step` names; steps are performed in
    order. The phone action identifies the step, whatever the rest of the wording;
    among steps with the same action, the arguments decide. Raises `ValueError`, with
    a message for the model, unless exactly one step matches."""
    words = _NAME_WORD.findall(done_step.lower())
    named = [
        (index, step)
        for index, step in enumerate(fix_steps, start=1)
        if words and step.action == words[0]
    ]
    if len(named) > 1:
        score_by_index = {
            index: sum(value in words for value in step.arguments.values())
            for index, step in named
        }
        best = max(score_by_index.values())
        named = [item for item in named if score_by_index[item[0]] == best]
    if len(named) != 1:
        labels = ", ".join(repr(step.label) for step in fix_steps) or "none"
        raise ValueError(
            f"{done_step!r} names no fix step, or not one alone; the steps are: "
            f"{labels}. Name the step the customer performed, as it is labelled."
        )
    return named[0][0]


def _describe_all_done(fix_steps: Sequence[FixStep]) -> str:
    if len(fix_steps) == 1:
        return "The one step is done"
    return f"All {len(fix_steps)} steps are done"


def build_next_step_request(
    call_kind: CallKind, fix_steps: tuple[FixStep, ...], steps_done: int
) -> AutoMessageSequence:
    if steps_done < len(fix_steps):
        next_ask = describe_fix_ask(fix_steps[steps_done], call_kind)
        return _build_request_after_record(
            f"Step {steps_done} of {len(fix_steps)} is done.",
            f"ask for the next step: {next_ask}",
        )
    # Made only once a step is recorded done, so the phone was changed.
    verification_ask = describe_verification_ask(call_kind, anything_changed=True)
    if call_kind is not CallKind.NO_SERVICE:
        return _build_request_after_record(
            f"{_describe_all_done(fix_steps)}.",
            f"ask them {verification_ask}",
        )
    # A no-service call is verified by the status bar, which the customer has just
    # been asked for with the last step: asking for it again would have them repeat
    # themselves. The model's next response is its own to choose, so no reply is
    # prompted.
    return AutoMessageSequence(
        messages=(
            AutoSystemReminder(
                text=(
                    f"{_describe_all_done(fix_steps)}, and the verification is "
                    "what the status bar shows now. If the customer's last message "
                    "says what the status bar shows since the last step (a signal "
                    "strength, or no signal), your next response records that as "
                    "what the verification showed, and is no message. If it does "
                    f"not say, your next response is a message that asks them "
                    f"{verification_ask}"
                ),
                lifetime=ReminderLifetime.NODE_VISIT,
            ),
        )
    )


def build_close_input(
    call_kind: CallKind,
    done_on_account: tuple[str, ...],
    fix_steps: tuple[FixStep, ...],
    *,
    rerun: bool,
) -> CloseInput:
    verification_action, _ = VERIFICATION[call_kind]
    return CloseInput(
        call_kind=call_kind,
        verification_action=verification_action,
        done_on_account=done_on_account,
        done_on_phone=fix_steps,
        rerun=rerun,
    )


def build_close_opening(
    call_kind: CallKind,
    verification_action: str,
    done_on_account: tuple[str, ...],
    done_on_phone: tuple[FixStep, ...],
    *,
    rerun: bool,
) -> AutoMessageSequence:
    """When nothing on the line or the phone was changed, the customer is told that
    what they called about works (not that it works again) and asked what does not.
    The same goes when a rerun of the verification shows the problem solved again.

    A no-service call is verified by the status bar, which the last fix step may have
    shown without `verification_action` being run."""
    verified_by = (
        "the status bar" if call_kind is CallKind.NO_SERVICE else verification_action
    )
    if rerun:
        return _build_prompted_reply(
            f"What {verified_by} showed this time as well means that "
            f"{_WORKING[call_kind]}: the problem called about is solved.",
            "tell them so, and ask whether something else is not working that you "
            "can help them with. Do not ask them to run it again.",
        )
    if done_on_account or done_on_phone:
        return _build_prompted_reply(
            f"What {verified_by} showed means the problem is solved: "
            f"{_WORKING_AGAIN[call_kind]}.",
            "tell them so. If they have already asked, earlier in this "
            "conversation, for another problem to be fixed, name that problem and "
            "ask whether you should look into it now; if they have not, ask whether "
            "there is anything else you can help them with.",
        )
    return _build_prompted_reply(
        f"What {verified_by} showed means that {_WORKING[call_kind]}, and "
        "neither the phone nor the line's account needed any change.",
        "tell them so, and ask whether something else is not working that you can "
        "help them with.",
    )


def check_remaining_problem(
    remaining_problem: CallKind,
    call_kind: CallKind,
    rerun: bool,  # noqa: FBT001 -- an input field, passed by name
) -> None:
    """A problem verified as solved twice is not what remains: a customer who still
    has trouble is describing another problem, perhaps under the first one's name."""
    if rerun and remaining_problem is call_kind:
        verification_action, _ = VERIFICATION[call_kind]
        raise ValueError(
            f"{verification_action} has just been run once more and still shows "
            "that problem solved, so it is not what remains. If what the customer "
            "describes is another of the problems you handle, whatever they call "
            "it, record that one; if it is none of them, tell them so."
        )


def is_same_problem(remaining_problem: CallKind, call_kind: CallKind) -> bool:
    return remaining_problem is call_kind


def show_customer_fields() -> frozenset[
    Literal["phone_number", "customer_id", "customer_abroad"]
]:
    """The graph state fields every node after the intake is shown. Showing the
    account's flags and the recorded checks too would invite the model to reason from
    them afresh and, when the checks are repeated, to copy them."""
    return frozenset({"phone_number", "customer_id", "customer_abroad"})


def build_transfer_input(
    *,
    customer_id: str,
    line_id: str,
    call_kind: CallKind,
    reason: str,
    detail: str = "",
    done_on_account: Iterable[str] = (),
) -> TransferInput:
    """`detail` is for the human agent alone; `reason` is told to the customer too."""
    done = "; ".join(done_on_account)
    return TransferInput(
        summary=(
            f"Customer {customer_id}, line {line_id}, calling about "
            f"{_PROBLEMS[call_kind]}. {reason}{detail}"
            + (f" Done on the account: {done}." if done else "")
        ),
        reason=reason,
    )


def build_contract_end_transfer_input(
    *,
    customer_id: str,
    line_id: str,
    call_kind: CallKind,
    line: Line,
    unpaid_bills: tuple[UnpaidBill, ...],
) -> TransferInput:
    bills = ", ".join(
        f"{bill.bill_id} (${bill.amount_due:.2f}, {bill.status})"
        for bill in unpaid_bills
    )
    return build_transfer_input(
        customer_id=customer_id,
        line_id=line_id,
        call_kind=call_kind,
        reason=(
            "The line is suspended and its contract ended on "
            f"{line.contract_end_date}, so the suspension cannot be lifted here."
        ),
        detail=f" Unpaid bills: {bills}." if bills else " No bill is unpaid.",
    )


def build_locked_sim_transfer_input(
    *,
    customer_id: str,
    line_id: str,
    call_kind: CallKind,
    line_suspended: bool,
    roaming_needed: bool,
    network_status: NetworkStatus,
) -> TransferInput:
    lock = "PUK" if network_status.sim_status is SimStatus.LOCKED_PUK else "PIN"
    return build_transfer_input(
        customer_id=customer_id,
        line_id=line_id,
        call_kind=call_kind,
        reason=(
            f"The phone's SIM card is locked with a {lock} code, which cannot be "
            "unlocked here and needs SIM security assistance."
        ),
        done_on_account=_describe_done_on_account(
            line_suspended=line_suspended, roaming_needed=roaming_needed
        ),
    )


def build_data_cap_transfer_input(
    *,
    customer_id: str,
    line_id: str,
    call_kind: CallKind,
    line_suspended: bool,
    roaming_needed: bool,
    data_usage: DataUsage,
) -> TransferInput:
    return build_transfer_input(
        customer_id=customer_id,
        line_id=line_id,
        call_kind=call_kind,
        reason=(
            f"The line has used up its {data_usage.data_limit_gb:g} GB of data and "
            f"the {data_usage.data_refueling_gb:g} GB already added to it, the most "
            "that can be added to a line, so its mobile data cannot be restored here."
        ),
        detail=f" Data used: {data_usage.data_used_gb:g} GB.",
        done_on_account=_describe_done_on_account(
            line_suspended=line_suspended, roaming_needed=roaming_needed
        ),
    )


def build_unsolved_transfer_input(
    *,
    customer_id: str,
    line_id: str,
    call_kind: CallKind,
    done_on_account: tuple[str, ...],
    fix_steps: tuple[FixStep, ...],
) -> TransferInput:
    verification_action, solved_when = VERIFICATION[call_kind]
    actions = ", ".join(step.action for step in fix_steps) or "none needed"
    return build_transfer_input(
        customer_id=customer_id,
        line_id=line_id,
        call_kind=call_kind,
        reason=(
            "The checks and fixes on the phone were gone through twice and "
            f"{verification_action} still does not show that {solved_when}."
        ),
        detail=f" Phone actions on the last round: {actions}.",
        done_on_account=done_on_account,
    )


def build_remaining_problem_transfer_input(
    *,
    customer_id: str,
    line_id: str,
    call_kind: CallKind,
    remaining_problem: CallKind,
    done_on_account: tuple[str, ...],
) -> TransferInput:
    """For a problem raised at the close after the edge back for it has been used: the
    verification was already rerun, or a further problem was already taken up."""
    verification_action, solved_when = VERIFICATION[call_kind]
    if remaining_problem is call_kind:
        reason = (
            "The problem is reported as still there, although "
            f"{verification_action} shows that {solved_when}."
        )
    else:
        reason = (
            f"A further problem is reported, {_PROBLEMS[remaining_problem]}, after "
            "the checks and fixes on the phone were gone through more than once."
        )
    return build_transfer_input(
        customer_id=customer_id,
        line_id=line_id,
        call_kind=call_kind,
        reason=reason,
        done_on_account=done_on_account,
    )


def build_telecom_graph_schema(
    *,
    records: RecordLookup,
    tool_schemas: Sequence[ToolSchema],
    today: date,
) -> RootGraphSchema:
    """`records` checks the phone number the agent records, `tool_schemas` are the
    agent's tool definitions (tau2's own), and `today` is the policy's current
    date."""
    sim_is_locked = StateCondition(field_names=("network_status",), check=is_sim_locked)
    sim_is_active = StateCondition(field_names=("network_status",), check=is_sim_active)
    # All the intake asks the customer for is recorded: the account is pulled up then.
    intake_recorded = StateCondition(
        field_names=("phone_number", "customer_id", "call_kind", "customer_abroad")
    )
    # The customer named a problem they still have at the close: `same_problem` is
    # computed once `remaining_problem` is recorded, whichever problem it is.
    problem_remains = StateCondition(field_names=("same_problem",))

    intake_state_schema = TaskStateSchema(
        fields=(
            StateField[str](
                name="phone_number",
                description=(
                    "The phone number of the line that has the problem, as the lines "
                    "have it: ten digits with a dash after the third and the sixth. "
                    "The number the customer gave or, if they could not give it, "
                    "that of the line found to be theirs. A number that turns out to "
                    "be no line of the customer's is replaced, once the customer "
                    "gives the number of the line that has the problem: it is looked "
                    "up and recorded anew."
                ),
            ),
            ComputedStateField[IdentifiedCustomer](
                name="customer",
                description=(
                    "The customer looked up, with the line of theirs that has that "
                    "phone number."
                ),
                computation_def=FunctionDefinition(
                    args=(
                        *_state_args("phone_number"),
                        *(_tool_call_arg(name) for name in sorted(LOOKUP_TOOL_NAMES)),
                    ),
                    func=partial(compute_customer, records),
                ),
            ),
            ComputedStateField[str](
                name="customer_id",
                description="The customer's ID.",
                computation_def=FunctionDefinition(
                    args=_state_args("customer"), func=compute_customer_id
                ),
            ),
            ComputedStateField[tuple[str, ...]](
                name="line_ids",
                description="The IDs of the customer's lines.",
                computation_def=FunctionDefinition(
                    args=_state_args("customer"), func=compute_line_ids
                ),
            ),
            StateField[CallKind](name="call_kind", description=CALL_KIND_DESCRIPTION),
            # An enum, not a bool: a bool's false reads as the default for a
            # customer who said nothing, and some models record it unasked.
            StateField[Whereabouts](
                name="whereabouts",
                description=(
                    "Where the customer is right now, in their own words: "
                    "abroad if they are traveling in another country, at_home "
                    "if they are in their home country. Recorded only from "
                    "what the customer says about where they are, in answer to "
                    "your question or on their own (such "
                    "as the country they are in): a customer who has not said "
                    "is asked again, and never recorded as a guess."
                ),
            ),
            ComputedStateField[bool](
                name="customer_abroad",
                description=(
                    "Whether the customer is currently abroad, traveling "
                    "outside their home network."
                ),
                computation_def=FunctionDefinition(
                    args=_state_args("whereabouts"), func=is_abroad
                ),
            ),
            ComputedStateField[str](
                name="line_id",
                description="The ID of the line the customer is calling about.",
                computation_def=FunctionDefinition(
                    args=_state_args("customer"), func=compute_line_id
                ),
            ),
            ComputedStateField[Line](
                name="line",
                description="The line the customer is calling about.",
                computation_def=FunctionDefinition(
                    args=(
                        *_state_args("line_id"),
                        _tool_call_arg("get_details_by_id"),
                    ),
                    func=compute_line,
                ),
            ),
            ComputedStateField[str](
                name="plan_id",
                description="The ID of the line's plan.",
                computation_def=FunctionDefinition(
                    args=_state_args("line"), func=compute_plan_id
                ),
            ),
            ComputedStateField[tuple[UnpaidBill, ...]](
                name="unpaid_bills",
                description=(
                    "The customer's bills that are Overdue or Awaiting "
                    "Payment, with the amount due."
                ),
                computation_def=FunctionDefinition(
                    args=(
                        *_state_args("customer_id"),
                        _tool_call_arg("get_bills_for_customer"),
                    ),
                    func=compute_unpaid_bills,
                ),
            ),
            ComputedStateField[bool](
                name="suspension_unliftable",
                description=(
                    "Whether the line is suspended and its contract has ended, "
                    "so that only a human agent can lift the suspension."
                ),
                computation_def=FunctionDefinition(
                    args=_state_args("line"),
                    func=partial(is_suspension_unliftable, today=today),
                ),
            ),
            ComputedStateField[bool](
                name="line_suspended",
                description=(
                    "Whether the line was suspended when the account was pulled up."
                ),
                computation_def=FunctionDefinition(
                    args=_state_args("line"), func=is_suspended
                ),
            ),
            ComputedStateField[bool](
                name="roaming_needed",
                description=(
                    "Whether the customer is abroad and the line was not "
                    "roaming enabled when the account was pulled up: roaming "
                    "was then enabled on it."
                ),
                computation_def=FunctionDefinition(
                    args=_state_args("line", "customer_abroad"),
                    func=is_roaming_needed,
                ),
            ),
        ),
        # The account's fields are shown only once the customer's are recorded:
        # the automated calls that fill them wait for the same.
        field_seqs=(
            FieldSeq(field_names=frozenset(_INTAKE_FIELD_NAMES)),
            FieldSeq(field_names=frozenset(_ACCOUNT_FIELD_NAMES)),
        ),
    )
    intake = NodeSchema(
        procedure=TaskSchema(
            description="Identify the customer and learn what their problem is",
            instructions=INTAKE_INSTRUCTIONS,
            state_schema=intake_state_schema,
            tool_names=LOOKUP_TOOL_NAMES | ACCOUNT_AUTO_TOOL_NAMES,
            # Shown to the agent so it knows they are made, but it cannot make them.
            system_only_tool_names=INTAKE_SYSTEM_ONLY_TOOL_NAMES,
            automations=(
                Automation(
                    condition=NodeEntryCondition(),
                    computation_def=AutomationDefinition(
                        called_tool_names=frozenset(), func=build_intake_opening
                    ),
                ),
                # A number recorded before its lookup stays recorded whatever the
                # lookup finds, since a lookup cannot refuse it. So whenever a lookup
                # finds no line with that number, the customer is asked for the
                # line's number.
                Automation(
                    condition=AndCondition(
                        OrCondition(
                            *(
                                ToolCallCondition(
                                    tool_name=tool_name,
                                    refire_policy=RefirePolicy.ON_WRITE,
                                )
                                for tool_name in sorted(LOOKUP_TOOL_NAMES)
                            )
                        ),
                        StateCondition(
                            field_names=("phone_number", "customer"),
                            check=is_number_no_line,
                        ),
                    ),
                    computation_def=AutomationDefinition(
                        args=_state_args("phone_number"),
                        called_tool_names=frozenset(),
                        func=build_line_number_question,
                    ),
                ),
                Automation(
                    condition=intake_recorded,
                    computation_def=AutomationDefinition(
                        args=_state_args("line_id"),
                        called_tool_names=frozenset({"get_details_by_id"}),
                        func=build_line_lookup,
                    ),
                ),
                Automation(
                    condition=intake_recorded,
                    computation_def=AutomationDefinition(
                        args=_state_args("customer_id"),
                        called_tool_names=frozenset({"get_bills_for_customer"}),
                        func=build_bills_lookup,
                    ),
                ),
                Automation(
                    condition=StateCondition(
                        field_names=("roaming_needed",), check=is_true
                    ),
                    computation_def=AutomationDefinition(
                        args=_state_args("customer_id", "line_id"),
                        called_tool_names=frozenset({"enable_roaming"}),
                        func=build_enable_roaming,
                    ),
                ),
            ),
            completion_condition=AndCondition(
                intake_recorded,
                StateCondition(
                    field_names=(
                        "line",
                        "unpaid_bills",
                        "suspension_unliftable",
                        "line_suspended",
                        "roaming_needed",
                    )
                ),
                OrCondition(
                    StateCondition(field_names=("roaming_needed",), check=is_false),
                    ToolCallCondition(tool_name="enable_roaming"),
                ),
            ),
        ),
        promotion_def=PromotionDefinition(
            args=_state_args(*IntakeExport.model_fields), func=build_intake_export
        ),
    )
    shown_context_fields_def = ShownFieldsDefinition(func=show_customer_fields)
    resume_line_def = AutomationDefinition(
        args=_context_args("customer_id", "line_id"),
        called_tool_names=frozenset({"resume_line"}),
        func=build_resume_line,
    )
    first_bill_overdue = InputCondition(
        field_names=("unpaid_bills",), check=first_bill_is_overdue
    )
    lift_suspension = NodeSchema(
        shown_context_fields_def=shown_context_fields_def,
        procedure=TaskSchema(
            description="Collect the unpaid bills and lift the line's suspension",
            instructions=LIFT_SUSPENSION_INSTRUCTIONS,
            input_schema=LiftSuspensionInput,
            state_schema=TaskStateSchema(
                fields=(
                    # Separate from the input's `unpaid_bills`, the bills at node
                    # entry: this field is updated on each reading of the bills.
                    ComputedStateField[tuple[UnpaidBill, ...]](
                        name="bills_left",
                        description=(
                            "The bills still to pay, as the customer's bills last "
                            "read back show them; empty once every bill is paid."
                        ),
                        computation_def=FunctionDefinition(
                            args=(
                                *_context_args("customer_id"),
                                _tool_call_arg("get_bills_for_customer"),
                            ),
                            func=compute_unpaid_bills,
                        ),
                    ),
                )
            ),
            tool_names=frozenset(
                {"get_bills_for_customer", "send_payment_request", "resume_line"}
            ),
            system_only_tool_names=frozenset({"send_payment_request", "resume_line"}),
            automations=(
                # The policy lets one bill await payment at a time: the first is
                # requested as the node begins, unless its request is on the
                # customer's phone already.
                Automation(
                    condition=AndCondition(NodeEntryCondition(), first_bill_overdue),
                    computation_def=AutomationDefinition(
                        args=(
                            *_context_args("customer_id"),
                            *_input_args("unpaid_bills"),
                        ),
                        called_tool_names=frozenset({"send_payment_request"}),
                        func=build_payment_request,
                    ),
                ),
                # The node opens once the first bill's request is on the customer's
                # phone: on entry if the request was there already, or right after
                # the request above.
                Automation(
                    condition=OrCondition(
                        AndCondition(
                            NodeEntryCondition(),
                            InputCondition(
                                field_names=("unpaid_bills",),
                                check=first_bill_awaits_payment,
                            ),
                        ),
                        AndCondition(
                            ToolCallCondition(tool_name="send_payment_request"),
                            first_bill_overdue,
                        ),
                    ),
                    computation_def=AutomationDefinition(
                        args=_input_args("unpaid_bills"),
                        called_tool_names=frozenset(),
                        func=build_lift_opening,
                    ),
                ),
                # Each further bill is requested once the bills read back show it
                # first and Overdue: the one before it is then paid.
                Automation(
                    condition=StateCondition(
                        field_names=("bills_left",),
                        check=first_bill_is_overdue,
                        refire_policy=RefirePolicy.ON_CHANGE,
                    ),
                    computation_def=AutomationDefinition(
                        args=(
                            *_context_args("customer_id"),
                            *_state_args("bills_left"),
                        ),
                        called_tool_names=frozenset({"send_payment_request"}),
                        func=build_next_payment_request,
                    ),
                ),
                # The customer is told of each request as soon as it is sent. The
                # automation above runs first, so this one reads the request just sent.
                Automation(
                    condition=AndCondition(
                        ToolCallCondition(
                            tool_name="send_payment_request",
                            refire_policy=RefirePolicy.ON_WRITE,
                        ),
                        StateCondition(
                            field_names=("bills_left",), check=first_bill_is_overdue
                        ),
                    ),
                    computation_def=AutomationDefinition(
                        args=_state_args("bills_left"),
                        called_tool_names=frozenset(),
                        func=build_next_bill_opening,
                    ),
                ),
                # A bill still awaiting payment when the bills are read again was not
                # paid: the customer is told so after each such reading.
                Automation(
                    condition=AndCondition(
                        ToolCallCondition(
                            tool_name="get_bills_for_customer",
                            refire_policy=RefirePolicy.ON_WRITE,
                        ),
                        StateCondition(
                            field_names=("bills_left",),
                            check=first_bill_awaits_payment,
                        ),
                    ),
                    computation_def=AutomationDefinition(
                        args=_state_args("bills_left"),
                        called_tool_names=frozenset(),
                        func=build_unpaid_reply,
                    ),
                ),
                # A line suspended with nothing unpaid is resumed at once.
                Automation(
                    condition=AndCondition(
                        NodeEntryCondition(),
                        InputCondition(field_names=("unpaid_bills",), check=is_empty),
                    ),
                    computation_def=resume_line_def,
                ),
                Automation(
                    condition=StateCondition(
                        field_names=("bills_left",), check=is_empty
                    ),
                    computation_def=resume_line_def,
                ),
            ),
            completion_condition=ToolCallCondition(tool_name="resume_line"),
        ),
    )
    data_allowance = NodeSchema(
        shown_context_fields_def=shown_context_fields_def,
        procedure=TaskSchema(
            description="Add data to the line if it has used up its own",
            instructions=DATA_ALLOWANCE_INSTRUCTIONS,
            input_schema=DataAllowanceInput,
            state_schema=TaskStateSchema(
                fields=(
                    # Set on node entry from the input alone. Every problem passes
                    # through this node, and one that needs no mobile data completes
                    # it at once, with nothing looked up.
                    ComputedStateField[bool](
                        name="data_needed",
                        description="Whether the problem takes working mobile data.",
                        is_hidden=True,
                        computation_def=FunctionDefinition(
                            args=_input_args("call_kind"), func=needs_mobile_data
                        ),
                    ),
                    ComputedStateField[float](
                        name="refuel_price_per_gb",
                        description=(
                            "The price of 1 GB of added data on the line's plan, in "
                            "dollars."
                        ),
                        computation_def=FunctionDefinition(
                            args=(
                                *_context_args("plan_id"),
                                _tool_call_arg("get_details_by_id"),
                            ),
                            func=compute_refuel_price_per_gb,
                        ),
                    ),
                    ComputedStateField[DataUsage](
                        name="data_usage",
                        description="The line's data usage.",
                        computation_def=FunctionDefinition(
                            args=(
                                *_context_args("line_id"),
                                _tool_call_arg("get_data_usage"),
                            ),
                            func=compute_data_usage,
                        ),
                    ),
                    ComputedStateField[bool](
                        name="refuel_needed",
                        description=(
                            "Whether the line has used up its data and can still add "
                            "some."
                        ),
                        computation_def=FunctionDefinition(
                            args=_state_args("data_usage"), func=is_refuel_needed
                        ),
                    ),
                    ComputedStateField[bool](
                        name="refuel_exhausted",
                        description=(
                            "Whether the line has used up its data and has already "
                            "added all it may, so that only a human agent can help."
                        ),
                        computation_def=FunctionDefinition(
                            args=_state_args("data_usage"), func=is_refuel_exhausted
                        ),
                    ),
                    ComputedStateField[float](
                        name="max_refuel_gb",
                        description=(
                            "The most data, in GB, that the line can still add."
                        ),
                        computation_def=FunctionDefinition(
                            args=_state_args("data_usage"), func=get_refuelable_gb
                        ),
                    ),
                    StateField[float](
                        name="refuel_gb",
                        description=(
                            "How much data, in GB, the customer asks to add to the "
                            "line, exactly as they give it."
                        ),
                    ),
                    # A validation cannot read a computed field, so the cap is checked
                    # by a computed field of its own, whose failure refuses the record.
                    ComputedStateField[bool](
                        name="refuel_gb_allowed",
                        description="Whether the line may add the amount asked for.",
                        computation_def=FunctionDefinition(
                            args=_state_args("refuel_gb", "max_refuel_gb"),
                            func=compute_refuel_gb_allowed,
                        ),
                    ),
                    # For the nodes after: the customer is told of it as the
                    # phone checks open.
                    ComputedStateField[AddedData](
                        name="added_data",
                        description="The data added to the line, and what it cost.",
                        is_hidden=True,
                        computation_def=FunctionDefinition(
                            args=(_tool_call_arg("refuel_data"),),
                            func=compute_added_data,
                        ),
                    ),
                ),
            ),
            tool_names=DATA_AUTO_TOOL_NAMES,
            system_only_tool_names=DATA_AUTO_TOOL_NAMES,
            automations=(
                Automation(
                    condition=AndCondition(
                        NodeEntryCondition(),
                        InputCondition(
                            field_names=("call_kind",), check=needs_mobile_data
                        ),
                    ),
                    computation_def=AutomationDefinition(
                        args=_context_args("customer_id", "line_id", "plan_id"),
                        called_tool_names=frozenset(
                            {"get_details_by_id", "get_data_usage"}
                        ),
                        func=build_data_lookups,
                    ),
                ),
                # Sent once the line is out of data; the question also waits for
                # the price and the cap, which it states.
                Automation(
                    condition=StateCondition(
                        field_names=("refuel_needed",), check=is_true
                    ),
                    computation_def=AutomationDefinition(
                        args=(
                            *_input_args("call_kind", "further_problem"),
                            *_state_args(
                                "data_usage", "refuel_price_per_gb", "max_refuel_gb"
                            ),
                            *_context_args("line_suspended", "roaming_needed"),
                        ),
                        called_tool_names=frozenset(),
                        func=build_top_up_question,
                    ),
                ),
                Automation(
                    condition=StateCondition(
                        field_names=("refuel_gb_allowed",), check=is_true
                    ),
                    computation_def=AutomationDefinition(
                        args=(
                            *_context_args("customer_id", "line_id"),
                            *_state_args("refuel_gb"),
                        ),
                        called_tool_names=frozenset({"refuel_data"}),
                        func=build_refuel,
                    ),
                ),
            ),
            completion_condition=OrCondition(
                StateCondition(field_names=("data_needed",), check=is_false),
                StateCondition(field_names=("refuel_needed",), check=is_false),
                # The amount must be within the cap as well as recorded: an amount
                # recorded before the usage was read is checked only once it is read.
                AndCondition(
                    StateCondition(field_names=("refuel_gb_allowed",), check=is_true),
                    ToolCallCondition(tool_name="refuel_data"),
                ),
            ),
        ),
        promotion_def=PromotionDefinition(
            args=_state_args("added_data"), func=build_data_allowance_export
        ),
    )
    phone_checks = NodeSchema(
        shown_context_fields_def=shown_context_fields_def,
        procedure=TaskSchema(
            description="Have the customer run the checks on their phone",
            instructions=PHONE_CHECKS_INSTRUCTIONS,
            input_schema=PhoneChecksInput,
            state_schema=TaskStateSchema(
                fields=_PHONE_CHECK_FIELDS,
                field_seqs=tuple(
                    FieldSeq(field_names=frozenset({name}))
                    for name in _PHONE_CHECK_FIELD_NAMES
                ),
            ),
            # The node does nothing on the account: the intake already pulled it up,
            # and a lookup offered here is a detour from the checks.
            automations=(
                Automation(
                    condition=NodeEntryCondition(),
                    computation_def=AutomationDefinition(
                        args=(
                            *_input_args("call_kind", "occasion"),
                            *_context_args(
                                "line_suspended", "roaming_needed", "added_data"
                            ),
                        ),
                        called_tool_names=frozenset(),
                        func=build_checks_opening,
                    ),
                ),
                # The next check is asked for in a response with tool calls disabled:
                # prompted with the check's field shown and its update tool at hand, a
                # model may record the check before the customer reports it.
                Automation(
                    condition=OrCondition(
                        *(
                            AndCondition(
                                InputCondition(
                                    field_names=("call_kind",),
                                    check=_call_kind_is(kind),
                                ),
                                StateCondition(
                                    field_names=_phone_check_names(kind),
                                    check=has_next_check,
                                    refire_policy=RefirePolicy.ON_WRITE,
                                ),
                            )
                            for kind in CallKind
                        )
                    ),
                    computation_def=AutomationDefinition(
                        args=(
                            *_input_args("call_kind"),
                            *_context_args("customer_abroad"),
                            *_state_args(*_PHONE_CHECK_FIELD_NAMES),
                        ),
                        called_tool_names=frozenset(),
                        func=build_next_check_request,
                    ),
                ),
                # A SIM card the phone does not detect is reseated at once, and the
                # check run again: each record of the status that still shows it
                # missing asks for that, in place of the next check.
                Automation(
                    condition=StateCondition(
                        field_names=("network_status",),
                        check=is_sim_missing,
                        refire_policy=RefirePolicy.ON_WRITE,
                    ),
                    computation_def=AutomationDefinition(
                        called_tool_names=frozenset(), func=build_reseat_request
                    ),
                ),
                # The next check recorded with the status still showing the card
                # missing: the status after the reseat is still to be recorded.
                Automation(
                    condition=AndCondition(
                        StateCondition(
                            field_names=("network_status",), check=is_sim_missing
                        ),
                        StateCondition(
                            field_names=("apn_settings",),
                            refire_policy=RefirePolicy.ON_WRITE,
                        ),
                    ),
                    computation_def=AutomationDefinition(
                        called_tool_names=frozenset(),
                        func=build_reseat_record_reminder,
                    ),
                ),
            ),
            # A locked SIM card ends the checks: only a human agent can unlock it.
            # A missing one keeps them open until it is detected.
            completion_condition=OrCondition(
                sim_is_locked,
                *(
                    AndCondition(
                        InputCondition(
                            field_names=("call_kind",), check=_call_kind_is(kind)
                        ),
                        StateCondition(field_names=_phone_check_names(kind)),
                        sim_is_active,
                    )
                    for kind in CallKind
                ),
            ),
        ),
        promotion_def=PromotionDefinition(
            args=_state_args(*PhoneChecksExport.model_fields),
            func=build_phone_checks_export,
        ),
    )
    mms_checks = NodeSchema(
        shown_context_fields_def=shown_context_fields_def,
        procedure=TaskSchema(
            description="Have the customer run the checks on their messaging app",
            # A continuation of the phone checks, so the same instructions apply.
            instructions=PHONE_CHECKS_INSTRUCTIONS,
            input_schema=MmsChecksInput,
            state_schema=TaskStateSchema(
                fields=_MMS_CHECK_FIELDS,
                field_seqs=tuple(
                    FieldSeq(field_names=frozenset({name}))
                    for name in _MMS_CHECK_FIELD_NAMES
                ),
            ),
            automations=(
                # The first check is asked for as the node begins: to the customer,
                # the checks simply go on.
                Automation(
                    condition=OrCondition(
                        NodeEntryCondition(),
                        StateCondition(
                            field_names=_MMS_CHECK_FIELD_NAMES,
                            check=has_next_check,
                            refire_policy=RefirePolicy.ON_WRITE,
                        ),
                    ),
                    computation_def=AutomationDefinition(
                        args=(
                            *_input_args("call_kind"),
                            *_context_args(
                                "customer_abroad", "network_mode_preference"
                            ),
                            *_state_args(*_MMS_CHECK_FIELD_NAMES),
                        ),
                        called_tool_names=frozenset(),
                        func=build_next_mms_check_request,
                    ),
                ),
            ),
            completion_condition=StateCondition(field_names=_MMS_CHECK_FIELD_NAMES),
        ),
        promotion_def=PromotionDefinition(
            args=_state_args(*MmsChecksExport.model_fields),
            func=build_mms_checks_export,
        ),
    )
    fix = NodeSchema(
        shown_context_fields_def=shown_context_fields_def,
        procedure=TaskSchema(
            description="Fix the customer's phone and verify the problem is solved",
            instructions=FIX_INSTRUCTIONS,
            input_schema=FixInput,
            # One record per response: each recorded step is answered by the request
            # for the next, so a response recording two steps would have the second
            # one skipped, never asked for.
            llm=LLMConfigOverride(
                settings=OpenRouterModelSettings(parallel_tool_calls=False)
            ),
            state_schema=TaskStateSchema(
                fields=(
                    StateField[str](
                        name="done_step",
                        description=(
                            "The fix step the customer has just performed, the one "
                            "last asked for, named by its phone action and arguments. "
                            "A step is performed once the customer replies to the "
                            "request for it with what their phone showed, or says "
                            "they ran it, however unsure they sound, or says the "
                            "phone is already as the step leaves it. Recorded only "
                            "from that reply, one step per reply."
                        ),
                    ),
                    ComputedStateField[int](
                        name="steps_done",
                        description="How many fix steps the customer has performed.",
                        computation_def=FunctionDefinition(
                            args=(*_input_args("fix_steps"), *_state_args("done_step")),
                            func=count_steps_done,
                        ),
                    ),
                    StateField[VerificationReport](
                        name="report",
                        description=(
                            "What the verification action showed, exactly as the "
                            "customer reported it, a result that looks bad just the "
                            "same. Recorded only once you are told that the "
                            "verification is due, from what the customer reports of "
                            "it: what their phone shows after an earlier fix step is "
                            "not it."
                        ),
                    ),
                    # Computed, not judged by the model: the policy's rule of what
                    # counts as solved, applied to the report.
                    ComputedStateField[bool](
                        name="solved",
                        description=(
                            "Whether what the verification showed means the problem "
                            "is solved."
                        ),
                        computation_def=FunctionDefinition(
                            args=(*_state_args("report"), *_input_args("call_kind")),
                            func=is_solved,
                        ),
                    ),
                )
            ),
            automations=(
                Automation(
                    condition=NodeEntryCondition(),
                    computation_def=AutomationDefinition(
                        args=(
                            *_input_args(
                                "call_kind", "fix_steps", "done_on_account", "rerun"
                            ),
                            *_context_args("line_suspended"),
                        ),
                        called_tool_names=frozenset(),
                        func=build_fix_opening,
                    ),
                ),
                # Recording a step already recorded asks for nothing new. A report
                # recorded with the last step (from a status bar that shows the signal
                # back) completes the node, so the next node opens and nothing is
                # asked for.
                Automation(
                    condition=AndCondition(
                        StateCondition(
                            field_names=("steps_done",),
                            refire_policy=RefirePolicy.ON_CHANGE,
                        ),
                        StateCondition(field_names=("report",), check=is_unset),
                    ),
                    computation_def=AutomationDefinition(
                        args=(
                            *_input_args("call_kind", "fix_steps"),
                            *_state_args("steps_done"),
                        ),
                        called_tool_names=frozenset(),
                        func=build_next_step_request,
                    ),
                ),
            ),
            completion_condition=StateCondition(field_names=("solved",)),
        ),
    )
    close = NodeSchema(
        shown_context_fields_def=shown_context_fields_def,
        procedure=TaskSchema(
            description="Close the conversation",
            instructions=CLOSE_INSTRUCTIONS,
            input_schema=CloseInput,
            state_schema=TaskStateSchema(
                fields=(
                    StateField[CallKind](
                        name="remaining_problem",
                        description=(
                            "A problem the customer still has on this phone, as they "
                            "describe it in reply to your message that opened this "
                            "task: another one than the problem just solved, or that "
                            "very problem if they say it is still there. A problem "
                            "they brought up earlier is recorded once that reply "
                            "confirms they want it looked into. It stays unset "
                            "otherwise: the conversation simply ends here."
                        ),
                    ),
                    # What the edges branch on: an edge's condition reads the state
                    # or the input, never both.
                    ComputedStateField[bool](
                        name="same_problem",
                        description=(
                            "Whether the problem the customer still has is the one "
                            "just solved."
                        ),
                        is_hidden=True,
                        computation_def=FunctionDefinition(
                            args=(
                                *_state_args("remaining_problem"),
                                *_input_args("call_kind"),
                            ),
                            func=is_same_problem,
                        ),
                    ),
                ),
                validations=(
                    ValidationDefinition(
                        args=(
                            *_state_args("remaining_problem"),
                            *_input_args("call_kind", "rerun"),
                        ),
                        func=check_remaining_problem,
                    ),
                ),
            ),
            automations=(
                Automation(
                    condition=NodeEntryCondition(),
                    computation_def=AutomationDefinition(
                        args=_input_args(
                            "call_kind",
                            "verification_action",
                            "done_on_account",
                            "done_on_phone",
                            "rerun",
                        ),
                        called_tool_names=frozenset(),
                        func=build_close_opening,
                    ),
                ),
            ),
            completion_condition=problem_remains,
        ),
    )
    transfer = NodeSchema(
        shown_context_fields_def=shown_context_fields_def,
        procedure=TaskSchema(
            description="Transfer the customer to a human agent",
            instructions=TRANSFER_INSTRUCTIONS,
            input_schema=TransferInput,
            tool_names=frozenset({TRANSFER_TOOL_NAME}),
            system_only_tool_names=frozenset({TRANSFER_TOOL_NAME}),
            automations=(
                Automation(
                    condition=NodeEntryCondition(),
                    computation_def=AutomationDefinition(
                        args=_input_args("summary"),
                        called_tool_names=frozenset({TRANSFER_TOOL_NAME}),
                        func=build_transfer_call,
                    ),
                ),
                Automation(
                    condition=ToolCallCondition(tool_name=TRANSFER_TOOL_NAME),
                    computation_def=AutomationDefinition(
                        args=_input_args("reason"),
                        called_tool_names=frozenset(),
                        func=build_transfer_reply,
                    ),
                ),
            ),
        ),
    )

    def is_suspension_liftable(
        line_suspended: object, suspension_unliftable: object
    ) -> bool:
        return line_suspended is True and suspension_unliftable is False

    def solved_is(*, expected: bool) -> StateCondition:
        def check(solved: object) -> bool:
            return solved is expected

        return StateCondition(field_names=("solved",), check=check)

    fix_account_args = (
        *_input_args("call_kind"),
        *_context_args(
            "customer_abroad", "line_suspended", "roaming_needed", "added_data"
        ),
    )
    transfer_context_args = (
        *_context_args("customer_id", "line_id", "line_suspended", "roaming_needed"),
        *_input_args("call_kind"),
    )

    return RootGraphSchema(
        state_schema=GraphStateSchema(
            fields=(
                *(
                    _build_graph_field(intake_state_schema.field_by_name[name])
                    for name in IntakeExport.model_fields
                ),
                StateField[AddedData](
                    name="added_data",
                    description="The data added to the line, and what it cost.",
                ),
                *_ALL_PHONE_CHECK_FIELDS,
            )
        ),
        agent_role_description=AGENT_ROLE_DESCRIPTION,
        objective_description=OBJECTIVE_DESCRIPTION,
        background_description=BACKGROUND_DESCRIPTION,
        node_schemas=(
            intake,
            lift_suspension,
            data_allowance,
            phone_checks,
            mms_checks,
            fix,
            close,
            transfer,
        ),
        tool_schemas=select_tool_schemas(tool_schemas, AGENT_TOOL_NAMES),
        edge_schemas=(
            # A suspension that cannot be lifted is all the account needs to show:
            # the customer is transferred before being asked for anything else.
            EdgeSchema(
                source=intake,
                target=transfer,
                condition=StateCondition(
                    field_names=("suspension_unliftable",), check=is_true
                ),
                input_computation_def=InputComputationDefinition(
                    args=_state_args(
                        "customer_id", "line_id", "call_kind", "line", "unpaid_bills"
                    ),
                    func=build_contract_end_transfer_input,
                ),
            ),
            EdgeSchema(
                source=intake,
                target=lift_suspension,
                condition=StateCondition(
                    field_names=("line_suspended", "suspension_unliftable"),
                    check=is_suspension_liftable,
                ),
                input_computation_def=InputComputationDefinition(
                    args=_state_args("unpaid_bills"),
                    func=build_lift_suspension_input,
                ),
            ),
            EdgeSchema(
                source=intake,
                target=data_allowance,
                condition=StateCondition(
                    field_names=("line_suspended",), check=is_false
                ),
                input_computation_def=InputComputationDefinition(
                    args=_state_args("call_kind"), func=build_data_allowance_input
                ),
            ),
            EdgeSchema(
                source=lift_suspension,
                target=data_allowance,
                input_computation_def=InputComputationDefinition(
                    args=_context_args("call_kind"), func=build_data_allowance_input
                ),
            ),
            # A line out of data that has added all it may stays without mobile
            # data, whatever is done on the phone: the customer is transferred
            # before being asked for a single check.
            EdgeSchema(
                source=data_allowance,
                target=transfer,
                condition=StateCondition(
                    field_names=("refuel_exhausted",), check=is_true
                ),
                input_computation_def=InputComputationDefinition(
                    args=(*transfer_context_args, *_state_args("data_usage")),
                    func=build_data_cap_transfer_input,
                ),
            ),
            # Every other line goes on to the phone checks: one whose problem needs
            # no mobile data, or one with data left or added.
            EdgeSchema(
                source=data_allowance,
                target=phone_checks,
                condition=OrCondition(
                    StateCondition(field_names=("data_needed",), check=is_false),
                    StateCondition(field_names=("refuel_exhausted",), check=is_false),
                ),
                input_computation_def=InputComputationDefinition(
                    args=_input_args("call_kind", "further_problem"),
                    func=build_phone_checks_input_after_data_allowance,
                ),
            ),
            EdgeSchema(
                source=phone_checks,
                target=transfer,
                condition=sim_is_locked,
                input_computation_def=InputComputationDefinition(
                    args=(*transfer_context_args, *_state_args("network_status")),
                    func=build_locked_sim_transfer_input,
                ),
            ),
            EdgeSchema(
                source=phone_checks,
                target=mms_checks,
                condition=AndCondition(
                    sim_is_active,
                    InputCondition(
                        field_names=("call_kind",), check=_call_kind_is(CallKind.MMS)
                    ),
                ),
                input_computation_def=InputComputationDefinition(
                    args=_input_args("call_kind"), func=build_mms_checks_input
                ),
            ),
            EdgeSchema(
                source=phone_checks,
                target=fix,
                # The fix's input is built from the APN settings.
                condition=AndCondition(
                    sim_is_active,
                    StateCondition(field_names=("apn_settings",)),
                    InputCondition(
                        field_names=("call_kind",),
                        check=_call_kind_is(CallKind.NO_SERVICE, CallKind.MOBILE_DATA),
                    ),
                ),
                # The phone checks hold no check of the messaging app: a call that
                # goes straight from them to the fix node made none.
                input_computation_def=InputComputationDefinition(
                    args=(*_state_args(*_PHONE_CHECK_FIELD_NAMES), *fix_account_args),
                    func=partial(
                        build_fix_input,
                        wifi_calling_on=UNDEFINED,
                        messaging_permissions=UNDEFINED,
                    ),
                ),
            ),
            EdgeSchema(
                source=mms_checks,
                target=fix,
                input_computation_def=InputComputationDefinition(
                    args=(
                        *_context_args(*_PHONE_CHECK_FIELD_NAMES),
                        *_state_args(*_MMS_CHECK_FIELD_NAMES),
                        *fix_account_args,
                    ),
                    func=build_fix_input_after_mms_checks,
                ),
            ),
            EdgeSchema(
                source=fix,
                target=close,
                condition=solved_is(expected=True),
                input_computation_def=InputComputationDefinition(
                    args=_input_args(
                        "call_kind", "done_on_account", "fix_steps", "rerun"
                    ),
                    func=build_close_input,
                ),
            ),
            EdgeSchema(
                source=fix,
                target=phone_checks,
                condition=solved_is(expected=False),
                max_traversals=1,
                # The problem from the fix's input: after the close, it can be a
                # further one, not the one called about.
                input_computation_def=InputComputationDefinition(
                    args=_input_args("call_kind"),
                    func=partial(
                        build_phone_checks_input, occasion=ChecksOccasion.REPEAT
                    ),
                ),
            ),
            EdgeSchema(
                source=fix,
                target=transfer,
                condition=AndCondition(
                    solved_is(expected=False), MaxTraversalsCondition()
                ),
                input_computation_def=InputComputationDefinition(
                    args=(
                        *_context_args("customer_id", "line_id"),
                        *_input_args("call_kind", "done_on_account", "fix_steps"),
                    ),
                    func=build_unsolved_transfer_input,
                ),
            ),
            # If the customer says the problem just solved is still there, the fix
            # node reruns its verification and nothing else, and judges the result as
            # it did the first time.
            EdgeSchema(
                source=close,
                target=fix,
                condition=StateCondition(field_names=("same_problem",), check=is_true),
                max_traversals=1,
                input_computation_def=InputComputationDefinition(
                    args=_input_args("call_kind", "done_on_account"),
                    func=build_rerun_fix_input,
                ),
            ),
            # A further problem starts where the first did once the line was in
            # service: at the line's data, then the checks for it.
            EdgeSchema(
                source=close,
                target=data_allowance,
                condition=StateCondition(field_names=("same_problem",), check=is_false),
                max_traversals=1,
                input_computation_def=InputComputationDefinition(
                    args=_state_args("remaining_problem"),
                    func=build_further_data_allowance_input,
                ),
            ),
            EdgeSchema(
                source=close,
                target=transfer,
                condition=AndCondition(problem_remains, MaxTraversalsCondition()),
                input_computation_def=InputComputationDefinition(
                    args=(
                        *_context_args("customer_id", "line_id"),
                        *_input_args("call_kind", "done_on_account"),
                        *_state_args("remaining_problem"),
                    ),
                    func=build_remaining_problem_transfer_input,
                ),
            ),
        ),
    )
