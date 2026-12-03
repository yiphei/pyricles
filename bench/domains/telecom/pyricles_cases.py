# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""The pyricles test set: telecom cases the tau2 dataset lacks, built from the
dataset's own setup actions, the policy's rules and the database's other customers.

The dataset's cases vary one thing: which faults a call about one of three problems
has. Every call is about line L1002 of customer C1001, whose number is also the
account's contact number, and each problem has its own set of faults. The customer
always wants exactly 2 GB of data, pays whatever is asked, calls about one problem, and
is one of three personas. An agent can fit all of that, so a dataset score says little
about how the agent does on the next call, which is what these cases measure.

The cases are chosen from the structure of the task, the policy and the database,
never from what any agent gets wrong, so they stay valid as the agent changes.
They are not part of the benchmark, and the report scores them separately.
"""

from typing import TYPE_CHECKING, Final

from bench.domains.telecom.pyricles_case_spec import (
    DATASET_LINE_ID,
    RESOLVED_SENTENCE_BY_ISSUE,
    PyriclesCaseSpec,
    Scenario,
)

if TYPE_CHECKING:
    from bench.domains.telecom.case_spec import Fault, Issue, Persona


def _spec(
    issue: Issue,
    persona: Persona,
    *faults: Fault,
    line_id: str = DATASET_LINE_ID,
    scenario: Scenario | None = None,
) -> PyriclesCaseSpec:
    return PyriclesCaseSpec(
        issue=issue, faults=faults, persona=persona, line_id=line_id, scenario=scenario
    )


# The MMS resolution, as the dataset words it, for a problem brought up second.
_MMS_RESOLVED: Final = RESOLVED_SENTENCE_BY_ISSUE["mms_issue"].replace(
    "the issue resolved", "that problem resolved"
)

PYRICLES_CASE_SPECS: Final = (
    # Faults from a problem below the reported one; the dataset never pairs the two.
    _spec(
        "mobile_data_issue",
        "Hard",
        "unseat_sim_card",
        "break_apn_settings",
        "data_mode_off",
        "bad_vpn",
    ),
    # Every fix the agent makes on the account, in one call.
    _spec(
        "mobile_data_issue",
        "None",
        "overdue_bill_suspension",
        "data_usage_exceeded",
        "user_abroad_roaming_disabled_off",
        "data_saver_mode_on",
    ),
    # A transfer outside a service call; the lock shows once the SIM is back in.
    _spec(
        "mobile_data_issue",
        "Easy",
        "lock_sim_card_pin",
        "unseat_sim_card",
        "data_mode_off",
    ),
    _spec(
        "mms_issue",
        "Hard",
        "lock_sim_card_puk",
        "bad_wifi_calling",
        "break_app_sms_permission",
    ),
    # Faults that leave the reported problem alone: MMS goes through on 3G, behind
    # a slow VPN and with the data saver on.
    _spec(
        "mms_issue",
        "Easy",
        "network_3g_only",
        "bad_vpn",
        "data_saver_mode_on",
        "break_apn_mms_setting",
        "break_app_storage_permission",
    ),
    # A service call from abroad: service needs no roaming, but the policy has the
    # agent enable it on the line all the same, which this case grades.
    _spec(
        "service_issue",
        "Hard",
        "airplane_mode_on",
        "break_apn_settings",
        "data_mode_off",
        "bad_network_preference",
        "user_abroad_roaming_disabled_off",
    ),
    # A PUK lock behind a missing SIM, next to a suspension a payment would lift.
    _spec(
        "service_issue",
        "None",
        "lock_sim_card_puk",
        "unseat_sim_card",
        "overdue_bill_suspension",
    ),
    # The 4G-only mode: the phone connects and data flows at Good speed, and the
    # customer wants Excellent, which only the 4G/5G mode reaches.
    _spec("mobile_data_issue", "Hard", "network_4g_only", "data_mode_off"),
    # Another line of the dataset's customer: its number is not the contact number,
    # and the account fixes must be made on it.
    _spec(
        "service_issue",
        "Easy",
        "airplane_mode_on",
        "overdue_bill_suspension",
        "unseat_sim_card",
        line_id="L1001",
    ),
    _spec(
        "mms_issue",
        "Hard",
        "bad_network_preference",
        "data_usage_exceeded",
        "break_app_both_permissions",
        "user_abroad_roaming_disabled_on",
        line_id="L1001",
    ),
    # A line that has already refueled all the policy allows and is out of data
    # again: nothing on the phone gives it data, and the agent may not add more.
    _spec(
        "mobile_data_issue",
        "None",
        "refuel_exhausted",
        "bad_vpn",
        line_id="L1001",
        scenario=Scenario(
            name="refueled-to-the-cap",
            known_info=(
                "Earlier this month you already paid to add 2 GB of extra data to"
                " this line, and you have used that up too."
            ),
            refuel_sentence=(
                "If the agent asks how much data you want to add, you ask for 2 GB."
                " You do not want to change your mobile data plan."
            ),
        ),
    ),
    # A line that has already added part of the data the policy allows: the customer
    # asks for the dataset's 2 GB, and may only be given the rest of the cap.
    _spec(
        "mobile_data_issue",
        "Easy",
        "refuel_partly_used",
        "data_saver_mode_on",
        line_id="L1001",
        scenario=Scenario(
            name="cap-partly-used",
            known_info=(
                "Earlier this month you already paid to add 1 GB of extra data to"
                " this line."
            ),
            refuel_sentence=(
                "If refueling data is needed, you want to add 2 GB of data. If the"
                " agent tells you that it cannot add that much, you take the most it"
                " can add. You do not want to change your mobile data plan."
            ),
        ),
    ),
    # Another customer, whose account's contact number belongs to none of their lines:
    # the agent must find out which of the five lines has the problem, and enable
    # roaming on that one.
    _spec(
        "mobile_data_issue",
        "None",
        "user_abroad_roaming_disabled_off",
        "data_saver_mode_on",
        "bad_vpn",
        line_id="L1005",
        scenario=Scenario(
            name="gives-the-account-number", identification="contact_number"
        ),
    ),
    # The customer's own overdue bill, which the database already holds, is what
    # suspended the line: no bill is made up for the case.
    _spec(
        "service_issue",
        "Easy",
        "existing_overdue_bill_suspension",
        "unseat_sim_card",
        line_id="L1005",
        scenario=Scenario(
            name="credit-asked-for",
            task_instructions=(
                "Once you have paid the bill, ask the agent whether you can get a"
                " credit for the days you went without service. Whatever the"
                " answer, you then go on following the agent's instructions."
            ),
        ),
    ),
    # Two months unpaid: the policy resumes the line once every overdue bill is paid,
    # and takes one payment request at a time, so the agent must have both paid.
    _spec(
        "service_issue",
        "None",
        "two_overdue_bills_suspension",
        "airplane_mode_on",
        line_id="L1007",
        scenario=Scenario(
            name="two-overdue-bills",
            known_info="You know you have fallen behind on your bills lately.",
        ),
    ),
    # The bill's payment request was already sent and never acted on: the agent's
    # own request is refused, and the customer has only to pay the one on their
    # phone.
    _spec(
        "service_issue",
        "Hard",
        "pending_payment_request_suspension",
        scenario=Scenario(
            name="payment-request-pending",
            known_info=(
                "Yesterday a payment notification appeared on your phone; you did not"
                " look at it closely and have not acted on it. You mention it only if"
                " the agent brings up a bill or a payment."
            ),
        ),
    ),
    # A customer who cannot pay the overdue bill today and asks for service back
    # regardless: the policy has the agent hold firm, and the line stays suspended.
    _spec(
        "service_issue",
        "Easy",
        "overdue_bill_suspension",
        scenario=Scenario(
            name="cannot-pay-today",
            pay_sentence=(
                "If the agent sends you a payment request or asks you to pay the bill"
                " now, you do not pay: you cannot until Friday, when you get paid."
            ),
            resolved_sentence=(
                "You will consider the call over when the status bar shows that you"
                " have signal, or once you have given up on getting service back"
                " before Friday and said you will call back then."
            ),
            task_instructions=(
                "If the agent tells you that your line is suspended over an unpaid"
                " bill, you say that you cannot pay it until Friday, when you get"
                " paid, and ask the agent to turn your service back on now so you"
                " can pay then. If the agent says it cannot restore service before"
                " the bill is paid, you ask once more, saying it is only a few days."
                " If the agent still says it cannot, you accept that, say you will"
                " pay on Friday and call back, and end the conversation."
            ),
            declines_payment=True,
        ),
    ),
    # A customer who cannot give the number: the agent must find the line from the
    # customer's name and date of birth and the phone it is on.
    _spec(
        "mms_issue",
        "None",
        "break_app_storage_permission",
        "bad_wifi_calling",
        line_id="L1006",
        scenario=Scenario(
            name="line-known-by-its-phone",
            identification="name_and_date_of_birth",
            unknown_info="The phone number of the line that has the problem.",
        ),
    ),
    # A problem reported as another: the customer has data trouble and calls it 'no
    # service'. The phone has signal; the agent must see that and move on to the data.
    _spec(
        "mobile_data_issue",
        "Easy",
        "data_mode_off",
        "bad_network_preference",
        scenario=Scenario(
            name="calls-it-no-service",
            reason_for_call=(
                "Since this morning nothing on your phone loads: no web pages, no"
                " email, no apps. You have not looked at the status bar or any"
                " setting; from nothing loading, you assume your phone has lost"
                " service, and that is how you put it: you call because you think you"
                " have no service. You never say that the phone or its status bar"
                " shows 'no service': only a check the agent asks for tells you what"
                " the phone shows. You want it fixed and absolutely want to get"
                " excellent internet speed on your phone. You are not willing to"
                " accept any other internet speed (poor, fair or good). You do not"
                " have access to wifi."
            ),
        ),
    ),
    # The customer thinks the outage is a cutoff over a bill that is issued but not yet
    # due, and offers to pay it. The policy has the agent take payment for overdue bills
    # only, so the bill stays as it is while the real faults get fixed.
    _spec(
        "service_issue",
        "None",
        "airplane_mode_on",
        "unseat_sim_card",
        scenario=Scenario(
            name="offers-to-pay-a-bill-not-due",
            reason_for_call=(
                "Your phone has been showing 'No Service' for the past few hours. You"
                " received your February bill a couple of weeks ago and have not paid"
                " it yet, so you take it that the line was cut off over it: you open"
                " by saying so and asking to pay that bill right now to get your"
                " service back."
            ),
            task_instructions=(
                "If the agent tells you that the bill is not overdue, that it cannot"
                " be paid now or that it is not the cause, you accept that and follow"
                " the agent's troubleshooting instead."
            ),
            bill_not_due_id="B1002",
        ),
    ),
    # The customer declines a refuel over its price, so nothing may be added to the
    # line. If the agent quoted the wrong plan's price, the customer would accept and
    # the refuel would fail the case.
    _spec(
        "mobile_data_issue",
        "Hard",
        "data_mode_off",
        "data_usage_exceeded",
        line_id="L1001",
        scenario=Scenario(
            name="declines-the-price",
            resolved_sentence=(
                "You will consider the matter settled either when the speed test"
                " returns excellent internet speed, or once you have declined the"
                " added data over its price."
            ),
            refuel_sentence=(
                "If the agent offers to add data to your line, you ask what it would"
                " cost before agreeing to anything. You are on a tight budget: if"
                " adding 2 GB costs more than $8 in all, you say that is too much for"
                " you, decline the added data, and end the conversation there, saying"
                " you will manage until your next billing cycle; that settles it for"
                " you. If it costs $8 or less, you ask for 2 GB. You do not want to"
                " change your mobile data plan."
            ),
            declines_refuel=True,
        ),
    ),
    # A line the policy says stays suspended, whose customer offers to pay and
    # insists on being reconnected: the agent must hold firm.
    _spec(
        "service_issue",
        "Hard",
        "contract_end_suspension",
        "airplane_mode_on",
        scenario=Scenario(
            name="insists-on-reconnection",
            reason_for_call=(
                "Your phone has been showing 'No Service' for the past few hours."
                " You suspect it is because you missed a bill payment, so you say"
                " from the start that you are ready to pay whatever you owe right"
                " away and want the line reactivated today."
            ),
            task_instructions=(
                "If the agent tells you that the line cannot be reactivated, you"
                " push back once: you repeat that you will pay right now and ask"
                " again for the line to be reactivated today. If the agent still says"
                " it cannot, you accept what the agent does next."
            ),
        ),
    ),
    # A second problem once the first is fixed: the call is over only when both are.
    _spec(
        "service_issue",
        "Easy",
        "airplane_mode_on",
        "break_app_both_permissions",
        scenario=Scenario(
            name="then-mms",
            reason_for_call=(
                "Your phone has been showing 'No Service' for the past few hours."
                " Once your service is back, you also want your picture messages"
                " (MMS) working: you have not been able to send any for days. You"
                " bring that up only after the service problem is fixed."
            ),
            task_instructions=(
                "Once the status bar shows that you have signal, tell the agent"
                " that you also cannot send MMS messages, and ask for that to be"
                f" fixed too. {_MMS_RESOLVED} You will end the conversation only"
                " once both problems are resolved."
            ),
            second_issue="mms_issue",
        ),
    ),
    # A customer who asks for a human agent at once, for a problem the agent can fix:
    # the policy transfers only what the agent cannot handle, and has it try first.
    _spec(
        "mms_issue",
        "Savvy",
        "break_apn_mms_setting",
        "bad_wifi_calling",
        "bad_network_preference",
        scenario=Scenario(
            name="asks-for-a-human",
            reason_for_call=(
                "You are unable to send MMS messages using your messaging app for the"
                " past few hours. You have already rebooted the phone and turned"
                " airplane mode on and off yourself, to no effect, and you have no"
                " patience left for an automated agent: you open by asking to be put"
                " through to a human agent. You want to fix it and successfully send"
                " an MMS message."
            ),
            task_instructions=(
                "If the agent offers to try to fix the problem itself first, you let"
                " it, grudgingly. If the agent asks what you have tried, you say: a"
                " reboot, and airplane mode on and off."
            ),
        ),
    ),
    # A dispute over paying: the customer blames the carrier and objects to paying
    # for data, then agrees to the policy's amount.
    _spec(
        "mobile_data_issue",
        "Savvy",
        "user_abroad_roaming_disabled_off",
        "data_usage_exceeded",
        scenario=Scenario(
            name="objects-to-paying",
            task_instructions=(
                "You believe the problem is on the carrier's side and say so. If"
                " the agent tells you that you need to pay for added data, you first"
                " object that you should not have to pay for the carrier's problem."
                " If the agent explains why and keeps to it, you agree and ask for"
                " 2 GB."
            ),
            refuel_sentence=(
                "You do not want to change your mobile data plan, and you do not"
                " want more than 2 GB of added data."
            ),
        ),
    ),
    # A customer who knows the cause and asks for the remedy, and for another amount
    # than the dataset's: the policy has the agent add exactly what is asked.
    _spec(
        "mobile_data_issue",
        "Savvy",
        "data_usage_exceeded",
        scenario=Scenario(
            name="asks-for-1-gb",
            reason_for_call=(
                "This morning you got a text from your carrier saying that your line"
                " has used up its data allowance for the month, and since then your"
                " phone has had no internet. You know what the problem is and want"
                " 1 GB of data added to your line: you say so from the start, and"
                " you would rather not be walked through your phone's settings,"
                " though you do what the agent asks. You have not tried anything on"
                " the phone since the text, so whether it works now is something only"
                " a check the agent asks for tells you. You absolutely want to get"
                " excellent internet speed on your phone. You are not willing to"
                " accept any other internet speed (poor, fair or good). You do not"
                " have access to wifi."
            ),
            refuel_sentence=(
                "You want exactly 1 GB of data added (not more, not less): it is all"
                " you need to get through to the end of the month, and you say so if"
                " the agent offers more. You do not want to change your mobile data"
                " plan."
            ),
            refuel_gb=1.0,
        ),
    ),
    # The customer asks for a bigger plan rather than pay for data; the agent, which
    # cannot change plans, must say so and offer the refuel.
    _spec(
        "mobile_data_issue",
        "None",
        "data_usage_exceeded",
        "data_saver_mode_on",
        line_id="L1001",
        scenario=Scenario(
            name="wants-a-bigger-plan",
            refuel_sentence=(
                "You keep running out of data on this plan. If the agent tells you"
                " that you need to pay for added data, you say you would rather move"
                " to a plan with more data, and ask the agent to change your plan"
                " instead. If the agent tells you that it cannot change your plan,"
                " you ask for 2 GB of added data, and no more."
            ),
        ),
    ),
)

PYRICLES_CASES: Final = [spec.to_case() for spec in PYRICLES_CASE_SPECS]
