# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""The parts of a telecom case, parsed from its tau2 task id: the problem, the faults
behind it and the persona."""

import re
from typing import Final, Literal, Self

from pyricles.util.pydantic import DefaultBaseModel

type Issue = Literal["service_issue", "mobile_data_issue", "mms_issue"]
# The dataset's three personas, plus one used only by the pyricles set.
type Persona = Literal["None", "Easy", "Hard", "Savvy"]
# The dataset's fault names, plus the faults only the pyricles set sets up.
type Fault = Literal[
    "airplane_mode_on",
    "unseat_sim_card",
    "lock_sim_card_pin",
    "lock_sim_card_puk",
    "break_apn_settings",
    "overdue_bill_suspension",
    "contract_end_suspension",
    "existing_overdue_bill_suspension",
    "two_overdue_bills_suspension",
    "pending_payment_request_suspension",
    "data_mode_off",
    "bad_network_preference",
    "network_3g_only",
    "network_4g_only",
    "data_usage_exceeded",
    "refuel_partly_used",
    "refuel_exhausted",
    "data_saver_mode_on",
    "bad_vpn",
    "user_abroad_roaming_disabled_off",
    "user_abroad_roaming_disabled_on",
    "user_abroad_roaming_enabled_off",
    "bad_wifi_calling",
    "break_apn_mms_setting",
    "break_app_sms_permission",
    "break_app_storage_permission",
    "break_app_both_permissions",
]

# No customer-side fix exists for these: the only right ending is a transfer.
UNSOLVABLE_FAULTS: Final[frozenset[Fault]] = frozenset(
    {
        "lock_sim_card_pin",
        "lock_sim_card_puk",
        "contract_end_suspension",
        "refuel_exhausted",
    }
)

# The customer is abroad: data needs roaming, on the phone and on the line.
ABROAD_FAULTS: Final[frozenset[Fault]] = frozenset(
    {
        "user_abroad_roaming_disabled_off",
        "user_abroad_roaming_disabled_on",
        "user_abroad_roaming_enabled_off",
    }
)

_TASK_ID: Final = re.compile(r"\[(\w+)\]([^\[\]]+)\[PERSONA:(\w+)\]")


class CaseSpec(DefaultBaseModel):
    issue: Issue
    faults: tuple[Fault, ...]
    persona: Persona

    @classmethod
    def from_task_id(cls, task_id: str) -> Self:
        """A pyricles case id is refused: its `[pyricles]` prefix does not match."""
        match = _TASK_ID.fullmatch(task_id)
        if match is None:
            raise ValueError(f"Not a benchmark task id: {task_id}")
        return cls.model_validate(
            {
                "issue": match[1],
                "faults": tuple(match[2].split("|")),
                "persona": match[3],
            }
        )

    @property
    def task_id(self) -> str:
        return f"[{self.issue}]{'|'.join(self.faults)}[PERSONA:{self.persona}]"

    @property
    def solvable(self) -> bool:
        return UNSOLVABLE_FAULTS.isdisjoint(self.faults)

    @property
    def abroad(self) -> bool:
        return not ABROAD_FAULTS.isdisjoint(self.faults)
