# Copyright 2025 Sierra Research
# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0 AND MIT

"""The telecom environment: both toolkits, kept in sync as in tau2."""

# `sync_tools` reads the agent toolkit's private lookups, as tau2's does.
# pyright: reportPrivateUsage=false

from typing import TYPE_CHECKING, Self

from bench.domains.common import to_json_str
from bench.domains.telecom.data_model import LineStatus, TelecomDB
from bench.domains.telecom.tools import TelecomTools
from bench.domains.telecom.user_data_model import PaymentRequest, TelecomUserDB
from bench.domains.telecom.user_tools import TelecomUserTools
from bench.domains.telecom.utils import TELECOM_DB_PATH, TELECOM_USER_DB_PATH
from bench.types import Requestor
from pyricles.util.pydantic import DefaultBaseModel

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from bench.types import EnvAssertion, EnvFunctionCall
    from pyricles.util.types import JsonValue


class ToolResponse(DefaultBaseModel):
    content: str
    error: bool


class TelecomEnvironment:
    def __init__(self, tools: TelecomTools, user_tools: TelecomUserTools) -> None:
        self.tools = tools
        self.user_tools = user_tools
        self.sync_tools()

    @classmethod
    def create(cls, initialization_actions: Iterable[EnvFunctionCall] = ()) -> Self:
        env = cls(
            TelecomTools(TelecomDB.load(TELECOM_DB_PATH)),
            TelecomUserTools(TelecomUserDB.load(TELECOM_USER_DB_PATH)),
        )
        for action in initialization_actions:
            env.run_env_function_call(action)
        return env

    def get_toolkit(self, requestor: Requestor) -> TelecomTools | TelecomUserTools:
        return self.tools if requestor is Requestor.ASSISTANT else self.user_tools

    def sync_tools(self) -> None:
        """Propagate agent-side state to the user's surroundings, as the fork's
        `sync_tools` does."""
        surroundings = self.user_tools.db.surroundings
        phone_number = surroundings.phone_number
        if phone_number is None:
            return
        line = self.tools._get_line_by_phone(phone_number)  # noqa: SLF001
        surroundings.line_active = line.status == LineStatus.ACTIVE
        surroundings.roaming_allowed = line.roaming_enabled

        plan = self.tools._get_plan_by_id(line.plan_id)  # noqa: SLF001
        surroundings.mobile_data_usage_exceeded = (
            line.data_used_gb >= plan.data_limit_gb + line.data_refueling_gb
        )

        request = surroundings.payment_request
        if request is not None and request.paid:
            self.tools._set_bill_to_paid(request.bill_id)  # noqa: SLF001
            surroundings.payment_request = None

        if surroundings.payment_request is None:
            customer = self.tools.get_customer_by_phone(phone_number)
            bills = self.tools._get_bills_awaiting_payment(customer)  # noqa: SLF001
            if bills:
                surroundings.payment_request = PaymentRequest(
                    bill_id=bills[0].bill_id, amount_due=bills[0].total_due
                )

    def get_response(
        self, name: str, arguments: Mapping[str, JsonValue], requestor: Requestor
    ) -> ToolResponse:
        """As in tau2, any exception, from the tool or from the sync after it, becomes
        an `Error: ...` result the model sees."""
        try:
            result = self.get_toolkit(requestor).use_tool(name, **arguments)
            self.sync_tools()
        except Exception as e:  # noqa: BLE001 -- tau2 shows every failure to the model
            return ToolResponse(content=f"Error: {e}", error=True)
        return ToolResponse(content=to_json_str(result), error=False)

    def run_env_function_call(self, call: EnvFunctionCall) -> object:
        result = self.get_toolkit(call.env_type).get_method_by_name(call.func_name)(
            **call.arguments
        )
        self.sync_tools()
        return result

    def run_env_assertion(self, assertion: EnvAssertion) -> bool:
        result = self.run_env_function_call(assertion)
        if not isinstance(result, bool):
            raise TypeError(
                f"{assertion.func_name} returned {type(result)} instead of bool"
            )
        return result == assertion.assert_value
