# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""Types the telecom graph's state and inputs are made of.

The account records mirror the fields of tau2's telecom tool outputs that the graph
reads. All are lax: the values arrive as JSON, from a tool or from the model.
"""

from collections.abc import Mapping
from enum import StrEnum
from typing import TYPE_CHECKING, Literal, Protocol, Self

from pydantic import ConfigDict, Field

from pyricles.util.pydantic import LaxDefaultBaseModel

if TYPE_CHECKING:
    from pyricles.util.types import JsonObject


class CallKind(StrEnum):
    """What the customer's phone cannot do. The kinds stack, in this order: mobile
    data needs service, and MMS needs working mobile data."""

    NO_SERVICE = "no_service"
    MOBILE_DATA = "mobile_data"
    MMS = "mms"

    def includes(self, layer: CallKind) -> bool:
        """Whether a call of this kind depends on `layer` working."""
        kinds = list(CallKind)
        return kinds.index(layer) <= kinds.index(self)


class Whereabouts(StrEnum):
    """Where the customer is, as they say it: a value is recorded only from their own
    words, so neither is a default."""

    AT_HOME = "at_home"
    ABROAD = "abroad"


class LineStatus(StrEnum):
    ACTIVE = "Active"
    SUSPENDED = "Suspended"
    PENDING_ACTIVATION = "Pending Activation"
    CLOSED = "Closed"


class BillStatus(StrEnum):
    DRAFT = "Draft"
    ISSUED = "Issued"
    AWAITING_PAYMENT = "Awaiting Payment"
    PAID = "Paid"
    OVERDUE = "Overdue"
    DISPUTED = "Disputed"


class ToolRecord(LaxDefaultBaseModel):
    """A record parsed out of a tool's output, keeping only the fields the graph
    reads."""

    model_config = ConfigDict(extra="ignore")


class Customer(ToolRecord):
    """A customer, as the lookup tools return one."""

    customer_id: str
    line_ids: tuple[str, ...]


class IdentifiedCustomer(LaxDefaultBaseModel):
    """The customer a phone lookup found, and which of their lines has the number
    looked up."""

    customer_id: str
    line_ids: tuple[str, ...]
    line_id: str = Field(
        description="The line with the phone number the customer gave."
    )


class Line(ToolRecord):
    """A line, as `get_details_by_id` returns it."""

    line_id: str
    phone_number: str
    status: LineStatus
    plan_id: str
    roaming_enabled: bool
    contract_end_date: str | None = Field(default=None, description="YYYY-MM-DD")


class DataUsage(ToolRecord):
    """A line's data usage, as `get_data_usage` returns it."""

    line_id: str
    data_used_gb: float
    data_limit_gb: float = Field(description="The plan's data limit.")
    data_refueling_gb: float = Field(description="Data already refueled this cycle.")


class Plan(ToolRecord):
    """A plan, as `get_details_by_id` returns it."""

    plan_id: str
    data_refueling_price_per_gb: float


class RefuelResult(ToolRecord):
    """What `refuel_data` returns once it has added the data."""

    charge: float


class AddedData(LaxDefaultBaseModel):
    """Data added to a line at the customer's request, and what it cost."""

    gb: float
    charge: float = Field(description="In dollars.")


class Bill(ToolRecord):
    """A bill, as `get_bills_for_customer` lists it."""

    bill_id: str
    status: BillStatus
    total_due: float


class UnpaidBill(LaxDefaultBaseModel):
    """A bill the customer has to pay before their line is resumed: overdue, or
    awaiting the payment a request already asked them for."""

    bill_id: str
    amount_due: float = Field(description="In dollars.")
    status: Literal[BillStatus.OVERDUE, BillStatus.AWAITING_PAYMENT] = Field(
        description=(
            "Overdue: a payment request has to be sent to the customer's phone before "
            "they can pay it. Awaiting Payment: the request is on their phone already."
        )
    )


class SimStatus(StrEnum):
    ACTIVE = "active"
    MISSING = "missing"
    LOCKED_PIN = "locked_pin"
    LOCKED_PUK = "locked_puk"


class NetworkModePreference(StrEnum):
    FOUR_G_5G_PREFERRED = "4g_5g_preferred"
    FOUR_G_ONLY = "4g_only"
    THREE_G_ONLY = "3g_only"
    TWO_G_ONLY = "2g_only"


class NetworkStatus(LaxDefaultBaseModel):
    airplane_mode_on: bool
    sim_status: SimStatus
    mobile_data_enabled: bool
    data_roaming_enabled: bool

    @property
    def sim_locked(self) -> bool:
        """Locked with a PIN or PUK, which only a human agent can lift."""
        return self.sim_status in {SimStatus.LOCKED_PIN, SimStatus.LOCKED_PUK}

    @property
    def sim_missing(self) -> bool:
        """Not detected by the phone, which reseating the card puts right."""
        return self.sim_status is SimStatus.MISSING


class ApnSettings(LaxDefaultBaseModel):
    apn_name_incorrect: bool = Field(
        description=(
            "Whether the APN name shown is incorrect, i.e. wrong or broken (such as "
            "'broken' or 'incorrect')."
        )
    )
    mmsc_url_set: bool = Field(
        description="Whether an MMSC URL is shown; false if it shows 'Not Set'."
    )


class PerformanceLevel(StrEnum):
    UNKNOWN = "unknown"
    POOR = "poor"
    FAIR = "fair"
    GOOD = "good"
    EXCELLENT = "excellent"


class VpnStatus(LaxDefaultBaseModel):
    connected: bool
    server_performance: PerformanceLevel | None = Field(
        description="The connected VPN's server performance; null if not connected."
    )


class MessagingPermissions(LaxDefaultBaseModel):
    storage: bool
    sms: bool


class FixStep(LaxDefaultBaseModel):
    """One phone action that fixes something the checks found, for the customer to
    perform."""

    action: str = Field(description="The phone action's exact name.")
    arguments: Mapping[str, str] = Field(
        description="The arguments to run the action with; empty if it takes none."
    )
    effect: str = Field(description="What the action does on the phone.")
    finding: str = Field(
        description=(
            "What the checks showed that the action puts right; empty for the "
            "restart, which nothing the checks showed calls for by itself."
        )
    )
    # Stored rather than computed, so an input's schema is just its fields.
    label: str = Field(
        description=(
            "The step as the customer is asked for it: the action, with its "
            "arguments if it has any. What names the step once the customer has "
            "performed it."
        )
    )

    @classmethod
    def of(cls, action: str, effect: str, finding: str, /, **arguments: str) -> Self:
        """A step, labelled by its action and arguments: `toggle_data`,
        `set_network_mode_preference with mode '4g_5g_preferred'`."""
        named = " and ".join(f"{name} '{value}'" for name, value in arguments.items())
        return cls(
            action=action,
            arguments=arguments,
            effect=effect,
            finding=finding,
            label=f"{action} with {named}" if named else action,
        )


class SignalStrength(StrEnum):
    """The signal strength the status bar shows."""

    NONE = "none"
    POOR = "poor"
    FAIR = "fair"
    GOOD = "good"
    EXCELLENT = "excellent"


class SpeedLevel(StrEnum):
    """How a speed test describes the download speed it measured."""

    NO_CONNECTION = "no_connection"
    VERY_POOR = "very_poor"
    POOR = "poor"
    FAIR = "fair"
    GOOD = "good"
    EXCELLENT = "excellent"


class VerificationReport(LaxDefaultBaseModel):
    """What the phone action that verifies the fix showed, as the customer reported
    it: the field of the action run is filled in, the two others are null."""

    signal_strength: SignalStrength | None = Field(
        default=None,
        description=(
            "What the status bar shows as the signal strength: none if it shows "
            "'No Signal' or no signal strength at all (as with Airplane Mode on). "
            "Null if the status bar is not what verifies the problem."
        ),
    )
    speed: SpeedLevel | None = Field(
        default=None,
        description=(
            "How run_speed_test describes the speed: no_connection if the test "
            "failed for lack of a connection. Null if run_speed_test was not the "
            "action run."
        ),
    )
    can_send_mms: bool | None = Field(
        default=None,
        description=(
            "Whether can_send_mms says the messaging app can send MMS messages. Null "
            "if can_send_mms was not the action run."
        ),
    )


if TYPE_CHECKING:

    class RecordLookup(Protocol):
        """The records on file, for checking what the agent recorded."""

        def find_line_record(self, line_id: str) -> JsonObject | None: ...
