# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""The policy's and the tech-support manual's rules, as code.

The problems stack (mobile data needs service, MMS needs working mobile data), so a
call gets the rules of every layer its problem depends on. MMS goes through on data of
any speed, though, so an MMS call skips the rules for what only slows mobile data down.
"""

from datetime import date
from typing import TYPE_CHECKING, Final, TypedDict, Unpack

from data.telecom.types import (
    BillStatus,
    CallKind,
    FixStep,
    LineStatus,
    NetworkModePreference,
    PerformanceLevel,
    SignalStrength,
    SpeedLevel,
    UnpaidBill,
)
from pyricles.util.undefined import UNDEFINED, Undefinable, is_defined

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from data.telecom.types import (
        ApnSettings,
        Bill,
        DataUsage,
        Line,
        MessagingPermissions,
        NetworkStatus,
        VerificationReport,
        VpnStatus,
    )

# The policy's cap on the data refueled on one line.
MAX_REFUELING_GB: Final = 2.0

# The manual counts mobile data below Excellent speed as slow. A rule returns None
# when the report leaves its field null.
_SOLVED_WHEN: Final[Mapping[CallKind, Callable[[VerificationReport], bool | None]]] = {
    CallKind.NO_SERVICE: lambda report: (
        None
        if report.signal_strength is None
        else report.signal_strength is not SignalStrength.NONE
    ),
    CallKind.MOBILE_DATA: lambda report: (
        None if report.speed is None else report.speed is SpeedLevel.EXCELLENT
    ),
    CallKind.MMS: lambda report: report.can_send_mms,
}

# The phone action that verifies the fix, then what it shows when solved.
VERIFICATION: Final = {
    CallKind.NO_SERVICE: (
        "check_status_bar",
        (
            "the status bar shows a signal strength (Poor, Fair, Good or Excellent) "
            "instead of No Signal, whatever it shows about mobile data"
        ),
    ),
    CallKind.MOBILE_DATA: ("run_speed_test", "the speed test reports Excellent speed"),
    CallKind.MMS: ("can_send_mms", "it says the messaging app can send MMS messages"),
}


def is_solved(call_kind: CallKind, report: VerificationReport) -> bool:
    """Raises `ValueError`, with a message for the model, if the report says nothing
    about the call's verification action."""
    action, _ = VERIFICATION[call_kind]
    solved = _SOLVED_WHEN[call_kind](report)
    if solved is None:
        raise ValueError(
            f"The problem is verified with {action}, and the report says nothing of "
            f"what {action} showed. If the customer has told you what it showed, "
            f"report that; if they have not run it yet, ask them to run {action} and "
            "tell you what it shows."
        )
    return solved


def is_suspension_unliftable(line: Line, today: date) -> bool:
    """A suspended line whose contract has ended: only a human agent can help."""
    return (
        is_suspended(line)
        and line.contract_end_date is not None
        and date.fromisoformat(line.contract_end_date) < today
    )


def get_unpaid_bills(bills: Sequence[Bill]) -> tuple[UnpaidBill, ...]:
    """The bills that keep a suspension from being lifted, in the order the customer
    pays them. A bill awaiting payment comes first: its payment request is already on
    their phone, and no other request can be sent until it is paid. The overdue bills
    follow in their listed order."""
    unpaid = [
        UnpaidBill(bill_id=bill.bill_id, amount_due=bill.total_due, status=status)
        for bill in bills
        if (status := bill.status) is BillStatus.OVERDUE
        or status is BillStatus.AWAITING_PAYMENT
    ]
    return tuple(
        sorted(unpaid, key=lambda bill: bill.status is not BillStatus.AWAITING_PAYMENT)
    )


def is_data_limit_reached(data_usage: DataUsage) -> bool:
    return (
        data_usage.data_used_gb
        >= data_usage.data_limit_gb + data_usage.data_refueling_gb
    )


def get_refuelable_gb(data_usage: DataUsage) -> float:
    return max(0.0, MAX_REFUELING_GB - data_usage.data_refueling_gb)


def is_refuel_needed(data_usage: DataUsage) -> bool:
    return is_data_limit_reached(data_usage) and get_refuelable_gb(data_usage) > 0


def is_refuel_exhausted(data_usage: DataUsage) -> bool:
    """Out of data with the refuel cap reached: only a human agent can help."""
    return is_data_limit_reached(data_usage) and get_refuelable_gb(data_usage) <= 0


def is_suspended(line: Line) -> bool:
    return line.status is LineStatus.SUSPENDED


def is_roaming_needed(*, customer_abroad: bool, line: Line) -> bool:
    """The policy enables roaming for any traveling customer whose line lacks it,
    whatever they call about."""
    return customer_abroad and not line.roaming_enabled


def _is_network_mode_unfit(
    call_kind: CallKind, network_mode_preference: NetworkModePreference
) -> bool:
    """A mobile data call wants Excellent speed, which takes 5G, and only the 4G/5G
    mode lets the phone reach it. MMS goes through on 3G and up, so only the 2G mode
    is in its way."""
    if call_kind is CallKind.MMS:
        return network_mode_preference is NetworkModePreference.TWO_G_ONLY
    return network_mode_preference is not NetworkModePreference.FOUR_G_5G_PREFERRED


class LayerPhoneChecks(TypedDict):
    """What the customer's checks of the layers above the network showed. A check of
    a layer the call does not depend on was never made and is `UNDEFINED`."""

    network_mode_preference: Undefinable[NetworkModePreference]
    data_saver_on: Undefinable[bool]
    vpn: Undefinable[VpnStatus]
    wifi_calling_on: Undefinable[bool]
    messaging_permissions: Undefinable[MessagingPermissions]


class PhoneChecks(LayerPhoneChecks):
    """The network status and the APN settings are checked on every call."""

    network_status: NetworkStatus
    apn_settings: ApnSettings


class RecordedPhoneChecks(TypedDict, total=False):
    """The phone checks node's checks, each as recorded so far."""

    network_status: Undefinable[NetworkStatus]
    apn_settings: Undefinable[ApnSettings]
    network_mode_preference: Undefinable[NetworkModePreference]
    data_saver_on: Undefinable[bool]
    vpn: Undefinable[VpnStatus]


class RecordedMmsChecks(TypedDict, total=False):
    """The MMS checks node's checks, each as recorded so far."""

    wifi_calling_on: Undefinable[bool]
    messaging_permissions: Undefinable[MessagingPermissions]


class RecordedChecks(RecordedPhoneChecks, RecordedMmsChecks, total=False):
    """Every check a call can make, each as recorded so far."""


_MODE_LABELS: Final[Mapping[NetworkModePreference, str]] = {
    NetworkModePreference.FOUR_G_5G_PREFERRED: "4G/5G preferred",
    NetworkModePreference.FOUR_G_ONLY: "4G only",
    NetworkModePreference.THREE_G_ONLY: "3G only",
    NetworkModePreference.TWO_G_ONLY: "2G only",
}


def _iter_check_steps(  # noqa: C901, PLR0912, PLR0913 -- one rule per branch
    *,
    call_kind: CallKind,
    customer_abroad: bool,
    network_status: Undefinable[NetworkStatus] = UNDEFINED,
    apn_settings: Undefinable[ApnSettings] = UNDEFINED,
    network_mode_preference: Undefinable[NetworkModePreference] = UNDEFINED,
    data_saver_on: Undefinable[bool] = UNDEFINED,
    vpn: Undefinable[VpnStatus] = UNDEFINED,
    wifi_calling_on: Undefinable[bool] = UNDEFINED,
    messaging_permissions: Undefinable[MessagingPermissions] = UNDEFINED,
) -> Iterator[tuple[str, FixStep]]:
    """Each phone action that fixes what a check showed, in order, with the name of
    that check. A check that was not made calls for none.

    Every switch on the phone is a toggle, so a step exists only when its check showed
    the setting wrong.
    """
    if is_defined(network_status) and network_status.airplane_mode_on:
        yield (
            "network_status",
            FixStep.of(
                "toggle_airplane_mode", "turns Airplane Mode off", "Airplane Mode is on"
            ),
        )
    if call_kind.includes(CallKind.MOBILE_DATA):
        if is_defined(network_status) and not network_status.mobile_data_enabled:
            yield (
                "network_status",
                FixStep.of(
                    "toggle_data", "turns mobile data on", "mobile data is switched off"
                ),
            )
        if (
            is_defined(network_status)
            and customer_abroad
            and not network_status.data_roaming_enabled
        ):
            yield (
                "network_status",
                FixStep.of(
                    "toggle_roaming",
                    "turns Data Roaming on",
                    "Data Roaming is switched off on the phone",
                ),
            )
        if is_defined(network_mode_preference) and _is_network_mode_unfit(
            call_kind, network_mode_preference
        ):
            yield (
                "network_mode_preference",
                FixStep.of(
                    "set_network_mode_preference",
                    "lets the phone use 4G and 5G",
                    f"the network mode is {_MODE_LABELS[network_mode_preference]}, "
                    "which keeps the phone off the faster networks",
                    mode="4g_5g_preferred",
                ),
            )
        # These settings only slow data down, so an MMS call never checks them.
        if is_defined(data_saver_on) and data_saver_on:
            yield (
                "data_saver_on",
                FixStep.of(
                    "toggle_data_saver_mode",
                    "turns Data Saver off",
                    "Data Saver is on, which slows mobile data down",
                ),
            )
        if (
            is_defined(vpn)
            and vpn.connected
            and vpn.server_performance is PerformanceLevel.POOR
        ):
            yield (
                "vpn",
                FixStep.of(
                    "disconnect_vpn",
                    "disconnects the slow VPN",
                    "the VPN's server performance is poor, which slows data down",
                ),
            )
    if call_kind.includes(CallKind.MMS):
        if is_defined(wifi_calling_on) and wifi_calling_on:
            yield (
                "wifi_calling_on",
                FixStep.of(
                    "toggle_wifi_calling",
                    "turns Wi-Fi Calling off",
                    "Wi-Fi Calling is on, which can keep MMS messages from sending",
                ),
            )
        if is_defined(messaging_permissions):
            for permission, granted in (
                ("storage", messaging_permissions.storage),
                ("sms", messaging_permissions.sms),
            ):
                if not granted:
                    yield (
                        "messaging_permissions",
                        FixStep.of(
                            "grant_app_permission",
                            f"lets the messaging app use {permission}",
                            f"the messaging app lacks the {permission} permission",
                            app_name="messaging",
                            permission=permission,
                        ),
                    )
    if is_defined(apn_settings):
        apn_findings = [
            finding
            for finding, found in (
                ("the APN name is wrong", apn_settings.apn_name_incorrect),
                (
                    "the MMSC URL is not set",
                    call_kind.includes(CallKind.MMS) and not apn_settings.mmsc_url_set,
                ),
            )
            if found
        ]
        if apn_findings:
            yield (
                "apn_settings",
                FixStep.of(
                    "reset_apn_settings",
                    "sets the APN settings to be reset to their defaults at the next "
                    "restart",
                    " and ".join(apn_findings),
                ),
            )


def get_phone_fix_steps(
    *,
    call_kind: CallKind,
    customer_abroad: bool,
    line_resumed: bool,
    **checks: Unpack[PhoneChecks],
) -> tuple[FixStep, ...]:
    """The phone actions that fix what the checks showed, in order."""
    steps = [
        step
        for _, step in _iter_check_steps(
            call_kind=call_kind, customer_abroad=customer_abroad, **checks
        )
    ]
    # An APN reset applies at the next reboot, and a resumed line needs one to get
    # service back. The reboot step names the reasons that apply, so the customer is
    # told why.
    reasons = [
        reason
        for reason, needed in (
            (
                "the APN reset applies",
                any(step.action == "reset_apn_settings" for step in steps),
            ),
            ("the resumed line gets its service back", line_resumed),
        )
        if needed
    ]
    if reasons:
        steps.append(
            FixStep.of(
                "reboot_device",
                f"restarts the phone so that {' and '.join(reasons)} (a restart "
                "deletes nothing stored on the phone)",
                "",
            )
        )
    return tuple(steps)


def get_check_findings(
    check_name: str,
    *,
    call_kind: CallKind,
    customer_abroad: bool,
    **checks: Unpack[RecordedChecks],
) -> tuple[str, ...]:
    """What the check `check_name` showed that is to be put right, by the rules the
    fix steps follow; empty if it showed nothing wrong, or was not made."""
    return tuple(
        step.finding
        for name, step in _iter_check_steps(
            call_kind=call_kind, customer_abroad=customer_abroad, **checks
        )
        if name == check_name
    )
