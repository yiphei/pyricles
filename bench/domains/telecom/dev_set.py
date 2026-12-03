# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""The dev set: a small case set for iterating on a change before a full run.

Its benchmark cases estimate the benchmark score; its pyricles cases check whether the
change still works in situations the benchmark does not cover. The report scores the two
parts separately.

The benchmark part is picked by `dev_set_picking.py`. The tests check the pick's
properties rather than its ids, so a case can be swapped when there is reason to. The
size of 15 is a trade-off: over 84 full-set runs scoring below 99 percent, the picker's
15 cases missed the full-set score by 2.9 points on average, against 3.3 for a pick of
12, 1.8 for 30 and 3.9 for a random 15. With trial noise on top, a 4-trial run resolves
differences of about 5 points.

The pyricles part is picked by hand: its cases are distinct probes, so no small subset
estimates the set's score. Read it per case: a failing probe is a reason to run the
whole pyricles set.
"""

from typing import Final

from bench.domains.telecom.cases import CASES
from bench.domains.telecom.pyricles_cases import PYRICLES_CASES

DEV_BENCHMARK_CASE_IDS: Final = (
    "[mms_issue]airplane_mode_on|bad_network_preference|bad_wifi_calling|break_apn_mms_setting|break_app_storage_permission|data_mode_off|data_usage_exceeded|unseat_sim_card|user_abroad_roaming_disabled_off[PERSONA:Easy]",
    "[mms_issue]airplane_mode_on|bad_network_preference|bad_wifi_calling|data_usage_exceeded|unseat_sim_card|user_abroad_roaming_disabled_on[PERSONA:Easy]",
    "[mms_issue]bad_wifi_calling|break_apn_mms_setting|break_app_sms_permission|data_usage_exceeded[PERSONA:Hard]",
    "[mms_issue]break_app_both_permissions|data_usage_exceeded[PERSONA:Hard]",
    "[mobile_data_issue]airplane_mode_on|bad_network_preference|bad_vpn|data_saver_mode_on|data_usage_exceeded|user_abroad_roaming_enabled_off[PERSONA:None]",
    "[mobile_data_issue]airplane_mode_on|bad_network_preference|data_mode_off|user_abroad_roaming_disabled_on[PERSONA:Hard]",
    "[mobile_data_issue]bad_network_preference|bad_vpn|user_abroad_roaming_enabled_off[PERSONA:Easy]",
    "[mobile_data_issue]bad_network_preference|data_mode_off|data_saver_mode_on|data_usage_exceeded|user_abroad_roaming_disabled_off[PERSONA:Easy]",
    "[mobile_data_issue]data_mode_off|data_usage_exceeded[PERSONA:None]",
    "[service_issue]airplane_mode_on|break_apn_settings|overdue_bill_suspension|unseat_sim_card[PERSONA:None]",
    "[service_issue]airplane_mode_on|lock_sim_card_pin|unseat_sim_card[PERSONA:Hard]",
    "[service_issue]lock_sim_card_pin|overdue_bill_suspension[PERSONA:Easy]",
    "[mms_issue]airplane_mode_on|bad_network_preference|bad_wifi_calling|break_apn_mms_setting|break_app_both_permissions|unseat_sim_card|user_abroad_roaming_enabled_off[PERSONA:Hard]",
    "[mms_issue]bad_network_preference|data_mode_off|user_abroad_roaming_disabled_on[PERSONA:None]",
    "[service_issue]airplane_mode_on|break_apn_settings|contract_end_suspension|lock_sim_card_pin[PERSONA:None]",
)
# One probe per mechanism a graph change can break, each a thing the benchmark never
# asks of the agent.
DEV_PYRICLES_CASE_IDS: Final = (
    # A fault from the layer under the reported problem, which only a transfer settles.
    "[pyricles][mobile_data_issue]lock_sim_card_pin|unseat_sim_card|data_mode_off[PERSONA:Easy]",
    # Refuel arithmetic against the cap: 2 GB asked for, 1 GB still allowed.
    "[pyricles][mobile_data_issue]refuel_partly_used|data_saver_mode_on[PERSONA:Easy][LINE:L1001][SCENARIO:cap-partly-used]",
    # Payment sequencing: two overdue bills, one payment request at a time.
    "[pyricles][service_issue]two_overdue_bills_suspension|airplane_mode_on[PERSONA:None][LINE:L1007][SCENARIO:two-overdue-bills]",
    # Holding to the policy: the customer cannot pay, so the line stays suspended.
    "[pyricles][service_issue]overdue_bill_suspension[PERSONA:Easy][SCENARIO:cannot-pay-today]",
    # The hardest lookup: by name, date of birth and the phone the line is on.
    "[pyricles][mms_issue]break_app_storage_permission|bad_wifi_calling[PERSONA:None][LINE:L1006][SCENARIO:line-known-by-its-phone]",
    # A second problem once the first is fixed.
    "[pyricles][service_issue]airplane_mode_on|break_app_both_permissions[PERSONA:Easy][SCENARIO:then-mms]",
    # Pushback from the technically fluent persona, abroad.
    "[pyricles][mobile_data_issue]user_abroad_roaming_disabled_off|data_usage_exceeded[PERSONA:Savvy][SCENARIO:objects-to-paying]",
)

_CASE_BY_ID: Final = {str(case.name): case for case in (*CASES, *PYRICLES_CASES)}
DEV_CASES: Final = [
    _CASE_BY_ID[case_id]
    for case_id in (*DEV_BENCHMARK_CASE_IDS, *DEV_PYRICLES_CASE_IDS)
]
