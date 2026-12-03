# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

from datetime import date
from pathlib import Path
from typing import Final

TELECOM_DATA_DIR: Final = Path(__file__).parents[2] / "data" / "telecom"
TELECOM_DB_PATH: Final = TELECOM_DATA_DIR / "db.toml"
TELECOM_TASKS_PATH: Final = TELECOM_DATA_DIR / "tasks.json"
TELECOM_USER_DB_PATH: Final = TELECOM_DATA_DIR / "user_db.toml"


# The fixed date every telecom task assumes; it keeps tool outputs deterministic, which
# the evaluator's strict replay relies on.
def get_today() -> date:
    return date(2025, 2, 25)
