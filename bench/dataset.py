# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING, Final

from pydantic_evals import Dataset

from bench.domains.telecom.cases import CASES
from bench.domains.telecom.dev_set import DEV_CASES
from bench.domains.telecom.pyricles_cases import PYRICLES_CASES
from bench.evaluators import (
    BadToolCallReportEvaluator,
    ByOriginReportEvaluator,
    CostReportEvaluator,
    PassHatKReportEvaluator,
    PerCaseReportEvaluator,
    TelecomEvaluator,
    UnwarrantedTransferEvaluator,
)
from bench.types import CaseInputs, SimulationOutput

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from bench.types import CaseSet, TelecomCase, TelecomDataset

CASES_BY_SET: Final[Mapping[CaseSet, Sequence[TelecomCase]]] = {
    "official": CASES,
    "dev": DEV_CASES,
    "pyricles": PYRICLES_CASES,
}


def load_dataset(
    case_set: CaseSet = "official", case_ids: Sequence[str] | None = None
) -> TelecomDataset:
    cases = CASES_BY_SET[case_set]
    if case_ids is not None:
        case_by_name = {case.name: case for case in cases}
        missing = sorted(set(case_ids) - case_by_name.keys())
        if missing:
            raise ValueError(f"Unknown case IDs in the {case_set} set: {missing}")
        cases = [case_by_name[case_id] for case_id in case_ids]
    return Dataset[CaseInputs, SimulationOutput, None](
        name="telecom",
        cases=cases,
        evaluators=[TelecomEvaluator(), UnwarrantedTransferEvaluator()],
        report_evaluators=[
            PassHatKReportEvaluator(),
            ByOriginReportEvaluator(),
            CostReportEvaluator(),
            BadToolCallReportEvaluator(),
            PerCaseReportEvaluator(),
        ],
    )
