# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""How the dev set's benchmark cases are picked: from how the benchmark is built, never
from how any agent scores on it, so the pick stays valid as the agent changes.
Deterministic. `python -m bench.domains.telecom.dev_set_picking [N]` prints a pick of N
cases (the dev set's size by default) for `dev_set.py` to commit.

How hard a benchmark case runs is mostly a matter of its problem and its number of
faults. Each problem gets its proportional share of the picks, and within a problem
the picked cases' fault counts follow the quantiles of all that problem's cases. The
remaining freedom goes to covering the problem's faults about as often as the
benchmark does, balancing the personas, and matching the shares of transfer-only and
abroad cases. A swap search from random starts minimizes that objective.
"""

import math
import random
import sys
from collections import Counter
from operator import itemgetter
from typing import TYPE_CHECKING, Final

from bench.domains.telecom.case_spec import CaseSpec, Issue, Persona
from bench.domains.telecom.cases import CASES
from bench.domains.telecom.dev_set import DEV_BENCHMARK_CASE_IDS

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

PERSONAS: Final[tuple[Persona, ...]] = ("None", "Easy", "Hard")


def _get_persona_imbalance(personas: Iterable[Persona]) -> int:
    """How many more cases the most frequent persona has than the least frequent."""
    counts = Counter(personas)
    return max(counts.values()) - min(counts.get(p, 0) for p in PERSONAS)


BENCHMARK: Final = [CaseSpec.from_task_id(str(case.name)) for case in CASES]
_BENCHMARK_PROBLEMS: Final[set[Issue]] = {case.issue for case in BENCHMARK}
_BY_PROBLEM: Final[Mapping[Issue, Sequence[CaseSpec]]] = {
    problem: [case for case in BENCHMARK if case.issue == problem]
    for problem in sorted(_BENCHMARK_PROBLEMS)
}
_TRANSFER_SHARE: Final = sum(not case.solvable for case in BENCHMARK) / len(BENCHMARK)

# The objective's weights, chosen to order the terms, not fitted to anything.
_W_QUANTILE: Final = 1.0
_W_UNCOVERED_FAULT: Final = 0.3
_W_FAULT_FREQUENCY: Final = 0.1
_W_ABROAD: Final = 2.0
_W_PERSONA: Final = 0.15
_W_TRANSFER: Final = 3.0
# How far apart the personas' counts may be before the objective minds.
_PERSONA_SLACK: Final = 1


def proportional_shares[K](sizes: Mapping[K, int], total: int) -> dict[K, int]:
    """Split `total` among the groups in proportion to their sizes. Each group gets its
    share rounded down, but at least one; what is left goes to the groups with the
    largest remainders."""
    n = sum(sizes.values())
    raw = {key: total * size / n for key, size in sizes.items()}
    shares = {key: max(1, math.floor(x)) for key, x in raw.items()}
    remainders = sorted(
        (key for key, x in raw.items() if x >= 1),
        key=lambda key: raw[key] - math.floor(raw[key]),
        reverse=True,
    )
    for key in remainders[: total - sum(shares.values())]:
        shares[key] += 1
    if sum(shares.values()) != total:
        raise ValueError(f"{total} is too few for {len(sizes)} groups of at least one")
    return shares


def quantile_targets(values: Iterable[int], k: int) -> list[int]:
    """`k` values spread over the quantiles of `values`: the one at the (i + 1/2)/k
    point of the sorted values, for each i."""
    ordered = sorted(values)
    return [
        ordered[min(len(ordered) - 1, int((i + 0.5) / k * len(ordered)))]
        for i in range(k)
    ]


def _benchmark_objective(chosen: Sequence[CaseSpec]) -> float:
    quantile_gap = uncovered = frequency_gap = abroad_gap = 0.0
    for problem, cases in _BY_PROBLEM.items():
        picked = [case for case in chosen if case.issue == problem]
        targets = quantile_targets((len(case.faults) for case in cases), len(picked))
        picked_counts = sorted(len(case.faults) for case in picked)
        quantile_gap += sum(
            abs(a - b) for a, b in zip(picked_counts, targets, strict=True)
        ) / len(picked)
        benchmark_faults = Counter(fault for case in cases for fault in case.faults)
        picked_faults = Counter(fault for case in picked for fault in case.faults)
        uncovered += sum(1 for fault in benchmark_faults if picked_faults[fault] == 0)
        frequency_gap += sum(
            (picked_faults[fault] - count * len(picked) / len(cases)) ** 2
            for fault, count in benchmark_faults.items()
        ) / len(benchmark_faults)
        abroad_gap += (
            sum(case.abroad for case in picked) / len(picked)
            - sum(case.abroad for case in cases) / len(cases)
        ) ** 2
    imbalance = _get_persona_imbalance(case.persona for case in chosen)
    transfer_gap = abs(
        sum(not case.solvable for case in chosen) / len(chosen) - _TRANSFER_SHARE
    )
    return (
        _W_QUANTILE * quantile_gap
        + _W_UNCOVERED_FAULT * uncovered
        + _W_FAULT_FREQUENCY * frequency_gap
        + _W_ABROAD * abroad_gap
        + _W_PERSONA * max(0, imbalance - _PERSONA_SLACK)
        + _W_TRANSFER * transfer_gap
    )


def _descend(chosen: list[CaseSpec]) -> tuple[float, list[CaseSpec]]:
    """Steepest descent: swap one picked case for another of its problem while that
    lowers the objective."""
    current = _benchmark_objective(chosen)
    while True:
        best: tuple[float, list[CaseSpec]] | None = None
        for out in chosen:
            for candidate in _BY_PROBLEM[out.issue]:
                if candidate in chosen:
                    continue
                trial = [candidate if case is out else case for case in chosen]
                value = _benchmark_objective(trial)
                if value < current and (best is None or value < best[0]):
                    best = (value, trial)
        if best is None:
            return current, chosen
        current, chosen = best


def pick_benchmark_case_ids(
    n: int, *, restarts: int = 40, seed: int = 0
) -> tuple[str, ...]:
    """`n` benchmark case ids, in benchmark order: the best of `restarts` descents
    from random starts that give each problem its proportional share."""
    if restarts < 1:
        raise ValueError("restarts must be positive")
    rng = random.Random(seed)  # noqa: S311 -- a search's random starts
    shares = proportional_shares(
        {problem: len(cases) for problem, cases in _BY_PROBLEM.items()}, n
    )
    starts = (
        [
            case
            for problem, cases in _BY_PROBLEM.items()
            for case in rng.sample(cases, shares[problem])
        ]
        for _ in range(restarts)
    )
    _, best = min(map(_descend, starts), key=itemgetter(0))
    return tuple(case.task_id for case in BENCHMARK if case in best)


def main(argv: Sequence[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    size = int(args[0]) if args else len(DEV_BENCHMARK_CASE_IDS)
    print(f"# {size} benchmark cases")  # noqa: T201 -- CLI output
    print("\n".join(pick_benchmark_case_ids(size)))  # noqa: T201 -- CLI output


if __name__ == "__main__":
    main()
