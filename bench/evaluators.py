# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""Grading, as tau2 grades a telecom simulation, and run-level pass^k."""

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Final, Literal, override

from pydantic_evals.evaluators import (
    EvaluationReason,
    Evaluator,
    EvaluatorContext,
    ReportEvaluator,
    ReportEvaluatorContext,
)
from pydantic_evals.reporting import (
    ReportAnalysis,
    ReportCaseFailure,
    ScalarResult,
    TableResult,
)

from bench.domains.common import ToolType
from bench.domains.telecom.environment import TelecomEnvironment
from bench.domains.telecom.pyricles_case_spec import PYRICLES_CASE_ID_PREFIX
from bench.domains.telecom.tools import TRANSFER_TOOL_NAME
from bench.metrics import count_customer_tool_calls
from bench.types import (
    GRADED_TERMINATIONS,
    CaseInputs,
    Requestor,
    RewardType,
    SimulationOutput,
    TerminationReason,
    collect_tool_calls,
)
from pyricles.util.grouping import group_by
from pyricles.util.pydantic import DefaultBaseModel

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from bench.types import BenchToolCall, Message, TelecomReport, Trial

# A trial that an external API error ended does not report these, so their averages
# leave such trials out.
SCORE_KEY: Final = "score"
SUCCESS_KEY: Final = "success"
# Reported by every graded trial, scoring 0 when an external API error ended it. It
# has no success bool: pydantic-evals pools every bool into one assertion pass rate,
# which would then match neither score.
SCORE_INCL_EXTERNAL_KEY: Final = "score_incl_external_api_errors"
INCLUDED_SUFFIX: Final = "incl. external API errors"

UNWARRANTED_TRANSFERS_KEY: Final = "unwarranted_transfers"


class BadToolCallCheck(DefaultBaseModel):
    """A check on the agent's tool calls that tau2's score misses. Its evaluator
    reports a per-trial count under `key`; the report averages it under `title`."""

    key: str
    title: str


# To add a check, write its evaluator and add an entry here.
BAD_TOOL_CALL_CHECKS: Final = (
    BadToolCallCheck(
        key=UNWARRANTED_TRANSFERS_KEY, title="Agent avg unwarranted transfers"
    ),
)

type Origin = Literal["Benchmark", "Pyricles"]
ORIGINS: Final[tuple[Origin, ...]] = ("Benchmark", "Pyricles")


class ReplayMismatchError(Exception):
    """A recorded tool call answered differently when replayed.

    The environment is deterministic, so this is a harness bug, never a model's.
    """


def replay(inputs: CaseInputs, messages: Iterable[Message]) -> TelecomEnvironment:
    """Rebuild the final environment the way tau2's `Environment.set_state` does."""
    env = TelecomEnvironment.create(inputs.initial_state.initialization_actions)
    for call in collect_tool_calls(messages):
        tool_type = env.get_toolkit(call.requestor).tool_type_by_name().get(call.name)
        if not call.executed or tool_type is not ToolType.WRITE:
            continue
        response = env.get_response(call.name, call.arguments, call.requestor)
        if response.content != call.output:
            raise ReplayMismatchError(
                f"{call.name} (id {call.id}) returned {response.content!r} on replay,"
                f" {call.output!r} originally"
            )
    return env


def compute_reward(inputs: CaseInputs, output: SimulationOutput) -> float:
    """tau2's reward: 0 unless the user ended the conversation, else the product of
    the components the task's `reward_basis` names."""
    if output.termination_reason not in GRADED_TERMINATIONS:
        return 0.0
    criteria = inputs.evaluation_criteria
    passed = True
    if RewardType.ENV_ASSERTION in criteria.reward_basis:
        env = replay(inputs, output.messages)
        passed = all(env.run_env_assertion(a) for a in criteria.env_assertions)
    if RewardType.ACTION in criteria.reward_basis:
        calls = collect_tool_calls(output.messages)
        passed = passed and all(
            any(action.matches(call) for call in calls) for action in criteria.actions
        )
    return 1.0 if passed else 0.0


@dataclass
class TelecomEvaluator(Evaluator[CaseInputs, SimulationOutput, None]):
    @override
    def evaluate(
        self, ctx: EvaluatorContext[CaseInputs, SimulationOutput, None]
    ) -> dict[str, float | bool]:
        score = compute_reward(ctx.inputs, ctx.output)
        success = is_successful_score(score)
        results: dict[str, float | bool] = {}
        if ctx.output.termination_reason is not TerminationReason.EXTERNAL_API_ERROR:
            results |= {SCORE_KEY: score, SUCCESS_KEY: success}
        return results | {SCORE_INCL_EXTERNAL_KEY: score}


def is_agent_transfer(call: BenchToolCall) -> bool:
    """An agent transfer that did not fail. A canned one, which the environment never
    ran, counts too."""
    return (
        call.requestor is Requestor.ASSISTANT
        and call.name == TRANSFER_TOOL_NAME
        and not call.error
    )


def is_transfer_warranted(inputs: CaseInputs) -> bool:
    """Whether the case requires a transfer (its criteria expect one) or the policy
    allows one (`CaseInputs.transfer_optional_but_unrequired`).

    A customer's request for a human agent does not warrant one, although tau2's
    description of the transfer tool says it does: the policy's "if and only if"
    governs.
    """
    return inputs.transfer_optional_but_unrequired or any(
        action.name == TRANSFER_TOOL_NAME
        for action in inputs.evaluation_criteria.actions
    )


@dataclass
class UnwarrantedTransferEvaluator(Evaluator[CaseInputs, SimulationOutput, None]):
    """Counts the agent's unwarranted transfers, which a passing trial can hide. The
    count is an int because pydantic-evals pools every bool into one assertion pass
    rate."""

    @override
    def evaluate(
        self, ctx: EvaluatorContext[CaseInputs, SimulationOutput, None]
    ) -> dict[str, EvaluationReason]:
        if ctx.output.termination_reason is TerminationReason.EXTERNAL_API_ERROR:
            return {}
        calls = collect_tool_calls(ctx.output.messages)
        flagged = (
            []
            if is_transfer_warranted(ctx.inputs)
            else [
                (position, call)
                for position, call in enumerate(calls, 1)
                if is_agent_transfer(call)
            ]
        )
        reason = "; ".join(
            f"{call.name} (id {call.id}), tool call {position} of {len(calls)}"
            for position, call in flagged
        )
        return {
            UNWARRANTED_TRANSFERS_KEY: EvaluationReason(
                value=len(flagged), reason=reason or None
            )
        }


def get_mean_score(trials: Iterable[Trial], key: str) -> float | None:
    values = [
        result.value
        for trial in trials
        if not isinstance(trial, ReportCaseFailure)
        and (result := trial.scores.get(key)) is not None
    ]
    return sum(values) / len(values) if values else None


@dataclass
class BadToolCallReportEvaluator(ReportEvaluator[CaseInputs, SimulationOutput, None]):
    @override
    def evaluate(
        self, ctx: ReportEvaluatorContext[CaseInputs, SimulationOutput, None]
    ) -> list[ReportAnalysis]:
        return [
            ScalarResult(title=check.title, value=mean)
            for check in BAD_TOOL_CALL_CHECKS
            if (mean := get_mean_score(ctx.report.cases, check.key)) is not None
        ]


def case_id(trial: Trial) -> str:
    """The case a trial belongs to; with `repeat`, its `name` also numbers the run."""
    return trial.source_case_name or trial.name


def trial_score_incl_external_api_errors(trial: Trial) -> float:
    """A trial's score with external API errors counted. It is 0 for a trial that an
    external API error ended, that raised, or whose grading raised."""
    if isinstance(trial, ReportCaseFailure):
        return 0.0
    result = trial.scores.get(SCORE_INCL_EXTERNAL_KEY)
    return 0.0 if result is None else result.value


def trial_ending(trial: Trial) -> TerminationReason | Literal["raised"]:
    if isinstance(trial, ReportCaseFailure):
        return "raised"
    return trial.output.termination_reason


def is_external_api_error_trial(trial: Trial) -> bool:
    """Whether the trial ended on a model API failure that our request did not cause.
    A trial whose task raised does not count: that is a harness bug."""
    return trial_ending(trial) is TerminationReason.EXTERNAL_API_ERROR


@dataclass(frozen=True)
class CaseTrials:
    """Every trial of one case, graded ones and ones whose task raised alike."""

    case_id: str
    trials: tuple[Trial, ...]

    @property
    def scores(self) -> list[float]:
        """Each trial's score, leaving out the trials that an external API error ended
        (empty if every trial ended that way).

        Leaving them out shrinks the denominator, which the pass^k titles show, and
        biases the score upward, since long and hard conversations are likelier to hit
        an API error.
        """
        return [
            trial_score_incl_external_api_errors(trial)
            for trial in self.trials
            if not is_external_api_error_trial(trial)
        ]

    @property
    def scores_incl_external_api_errors(self) -> list[float]:
        """Every trial's score, one an external API error ended scoring 0. Diagnostic
        only: it mixes the providers' reliability into the agent's score."""
        return [trial_score_incl_external_api_errors(trial) for trial in self.trials]


def group_trials_by_case(report: TelecomReport) -> list[CaseTrials]:
    trials_by_case_id = group_by([*report.cases, *report.failures], case_id)
    return [
        CaseTrials(case_id=name, trials=trials)
        for name, trials in trials_by_case_id.items()
    ]


def is_successful_score(score: float) -> bool:
    return (1 - 1e-6) <= score <= (1 + 1e-6)


def pass_hat_k(scores: Sequence[float], k: int) -> float:
    """The chance that k trials drawn from these all pass (tau2's estimator)."""
    successes = sum(1 for score in scores if is_successful_score(score))
    return math.comb(successes, k) / math.comb(len(scores), k)


class PassHatK(DefaultBaseModel):
    """A run's pass^k, leaving out the trials an external API error ended."""

    k: int
    # Averaged over `cases`.
    value: float
    # The cases that kept at least k trials, of `total_cases`.
    cases: int
    total_cases: int


def get_pass_hat_ks(cases: Sequence[CaseTrials]) -> list[PassHatK]:
    """The run's pass^k for each k up to the fewest trials any case has, skipping a k
    for which no case kept k trials."""
    scores_by_case = [case.scores for case in cases]
    max_k = min((len(case.trials) for case in cases), default=0)
    return [
        PassHatK(
            k=k,
            value=_get_mean_pass_hat_k(with_k, k),
            cases=len(with_k),
            total_cases=len(cases),
        )
        for k in range(1, max_k + 1)
        if (with_k := [scores for scores in scores_by_case if len(scores) >= k])
    ]


@dataclass
class PassHatKReportEvaluator(ReportEvaluator[CaseInputs, SimulationOutput, None]):
    @override
    def evaluate(
        self, ctx: ReportEvaluatorContext[CaseInputs, SimulationOutput, None]
    ) -> list[ReportAnalysis]:
        cases = group_trials_by_case(ctx.report)
        incl_scores_by_case = [case.scores_incl_external_api_errors for case in cases]
        max_k = min((len(case.trials) for case in cases), default=0)
        analyses: list[ReportAnalysis] = [
            ScalarResult(
                title=f"Pass^{entry.k} ({entry.cases}/{entry.total_cases} cases)",
                value=entry.value,
            )
            for entry in get_pass_hat_ks(cases)
        ]
        analyses += [
            ScalarResult(
                title=f"Pass^{k} {INCLUDED_SUFFIX}",
                value=_get_mean_pass_hat_k(incl_scores_by_case, k),
            )
            for k in range(1, max_k + 1)
        ]
        trials = [trial for case in cases for trial in case.trials]
        errors = sum(is_external_api_error_trial(trial) for trial in trials)
        analyses += [
            ScalarResult(title="External API errors", value=errors),
            ScalarResult(
                title="External API error rate",
                value=errors / len(trials) if trials else 0.0,
            ),
        ]
        return analyses


def _get_mean_pass_hat_k(scores_by_case: Sequence[Sequence[float]], k: int) -> float:
    return sum(pass_hat_k(scores, k) for scores in scores_by_case) / len(scores_by_case)


@dataclass
class ByOriginReportEvaluator(ReportEvaluator[CaseInputs, SimulationOutput, None]):
    """For a run that mixes benchmark and pyricles cases, the average score of each
    kind separately. Only the benchmark cases' average estimates a benchmark score."""

    @override
    def evaluate(
        self, ctx: ReportEvaluatorContext[CaseInputs, SimulationOutput, None]
    ) -> list[ReportAnalysis]:
        cases_by_origin = group_by(group_trials_by_case(ctx.report), _get_origin)
        if len(cases_by_origin) < len(ORIGINS):
            return []
        scores_by_origin = {
            origin: [score for case in cases for score in case.scores]
            for origin, cases in cases_by_origin.items()
        }
        incl_scores_by_origin = {
            origin: [
                score
                for case in cases
                for score in case.scores_incl_external_api_errors
            ]
            for origin, cases in cases_by_origin.items()
        }
        return [
            ScalarResult(
                title=f"{origin} cases' average score{suffix}",
                value=sum(scores) / len(scores),
            )
            for suffix, by_origin in (
                ("", scores_by_origin),
                (f" {INCLUDED_SUFFIX}", incl_scores_by_origin),
            )
            for origin in ORIGINS
            if (scores := by_origin[origin])
        ]


def _get_origin(case: CaseTrials) -> Origin:
    if case.case_id.startswith(PYRICLES_CASE_ID_PREFIX):
        return "Pyricles"
    return "Benchmark"


@dataclass
class CostReportEvaluator(ReportEvaluator[CaseInputs, SimulationOutput, None]):
    """The run's cost: both sides, summed over every trial whose task returned.
    Per-trial averages leave out the trials an external API error cut short, which
    would pull them down.

    Summed from each trial's output, not its eval metrics: the output keeps the exact
    `Decimal` cost, while a sum of the metrics' floats can print as `0.11404819...9`.
    """

    @override
    def evaluate(
        self, ctx: ReportEvaluatorContext[CaseInputs, SimulationOutput, None]
    ) -> list[ReportAnalysis]:
        tallies_by_side = {
            "Agent": [case.output.agent_tally for case in ctx.report.cases],
            "Customer": [case.output.customer_tally for case in ctx.report.cases],
        }
        run_cost = sum(
            (tally.cost for tallies in tallies_by_side.values() for tally in tallies),
            Decimal(0),
        )
        analyses: list[ReportAnalysis] = [
            ScalarResult(title="Run cost ($)", value=float(run_cost))
        ]
        completed = [
            case.output
            for case in ctx.report.cases
            if not is_external_api_error_trial(case)
        ]
        if completed:
            agent_cost = sum((o.agent_tally.cost for o in completed), Decimal(0))
            customer_cost = sum((o.customer_tally.cost for o in completed), Decimal(0))
            agent_input_tokens = sum(o.agent_tally.input_tokens for o in completed)
            agent_cached_input_tokens = sum(
                o.agent_tally.cached_input_tokens for o in completed
            )
            agent_output_tokens = sum(o.agent_tally.output_tokens for o in completed)
            agent_responses = sum(o.agent_tally.responses for o in completed)
            customer_tool_calls = sum(
                count_customer_tool_calls(o.messages) for o in completed
            )
            customer_responses = sum(o.customer_tally.responses for o in completed)
            agent_benchmark_failures = sum(
                o.agent_tool_call_failures.benchmark for o in completed
            )
            agent_state_failures = sum(
                o.agent_tool_call_failures.state for o in completed
            )
            n = len(completed)
            analyses += [
                ScalarResult(title="Agent avg cost ($)", value=float(agent_cost / n)),
                ScalarResult(
                    title="Avg cost ($)", value=float((agent_cost + customer_cost) / n)
                ),
                ScalarResult(
                    title="Agent avg input tokens", value=agent_input_tokens / n
                ),
                ScalarResult(
                    title="Agent avg output tokens", value=agent_output_tokens / n
                ),
                ScalarResult(
                    title="Agent cached input share",
                    value=agent_cached_input_tokens / agent_input_tokens
                    if agent_input_tokens
                    else 0.0,
                ),
                ScalarResult(title="Agent avg responses", value=agent_responses / n),
                ScalarResult(
                    title="Customer avg responses", value=customer_responses / n
                ),
                ScalarResult(
                    title="Customer avg tool calls", value=customer_tool_calls / n
                ),
                ScalarResult(
                    title="Agent avg benchmark tool call failures",
                    value=agent_benchmark_failures / n,
                ),
                ScalarResult(
                    title="Agent avg state tool call failures",
                    value=agent_state_failures / n,
                ),
            ]
        analyses += [
            ScalarResult(
                title=f"{side} responses without a reported cost", value=uncosted
            )
            for side, tallies in tallies_by_side.items()
            if (uncosted := sum(tally.uncosted_responses for tally in tallies))
        ]
        prompt_chars = [
            tally.avg_prompt_chars
            for tally in tallies_by_side["Agent"]
            if tally.avg_prompt_chars is not None
        ]
        if prompt_chars:
            analyses.append(
                ScalarResult(
                    title="Agent avg prompt (chars)",
                    value=sum(prompt_chars) / len(prompt_chars),
                )
            )
        return analyses


@dataclass
class PerCaseReportEvaluator(ReportEvaluator[CaseInputs, SimulationOutput, None]):
    @override
    def evaluate(
        self, ctx: ReportEvaluatorContext[CaseInputs, SimulationOutput, None]
    ) -> ReportAnalysis:
        rows: list[list[str | int | float | bool | None]] = []
        for case in sorted(
            group_trials_by_case(ctx.report),
            key=lambda case: (ORIGINS.index(_get_origin(case)), case.case_id),
        ):
            scores = case.scores
            incl_scores = case.scores_incl_external_api_errors
            rows.append(
                [
                    case.case_id,
                    len(case.trials),
                    sum(scores) / len(scores) if scores else None,
                    sum(incl_scores) / len(incl_scores),
                    *(
                        get_mean_score(case.trials, check.key)
                        for check in BAD_TOOL_CALL_CHECKS
                    ),
                    ", ".join(trial_ending(trial) for trial in case.trials),
                ]
            )
        return TableResult(
            title="Score per case",
            columns=[
                "case_id",
                "n_trials",
                "avg_score",
                "avg_score_incl_external_api_errors",
                *(f"avg_{check.key}" for check in BAD_TOOL_CALL_CHECKS),
                "endings",
            ],
            rows=rows,
        )
