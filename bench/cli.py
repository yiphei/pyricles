# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, get_args

from pydantic_ai.settings import ThinkingEffort

from bench.dataset import CASES_BY_SET
from bench.domains.telecom.dev_set import (
    DEV_BENCHMARK_CASE_IDS,
    DEV_PYRICLES_CASE_IDS,
)
from bench.types import USER_AGENTS, CaseSet, RunConfig, UserAgentName
from pyricles.llm import LLMConfig, LLMConfigOverride
from pyricles.llm.config import OpenRouterSlug, is_reasoning_requested
from pyricles.util.undefined import UNDEFINED, Undefinable

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

REASONING_EFFORTS: Final[tuple[ThinkingEffort, ...]] = get_args(ThinkingEffort)
REASONING_OFF: Final = "off"
# What `--agent-reasoning on` / `--user-reasoning on` ask of each model: the lowest
# effort at which it actually thinks (measured by direct calls), so runs with reasoning
# on are repeatable. OpenRouter maps one effort scale onto each provider's own control,
# so a level means different things per model. GLM 5.3 Flash and Gemini 3.8 Flash
# refuse `enabled: false`.
REASONING_ON_EFFORT: Final[Mapping[OpenRouterSlug, ThinkingEffort]] = {
    "anthropic/claude-haiku-5.5": "low",
    "deepseek/deepseek-v4.1-flash-1017": "minimal",
    "openai/gpt-6-luna": "minimal",
    "google/gemini-3.8-flash": "minimal",
    "z-ai/glm-5.3-flash": "minimal",
}
REASONING_ON: Final = "on"
REASONING_CHOICES: Final = (REASONING_OFF, REASONING_ON, *REASONING_EFFORTS)
type ReasoningChoice = Literal["off", "on"] | ThinkingEffort


class _Args(argparse.Namespace):
    agent_model: str | None
    user_agent: UserAgentName | None
    user_model: str | None
    agent_reasoning: ReasoningChoice | None
    user_reasoning: ReasoningChoice | None
    no_floor: bool | None
    baseline_ass_agent: bool | None
    case_set: CaseSet | None
    case_ids: list[str] | None
    case_numbers: list[int] | None
    num_trials: int | None
    max_concurrency: int | None
    identifier: str | None
    save: Path | None
    no_save: bool | None
    logfire: bool | None


def _get_reasoning_choice(llm: LLMConfig) -> str:
    settings = llm.settings
    if "openrouter_reasoning" in settings and is_reasoning_requested(settings):
        return settings["openrouter_reasoning"].get("effort", REASONING_ON)
    return REASONING_OFF


def _build_parser(defaults: RunConfig) -> argparse.ArgumentParser:
    """No flag has a parser default: an omitted one takes its value in `defaults`."""
    parser = argparse.ArgumentParser(
        prog="python -m bench", description="Run the telecom benchmark in-house."
    )
    parser.add_argument(
        "--agent-model",
        help=(
            f"OpenRouter slug ({defaults.agent_llm.model});"
            " with the pyricles agent, a node's own override wins"
        ),
    )
    parser.add_argument(
        "--user-agent",
        choices=USER_AGENTS,
        help=(
            f"the customer agent ({defaults.user_agent}), which sets the simulation"
            " guidelines the customer follows and its default model and reasoning: "
            + "; ".join(
                f"{name}, {agent.llm.model} at {_get_reasoning_choice(agent.llm)}"
                for name, agent in USER_AGENTS.items()
            )
        ),
    )
    parser.add_argument(
        "--user-model", help="OpenRouter slug; default: the user agent's own"
    )
    parser.add_argument(
        "--agent-reasoning",
        choices=REASONING_CHOICES,
        help=(
            f"reasoning effort ({_get_reasoning_choice(defaults.agent_llm)}); `on` is"
            " the lowest effort at which the model reasons; with the pyricles agent, a"
            " node's own override wins"
        ),
    )
    parser.add_argument(
        "--user-reasoning",
        choices=REASONING_CHOICES,
        help=(
            "reasoning effort; default: the user agent's own; `on` is the lowest"
            " effort at which the model reasons"
        ),
    )
    parser.add_argument(
        "--no-floor",
        action="store_const",
        const=True,
        help=(
            "send plain slugs, so no flex endpoints: routing follows the slug's"
            " provider pin or, without one, the account's default. By default both"
            " models go to the cheapest endpoint, flex ones included (`:floor`)"
        ),
    )
    parser.add_argument(
        "--baseline-ass-agent",
        action="store_const",
        const=True,
        help=(
            "replace the pyricles agent with the no-framework baseline: one prompt with"
            " every assistant tool, on the same agent model and reasoning"
        ),
    )
    sizes = {name: len(cases) for name, cases in CASES_BY_SET.items()}
    parser.add_argument(
        "--set",
        dest="case_set",
        choices=CASES_BY_SET,
        help=(
            f"the cases to run ({defaults.case_set}): `official`, the benchmark's"
            f" {sizes['official']}; `dev`, {sizes['dev']} for iterating on a change"
            f" ({len(DEV_BENCHMARK_CASE_IDS)} from the benchmark and"
            f" {len(DEV_PYRICLES_CASE_IDS)} pyricles ones, scored separately);"
            f" `pyricles`, this project's {sizes['pyricles']}"
        ),
    )
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument(
        "--case-ids", nargs="+", help="cases of the set to run; default: all of them"
    )
    cases.add_argument(
        "--case-numbers",
        nargs="+",
        type=int,
        help=(
            "1-based positions in the set (`official` follows"
            " bench/data/telecom/tasks.json), e.g. 1 2 5"
        ),
    )
    parser.add_argument(
        "--num-trials", type=int, help=f"default: {defaults.num_trials}"
    )
    parser.add_argument(
        "--max-concurrency", type=int, help=f"default: {defaults.max_concurrency}"
    )
    parser.add_argument("--identifier")
    saving = parser.add_mutually_exclusive_group()
    saving.add_argument(
        "--save",
        type=Path,
        metavar="PATH",
        help=(
            "where to save the run, as zstd-compressed JSON (default: an auto-named"
            " file in this checkout's bench_runs/). A path ending in .json.zst names"
            " the file; any other path is a folder that gets an auto-named file."
            " Existing files and new .json paths are refused"
        ),
    )
    saving.add_argument(
        "--no-save", action="store_const", const=True, help="save nothing"
    )
    parser.add_argument(
        "--logfire",
        action="store_const",
        const=True,
        help=(
            "send the run's traces to Logfire, which needs Logfire credentials;"
            " default: nothing is sent"
        ),
    )
    return parser


def _resolve_llm(
    default: LLMConfig,
    model: str | None,
    effort: ReasoningChoice | None,
) -> LLMConfig:
    settings: dict[str, object] = {}
    if effort == REASONING_ON:
        slug = default.model if model is None else model
        effort = REASONING_ON_EFFORT.get(slug)
        if effort is None:
            raise ValueError(
                f"{slug} has no reasoning-on effort in REASONING_ON_EFFORT: pass an "
                "effort explicitly"
            )
    if effort == REASONING_OFF:
        settings["openrouter_reasoning"] = {"enabled": False}
    elif effort is not None:
        settings["openrouter_reasoning"] = {"effort": effort}
    # Raw input: validation checks the slug and the effort.
    override = LLMConfigOverride.model_validate({"model": model, "settings": settings})
    return override.apply_to(default)


def _check_case_ids(
    case_set: CaseSet, case_ids: Sequence[str], parser: argparse.ArgumentParser
) -> None:
    known = {str(case.name) for case in CASES_BY_SET[case_set]}
    unknown = [case_id for case_id in case_ids if case_id not in known]
    if unknown:
        parser.error(f"--case-ids not in the {case_set} set: {unknown}")


def _case_ids_at(
    case_set: CaseSet, numbers: Sequence[int], parser: argparse.ArgumentParser
) -> list[str]:
    cases = CASES_BY_SET[case_set]
    out_of_range = [n for n in numbers if not 1 <= n <= len(cases)]
    if out_of_range:
        parser.error(
            f"--case-numbers out of range 1-{len(cases)} of the {case_set} set:"
            f" {out_of_range}"
        )
    if len(set(numbers)) != len(numbers):
        parser.error(f"--case-numbers has duplicates: {list(numbers)}")
    return [str(cases[n - 1].name) for n in numbers]


def parse_args(
    argv: Sequence[str] | None = None,
    *,
    git_branch_name: str | None = None,
    git_worktree_name: str | None = None,
    git_commit: str | None = None,
) -> tuple[RunConfig, Undefinable[Path | None], bool]:
    """The run's config, where to save it (`UNDEFINED` for the default location,
    None for `--no-save`) and whether to send its traces to Logfire."""
    defaults = RunConfig()
    parser = _build_parser(defaults)
    args = parser.parse_args(argv, namespace=_Args())
    case_set = defaults.case_set if args.case_set is None else args.case_set
    case_ids = args.case_ids
    if case_ids is not None:
        _check_case_ids(case_set, case_ids, parser)
    if args.case_numbers is not None:
        case_ids = _case_ids_at(case_set, args.case_numbers, parser)
    user_agent = defaults.user_agent if args.user_agent is None else args.user_agent
    given: dict[str, object] = {
        "case_set": args.case_set,
        "case_ids": case_ids,
        "baseline_ass_agent": args.baseline_ass_agent,
        "price_floor": False if args.no_floor else None,
        "num_trials": args.num_trials,
        "max_concurrency": args.max_concurrency,
        "identifier": args.identifier,
    }
    config = RunConfig.model_validate(
        {
            "git_branch_name": git_branch_name,
            "git_worktree_name": git_worktree_name,
            "git_commit": git_commit,
            "agent_llm": _resolve_llm(
                defaults.agent_llm, args.agent_model, args.agent_reasoning
            ),
            "user_agent": user_agent,
            "user_llm": _resolve_llm(
                USER_AGENTS[user_agent].llm, args.user_model, args.user_reasoning
            ),
            **{name: value for name, value in given.items() if value is not None},
        }
    )
    send_to_logfire = args.logfire is True
    if args.no_save:
        return config, None, send_to_logfire
    return config, UNDEFINED if args.save is None else args.save, send_to_logfire
