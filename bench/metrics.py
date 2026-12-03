# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""Per-trial metrics the harness computes itself."""

from decimal import Decimal
from typing import TYPE_CHECKING, Final

from pydantic_ai.messages import (
    ERROR_OUTCOMES,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_evals import increment_eval_metric

from bench.domains.telecom.toolsets import PLAIN_FAILURE
from bench.types import (
    Requestor,
    ResponseTally,
    ToolCallFailureTally,
    collect_tool_calls,
)
from pyricles.llm.model import get_reported_cost
from pyricles.message.entries import SystemPrompt
from pyricles.orchestration.schemas.state_tool_names import is_state_tool_name

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pydantic_ai.messages import ModelMessage

    from bench.types import Message, SimulationOutput

# The harness's own trial eval metrics, next to pydantic-evals' span-derived `cost` and
# `requests`, which cover both sides and every attempt.
AGENT_AVG_PROMPT_CHARS_KEY: Final = "agent_avg_prompt_chars"
AGENT_CACHED_INPUT_TOKENS_KEY: Final = "agent_cached_input_tokens"
AGENT_COST_KEY: Final = "agent_cost"
AGENT_FAILED_BENCHMARK_TOOL_CALLS_KEY: Final = "agent_failed_benchmark_tool_calls"
AGENT_FAILED_STATE_TOOL_CALLS_KEY: Final = "agent_failed_state_tool_calls"
AGENT_INPUT_TOKENS_KEY: Final = "agent_input_tokens"
AGENT_OUTPUT_TOKENS_KEY: Final = "agent_output_tokens"
AGENT_RESPONSES_KEY: Final = "agent_responses"
AGENT_UNCOSTED_RESPONSES_KEY: Final = "agent_uncosted_responses"
CUSTOMER_COST_KEY: Final = "customer_cost"
CUSTOMER_RESPONSES_KEY: Final = "customer_responses"
CUSTOMER_TOOL_CALLS_KEY: Final = "customer_tool_calls"
CUSTOMER_UNCOSTED_RESPONSES_KEY: Final = "customer_uncosted_responses"


def is_counted_response(response: ModelResponse) -> bool:
    """Whether `response` is a turn in the conversation: anything but a response made
    of orchestration-framework state updates alone (`update_state_<field>` calls with
    no text)."""
    has_text = any(
        isinstance(part, TextPart) and part.content.strip() for part in response.parts
    )
    tool_names = [p.tool_name for p in response.parts if isinstance(p, ToolCallPart)]
    if has_text or not tool_names:
        return True
    return not all(is_state_tool_name(name) for name in tool_names)


def tally_responses(messages: Iterable[ModelMessage | SystemPrompt]) -> ResponseTally:
    """Tally one side's `ModelResponse`s.

    An automated response, which the conversation made without a model (no
    `model_name`), counts as a turn like a model's but has no cost to report and no
    prompt. Tokens are summed over every response, counted as a turn or not.

    The prompt in effect is the latest one before the response: a Pydantic AI agent
    stamps it on every request as `instructions`, while the graph's history records
    each version as a `SystemPrompt` entry, which can fall between a request and its
    response.
    """
    responses = uncosted_responses = model_responses = prompt_chars = 0
    input_tokens = cached_input_tokens = output_tokens = 0
    cost = Decimal(0)
    prompt = ""
    for message in messages:
        if isinstance(message, SystemPrompt):
            prompt = message.text
            continue
        if isinstance(message, ModelRequest):
            if message.instructions is not None:
                prompt = message.instructions
            continue
        responses += int(is_counted_response(message))
        input_tokens += message.usage.input_tokens
        cached_input_tokens += message.usage.cache_read_tokens
        output_tokens += message.usage.output_tokens
        reported = get_reported_cost(message)
        if reported is not None:
            cost += reported
        if message.model_name is not None:
            model_responses += 1
            prompt_chars += len(prompt)
            uncosted_responses += int(reported is None)
    return ResponseTally(
        responses=responses,
        cost=cost,
        uncosted_responses=uncosted_responses,
        input_tokens=input_tokens,
        cached_input_tokens=cached_input_tokens,
        output_tokens=output_tokens,
        avg_prompt_chars=prompt_chars / model_responses if model_responses else None,
    )


def _is_failed_result(part: ToolReturnPart) -> bool:
    # Pydantic AI types `metadata` as `Any`.
    return part.outcome in ERROR_OUTCOMES or part.metadata is PLAIN_FAILURE  # pyright: ignore[reportAny]


def tally_tool_call_failures(
    messages: Iterable[ModelMessage | SystemPrompt],
) -> ToolCallFailureTally:
    """A failed call to a name shaped like a state tool's (`update_state_<field>`)
    counts as a state failure even if the field does not exist; any other failed call,
    to a benchmark tool or an unknown name, counts as a benchmark failure."""
    benchmark = state = 0
    for message in messages:
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            if isinstance(part, ToolReturnPart) and _is_failed_result(part):
                if is_state_tool_name(part.tool_name):
                    state += 1
                else:
                    benchmark += 1
    return ToolCallFailureTally(benchmark=benchmark, state=state)


def count_customer_tool_calls(messages: Iterable[Message]) -> int:
    """Includes failed calls and calls the environment never ran."""
    return sum(
        call.requestor is Requestor.USER for call in collect_tool_calls(messages)
    )


def record_metrics(output: SimulationOutput) -> None:
    """Record the trial's eval metrics: on its Logfire span and in the report.
    pydantic-evals records no zero increment, so a zero metric is absent there."""
    agent, customer = output.agent_tally, output.customer_tally
    failures = output.agent_tool_call_failures
    increment_eval_metric(AGENT_COST_KEY, float(agent.cost))
    if agent.avg_prompt_chars is not None:
        increment_eval_metric(AGENT_AVG_PROMPT_CHARS_KEY, agent.avg_prompt_chars)
    increment_eval_metric(AGENT_INPUT_TOKENS_KEY, agent.input_tokens)
    increment_eval_metric(AGENT_CACHED_INPUT_TOKENS_KEY, agent.cached_input_tokens)
    increment_eval_metric(AGENT_OUTPUT_TOKENS_KEY, agent.output_tokens)
    increment_eval_metric(AGENT_RESPONSES_KEY, agent.responses)
    increment_eval_metric(AGENT_UNCOSTED_RESPONSES_KEY, agent.uncosted_responses)
    increment_eval_metric(AGENT_FAILED_BENCHMARK_TOOL_CALLS_KEY, failures.benchmark)
    increment_eval_metric(AGENT_FAILED_STATE_TOOL_CALLS_KEY, failures.state)
    increment_eval_metric(CUSTOMER_COST_KEY, float(customer.cost))
    increment_eval_metric(CUSTOMER_RESPONSES_KEY, customer.responses)
    increment_eval_metric(CUSTOMER_UNCOSTED_RESPONSES_KEY, customer.uncosted_responses)
    increment_eval_metric(
        CUSTOMER_TOOL_CALLS_KEY, count_customer_tool_calls(output.messages)
    )
