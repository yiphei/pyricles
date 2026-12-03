# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""Run telecom cases through pydantic-evals, print the report and save it."""

import asyncio
import dataclasses
import math
import os
import re
import shutil
import subprocess
import tempfile
from compression import zstd
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, TYPE_CHECKING, Final, override

import logfire
from dotenv import load_dotenv
from opentelemetry import trace
from pydantic import TypeAdapter
from pydantic_ai.messages import ModelMessage
from pydantic_evals.lifecycle import CaseLifecycle
from pydantic_evals.reporting import ReportCase

from bench.baseline_agent import BaselineAgent
from bench.cli import parse_args
from bench.dataset import load_dataset
from bench.evaluators import (
    BAD_TOOL_CALL_CHECKS,
    SCORE_KEY,
    PassHatK,
    case_id,
    get_pass_hat_ks,
    group_trials_by_case,
    is_external_api_error_trial,
)
from bench.pyricles_agent import PyriclesAgent
from bench.simulation import run_simulation
from bench.types import (
    AgentHistory,
    CaseInputs,
    RunConfig,
    SimulationOutput,
)
from bench.user_simulator import UserSimulator, load_guidelines
from pyricles.llm import (
    build_model,
    make_model_factory,
    open_provider,
)
from pyricles.util.grouping import group_by
from pyricles.util.pydantic import DefaultBaseModel
from pyricles.util.types import JsonObject
from pyricles.util.undefined import Undefinable, is_defined

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic_ai.providers.openrouter import OpenRouterProvider

    from bench.domains.telecom.environment import TelecomEnvironment
    from bench.simulation import AgentFactory, AgentParticipant, UserFactory
    from bench.types import GradedTrial, TelecomReport, Trial

# Raised from the SDK's default of 2048: a few hundred concurrent trials fill that
# faster than it drains, and every span past it is dropped from the trace.
OTEL_BSP_MAX_QUEUE_SIZE: Final = "OTEL_BSP_MAX_QUEUE_SIZE"
SPAN_QUEUE_SIZE: Final = 200_000
# Raised from the SDK's 10: under a run's load Logfire can answer that slowly, and a
# timed-out batch goes to a retry queue that is lost when the process exits.
OTEL_EXPORTER_OTLP_TRACES_TIMEOUT: Final = "OTEL_EXPORTER_OTLP_TRACES_TIMEOUT"
SPAN_EXPORT_TIMEOUT_S: Final = 60
# Where `logfire init use` writes the project's write token.
CREDENTIALS_FILE: Final = "logfire_credentials.json"
# Gitignored, so a run saved in a git worktree is deleted with the worktree.
DEFAULT_SAVE_FOLDER: Final = Path(__file__).parents[1] / "bench_runs"
# A run's message histories take it to hundreds of megabytes raw, a few compressed.
SAVE_FILE_SUFFIX: Final = ".json.zst"
# A new `--save` path with this suffix is refused, so that one typed out of habit is
# not taken as a folder name.
UNCOMPRESSED_SAVE_FILE_SUFFIX: Final = ".json"
MAX_SAVE_NAME_SEGMENT_CHARS: Final = 40
# A larger diff of the uncommitted changes is left out of the saved run.
MAX_GIT_DIFF_BYTES: Final = 1_000_000
_GIT_DIFF_CHUNK_BYTES: Final = 1 << 16
MAX_UNTRACKED_FILES_NAMED: Final = 10
_UNSAFE_SAVE_NAME_CHARS: Final = re.compile(r"[^A-Za-z0-9._-]")


def _git_output(*args: str) -> str | None:
    """Stripped stdout of `git <args>`; None without git, on failure, or when blank."""
    git_path = shutil.which("git")
    if git_path is None:
        return None
    try:
        result = subprocess.run(  # noqa: S603
            [git_path, *args], capture_output=True, text=True, check=True
        )
    except subprocess.CalledProcessError:
        return None
    return result.stdout.strip() or None


def get_current_git_branch_name() -> str | None:
    return _git_output("rev-parse", "--abbrev-ref", "HEAD")


def get_current_git_commit() -> str | None:
    return _git_output("rev-parse", "HEAD")


def get_current_git_worktree_name() -> str | None:
    """Folder name of the checkout this runs from: a linked worktree or the main one."""
    toplevel = _git_output("rev-parse", "--show-toplevel")
    if toplevel is None:
        return None
    return Path(toplevel).name or None


class UncommittedChanges(DefaultBaseModel):
    """The checkout's uncommitted changes when the run started."""

    # One patch against the commit, covering tracked and untracked files. Binary files
    # appear by name only and gitignored files are left out. None when the patch is
    # larger than `MAX_GIT_DIFF_BYTES`.
    diff: str | None


def _read_uncommitted_changes(
    git_path: str, toplevel: str, index_path: Path
) -> UncommittedChanges | None:
    """The patch from the commit to the working tree; None when git fails.

    `git diff` leaves out untracked files, so they are first marked as about to be
    added, in a copy of the index. The patch is read in chunks and dropped once past
    the limit, so a huge untracked file is never held in memory.
    """
    with tempfile.TemporaryDirectory(prefix="bench-git-index-") as folder:
        index_copy = Path(folder) / "index"
        env = {**os.environ, "GIT_INDEX_FILE": str(index_copy)}
        try:
            shutil.copyfile(index_path, index_copy)
            subprocess.run(  # noqa: S603
                [git_path, "add", "--intent-to-add", "--all"],
                cwd=toplevel,
                env=env,
                capture_output=True,
                check=True,
            )
        except OSError, subprocess.CalledProcessError:
            return None
        # Override the user's git config: plain paths with the `a/` and `b/` prefixes
        # that `git apply` expects, no colors, and git's built-in diff.
        process: subprocess.Popen[bytes] = subprocess.Popen(  # noqa: S603
            [
                git_path,
                "-c",
                "core.quotepath=off",
                "diff",
                "--no-color",
                "--no-ext-diff",
                "--src-prefix=a/",
                "--dst-prefix=b/",
                "HEAD",
            ],
            cwd=toplevel,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        size = 0
        chunks: list[bytes] = []
        with process:
            assert process.stdout is not None  # noqa: S101 -- set by `stdout=PIPE`
            stdout: IO[bytes] = process.stdout
            while chunk := stdout.read(_GIT_DIFF_CHUNK_BYTES):
                size += len(chunk)
                if size > MAX_GIT_DIFF_BYTES:
                    chunks.clear()
                else:
                    chunks.append(chunk)
        if process.returncode != 0:
            return None
    if size > MAX_GIT_DIFF_BYTES:
        return UncommittedChanges(diff=None)
    # A file's bytes need not be UTF-8, and the patch is saved as JSON text.
    return UncommittedChanges(diff=b"".join(chunks).decode(errors="replace"))


def get_uncommitted_changes() -> UncommittedChanges | None:
    """None without git, outside a checkout, or when git fails."""
    git_path = shutil.which("git")
    toplevel = _git_output("rev-parse", "--show-toplevel")
    index_path = _git_output(
        "rev-parse", "--path-format=absolute", "--git-path", "index"
    )
    if git_path is None or toplevel is None or index_path is None:
        return None
    return _read_uncommitted_changes(git_path, toplevel, Path(index_path))


def get_untracked_file_names() -> list[str]:
    """The files git neither tracks nor ignores, as paths from the checkout root."""
    toplevel = _git_output("rev-parse", "--show-toplevel")
    if toplevel is None:
        return []
    names = _git_output(
        "-C",
        toplevel,
        "-c",
        "core.quotepath=off",
        "ls-files",
        "--others",
        "--exclude-standard",
    )
    return [] if names is None else names.splitlines()


class ScoreInSpanName(CaseLifecycle[CaseInputs, SimulationOutput, None]):
    """Put the score, or why there is none, and any bad tool call counts in the case's
    Logfire span name, so they stand out in the trace."""

    @override
    async def teardown(self, result: Trial | None) -> None:
        scores = result.scores if isinstance(result, ReportCase) else {}
        score = scores.get(SCORE_KEY)
        if score is not None:
            label = f"score={score.value:g}"
        elif result is not None and is_external_api_error_trial(result):
            label = "no score (external API error)"
        else:
            label = "no score"
        for check in BAD_TOOL_CALL_CHECKS:
            count = scores.get(check.key)
            if count is not None and count.value:
                label += f" {check.key}={count.value:g}"
        trace.get_current_span().set_attribute(
            "logfire.msg", f"case: {self.case.name} {label}"
        )


async def run_benchmark(
    config: RunConfig, *, agent_factory: AgentFactory, user_factory: UserFactory
) -> TelecomReport:
    async def simulate(inputs: CaseInputs) -> SimulationOutput:
        return await run_simulation(
            inputs, config, agent_factory=agent_factory, user_factory=user_factory
        )

    return await load_dataset(config.case_set, config.case_ids).evaluate(
        simulate,
        name=config.get_run_name(),
        max_concurrency=config.max_concurrency,
        repeat=config.num_trials,
        lifecycle=ScoreInSpanName,
        metadata=config.model_dump(mode="json"),
    )


def llm_factories(
    config: RunConfig, provider: OpenRouterProvider
) -> tuple[AgentFactory, UserFactory]:
    # Shared by every trial, so each slug's model is built once per run.
    agent_models = make_model_factory(provider, price_floor=config.price_floor)
    user_model = build_model(
        config.user_llm.model, provider, price_floor=config.price_floor
    )

    guidelines = load_guidelines(config.user_agent)

    def build_agent(env: TelecomEnvironment) -> AgentParticipant:
        if config.baseline_ass_agent:
            return BaselineAgent(
                model=agent_models(config.agent_llm.model),
                settings=config.agent_llm.settings,
                env=env,
            )
        return PyriclesAgent(llm=config.agent_llm, model_factory=agent_models, env=env)

    return (
        build_agent,
        lambda env, scenario: UserSimulator(
            model=user_model,
            settings=config.user_llm.settings,
            guidelines=guidelines,
            scenario=scenario,
            env=env,
        ),
    )


# Dumped with `serialize_as_any`, so that the fields the pyricles parts add to
# Pydantic AI's (`pyricles_tool_call_id`) are kept.
_AGENT_HISTORY_ADAPTER: Final = TypeAdapter[AgentHistory](AgentHistory)
_CUSTOMER_HISTORY_ADAPTER: Final = TypeAdapter(list[ModelMessage])


class SavedTrial(DefaultBaseModel):
    # None for a trial with no score. That is a trial ended by an external API error,
    # which pass^k leaves out, or one whose grading raised, which pass^k counts as 0.
    reward: float | None
    output: SimulationOutput
    # Plain JSON: the message types would refuse what the pyricles parts add, so a
    # pyricles run's file would not load back.
    agent_history: list[JsonObject]
    customer_history: list[JsonObject]


class SavedRun(DefaultBaseModel):
    config: RunConfig
    # None when git could not read them.
    uncommitted_changes: UncommittedChanges | None
    # None for a run that sent no traces.
    trace_id: str | None = None
    pass_hat_k: list[PassHatK]
    trials_by_case_id: dict[str, list[SavedTrial]]
    # Error messages of the trials whose task raised; they have no output.
    failures_by_case_id: dict[str, list[str]]
    # Error messages of the trials whose grading raised; their trial is saved above.
    grading_failures_by_case_id: dict[str, list[str]]


def get_save_file_name(config: RunConfig, started_at: datetime) -> str:
    """The start time to the millisecond, so that names do not collide, followed by
    the details that tell runs apart."""
    parts = [
        f"{started_at:%Y%m%dT%H%M%S}.{started_at.microsecond // 1000:03d}Z",
        *config.get_markers(),
        config.git_worktree_name,
        config.identifier,
        config.agent_llm.model.rpartition("/")[2],
        f"{config.case_set}-cases" if config.case_ids else config.case_set,
    ]
    return (
        "-".join(
            _UNSAFE_SAVE_NAME_CHARS.sub("_", part)[:MAX_SAVE_NAME_SEGMENT_CHARS]
            for part in parts
            if part
        )
        + SAVE_FILE_SUFFIX
    )


def get_save_path(save: Path, config: RunConfig) -> Path:
    """Return the file the run is saved to.

    That is `save` itself, unless `save` is a folder (an existing one, or a new path
    not ending in `.json.zst`), in which case an auto-named file in it is used. Exits
    before the run if the file already exists, cannot be written, or is a new path
    ending in `.json`."""
    is_new = not save.exists()
    if is_new and save.name.endswith(UNCOMPRESSED_SAVE_FILE_SUFFIX):
        raise SystemExit(
            f"--save: a run is saved compressed; name the file"
            f" {save.with_name(save.name + '.zst')} or pass a folder"
        )
    is_folder = save.is_dir() or (is_new and not save.name.endswith(SAVE_FILE_SUFFIX))
    path = save / get_save_file_name(config, datetime.now(UTC)) if is_folder else save
    if path.exists() or path.is_symlink():
        raise SystemExit(f"--save: {path} already exists; pass a new file or a folder")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise SystemExit(f"--save: cannot create {path.parent}: {error}") from error
    if not os.access(path.parent, os.W_OK):
        raise SystemExit(f"--save: cannot write to {path.parent}")
    return path


def resolve_save_path(save: Undefinable[Path | None], config: RunConfig) -> Path | None:
    if save is None:
        return None
    return get_save_path(save if is_defined(save) else DEFAULT_SAVE_FOLDER, config)


def _write_new_file(path: Path, content: bytes) -> None:
    """`path` must not exist yet; a failed write removes the partial file."""
    file = path.open("xb")
    try:
        with file:
            file.write(content)
    except OSError:
        path.unlink(missing_ok=True)
        raise


def _get_saved_trial(trial: GradedTrial, *, with_histories: bool) -> SavedTrial:
    output = trial.output
    score = trial.scores.get(SCORE_KEY)
    reward = None if score is None else float(score.value)
    if not with_histories:
        return SavedTrial(
            reward=reward, output=output, agent_history=[], customer_history=[]
        )
    # Built with `model_validate` because the adapters' dumps are typed `Any`.
    return SavedTrial.model_validate(
        {
            "reward": reward,
            "output": output,
            "agent_history": _AGENT_HISTORY_ADAPTER.dump_python(
                output.get_agent_history(), mode="json", serialize_as_any=True
            ),
            "customer_history": _CUSTOMER_HISTORY_ADAPTER.dump_python(
                output.get_customer_history(), mode="json", serialize_as_any=True
            ),
        }
    )


def _encode_saved_run(
    report: TelecomReport,
    config: RunConfig,
    uncommitted_changes: UncommittedChanges | None,
    *,
    with_histories: bool,
) -> bytes:
    cases_by_case_id = group_by(report.cases, case_id)
    saved_run = SavedRun(
        config=config,
        uncommitted_changes=uncommitted_changes,
        trace_id=report.trace_id,
        pass_hat_k=get_pass_hat_ks(group_trials_by_case(report)),
        trials_by_case_id={
            name: [
                _get_saved_trial(case, with_histories=with_histories) for case in cases
            ]
            for name, cases in cases_by_case_id.items()
        },
        failures_by_case_id={
            name: [failure.error_message for failure in failures]
            for name, failures in group_by(report.failures, case_id).items()
        },
        grading_failures_by_case_id={
            name: messages
            for name, cases in cases_by_case_id.items()
            if (
                messages := [
                    f.error_message for case in cases for f in case.evaluator_failures
                ]
            )
        },
    )
    return zstd.compress(saved_run.model_dump_json().encode())


def save_report(
    report: TelecomReport,
    config: RunConfig,
    path: Path,
    uncommitted_changes: UncommittedChanges | None,
) -> str | None:
    """Save the run to `path`.

    Returns None if the whole run was saved, otherwise a message saying what was lost
    or where the run went instead. A paid run must not be lost, so histories that
    cannot be serialized (they hold whatever the models returned) are left out, and a
    failed write falls back to a temp file.
    """
    histories_error: Exception | None = None
    try:
        content = _encode_saved_run(
            report, config, uncommitted_changes, with_histories=True
        )
    except Exception as error:  # noqa: BLE001 -- whatever it is, save the rest
        histories_error = error
        content = _encode_saved_run(
            report, config, uncommitted_changes, with_histories=False
        )
    failures: list[str] = []
    saved_to: Path | None = path
    try:
        _write_new_file(path, content)
    except OSError as error:
        try:
            fd, fallback = tempfile.mkstemp(
                prefix="bench-run-", suffix=SAVE_FILE_SUFFIX
            )
            with os.fdopen(fd, "wb") as file:
                file.write(content)
        except OSError as fallback_error:
            saved_to = None
            failures.append(
                f"Could not save the run to {path} ({error}) nor to a temp file"
                f" ({fallback_error})"
                + (
                    ""
                    if report.trace_id is None
                    else f"; its spans are in Logfire trace {report.trace_id}"
                )
            )
        else:
            saved_to = Path(fallback)
            failures.append(
                f"Could not save the run to {path} ({error}); saved it to {fallback}"
            )
    if histories_error is not None:
        # Include where the run went, since the caller prints the path only when the
        # whole run was saved.
        failures.append(
            "Could not save the message histories"
            f" ({type(histories_error).__name__}: {histories_error})"
            + (
                ""
                if saved_to is None
                else f"; saved the run to {saved_to} without them"
            )
        )
    return "\n".join(failures) or None


async def _main(
    config: RunConfig,
    save_path: Path | None,
    uncommitted_changes: UncommittedChanges | None,
    *,
    send_to_logfire: bool,
) -> None:
    max_connections = math.ceil(1.3 * config.max_concurrency)
    async with open_provider(
        api_key=os.environ["OPENROUTER_API_KEY"], max_connections=max_connections
    ) as provider:
        agent_factory, user_factory = llm_factories(config, provider)
        report = await run_benchmark(
            config, agent_factory=agent_factory, user_factory=user_factory
        )
    if not send_to_logfire:
        # The spans were only local, so the id names a trace that exists nowhere.
        report = dataclasses.replace(report, trace_id=None)
    # Saved before anything is printed, so a printing error cannot lose the run.
    failure = (
        None
        if save_path is None
        else save_report(report, config, save_path, uncommitted_changes)
    )
    report.print(include_input=False, include_output=False)
    if report.trace_id is not None:
        print(f"Logfire trace id: {report.trace_id}")  # noqa: T201 -- CLI output
    if failure is not None:
        raise SystemExit(failure)
    if save_path is not None:
        print(f"Saved run: {save_path}")  # noqa: T201 -- CLI output


def _print_untracked_files_notice(names: Sequence[str]) -> None:
    """Warn that untracked files go into the saved run's diff. A saved run may be
    published, and only `.gitignore` keeps a file out of it."""
    if not names:
        return
    named = ", ".join(names[:MAX_UNTRACKED_FILES_NAMED])
    more = len(names) - MAX_UNTRACKED_FILES_NAMED
    print(  # noqa: T201 -- CLI output
        f"The saved run will include {len(names)} untracked file(s), binary ones"
        f" by name only: {named}{f' and {more} more' if more > 0 else ''}"
    )


def require_logfire_credentials() -> None:
    """Exit before a `--logfire` run unless Logfire has a write token.

    Without this, `logfire.configure` raises with a message that knows nothing of
    `--logfire`.
    """
    creds_dir = Path(os.environ.get("LOGFIRE_CREDENTIALS_DIR", ".logfire"))
    if os.environ.get("LOGFIRE_TOKEN") or (creds_dir / CREDENTIALS_FILE).is_file():
        return
    raise SystemExit(
        "Logfire is not configured, so this run would not be traced. Set"
        " LOGFIRE_TOKEN or run `uv run logfire init use --name <project>` first. To run"
        " untraced instead, use `uv run python -m bench ...` without --logfire, which"
        " `just bench` always passes."
    )


def main(argv: Sequence[str] | None = None) -> None:
    load_dotenv()
    config, save, send_to_logfire = parse_args(
        argv,
        git_branch_name=get_current_git_branch_name(),
        git_worktree_name=get_current_git_worktree_name(),
        git_commit=get_current_git_commit(),
    )
    if send_to_logfire:
        require_logfire_credentials()
    else:
        print(  # noqa: T201 -- CLI output
            "Not sending traces to Logfire (pass --logfire, or use `just bench`)"
        )
    save_path = resolve_save_path(save, config)
    # Read before the run, not at saving: the checkout can change during a long run.
    uncommitted_changes = None if save_path is None else get_uncommitted_changes()
    # A diff over the limit is not saved, so neither are the files' contents.
    if uncommitted_changes is not None and uncommitted_changes.diff is not None:
        _print_untracked_files_notice(get_untracked_file_names())
    os.environ.setdefault(OTEL_BSP_MAX_QUEUE_SIZE, str(SPAN_QUEUE_SIZE))
    os.environ.setdefault(OTEL_EXPORTER_OTLP_TRACES_TIMEOUT, str(SPAN_EXPORT_TIMEOUT_S))
    # Configure Logfire even for an untraced run. Its spans then stay local, and the
    # report reads its per-case request metrics from them.
    logfire.configure(
        send_to_logfire=send_to_logfire,
        console=False,
        # Off: it blanks whole values for words like "auth", which Pydantic AI's
        # preamble contains, and a run's traces hold no secrets, since the API key
        # goes in a header.
        scrubbing=False,
    )
    logfire.instrument_pydantic_ai()
    asyncio.run(
        _main(config, save_path, uncommitted_changes, send_to_logfire=send_to_logfire)
    )
