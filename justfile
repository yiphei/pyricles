# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

import? 'justfile.dev'

# Show available recipes
default:
    @just --list

deps-check:
    uv lock --check

# Pass extra ruff flags (e.g. `just lint --fix`).
lint *args:
    uv run ruff check . {{args}}

fix-lint: (lint "--fix")

# Default `--check`; pass other ruff flags to override.
format *args="--check":
    uv run ruff format . {{args}}

fix-format: (format "")

type-check:
    uv run basedpyright

# Every Python static check (deps, lint, format, type).
py-static-check: deps-check fix-lint fix-format lint format type-check

semgrep := "uv run --isolated --only-group semgrep semgrep"
semgrep_scan := semgrep + " scan --error --metrics=off --disable-version-check --quiet"

# `skips-validation` must not be silenced with `# nosemgrep`, so it runs a second time
# with those comments ignored.
#
# Run each Semgrep rule on the paths it names.
semgrep-check:
    {{semgrep_scan}} --config pyricles/lint/semgrep/ .
    {{semgrep_scan}} --config pyricles/lint/semgrep/skips-validation.yml --disable-nosem .

# Check the authored length of the messages the graphs build: errors, reminders, texts.
text-limits-check:
    uv run python -m pyricles.lint.text_limits data

# Run telecom cases traced to Logfire, which needs credentials. See `just bench --help`.
[positional-arguments]
bench *args:
    uv run python -m bench --logfire "$@"

# Every static check: Python, Semgrep and the text limits.
static-check: py-static-check semgrep-check text-limits-check
