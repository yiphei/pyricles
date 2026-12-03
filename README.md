# pyricles

pyricles is a framework for building conversational LLM agents as policy-enforcing
hierarchical graphs. With it, small models with reasoning off solve the telecom domain
of [τ²-bench](https://github.com/sierra-research/tau2-bench) (tau2-bench) almost
without fail.

## Results

![Pass^4 of the baseline agent and the pyricles agent, per model, on tau2-bench telecom and on the in-house telecom test set](assets/pass4.svg)

Pass^k is tau2-bench's main measure: the probability that k trials of a task all pass,
a stricter metric than the conventional pass@k. Every run has 4 trials per task, with
the agent's reasoning off.

- **pyricles (agent)** is the telecom agent built on the pyricles framework
  (`data/telecom/graph.py`).
- **Baseline (agent)** is the best agent we could write without it: one system prompt
  and every tool, on the same model, settings and harness (`bench/baseline_agent.py`).
- **The in-house test set** is this repository's own 27 tasks
  (`bench/domains/telecom/pyricles_cases.py`, run with `--set pyricles`). They keep the
  benchmark's policy and database, and add faults and customer behaviours that the
  official tasks never have.

On the benchmark's 114 tasks:

| Agent model | pyricles pass^1 | pyricles pass^4 | Baseline pass^1 | Baseline pass^4 |
| --- | --- | --- | --- | --- |
| `openai/gpt-6-luna` | 1.000 | 1.000 | 0.708 | 0.456 |
| `qwen/qwen3.8-27b` | 0.993 | 0.974 | 0.737 | 0.474 |
| `xiaomi/mimo-v2.6-flash` | 1.000 | 1.000 | 0.691 | 0.500 |
| `nvidia/nemotron-3.5-super-vl` | 0.998 | 0.991 | 0.809 | 0.570 |
| `anthropic/claude-haiku-5.5` | 1.000 | 1.000 | 0.919 | 0.737 |
| `minimax/minimax-m3` | 1.000 | 1.000 | 0.912 | 0.781 |
| `google/gemini-3.1-flash-lite` | 1.000 | 1.000 | 0.950 | 0.825 |
| `deepseek/deepseek-v4.1-flash-1017` | 1.000 | 1.000 | 0.952 | 0.860 |
| `google/gemma-4-31b-it` | 1.000 | 1.000 | 0.982 | 0.947 |
| `tencent/hy4-flash` | 1.000 | 1.000 | 0.991 | 0.965 |
| `thinkingmachines/inkling-2-mini` | 1.000 | 1.000 | 0.998 | 0.991 |

On the in-house test set's 27 tasks:

| Agent model | pyricles pass^1 | pyricles pass^4 | Baseline pass^1 | Baseline pass^4 |
| --- | --- | --- | --- | --- |
| `openai/gpt-6-luna` | 1.000 | 1.000 | 0.806 | 0.556 |
| `qwen/qwen3.8-27b` | 0.991 | 0.963 | 0.796 | 0.556 |
| `xiaomi/mimo-v2.6-flash` | 0.991 | 0.963 | 0.824 | 0.741 |
| `nvidia/nemotron-3.5-super-vl` | 0.981 | 0.963 | 0.722 | 0.519 |
| `anthropic/claude-haiku-5.5` | 1.000 | 1.000 | 0.889 | 0.741 |
| `minimax/minimax-m3` | 0.981 | 0.963 | 0.907 | 0.778 |
| `google/gemini-3.1-flash-lite` | 0.991 | 0.963 | 0.833 | 0.815 |
| `deepseek/deepseek-v4.1-flash-1017` | 1.000 | 1.000 | 0.898 | 0.852 |
| `google/gemma-4-31b-it` | 1.000 | 1.000 | 0.926 | 0.815 |
| `tencent/hy4-flash` | 1.000 | 1.000 | 0.917 | 0.889 |
| `thinkingmachines/inkling-2-mini` | 1.000 | 1.000 | 0.944 | 0.926 |

Both agents run in this repository's harness, where `deepseek/deepseek-v4.1-flash-1017`
plays the customer.

## Quickstart

Requirements: [uv](https://docs.astral.sh/uv/#installation) and an
[OpenRouter](https://openrouter.ai/) API key.

```sh
git clone https://github.com/yiphei/pyricles.git
cd pyricles
uv sync
cp .env.template .env # then set OPENROUTER_API_KEY in it
```

Run a few tasks, which spends OpenRouter credit and saves every conversation under
`bench_runs/`:

```sh
uv run python -m bench --case-numbers 1 2 5
```

Reproduce a row of the table, the pyricles agent and then the baseline:

```sh
uv run python -m bench --num-trials 4 --agent-model openai/gpt-6-luna
uv run python -m bench --num-trials 4 --agent-model openai/gpt-6-luna --baseline-ass-agent
```

`uv run python -m bench --help` lists every option.

## Repository layout

| Path | What it holds |
| --- | --- |
| `pyricles/` | The framework. `pyricles/orchestration/__init__.py` describes how a graph works. |
| `data/telecom/` | The telecom graph; the docstring of `graph.py` outlines its design. |
| `bench/` | The benchmark harness: the telecom environment, the customer simulator, tau2's grading and the baseline agent. |
| `bench_run_history/` | The saved runs behind the tables above, with every conversation of every trial. |

Each file in `bench_run_history/` is one run of one agent on one model and task set, as
zstd-compressed JSON in the shape of `SavedRun` (`bench/run.py`). Its name ends in the
model and the task set: `official` is the benchmark's 114 tasks and `pyricles` the
in-house test set. The baseline agent's runs have `baseline` in the name. To print a
run's pass^k:

```sh
zstd -dc bench_run_history/<file> | jq .pass_hat_k
```

## Coming soon

More framework capability improvements and applying the framework to the airline domain
of tau2-bench.

## Acknowledgements

The telecom environment, data and tool schemas under `bench/` are copied or adapted
from [tau2-bench](https://github.com/sierra-research/tau2-bench) by Sierra Research
(MIT), through the fork at [yiphei/tau2-bench](https://github.com/yiphei/tau2-bench);
[`NOTICE`](NOTICE) lists the files.

## Citation

```bibtex
@software{yan2026pyricles,
  author = {Yan, Yifei},
  title = {pyricles},
  year = {2026},
  url = {https://github.com/yiphei/pyricles}
}
```

## License

Apache License 2.0; see [`LICENSE`](LICENSE). The tau2-bench material under `bench/`
stays under its MIT License; see [`NOTICE`](NOTICE).
