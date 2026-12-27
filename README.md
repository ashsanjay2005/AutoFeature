<div align="center">

# AutoFeaTune

**An AI agent that engineers features while you sleep.**

Inspired by [Andrej Karpathy's](https://karpathy.ai/) philosophy of letting AI systems run autonomously on well-defined tasks.

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

</div>

---

Point it at a CSV. Write two sentences about what you're predicting. Walk away.

The agent reads your data, forms a hypothesis, writes a feature transform, trains XGBoost, and decides whether to keep it — all in a loop. A persistent memory graph accumulates every experiment, every SHAP score, every failed attempt. The next session picks up exactly where the last one left off, armed with everything it learned.

The loop only moves forward. If a feature doesn't improve the composite score, the git ratchet snaps back to the last known-good state and the agent tries something else.

---

## Benchmark

[Explore the interactive results](https://ashsanjay2005.github.io/AutoFeature/) · [Replay from source](benchmark/README.md) · [Download the trial records](docs/results.json)

Ten public datasets, four search setups and 120 agent trials. On the held-out rows, tools with graph memory disabled beat raw features on five datasets and tied on five. Across both interfaces, enabling graph memory won one paired comparison, tied ten and lost nine. This is a single-seed pilot. The table in the dashboard lets you compare those results with the validation scores used for selection.

## What it looks like

**Experiment progress — scores, deltas, SHAP importance, live hypothesis tracking:**

![Experiment Progress](static/images/expprogress.png)

**Memory graph — every feature, experiment, hypothesis, and column relationship:**

![Memory Graph](static/images/Graph.png)

---

## How it works

```
You write:
  config.yaml   ← dataset path, target column, metric
  program.md    ← what you're predicting, domain knowledge, ideas

The agent loops:
  1. Read memory graph — what worked, what failed, what's untried
  2. Form a hypothesis — write it to the graph before touching any code
  3. Edit features.py — one targeted transform at a time
  4. Train — XGBoost cross-validation with an optional feature penalty
  5. Ratchet — kept? commit. dropped? revert. repeat.

Stops when:
  • Time budget exceeded
  • N consecutive failures with no improvement path
  • You manually intervene
```

Queries and discovery use the first training fold. The harness passes an empty test frame during search. The agent must fit target-aware transforms out of fold. Check the generated code before relying on the results.

---

## Why this is different

**Memory compounds across sessions.** Reusing the same evaluation settings preserves history. Changing the dataset, folds, seed or feature penalty archives the previous graph and `results.tsv` together under matching filenames in `db/`. Experiment IDs start at 1 in the new graph and results file. This update also archives graphs from the older split protocol. It tracks which transform families win on your dataset, which columns are exhausted, which hypotheses were wrong.

**One file, total control.** The agent only edits `features.py`. The training harness is fixed. You always know exactly what the agent changed and why.

**Git rollback.** The agent commits accepted transforms and restores rejected ones. A better cross-validation score does not guarantee a better held-out result.

**SHAP-informed pruning.** After every kept experiment, SHAP values are written to the memory graph. The agent uses them to identify dead features, high-variance features, and untapped columns — not gut instinct.

**Discovery phase finds hidden structure.** Before the loop starts, the system scans for invariant expressions, entity keys, and column relationships that raw feature engineering would miss entirely.

---

## How to Use

> **Requirements:** Python 3.12+, [uv](https://docs.astral.sh/uv/getting-started/installation/), and an AI coding agent.

### 1. Clone and install

```bash
git clone https://github.com/ashsanjay2005/AutoFeature.git
cd AutoFeature
uv sync
```

### 2. Try the demo (optional)

Run this in a fresh clone. The demo downloads California Housing and replaces `config.yaml` and `program.md`. It keeps your current `features.py`, which starts as a passthrough.

```bash
uv run autoresearch demo
uv run autoresearch discover
uv run python -m autoresearch_tabular.train --description "baseline: passthrough"
```

### 3. Set up your own dataset

Edit `config.yaml` to point at your CSV, set the target column and metric. Then fill in `program.md` with any domain knowledge — what you're predicting, what signals to look for, what to avoid. The more you put here, the better the agent performs.

```bash
# Or use the interactive wizard:
uv run autoresearch setup data/my_data.csv
```

### 4. Initialize (optional if using the wizard)

```bash
uv run autoresearch init       # sets up git ratchet + memory graph
uv run autoresearch prepare    # loads data, creates splits, registers columns
uv run autoresearch discover   # scans for hidden structure (can take 10–20 min — let it finish)
```

### 5. Hand off to an AI agent

Open your AI coding agent of choice (Claude Code, Cursor, Windsurf, etc.) in a dedicated checkout and tell it:

> **"Follow `AGENTS.md` exactly. Do not stop until the stop condition is hit."**

The agent reads `AGENTS.md`, enters the feature engineering loop, and runs until it hits the stop condition or you manually intervene. You can leave it running overnight.

---

## Controlled search with Claude Code or Codex

Use the MCP server when you want the agent to propose features while Python owns training, Git and evaluation. It runs separately from the editable `features.py` workflow. After `uv sync --locked`, point `config.yaml` at your CSV relative to the config file. Choose a fresh directory outside your checkout.

```bash
uv run --locked autofeature init ../search --config config.yaml --trials 10
uv run --locked autofeature serve ../search
```

The second command speaks MCP over stdio. Configure your client to launch it, using absolute paths. For example, use this server entry with a JSON-based MCP client.

```json
{
  "mcpServers": {
    "autofeature": {
      "command": "uv",
      "args": ["--directory", "/path/to/AutoFeature", "run", "--locked", "autofeature", "serve", "/path/to/search"]
    }
  }
}
```

Give the agent the predictor names printed by `init`, the task description and access only to these tools. Keep the data and run directory outside the agent's filesystem access. The server limits what tools reveal, but cannot isolate a client with independent shell or file access.

| Tool | Behavior |
| --- | --- |
| `get_status()` | Reports remaining trials, query budget, seconds, consecutive failures, pending proposal, current recipe and best CV score. Stop when `stop` is set. |
| `inspect_memory()` | Returns recent experiments, best-model SHAP values, failed attempts and untargeted columns. With `--no-memory`, the audit graph is still written and history is hidden. |
| `query_data(columns)` | Reports counts, missingness and numeric correlations on the first training fold only. Excludes target and excluded columns. |
| `propose_hypothesis(text, predicted_delta, steps)` | Reserves one hypothesis with a nonnegative expected improvement and up to three row-local transforms. |
| `run_experiment(hypothesis_id)` | Consumes one trial, runs CV, commits an improvement in the private run repository or restores the previous recipe. |

For example, `[{"op":"ratio","a":"income","b":"age"},{"op":"square","a":"af_1"}]` adds two features to an empty recipe. Other operations are `product`, `sum`, `difference`, `abs_diff` and unary `log_abs` (log of one plus the absolute value). Division by zero gives a missing value. The evaluator learns imputation values on the training fold. Accepted outputs keep their sequential `af_` names. Reserve that prefix for generated features.

The deadline limits when a fit may start. An in-flight fit can finish. The defaults allow 20 queries and stop after five consecutive failures. A rejected candidate counts as a failure. To finish, disconnect the agent and run the operator command.

```bash
uv run --locked autofeature finalize ../search
```

This seals the search before fitting raw and selected recipes on all pre-holdout rows and scoring the reserved partition. Repeating it returns the cached result. The accepted recipe is in `../search/candidate/recipe.json`. Keep the run directory private since its graph contains dataset statistics and paths.

## Bring your own dataset

```bash
# Interactive setup
uv run autoresearch setup data/my_data.csv

# Or edit config.yaml directly
data_path: data/my_data.csv
target: price
metric: rmse

# Then fill in program.md — this is the most important thing you do
# The more domain knowledge you put here, the better the agent performs
```

**`program.md` matters.** It's where you tell the agent what signals you expect, what to avoid, and what to try. A blank `program.md` works, but a detailed one is the difference between good and great results.

---

## Supported metrics

| Metric | Direction | Task |
|--------|-----------|------|
| `rmse` | lower is better | regression |
| `mae` | lower is better | regression |
| `accuracy` | higher is better | classification |
| `auc` | higher is better | binary classification |
| `f1` | higher is better | imbalanced classification |
| `logloss` | lower is better | classification |

---

## Commands

```bash
uv run autoresearch demo              # zero-config California Housing demo
uv run autoresearch setup <csv>       # interactive project setup
uv run autoresearch init              # git init, memory graph, baseline commit
uv run autoresearch prepare           # load data, splits, Column nodes
uv run autoresearch discover          # entity keys, invariant expressions
uv run autoresearch status            # STOP / EXPLORE / CONTINUE signal
uv run autoresearch query <type>      # leakage-safe statistical queries
uv run autoresearch inspect --timeline    # experiment history
uv run autoresearch inspect --shap        # SHAP feature importance
uv run autoresearch inspect --hypotheses  # hypothesis calibration
uv run autoresearch inspect --rates       # best-performing transform families
uv run autoresearch inspect --failed      # exact reverted descriptions (never repeat these)
uv run autoresearch inspect --context     # compressed full history

uv run python visualize.py            # interactive graph dashboard → http://localhost:8050
```

---

## Architecture

```
autoresearch-tabular/
├── src/autoresearch_tabular/
│   ├── features.py        ← the only file the agent edits
│   ├── train.py           ← XGBoost 5-fold CV harness (fixed)
│   ├── prepare.py         ← data loading, splits, Column nodes (fixed)
│   ├── memory_graph.py    ← NetworkX graph, experiment + hypothesis tracking
│   ├── inspect_graph.py   ← analytics queries and CLI reports
│   ├── discover.py        ← entity key detection, invariant scanning
│   ├── query.py           ← leakage-safe statistical queries
│   ├── config.py          ← Pydantic config model
│   └── cli.py             ← CLI entry point
├── AGENTS.md              ← full loop instructions for the agent
├── visualize.py           ← Dash + Cytoscape memory graph viewer
├── config.yaml            ← dataset, target, metric
└── program.md             ← domain brief (you write this)
```

The constraint that the agent only edits `features.py` is intentional. It makes every experiment auditable, every regression traceable, and every session reproducible.

---

## Scoring

By default, the composite score equals the mean validation metric across folds.
A candidate must improve it by more than `min_delta × abs(best_composite)`.
The search reuses these folds, so reserve the test set for a final comparison.

Set `feature_penalty_weight` to a positive cost per model column to favor smaller
models. The cost is in metric units. The old setting of `0.001` trades 0.1
percentage points of accuracy for each column removed. For RMSE, choose a cost
in the units of your target. A positive penalty can accept lower raw accuracy.

```
accuracy, auc, f1      composite = cv_score − feature_penalty_weight × n_features
rmse, mae, logloss     composite = cv_score + feature_penalty_weight × n_features
```

---

## Development

```bash
uv sync
uv run pytest -v
```

The one rule: **the agent only edits `features.py`**. `train.py` and `prepare.py` are fixed — touching them breaks the git ratchet.

---

## Contributing

PRs welcome. Open an issue first for anything beyond a small bug fix. Keep changes focused — one thing per PR.

---

## License

MIT
