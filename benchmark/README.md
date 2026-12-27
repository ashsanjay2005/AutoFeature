# AutoFeature benchmark

[Interactive dashboard](https://ashsanjay2005.github.io/AutoFeature/) · [Recorded proposals and scores](../docs/results.json)

The benchmark compares two ways of giving a model control over feature search, each with graph memory enabled and disabled.

| Interface | Graph off | Graph on |
| --- | --- | --- |
| Prompt loop | The model reads the selected recipe, score and budget, then returns JSON. Python runs the proposal. | The same prompt also contains the graph summary. |
| MCP tools | The model calls the controller, optionally queries the training fold, proposes a recipe and runs it. | The agent can also read the graph summary through `inspect_memory`. |

All four use the same evaluation harness and limited set of transforms. The experiment measures access to the graph summary, including SHAP and failures. It does not isolate graph structure from the information in that summary. The prompt loop is a controlled JSON version of the workflow, with no arbitrary file editing. Optional training queries are part of the tools treatment.

## Replay without an agent

From the repository root, use Python 3.12 and the committed lockfile. Allow network access for the initial downloads. The CSVs, cache and any private run directories stay outside this repository.

```bash
uv sync --locked
uv run --locked python -m benchmark.data ../af-data
OMP_NUM_THREADS=1 uv run --locked python -m benchmark.replay ../af-data
python3 -m http.server 8000 --bind 127.0.0.1 -d docs
```

Open [the local dashboard](http://127.0.0.1:8000/). The replay rebuilds the models from the recorded steps. It checks CSV hashes, scores and standard deviations for all 120 proposals, decisions, selected recipes and raw and selected holdout scores. It fails on differences beyond a relative tolerance of 1e-6 or absolute tolerance of 1e-8, or any changed decision. Library builds and hardware can affect numerical results. Agent outputs and timings are observations, and replay requires no model account.

## Run a fresh agent comparison

This step is optional and uses Claude Code quota. The published run used Claude Code 2.1.358 with `claude-haiku-5-5`, Python 3.12.5 and three concurrent searches. A full run starts 120 short sessions, plus retries for invalid proposals. Use a new directory for each study. Only run the agent on public data you intend to share with the provider.

```bash
export OMP_NUM_THREADS=1
uv run --locked python -m benchmark.data ../new-study
uv run --locked python -m benchmark.study ../new-study --jobs 3
uv run --locked python -m benchmark.report ../new-study ../new-study/results.json
uv run --locked python -m benchmark.replay ../new-study --results ../new-study/results.json
```

For a smoke test, add `--only balance` to the study command. The report requires all ten datasets. The runner resumes from existing trial budgets. A search with expired time, incomplete records or a pending proposal needs operator inspection. To view a new study independently, copy the dashboard files to a separate directory, replace its `results.json` with the new report and serve that copy.

## Protocol

- The seven classification tasks are Iris, Wine, Breast Cancer, Balance Scale, Banknote, Blood Transfusion and Jungle Chess. The regression tasks are Diabetes, California Housing and Concrete. [Data preparation](data.py) contains the scikit-learn loaders and OpenML IDs. Each result links to its source and includes a SHA-256 checksum. California Housing and Jungle Chess use seeded 3,000-row samples. All other datasets use all rows.
- Seed 20261227 fixes sampling, shuffled search order, the 80/20 split and three folds. Classification uses stratified splits and accuracy. Regression uses RMSE. The XGBoost model uses 100 trees, learning rate 0.05, one worker and model seed 42.
- Each search starts from raw columns. Three fresh model sessions can propose one to three derived features each. The loop and tools share the [task instructions](study.py) and direction-aware scoring. Only strict improvements in mean validation score survive. Feature penalty and minimum gain are zero. The graph is recorded in every arm. Disabling memory hides its contents even when a client calls the tool. No cross-session chat history is carried over.
- Each MCP search can request training statistics three times. All 30 graph-enabled MCP trials read memory. Only two of the 60 MCP trials requested training correlations. A trial's time includes the client process, any MCP calls, fitting and Git operations, excluding baseline initialization and the final refit. Median trial times were 4.79 seconds for the loop and 6.57 seconds for tools with concurrent searches.
- Once all 40 searches have exhausted their budgets, the report validates their records. It then seals each run and scores the raw and selected models after refitting on the full training pool. No holdout result goes back to the agent. The dashboard compares scores before rounding, with an absolute tie threshold of 1e-12.

## Findings

| Held-out comparison | Wins | Ties | Losses |
| --- | ---: | ---: | ---: |
| Memory on vs off, prompt loop | 1 | 4 | 5 |
| Memory on vs off, MCP tools | 0 | 6 | 4 |
| Tools vs loop, memory off | 2 | 7 | 1 |
| Tools vs loop, memory on | 1 | 7 | 2 |

Memory won six validation comparisons and only one on the holdout. Tools with memory disabled had five wins and five ties against raw features. On Balance Scale every method raised accuracy from 84.8% to 100%. On Concrete both memory-enabled methods improved validation RMSE but worsened holdout RMSE.

These are paired observations on ten datasets. The two comparisons per dataset share rows. Small holdouts, a single seed, a short search and possible familiarity with public datasets limit inference. Repeat with additional seeds and larger budgets before treating the relative ranking as stable.
