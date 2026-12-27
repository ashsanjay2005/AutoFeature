"""Five MCP tools. Session creation and holdout scoring are operator-only."""

import argparse
import json
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from .config import load_config
from .controller import Controller, Limits
from .evaluation import Step


def build_server(run: Controller):
    mcp = FastMCP("autofeature")

    @mcp.tool()
    def get_status() -> dict:
        """Check stop conditions, remaining trials, deadline, query budget and selected recipe."""
        return run.get_status()

    @mcp.tool()
    def inspect_memory() -> dict:
        """Read previous CV experiments, SHAP, failures and unexplored columns when enabled."""
        return run.inspect_memory()

    @mcp.tool()
    def query_data(columns: list[str]) -> dict:
        """Return training-only cardinality, missingness and correlations for raw predictors."""
        return run.query_data(columns)

    @mcp.tool()
    def propose_hypothesis(
        text: str, predicted_delta: float, steps: list[Step]
    ) -> dict:
        """Register one hypothesis, expected improvement and up to three row-local features.
        Refer to earlier outputs as af_1, af_2, etc. Only log_abs and square omit b."""
        return run.propose_hypothesis(text, predicted_delta, steps)

    @mcp.tool()
    def run_experiment(hypothesis_id: int) -> dict:
        """Train the pending proposal. Commit on improvement, restore otherwise. Return CV scores."""
        return run.run_experiment(hypothesis_id)

    return mcp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "serve", "finalize"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--no-memory", action="store_true")
    args = parser.parse_args()
    if args.action == "init":
        cfg = load_config(args.config)
        cfg.data_path = str((args.config.resolve().parent / cfg.data_path).resolve())
        run = Controller.create(
            args.directory, cfg, Limits(trials=args.trials), not args.no_memory
        )
        print(
            json.dumps(dict(run.get_status(), inputs=list(run.evaluation.folds[0][0])))
        )
    elif args.action == "serve":
        build_server(Controller(args.directory)).run(transport="stdio")
    else:
        print(json.dumps(Controller(args.directory).finalize()))


if __name__ == "__main__":
    main()
