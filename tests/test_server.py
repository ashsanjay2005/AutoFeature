import asyncio
import json
import sys

import pandas as pd
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from autoresearch_tabular.server import main


def test_stdio_trial_and_operator_only_holdout(tmp_path, monkeypatch, capsys):
    pd.DataFrame({"x": range(50), "y": range(50)}).to_csv(
        tmp_path / "raw.csv", index=False
    )
    path = tmp_path / "config.yaml"
    path.write_text("target: y\ndata_path: raw.csv\nmetric: rmse\nn_folds: 2\n")
    root = str(tmp_path / "run")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "autofeature",
            "init",
            root,
            "--config",
            str(path),
            "--trials",
            "1",
            "--no-memory",
        ],
    )
    main()
    assert json.loads(capsys.readouterr().out)["trials_left"] == 1

    async def interact():
        server = StdioServerParameters(
            command=sys.executable,
            args=["-m", "autoresearch_tabular.server", "serve", root],
        )
        async with stdio_client(server) as channels, ClientSession(*channels) as client:
            await client.initialize()
            assert {t.name for t in (await client.list_tools()).tools} == {
                "get_status",
                "inspect_memory",
                "query_data",
                "propose_hypothesis",
                "run_experiment",
            }
            hidden = await client.call_tool("inspect_memory", {})
            assert json.loads(hidden.content[0].text) == {"memory": False}
            assert (await client.call_tool("query_data", {"columns": ["y"]})).isError
            proposal = await client.call_tool(
                "propose_hypothesis",
                {
                    "text": "Test nonlinear response",
                    "predicted_delta": 0.02,
                    "steps": [{"op": "square", "a": "x"}],
                },
            )
            trial = await client.call_tool(
                "run_experiment", json.loads(proposal.content[0].text)
            )
            assert "cv" in json.loads(trial.content[0].text)
            status = json.loads(
                (await client.call_tool("get_status", {})).content[0].text
            )
            assert status["stop"] == "trial limit" and "final" not in status

    asyncio.run(interact())
    monkeypatch.setattr(sys, "argv", ["autofeature", "finalize", root])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["rows"] == 10 and set(result) == {"rows", "raw", "selected"}
