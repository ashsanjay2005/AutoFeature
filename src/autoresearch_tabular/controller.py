"""One isolated, budgeted search. State and candidate recipes persist across clients."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from filelock import FileLock
from pydantic import BaseModel, Field

from .config import AgentConfig
from .evaluation import Evaluation, Step, transform
from .memory_graph import MemoryGraph
from .prepare import load_dataset


class Limits(BaseModel):
    trials: int = Field(default=10, ge=1)
    queries: int = Field(default=20, ge=0)
    failures: int = Field(default=5, ge=1)


class Controller:
    def __init__(self, directory: Path):
        self.root = directory.resolve()
        self.path = self.root / "memory_graph.json"
        self.repo = self.root / "candidate"
        self.file = self.repo / "recipe.json"
        self.lock = FileLock(self.root / "run.lock", timeout=60)
        self._evaluation = None

    @classmethod
    def create(
        cls, directory: Path, config: AgentConfig, limits: Limits, memory: bool = True
    ):
        self = cls(directory)
        config = config.model_copy(
            update={"data_path": str(Path(config.data_path).resolve())}
        )
        if config.time_budget_minutes <= 0:
            raise ValueError("Time budget must be positive")
        if self.root.exists() and any(
            p.name != "run.lock" for p in self.root.iterdir()
        ):
            raise ValueError("Use a new or empty run directory")
        self.root.mkdir(parents=True, exist_ok=True)
        with self.lock:
            if self.path.exists() or self.repo.exists():
                raise ValueError("Run already initialized")
            self.mg = MemoryGraph(self.path)
            self.state = self.mg.graph.graph["session"] = {
                "config": config.model_dump(),
                "limits": limits.model_dump(),
                "memory": memory,
                "recipe": [],
                "queries": 0,
                "failures": 0,
                "trials": 0,
                "pending": None,
                "sealed": False,
                "source": self._fingerprint(config),
            }
            ev = self.evaluation
            if any(c.startswith("af_") for c in ev.folds[0][0]):
                raise ValueError("Input names starting with af_ are reserved")
            baseline = ev.cross_validate([])
            self.repo.mkdir()
            self._git("init", "-q")
            self.file.write_text("[]\n")
            self._git("add", "--", "recipe.json")
            self._git(
                "commit", "-qm", "Baseline raw features", "--only", "--", "recipe.json"
            )
            with self.mg.batch_update():
                self.mg.populate_source_columns(ev.folds[0][0])
                self.mg.record_experiment(
                    **baseline,
                    kept=True,
                    delta=0,
                    description="Raw baseline",
                    features_used=list(ev.folds[0][0]),
                )
                self.mg.register_feature_set(1, list(ev.folds[0][0]))
                self.state["deadline"] = time.time() + config.time_budget_minutes * 60
        return self

    @staticmethod
    def _fingerprint(config):
        with Path(config.data_path).open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    @property
    def evaluation(self):
        if self._evaluation is None:
            cfg = AgentConfig(**self.state["config"])
            self._evaluation = Evaluation.split(
                load_dataset(cfg, raw_predictors=True), cfg
            )
        return self._evaluation

    def _git(self, *args, stdin=None):
        # Never inherit an enclosing checkout, index, hooks, or signing policy.
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
        return subprocess.check_output(
            [
                "git",
                "-c",
                "user.name=AutoFeature",
                "-c",
                "user.email=run@example.invalid",
                "-c",
                "core.hooksPath=" + os.devnull,
                *args,
            ],
            cwd=self.repo,
            input=stdin,
            text=True,
            env=env,
        ).strip()

    def _check_repo(self):
        git_dir = self.repo / ".git"
        if (
            not git_dir.is_dir()
            or git_dir.is_symlink()
            or self.repo.is_symlink()
            or self.file.is_symlink()
        ):
            raise ValueError("Missing or unsafe candidate repository")

    def _prepare_commit(self, parent, recipe, experiment):
        # Create detached objects only. A failed graph save leaves HEAD, the
        # index and the tracked file untouched, even if the process dies.
        blob = self._git(
            "hash-object", "-w", "--stdin", stdin=json.dumps(recipe, indent=2) + "\n"
        )
        tree = self._git("mktree", stdin=f"100644 blob {blob}\trecipe.json\n")
        return self._git(
            "commit-tree", tree, "-p", parent, "-m", f"Accept experiment {experiment}"
        )

    def _finish_publication(self):
        """Complete a durable acceptance exactly once, also after a restart."""
        if "publish" not in self.state:
            return
        self._check_repo()
        parent, target = self.state["publish"]
        head = self._git("rev-parse", "HEAD")
        expected = {self._git("show", f"{rev}:recipe.json") for rev in (parent, target)}
        if (
            head not in (parent, target)
            or self.file.read_text().strip() not in expected
            or self._git("show", ":recipe.json") not in expected
        ):
            raise ValueError("Candidate checkout changed during publication")
        if head == parent:
            self._git("update-ref", "HEAD", target, parent)
        self._git(
            "restore",
            "--source=" + target,
            "--staged",
            "--worktree",
            "--",
            "recipe.json",
        )
        del self.state["publish"]
        self.mg.save()

    @contextmanager
    def _session(self):
        if not self.path.is_file():
            raise ValueError("Initialize the run before connecting")
        with self.lock:
            self.mg = MemoryGraph(self.path)
            self.state = self.mg.graph.graph["session"]
            self._finish_publication()
            cfg = AgentConfig(**self.state["config"])
            if (
                "final" not in self.state
                and self._fingerprint(cfg) != self.state["source"]
            ):
                raise ValueError("Dataset changed since initialization")
            yield

    def _status(self):
        s = self.state
        left = s["limits"]["trials"] - s["trials"]
        seconds = max(0, s["deadline"] - time.time())
        reason = next(
            (
                name
                for name, hit in (
                    ("sealed", s["sealed"]),
                    ("trial limit", left <= 0),
                    ("time limit", not seconds),
                    ("stagnation", s["failures"] >= s["limits"]["failures"]),
                )
                if hit
            ),
            None,
        )
        best = self.mg.get_best_experiment(
            AgentConfig(**self.state["config"]).is_higher_better
        )
        return dict(
            stop=reason,
            trials_left=left,
            seconds_left=round(seconds, 2),
            queries_left=s["limits"]["queries"] - s["queries"],
            consecutive_failures=s["failures"],
            pending=s["pending"],
            metric=s["config"]["metric"],
            best_cv=best["cv_score"],
            recipe=s["recipe"],
            memory=s["memory"],
        )

    def _require_open(self):
        reason = self._status()["stop"]
        if reason:
            raise ValueError(f"Search stopped: {reason}")

    def get_status(self):
        with self._session():
            return self._status()

    def inspect_memory(self):
        with self._session():
            if not self.state["memory"]:
                return {"memory": False}
            history = self.mg.get_experiment_history(20)
            best = self.mg.get_best_experiment(
                AgentConfig(**self.state["config"]).is_higher_better
            )
            touched = {
                b for _, b, d in self.mg.graph.edges(data=True) if d["rel"] == "TARGETS"
            }
            return dict(
                history=[
                    {k: exp[k] for k in ("description", "cv_score", "delta", "kept")}
                    for exp in history
                ],
                shap=dict(
                    sorted(best["feature_shap"].items(), key=lambda p: -p[1])[:12]
                ),
                failures=self.mg.get_failed_patterns(),
                unexplored=[
                    c["name"]
                    for c in self.mg.get_source_columns()
                    if "col_" + c["name"] not in touched
                ],
            )

    def query_data(self, columns: list[str]):
        with self._session():
            self._require_open()
            if self._status()["queries_left"] <= 0:
                raise ValueError("Query limit reached")
            raw = self.evaluation.folds[0][0]
            if not 1 <= len(columns) <= 40 or not set(columns) <= set(raw.columns):
                raise ValueError(
                    "Choose one to forty input columns, excluding the target"
                )
            data = raw[list(dict.fromkeys(columns))]
            self.state["queries"] += 1
            self.mg.save()
            return {
                "training_rows": len(data),
                "cardinality": data.nunique().to_dict(),
                "missing": data.isna().sum().to_dict(),
                "correlations": json.loads(
                    data.corr(numeric_only=True).round(3).to_json()
                ),
            }

    def propose_hypothesis(self, text: str, predicted_delta: float, steps: list[Step]):
        with self._session():
            self._require_open()
            if self.state["pending"]:
                raise ValueError("Run your pending hypothesis first")
            if not 1 <= len(steps) <= 3 or not text.strip() or len(text) > 500:
                raise ValueError("Give a short hypothesis and one to three steps")
            if not 0 <= predicted_delta < float("inf"):
                raise ValueError("Expected a finite, nonnegative improvement")
            candidate = [Step(**s) for s in self.state["recipe"]] + steps
            for training, *_ in self.evaluation.folds:
                transform(training.iloc[:1], candidate)
            with self.mg.batch_update():
                ident = self.mg.add_hypothesis(text, predicted_delta=predicted_delta)
                self.mg.graph.nodes[f"hyp_{ident}"]["steps"] = [
                    step.model_dump() for step in steps
                ]
                for step in steps:
                    for col in (step.a, step.b):
                        if col is not None:
                            self.mg.add_edge_typed(
                                f"hyp_{ident}", "col_" + col, "TARGETS"
                            )
                self.state["pending"] = dict(
                    id=ident, text=text, steps=[s.model_dump() for s in steps]
                )
            return {"hypothesis_id": ident}

    def run_experiment(self, hypothesis_id: int):
        with self._session():
            self._require_open()
            s = self.state
            proposal = s["pending"]
            if not proposal or proposal["id"] != hypothesis_id:
                raise ValueError("Provide the pending hypothesis ID")
            self._check_repo()
            if (
                self._git("status", "--porcelain")
                or json.loads(self.file.read_text()) != s["recipe"]
            ):
                raise ValueError("Candidate checkout changed outside the controller")
            candidate = s["recipe"] + proposal["steps"]
            steps = [Step(**step) for step in candidate]
            head = self._git("rev-parse", "HEAD")
            failures = s["failures"]
            s["failures"] += 1
            s["trials"] += 1
            s["pending"] = None
            self.mg.save()  # Reserve the trial even if fitting fails.
            ev = self.evaluation
            result = ev.cross_validate(steps)
            cfg = ev.config
            prior = self.mg.get_best_experiment(cfg.is_higher_better)["composite_score"]
            delta = (result["composite_score"] - prior) * (
                1 if cfg.is_higher_better else -1
            )
            kept = delta > abs(prior) * cfg.min_delta
            # Reverted proposals reuse the same positional names on the next trial.
            # Keep their nodes separate or they contaminate later accepted lineage.
            names = {}
            if not kept:
                for i in range(len(s["recipe"]) + 1, len(steps) + 1):
                    names[f"af_{i}"] = f"af_{i}_rejected_{hypothesis_id}"
                for key in ("feature_shap", "feature_shap_std"):
                    result[key] = {names.get(k, k): v for k, v in result[key].items()}
            cols = list(ev.folds[0][0])
            for i in range(1, len(steps) + 1):
                cols.append(names.get(f"af_{i}", f"af_{i}"))
            with self.mg.batch_update():
                exp = self.mg.record_experiment(
                    **result,
                    delta=delta,
                    kept=kept,
                    description=proposal["text"] + " " + json.dumps(proposal["steps"]),
                    features_used=cols,
                )
                self.mg.register_feature_set(exp, cols)
                for i, step in enumerate(steps, 1):
                    name = names.get(f"af_{i}", f"af_{i}")
                    sources = [
                        names.get(c, c) for c in (step.a, step.b) if c is not None
                    ]
                    self.mg.register_feature(name, sources, exp)
                self.mg.resolve_hypothesis(hypothesis_id, exp, kept, delta)
                s["failures"] = 0 if kept else failures + 1
                if kept:
                    target = self._prepare_commit(head, candidate, exp)
                    s["publish"] = [head, target]
                    s["recipe"] = candidate
                self.mg.update_active_feature_statuses(
                    self.mg.get_best_experiment(cfg.is_higher_better)["features_used"]
                )
            self._finish_publication()
            return dict(experiment=exp, kept=kept, cv=result["cv_score"], delta=delta)

    def finalize(self):
        """Seal a run before any final scores are read. Never expose via MCP."""
        with self._session():
            s = self.state
            if "final" in s:
                return s["final"]
            if s["pending"] and not self._status()["stop"]:
                raise ValueError("Complete the pending hypothesis before sealing")
            s["sealed"] = True
            self.mg.save()
            ev = self.evaluation
            raw = ev.holdout([])
            selected = (
                ev.holdout([Step(**t) for t in s["recipe"]]) if s["recipe"] else raw
            )
            s["final"] = dict(raw=raw, selected=selected, rows=len(ev.test[0]))
            self.mg.save()
            return s["final"]
