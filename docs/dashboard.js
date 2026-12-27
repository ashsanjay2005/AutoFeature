"use strict";

const byId = id => document.getElementById(id);
const methods = {
  "loop-off": "Loop", "loop-on": "Loop + graph",
  "tools-off": "Tools", "tools-on": "Tools + graph"
};
const names = {
  iris: "Iris", wine: "Wine", "breast-cancer": "Breast cancer",
  diabetes: "Diabetes", california: "California housing", balance: "Balance scale",
  banknote: "Banknote", transfusion: "Blood transfusion", concrete: "Concrete",
  jungle: "Jungle chess"
};
const arms = Object.keys(methods);
let datasets, selected, arm = "tools-on", split = "holdout";

function element(tag, text, style = "") {
  const el = document.createElement(tag);
  el.textContent = text;
  el.className = style;
  return el;
}

function score(row, key) {
  if (split === "holdout") return key ? row.arms[key].score : row.raw;
  if (!key) return row.baseline_cv;
  return row.arms[key].trials.filter(t => t.kept).at(-1)?.cv ?? row.baseline_cv;
}

function outcome(row, key, reference) {
  const diff = (score(row, key) - score(row, reference)) * (row.metric === "rmse" ? -1 : 1);
  return Math.abs(diff) < 1e-12 ? "tie" : diff > 0 ? "win" : "loss";
}

function compare(rows, pairs) {
  const counts = {win: 0, tie: 0, loss: 0};
  for (const [, row] of rows) {
    for (const [a, b] of pairs) counts[outcome(row, a, b)]++;
  }
  return counts;
}

function card(title, counts) {
  const box = element("article", "", "card");
  const bar = element("div", "", "bar");
  const legend = element("div", "", "counts");
  for (const [type, number] of Object.entries(counts)) {
    if (number) {
      const segment = element("span", "", type);
      segment.style.flex = number;
      bar.append(segment);
    }
    const label = element("span", "", type);
    label.append(element("strong", number), " " + type + (number === 1 ? "" : type === "loss" ? "es" : "s"));
    legend.append(label);
  }
  box.append(element("h3", title), bar, legend);
  return box;
}

function showTrials() {
  const row = datasets[selected];
  const run = row.arms[arm];
  const seconds = run.trials.reduce((sum, t) => sum + t.seconds, 0);
  byId("name").textContent = names[selected];
  byId("description").textContent = [
    row.rows.toLocaleString("en-US") + " rows", row.test_rows + " held out",
    row.columns.length + " inputs", run.recipe.length + " features added",
    seconds.toFixed(1) + "s search time"
  ].join("  ·  ");
  byId("source").href = row.source;
  for (const button of byId("arms").children) {
    button.setAttribute("aria-pressed", button.dataset.arm === arm);
  }
  byId("trials").replaceChildren(element("p",
    "Raw validation " + row.baseline_cv.toFixed(5) + "  ·  Selected holdout " + run.score.toFixed(5)
    + "  ·  Raw holdout " + row.raw.toFixed(5)));
  let offset = 0;
  run.trials.forEach((trial, i) => {
    const item = element("article");
    const head = element("div", "", "trial-head");
    head.append(element("strong", "Trial " + (i + 1) + (trial.kept ? " • Kept" : " • Reverted"),
      trial.kept ? "win" : ""),
      element("span", "CV " + trial.cv.toFixed(5) + "   /   Predicted gain " +
        trial.predicted.toFixed(5) + "   /   Actual gain " + trial.delta.toFixed(5)));
    item.append(head, element("p", trial.text));
    trial.steps.forEach((step, j) => {
      const inputs = [step.a, step.b].filter(x => x != null).join(", ");
      item.append(element("code", "af_" + (offset + j + 1) + " = " + step.op + "(" + inputs + ")"));
    });
    if (trial.kept) offset += trial.steps.length;
    if (trial.calls.length) item.append(element("div", trial.calls.join(" → "), "note"));
    byId("trials").append(item);
  });
}

function render() {
  const task = byId("task").value;
  const rows = Object.entries(datasets).filter(([, row]) => task === "all" || task === row.metric);
  if (!rows.some(([name]) => name === selected)) selected = rows[0][0];
  for (const id of ["holdout", "cv"]) byId(id).setAttribute("aria-pressed", split === id);
  byId("comparisons").replaceChildren(
    card("Graph memory on vs off", compare(rows, [["loop-on","loop-off"], ["tools-on","tools-off"]])),
    card("MCP tools vs prompt loop", compare(rows, [["tools-off","loop-off"], ["tools-on","loop-on"]]))
  );
  byId("note").textContent = rows.length * 2 + " pairs per comparison across " + rows.length +
    " datasets. Each pair holds the other setting fixed. Wins favor the first option.";
  byId("scores").textContent = (split === "cv" ? "Validation" : "Holdout") + " scores";
  byId("rows").replaceChildren();
  for (const [name, row] of rows) {
    const tr = element("tr", "", selected === name ? "active" : "");
    const cell = element("td");
    const link = element("button", names[name], "row-link");
    cell.append(link);
    tr.append(cell, element("td", row.metric === "rmse" ? "RMSE ↓" : "Accuracy ↑"));
    for (const key of [null, ...arms]) {
      const td = element("td", score(row, key).toFixed(4), key ? outcome(row, key) : "");
      td.title = String(score(row, key));
      tr.append(td);
    }
    tr.onclick = () => {
      selected = name;
      byId("rows").querySelector(".active")?.classList.remove("active");
      tr.classList.add("active");
      showTrials();
      byId("detail").focus({preventScroll: true});
      byId("detail").scrollIntoView({block: "start"});
    };
    byId("rows").append(tr);
  }
  const total = element("tr");
  const caption = element("td", "W / T / L vs raw");
  caption.colSpan = 3;
  total.append(caption);
  for (const key of arms) total.append(element("td", Object.values(compare(rows, [[key, null]])).join(" / ")));
  byId("summary").replaceChildren(total);
  showTrials();
}

async function start() {
  const response = await fetch("results.json");
  if (!response.ok) throw Error(response.status);
  const data = await response.json();
  datasets = data.datasets;
  const size = Object.keys(datasets).length;
  byId("meta").textContent = [
    size + " datasets", size * arms.length * data.trials + " trials",
    data.model, "XGBoost", "Seed " + data.seed
  ].join("  ·  ");
  for (const key of arms) {
    const button = element("button", methods[key]);
    button.dataset.arm = key;
    button.onclick = () => { arm = key; showTrials(); };
    byId("arms").append(button);
  }
  byId("task").onchange = render;
  for (const id of ["holdout", "cv"]) byId(id).onclick = () => { split = id; render(); };
  render();
  byId("report").hidden = false;
}

start().catch(() => {
  byId("meta").textContent = "Could not load results.json. Serve this directory over HTTP and reload.";
});
