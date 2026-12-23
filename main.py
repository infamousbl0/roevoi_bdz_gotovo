import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter

from algorithms import METHODS, solve
from problem import QAP, reference


GRID = {"size": (16, 32, 64), "inertia": (0.4, 0.73, 0.9),
        "social": (0.75, 1.5, 2.25), "mutation": (0.05, 0.25, 0.6),
        "crossover": (0.5, 0.9, 1.0)}
BUDGET = 12800


def plan():
    for seed in range(30):
        for offset in range(4):
            method = METHODS[(seed + offset) % 4]
            yield method, seed, "base", {}
            if seed < 10:
                parameters = ("inertia", "social") if method.startswith("P") else ("mutation", "crossover")
                for name in ("size", *parameters):
                    for value in GRID[name][::2]:
                        yield method, seed, f"{name}={value}", {name: value}


def save_table(path, rows):
    with path.open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(folder):
    folder.mkdir(parents=True, exist_ok=True)
    q = QAP()
    runs, orders, groups = [], {}, {}
    with gzip.open(folder / "history.csv.gz", "wt", newline="", encoding="ascii") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["id", "step", "calls", "best", "average", "distance"])
        for index, (method, seed, case, options) in enumerate(plan()):
            start = perf_counter()
            cost, order, log = solve(q, method, seed, budget=BUDGET, **options)
            seconds = perf_counter() - start
            if q.direct(order) != cost or log[-1][1] != BUDGET:
                raise RuntimeError("Ошибка расчёта")
            orders[str(index)] = (order + 1).tolist()
            writer.writerows((index, *point) for point in log)
            row = dict(id=index, method=method, case=case, seed=seed, cost=cost,
                       calls=log[-1][1], seconds=seconds, distance=log[-1][-1])
            runs.append(row)
            groups.setdefault((method, case), []).append(row)
    save_table(folder / "runs.csv", runs)
    (folder / "orders.json").write_text(json.dumps(orders, indent=None), encoding="ascii")
    summaries = []
    optimum = reference(q)
    for (method, case), rows in sorted(groups.items()):
        costs = [r["cost"] for r in rows]
        summaries.append(dict(method=method, case=case, count=len(rows), best=min(costs),
                              mean=mean(costs), median=median(costs), worst=max(costs),
                              sd=stdev(costs), seconds=mean(r["seconds"] for r in rows),
                              calls=BUDGET, gap_pct=100 * (min(costs) / optimum - 1)))
    save_table(folder / "summary.csv", summaries)
    print(len(runs), "runs,", q.calls, "evaluations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["demo", "run", "plot", "audit", "all"], nargs="?", default="demo")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.action == "demo":
        for name in METHODS:
            print(name, solve(QAP(), name, 0, budget=BUDGET)[0])
    if args.action in ("run", "all"):
        run(args.out)
    if args.action in ("plot", "audit", "all"):
        from analysis import analyze
        analyze(args.out, args.action != "audit")
