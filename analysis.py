import csv
import gzip
import json

import matplotlib
import numpy as np

from algorithms import METHODS
from main import BUDGET, GRID, plan
from problem import QAP, reference

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def analyze(folder, plot):
    def read(name):
        with (folder / name).open(encoding="utf8") as file:
            return list(csv.DictReader(file))

    runs = read("runs.csv")
    orders = json.loads((folder / "orders.json").read_text())
    summaries = read("summary.csv")
    q = QAP()
    opt = reference(q)
    with gzip.open(folder / "history.csv.gz") as file:
        data = np.loadtxt(file, delimiter=",", skiprows=1)
    groups = {}
    start = 0
    for i, (row, config) in enumerate(zip(runs, plan(), strict=True)):
        method, seed, case, options = config
        size = options.get("size", 32)
        end = start + BUDGET // size
        block = data[start:end]
        start = end
        assert (row["method"], int(row["seed"]), row["case"]) == (method, seed, case)
        assert int(row["id"]) == i and np.all(block[:, 0] == i)
        np.testing.assert_array_equal(block[:, 1], np.arange(len(block)))
        np.testing.assert_array_equal(block[:, 2], np.arange(size, BUDGET + 1, size))
        assert np.all(np.diff(block[:, 3]) <= 0) and np.all(block[:, 4] >= block[:, 3])
        assert np.all((block[:, 5] >= 0) & (block[:, 5] <= 1))
        assert float(row["distance"]) == block[-1, 5]
        assert int(row["calls"]) == BUDGET and float(row["seconds"]) > 0
        assert q.direct(np.array(orders[str(i)]) - 1) == int(row["cost"]) == block[-1, 3] >= opt
        groups.setdefault((method, case), []).append(block)
    assert start == len(data) and len(orders) == len(runs)
    assert len(summaries) == len(groups) == 28
    for row in summaries:
        key = row["method"], row["case"]
        sample = np.array(groups[key])[:, -1, 3]
        times = [float(r["seconds"]) for r in runs if (r["method"], r["case"]) == key]
        expected = [len(sample), min(sample), sample.mean(), np.median(sample), max(sample),
                    sample.std(ddof=1), np.mean(times), BUDGET, 100 * (min(sample) / opt - 1)]
        np.testing.assert_allclose(list(map(float, list(row.values())[2:])), expected, rtol=1e-12)
    base = {m: np.array(groups[m, "base"]) for m in METHODS}
    for m, batch in base.items():
        np.testing.assert_array_equal(batch[:, 0, 3], base["PSO"][:, 0, 3])
        print(m, "means", batch[:, [0, 49, 99, 199, 399], 3].mean(0).round(2),
              "distance", batch[:, [0, 49, 399], 5].mean(0).round(4),
              "collapsed", sum(batch[:, -1, 5] == 0))
        print("first ten", batch[:10, -1, 3].mean())
    for a, b in (("PSO+", "PSO"), ("GA+", "GA"), ("PSO+", "GA+")):
        print(a, b, sum(base[a][:, -1, 3] < base[b][:, -1, 3]))
    print("verified", len(data), "rows")
    if not plot:
        return
    target = folder / "figures"
    target.mkdir(exist_ok=True)
    colors = dict(zip(METHODS, ["#23568b", "#008578", "#b74721", "#70359a"]))

    def save(fig, name):
        for ax in fig.axes:
            ax.grid(alpha=0.22)
            ax.ticklabel_format(axis="y", useOffset=False, style="plain")
            ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(target / (name + ".png"), dpi=190)
        plt.close(fig)

    for name, x, y, title, xlabel, ylabel in [
        ("iterations", 1, 3, "Средний рекорд по итерациям", "Итерация (0 — старт)", "Стоимость"),
        ("budget", 2, 3, "Средний рекорд при росте бюджета", "Число оценок", "Стоимость"),
        ("distance", 1, 5, "Удалённость от лучшего решения за весь поиск", "Итерация", "Доля отличий"),
        ("seeds", None, 3, "Итоговые рекорды в 30 запусках", "Начальное зерно", "Стоимость")]:
        fig, ax = plt.subplots(figsize=(8, 3.35), layout="constrained")
        for m, batch in base.items():
            if x is None:
                ax.scatter(range(30), batch[:, -1, y], label=m, color=colors[m], s=21)
            else:
                ax.plot(batch[0, :, x], batch[:, :, y].mean(0), label=m, color=colors[m],
                        linestyle="-" if "+" in m else "--")
        if name == "budget":
            ax.set_xscale("log", base=2)
            ticks = [32, 128, 512, 2048, 6400, 12800]
            ax.set_xticks(ticks, labels=ticks)
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.legend(ncol=2, fontsize=9)
        save(fig, name)

    for family, params in [("PSO", ["inertia", "social"]), ("GA", ["mutation", "crossover"])]:
        names = dict(size="Размер", inertia="Инерция", social="Коэффициент c₂",
                     mutation="Мутация", crossover="Скрещивание")
        fig, axes = plt.subplots(1, 3, figsize=(9, 3.65), layout="constrained", sharey=True)
        for ax, name in zip(axes, ["size"] + params):
            for m in (family, family + "+"):
                samples = [np.array(groups[m, "base" if i == 1 else f"{name}={v}"])[:10, -1, 3]
                           for i, v in enumerate(GRID[name])]
                ax.errorbar(range(3), np.mean(samples, 1), yerr=np.std(samples, 1, ddof=1),
                            marker="o", capsize=4, label=m, color=colors[m])
            ax.set_xticks(range(3), labels=GRID[name])
            ax.set_xlabel(names[name])
        axes[0].set_ylabel("Стоимость")
        axes[-1].legend(fontsize=9)
        fig.suptitle(f"{family} и {family}+   Средний рекорд и выборочное отклонение, 10 запусков")
        save(fig, family)
