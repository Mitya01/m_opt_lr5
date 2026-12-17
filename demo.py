"""Построение рисунков с воспроизведением траекторий по seed из runs.csv."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from functions import BOUNDS, bukin6
from run import METHODS, ROOT

NAMES = {"hybrid": "Гибрид DE → NM", "de": "Только DE", "nm": "Только NM"}
COLORS = {"hybrid": "#007F79", "de": "#375CAB", "nm": "#BB5C32"}
FLOOR = 1e-16


def surface(out):
    x, y = np.meshgrid(np.linspace(*BOUNDS[0], 350), np.linspace(*BOUNDS[1], 320))
    z = bukin6((x, y))
    fig = plt.figure(figsize=(8, 5), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(x, y, z, cmap="viridis", rcount=150, ccount=150, linewidth=0)
    t = np.linspace(*BOUNDS[0], 600)
    ax.plot(t, 0.01*t**2, 0.01*abs(t+10), color="#CC4A21", lw=2)
    ax.scatter(-10, 1, 0, c="black", marker="*", s=120)
    ax.view_init(elev=27, azim=-58)
    ax.set(xlabel="$x_1$", ylabel="$x_2$", zlabel="$f(x)$",
           title="Функция Букина N.6")
    fig.savefig(out / "surface.png")
    plt.close(fig)


def landscape(ax, limits):
    (a, b), (c, d) = limits
    x, y = np.meshgrid(np.linspace(a, b, 360), np.linspace(c, d, 330))
    ax.contourf(x, y, bukin6((x, y)), levels=18, cmap="Blues", alpha=0.58)
    t = np.linspace(a, b, 360)
    ax.plot(t, .01*t**2, color="#26364C", lw=1.2, label="Дно долины")
    ax.set(xlim=(a, b), ylim=(c, d), xlabel="$x_1$", ylabel="$x_2$")
    ax.ticklabel_format(useOffset=False)


def contour(snapshots, out, seed, best):
    de = [snap for snap in snapshots if snap["method"] == "DE"]
    nm = [snap for snap in snapshots if snap["method"] == "NM"]
    if not de or not nm:
        raise ValueError("the illustrated series needs both hybrid stages")
    start, end = de[0]["points"], de[-1]["points"]
    local = np.vstack([snap["points"] for snap in nm])
    best_de = de[-1]["best_x"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), layout="constrained")
    ax, bx = axes
    landscape(ax, BOUNDS)
    ax.scatter(*start.T, s=14, color="#365B85", label="Начальная популяция")
    ax.scatter(*end.T, s=17, color="#BD5427", label="Популяция при передаче")
    ax.scatter(-10, 1, marker="*", s=120, color="black", label="Точный минимум")
    ax.set_title("Поиск по всему прямоугольнику")
    ax.legend(loc="lower left", fontsize=8)
    view = np.vstack([local, best, best_de])
    span = np.maximum(np.ptp(view, axis=0), [2e-6, 2e-6])
    limits = np.array([view.min(axis=0) - 0.12*span, view.max(axis=0) + 0.12*span]).T
    limits[:, 0] = np.maximum(limits[:, 0], np.array(BOUNDS)[:, 0])
    limits[:, 1] = np.minimum(limits[:, 1], np.array(BOUNDS)[:, 1])
    landscape(bx, limits)
    bx.scatter(*local.T, s=13, alpha=.56, color=COLORS["nm"], label="Вершины симплексов")
    bx.scatter(*best_de, s=100, facecolors="none", edgecolors="#142D55", label="Лучшее DE")
    bx.scatter(*best, s=65, marker="x", color="#00655E", label="Итог гибрида")
    bx.legend(fontsize=8, loc="best")
    bx.set_title("Участок локального поиска")
    fig.suptitle(f"Положение популяции и симплексов · seed = {seed}", fontsize=14)
    fig.savefig(out / "contour.png")
    plt.close(fig)


def convergence(histories, out, records, seed):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained", sharey=True)
    switch = int(next(r["switch_nfe"] for r in records if r["method"] == "hybrid"))
    for m in NAMES:
        h = np.stack([histories[m, int(r["seed"])] for r in records if r["method"] == m])
        n = np.arange(1, h.shape[1]+1)
        axes[0].plot(n, np.maximum(FLOOR, histories[m, seed]), color=COLORS[m], lw=1.7)
        q1, median, q3 = np.quantile(h, [.25, .5, .75], axis=0)
        axes[1].fill_between(n, np.maximum(FLOOR, q1), np.maximum(FLOOR, q3),
                             color=COLORS[m], alpha=.12)
        axes[1].plot(n, np.maximum(FLOOR, median), color=COLORS[m], lw=1.7)
    for ax in axes:
        ax.set_yscale("log")
        ax.axvline(switch, ls="--", color="#424950", lw=1)
        ax.axhline(.001, ls=":", color="#6D6D6D", lw=1)
        ax.set(xlabel="Вычисления функции (NFE)", xlim=(1, n[-1]))
        ax.grid(axis="y", alpha=.2)
    axes[0].set(ylabel="Лучшее значение f", title=f"Один запуск · seed = {seed}")
    axes[1].set_title("Медиана и интервал 25–75 %")
    handles = [Line2D([], [], color=COLORS[m], label=NAMES[m]) for m in NAMES]
    handles += [Line2D([], [], color="#424950", ls="--", label="DE → NM"),
                Line2D([], [], color="#6D6D6D", ls=":", label="Порог успеха")]
    fig.legend(handles=handles, loc="outside lower center", ncols=5, fontsize=8)
    fig.savefig(out / "convergence.png")
    plt.close(fig)


def boxplot(out, records):
    fig, ax = plt.subplots(figsize=(7.8, 4.2), layout="constrained")
    for i, method in enumerate(NAMES, 1):
        final = np.log10(np.maximum(FLOOR, [float(r["f"]) for r in records if r["method"] == method]))
        ax.boxplot(final, positions=[i], widths=.48, patch_artist=True, showfliers=False,
                   boxprops={"facecolor": COLORS[method], "alpha": .22},
                   medianprops={"color": "#111111", "linewidth": 2})
        offset = np.random.default_rng(42).uniform(-.12, .12, len(final))
        ax.scatter(i+offset, final, s=18, alpha=.68, color=COLORS[method], zorder=3)
    ax.axhline(-3, color="#666666", ls=":", lw=1, label="Порог успеха")
    ax.set_xticks([1, 2, 3], NAMES.values())
    ax.set(ylabel=r"$\log_{10}|f-f^*|$", title="Конечная ошибка каждого запуска")
    ax.grid(axis="y", alpha=.18)
    ax.legend(loc="best")
    fig.savefig(out / "boxplot.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--func", choices=["bukin6"], default="bukin6")
    parser.add_argument("--runs", type=int, default=30, help="Ожидаемое число запусков на метод")
    parser.add_argument("--data", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "img")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.data / "runs.csv").open(encoding="utf-8") as file:
        records = list(csv.DictReader(file))
    if any(sum(r["method"] == m for r in records) != args.runs for m in NAMES):
        parser.error("series size mismatch: run run.py --runs N first")
    first = next(r for r in records if r["method"] == "hybrid")
    seed = int(first["seed"])
    plt.rcParams.update({"figure.dpi": 155, "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10, "axes.titlesize": 12, "font.family": "DejaVu Sans"})
    histories = {}
    snapshots = []
    for row in records:
        method, run_seed = row["method"], int(row["seed"])
        result = METHODS[method](bukin6, BOUNDS, max_nfe=int(row["nfe"]), seed=run_seed)
        histories[method, run_seed] = result["history"]
        if method == "hybrid" and run_seed == seed:
            snapshots = result["snapshots"]
            best = result["x"]
    surface(args.out)
    contour(snapshots, args.out, seed, best)
    convergence(histories, args.out, records, seed)
    boxplot(args.out, records)


if __name__ == "__main__":
    main()
