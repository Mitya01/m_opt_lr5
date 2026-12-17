"""Один запуск гибрида или парное сравнение трёх методов."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

from functions import BOUNDS, bukin6
from optimizer import optimize, optimize_de, optimize_nm

ROOT = Path(__file__).resolve().parent
METHODS = {"hybrid": optimize, "de": optimize_de, "nm": optimize_nm}


def experiment(seeds, methods, budget, directory):
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for j, seed in enumerate(seeds):
        # Циклическая перестановка порядка для замеров времени.
        order = methods[j % len(methods):] + methods[:j % len(methods)]
        for method in order:
            start = perf_counter()
            result = METHODS[method](bukin6, BOUNDS, max_nfe=budget, seed=seed)
            seconds = perf_counter() - start
            x1, x2 = result["x"]
            switches = result["switches"]
            record = dict(method=method, seed=seed, x1=x1, x2=x2, f=result["f"],
                          nfe=result["nfe"], seconds=seconds,
                          switch_nfe=switches[0] if switches else "",
                          f_at_switch=result["history"][switches[0]-1] if switches else "")
            records.append(record)
            print(f"{method:6} seed={seed:2d} x=({x1:.12g}, {x2:.12g}) "
                  f"f={result['f']:.10g} NFE={result['nfe']} t={seconds:.6f} s")
    with (directory / "runs.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--func", choices=["bukin6"], default="bukin6")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--runs", type=int, help="Серия всех трёх методов с последовательными seed")
    parser.add_argument("--max-nfe", type=int, default=10000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.runs is not None and args.runs < 1:
        parser.error("--runs must be positive")
    if args.runs is None:
        result = METHODS["hybrid"]
        start = perf_counter()
        ans = result(bukin6, BOUNDS, max_nfe=args.max_nfe, seed=args.seed)
        elapsed = perf_counter() - start
        print(f"hybrid seed={args.seed} x=({ans['x'][0]:.12g}, {ans['x'][1]:.12g}) "
              f"f={ans['f']:.10g} NFE={ans['nfe']} t={elapsed:.6f} s")
    else:
        experiment(range(args.seed, args.seed + args.runs), list(METHODS),
                   args.max_nfe, args.out or ROOT / "results")


if __name__ == "__main__":
    main()
