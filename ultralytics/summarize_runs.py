# summarize_runs.py
# Mean +/- std over repeated runs (seeds) and over folds, from the eval_summary.csv files written by evaluate_v2.py.
#
#   python summarize_runs.py predictions_iris_valall predictions_iris_valall_s1 predictions_iris_valall_s2 predictions_iris_valall_s3
#   python summarize_runs.py "predictions_iris_valall*"        a glob is expanded here too (quote it on Linux)
#   python summarize_runs.py <dirs> --out runs_summary.csv     also write the table (default: none)
#
# One run = one folder = one seed. Per group the script prints
#   - accuracy of every run (mean over its folds) and mean +/- std over the runs (std of the per-run accuracies, n-1)
#   - per fold: mean +/- std over the runs, min and max
#   - the pooled accuracy (all test images of all runs) and which weights were used (ckpt column of evaluate_v2.py)
# and, when a folder has compare_<dataset>_<mode>.csv (evaluate_v2.py --baselines), the baselines of the first folder.

import argparse
import csv
import glob
import statistics
import sys
from collections import defaultdict
from pathlib import Path

METRICS = ("accuracy", "balanced_accuracy", "macro_f1")


def mean_std(vals):
    vals = list(vals)
    if not vals:
        return float("nan"), float("nan")
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)


def expand(paths):
    out = []
    for p in paths:
        hits = sorted(glob.glob(p)) or [p]
        out += [Path(h) for h in hits]
    return out


def read_run(folder):
    f = folder / "eval_summary.csv"
    if not f.is_file():
        print(f"skipped (no eval_summary.csv): {folder}", file=sys.stderr)
        return None
    with open(f, "r", newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", help="prediction folders of evaluate_v2.py (--out-dir), one per seed; globs allowed")
    ap.add_argument("--out", default=None, help="write the per-group summary to this csv")
    a = ap.parse_args()

    folders = [d for d in expand(a.dirs) if d.is_dir()]
    runs = [(d, rows) for d in folders for rows in [read_run(d)] if rows]
    if not runs:
        sys.exit("no eval_summary.csv found in the given folders")

    by_group = defaultdict(list)  # group -> [(run name, rows)]
    for d, rows in runs:
        for g in sorted({r["group"] for r in rows}):
            by_group[g].append((d.name, [r for r in rows if r["group"] == g]))

    table = []
    for group, gruns in by_group.items():
        print(f"\n[{group}]  {len(gruns)} run(s)")
        print(f"  {'run':34} {'folds':>5} {'accuracy':>9} {'balanced':>9} {'macro F1':>9}  weights")
        per_run = {m: [] for m in METRICS}
        folds = defaultdict(lambda: {m: [] for m in METRICS})
        correct = n = 0
        for name, rows in gruns:
            for m in METRICS:
                per_run[m].append(statistics.mean(float(r[m]) for r in rows))
            for r in rows:
                for m in METRICS:
                    folds[int(r["fold"])][m].append(float(r[m]))
                correct += int(r["correct"])
                n += int(r["n"])
            used = sorted({r.get("ckpt") or "?" for r in rows})
            print(f"  {name:34} {len(rows):>5} {per_run['accuracy'][-1]:>9.4f} {per_run['balanced_accuracy'][-1]:>9.4f} "
                  f"{per_run['macro_f1'][-1]:>9.4f}  {','.join(used)}")
        print("  " + "-" * 78)
        stats = {m: mean_std(per_run[m]) for m in METRICS}
        print(f"  accuracy {stats['accuracy'][0]:.4f} +/- {stats['accuracy'][1]:.4f}   balanced {stats['balanced_accuracy'][0]:.4f} +/- "
              f"{stats['balanced_accuracy'][1]:.4f}   macro F1 {stats['macro_f1'][0]:.4f} +/- {stats['macro_f1'][1]:.4f}   "
              f"(std over {len(gruns)} runs)   pooled accuracy {correct / n:.4f}")
        print(f"  per fold, accuracy over the runs: {'fold':>4} {'mean':>7} {'std':>7} {'min':>7} {'max':>7}")
        for f in sorted(folds):
            v = folds[f]["accuracy"]
            mu, sd = mean_std(v)
            print(f"  {'':33} {f:>4} {mu:>7.4f} {sd:>7.4f} {min(v):>7.4f} {max(v):>7.4f}")
            table.append({"group": group, "scope": f"fold_{f}", "runs": len(v), "accuracy_mean": round(mu, 4), "accuracy_std": round(sd, 4),
                          "accuracy_min": round(min(v), 4), "accuracy_max": round(max(v), 4)})
        table.append({"group": group, "scope": "all_folds", "runs": len(gruns), "accuracy_mean": round(stats["accuracy"][0], 4),
                      "accuracy_std": round(stats["accuracy"][1], 4), "accuracy_min": round(min(per_run["accuracy"]), 4),
                      "accuracy_max": round(max(per_run["accuracy"]), 4)})

    cmp_files = sorted(folders[0].glob("compare_*.csv")) if folders else []
    for f in cmp_files:
        with open(f, "r", newline="", encoding="utf-8-sig") as fh:
            rows = [r for r in csv.DictReader(fh) if not r["method"].startswith("YOLO")]
        if rows:
            print(f"\nbaselines ({f.parent.name}/{f.name}, mean +/- std over the folds):")
            for r in rows:
                print(f"  {r['method']:16} accuracy {float(r['accuracy_mean']):.4f} +/- {float(r['accuracy_std']):.4f}   "
                      f"macro F1 {float(r['macro_f1_mean']):.4f}")

    if a.out and table:
        with open(a.out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
        print(f"\nwritten: {a.out}")


if __name__ == "__main__":
    main()
