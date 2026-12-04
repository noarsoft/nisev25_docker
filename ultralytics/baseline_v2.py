# baseline_v2.py
# Standard machine-learning baselines (SVM, XGBoost, decision tree, k-nearest neighbours) on the same cross-validation folds
# as the YOLO strip models, scored with the same metrics as evaluate_v2.py, so the two can be compared directly.
#
#   python baseline_v2.py                                    every dataset x mode of train_config.json select
#   python baseline_v2.py --datasets iris,wine --modes nopca
#   python baseline_v2.py --models svm,knn --folds 0,1       a subset of the models / folds
#   python baseline_v2.py --no-scale                         raw features for SVM / kNN (default: standardised)
#   python evaluate_v2.py --baselines                        YOLO evaluation, then these baselines and the comparison
#
# Data: <data_root>/<dataset>/split/<mode>/fold_<f>/{train,val,test}.csv (+ split/manifest.json for the label column), i.e. the
# exact rows the YOLO folds were built from:  python transfer.py export --what folder --path <dataset>/split
# Protocol: fit on train.csv, score on test.csv (val.csv is not used: YOLO needs it to pick its best epoch, the baselines have
# no such step). scikit-learn defaults for every model (SVC rbf, 100 XGBoost trees, unpruned tree, k = 5);
# SVM and kNN get a StandardScaler fitted on train only (--no-scale to switch it off). Seed: --seed (default 42).
# Needs numpy + scikit-learn; XGBoost is optional, a missing library only skips that model:  pip install -r requirements-baseline.txt
# Writes predictions/baseline_<dataset>_<mode>.json, predictions/baseline_summary.csv (one row per model and fold) and, when
# eval_<dataset>_<mode>_algo*_k*.json of evaluate_v2.py exists, prints and writes predictions/compare_<dataset>_<mode>.csv.
# mean +/- std are over the folds, like evaluate_v2.py.

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

import train_v2
from evaluate_v2 import fold_metrics, mean_std

HERE = Path(__file__).resolve().parent
MODELS = ["svm", "xgboost", "decision_tree", "knn"]
TITLES = {"svm": "SVM", "xgboost": "XGBoost", "decision_tree": "Decision tree", "knn": "kNN (k=5)"}


def make_model(name, seed, scale):
    """a fresh, unfitted estimator, or None when its library is missing"""
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    def scaled(est):
        return make_pipeline(StandardScaler(), est) if scale else est

    if name == "svm":
        return scaled(SVC(random_state=seed))
    if name == "knn":
        return scaled(KNeighborsClassifier())
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=seed)
    if name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError:
            return None
        return XGBClassifier(n_estimators=100, random_state=seed, n_jobs=1, verbosity=0)
    sys.exit(f"unknown model '{name}' (choose from {', '.join(MODELS)})")


def read_rows(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"{path} has no rows")
    return rows


def to_xy(rows, label_col, path):
    cols = [c for c in rows[0] if c not in (label_col, "row_id")]
    try:
        x = np.array([[float(r[c]) for c in cols] for r in rows], dtype=float)
    except (TypeError, ValueError) as e:
        sys.exit(f"{path}: a feature column is not numeric ({e})")
    return x, [str(r[label_col]) for r in rows]


def label_column(split_dir, sample_row):
    try:
        with open(split_dir / "manifest.json", "r", encoding="utf-8-sig") as f:
            col = json.load(f).get("label_header")
    except (OSError, json.JSONDecodeError):
        col = None
    return col if col in sample_row else list(sample_row)[-1]


def run_dataset_mode(ds, mode, data_root, folds, models, seed, scale, out_dir):
    """fit every model on every fold of one dataset/mode; returns (summary dict, csv rows) or None when there is no data"""
    mode_dir = data_root / ds / "split" / mode
    fold_dirs = sorted(mode_dir.glob("fold_*"), key=lambda p: int(p.name.split("_")[1])) if mode_dir.is_dir() else []
    fold_dirs = [p for p in fold_dirs if folds is None or int(p.name.split("_")[1]) in folds]
    if not fold_dirs:
        print(f"[{ds}/{mode}] no fold under {mode_dir} (python transfer.py export --what folder --path {ds}/split)")
        return None
    print(f"\n[{ds}/{mode}]")
    summary = {"dataset": ds, "mode": mode, "seed": seed, "scaled": scale, "models": {}}
    rows_out = []
    for name in models:
        if make_model(name, seed, scale) is None:
            print(f"  {TITLES[name]}: library not installed, skipped (pip install -r requirements-baseline.txt)")
            continue
        per_fold, total, labels = [], None, None
        for fd in fold_dirs:
            fold = int(fd.name.split("_")[1])
            train_rows, test_rows = read_rows(fd / "train.csv"), read_rows(fd / "test.csv")
            col = label_column(data_root / ds / "split", train_rows[0])
            xtr, ytr = to_xy(train_rows, col, fd / "train.csv")
            xte, yte = to_xy(test_rows, col, fd / "test.csv")
            labels = sorted(set(ytr))
            index = {c: i for i, c in enumerate(labels)}
            ytr_i = np.array([index[c] for c in ytr])
            model = make_model(name, seed, scale)
            t0 = time.perf_counter()
            model.fit(xtr, ytr_i)
            fit_sec = time.perf_counter() - t0
            t0 = time.perf_counter()
            pred = model.predict(xte)
            predict_ms = (time.perf_counter() - t0) * 1000 / len(xte)
            k = len(labels)
            cm = np.zeros((k, k + 1), dtype=int)
            for truth, p in zip(yte, pred):
                if truth in index:  # a class never seen in train cannot be scored per class (same rule as evaluate_v2.py)
                    cm[index[truth], int(p)] += 1
            m = fold_metrics(cm)
            m.update(fold=fold, fit_sec=fit_sec, predict_ms=predict_ms)
            per_fold.append(m)
            total = cm if total is None else total + cm
            rows_out.append({"dataset": ds, "mode": mode, "model": name,
                             **{c: (round(m[c], 4) if isinstance(m[c], float) else m[c])
                                for c in ("fold", "n", "correct", "accuracy", "balanced_accuracy", "macro_f1", "fit_sec", "predict_ms")}})
        entry = {"per_fold": per_fold, "labels": labels,
                 "pooled_accuracy": sum(m["correct"] for m in per_fold) / sum(m["n"] for m in per_fold),
                 "confusion_matrix_sum": {"rows": "true", "columns": labels, "matrix": total[:, :len(labels)].tolist()}}
        for key in ("accuracy", "balanced_accuracy", "macro_f1", "fit_sec", "predict_ms"):
            mu, sd = mean_std([m[key] for m in per_fold])
            entry[key] = {"mean": mu, "std": sd}
        summary["models"][name] = entry
        print(f"  {TITLES[name]:<14} accuracy {entry['accuracy']['mean']:.4f} +/- {entry['accuracy']['std']:.4f}   "
              f"balanced {entry['balanced_accuracy']['mean']:.4f}   macro F1 {entry['macro_f1']['mean']:.4f}   "
              f"fit {entry['fit_sec']['mean']:.3f}s   predict {entry['predict_ms']['mean']:.3f} ms/sample   ({len(per_fold)} folds)")
    if not summary["models"]:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"baseline_{ds}_{mode}.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    return summary, rows_out


def yolo_results(ds, mode, out_dir):
    """eval_<ds>_<mode>_algo<a>_k<k>.json files written by evaluate_v2.py -> [(label, summary)]"""
    found = []
    for p in sorted(Path(out_dir).glob(f"eval_{ds}_{mode}_algo*_k*.json")):
        try:
            with open(p, "r", encoding="utf-8") as f:
                s = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        found.append((f"YOLOv8 {p.stem[len('eval_' + ds + '_' + mode + '_'):]}", s))
    return found


def compare(ds, mode, summary, out_dir):
    """one table: the baselines next to the YOLO groups of the same dataset and mode"""
    rows = []
    for label, s in yolo_results(ds, mode, out_dir):
        rows.append((label, s["accuracy"], s["balanced_accuracy"], s["macro_f1"]))
    for name, e in summary["models"].items():
        rows.append((TITLES[name], e["accuracy"], e["balanced_accuracy"], e["macro_f1"]))
    if not any(r[0].startswith("YOLO") for r in rows):
        print(f"  (no eval_{ds}_{mode}_algo*_k*.json in {out_dir}: run evaluate_v2.py to add the YOLO rows)")
    w = max(len(r[0]) for r in rows)
    print(f"\n  comparison {ds}/{mode} (mean +/- std over the folds, same test rows):")
    print(f"  {'method':<{w}} {'accuracy':>16} {'balanced acc.':>16} {'macro F1':>16}")
    for label, a, b, f in rows:
        print(f"  {label:<{w}} " + "".join(f"{x['mean']:>9.4f} +/- {x['std']:.3f}" for x in (a, b, f)))
    with open(Path(out_dir) / f"compare_{ds}_{mode}.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["dataset", "mode", "method", "accuracy_mean", "accuracy_std", "balanced_accuracy_mean", "balanced_accuracy_std",
                     "macro_f1_mean", "macro_f1_std"])
        for label, a, b, f in rows:
            wr.writerow([ds, mode, label] + [round(v, 4) for x in (a, b, f) for v in (x["mean"], x["std"])])


def run(pairs, data_root, folds, models, seed, scale, out_dir):
    """pairs: [(dataset, mode), ...]"""
    out_dir = Path(out_dir)
    all_rows = []
    for ds, mode in pairs:
        res = run_dataset_mode(ds, mode, data_root, folds, models, seed, scale, out_dir)
        if res:
            compare(ds, mode, res[0], out_dir)
            all_rows.extend(res[1])
    if all_rows:
        cols = ["dataset", "mode", "model", "fold", "n", "correct", "accuracy", "balanced_accuracy", "macro_f1", "fit_sec", "predict_ms"]
        with open(out_dir / "baseline_summary.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(all_rows)
        print(f"\nwritten: {out_dir / 'baseline_summary.csv'}, baseline_<dataset>_<mode>.json and compare_<dataset>_<mode>.csv")
    return len(all_rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default=None, help="comma-separated; default: train_config.json select.datasets")
    ap.add_argument("--modes", default=None, help="comma-separated; default: train_config.json select.modes")
    ap.add_argument("--folds", default=None, help="comma-separated; default: every fold found")
    ap.add_argument("--models", default=",".join(MODELS), help=f"comma-separated subset of {','.join(MODELS)}")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-scale", action="store_true", help="do not standardise the features for SVM / kNN")
    ap.add_argument("--out-dir", default=str(HERE / "predictions"))
    ap.add_argument("--config", default=str(train_v2.DEFAULT_CONFIG))
    ap.add_argument("--data-root", dest="data_root", default=None)
    a = ap.parse_args()

    cfg = train_v2.load_config(a.config)
    data_root = train_v2.resolve(a.data_root or cfg["data_root"])
    datasets = a.datasets.split(",") if a.datasets else cfg["select"]["datasets"]
    if datasets in ("*", ["*"]):
        datasets = sorted(p.name for p in data_root.iterdir() if p.is_dir()) if data_root.is_dir() else []
    modes = a.modes.split(",") if a.modes else cfg["select"]["modes"]
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    for m in models:
        if m not in MODELS:
            sys.exit(f"unknown model '{m}' (choose from {', '.join(MODELS)})")
    folds = {int(x) for x in a.folds.split(",")} if a.folds else None
    n = run([(d, m) for d in datasets for m in modes], data_root, folds, models, a.seed, not a.no_scale, a.out_dir)
    sys.exit(0 if n else 1)


if __name__ == "__main__":
    main()
