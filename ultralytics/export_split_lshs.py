# export_split_lshs.py
# Split csv files (train / val / test per fold) together with the Ls/Hs that gen_folds.py uses to turn a row into a strip.
# Pure python (no pandas / lib.py). Reads out/split_backup.tar.gz or an unpacked folder that holds <dataset>/split/...
#
#   python export_split_lshs.py                                   all datasets -> out/web_export/
#   python export_split_lshs.py --datasets iris --modes nopca
#   python export_split_lshs.py --src out/split_backup.tar.gz --dest web/data
#
# Output:
#   <dest>/lshs.csv                                          dataset,mode,fold,feature,raw_min,raw_max,Ls,Hs  (every feature of every fold)
#   <dest>/<dataset>/<mode>/fold_<f>/{train,val,test}.csv    copied unchanged (row_id, features..., label)
#   <dest>/<dataset>/<mode>/fold_<f>/lshs.json               {features, label, labels, raw_min, raw_max, Ls, Hs, n_train, n_val, n_test}
#
# Ls/Hs are exactly what gen_folds.py computes: raw_min/raw_max = min/max of the train.csv column of that fold,
# then lib.max_min_range_expand: Ls = min - (max - min), Hs = max + (max - min).  A value v of a feature is drawn as
# (v - Ls) / (Hs - Ls) of the colour range, so the same Ls/Hs must be used for a new row (test rows included).

import argparse
import csv
import io
import json
import re
import shutil
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARTS = ("train", "val", "test")
PATH_RE = re.compile(r"^(?:\./)?([^/]+)/split/(nopca|pca)/fold_(\d+)/(train|val|test)\.csv$")


def read_source(src):
    """-> {(dataset, mode, fold): {part: csv text}}"""
    found = {}
    src = Path(src)
    if src.is_file():
        with tarfile.open(src, "r:*") as tf:
            for m in tf.getmembers():
                g = PATH_RE.match(m.name.replace("\\", "/")) if m.isfile() else None
                if g:
                    found.setdefault((g[1], g[2], int(g[3])), {})[g[4]] = tf.extractfile(m).read().decode("utf-8-sig")
    else:
        for p in src.rglob("*.csv"):
            g = PATH_RE.match(p.relative_to(src).as_posix())
            if g:
                found.setdefault((g[1], g[2], int(g[3])), {})[g[4]] = p.read_text(encoding="utf-8-sig")
    return found


def parse(text):
    rows = list(csv.reader(io.StringIO(text)))
    return rows[0], rows[1:]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(HERE / "out" / "split_backup.tar.gz"), help="split_backup.tar.gz or a folder with <dataset>/split/")
    ap.add_argument("--dest", default=str(HERE / "out" / "web_export"))
    ap.add_argument("--datasets", default="", help="comma list (default: all)")
    ap.add_argument("--modes", default="nopca,pca")
    a = ap.parse_args()

    want_ds = {x.strip() for x in a.datasets.split(",") if x.strip()}
    want_modes = {x.strip() for x in a.modes.split(",") if x.strip()}
    found = read_source(a.src)
    if not found:
        raise SystemExit(f"no <dataset>/split/<mode>/fold_<f>/<part>.csv found in {a.src}")

    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    lines, n_fold = [], 0
    for (ds, mode, fold), parts in sorted(found.items()):
        if (want_ds and ds not in want_ds) or mode not in want_modes or set(parts) != set(PARTS):
            continue
        header, train = parse(parts["train"])
        feats, label = header[1:-1], header[-1]
        cols = list(zip(*[[float(r[i + 1]) for i in range(len(feats))] for r in train]))
        raw_min = [min(c) for c in cols]
        raw_max = [max(c) for c in cols]
        ls = [lo - (hi - lo) for lo, hi in zip(raw_min, raw_max)]
        hs = [hi + (hi - lo) for lo, hi in zip(raw_min, raw_max)]
        labels = sorted({r[-1] for p in PARTS for r in parse(parts[p])[1]})
        fdir = dest / ds / mode / f"fold_{fold}"
        fdir.mkdir(parents=True, exist_ok=True)
        for p in PARTS:
            (fdir / f"{p}.csv").write_text(parts[p], encoding="utf-8", newline="")
        info = {"dataset": ds, "mode": mode, "fold": fold, "features": feats, "label": label, "labels": labels,
                "raw_min": raw_min, "raw_max": raw_max, "Ls": ls, "Hs": hs,
                "n_train": len(train), "n_val": len(parse(parts["val"])[1]), "n_test": len(parse(parts["test"])[1])}
        (fdir / "lshs.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        for f, lo, hi, l, h in zip(feats, raw_min, raw_max, ls, hs):
            lines.append([ds, mode, fold, f, lo, hi, l, h])
        n_fold += 1

    with open(dest / "lshs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "mode", "fold", "feature", "raw_min", "raw_max", "Ls", "Hs"])
        w.writerows(lines)
    print(f"{n_fold} dataset/mode/fold folders + lshs.csv ({len(lines)} features) written to {dest}")


if __name__ == "__main__":
    main()
