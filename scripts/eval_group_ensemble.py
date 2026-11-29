# -*- coding: utf-8 -*-
"""Deep-ensemble baseline for the group head (CPU, existing 3-seed npz).

For each dataset/probe:
  - single-seed mean metrics;
  - 3-seed probability ensemble (mean of p_h);
  - same-model aggregation;
  - uncertainty ranking: ensemble confidence, entropy, ensemble variance, u^g.

Usage:
  python paper/eval_group_ensemble.py --groups ek100 \
      --paths paper/group_head_agg_ek100_uce4*.npz
  python paper/eval_group_ensemble.py --groups hand \
      --paths paper/group_head_agg_uce4*.npz
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "..", "cloud_pack"))
import eval_head_agg_blend as E  # noqa: E402


def macro_top1(p, y, min_n=40):
    pred = p.argmax(1)
    vals = []
    for g in np.unique(y):
        m = y == g
        if m.sum() >= min_n:
            vals.append(float((pred[m] == y[m]).mean()))
    return 100.0 * float(np.mean(vals)) if vals else float("nan")


def entropy(p, eps=1e-12):
    return -(p * np.log(p + eps)).sum(1)


def rank_auroc(score, err):
    """Higher score = more uncertain; err=1 is an error."""
    return float(roc_auc_score(err, score))


def summarize(p, y, ug=None):
    m = E.metrics(p, y)
    out = {
        "top1": float(m["top1"]),
        "macro": macro_top1(p, y),
        "ece": float(m["ece"]),
        "aurc": float(m["aurc"]),
        "e5": float(m["e5"]),
        "e20": float(m["e20"]),
    }
    err = (p.argmax(1) != y).astype(int)
    conf = p.max(1)
    out["auroc_conf"] = rank_auroc(-conf, err)
    out["auroc_entropy"] = rank_auroc(entropy(p), err)
    if ug is not None:
        out["auroc_ug"] = rank_auroc(ug, err)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", nargs="+", required=True)
    ap.add_argument("--groups", choices=["hand", "ek100"], default="ek100")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    paths = []
    for pat in args.paths:
        paths.extend(sorted(glob.glob(pat)) or [pat])
    paths = sorted(set(paths))
    if len(paths) < 2:
        raise SystemExit("need at least 2 seed npz, got %d" % len(paths))

    E.load_groups(args.groups)
    phs, pas, ugs = [], [], []
    y = None
    for path in paths:
        z = np.load(path, allow_pickle=True)
        if y is None:
            y = z["group_true"].astype(int)
        else:
            assert np.array_equal(y, z["group_true"].astype(int))
        alpha = z["alpha"].astype(np.float64)
        phs.append(E.head_prob(alpha))
        pa = z["verb_prob"].astype(np.float64) @ E.group_matrix()
        pa /= np.clip(pa.sum(1, keepdims=True), 1e-12, None)
        pas.append(pa)
        ugs.append(E.N_GROUPS / alpha.sum(1))

    phs = np.asarray(phs)
    pas = np.asarray(pas)
    ugs = np.asarray(ugs)
    p_ens = phs.mean(0)
    p_agg = pas.mean(0)
    ug_ens = ugs.mean(0)
    var = ((phs - p_ens[None]) ** 2).sum(2).mean(0)

    single = [summarize(ph, y, ugs[i]) for i, ph in enumerate(phs)]
    ens = summarize(p_ens, y, ug_ens)
    ens["auroc_var"] = rank_auroc(var, (p_ens.argmax(1) != y).astype(int))
    agg = summarize(p_agg, y)

    keys = ["top1", "macro", "ece", "aurc", "e5", "e20",
            "auroc_conf", "auroc_entropy", "auroc_ug"]
    print("paths: %d" % len(paths))
    print("%-10s %s" % ("metric", "single_mean±std"))
    for k in keys:
        vals = np.asarray([s[k] for s in single])
        print("%-10s %.3f ± %.3f" % (k, vals.mean(), vals.std(ddof=1)))
    print("\n%-10s %8s %8s" % ("metric", "ensemble", "agg_mean"))
    for k in keys:
        print("%-10s %8.3f %8.3f" % (k, ens.get(k, float("nan")),
                                     agg.get(k, float("nan"))))
    print("\nensemble var AUROC: %.3f" % ens["auroc_var"])

    if args.out:
        json.dump({"paths": paths, "single": single, "ensemble": ens,
                   "agg": agg}, open(args.out, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print("saved:", args.out)


if __name__ == "__main__":
    main()
