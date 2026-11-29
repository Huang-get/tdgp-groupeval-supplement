# -*- coding: utf-8 -*-
"""汇总 no-stopgrad（或任意）组头 npz 的组级指标。

输入：cloud_pack/export_head_agg.py 导出的 npz（可多个种子）。
输出：逐 seed 的 head/agg 整体 top-1、宏平均 top-1（n>=40）、ECE、AURC、
e@5/e@20，以及跨 seed 均值±标准差。

用法：
  python paper/eval_nosg_group.py paper/group_head_agg_nosg4*.npz
  python paper/eval_nosg_group.py paper/group_head_agg_uce4*.npz --out /tmp/uce.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "..", "cloud_pack"))
import eval_head_agg_blend as E  # noqa: E402


def macro_top1(p, y, min_n):
    pred = p.argmax(1)
    vals, cover = [], 0
    for g in np.unique(y):
        m = y == g
        if m.sum() >= min_n:
            vals.append(float((pred[m] == y[m]).mean()))
            cover += int(m.sum())
    return 100.0 * float(np.mean(vals)) if vals else float("nan"), len(vals), cover


def one(path, groups, min_n):
    E.load_groups(groups)
    z = np.load(path, allow_pickle=True)
    y = z["group_true"].astype(int)
    pa = z["verb_prob"].astype(np.float64) @ E.group_matrix()
    pa /= np.clip(pa.sum(1, keepdims=True), 1e-12, None)
    ph = E.head_prob(z["alpha"].astype(np.float64))
    out = {"n": int(len(y)), "rows": {}}
    for key, p in (("head", ph), ("agg", pa)):
        m = E.metrics(p, y)
        macro, n_groups, cover = macro_top1(p, y, min_n)
        m.update({"macro_top1": macro, "n_macro_groups": n_groups,
                  "n_macro_samples": cover})
        out["rows"][key] = m
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", nargs="+")
    ap.add_argument("--groups", choices=["hand", "p1", "p3", "ek100"],
                    default="hand")
    ap.add_argument("--min-n", type=int, default=40)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    paths = []
    for pat in args.npz:
        paths.extend(sorted(glob.glob(pat)) or [pat])
    paths = sorted(set(paths))
    res = {}
    for path in paths:
        res[os.path.basename(path)] = one(path, args.groups, args.min_n)

    keys = ["top1", "macro_top1", "ece", "aurc", "e5", "e20"]
    print("%-28s %-5s %7s %7s %7s %7s %7s %7s" % (
        "npz", "row", *keys))
    for name, r in res.items():
        for row in ("head", "agg"):
            m = r["rows"][row]
            print("%-28s %-5s %7.2f %7.2f %7.2f %7.2f %7.2f %7.2f" % (
                name[:28], row, *[m[k] for k in keys]))

    agg = {}
    for row in ("head", "agg"):
        agg[row] = {}
        for k in keys:
            vals = np.asarray([r["rows"][row][k] for r in res.values()])
            agg[row][k] = {"mean": float(vals.mean()),
                           "std": float(vals.std(ddof=1)) if len(vals) > 1
                           else 0.0}
    print("\n%-5s %s" % ("row", "  ".join(
        "%s=%.2f±%.2f" % (k, agg["head"][k]["mean"], agg["head"][k]["std"])
        for k in keys)))
    print("%-5s %s" % ("agg", "  ".join(
        "%s=%.2f±%.2f" % (k, agg["agg"][k]["mean"], agg["agg"][k]["std"])
        for k in keys)))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"per_seed": res, "mean_std": agg,
                       "groups": args.groups, "min_n": args.min_n},
                      f, ensure_ascii=False, indent=2)
        print("saved:", args.out)


if __name__ == "__main__":
    main()
