# -*- coding: utf-8 -*-
"""EK100 的组内−全对基线 Jaccard 差与 percentile cluster CI。

与 paper/table5_recheck.py 同一口径：按动词重采样（cluster bootstrap），
每次抽取 97 个动词的重数权重，计算加权组内均值，再减去全部 4,656 对的
精确均值。只读；不训练、不改组表。
"""
import collections
import csv
import importlib.util
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
MOD = os.path.join(ROOT, "exp_code", "scalable-anticipation", "scalant",
                   "utils", "verb_groups_ek100.py")
ACT = os.path.join(ROOT, "exp_code", "scalable-anticipation", "annotations",
                   "ek100_rulstm", "actions.csv")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    mod = load_module(MOD, "verb_groups_ek100")
    n = len(mod.VERB2GROUP)
    nsets = collections.defaultdict(set)
    for r in csv.DictReader(open(ACT, encoding="utf-8")):
        nsets[int(r["verb"])].add(int(r["noun"]))
    valid = [v for v in sorted(nsets) if nsets[v]]
    labels = np.asarray([mod.VERB2GROUP[v] for v in valid])
    m = len(valid)

    sim = np.zeros((m, m))
    for i, a in enumerate(valid):
        for j in range(i + 1, m):
            b = valid[j]
            sim[i, j] = sim[j, i] = len(nsets[a] & nsets[b]) / len(
                nsets[a] | nsets[b])

    mw = (labels[:, None] == labels[None, :]).astype(float)
    np.fill_diagonal(mw, 0.0)
    mb = 1.0 - mw
    np.fill_diagonal(mb, 0.0)

    def wmean(w, mask):
        return float(w @ (sim * mask) @ w / (w @ mask @ w))

    w0 = np.ones(m)
    within = wmean(w0, mw)
    between = wmean(w0, mb)
    base = float(sim[np.triu_indices(m, 1)].mean())
    diff = within - base

    rng = np.random.default_rng(0)
    n_boot = 4000
    vals = np.empty(n_boot)
    for k in range(n_boot):
        w = rng.multinomial(m, np.ones(m) / m).astype(float)
        vals[k] = wmean(w, mw) - base
    lo, hi = np.percentile(vals, [2.5, 97.5])

    out = {
        "n_verbs": n,
        "n_valid": m,
        "n_within_pairs": int(mw.sum() / 2),
        "n_between_pairs": int(mb.sum() / 2),
        "within": within,
        "between": between,
        "random_all_pairs": base,
        "within_minus_random": diff,
        "ratio": within / base,
        "ci95_percentile_cluster": [float(lo), float(hi)],
        "n_boot": n_boot,
    }
    path_json = os.path.join(BASE, "ek100_cohesion_ci.json")
    path_md = os.path.join(BASE, "ek100_cohesion_ci.md")
    with open(path_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    lines = [
        "# EK100 聚度与随机基线",
        "",
        "| 指标 | 值 |",
        "|---|---:|",
        "| 有效动词 / 组内对 / 组间对 | %d / %d / %d |" % (
            m, out["n_within_pairs"], out["n_between_pairs"]),
        "| 组内 Jaccard | %.4f |" % within,
        "| 组间 Jaccard | %.4f |" % between,
        "| 全对基线（%d 对） | %.4f |" % (m * (m - 1) // 2, base),
        "| 组内−基线 | %+.4f |" % diff,
        "| 倍数 | %.2f |" % (within / base),
        "| 95%% percentile cluster CI | [%+.4f, %+.4f] |" % (lo, hi),
        "",
        "按动词重采样 4,000 次；区间与点估计均为“组内均值−全对基线”口径。",
    ]
    with open(path_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
