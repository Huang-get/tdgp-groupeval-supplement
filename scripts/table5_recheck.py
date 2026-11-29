# -*- coding: utf-8 -*-
"""把表 5 的“组内聚度−随机基线”列统一到 7,021 全对基线。

旧版把人工划分的 0.0545（全部 406 个组内对）减去 0.0369（200 对抽样），
分子与分母不是同一集合。本脚本对人工 19 组与 P1—P6 六套划分统一使用
119 个有名动词全部 7,021 对的精确均值 0.0329。

区间按“动词”重采样（cluster bootstrap），不是把动词对当独立样本：
每次抽取 119 个动词的重数权重，两套划分在同一组权重上同步计算，
因此既保留共享动词带来的相关，也保证差值 CI 是配对区间。

只读；不训练、不改组表。
"""
import itertools
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(ROOT, "cloud_pack"))
from prompt_partitions import PARTITIONS  # noqa: E402
from verb_groups import VERB2GROUP  # noqa: E402

PROF = json.load(open(os.path.join(BASE, "verb_profile.json"),
                      encoding="utf-8"))
NAME2ID = {v["name"].lower(): int(k) for k, v in PROF.items() if v["name"]}
NOUNS = {int(k): set(v["nouns"]) for k, v in PROF.items()}
VALID = [v for v in sorted(NOUNS) if NOUNS[v]]
N = len(VALID)
POS = {v: i for i, v in enumerate(VALID)}

J = np.zeros((N, N))
for i, a in enumerate(VALID):
    for j in range(i + 1, N):
        b = VALID[j]
        sa, sb = NOUNS[a], NOUNS[b]
        J[i, j] = J[j, i] = len(sa & sb) / len(sa | sb)
BASE_MEAN = float(J[np.triu_indices(N, 1)].mean())


def indicator(labels):
    """同组且不同动词的位置为 1。"""
    m = np.zeros((N, N))
    for i, a in enumerate(VALID):
        for j, b in enumerate(VALID):
            if i != j and a in labels and b in labels \
                    and labels[a] == labels[b]:
                m[i, j] = 1.0
    return m


def wmean(w, m):
    """加权组内 Jaccard 均值：Σ w_i w_j J_ij / Σ w_i w_j。"""
    return float(w @ (J * m) @ w / (w @ m @ w))


def cluster_ci(m, n_boot=4000, seed=0):
    rng = np.random.default_rng(seed)
    w0 = np.ones(N)
    point = wmean(w0, m)
    vals = np.empty(n_boot)
    for k in range(n_boot):
        w = rng.multinomial(N, np.ones(N) / N).astype(float)
        vals[k] = wmean(w, m)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def paired_diff(m1, m2, n_boot=4000, seed=0):
    rng = np.random.default_rng(seed)
    w0 = np.ones(N)
    point = wmean(w0, m1) - wmean(w0, m2)
    vals = np.empty(n_boot)
    for k in range(n_boot):
        w = rng.multinomial(N, np.ones(N) / N).astype(float)
        vals[k] = wmean(w, m1) - wmean(w, m2)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def main():
    manual = {}
    for v, g in VERB2GROUP.items():
        if v in POS:
            manual[v] = g
    rows = [("人工", manual)]
    for key in sorted(PARTITIONS):
        labels = {}
        for gname, verbs in PARTITIONS[key].items():
            for w in verbs:
                w = w.lower()
                if w in NAME2ID and NAME2ID[w] in POS:
                    labels[NAME2ID[w]] = gname
        rows.append((key, labels))

    out = {"exact_baseline": BASE_MEAN, "n_pairs": N * (N - 1) // 2,
           "rows": {}}
    lines = [
        "# 表 5 聚度列的基数复核",
        "",
        "全对基线：%d 个有名动词的全部 %d 对，均值 %.4f。" % (
            N, N * (N - 1) // 2, BASE_MEAN),
        "",
        "| 划分 | 组内对数 | 组内均值 | −全对基线 | 95% cluster CI |",
        "|---|---:|---:|---:|---|",
    ]
    mats = {}
    for name, labels in rows:
        m = indicator(labels)
        mats[name] = m
        point, lo, hi = cluster_ci(m)
        n_within = int(m.sum() / 2)
        out["rows"][name] = {
            "n_within_pairs": n_within,
            "within": point,
            "minus_baseline": point - BASE_MEAN,
            "ci95_within": [lo, hi],
            "ci95_minus_baseline": [lo - BASE_MEAN, hi - BASE_MEAN],
        }
        lines.append("| %s | %d | %.4f | %+.4f | [%+.4f, %+.4f] |" % (
            name, n_within, point, point - BASE_MEAN,
            lo - BASE_MEAN, hi - BASE_MEAN))

    point, dlo, dhi = paired_diff(mats["人工"], mats["P1"])
    out["manual_minus_p1_paired_cluster"] = {
        "mean": point,
        "ci95": [dlo, dhi],
        "n_boot": 4000,
        "note": "same verb weights per draw; verbs resampled as clusters",
    }
    lines += [
        "",
        "人工−P1（配对 cluster bootstrap，同一组动词权重）：%+.4f，"
        "95%% CI [%+.4f, %+.4f]。" % (point, dlo, dhi),
        "",
        "旧版人工行 +0.0176 = 0.0545 − 0.0369（分子全对、分母抽样），已废弃。",
    ]

    with open(os.path.join(BASE, "table5_recheck.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(os.path.join(BASE, "table5_recheck.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
