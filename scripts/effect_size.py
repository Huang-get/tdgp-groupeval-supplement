# -*- coding: utf-8 -*-
"""图 3 / 附录 C 的效应量与置信区间。

输出 paper/effect_size.md 与 effect_size.json。
语义：119 个有宾语的动词，组内/组间 Jaccard，唯一对。
视觉：119 个有帧的动词，去中心化余弦，唯一对。

区间统一按“动词”重采样（cluster bootstrap）：每次抽取动词的重数权重，
组内与组间在同一组权重上同步计算，避免把共享动词的动词对当独立样本。
"""
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "..", "cloud_pack"))
from verb_groups import VERB2GROUP  # noqa: E402


def cluster_ci(sim, labels, n_boot=4000, seed=0):
    """按动词重采样的组内−组间差值 CI。

    sim: n×n 相似度矩阵；labels: 长度 n 的组标签。
    返回 (within, between, diff, lo, hi), n_within, n_between。
    """
    n = sim.shape[0]
    labels = np.asarray(labels)
    mw = (labels[:, None] == labels[None, :]).astype(float)
    np.fill_diagonal(mw, 0.0)
    mb = 1.0 - mw
    np.fill_diagonal(mb, 0.0)

    def wmean(w, m):
        return float(w @ (sim * m) @ w / (w @ m @ w))

    w0 = np.ones(n)
    within = wmean(w0, mw)
    between = wmean(w0, mb)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for k in range(n_boot):
        w = rng.multinomial(n, np.ones(n) / n).astype(float)
        vals[k] = wmean(w, mw) - wmean(w, mb)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return (within, between, within - between, float(lo), float(hi),
            int(mw.sum() / 2), int(mb.sum() / 2))


def diff_stat(sim, labels):
    labels = np.asarray(labels)
    mw = (labels[:, None] == labels[None, :]).astype(float)
    np.fill_diagonal(mw, 0.0)
    mb = 1.0 - mw
    np.fill_diagonal(mb, 0.0)
    w = np.ones(len(labels))
    return (float(w @ (sim * mw) @ w / (w @ mw @ w))
            - float(w @ (sim * mb) @ w / (w @ mb @ w)))


def perm_p(sim, labels, n_perm=2000, seed=0):
    """固定组大小的置换检验：打乱动词—组对应，比较组内−组间差。"""
    labels = np.asarray(labels)
    obs = diff_stat(sim, labels)
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_perm):
        if diff_stat(sim, rng.permutation(labels)) >= obs:
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def semantic():
    prof = json.load(open(os.path.join(BASE, "verb_profile.json"),
                          encoding="utf-8"))
    nouns = {int(k): set(v["nouns"]) for k, v in prof.items()}
    valid = [v for v in sorted(nouns) if nouns[v]]
    n = len(valid)
    sim = np.zeros((n, n))
    for i, a in enumerate(valid):
        for j in range(i + 1, n):
            b = valid[j]
            sa, sb = nouns[a], nouns[b]
            sim[i, j] = sim[j, i] = len(sa & sb) / len(sa | sb)
    labels = [VERB2GROUP[v] for v in valid]
    return cluster_ci(sim, labels) + (perm_p(sim, labels),)


def visual():
    d = np.load(os.path.join(BASE, "visual_sim_raw.npz"))
    proto = d["proto"].astype(np.float64)
    count = d["count"]
    used = np.where(count > 0)[0]
    centered = proto.copy()
    centered[used] -= proto[used].mean(0, keepdims=True)
    x = centered / np.maximum(np.linalg.norm(centered, axis=1,
                                             keepdims=True), 1e-8)
    valid = [int(v) for v in used]
    xv = x[valid]
    sim = xv @ xv.T
    labels = [VERB2GROUP[v] for v in valid]
    return cluster_ci(sim, labels) + (perm_p(sim, labels),)


def main():
    sw, sb, sd, slo, shi, nw, nb, sp = semantic()
    vw, vb, vd, vlo, vhi, mw, mb, vp = visual()
    out = {
        "method": "verb-level cluster bootstrap, 4000 draws; "
                  "fixed-group-size permutation test, 2000 draws",
        "semantic": {"within": sw, "between": sb, "diff": sd,
                     "ci95": [slo, shi], "n_within": nw,
                     "n_between": nb, "ratio": sw / sb,
                     "perm_p": sp, "n_perm": 2000},
        "visual": {"within": vw, "between": vb, "diff": vd,
                   "ci95": [vlo, vhi], "n_within": mw,
                   "n_between": mb, "perm_p": vp, "n_perm": 2000},
    }
    print("semantic: within %.4f between %.4f diff %.4f CI [%.4f, %.4f] "
          "pairs %d/%d p=%.4f" % (sw, sb, sd, slo, shi, nw, nb, sp))
    print("visual:   within %.4f between %.4f diff %.4f CI [%.4f, %.4f] "
          "pairs %d/%d p=%.4f" % (vw, vb, vd, vlo, vhi, mw, mb, vp))

    with open(os.path.join(BASE, "effect_size.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(os.path.join(BASE, "effect_size.md"), "w",
              encoding="utf-8") as f:
        f.write("# 图 3 / 附录 C 的效应量\n\n")
        f.write("| 度量 | 组内 | 组间 | 差 | 95% percentile cluster CI | 对数（内/间） |\n")
        f.write("|---|---:|---:|---:|---|---|\n")
        f.write("| 语义 Jaccard | %.4f | %.4f | %.4f | [%.4f, %.4f] | %d / %d |\n"
                % (sw, sb, sd, slo, shi, nw, nb))
        f.write("| 视觉去中心余弦 | %.4f | %.4f | %.4f | [%.4f, %.4f] | %d / %d |\n"
                % (vw, vb, vd, vlo, vhi, mw, mb))
        f.write("\n说明：语义 119 个有宾语的动词，视觉 119 个有帧的动词；"
                "组内只计唯一对。区间按动词重采样（percentile cluster bootstrap），"
                "组内与组间共用同一组权重，4,000 次；固定组大小置换检验 2,000 次，"
                "语义 p=%.4f，视觉 p=%.4f。\n" % (sp, vp))
    print("saved: effect_size.md/json")


if __name__ == "__main__":
    main()
