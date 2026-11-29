# -*- coding: utf-8 -*-
"""图 4：组间语义相似度（热图 + 组内条形 + 组内/组间均值）。"""
import itertools
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "figures")
sys.path.insert(0, os.path.join(BASE, "..", "cloud_pack"))
from verb_groups import GROUP_NAMES, VERB2GROUP, N_GROUPS  # noqa: E402

EN = {
    "移动转移": "transfer", "开启打开": "open/close", "清洁": "cleaning",
    "切割": "cutting", "混合搅拌": "mixing", "液体处理": "liquid",
    "开关通断": "switching", "旋转调节": "turning", "检查感知": "inspection",
    "挤压按压": "pressing", "添加调味": "seasoning",
    "包裹悬挂穿戴": "cover/wear", "破坏刺入": "breaking",
    "固定拿持": "holding", "整理分类存放": "arranging",
    "身体移动": "posture", "使用操作": "generic", "烹饪食用": "cooking",
    "拉拽其他": "pulling",
}

M = np.load(os.path.join(BASE, "semantic_sim_matrix.npy"))
n = M.shape[0]
EFF = json.load(open(os.path.join(BASE, "effect_size.json"), encoding="utf-8"))
CI = EFF["semantic"]["ci95"]

D = 1.0 - M
np.fill_diagonal(D, 0.0)
D = (D + D.T) / 2
Z = linkage(squareform(D, checks=False), method="average")
order = dendrogram(Z, no_plot=True)["leaves"]

diag = np.diag(M)
bar_order = np.argsort(diag)[::-1]

groups = [[] for _ in range(N_GROUPS)]
for v, g in VERB2GROUP.items():
    groups[g].append(v)
prof = json.load(open(os.path.join(BASE, "verb_profile.json"), encoding="utf-8"))
NOUNS = {int(k): set(v["nouns"]) for k, v in prof.items()}


def jac(a, b):
    sa, sb = NOUNS.get(a, set()), NOUNS.get(b, set())
    if not sa or not sb:
        return None
    return len(sa & sb) / len(sa | sb)


within, between = [], []
for gi, gj in itertools.combinations_with_replacement(range(N_GROUPS), 2):
    for a, b in itertools.product(groups[gi], groups[gj]):
        if a == b:
            continue
        x = jac(a, b)
        if x is None:
            continue
        (within if gi == gj else between).append(x)


def plot(lang):
    fam = "SimHei" if lang == "zh" else "DejaVu Serif"
    plt.rcParams["font.family"] = fam
    plt.rcParams["axes.unicode_minus"] = False
    names = [EN[g] if lang == "en" else g for g in GROUP_NAMES]
    fs = 5.2 if lang == "en" else 6.0

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), dpi=300,
                             gridspec_kw={"width_ratios": [1.15, 0.85, 0.75]})
    ax1, ax2, ax3 = axes

    Mo = M[np.ix_(order, order)]
    im = ax1.imshow(Mo, cmap="Blues",
                    norm=PowerNorm(gamma=0.5, vmin=0, vmax=Mo.max()))
    ax1.set_xticks(range(n))
    ax1.set_yticks(range(n))
    ax1.set_xticklabels([names[i] for i in order], rotation=90, fontsize=fs,
                        fontfamily=fam)
    ax1.set_yticklabels([names[i] for i in order], fontsize=fs,
                        fontfamily=fam)
    for k in range(n):
        ax1.add_patch(plt.Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False,
                                    edgecolor="#9a3b3b", lw=0.7))
    ax1.set_title("(a) group-by-group similarity" if lang == "en"
                  else "(a) 组间语义相似度", fontsize=8)
    cb = fig.colorbar(im, ax=ax1, fraction=0.05, pad=0.02)
    cb.ax.tick_params(labelsize=5.5)

    vals = diag[bar_order]
    nm = [names[i] for i in bar_order]
    y = np.arange(n)
    ax2.barh(y, vals, color="#2f6fa8", height=0.72)
    ax2.set_yticks(y)
    ax2.set_yticklabels(nm, fontsize=fs, fontfamily=fam)
    ax2.invert_yaxis()
    ax2.axvline(diag.mean(), color="#9a3b3b", lw=0.8, ls="--")
    ax2.set_xlabel("within-group mean" if lang == "en"
                   else "组内宾语重叠均值", fontsize=6.6)
    ax2.tick_params(axis="x", labelsize=5.6)
    ax2.set_title("(b) per-group cohesion" if lang == "en"
                  else "(b) 各组组内相似度", fontsize=8)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)

    wm, bm = np.mean(within), np.mean(between)
    xs = [1, 2]
    vals = [bm, wm]
    ax3.bar(xs, vals, color=["#dfe3e8", "#2f6fa8"], width=0.62,
            edgecolor=["#9aa3ad", "#2f6fa8"], linewidth=0.6)
    ax3.set_xticks(xs)
    ax3.set_xticklabels(
        ["between\n(6,615 pairs)", "within\n(406 pairs)"] if lang == "en"
        else ["组间\n(6,615 对)", "组内\n(406 对)"],
        fontsize=7.0, fontfamily=fam)
    ax3.set_ylabel("mean object Jaccard" if lang == "en" else "平均宾语 Jaccard",
                   fontsize=6.6, fontfamily=fam)
    ax3.set_title("(c) within vs between (mean)" if lang == "en"
                  else "(c) 组内 vs 组间（均值）", fontsize=8)
    ax3.set_ylim(0, max(vals) * 1.55)
    for x, v in zip(xs, vals):
        ax3.text(x, v + max(vals) * 0.04, "%.4f" % v, ha="center", va="bottom",
                 fontsize=6.2, fontfamily=fam)
    ax3.text(0.03, 0.97,
             "Δ=+%.4f\n95%% CI [%.4f, %.4f]\n%.1f×"
             % (wm - bm, CI[0], CI[1], wm / bm),
             transform=ax3.transAxes, fontsize=5.8, va="top", fontfamily=fam)
    ax3.tick_params(axis="y", labelsize=5.6)
    for s in ("top", "right"):
        ax3.spines[s].set_visible(False)

    fig.tight_layout()
    p = os.path.join(OUT, "fig4_semantic_%s.png" % lang)
    fig.savefig(p, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print("saved", p)


plot("zh")
plot("en")
print("within %.4f  between %.4f  ratio %.2f"
      % (np.mean(within), np.mean(between),
         np.mean(within) / np.mean(between)))
