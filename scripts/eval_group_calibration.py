# -*- coding: utf-8 -*-
"""评审 #14：组证据的温度缩放、ECE、NLL、Brier。

输入：paper/group_head_stats.npz（需含 alpha，N×19；由 export_group_head_pred.py 导出）
输出：paper/group_calibration_report.json
      paper/figures/fig_group_calibration.png

温度缩放作用在组概率的对数上：
    p = alpha / sum(alpha)
    p_T = softmax(log(p) / T)
T>1 变平，T<1 变尖。T 用 5 折交叉拟合：每折在训练部分拟合、在留出部分评估，
报告 OOF 的 ECE/NLL/Brier，避免“在评估集上拟合温度”的乐观偏差。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

BASE = os.path.dirname(os.path.abspath(__file__))
N_BINS = 15


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def probs_from_alpha(alpha, T=1.0):
    p = alpha / alpha.sum(axis=1, keepdims=True)
    if T == 1.0:
        return p
    return softmax(np.log(p + 1e-12) / T)


def nll(p, y):
    return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())


def brier(p, y):
    oh = np.zeros_like(p)
    oh[np.arange(len(y)), y] = 1.0
    return float(((p - oh) ** 2).sum(axis=1).mean())


def ece(p, y, n_bins=N_BINS):
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    hit = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    val = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            val += (m.mean()) * abs(hit[m].mean() - conf[m].mean())
    return float(val)


def fit_temperature(alpha, y):
    def obj(T):
        return nll(probs_from_alpha(alpha, T), y)
    r = minimize_scalar(obj, bounds=(0.05, 20.0), method="bounded")
    return float(r.x), float(r.fun)


def metrics(alpha, y, T=1.0):
    p = probs_from_alpha(alpha, T)
    return {"T": float(T), "ece": ece(p, y) * 100,
            "nll": nll(p, y), "brier": brier(p, y),
            "top1": float((p.argmax(1) == y).mean() * 100)}


def main():
    path = os.path.join(BASE, "group_head_stats.npz")
    d = np.load(path)
    if "alpha" not in d.files:
        raise SystemExit("alpha missing: rerun export_group_head_pred.py")
    alpha = d["alpha"].astype(np.float64)
    y = d["group_true"].astype(np.int64)
    n = len(y)
    print("n=%d, alpha=%s" % (n, alpha.shape))

    base = metrics(alpha, y, 1.0)
    T_all, _ = fit_temperature(alpha, y)
    insample = metrics(alpha, y, T_all)

    # 5 折交叉拟合，按类别分层
    rng = np.random.default_rng(0)
    folds = np.empty(n, dtype=np.int64)
    for g in np.unique(y):
        idx = np.where(y == g)[0]
        rng.shuffle(idx)
        folds[idx] = np.arange(len(idx)) % 5
    p_oof = np.zeros_like(alpha)
    Ts = []
    for k in range(5):
        tr, te = folds != k, folds == k
        Tk, _ = fit_temperature(alpha[tr], y[tr])
        Ts.append(Tk)
        p_oof[te] = probs_from_alpha(alpha[te], Tk)
    oof = {"T_mean": float(np.mean(Ts)), "T_folds": Ts,
           "ece": ece(p_oof, y) * 100, "nll": nll(p_oof, y),
           "brier": brier(p_oof, y),
           "top1": float((p_oof.argmax(1) == y).mean() * 100)}

    print("base    ECE %.2f  NLL %.4f  Brier %.4f  top1 %.2f"
          % (base["ece"], base["nll"], base["brier"], base["top1"]))
    print("in-sample T=%.3f  ECE %.2f  NLL %.4f  Brier %.4f"
          % (T_all, insample["ece"], insample["nll"], insample["brier"]))
    print("OOF T=%.3f  ECE %.2f  NLL %.4f  Brier %.4f  top1 %.2f"
          % (oof["T_mean"], oof["ece"], oof["nll"], oof["brier"], oof["top1"]))

    report = {"n": n, "base": base, "in_sample": insample, "oof": oof}
    out = os.path.join(BASE, "group_calibration_report.json")
    json.dump(report, open(out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("saved:", out)

    # 可靠性图（OOF，前后）
    plt.rcParams.update({"font.family": "SimHei",
                         "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.6), dpi=300)
    for ax, p, title in [
            (axes[0], probs_from_alpha(alpha, 1.0), "(a) 缩放前"),
            (axes[1], p_oof, "(b) 温度缩放后（OOF）")]:
        conf, pred = p.max(1), p.argmax(1)
        hit = (pred == y).astype(float)
        edges = np.linspace(0, 1, N_BINS + 1)
        idx = np.clip(np.digitize(conf, edges[1:-1]), 0, N_BINS - 1)
        xs, ys = [], []
        for b in range(N_BINS):
            m = idx == b
            if m.sum() >= 10:
                xs.append(conf[m].mean())
                ys.append(hit[m].mean())
        ax.plot([0, 1], [0, 1], "--", color="#888888", lw=0.8)
        ax.plot(xs, ys, "-o", ms=2.6, lw=1.1, color="#2f6fa8")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("置信度", fontsize=7)
        ax.set_ylabel("命中率", fontsize=7)
        ax.set_title(title, fontsize=8)
        ax.tick_params(labelsize=6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    figp = os.path.join(BASE, "figures", "fig_group_calibration.png")
    os.makedirs(os.path.dirname(figp), exist_ok=True)
    fig.savefig(figp, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print("saved:", figp)


if __name__ == "__main__":
    main()
