# -*- coding: utf-8 -*-
"""同模型组头 + 同模型聚合的本地组合评估。

输入由 cloud_pack/export_head_agg.py 导出的 npz：
  verb_prob (n,V), alpha (n,G), group_true (n,)
用法：
  python paper/eval_head_agg_blend.py --npz paper/group_head_agg_uce42.npz
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.special import expit, logsumexp
from scipy.stats import binomtest
from scipy.optimize import minimize

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "..", "cloud_pack"))
from verb_groups import N_GROUPS, VERB2GROUP  # noqa: E402


def load_groups(name):
    """Switch the global group table for hand/P1/P3 checkpoints."""
    global N_GROUPS, VERB2GROUP
    if name == "p1":
        import verb_groups_p1 as G
    elif name == "p3":
        import verb_groups_p3 as G
    elif name == "ek100":
        import verb_groups_ek100 as G
    else:
        import verb_groups as G
    N_GROUPS = G.N_GROUPS
    VERB2GROUP = G.VERB2GROUP


def ece(conf, hit, n_bins=15):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    val = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum():
            val += (m.mean()) * abs(hit[m].mean() - conf[m].mean())
    return float(val)


def aurc(score, err):
    order = np.argsort(score)
    e = np.asarray(err, dtype=np.float64)[order]
    cov = np.linspace(0.0, 1.0, len(e) + 1)[1:]
    risk = np.array([e[:max(1, int(c * len(e)))].mean() for c in cov])
    return float(np.sum((risk[1:] + risk[:-1]) * 0.5 * np.diff(cov)))


def err_at(score, err, cov):
    order = np.argsort(score)
    e = np.asarray(err, dtype=np.float64)[order]
    n = max(1, int(cov * len(e)))
    return float(e[:n].mean())


def metrics(p, y):
    pred = p.argmax(1)
    hit = (pred == y).astype(np.float64)
    conf = p.max(1)
    err = 1.0 - hit
    return {
        "top1": 100.0 * hit.mean(),
        "ece": 100.0 * ece(conf, hit),
        "aurc": 100.0 * aurc(-conf, err),
        "e5": 100.0 * err_at(-conf, err, 0.05),
        "e20": 100.0 * err_at(-conf, err, 0.20),
        "nll": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()),
    }


def head_prob(a, T=1.0):
    z = np.log(np.clip(a, 1e-12, None)) / T
    z -= logsumexp(z, axis=1, keepdims=True)
    return np.exp(z)


def blend(ph, pa, alpha):
    z = (alpha * np.log(np.clip(ph, 1e-12, None))
         + (1.0 - alpha) * np.log(np.clip(pa, 1e-12, None)))
    z -= logsumexp(z, axis=1, keepdims=True)
    return np.exp(z)


def group_matrix():
    M = np.zeros((max(VERB2GROUP) + 1, N_GROUPS), dtype=np.float64)
    for v, g in VERB2GROUP.items():
        M[v, g] = 1.0
    return M


def fit_frequency_gate(ph, pa, y, tr):
    """Fit alpha_g = sigmoid(a + b * log(n_g/N)) by NLL on tr."""
    counts = np.array([(y[tr] == g).sum() for g in range(N_GROUPS)],
                      dtype=np.float64)
    x = np.log(np.clip(counts, 1.0, None) / counts.sum())
    x = (x - x.mean()) / (x.std() + 1e-9)

    def obj(w):
        al = expit(w[0] + w[1] * x)
        p = np.zeros_like(pa)
        for g in range(N_GROUPS):
            m = y == g
            p[m] = blend(ph[m], pa[m], al[g])
        return -np.log(np.clip(p[tr, y[tr]], 1e-12, 1)).mean()

    res = minimize(obj, np.array([0.0, 0.0]), method="Nelder-Mead")
    return res.x, x


def apply_frequency_gate(ph, pa, y, alpha_g, idx):
    """ORACLE routing: alpha_g is selected with the TRUE group label.

    This is NOT deployable: y is the prediction target. Kept only as an
    upper-bound analysis. Use apply_frequency_gate_pred for reported numbers.
    """
    p = np.zeros_like(pa)
    for g in range(N_GROUPS):
        m = idx & (y == g)
        p[m] = blend(ph[m], pa[m], alpha_g[g])
    return p


def apply_frequency_gate_pred(ph, pa, alpha_g, idx):
    """Deployable routing: alpha_g is selected by the PREDICTED group.

    The gate uses argmax of the aggregation distribution, which is available
    at inference time; no true labels are touched.
    """
    pred = pa.argmax(1)
    p = np.zeros_like(pa)
    for g in range(N_GROUPS):
        m = idx & (pred == g)
        p[m] = blend(ph[m], pa[m], alpha_g[g])
    return p


def apply_frequency_gate_soft(ph, pa, alpha_g, idx):
    """Deployable soft mixture: weight each alpha_g by p_agg(g|x)."""
    p = np.zeros_like(pa)
    for g in range(N_GROUPS):
        p += pa[:, [g]] * blend(ph, pa, alpha_g[g])
    p /= np.clip(p.sum(1, keepdims=True), 1e-12, None)
    return p * idx[:, None] + pa * (~idx[:, None])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--groups", choices=["hand", "p1", "p3", "ek100"], default="hand")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    load_groups(args.groups)

    z = np.load(args.npz, allow_pickle=True)
    y = z["group_true"].astype(int)
    pa = z["verb_prob"].astype(np.float64) @ group_matrix()
    pa /= np.clip(pa.sum(1, keepdims=True), 1e-12, None)
    ph = head_prob(z["alpha"].astype(np.float64))

    rows = {}
    rows["head"] = metrics(ph, y)
    rows["agg"] = metrics(pa, y)
    rows["avg"] = metrics(0.5 * ph + 0.5 * pa, y)
    rows["blend0.2"] = metrics(blend(ph, pa, 0.2), y)

    # 2-fold CV: tune alpha/T by NLL on one half, eval the other
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y))
    folds = [idx[:len(y) // 2], idx[len(y) // 2:]]
    cv = np.zeros_like(pa)
    for tr, te in [(folds[0], folds[1]), (folds[1], folds[0])]:
        best = None
        for T in [0.5, 0.75, 1.0, 1.5, 2.0]:
            pht = head_prob(z["alpha"].astype(np.float64), T)
            for al in np.linspace(0.0, 1.0, 21):
                p = blend(pht, pa, al)
                nll = -np.log(np.clip(p[tr, y[tr]], 1e-12, 1)).mean()
                if best is None or nll < best[0]:
                    best = (nll, T, al)
        cv[te] = blend(head_prob(z["alpha"].astype(np.float64), best[1]),
                       pa, best[2])[te]
    rows["cv"] = metrics(cv, y)

    # frequency-adaptive fusion: alpha_g = sigmoid(a + b log(n_g/N))
    # freq_oracle uses true y to route (LEAKY, upper bound only).
    # freq_pred / freq_soft are deployable: they route by p_agg only.
    freq_oracle = np.zeros_like(pa)
    freq_pred = np.zeros_like(pa)
    freq_soft = np.zeros_like(pa)
    gates = []
    for tr, te in [(folds[0], folds[1]), (folds[1], folds[0])]:
        w, x = fit_frequency_gate(ph, pa, y, tr)
        al = expit(w[0] + w[1] * x)
        mask = np.zeros(len(y), dtype=bool)
        mask[te] = True
        freq_oracle[mask] = apply_frequency_gate(
            ph, pa, y, al, mask)[mask]
        freq_pred[mask] = apply_frequency_gate_pred(
            ph, pa, al, mask)[mask]
        freq_soft[mask] = apply_frequency_gate_soft(
            ph, pa, al, mask)[mask]
        gates.append({"a": float(w[0]), "b": float(w[1]),
                      "alpha": [float(v) for v in al]})
    rows["freq_oracle"] = metrics(freq_oracle, y)
    rows["freq_pred"] = metrics(freq_pred, y)
    rows["freq_soft"] = metrics(freq_soft, y)

    print("%-9s %8s %8s %8s %8s %8s %8s" % (
        "method", "top1", "ece", "aurc", "e5", "e20", "nll"))
    for k, m in rows.items():
        print("%-9s %8.2f %8.2f %8.2f %8.2f %8.2f %8.4f" % (
            k, m["top1"], m["ece"], m["aurc"], m["e5"], m["e20"], m["nll"]))

    # McNemar for avg vs agg
    ha = pa.argmax(1) == y
    hb = (0.5 * ph + 0.5 * pa).argmax(1) == y
    b = int(((~ha) & hb).sum())
    c = int((ha & (~hb)).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    print("McNemar avg vs agg: b=%d c=%d p=%.4g" % (b, c, p))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"rows": rows,
                       "mcnemar": {"b": b, "c": c, "p": p},
                       "frequency_gates": gates},
                      f, ensure_ascii=False, indent=2)
        print("saved:", args.out)


if __name__ == "__main__":
    main()
