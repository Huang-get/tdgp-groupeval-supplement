# -*- coding: utf-8 -*-
"""Audit the EK55 and EK100 partitions against the TDGP constraints.

This is a CPU-only, read-only check. It does not train anything and does
not modify the frozen group tables.

Run:
    python paper/audit_groups_tdgp.py

Outputs:
    paper/group_audit_ek55_ek100.md
    paper/group_audit_ek55_ek100.json
"""
import collections
import csv
import importlib.util
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
ANN55 = os.path.join(ROOT, "exp_code", "scalable-anticipation",
                     "annotations", "ek55_ori")
ANN100 = os.path.join(ROOT, "exp_code", "scalable-anticipation",
                      "annotations", "ek100_ori")
MOD55 = os.path.join(ROOT, "exp_code", "scalable-anticipation",
                     "scalant", "utils", "verb_groups.py")
MOD100 = os.path.join(ROOT, "exp_code", "scalable-anticipation",
                      "scalant", "utils", "verb_groups_ek100.py")
OUT_MD = os.path.join(BASE, "group_audit_ek55_ek100.md")
OUT_JSON = os.path.join(BASE, "group_audit_ek55_ek100.json")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_names(csv_path):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    if rows and "id" in rows[0] and "key" in rows[0]:
        return {int(r["id"]): r["key"] for r in rows}
    # EK55 CSV has only class_key, in id order. Its values are numeric ids,
    # not verb names; use paper/verb_profile.json for readable names.
    vals = [r["class_key"] for r in rows]
    if vals and all(v.strip().isdigit() for v in vals):
        prof = json.load(open(os.path.join(BASE, "verb_profile.json"),
                              encoding="utf-8"))
        return {int(k): v["name"] for k, v in prof.items()}
    return {i: v for i, v in enumerate(vals)}


def profile_from_actions(path, n_verbs):
    """N(v): nouns that co-occur with verb v in the action-composition table."""
    out = collections.defaultdict(set)
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    for r in rows:
        out[int(r["verb"])].add(int(r["noun"]))
    return {v: out.get(v, set()) for v in range(n_verbs)}


def partition_pairs(groups):
    within, between = [], []
    for gi, g in enumerate(groups):
        for a, b in itertools.combinations(g, 2):
            within.append((a, b))
    for gi, gj in itertools.combinations(range(len(groups)), 2):
        for a in groups[gi]:
            for b in groups[gj]:
                between.append((a, b))
    return within, between


def mean_jaccard(pairs, nsets):
    """Mean Jaccard over pairs where both verbs have at least one noun."""
    vals = []
    for a, b in pairs:
        sa, sb = nsets.get(a, set()), nsets.get(b, set())
        if not sa or not sb:
            continue
        vals.append(len(sa & sb) / len(sa | sb))
    return (float(np.mean(vals)) if vals else 0.0), len(vals)


def pair_baseline(nsets):
    """Exact mean Jaccard over all unordered pairs of valid verbs."""
    valid = [v for v in sorted(nsets) if nsets[v]]
    vals = [len(nsets[a] & nsets[b]) / len(nsets[a] | nsets[b])
            for a, b in itertools.combinations(valid, 2)]
    return float(np.mean(vals)), float(np.std(vals)), len(vals)


def ari_labels(a, b):
    """Adjusted Rand index for two dicts verb -> group id."""
    keys = sorted(set(a) & set(b))
    n = len(keys)
    cont = collections.Counter((a[k], b[k]) for k in keys)
    row = collections.Counter(a[k] for k in keys)
    col = collections.Counter(b[k] for k in keys)

    def comb(x):
        return x * (x - 1) / 2.0

    sij = sum(comb(v) for v in cont.values())
    si = sum(comb(v) for v in row.values())
    sj = sum(comb(v) for v in col.values())
    tot = comb(n)
    exp = si * sj / tot if tot else 0.0
    mx = 0.5 * (si + sj)
    return (sij - exp) / (mx - exp) if mx != exp else 1.0


def is_catchall(name):
    return any(k in name for k in ("其他", "杂项", "泛动词", "misc", "other"))


def alt_summary(module, nsets, counts, base_labels, n_verbs):
    groups = module.build_groups()
    flat = [v for g in groups for v in g]
    within, nw = mean_jaccard(partition_pairs(groups)[0], nsets)
    between, nb = mean_jaccard(partition_pairs(groups)[1], nsets)
    sizes = [len(g) for g in groups]
    other = sum(len(g) for g, gn in zip(groups, module.GROUP_NAMES)
                if is_catchall(gn))
    gc = [int(sum(counts.get(v, 0) for v in g)) for g in groups]
    return {
        "n_groups": len(groups),
        "coverage_ok": bool(sorted(flat) == list(range(n_verbs))),
        "sizes": sizes,
        "size_min": int(min(sizes)),
        "size_median": float(np.median(sizes)),
        "size_max": int(max(sizes)),
        "other_ratio": other / n_verbs,
        "within_jaccard": within,
        "between_jaccard": between,
        "n_within_pairs": nw,
        "n_between_pairs": nb,
        "ari_vs_main": ari_labels(base_labels, module.VERB2GROUP),
        "group_samples_min": int(min(gc)),
        "group_samples_max": int(max(gc)),
    }


def audit(name, module, ann_dir, train_file, val_file, class_csv, actions_csv,
          alt_path=None):
    groups = module.build_groups()
    v2g = module.VERB2GROUP
    names = load_names(class_csv)
    df = pd.read_pickle(os.path.join(ann_dir, train_file))
    counts = df["verb_class"].astype(int).value_counts().to_dict()
    val_df = pd.read_pickle(os.path.join(ann_dir, val_file))
    val_counts = val_df["verb_class"].astype(int).value_counts().to_dict()

    n_verbs = len(v2g)
    nsets = profile_from_actions(actions_csv, n_verbs)
    flat = [v for g in groups for v in g]
    sizes = [len(g) for g in groups]
    med = float(np.median(sizes))
    other = sum(len(g) for g, gn in zip(groups, module.GROUP_NAMES)
                if is_catchall(gn))
    within_pairs, between_pairs = partition_pairs(groups)
    within, nw = mean_jaccard(within_pairs, nsets)
    between, nb = mean_jaccard(between_pairs, nsets)
    rand_mean, rand_std, rand_pairs = pair_baseline(nsets)

    group_rows = []
    for gi, g in enumerate(groups):
        gc = int(sum(counts.get(v, 0) for v in g))
        top = sorted(g, key=lambda v: (-counts.get(v, 0), names.get(v, "")))[:3]
        group_rows.append({
            "group": module.GROUP_NAMES[gi],
            "n_verbs": len(g),
            "train_samples": gc,
            "share": gc / max(1, len(df)),
            "top_verbs": ["%s(%d)" % (names.get(v, str(v)), counts.get(v, 0))
                          for v in top],
        })
    group_counts = [r["train_samples"] for r in group_rows]
    nonempty = [c for c in group_counts if c > 0]
    val_gc = [int(sum(val_counts.get(v, 0) for v in g)) for g in groups]
    nonempty_val = [c for c in val_gc if c > 0]

    alt = None
    if alt_path and os.path.exists(alt_path):
        alt_mod = load_module(alt_path, "alt_" + os.path.basename(alt_path))
        alt = alt_summary(alt_mod, nsets, counts, v2g, n_verbs)

    return {
        "dataset": name,
        "n_verbs": n_verbs,
        "n_groups": len(groups),
        "n_train": int(len(df)),
        "sizes": sizes,
        "size_min": int(min(sizes)),
        "size_median": med,
        "size_max": int(max(sizes)),
        "max_le_3median": bool(max(sizes) <= 3 * med),
        "group_count_ok": bool(12 <= len(groups) <= 20),
        "coverage_ok": bool(sorted(flat) == list(range(n_verbs))),
        "other_ratio": other / n_verbs,
        "n_valid_verbs": sum(1 for v in nsets if nsets[v]),
        "within_jaccard": within,
        "between_jaccard": between,
        "within_minus_between": within - between,
        "random_within": rand_mean,
        "random_std": rand_std,
        "random_pairs": rand_pairs,
        "within_minus_random": within - rand_mean,
        "n_within_pairs": nw,
        "n_between_pairs": nb,
        "group_samples_min": int(min(nonempty)) if nonempty else 0,
        "group_samples_max": int(max(nonempty)) if nonempty else 0,
        "group_samples_ratio": (max(nonempty) / min(nonempty)) if nonempty else 0.0,
        "n_val": int(len(val_df)),
        "val_group_samples_min": int(min(nonempty_val)) if nonempty_val else 0,
        "val_group_samples_max": int(max(nonempty_val)) if nonempty_val else 0,
        "val_group_samples_ratio": (
            max(nonempty_val) / min(nonempty_val)) if nonempty_val else 0.0,
        "groups": group_rows,
        "alt": alt,
    }


def fmt_pct(x):
    return "%.2f%%" % (100.0 * x)


def write_md(a55, a100):
    lines = [
        "# TDGP 分组审计：EK55 vs EK100",
        "",
        "本报告由 `paper/audit_groups_tdgp.py` 只读生成，不训练、不改组表。",
        "聚度用动作组合表的宾语集合 Jaccard：`J(u,v)=|N(u)∩N(v)|/|N(u)∪N(v)|`，",
        "`N(v)` 为该动词在 actions.csv 中搭配的名词集合；任一动词无宾语对时跳过，",
        "与 `paper/effect_size.py` 口径一致。基线为全体有效动词对的精确均值（非抽样）。",
        "",
        "## 1. 硬约束 C1–C5",
        "",
        "| 检查 | 规则 | EK55 | EK100 |",
        "|---|---|---|---|",
        "| 组数 | 12–20 | %d（%s） | %d（%s） |" % (
            a55["n_groups"], "过" if a55["group_count_ok"] else "不过",
            a100["n_groups"], "过" if a100["group_count_ok"] else "不过"),
        "| 唯一归属/全覆盖 | 每个动词恰好一次 | %s | %s |" % (
            "过" if a55["coverage_ok"] else "不过",
            "过" if a100["coverage_ok"] else "不过"),
        "| 组规模 | 最小 2，最大 ≤3×中位数 | %d–%d，中位 %.1f（%s） | %d–%d，中位 %.1f（%s） |" % (
            a55["size_min"], a55["size_max"], a55["size_median"],
            "过" if a55["size_min"] >= 2 and a55["max_le_3median"] else "不过",
            a100["size_min"], a100["size_max"], a100["size_median"],
            "过" if a100["size_min"] >= 2 and a100["max_le_3median"] else "不过"),
        "| 收容组 | 显式且 ≤10%% | %s | %s |" % (
            fmt_pct(a55["other_ratio"]), fmt_pct(a100["other_ratio"])),
        "",
        "## 2. 语义聚度与分离度",
        "",
        "| 指标 | EK55 | EK100 |",
        "|---|---:|---:|",
        "| 组内平均 Jaccard | %.4f | %.4f |" % (
            a55["within_jaccard"], a100["within_jaccard"]),
        "| 组间平均 Jaccard | %.4f | %.4f |" % (
            a55["between_jaccard"], a100["between_jaccard"]),
        "| 组内−组间 | %.4f | %.4f |" % (
            a55["within_minus_between"], a100["within_minus_between"]),
        "| 全体有效动词对均值 | %.4f ± %.4f | %.4f ± %.4f |" % (
            a55["random_within"], a55["random_std"],
            a100["random_within"], a100["random_std"]),
        "| 组内−全体有效对 | %.4f | %.4f |" % (
            a55["within_minus_random"], a100["within_minus_random"]),
        "| 有效动词（有宾语对） | %d | %d |" % (
            a55["n_valid_verbs"], a100["n_valid_verbs"]),
        "| 组内/组间对数 | %d / %d | %d / %d |" % (
            a55["n_within_pairs"], a55["n_between_pairs"],
            a100["n_within_pairs"], a100["n_between_pairs"]),
        "",
        "注意：Jaccard 零膨胀明显，绝对差值小；该表用于合规审计，",
        "不能单独当作“语义结构很强”的证据，最终仍以下游组 top-1/Gain 为准。",
        "EK55 论文表 4 的随机配对基线 0.0369 来自 200 对抽样；本表用 7,021 对",
        "精确均值为 0.0329，差 0.0040。两者都不改变“组内高于随机”的方向，",
        "但引用“聚度提升”绝对值时应以精确值为准。",
        "",
        "## 3. 组频率（训练/验证集）",
        "",
        "| 指标 | EK55 | EK100 |",
        "|---|---:|---:|",
        "| 训练样本 | %d | %d |" % (a55["n_train"], a100["n_train"]),
        "| 验证样本 | %d | %d |" % (a55["n_val"], a100["n_val"]),
        "| 训练集最小组样本数 | %d | %d |" % (
            a55["group_samples_min"], a100["group_samples_min"]),
        "| 训练集最大组样本数 | %d | %d |" % (
            a55["group_samples_max"], a100["group_samples_max"]),
        "| 训练集最大/最小 | %.1f× | %.1f× |" % (
            a55["group_samples_ratio"], a100["group_samples_ratio"]),
        "| 验证集最小组样本数 | %d | %d |" % (
            a55["val_group_samples_min"], a100["val_group_samples_min"]),
        "| 验证集最大组样本数 | %d | %d |" % (
            a55["val_group_samples_max"], a100["val_group_samples_max"]),
        "| 验证集最大/最小 | %.1f× | %.1f× |" % (
            a55["val_group_samples_ratio"], a100["val_group_samples_ratio"]),
        "",
        "注：训练/验证样本为原始标注行数；论文中的 21,636/4,683 是过滤后",
        "子集，审计用原始行以覆盖全部分组，故数值略大。",
        "",
        "验证集最小组：EK55 只有 4 个样本，EK100 为 17 个。FAEF 的 2 折",
        "out-of-fold 频率门控在 EK55 稀组上每折仅约 2 个样本，逐组 α 只能",
        "当描述性结果，不能当稳定估计；EK100 的稀组样本更多，但仍应报告",
        "逐组 α 并检查是否收缩到全局值。",
        "",
        "## 4. 逐组统计",
        "",
    ]
    for a in (a55, a100):
        lines += [
            "### %s（%d 组，%d 动词）" % (a["dataset"], a["n_groups"], a["n_verbs"]),
            "",
            "| 组 | 动词数 | 训练样本 | 占比 | 最高频动词 |",
            "|---|---:|---:|---:|---|",
        ]
        for r in a["groups"]:
            lines.append("| %s | %d | %d | %s | %s |" % (
                r["group"], r["n_verbs"], r["train_samples"],
                fmt_pct(r["share"]), ", ".join(r["top_verbs"])))
        lines.append("")
    lines += [
        "## 5. 主划分与提示词替代（P1）",
        "",
        "| 数据集 | 划分 | 组数 | 规模 | 收容组 | 组内 | 组间 | 与主划分 ARI | 最小组样本 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for a in (a55, a100):
        lines.append("| %s | 主划分（TDGP） | %d | %d–%d | %s | %.4f | %.4f | — | %d |" % (
            a["dataset"], a["n_groups"], a["size_min"], a["size_max"],
            fmt_pct(a["other_ratio"]), a["within_jaccard"],
            a["between_jaccard"], a["group_samples_min"]))
        alt = a["alt"]
        if alt:
            lines.append("| %s | P1 替代 | %d | %d–%d | %s | %.4f | %.4f | %.3f | %d |" % (
                a["dataset"], alt["n_groups"], alt["size_min"], alt["size_max"],
                fmt_pct(alt["other_ratio"]), alt["within_jaccard"],
                alt["between_jaccard"], alt["ari_vs_main"],
                alt["group_samples_min"]))
    lines += [
        "",
        "P1 只作替代/交叉检查，不作为主划分。EK100 的 P1 组内 Jaccard 与 TDGP",
        "基本持平（0.1088 vs 0.1095），但 P1 组数为 19、与主划分 ARI 仅 0.516，",
        "两套划分并不等价；下游结果尚未产生，不能据此判定优劣，",
        "EK100 主实验仍用 TDGP 18 组。",
        "",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    m55 = load_module(MOD55, "verb_groups_ek55")
    m100 = load_module(MOD100, "verb_groups_ek100")
    a55 = audit("EK55", m55, ANN55, "EPIC_train.pkl", "EPIC_validation.pkl",
                os.path.join(ANN55, "EPIC_verb_classes.csv"),
                os.path.join(ROOT, "exp_code", "scalable-anticipation",
                             "annotations", "ek55_rulstm", "actions.csv"),
                alt_path=os.path.join(ROOT, "cloud_pack", "verb_groups_p1.py"))
    a100 = audit("EK100", m100, ANN100, "EPIC_100_train.pkl",
                 "EPIC_100_validation.pkl",
                 os.path.join(ANN100, "EPIC_100_verb_classes.csv"),
                 os.path.join(ROOT, "exp_code", "scalable-anticipation",
                              "annotations", "ek100_rulstm", "actions.csv"),
                 alt_path=os.path.join(BASE, "ek100_p1_module.py"))
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"EK55": a55, "EK100": a100}, f, ensure_ascii=False, indent=2)
    write_md(a55, a100)

    for a in (a55, a100):
        print("%s: %d groups, sizes %d-%d median %.1f, other %s" % (
            a["dataset"], a["n_groups"], a["size_min"], a["size_max"],
            a["size_median"], fmt_pct(a["other_ratio"])))
        print("  within %.4f between %.4f random %.4f (delta %.4f)" % (
            a["within_jaccard"], a["between_jaccard"],
            a["random_within"], a["within_minus_random"]))
        print("  train group samples min %d max %d ratio %.1fx" % (
            a["group_samples_min"], a["group_samples_max"],
            a["group_samples_ratio"]))
        print("  val   group samples min %d max %d ratio %.1fx" % (
            a["val_group_samples_min"], a["val_group_samples_max"],
            a["val_group_samples_ratio"]))
        if a["alt"]:
            print("  P1 alt: %d groups, within %.4f, ARI vs main %.3f" % (
                a["alt"]["n_groups"], a["alt"]["within_jaccard"],
                a["alt"]["ari_vs_main"]))
    print("wrote:", OUT_MD)
    print("wrote:", OUT_JSON)


if __name__ == "__main__":
    main()
