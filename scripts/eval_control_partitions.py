# -*- coding: utf-8 -*-
"""比较 Token 对照分区与参考分区（默认 P1 语义划分）。

输入：paper/control_partitions/*.normalized.json，格式 {verb_id: group_id}
用法：
  python paper/eval_control_partitions.py
  python paper/eval_control_partitions.py --ref paper/control_partitions/p1_1.normalized.json
  python paper/eval_control_partitions.py --matrix
"""
import argparse
import glob
import itertools
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "..", "cloud_pack"))
from verb_groups_p1 import VERB2GROUP as P1  # noqa: E402

from sklearn.metrics import adjusted_rand_score  # noqa: E402

PROF = json.load(open(os.path.join(BASE, "verb_profile.json"), encoding="utf-8"))
NOUNS = {int(k): set(v["nouns"]) for k, v in PROF.items()}


def load(path):
    raw = json.load(open(path, encoding="utf-8"))
    return {int(k): int(v) for k, v in raw.items()}


def groups_from_map(m):
    gs = {}
    for v, g in m.items():
        gs.setdefault(g, []).append(v)
    return gs


def cohesion(m):
    gs = groups_from_map(m)
    vals = []
    for ids in gs.values():
        for a, b in itertools.combinations(ids, 2):
            sa, sb = NOUNS.get(a, set()), NOUNS.get(b, set())
            if sa and sb:
                vals.append(len(sa & sb) / len(sa | sb))
    return float(np.mean(vals)) if vals else float("nan")


def vec(m):
    return [m[i] for i in range(125)]


def family(name):
    return name.rsplit("_", 1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=None,
                    help="参考分区 normalized JSON；默认用 cloud_pack/verb_groups_p1.py")
    ap.add_argument("--matrix", action="store_true", help="打印家族间平均 ARI 矩阵")
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(BASE, "control_partitions",
                                          "*.normalized.json")))
    if not paths:
        print("no *.normalized.json under paper/control_partitions/")
        return

    ref = load(args.ref) if args.ref else {int(k): int(v) for k, v in P1.items()}
    ref_name = os.path.basename(args.ref) if args.ref else "P1 (verb_groups_p1.py)"
    print("reference:", ref_name)

    maps = {}
    print("%-32s %3s %6s %8s %8s" % ("file", "G", "ARI", "cohesion", "max/min"))
    for path in paths:
        m = load(path)
        if sorted(m) != list(range(125)):
            print("skip invalid:", path)
            continue
        name = os.path.basename(path).replace(".normalized.json", "")
        maps[name] = m
        gs = groups_from_map(m)
        sizes = [len(v) for v in gs.values()]
        print("%-32s %3d %6.3f %8.4f %5d/%-3d" % (
            os.path.basename(path), len(gs),
            adjusted_rand_score(vec(ref), vec(m)),
            cohesion(m), max(sizes), min(sizes)))

    if args.matrix and maps:
        fams = sorted({family(n) for n in maps})
        print("\nfamily mean pairwise ARI:")
        print("%-8s" % "" + "".join("%10s" % f for f in fams))
        for a in fams:
            row = []
            for b in fams:
                vals = [adjusted_rand_score(vec(maps[x]), vec(maps[y]))
                        for x in maps if family(x) == a
                        for y in maps if family(y) == b
                        if x != y or a != b]
                row.append(float(np.mean(vals)))
            print("%-8s" % a + "".join("%10.3f" % x for x in row))


if __name__ == "__main__":
    main()
