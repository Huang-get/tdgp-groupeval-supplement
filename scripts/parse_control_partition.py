# -*- coding: utf-8 -*-
"""校验 LLM 生成的 Token 对照分区 JSON。

输入 JSON 格式（组名 -> 动词 id 列表）：
  {"组名1": [0, 1, ...], "组名2": [...]}
用法：
  python paper/parse_control_partition.py paper/control_partitions/random.json
输出：同目录下 <name>.normalized.json，格式 {verb_id: group_id}
"""
import json
import os
import sys


def validate(raw):
    """检查分区合法性，返回 [(组名, [id...]), ...]。"""
    if not isinstance(raw, dict):
        raise ValueError("top-level JSON must be an object")

    groups = []
    for name, ids in raw.items():
        if not isinstance(ids, list) or not ids:
            raise ValueError("group %r is empty or not a list" % name)
        groups.append((name, [int(v) for v in ids]))

    seen = []
    for _, ids in groups:
        seen.extend(ids)
    if len(seen) != 125 or sorted(seen) != list(range(125)):
        dup = sorted({v for v in seen if seen.count(v) > 1})
        missing = sorted(set(range(125)) - set(seen))
        raise ValueError(
            "invalid coverage: n=%d dup=%s missing=%s" % (len(seen), dup, missing))
    if not (12 <= len(groups) <= 20):
        raise ValueError("group count %d not in 12..20" % len(groups))
    return groups


def normalize(raw, out_path):
    """校验并写出 {verb_id: group_id}，返回 (groups, v2g)。"""
    groups = validate(raw)
    v2g = {}
    for gi, (_, ids) in enumerate(groups):
        for v in ids:
            v2g[v] = gi
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(v2g, f, ensure_ascii=False, indent=1)
    return groups, v2g


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python paper/parse_control_partition.py FILE.json")
    src = sys.argv[1]
    raw = json.load(open(src, encoding="utf-8"))

    try:
        groups = validate(raw)
    except ValueError as e:
        raise SystemExit(str(e))

    out = os.path.splitext(src)[0] + ".normalized.json"
    normalize(raw, out)
    print("groups:", len(groups))
    print("sizes:", sorted([len(ids) for _, ids in groups], reverse=True))
    print("saved:", out)


if __name__ == "__main__":
    main()
