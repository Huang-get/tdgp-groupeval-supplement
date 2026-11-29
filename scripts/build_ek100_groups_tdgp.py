# -*- coding: utf-8 -*-
"""Build the TDGP-compliant EK100 18-group partition (manual curation).

Run:
    python paper/build_ek100_groups_tdgp.py

Outputs:
    exp_code/scalable-anticipation/scalant/utils/verb_groups_ek100.py
    cloud_pack/verb_groups_ek100.py
    paper/ek100_groups.md
"""
import csv
import os

BASE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(BASE, "..", "exp_code", "scalable-anticipation",
                   "annotations", "ek100_ori", "EPIC_100_verb_classes.csv")
MODULE = os.path.join(BASE, "..", "exp_code", "scalable-anticipation",
                      "scalant", "utils", "verb_groups_ek100.py")
CLOUD = os.path.join(BASE, "..", "cloud_pack", "verb_groups_ek100.py")
MD = os.path.join(BASE, "ek100_groups.md")

GROUP_NAMES = [
    "取放转移", "搬运移动", "开合开关", "清洗清洁", "切割分离", "混合塑形",
    "倾倒分配", "放置投掷", "调整控制", "检查感知", "包裹覆盖", "拆封剥离",
    "抓持固定", "烹饪备餐", "整理展开", "摩擦旋转", "饮食", "其他",
]

GROUPS = [
    [0, 1, 12, 33, 59, 63, 79],              # 取放转移
    [11, 89, 31, 61, 73, 50],                # 搬运移动
    [3, 4, 6, 8, 86, 91, 88],                # 开合开关
    [2, 14, 25, 29, 55, 56, 57, 62],         # 清洗清洁
    [7, 19, 30, 37, 43, 49, 52, 81],         # 切割分离
    [10, 22, 28, 47, 51, 74, 87, 95],        # 混合塑形
    [9, 20, 26, 27, 42, 44, 46, 90],         # 倾倒分配
    [5, 13, 16, 41, 82],                     # 放置投掷
    [17, 21, 32, 23, 53, 65, 70, 94, 18],    # 调整控制
    [24, 38, 48, 54, 69, 75],                # 检查感知
    [36, 66],                                # 包裹覆盖
    [71, 83, 84, 96],                        # 拆封剥离
    [34, 64, 68, 76],                        # 抓持固定
    [45, 92, 93],                            # 烹饪备餐
    [39, 40],                                # 整理展开
    [15, 58, 77, 78],                        # 摩擦旋转
    [35, 60],                                # 饮食
    [67, 80, 72, 85],                        # 其他
]

RATIONALE = {
    "取放转移": "拿起、放下、移除、递送；以手—物接触后的整体转移为主",
    "搬运移动": "整体位移/拉动/滑动/下放/拉伸，改变物体位置",
    "开合开关": "打开/关闭/上电/锁定，改变容器或设备状态",
    "清洗清洁": "水洗、擦拭、刷洗、浸泡、刮除，去除污渍",
    "切割分离": "切、撕、压碎、分割、刺、剥、过滤，使物体分离",
    "混合塑形": "搅拌、折叠、揉、压平、弯曲、塑形，改变形状/混合",
    "倾倒分配": "倒、装、填、撒、喷、加、调味，转移或分配物质",
    "放置投掷": "插入、投掷、舀取、悬挂、上菜，放到目标位置",
    "调整控制": "调节、按压、旋转、设置、标记、挤压，控制设备/物体",
    "检查感知": "看、找、摸、闻、测量，获取物体状态",
    "包裹覆盖": "包裹、涂层，覆盖表面",
    "拆封剥离": "拧开、揭开、拆包、解冻，解除封装",
    "抓持固定": "握住、固定、穿戴、使用，保持/使用物体",
    "烹饪备餐": "烹饪、准备、烘烤，完成食物制作",
    "整理展开": "展开、分类整理，改变排列状态",
    "摩擦旋转": "摇、磨、擦、拧，摩擦/旋转类操作",
    "饮食": "吃、喝，摄入食物/液体",
    "其他": "状态转换、完成、等待、选择；显式收容组（<10%）",
}


def main():
    rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
    names = {int(r["id"]): r["key"] for r in rows}
    assert len(names) == 97, len(names)

    flat = [i for g in GROUPS for i in g]
    assert sorted(flat) == list(range(97)), "coverage/duplication error"
    assert len(GROUPS) == 18
    sizes = [len(g) for g in GROUPS]
    assert min(sizes) >= 2
    assert max(sizes) <= 3 * sorted(sizes)[len(sizes) // 2]
    assert sum(sizes) == 97

    v2g = {}
    for gi, ids in enumerate(GROUPS):
        for vid in ids:
            v2g[vid] = gi

    lines = [
        "# -*- coding: utf-8 -*-",
        '"""EPIC-KITCHENS-100 TDGP-compliant manual partition (18 groups).',
        "",
        "Source: task-driven grouping protocol (paper/grouping_protocol.md).",
        "Built by paper/build_ek100_groups_tdgp.py; do not edit by hand.",
        '"""',
        "",
        "N_GROUPS = 18",
        "GROUP_NAMES = %r" % GROUP_NAMES,
        "VERB2GROUP = {",
    ]
    for vid in range(97):
        lines.append("    %d: %d," % (vid, v2g[vid]))
    lines += [
        "}",
        "",
        "def build_groups():",
        "    groups = [[] for _ in range(N_GROUPS)]",
        "    for v, g in VERB2GROUP.items():",
        "        groups[g].append(v)",
        "    return groups",
        "",
    ]
    text = "\n".join(lines)
    for path in (MODULE, CLOUD):
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    md = [
        "# EK100 18-group partition (TDGP manual)",
        "",
        "Source: `paper/grouping_protocol.md` (task-driven grouping protocol).",
        "Built by `paper/build_ek100_groups_tdgp.py`; no LLM output is used",
        "as the final partition. P1 prompt output is kept only as an alternative.",
        "",
        "| group | verbs | n verbs | rationale |",
        "|---|---|---:|---|",
    ]
    for gi, ids in enumerate(GROUPS):
        verbs = ", ".join(names[i] for i in ids)
        md.append("| %s | %s | %d | %s |" % (
            GROUP_NAMES[gi], verbs, len(ids), RATIONALE[GROUP_NAMES[gi]]))
    md += ["", "Total: 97 verbs, 18 groups.", ""]
    with open(MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print("groups:", len(GROUPS), "sizes:", sizes, "total:", sum(sizes))
    print("wrote:", MODULE)
    print("wrote:", CLOUD)
    print("wrote:", MD)


if __name__ == "__main__":
    main()
