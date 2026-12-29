"""只读复算 2026-12-19 初稿数据摘要，不评测模型，不读取外部运行树。"""

import json
import math
from pathlib import Path
from statistics import mean

DOCS = Path(__file__).resolve().parents[4] / "docs"
GROUPS = ("G1", "G2")
MODES = ("NR", "R")


def validate(data, manifest):
    keys = {f"{mode}_S{i}" for mode in MODES for i in (1, 2, 3)}
    for group, model in zip(GROUPS, ("G1_B1", "G2_B3")):
        if data["training"][group]["weights"] != manifest[f"{model}/best.pt"]:
            raise ValueError(f"{group} 摘要与冻结清单中的权重指纹不一致")
        scores = data["official"][group]
        if set(scores) != keys or not all(0 <= r["score"] <= 1 for r in scores.values()):
            raise ValueError(f"{group} 计分记录缺失或无效")
    if set(data["cases"]) != keys or set(data["paired"]) != keys:
        raise ValueError("三锚点双模式清单不完整")
    for key, row in data["paired"].items():
        counts = [row[k] for k in ("checked", "missing", "both", "G1", "G2", "wrong1", "wrong2")]
        n, _, both, a, b, w1, w2 = counts
        if (not all(type(v) is int and v >= 0 for v in counts)
                or not max(w1, w2) <= both <= min(a, b) or a + b - both > n):
            raise ValueError(f"{key} 覆盖、共同有解或错选计数矛盾")


def fraction(k, n):
    return f"{k}/{n} ({k/n:.1%})" if n else "不适用（分母为零）"


def compare(label, x, y):
    if not all(map(math.isfinite, (x, y))):
        raise ValueError(f"{label} 含非有限值")
    print(f"{label}  {x:.4f} -> {y:.4f}  差值 {y-x:+.4f}")


def main():
    data = json.loads((DOCS / "20261219/source/data.json").read_text(encoding="utf-8"))
    lines = (DOCS / "20261218/G1_G2_Full_s17.sha256").read_text(encoding="utf-8").splitlines()
    validate(data, {path: digest for digest, path in (line.split(maxsplit=1) for line in lines)})
    print("2026-12-19 数据摘要复算，G1-Full -> G2-Full。仅核对清单记录，未加载权重。")
    for g in GROUPS:
        print(data["training"][g]["run"], data["closed_runs"][g])
    for metric in ("min_ade", "min_fde", "top1_ade", "top1_fde"):
        compare(f"开发集 5512 帧 {metric} (m)", *(data["training"][g]["dev5512"][metric] for g in GROUPS))
    for mode in MODES:
        cases = sorted(k for k in data["cases"] if k.startswith(mode + "_"))
        for key in cases:
            rows = [data["official"][g][key] for g in GROUPS]
            compare(key, *(r["score"] for r in rows))
            print("  有责碰撞对象数", rows[0]["faults"], "->", rows[1]["faults"])
        compare(f"CLS-{mode} 三场均分", *(mean(data["official"][g][k]["score"] for k in cases) for g in GROUPS))
    for prefix in ("NR_", "R_", ""):
        rows = [v for k, v in data["paired"].items() if k.startswith(prefix)]
        total = {k: sum(r[k] for r in rows) for k in rows[0]}
        print(prefix.rstrip("_") or "合计", "完整窗口", total["checked"], "缺测", total["missing"])
        for i, g in enumerate(GROUPS, 1):
            print(g, "覆盖", fraction(total[g], total["checked"]),
                  "共同有解时错选", fraction(total[f"wrong{i}"], total["both"]))
    first, second = sorted(data["R_S2"]["candidates"], key=lambda c: -c["prob"])[:2]
    print("R_S2 首帧离线筛查，置信度相差 %.2f 个百分点" % ((first["prob"] - second["prob"]) * 100))
    for c in (first, second):
        print(c["candidate_id"], f"{c['prob']:.2%}", "通过", c["valid"], "首次冲突 (s)", c["first_conflict_s"])


if __name__ == "__main__":
    main()
