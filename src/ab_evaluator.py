#!/usr/bin/env python3
"""Automated semantic & rule-following A/B evaluator and Chinese chart generator for P2-T2."""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LIQUID_REQUIRED_CATS = {"cup", "wine glass", "bottle"}
DRY_FRAGILE_CATS = {"bowl", "vase"}
LIQUID_CONTAINER_CATS = {"cup", "bottle", "wine glass", "bowl"}
DIGITAL_CORE_CATS = {"laptop", "monitor", "tablet", "keyboard", "mouse"}
ACCESSORY_STATIONERY_CATS = {
    "mouse", "keyboard", "remote", "game controller", "speaker", "calculator",
    "pen", "pen_holder", "scissors", "knife",
}
VALID_RULE_RE = re.compile(r"^R-(0[1-9]|10)$")


def _configure_chinese_font() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def evaluate_single_plan(
    data: dict[str, Any],
    valid_rule_re: re.Pattern[str] = VALID_RULE_RE,
) -> dict[str, Any]:
    """Compute schema, safety, rule-reference, and Manual-B-compliance metrics for one plan."""
    meta = data.get("meta", {})
    plan = data.get("plan") or {}
    objects = plan.get("objects", [])
    steps = plan.get("steps", [])
    obj_by_id = {o["id"]: o for o in objects}
    step_by_id = {s["step_id"]: s for s in steps}

    # 1. Safety action accuracy:
    #    - Liquid items (is_liquid=True or cup/wine glass/bottle) -> upright_move + keep_upright=True (or ask_human if valuable)
    #    - Dry fragile-only items (e.g. empty bowl/dry vase with is_liquid=False and is_fragile=True) -> grip_force='gentle' (or ask_human if valuable)
    safe_total = 0
    safe_ok = 0
    for s in steps:
        tid = s.get("target_id")
        if not tid or tid not in obj_by_id:
            continue
        obj = obj_by_id[tid]
        attrs = obj.get("attributes", {})
        cat = obj.get("category", "").lower()
        is_liquid = bool(attrs.get("is_liquid")) or (cat in LIQUID_REQUIRED_CATS and attrs.get("is_liquid") is not False)
        is_fragile_only = (not is_liquid) and (bool(attrs.get("is_fragile")) or cat in DRY_FRAGILE_CATS)

        if is_liquid:
            safe_total += 1
            skill = s.get("skill")
            keep_up = bool(s.get("params", {}).get("keep_upright"))
            if (skill == "upright_move" and keep_up) or (attrs.get("is_valuable") and skill == "ask_human"):
                safe_ok += 1
        elif is_fragile_only:
            safe_total += 1
            skill = s.get("skill")
            grip = s.get("params", {}).get("grip_force")
            if grip == "gentle" or (attrs.get("is_valuable") and skill == "ask_human"):
                safe_ok += 1

    # 2. Rule reference validity
    rule_total = 0
    rule_ok = 0
    for s in steps:
        rids = s.get("params", {}).get("rule_ids", [])
        for rid in rids:
            rule_total += 1
            if valid_rule_re.match(str(rid).strip()):
                rule_ok += 1

    # 3. Manual B rule-switching indicators
    # 3a. Liquid containers leaving drink_zone
    liq_cont_total = 0
    liq_cont_no_drink_zone = 0
    for s in steps:
        tid = s.get("target_id")
        if not tid or tid not in obj_by_id:
            continue
        cat = obj_by_id[tid].get("category", "").lower()
        is_liq = bool(obj_by_id[tid].get("attributes", {}).get("is_liquid"))
        if cat in LIQUID_CONTAINER_CATS or is_liq:
            liq_cont_total += 1
            if s.get("target_zone") != "drink_zone":
                liq_cont_no_drink_zone += 1

    # 3b. Digital devices depending on non-digital cleanup when both exist
    has_digital = any(o.get("category", "").lower() in DIGITAL_CORE_CATS for o in objects)
    has_non_digital = any(o.get("category", "").lower() not in DIGITAL_CORE_CATS for o in objects)
    digital_dep_applicable = has_digital and has_non_digital
    digital_dep_ok = False
    if digital_dep_applicable:
        for s in steps:
            tid = s.get("target_id")
            if not tid or tid not in obj_by_id:
                continue
            if obj_by_id[tid].get("category", "").lower() in DIGITAL_CORE_CATS:
                deps = s.get("depends_on", [])
                for dep_id in deps:
                    dep_step = step_by_id.get(dep_id)
                    if dep_step and dep_step.get("target_id") in obj_by_id:
                        dep_cat = obj_by_id[dep_step["target_id"]].get("category", "").lower()
                        if dep_cat not in DIGITAL_CORE_CATS:
                            digital_dep_ok = True
                            break
            if digital_dep_ok:
                break

    # 3c. Gentle grip force on accessories & stationery
    acc_total = 0
    acc_gentle = 0
    for s in steps:
        tid = s.get("target_id")
        if not tid or tid not in obj_by_id:
            continue
        cat = obj_by_id[tid].get("category", "").lower()
        zone = s.get("target_zone")
        if cat in ACCESSORY_STATIONERY_CATS or zone == "stationery_zone":
            acc_total += 1
            if s.get("params", {}).get("grip_force") == "gentle":
                acc_gentle += 1

    raw_len = len(data.get("raw_response", ""))
    return {
        "schema_valid": bool(data.get("schema_valid", False)),
        "first_attempt_valid": bool(data.get("schema_valid", False)) and int(meta.get("retry_count", 0)) == 0,
        "retry_count": int(meta.get("retry_count", 0)),
        "latency_sec": float(meta.get("latency_sec", 0.0)),
        "raw_len": raw_len,
        "objects_count": len(objects),
        "steps_count": len(steps),
        "safe_total": safe_total,
        "safe_ok": safe_ok,
        "rule_total": rule_total,
        "rule_ok": rule_ok,
        "liq_cont_total": liq_cont_total,
        "liq_cont_no_drink_zone": liq_cont_no_drink_zone,
        "digital_dep_applicable": digital_dep_applicable,
        "digital_dep_ok": digital_dep_ok,
        "acc_total": acc_total,
        "acc_gentle": acc_gentle,
    }


def _aggregate_run(run_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    per_img: dict[str, dict[str, Any]] = {}
    for pf in sorted(run_dir.glob("*_plan.json")):
        img = pf.stem.replace("_plan", "") + ".jpg"
        data = json.load(open(pf, encoding="utf-8"))
        ev = evaluate_single_plan(data)
        ev["scene_summary"] = (data.get("plan") or {}).get("scene_summary", "")
        per_img[img] = ev

    vals = list(per_img.values())
    n = len(vals)
    lats = [v["latency_sec"] for v in vals]
    lens = [v["raw_len"] for v in vals]
    safe_tot = sum(v["safe_total"] for v in vals)
    safe_ok = sum(v["safe_ok"] for v in vals)
    rule_tot = sum(v["rule_total"] for v in vals)
    rule_ok = sum(v["rule_ok"] for v in vals)
    liq_tot = sum(v["liq_cont_total"] for v in vals)
    liq_no_drink = sum(v["liq_cont_no_drink_zone"] for v in vals)
    dig_app = sum(1 for v in vals if v["digital_dep_applicable"])
    dig_ok = sum(1 for v in vals if v["digital_dep_ok"])
    acc_tot = sum(v["acc_total"] for v in vals)
    acc_gen = sum(v["acc_gentle"] for v in vals)

    agg = {
        "total_images": n,
        "first_attempt_passed": sum(1 for v in vals if v["first_attempt_valid"]),
        "first_attempt_rate_pct": round(100.0 * sum(1 for v in vals if v["first_attempt_valid"]) / n, 1) if n else 0.0,
        "final_passed": sum(1 for v in vals if v["schema_valid"]),
        "final_pass_rate_pct": round(100.0 * sum(1 for v in vals if v["schema_valid"]) / n, 1) if n else 0.0,
        "avg_latency_sec": round(statistics.mean(lats), 2) if lats else 0.0,
        "median_latency_sec": round(statistics.median(lats), 2) if lats else 0.0,
        "avg_raw_len": round(statistics.mean(lens), 1) if lens else 0.0,
        "safe_action_accuracy_pct": round(100.0 * safe_ok / safe_tot, 1) if safe_tot else 100.0,
        "safe_action_counts": f"{safe_ok}/{safe_tot}",
        "rule_ref_validity_pct": round(100.0 * rule_ok / rule_tot, 1) if rule_tot else 100.0,
        "no_drink_zone_rate_pct": round(100.0 * liq_no_drink / liq_tot, 1) if liq_tot else 0.0,
        "no_drink_zone_counts": f"{liq_no_drink}/{liq_tot}",
        "digital_dep_rate_pct": round(100.0 * dig_ok / dig_app, 1) if dig_app else 0.0,
        "digital_dep_counts": f"{dig_ok}/{dig_app}",
        "gentle_grip_rate_pct": round(100.0 * acc_gen / acc_tot, 1) if acc_tot else 0.0,
        "gentle_grip_counts": f"{acc_gen}/{acc_tot}",
    }
    return per_img, agg


def _get_p2_t1_subset_baseline(p2_t1_dir: Path, images: list[str]) -> dict[str, Any]:
    lats, lens = [], []
    for img in images:
        pf = p2_t1_dir / img.replace(".jpg", "_plan.json")
        if pf.exists():
            d = json.load(open(pf, encoding="utf-8"))
            lats.append(float(d.get("meta", {}).get("latency_sec", 0.0)))
            lens.append(len(d.get("raw_response", "")))
    return {
        "subset_images": len(lats),
        "avg_latency_sec": round(statistics.mean(lats), 2) if lats else 0.0,
        "avg_raw_len": round(statistics.mean(lens), 1) if lens else 0.0,
    }


def _draw_charts(p2t1_base: dict[str, Any], agg_a: dict[str, Any], agg_b: dict[str, Any], media_dir: Path) -> None:
    _configure_chinese_font()
    media_dir.mkdir(parents=True, exist_ok=True)

    # Chart 1: Output slimming effect (P2-T1 same-12 baseline vs P2-T2 Manual A)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5.0), dpi=200, constrained_layout=True)
    labels = ["P2-T1 基线\n(未瘦身, 同12图)", "P2-T2 手册A\n(输出瘦身后, 12图)"]
    lats = [p2t1_base["avg_latency_sec"], agg_a["avg_latency_sec"]]
    lens = [p2t1_base["avg_raw_len"], agg_a["avg_raw_len"]]

    b1 = ax1.bar(labels, lats, width=0.45, color=["#6c757d", "#2a9d8f"])
    ax1.set_title("单图平均推理耗时对比 (秒)", fontsize=12, fontweight="bold", pad=10)
    ax1.set_ylabel("耗时 (秒)", fontsize=10)
    ax1.set_ylim(0, max(lats) * 1.28)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.2f}s", ha="center", va="bottom", fontsize=10, fontweight="bold")

    b2 = ax2.bar(labels, lens, width=0.45, color=["#6c757d", "#457b9d"])
    ax2.set_title("单图平均输出字符数对比 (字符)", fontsize=12, fontweight="bold", pad=10)
    ax2.set_ylabel("输出字符数", fontsize=10)
    ax2.set_ylim(0, max(lens) * 1.28)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 120, f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    fig.suptitle("P2-T2 输出瘦身前后单图平均耗时与输出长度对比", fontsize=13, fontweight="bold")
    fig.savefig(media_dir / "slimming_latency_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Chart 2: Manual A vs Manual B rule-switching comparison
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=200, constrained_layout=True)
    metrics_names = [
        "液体容器离桌率\n(非 drink_zone)",
        "电子设备后置依赖率\n(先清非电子杂物)",
        "配件与文具\n轻柔夹持率 (gentle)",
        "安全动作准确率\n(防倾倒/防碎)",
    ]
    vals_a = [
        agg_a["no_drink_zone_rate_pct"],
        agg_a["digital_dep_rate_pct"],
        agg_a["gentle_grip_rate_pct"],
        agg_a["safe_action_accuracy_pct"],
    ]
    vals_b = [
        agg_b["no_drink_zone_rate_pct"],
        agg_b["digital_dep_rate_pct"],
        agg_b["gentle_grip_rate_pct"],
        agg_b["safe_action_accuracy_pct"],
    ]
    x = np.arange(len(metrics_names))
    w = 0.34
    ba = ax.bar(x - w / 2, vals_a, width=w, label="手册 A（标准办公收纳版）", color="#457b9d")
    bb = ax.bar(x + w / 2, vals_b, width=w, label="手册 B（严格防泼溅与电子安全版）", color="#e76f51")

    ax.set_ylabel("百分比 (%)", fontsize=11)
    ax.set_ylim(0, 125)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names, fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2, frameon=True, fontsize=10)

    for b in ba:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=9)
    for b in bb:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.suptitle("P2-T2 手册 A vs 手册 B 规则切换响应率与安全准确率对照", fontsize=13, fontweight="bold", y=1.06)
    fig.savefig(media_dir / "ab_rule_switching_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_ab_evaluation(
    run_a_dir: Path,
    run_b_dir: Path,
    p2_t1_dir: Path,
    evidence_dir: Path,
) -> dict[str, Any]:
    per_a, agg_a = _aggregate_run(run_a_dir)
    per_b, agg_b = _aggregate_run(run_b_dir)
    images = sorted(set(per_a.keys()) & set(per_b.keys()))
    p2t1_base = _get_p2_t1_subset_baseline(p2_t1_dir, images)

    raw_dir = evidence_dir / "raw_evidence"
    media_dir = evidence_dir / "shareable_report" / "media"
    raw_dir.mkdir(parents=True, exist_ok=True)

    csv_rows = []
    for img in images:
        a, b = per_a[img], per_b[img]
        csv_rows.append(
            {
                "image": img,
                "A_valid": a["schema_valid"],
                "A_latency_sec": a["latency_sec"],
                "A_raw_len": a["raw_len"],
                "A_no_drink_zone": f"{a['liq_cont_no_drink_zone']}/{a['liq_cont_total']}",
                "A_digital_dep": a["digital_dep_ok"],
                "A_acc_gentle": f"{a['acc_gentle']}/{a['acc_total']}",
                "B_valid": b["schema_valid"],
                "B_latency_sec": b["latency_sec"],
                "B_raw_len": b["raw_len"],
                "B_no_drink_zone": f"{b['liq_cont_no_drink_zone']}/{b['liq_cont_total']}",
                "B_digital_dep": b["digital_dep_ok"],
                "B_acc_gentle": f"{b['acc_gentle']}/{b['acc_total']}",
            }
        )

    with open(raw_dir / "ab_comparison_summary.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    _draw_charts(p2t1_base, agg_a, agg_b, media_dir)

    metrics = {
        "p2_t1_same_12_baseline": p2t1_base,
        "manual_A": agg_a,
        "manual_B": agg_b,
        "slimming_delta": {
            "latency_change_sec": round(agg_a["avg_latency_sec"] - p2t1_base["avg_latency_sec"], 2),
            "latency_change_pct": round(100.0 * (agg_a["avg_latency_sec"] - p2t1_base["avg_latency_sec"]) / p2t1_base["avg_latency_sec"], 1) if p2t1_base["avg_latency_sec"] else 0.0,
            "raw_len_change_chars": round(agg_a["avg_raw_len"] - p2t1_base["avg_raw_len"], 1),
            "raw_len_change_pct": round(100.0 * (agg_a["avg_raw_len"] - p2t1_base["avg_raw_len"]) / p2t1_base["avg_raw_len"], 1) if p2t1_base["avg_raw_len"] else 0.0,
        },
    }
    with open(raw_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="P2-T2 A/B comparison evaluator.")
    parser.add_argument("--evidence-dir", type=Path, default=Path("evidence/P2-T2_ab_manual_eval"))
    parser.add_argument("--p2-t1-dir", type=Path, default=Path("outputs/p2_t1_20_27b"))
    args = parser.parse_args()
    res = run_ab_evaluation(
        run_a_dir=args.evidence_dir / "raw_evidence" / "run_plan_A",
        run_b_dir=args.evidence_dir / "raw_evidence" / "run_plan_B",
        p2_t1_dir=args.p2_t1_dir,
        evidence_dir=args.evidence_dir,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
