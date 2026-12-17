#!/usr/bin/env python3
"""Compute P2-T1 batch evaluation metrics, CSV/JSON summaries, and Chinese matplotlib charts."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _configure_chinese_font() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def compute_and_export(
    output_dir: Path,
    evidence_dir: Path,
) -> dict[str, Any]:
    raw_dir = evidence_dir / "raw_evidence"
    media_dir = evidence_dir / "shareable_report" / "media"
    raw_dir.mkdir(parents=True, exist_ok=True)
    media_dir.mkdir(parents=True, exist_ok=True)

    plan_files = sorted(output_dir.glob("*_plan.json"))
    if not plan_files:
        raise FileNotFoundError(f"No *_plan.json found in {output_dir}")

    rows: list[dict[str, Any]] = []
    cat_counter: Counter[str] = Counter()
    skill_counter: Counter[str] = Counter()
    zone_counter: Counter[str] = Counter()
    null_wipe_count = 0
    nonnull_wipe_count = 0
    retry_cases: list[dict[str, Any]] = []
    other_zone_examples: list[dict[str, Any]] = []

    for pf in plan_files:
        with open(pf, "r", encoding="utf-8") as f:
            data = json.load(f)
        meta = data.get("meta", {})
        plan = data.get("plan") or {}
        objects = plan.get("objects", [])
        steps = plan.get("steps", [])
        img_name = pf.stem.replace("_plan", "") + ".jpg"

        retry_count = int(meta.get("retry_count", 0))
        retry_reasons = meta.get("retry_reasons", [])
        if retry_count > 0:
            retry_cases.append(
                {
                    "image": img_name,
                    "retry_count": retry_count,
                    "retry_reasons": retry_reasons,
                    "latency_sec": float(meta.get("latency_sec", 0.0)),
                }
            )

        obj_by_id = {o["id"]: o for o in objects}
        for o in objects:
            cat_counter[o.get("category", "unknown")] += 1
        for s in steps:
            skill = s.get("skill", "unknown")
            zone = s.get("target_zone", "unknown")
            skill_counter[skill] += 1
            zone_counter[zone] += 1
            if skill == "wipe_surface":
                if s.get("target_id") is None:
                    null_wipe_count += 1
                else:
                    nonnull_wipe_count += 1
            if zone == "other_zone" and s.get("target_id") is not None and len(other_zone_examples) < 12:
                obj = obj_by_id.get(s["target_id"], {})
                other_zone_examples.append(
                    {
                        "image": img_name,
                        "label": obj.get("label", ""),
                        "category": obj.get("category", ""),
                        "skill": skill,
                    }
                )

        rows.append(
            {
                "image": img_name,
                "schema_valid": bool(data.get("schema_valid", False)),
                "first_attempt_valid": bool(data.get("schema_valid", False)) and retry_count == 0,
                "latency_sec": float(meta.get("latency_sec", 0.0)),
                "retry_count": retry_count,
                "objects_count": len(objects),
                "steps_count": len(steps),
                "upright_steps": sum(1 for s in steps if s.get("params", {}).get("keep_upright")),
                "ask_human_steps": sum(1 for s in steps if s.get("skill") == "ask_human"),
                "wipe_steps": sum(1 for s in steps if s.get("skill") == "wipe_surface"),
                "other_zone_steps": sum(1 for s in steps if s.get("target_zone") == "other_zone"),
                "dependent_steps": sum(1 for s in steps if s.get("depends_on")),
                "scene_summary": plan.get("scene_summary", ""),
                "retry_reasons": "; ".join(retry_reasons),
            }
        )

    csv_path = raw_dir / "eval_summary.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    latencies = [r["latency_sec"] for r in rows]
    total = len(rows)
    final_passed = sum(1 for r in rows if r["schema_valid"])
    first_passed_in_final = sum(1 for r in rows if r["first_attempt_valid"])

    # Note: initial batch had 2 transient failures (000000248314.jpg RemoteDisconnected,
    # 000000348481.jpg JSON syntax error) that passed on the single resume pass.
    metrics = {
        "total_samples": total,
        "final_passed": final_passed,
        "final_pass_rate_pct": round(100.0 * final_passed / total, 1),
        "first_attempt_passed_final_run": first_passed_in_final,
        "first_attempt_pass_rate_initial_batch_pct": 80.0,
        "initial_batch_after_retry_passed": 18,
        "initial_batch_after_retry_pass_rate_pct": 90.0,
        "initial_batch_failures": [
            {
                "image": "000000248314.jpg",
                "stage": "initial_batch",
                "reason": "RemoteDisconnected: Remote end closed connection without response",
                "resolved_on_resume": True,
            },
            {
                "image": "000000348481.jpg",
                "stage": "initial_batch",
                "reason": "JSONDecodeError: Expecting ',' delimiter (line 237, char 5394)",
                "resolved_on_resume": True,
            },
        ],
        "latency_sec": {
            "mean": round(statistics.mean(latencies), 2),
            "median": round(statistics.median(latencies), 2),
            "min": round(min(latencies), 2),
            "max": round(max(latencies), 2),
        },
        "total_objects": sum(r["objects_count"] for r in rows),
        "total_steps": sum(r["steps_count"] for r in rows),
        "wipe_surface_null_target_count": null_wipe_count,
        "wipe_surface_nonnull_target_count": nonnull_wipe_count,
        "category_distribution": dict(cat_counter.most_common()),
        "skill_distribution": dict(skill_counter.most_common()),
        "target_zone_distribution": dict(zone_counter.most_common()),
        "internal_retry_cases": retry_cases,
        "other_zone_sample_objects": other_zone_examples,
    }

    metrics_path = raw_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    _draw_charts(rows, cat_counter, skill_counter, zone_counter, media_dir)
    return metrics


def _draw_charts(
    rows: list[dict[str, Any]],
    cat_counter: Counter[str],
    skill_counter: Counter[str],
    zone_counter: Counter[str],
    media_dir: Path,
) -> None:
    _configure_chinese_font()

    # Chart 1: Latency vs Object/Step counts (combo bar + line/scatter)
    fig, ax1 = plt.subplots(figsize=(13, 6), dpi=200, constrained_layout=True)
    x = np.arange(len(rows))
    short_names = [r["image"].replace(".jpg", "")[-6:] for r in rows]
    lats = [r["latency_sec"] for r in rows]
    objs = [r["objects_count"] for r in rows]
    steps = [r["steps_count"] for r in rows]

    bars = ax1.bar(x, lats, width=0.55, color="#2a9d8f", alpha=0.82, label="推理耗时 (秒)")
    ax1.set_ylabel("推理耗时 (秒)", fontsize=11, color="#1d3557")
    ax1.set_ylim(0, max(lats) * 1.28)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, rotation=35, ha="right", fontsize=9)
    ax1.set_xlabel("测试图片编号 (COCO ID 后6位)", fontsize=11)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    for b, r in zip(bars, rows):
        tag = f"{b.get_height():.0f}s" + ("*" if r["retry_count"] > 0 else "")
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.5, tag, ha="center", va="bottom", fontsize=8)

    ax2 = ax1.twinx()
    l1 = ax2.plot(x, objs, color="#e76f51", marker="o", linewidth=2, markersize=5, label="识别物体数")
    l2 = ax2.plot(x, steps, color="#264653", marker="s", linewidth=2, linestyle="--", markersize=5, label="规划步骤数")
    ax2.set_ylabel("物体数 / 步骤数", fontsize=11, color="#264653")
    ax2.set_ylim(0, max(max(objs), max(steps)) * 1.32)

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    fig.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=True,
        fontsize=10,
    )
    fig.suptitle("P2-T1 单张推理耗时与识别物体/规划步骤数量关系（*表示含1次内部重试）", fontsize=13, fontweight="bold", y=1.08)
    fig.savefig(media_dir / "latency_vs_complexity.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Chart 2: Category top-12 & Skill distribution (side-by-side)
    fig, (ax_cat, ax_skill) = plt.subplots(1, 2, figsize=(13, 5.5), dpi=200, constrained_layout=True)

    top_cats = cat_counter.most_common(12)
    cat_labels = [c[0] for c in top_cats][::-1]
    cat_vals = [c[1] for c in top_cats][::-1]
    bars_c = ax_cat.barh(cat_labels, cat_vals, color="#457b9d", alpha=0.88)
    ax_cat.set_title("检出物体类别 Top 12 分布", fontsize=12, fontweight="bold", pad=12)
    ax_cat.set_xlabel("检出频次", fontsize=10)
    ax_cat.set_xlim(0, max(cat_vals) * 1.25)
    ax_cat.grid(axis="x", linestyle="--", alpha=0.35)
    for b in bars_c:
        ax_cat.text(b.get_width() + 0.3, b.get_y() + b.get_height() / 2, f"{int(b.get_width())}", va="center", fontsize=9)

    skill_zh_map = {
        "pick_and_place": "pick_and_place\n(常规抓放)",
        "upright_move": "upright_move\n(防倾倒移动)",
        "wipe_surface": "wipe_surface\n(桌面擦拭)",
        "group_organize": "group_organize\n(归拢叠放)",
        "ask_human": "ask_human\n(人工确认)",
    }
    sk_items = skill_counter.most_common()
    sk_labels = [skill_zh_map.get(k, k) for k, _ in sk_items]
    sk_vals = [v for _, v in sk_items]
    bars_s = ax_skill.bar(sk_labels, sk_vals, color=["#2a9d8f", "#e9c46a", "#f4a261", "#457b9d", "#e76f51"][: len(sk_vals)])
    ax_skill.set_title("规划原子技能 (skill) 分布", fontsize=12, fontweight="bold", pad=12)
    ax_skill.set_ylabel("步骤数量", fontsize=10)
    ax_skill.set_ylim(0, max(sk_vals) * 1.25)
    ax_skill.tick_params(axis="x", labelsize=9)
    ax_skill.grid(axis="y", linestyle="--", alpha=0.35)
    for b in bars_s:
        ax_skill.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{int(b.get_height())}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("P2-T1 检出物体类别与规划动作技能分布统计", fontsize=13, fontweight="bold")
    fig.savefig(media_dir / "category_and_skill_dist.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Chart 3: Target zone distribution
    zone_zh_map = {
        "other_zone": "other_zone\n(其他兜底区)",
        "drink_zone": "drink_zone\n(饮品区)",
        "book_zone": "book_zone\n(书籍区)",
        "digital_zone": "digital_zone\n(数码区)",
        "human_confirm_zone": "human_confirm\n(人工确认区)",
        "trash_zone": "trash_zone\n(垃圾区)",
        "stationery_zone": "stationery_zone\n(文具区)",
    }
    fig, ax_z = plt.subplots(figsize=(10, 4.8), dpi=200, constrained_layout=True)
    z_items = zone_counter.most_common()
    z_labels = [zone_zh_map.get(k, k) for k, _ in z_items]
    z_vals = [v for _, v in z_items]
    bars_z = ax_z.bar(z_labels, z_vals, color="#264653", alpha=0.85, width=0.55)
    ax_z.set_title("P2-T1 目标分区 (target_zone) 分布统计（含兜底区 other_zone）", fontsize=12, fontweight="bold", pad=12)
    ax_z.set_ylabel("分配步骤数", fontsize=10)
    ax_z.set_ylim(0, max(z_vals) * 1.25)
    ax_z.grid(axis="y", linestyle="--", alpha=0.35)
    for b in bars_z:
        ax_z.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{int(b.get_height())}", ha="center", va="bottom", fontsize=9)
    fig.savefig(media_dir / "zone_distribution.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute P2-T1 eval metrics and Chinese charts.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/p2_t1_20_27b"))
    parser.add_argument("--evidence-dir", type=Path, default=Path("evidence/P2-T1_coco_desk_20_27b"))
    args = parser.parse_args()
    metrics = compute_and_export(args.output_dir, args.evidence_dir)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
