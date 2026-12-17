#!/usr/bin/env python3
"""Offline 3-way retrieval benchmark: BM25 vs Vector vs Hybrid (RRF)."""

from __future__ import annotations

import csv
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.retriever import create_retriever

EVAL_QUERIES_PATH = ROOT_DIR / "rules" / "retrieval_eval_queries.json"
OUT_DIR = ROOT_DIR / "evidence" / "P3-T1_rag_sop_eval" / "raw_evidence"


def eval_mode(mode: str, queries: list[dict[str, Any]], top_k: int = 8, include_mandatory: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    retriever, _ = create_retriever(ROOT_DIR / "config" / "model_config.yaml", retriever_type=mode)
    retriever.build_index(force=False)
    # Warm-up 1 query to avoid cold-start skew in latency stats
    _ = retriever.retrieve("桌面水杯", top_k=top_k, include_mandatory=include_mandatory)

    rows: list[dict[str, Any]] = []
    recalls: list[float] = []
    safety_recalls: list[float] = []
    mrrs: list[float] = []
    latencies_ms: list[float] = []

    for q in queries:
        t0 = time.perf_counter()
        hits = retriever.retrieve(q["query"], top_k=top_k, include_mandatory=include_mandatory)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        hit_ids = [h.rule.rule_id for h in hits]
        exp_ids = q["expected_rule_ids"]
        safe_ids = q.get("safety_rule_ids", [])

        recall = sum(1 for rid in exp_ids if rid in hit_ids) / len(exp_ids)
        recalls.append(recall)

        if safe_ids:
            s_recall = sum(1 for rid in safe_ids if rid in hit_ids) / len(safe_ids)
            safety_recalls.append(s_recall)
        else:
            s_recall = None

        rr = 0.0
        exp_set = set(exp_ids)
        for rank_idx, rid in enumerate(hit_ids, start=1):
            if rid in exp_set:
                rr = 1.0 / rank_idx
                break
        mrrs.append(rr)
        latencies_ms.append(dt_ms)

        rows.append(
            {
                "mode": f"{mode}{'+anchor' if include_mandatory else ''}",
                "query_id": q["query_id"],
                "category": q["category"],
                "query": q["query"],
                "expected_rule_ids": "|".join(exp_ids),
                "safety_rule_ids": "|".join(safe_ids),
                "retrieved_rule_ids": "|".join(hit_ids),
                "recall_at_8": round(recall, 4),
                "safety_recall_at_8": "" if s_recall is None else round(s_recall, 4),
                "mrr": round(rr, 4),
                "latency_ms": round(dt_ms, 2),
            }
        )

    summary = {
        "mode": f"{mode}{'+anchor' if include_mandatory else ''}",
        "num_queries": len(queries),
        "top_k": top_k,
        "include_mandatory": include_mandatory,
        "recall_at_8_pct": round(100.0 * statistics.mean(recalls), 2),
        "safety_recall_at_8_pct": round(100.0 * statistics.mean(safety_recalls), 2) if safety_recalls else 100.0,
        "mrr": round(statistics.mean(mrrs), 4),
        "mean_latency_ms": round(statistics.mean(latencies_ms), 2),
        "p95_latency_ms": round(sorted(latencies_ms)[max(0, int(len(latencies_ms) * 0.95) - 1)], 2),
    }
    return rows, summary


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    queries = json.loads(EVAL_QUERIES_PATH.read_text(encoding="utf-8"))["queries"]

    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    for mode, inc in [("bm25", False), ("vector", False), ("hybrid", False), ("hybrid", True)]:
        rows, summary = eval_mode(mode, queries, top_k=8, include_mandatory=inc)
        all_rows.extend(rows)
        summaries.append(summary)
        print(
            f"[{summary['mode']:13s}] Recall@8={summary['recall_at_8_pct']:6.2f}% | "
            f"SafetyRecall={summary['safety_recall_at_8_pct']:6.2f}% | "
            f"MRR={summary['mrr']:.4f} | mean_ms={summary['mean_latency_ms']:.2f}"
        )

    csv_path = OUT_DIR / "retrieval_benchmark.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    summary_path = OUT_DIR / "retrieval_summary.json"
    summary_path.write_text(json.dumps({"summaries": summaries}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {csv_path}")
    print(f"Saved: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
