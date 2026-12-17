#!/usr/bin/env python3
"""CLI entrypoint for single-image and batch desk workflow planning (with resume)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.anomaly_actions import attach_anomaly_actions, load_anomaly_playbook
from src.reporter import generate_evidence_report
from src.retriever import build_rag_query, create_retriever, format_rules_for_prompt
from src.visualizer import render_workflow_annotation
from src.vl_client import VLClient, load_model_profile

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
PRE_SCREEN_MAX_IMAGE_SIZE = 448


def _enrich_with_actions(result: dict, playbook: dict | None = None) -> dict:
    """Attach derived anomaly measures; no-op for failed or empty plans."""
    if not result.get("schema_valid") or not result.get("plan"):
        return result
    enriched = dict(result)
    enriched["plan"] = attach_anomaly_actions(result["plan"], playbook=playbook)
    return enriched


def process_one(
    client: VLClient,
    image_path: Path,
    manual_context: str,
    out_dir: Path,
    resume: bool = True,
    scene: str = "workstation",
    retriever: object | None = None,
    top_k: int = 8,
    pre_screen_max_size: int = PRE_SCREEN_MAX_IMAGE_SIZE,
) -> dict:
    stem = image_path.stem
    json_path = out_dir / f"{stem}_plan.json"
    vis_path = out_dir / f"{stem}_annotated.jpg"

    if resume and json_path.exists():
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            if existing.get("schema_valid") is True:
                plan = existing.get("plan") or {}
                if "anomaly_actions" not in plan:
                    existing = _enrich_with_actions(existing)
                    with open(json_path, "w", encoding="utf-8") as f:
                        json.dump(existing, f, ensure_ascii=False, indent=2)
                print(f"[skip] {image_path.name} already has valid plan at {json_path.name}")
                return existing
        except Exception:  # noqa: BLE001
            pass

    try:
        effective_manual = manual_context
        if retriever is not None:
            tags, _ = client.extract_scene_tags(
                image_path,
                scene=scene,
                pre_screen_max_size=pre_screen_max_size,
            )
            hits = retriever.retrieve(
                build_rag_query(scene, tags),
                top_k=top_k,
                include_mandatory=True,
                scene=scene,
            )
            effective_manual = format_rules_for_prompt(hits, header=f"Hybrid-RAG ({scene})")
        result = client.plan_image(image_path, effective_manual, scene=scene)
    except Exception as exc:  # noqa: BLE001
        result = {
            "schema_valid": False,
            "error": f"RuntimeError: {exc}",
            "plan": None,
            "meta": {
                "profile": client.profile.name,
                "model": client.profile.model,
                "bbox_format": client.profile.bbox_format,
                "latency_sec": 0.0,
                "retry_count": 0,
            },
            "raw_response": "",
        }
    result = _enrich_with_actions(result)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    if result["schema_valid"] and result["plan"] is not None:
        render_workflow_annotation(
            image_path=image_path,
            plan=result["plan"],
            output_path=vis_path,
            bbox_format=client.profile.bbox_format,
        )
        print(
            f"[ok] {image_path.name} | latency={result['meta']['latency_sec']}s | "
            f"retries={result['meta']['retry_count']} | objects={len(result['plan']['objects'])} | "
            f"steps={len(result['plan']['steps'])}"
        )
    else:
        print(
            f"[fail] {image_path.name} | latency={result['meta']['latency_sec']}s | "
            f"retries={result['meta']['retry_count']} | error={result.get('error')}",
            file=sys.stderr,
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="vl_workflow_planner CLI")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=Path, help="Single input image path")
    group.add_argument("--input-dir", type=Path, help="Directory of input images")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT_DIR / "config" / "model_config.yaml",
        help="Path to model_config.yaml",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Profile name in model_config.yaml (overrides active_profile)",
    )
    parser.add_argument(
        "--manual",
        type=Path,
        default=ROOT_DIR / "manuals" / "desk_manual_v1.md",
        help="Path to operation manual markdown",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "outputs",
        help="Output directory for JSON plans and annotated images",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Re-run even if valid *_plan.json already exists",
    )
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=None,
        help="Optional evidence/<task> directory; defaults to <output-dir>/report",
    )
    parser.add_argument(
        "--task-title",
        type=str,
        default="桌面清理规划实测",
        help="Title used in generated 验收报告.md",
    )
    parser.add_argument(
        "--scene",
        type=str,
        choices=["workstation", "meeting_table"],
        default="workstation",
        help="Scene type: workstation or meeting_table (default: workstation)",
    )
    parser.add_argument(
        "--use-rag",
        action="store_true",
        help="Enable 448px visual pre-screen + Hybrid-RAG rule retrieval",
    )
    args = parser.parse_args()

    profile = load_model_profile(args.config, args.profile)
    manual_context = args.manual.read_text(encoding="utf-8")
    client = VLClient(profile)
    retriever = None
    top_k = 8
    if args.use_rag:
        retriever, rag_cfg = create_retriever(args.config)
        retriever.build_index(force=False)
        top_k = int(rag_cfg.get("top_k", 8))
    evidence_target = args.evidence_dir or (args.output_dir / "report")

    if args.image:
        res = process_one(
            client,
            args.image,
            manual_context,
            args.output_dir,
            resume=not args.no_resume,
            scene=args.scene,
            retriever=retriever,
            top_k=top_k,
        )
        report_path = generate_evidence_report(
            output_dir=args.output_dir,
            evidence_dir=evidence_target,
            task_title=args.task_title,
            reproduce_cmd=" ".join(sys.argv),
        )
        print(f"[report] {report_path}")
        return 0 if res.get("schema_valid") else 1

    images = sorted(p for p in args.input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not images:
        print(f"[error] No images found in {args.input_dir}", file=sys.stderr)
        return 1

    total = len(images)
    passed = 0
    for img in images:
        res = process_one(
            client,
            img,
            manual_context,
            args.output_dir,
            resume=not args.no_resume,
            scene=args.scene,
            retriever=retriever,
            top_k=top_k,
        )
        if res.get("schema_valid"):
            passed += 1

    report_path = generate_evidence_report(
        output_dir=args.output_dir,
        evidence_dir=evidence_target,
        task_title=args.task_title,
        reproduce_cmd=" ".join(sys.argv),
    )
    print(f"[summary] {passed}/{total} images passed schema validation.")
    print(f"[report] {report_path}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
