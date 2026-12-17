"""OpenCV + Pillow Chinese 2D bounding box & step annotation renderer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.font_utils import load_chinese_font

PALETTE = [
    (230, 57, 70),
    (29, 53, 87),
    (42, 157, 143),
    (233, 196, 106),
    (244, 162, 97),
    (109, 89, 122),
    (17, 138, 178),
    (6, 214, 160),
]

ZONE_ZH = {
    "drink_zone": "饮品区",
    "stationery_zone": "文具区",
    "digital_zone": "数码区",
    "book_zone": "书籍区",
    "trash_zone": "垃圾区",
    "human_confirm_zone": "人工确认",
    "clear_out_zone": "清场移出区",
    "other_zone": "其他区",
}

OUT_OF_PLACE_COLOR_RGB = (220, 38, 38)  # Vivid red highlight for out-of-place objects


def _load_chinese_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return load_chinese_font(size)


def map_bbox_to_pixels(
    bbox: list[float],
    img_w: int,
    img_h: int,
    bbox_format: str = "norm_1000",
) -> tuple[int, int, int, int]:
    """Convert bbox_2d from norm_1000 or pixel coordinates into clamped integer pixels."""
    xmin, ymin, xmax, ymax = bbox
    if bbox_format == "norm_1000":
        x1 = int(round(xmin / 1000.0 * img_w))
        y1 = int(round(ymin / 1000.0 * img_h))
        x2 = int(round(xmax / 1000.0 * img_w))
        y2 = int(round(ymax / 1000.0 * img_h))
    elif bbox_format == "pixel":
        x1, y1, x2, y2 = int(round(xmin)), int(round(ymin)), int(round(xmax)), int(round(ymax))
    else:
        raise ValueError(f"Unsupported bbox_format: {bbox_format}")

    x1 = max(0, min(img_w - 1, x1))
    y1 = max(0, min(img_h - 1, y1))
    x2 = max(x1 + 1, min(img_w, x2))
    y2 = max(y1 + 1, min(img_h, y2))
    return x1, y1, x2, y2


def _overlap_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0
    return (ix2 - ix1) * (iy2 - iy1)


def _find_non_overlapping_label_box(
    lx1: int,
    base_y1: int,
    box_w: int,
    box_h: int,
    img_w: int,
    img_h: int,
    placed_boxes: list[tuple[int, int, int, int]],
    bbox_y2: int,
) -> tuple[int, int, int, int]:
    """Place label box near object bbox while avoiding vertical overlap with existing labels."""
    lx1 = max(0, min(img_w - box_w, lx1))
    lx2 = min(img_w, lx1 + box_w)

    candidates_y: list[int] = [base_y1, min(img_h - box_h, max(0, bbox_y2 - box_h))]
    step = box_h + 3
    for k in range(1, 10):
        candidates_y.append(base_y1 - k * step)
        candidates_y.append(base_y1 + k * step)

    best_box: tuple[int, int, int, int] | None = None
    best_overlap = 10**12
    for cy in candidates_y:
        cy = max(0, min(img_h - box_h, cy))
        cand = (lx1, cy, lx2, cy + box_h)
        total_ov = sum(_overlap_area(cand, pb) for pb in placed_boxes)
        if total_ov == 0:
            return cand
        if total_ov < best_overlap:
            best_overlap = total_ov
            best_box = cand
    return best_box or (lx1, max(0, min(img_h - box_h, base_y1)), lx2, min(img_h, max(0, base_y1) + box_h))


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont | ImageFont.ImageFont, max_width: int) -> list[str]:
    """Wrap mixed CJK/ASCII text to fit within max_width pixels."""
    if not text:
        return [""]
    lines: list[str] = []
    cur = ""
    for ch in text:
        test = cur + ch
        if draw.textlength(test, font=font) <= max_width or not cur:
            cur = test
        else:
            lines.append(cur)
            cur = ch
    if cur:
        lines.append(cur)
    return lines


def render_workflow_annotation(
    image_path: Path,
    plan: dict[str, Any],
    output_path: Path,
    bbox_format: str = "norm_1000",
) -> Path:
    """Draw 2D boxes and Chinese step labels using OpenCV + Pillow, then save."""
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    img_h, img_w = bgr.shape[:2]
    obj_by_id = {obj["id"]: obj for obj in plan.get("objects", [])}

    # Map each object to its step indices (skip whole-surface steps where target_id is None)
    obj_steps: dict[str, list[int]] = {}
    for idx, step in enumerate(plan.get("steps", []), start=1):
        tid = step.get("target_id")
        if tid:
            obj_steps.setdefault(tid, []).append(idx)

    # Draw bounding boxes on BGR canvas via OpenCV
    for i, obj in enumerate(plan.get("objects", [])):
        is_oop = bool(obj.get("attributes", {}).get("is_out_of_place", False))
        color_rgb = OUT_OF_PLACE_COLOR_RGB if is_oop else PALETTE[i % len(PALETTE)]
        color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])
        x1, y1, x2, y2 = map_bbox_to_pixels(obj["bbox_2d"], img_w, img_h, bbox_format)
        cv2.rectangle(bgr, (x1, y1), (x2, y2), color_bgr, thickness=3 if is_oop else 2)

    # Convert to Pillow RGB for crisp Chinese text rendering
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)

    font_label = _load_chinese_font(max(14, int(img_h * 0.028)))
    font_panel = _load_chinese_font(15)

    draw = ImageDraw.Draw(pil_img)
    placed_boxes: list[tuple[int, int, int, int]] = []

    for i, obj in enumerate(plan.get("objects", [])):
        is_oop = bool(obj.get("attributes", {}).get("is_out_of_place", False))
        color_rgb = OUT_OF_PLACE_COLOR_RGB if is_oop else PALETTE[i % len(PALETTE)]
        x1, y1, x2, y2 = map_bbox_to_pixels(obj["bbox_2d"], img_w, img_h, bbox_format)
        step_nums = obj_steps.get(obj["id"], [])
        prefix = f"[{','.join(f'#{s}' for s in step_nums)}] " if step_nums else ""
        oop_tag = "[异物]" if is_oop else ""
        text = f"{oop_tag}{prefix}{obj['label']}"

        tb = draw.textbbox((0, 0), text, font=font_label)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad = 4
        box_w = min(img_w, tw + pad * 2)
        box_h = th + pad * 2
        base_y1 = max(0, y1 - box_h)
        lx1, ly1, lx2, ly2 = _find_non_overlapping_label_box(
            x1, base_y1, box_w, box_h, img_w, img_h, placed_boxes, y2
        )
        placed_boxes.append((lx1, ly1, lx2, ly2))
        draw.rectangle([lx1, ly1, lx2, ly2], fill=color_rgb)
        draw.text((lx1 + pad, ly1 + pad), text, fill=(255, 255, 255), font=font_label)

    # Append a bottom summary panel with automatic word wrapping
    steps = plan.get("steps", [])
    line_h = 22
    max_text_w = max(200, img_w - 24)
    tmp_draw = ImageDraw.Draw(pil_img)

    summary = plan.get("scene_summary", "")
    wrapped_summary = _wrap_text(tmp_draw, f"场景概览：{summary}", font_panel, max_text_w)

    wrapped_step_lines: list[str] = []
    for idx, step in enumerate(steps, start=1):
        tid = step.get("target_id")
        if tid is None:
            obj_label = "全桌面"
        else:
            target_obj = obj_by_id.get(tid, {})
            obj_label = target_obj.get("label", tid)
        zone_zh = ZONE_ZH.get(step["target_zone"], step["target_zone"])
        rules = ",".join(step.get("params", {}).get("rule_ids", [])) or "-"
        deps = ",".join(step.get("depends_on", []))
        dep_txt = f" (前置:{deps})" if deps else ""
        upright_txt = " [防倾倒]" if step.get("params", {}).get("keep_upright") else ""
        line = f"#{idx} [{step['skill']}] {obj_label} → {zone_zh}{upright_txt}{dep_txt} | 规则:{rules}"
        wrapped_step_lines.extend(_wrap_text(tmp_draw, line, font_panel, max_text_w))

    anomaly_lines: list[str] = []
    for action in plan.get("anomaly_actions", []):
        target = obj_by_id.get(action.get("target_id"), {})
        obj_label = action.get("object_label") or target.get("label", action.get("target_id", "?"))
        head = f"【异常】{obj_label} [{action.get('severity')} {action.get('severity_label')}] {action.get('action_label')}"
        measures = "→".join(action.get("follow_up", []))
        ban = "；".join(action.get("prohibitions", []))
        line = f"{head}：{action.get('primary_action', '')}"
        if measures:
            line += f" → {measures}"
        if ban:
            line += f" | 禁止:{ban}"
        anomaly_lines.extend(_wrap_text(tmp_draw, line, font_panel, max_text_w))

    section_gap = 6 if anomaly_lines else 0
    total_lines = (
        len(wrapped_summary)
        + max(1, len(wrapped_step_lines))
        + len(anomaly_lines)
        + (1 if anomaly_lines else 0)
    )
    panel_h = 16 + total_lines * line_h + section_gap + 14
    canvas = Image.new("RGB", (img_w, img_h + panel_h), (248, 249, 250))
    canvas.paste(pil_img, (0, 0))

    pdraw = ImageDraw.Draw(canvas)
    y_cursor = img_h + 10
    for sline in wrapped_summary:
        pdraw.text((12, y_cursor), sline, fill=(33, 37, 41), font=font_panel)
        y_cursor += line_h
    y_cursor += 4

    for wline in wrapped_step_lines:
        pdraw.text((12, y_cursor), wline, fill=(52, 58, 64), font=font_panel)
        y_cursor += line_h

    if anomaly_lines:
        y_cursor += section_gap
        pdraw.text((12, y_cursor), "异常处置举措（按严重度排序）", fill=(220, 38, 38), font=font_panel)
        y_cursor += line_h
        for aline in anomaly_lines:
            pdraw.text((12, y_cursor), aline, fill=(120, 40, 40), font=font_panel)
            y_cursor += line_h

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_bgr = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path), out_bgr)
    return output_path
