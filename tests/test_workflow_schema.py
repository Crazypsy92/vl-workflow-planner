"""Offline contract & rendering tests for P1-T1 / P1-T2."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from schemas.workflow_schema import WorkflowPlan
from src.reporter import generate_evidence_report
from src.visualizer import render_workflow_annotation
from src.vl_client import load_model_profile, parse_json_lenient, strip_thinking_and_extract_json


def _valid_payload() -> dict:
    return {
        "scene_summary": "办公桌上有水杯、手机和压在书本上的遥控器。",
        "objects": [
            {
                "id": "obj_1",
                "label": "水杯",
                "category": "cup",
                "bbox_2d": [100, 200, 220, 380],
                "attributes": {"is_liquid": True, "is_fragile": False, "is_valuable": False, "is_sharp": False, "stacked_on": None},
            },
            {
                "id": "obj_2",
                "label": "遥控器",
                "category": "remote",
                "bbox_2d": [400, 300, 520, 420],
                "attributes": {"stacked_on": "obj_3"},
            },
            {
                "id": "obj_3",
                "label": "书本",
                "category": "book",
                "bbox_2d": [380, 280, 620, 520],
                "attributes": {},
            },
            {
                "id": "obj_4",
                "label": "手机",
                "category": "cell phone",
                "bbox_2d": [650, 350, 740, 480],
                "attributes": {"is_valuable": True},
            },
        ],
        "steps": [
            {
                "step_id": "step_1",
                "skill": "upright_move",
                "target_id": "obj_1",
                "target_zone": "drink_zone",
                "depends_on": [],
                "params": {"keep_upright": True, "grip_force": "medium", "rule_ids": ["R-02"], "reason": "水杯需防倾倒移至饮品区"},
            },
            {
                "step_id": "step_2",
                "skill": "pick_and_place",
                "target_id": "obj_2",
                "target_zone": "stationery_zone",
                "depends_on": [],
                "params": {"keep_upright": False, "grip_force": "medium", "rule_ids": ["R-04", "R-08"], "reason": "先移开压在书上的遥控器"},
            },
            {
                "step_id": "step_3",
                "skill": "group_organize",
                "target_id": "obj_3",
                "target_zone": "book_zone",
                "depends_on": ["step_2"],
                "params": {"keep_upright": False, "grip_force": "medium", "rule_ids": ["R-04", "R-07"], "reason": "遥控器移开后整理书本"},
            },
            {
                "step_id": "step_4",
                "skill": "ask_human",
                "target_id": "obj_4",
                "target_zone": "human_confirm_zone",
                "depends_on": [],
                "params": {"keep_upright": False, "grip_force": "gentle", "rule_ids": ["R-06"], "reason": "手机属于贵重个人设备需人工确认"},
            },
        ],
    }


def test_valid_plan_passes() -> None:
    plan = WorkflowPlan.model_validate(_valid_payload())
    assert len(plan.objects) == 4
    assert len(plan.steps) == 4


def test_reject_dependency_cycle() -> None:
    bad = copy.deepcopy(_valid_payload())
    bad["steps"][1]["depends_on"] = ["step_3"]  # step_2 <-> step_3 cycle
    with pytest.raises(ValidationError, match="Cycle detected"):
        WorkflowPlan.model_validate(bad)


def test_reject_self_dependency() -> None:
    bad = copy.deepcopy(_valid_payload())
    bad["steps"][0]["depends_on"] = ["step_1"]
    with pytest.raises(ValidationError, match="cannot depend on itself"):
        WorkflowPlan.model_validate(bad)


def test_reject_unknown_target_id() -> None:
    bad = copy.deepcopy(_valid_payload())
    bad["steps"][0]["target_id"] = "obj_999"
    with pytest.raises(ValidationError, match="unknown target_id"):
        WorkflowPlan.model_validate(bad)


def test_reject_invalid_skill() -> None:
    bad = copy.deepcopy(_valid_payload())
    bad["steps"][0]["skill"] = "throw_away"
    with pytest.raises(ValidationError):
        WorkflowPlan.model_validate(bad)


def test_reject_invalid_bbox() -> None:
    bad = copy.deepcopy(_valid_payload())
    bad["objects"][0]["bbox_2d"] = [300, 200, 200, 380]
    with pytest.raises(ValidationError, match="xmax > xmin"):
        WorkflowPlan.model_validate(bad)


def test_wipe_surface_allows_null_target_and_other_zone() -> None:
    payload = copy.deepcopy(_valid_payload())
    payload["objects"].append(
        {
            "id": "obj_5",
            "label": "陶瓷花瓶",
            "category": "vase",
            "bbox_2d": [760, 120, 860, 320],
            "attributes": {"is_fragile": True},
        }
    )
    payload["steps"].append(
        {
            "step_id": "step_5",
            "skill": "pick_and_place",
            "target_id": "obj_5",
            "target_zone": "other_zone",
            "depends_on": [],
            "params": {"keep_upright": False, "grip_force": "gentle", "rule_ids": ["R-03"], "reason": "域外物品花瓶归入其他区"},
        }
    )
    payload["steps"].append(
        {
            "step_id": "step_6",
            "skill": "wipe_surface",
            "target_id": None,
            "target_zone": "other_zone",
            "depends_on": ["step_1", "step_5"],
            "params": {"keep_upright": False, "grip_force": "gentle", "rule_ids": ["R-09"], "reason": "全部物品移开后擦拭全桌面"},
        }
    )
    plan = WorkflowPlan.model_validate(payload)
    assert plan.steps[-1].target_id is None
    assert plan.steps[-2].target_zone == "other_zone"


def test_reject_null_target_for_object_skill() -> None:
    bad = copy.deepcopy(_valid_payload())
    bad["steps"][0]["target_id"] = None
    with pytest.raises(ValidationError, match="requires a non-null target_id"):
        WorkflowPlan.model_validate(bad)


def test_strip_thinking_and_extract_json() -> None:
    raw = '<think>分析桌面物体...</think>\n```json\n{"a": 1}\n```'
    assert strip_thinking_and_extract_json(raw) == '{"a": 1}'


def test_parse_json_lenient_trailing_comma() -> None:
    raw = '<think>thinking without close {"x": 2}```json\n{"a": 1, "b": [1, 2,],}\n```'
    extracted = strip_thinking_and_extract_json(raw)
    assert parse_json_lenient(extracted) == {"a": 1, "b": [1, 2]}


def test_parse_json_lenient_missing_comma() -> None:
    raw = '{\n  "scene_summary": "测试桌面"\n  "objects": [\n    {"id": "obj_1"}\n    {"id": "obj_2"}\n  ]\n  "flag": true\n  "steps": []\n}'
    assert parse_json_lenient(raw) == {
        "scene_summary": "测试桌面",
        "objects": [{"id": "obj_1"}, {"id": "obj_2"}],
        "flag": True,
        "steps": [],
    }


def test_load_profiles_from_config() -> None:
    cfg_path = ROOT_DIR / "config" / "model_config.yaml"
    p_local = load_model_profile(cfg_path, "local_vl")
    p_remote = load_model_profile(cfg_path, "remote_vl")
    assert p_local.model == "qwen3-vl:4b"
    assert p_local.max_image_size == 512
    assert p_remote.model == "vl-model"


def test_visualizer_renders_chinese_annotation(tmp_path: Path) -> None:
    sample_img = ROOT_DIR / "assets" / "demo_synthetic" / "workstation_messy.jpg"
    payload = copy.deepcopy(_valid_payload())
    payload["steps"].append(
        {
            "step_id": "step_5",
            "skill": "wipe_surface",
            "target_id": None,
            "target_zone": "other_zone",
            "depends_on": ["step_1"],
            "params": {"keep_upright": False, "grip_force": "gentle", "rule_ids": ["R-09"], "reason": "全部物品移开后擦拭全桌面并测试超长文本自动换行排版效果是否正常不裁切"},
        }
    )
    out_img = tmp_path / "annotated.jpg"
    res = render_workflow_annotation(sample_img, payload, out_img, bbox_format="norm_1000")
    assert res.exists()
    assert res.stat().st_size > 1000


def test_reporter_generates_dual_evidence_structure(tmp_path: Path) -> None:
    import json

    out_dir = tmp_path / "outputs"
    ev_dir = tmp_path / "evidence"
    out_dir.mkdir()
    sample_img = ROOT_DIR / "assets" / "demo_synthetic" / "workstation_messy.jpg"
    render_workflow_annotation(sample_img, _valid_payload(), out_dir / "000000387098_annotated.jpg")
    with open(out_dir / "000000387098_plan.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "schema_valid": True,
                "plan": _valid_payload(),
                "meta": {"profile": "test", "model": "mock-vl", "latency_sec": 1.23, "retry_count": 0},
            },
            f,
            ensure_ascii=False,
        )

    report = generate_evidence_report(out_dir, ev_dir, task_title="离线契约测试报告")
    assert report.exists()
    assert (ev_dir / "raw_evidence" / "summary.csv").exists()
    assert (ev_dir / "raw_evidence" / "summary.json").exists()
    assert (ev_dir / "raw_evidence" / "reproduce.sh").exists()
    assert (ev_dir / "shareable_report" / "media" / "metrics_overview.png").exists()


def test_out_of_place_clear_out_zone_and_scene_prompt(tmp_path: Path) -> None:
    import numpy as np
    from PIL import Image
    from src.planner import PRE_SCREEN_MAX_IMAGE_SIZE
    from src.vl_client import build_three_part_messages

    assert PRE_SCREEN_MAX_IMAGE_SIZE == 448

    payload = copy.deepcopy(_valid_payload())
    payload["objects"][0]["attributes"]["is_out_of_place"] = True
    payload["steps"][0]["target_zone"] = "clear_out_zone"
    plan = WorkflowPlan.model_validate(payload)
    assert plan.objects[0].attributes.is_out_of_place is True
    assert plan.steps[0].target_zone == "clear_out_zone"

    msgs = build_three_part_messages("规则测试", "ZmFrZQ==", scene="meeting_table")
    user_text = msgs[1]["content"][0]["text"]
    assert "meeting_table" in user_text and "clear_out_zone" in user_text

    # Verify red highlight rendering for is_out_of_place=True
    blank = tmp_path / "blank.jpg"
    Image.new("RGB", (640, 480), (240, 240, 240)).save(blank)
    out_img = tmp_path / "oop.jpg"
    render_workflow_annotation(blank, payload, out_img, bbox_format="norm_1000")
    arr = np.array(Image.open(out_img))
    # Red channel dominates over blue/green on the red box/label pixels
    red_pixels = np.sum((arr[:, :, 0] > 180) & (arr[:, :, 1] < 80) & (arr[:, :, 2] < 80))
    assert red_pixels > 50


def test_empty_desk_schema_allowed() -> None:
    empty_plan = WorkflowPlan.model_validate(
        {
            "scene_summary": "会议桌面完全整洁，无待清理物品。",
            "objects": [],
            "steps": [],
        }
    )
    assert empty_plan.objects == []
    assert empty_plan.steps == []

    wipe_only_plan = WorkflowPlan.model_validate(
        {
            "scene_summary": "会议桌面已清空，仅需例行擦拭桌面。",
            "objects": [],
            "steps": [
                {
                    "step_id": "step_1",
                    "skill": "wipe_surface",
                    "target_id": None,
                    "target_zone": "other_zone",
                    "depends_on": [],
                    "params": {"keep_upright": False, "grip_force": "gentle", "rule_ids": ["R-09"], "reason": "空桌面例行擦拭"},
                }
            ],
        }
    )
    assert len(wipe_only_plan.steps) == 1
    assert wipe_only_plan.steps[0].target_id is None

    with pytest.raises(ValidationError, match="requires a non-null target_id"):
        WorkflowPlan.model_validate(
            {
                "scene_summary": "无效空桌面动作",
                "objects": [],
                "steps": [
                    {
                        "step_id": "step_1",
                        "skill": "pick_and_place",
                        "target_id": None,
                        "target_zone": "clear_out_zone",
                        "depends_on": [],
                        "params": {"keep_upright": False, "grip_force": "gentle", "rule_ids": [], "reason": "无目标抓取应被拒绝"},
                    }
                ],
            }
        )
