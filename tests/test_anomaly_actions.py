"""Tests for deterministic anomaly remediation derivation and rendering."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from schemas.workflow_schema import WorkflowPlan
from src.anomaly_actions import attach_anomaly_actions, derive_anomaly_actions, load_anomaly_playbook
from src.visualizer import render_workflow_annotation


def _plan(*objects: tuple[str, bool, str]) -> dict:
    """Build a minimal plan: (id, is_out_of_place, rule_id)."""
    plan = {
        "scene_summary": "会议桌异物清场",
        "objects": [],
        "steps": [],
    }
    for oid, is_oop, rid in objects:
        plan["objects"].append(
            {
                "id": oid,
                "label": f"物体{oid}",
                "category": "thing",
                "bbox_2d": [100, 100, 300, 300],
                "attributes": {"is_out_of_place": is_oop},
            }
        )
        plan["steps"].append(
            {
                "step_id": f"step_{oid}",
                "skill": "pick_and_place",
                "target_id": oid,
                "target_zone": "clear_out_zone",
                "depends_on": [],
                "params": {"rule_ids": [rid], "reason": "测试"},
            }
        )
    return plan


@pytest.fixture(scope="module")
def playbook():
    return load_anomaly_playbook()


def test_severity_grading(playbook):
    plan = _plan(("obj_1", True, "R-77"), ("obj_2", True, "R-78"), ("obj_3", True, "R-83"), ("obj_4", True, "R-41"))
    actions = derive_anomaly_actions(plan, playbook)
    assert [a["severity"] for a in actions] == ["L4", "L3", "L2", "L1"]
    assert [a["action_code"] for a in actions] == [
        "HUMAN_TAKEOVER", "ASK_HUMAN", "UPRIGHT_CLEAR", "CLEAR_OUT"
    ]
    assert [a["order"] for a in actions] == [0, 1, 2, 3]


def test_highest_severity_wins_on_multi_rule(playbook):
    plan = _plan(("obj_1", True, "R-77"))
    plan["steps"][0]["params"]["rule_ids"] = ["R-77", "R-83"]
    actions = derive_anomaly_actions(plan, playbook)
    assert len(actions) == 1
    assert actions[0]["severity"] == "L3"
    assert actions[0]["source_rule_id"] == "R-83"


def test_only_out_of_place_objects_get_actions(playbook):
    plan = _plan(("obj_1", False, "R-01"), ("obj_2", True, "R-79"))
    actions = derive_anomaly_actions(plan, playbook)
    assert len(actions) == 1
    assert actions[0]["target_id"] == "obj_2"


def test_empty_and_legacy_plan_compatibility(playbook):
    assert derive_anomaly_actions({"objects": [], "steps": []}, playbook) == []
    legacy = _plan(("obj_1", True, "R-78"))
    WorkflowPlan.model_validate(legacy)
    enriched = attach_anomaly_actions(legacy, playbook=playbook)
    WorkflowPlan.model_validate(enriched)
    assert enriched["anomaly_actions"][0]["severity"] == "L2"
    assert "anomaly_actions" not in legacy


def test_render_with_action_panel(tmp_path, playbook):
    image = tmp_path / "fake.jpg"
    import numpy as np
    import cv2

    cv2.imwrite(str(image), np.full((300, 400, 3), 200, dtype=np.uint8))
    plan = attach_anomaly_actions(_plan(("obj_1", True, "R-78")), playbook=playbook)
    out = tmp_path / "annotated.jpg"
    render_workflow_annotation(image, plan, out)
    assert out.exists() and out.stat().st_size > 0
