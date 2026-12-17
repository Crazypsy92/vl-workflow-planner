"""Pydantic v2 strong-typed contract for vl_workflow_planner (P1-T1)."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

AtomicSkill = Literal[
    "pick_and_place",
    "upright_move",
    "group_organize",
    "wipe_surface",
    "ask_human",
]

GripForce = Literal["gentle", "medium", "firm"]

TargetZone = Literal[
    "drink_zone",
    "stationery_zone",
    "digital_zone",
    "book_zone",
    "trash_zone",
    "human_confirm_zone",
    "clear_out_zone",
    "other_zone",
]


class ObjectAttributes(BaseModel):
    """Semantic attributes used for rule checking and safety planning."""

    is_liquid: bool = False
    is_fragile: bool = False
    is_valuable: bool = False
    is_sharp: bool = False
    is_out_of_place: bool = False
    stacked_on: str | None = Field(
        default=None,
        description="Optional object id underneath this object.",
    )


class DetectedObject(BaseModel):
    """A single object grounded in the 2D image."""

    id: str = Field(..., min_length=1, description="Unique object identifier, e.g., obj_1")
    label: str = Field(..., min_length=1, description="Chinese or bilingual object name")
    category: str = Field(..., min_length=1, description="Normalized category name, e.g., cup")
    bbox_2d: list[float] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="[xmin, ymin, xmax, ymax]",
    )
    attributes: ObjectAttributes = Field(default_factory=ObjectAttributes)

    @field_validator("bbox_2d")
    @classmethod
    def validate_bbox(cls, v: list[float]) -> list[float]:
        xmin, ymin, xmax, ymax = v
        if xmin < 0 or ymin < 0:
            raise ValueError(f"bbox_2d coordinates must be non-negative, got {v}")
        if xmax <= xmin or ymax <= ymin:
            raise ValueError(f"bbox_2d must satisfy xmax > xmin and ymax > ymin, got {v}")
        return v


class StepParams(BaseModel):
    """Execution semantics for an atomic skill step."""

    keep_upright: bool = False
    grip_force: GripForce = "medium"
    rule_ids: list[str] = Field(default_factory=list, description="Matched manual rule IDs, e.g., ['R-02']")
    reason: str = Field(..., min_length=1, description="Concise Chinese explanation for this step")


class WorkflowStep(BaseModel):
    """A single planned action step in the cleanup workflow."""

    step_id: str = Field(..., min_length=1, description="Unique step id, e.g., step_1")
    skill: AtomicSkill
    target_id: Optional[str] = Field(
        default=None,
        description="Must match an object id in objects, or null for whole-surface actions like wipe_surface",
    )
    target_zone: TargetZone
    depends_on: list[str] = Field(default_factory=list, description="Prerequisite step_ids")
    params: StepParams


class AnomalyAction(BaseModel):
    """Deterministically derived remediation measure for one out-of-place object."""

    target_id: str = Field(..., min_length=1, description="Object id this action applies to")
    object_label: str = Field(..., min_length=1, description="Chinese label of the target object")
    severity: Literal["L1", "L2", "L3", "L4"]
    severity_label: str = Field(..., min_length=1, description="Chinese severity name")
    action_code: str = Field(..., min_length=1, description="Machine-readable measure code")
    action_label: str = Field(..., min_length=1, description="Short Chinese measure name")
    primary_action: str = Field(..., min_length=1, description="Main handling instruction")
    follow_up: list[str] = Field(default_factory=list, description="Ordered follow-up measures")
    prohibitions: list[str] = Field(default_factory=list, description="Forbidden operations")
    source_rule_id: str = Field(..., min_length=1, description="Highest-severity triggering rule id")
    order: int = Field(default=0, ge=0, description="Display order for the annotation panel")


class WorkflowPlan(BaseModel):
    """Top-level structured output returned by the VL planner."""

    scene_summary: str = Field(..., min_length=1, description="Brief Chinese summary of the desk scene")
    objects: list[DetectedObject] = Field(default_factory=list)
    steps: list[WorkflowStep] = Field(default_factory=list)
    anomaly_actions: list[AnomalyAction] = Field(
        default_factory=list,
        description="Derived remediation measures; empty by default for backward compatibility",
    )

    @model_validator(mode="after")
    def validate_referential_integrity_and_dag(self) -> "WorkflowPlan":
        # 1. Unique object IDs
        obj_ids: set[str] = set()
        for obj in self.objects:
            if obj.id in obj_ids:
                raise ValueError(f"Duplicate object id: {obj.id}")
            obj_ids.add(obj.id)

        # Validate stacked_on references if present
        for obj in self.objects:
            if obj.attributes.stacked_on is not None:
                if obj.attributes.stacked_on == obj.id:
                    raise ValueError(f"Object {obj.id} cannot be stacked_on itself")
                if obj.attributes.stacked_on not in obj_ids:
                    raise ValueError(
                        f"Object {obj.id} stacked_on unknown object id: {obj.attributes.stacked_on}"
                    )

        # 2. Unique step IDs & valid target_id
        step_map: dict[str, WorkflowStep] = {}
        for step in self.steps:
            if step.step_id in step_map:
                raise ValueError(f"Duplicate step_id: {step.step_id}")
            if step.target_id is None:
                if step.skill != "wipe_surface":
                    raise ValueError(
                        f"Step {step.step_id} with skill '{step.skill}' requires a non-null target_id"
                    )
            else:
                if not step.target_id.strip():
                    raise ValueError(
                        f"Step {step.step_id} has empty target_id; use null for whole-surface actions"
                    )
                if step.target_id not in obj_ids:
                    raise ValueError(
                        f"Step {step.step_id} references unknown target_id: {step.target_id}"
                    )
            step_map[step.step_id] = step

        # 3. Valid depends_on references & cycle detection (DFS 3-color)
        for step in self.steps:
            for dep in step.depends_on:
                if dep == step.step_id:
                    raise ValueError(f"Step {step.step_id} cannot depend on itself")
                if dep not in step_map:
                    raise ValueError(f"Step {step.step_id} depends_on unknown step_id: {dep}")

        state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=visited

        def dfs(sid: str) -> None:
            st = state.get(sid, 0)
            if st == 1:
                raise ValueError(f"Cycle detected in step dependencies involving {sid}")
            if st == 2:
                return
            state[sid] = 1
            for dep in step_map[sid].depends_on:
                dfs(dep)
            state[sid] = 2

        for sid in step_map:
            if state.get(sid, 0) == 0:
                dfs(sid)

        return self
