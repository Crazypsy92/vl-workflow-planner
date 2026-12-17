"""Deterministic anomaly remediation derivation from the rule library playbook.

The VL model only emits rule_ids. This module maps those ids to severity-graded
处置举措卡 so no extra model output, prompt tokens or re-evaluation are needed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_KB_PATH = ROOT_DIR / "rules" / "sop_long_kb.json"

FALLBACK_SOURCE_RULE_ID = "R-70"


def load_anomaly_playbook(kb_path: Path = DEFAULT_KB_PATH) -> dict[str, Any]:
    """Load the anomaly_playbook block from sop_long_kb.json."""
    data = json.loads(Path(kb_path).read_text(encoding="utf-8"))
    playbook = data.get("anomaly_playbook")
    if not playbook or not playbook.get("cards"):
        raise ValueError(f"No anomaly_playbook.cards found in {kb_path}")
    return playbook


def _severity_rank(playbook: dict[str, Any], severity: str) -> int:
    return int(playbook.get("severity_rank", {}).get(severity, 0))


def derive_anomaly_actions(plan: dict[str, Any], playbook: dict[str, Any]) -> list[dict[str, Any]]:
    """Derive one remediation action per out-of-place object.

    If several rule_ids hit different severity cards, the highest severity wins.
    Objects marked out-of-place with no matching rule fall back to the L1 card.
    """
    cards = playbook.get("cards", [])
    if not cards:
        return []

    rule_to_card: dict[str, dict[str, Any]] = {}
    for card in cards:
        for rid in card.get("trigger_rule_ids", []):
            existing = rule_to_card.get(rid)
            if existing is None or _severity_rank(playbook, card["severity"]) > _severity_rank(
                playbook, existing["severity"]
            ):
                rule_to_card[rid] = card

    objects = plan.get("objects", [])
    obj_by_id = {obj["id"]: obj for obj in objects if isinstance(obj, dict)}

    rules_by_target: dict[str, list[str]] = {}
    all_step_rules: list[str] = []
    for step in plan.get("steps", []):
        if not isinstance(step, dict):
            continue
        rule_ids = [r for r in step.get("params", {}).get("rule_ids", []) if isinstance(r, str)]
        all_step_rules.extend(rule_ids)
        tid = step.get("target_id")
        if tid:
            rules_by_target.setdefault(tid, []).extend(rule_ids)

    actions: list[dict[str, Any]] = []
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        if not bool(obj.get("attributes", {}).get("is_out_of_place", False)):
            continue

        oid = obj["id"]
        candidate_rules = rules_by_target.get(oid, []) or all_step_rules
        matched = [rule_to_card[r] for r in candidate_rules if r in rule_to_card]
        card = (
            max(matched, key=lambda c: _severity_rank(playbook, c["severity"]))
            if matched
            else min(cards, key=lambda c: _severity_rank(playbook, c["severity"]))
        )
        source_rule = next(
            (r for r in candidate_rules if r in rule_to_card and rule_to_card[r] is card),
            FALLBACK_SOURCE_RULE_ID,
        )

        actions.append(
            {
                "target_id": oid,
                "object_label": obj.get("label", oid),
                "severity": card["severity"],
                "severity_label": card["severity_label"],
                "action_code": card["action_code"],
                "action_label": card["action_label"],
                "primary_action": card["primary_action"],
                "follow_up": list(card.get("follow_up", [])),
                "prohibitions": list(card.get("prohibitions", [])),
                "source_rule_id": source_rule,
                "order": 0,
            }
        )

    actions.sort(key=lambda a: (-_severity_rank(playbook, a["severity"]), a["target_id"]))
    for idx, action in enumerate(actions):
        action["order"] = idx
    return actions


def attach_anomaly_actions(
    plan: dict[str, Any], playbook: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Return a shallow-copied plan with freshly derived anomaly_actions attached."""
    if playbook is None:
        playbook = load_anomaly_playbook()
    enriched = dict(plan)
    enriched["anomaly_actions"] = derive_anomaly_actions(plan, playbook)
    return enriched
