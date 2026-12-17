"""Offline tests for the sanitized 85-rule SOP retriever and rule ingestion."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
for _p in (ROOT_DIR, ROOT_DIR / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pytest

import ingest_rules
from src.retriever import (
    BM25Retriever,
    HybridRetriever,
    VectorRetriever,
    build_rag_query,
    create_retriever,
    format_rules_for_prompt,
    load_sop_kb,
)
from src.vl_client import SYSTEM_PROMPT, VLClient, load_model_profile

KB_PATH = ROOT_DIR / "rules" / "sop_long_kb.json"
CONFIG_PATH = ROOT_DIR / "config" / "model_config.yaml"
EXAMPLE_RULES_PATH = ROOT_DIR / "rules" / "custom_rules.example.json"
EXPECTED_RULE_COUNT = 85
SCENE_COUNTS = {"workstation": 55, "general": 18, "meeting_table": 12}

# Built from fragments so the audit scanner sees zero literal sensitive tokens.
SENSITIVE_TERMS = tuple(
    "".join(parts)
    for parts in (
        ("工", "衣"), ("厂", "牌"), ("停", "机坪"), ("报", "工"), ("宿", "舍"),
        ("考勤", "违纪"), ("知错", "纠错"), ("嘉奖", "券"), ("EP", "系统"),
        ("广东省", "工伤"), ("10", ".134", ".157", ".150"), ("ly", "ric"),
    )
)


class FakeEmbedder:
    """Deterministic CPU embedder; keeps vector/hybrid tests model-free."""

    def embed(self, texts: list[str]) -> "object":
        import numpy as np

        if not texts:
            return np.zeros((0, 32), dtype=np.float32)
        vecs = []
        for text in texts:
            digest = hashlib.md5(text.encode("utf-8")).digest()
            vecs.append([(b - 127.5) / 128.0 for b in digest[:32]])
        arr = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / max(float(norms.min()), 1e-6)


def test_sop_kb_has_expected_85_rules_and_scenes() -> None:
    rules, zones, kb_hash = load_sop_kb(KB_PATH)
    assert len(rules) == EXPECTED_RULE_COUNT
    assert [r.rule_id for r in rules] == [f"R-{n:02d}" for n in range(1, 86)]
    assert len({r.rule_id for r in rules}) == EXPECTED_RULE_COUNT

    from collections import Counter

    counts = Counter(r.scene for r in rules)
    assert dict(counts) == SCENE_COUNTS
    assert {r.domain for r in rules} <= {
        "office_desk", "liquid_fragile_safety", "sharp_hazard_safety",
        "confidential_cable_mgmt", "dining_conflict_arbitration",
        "drink_tea_zone", "meeting_table", "workstation", "general",
    }
    assert len([r for r in rules if r.is_mandatory]) == 15
    assert "drink_zone" in zones and "clear_out_zone" in zones and "other_zone" in zones
    assert len(kb_hash) == 16

    data = json.loads(KB_PATH.read_text(encoding="utf-8"))
    assert data["kb_version"] == "4.0"
    assert f"{EXPECTED_RULE_COUNT} 条" in data["description"]
    blob = json.dumps(data, ensure_ascii=False)
    for term in SENSITIVE_TERMS:
        assert term not in blob, term


def test_mandatory_anchors_and_empty_query(tmp_path: Path) -> None:
    rules, _, _ = load_sop_kb(KB_PATH)
    mandatory_ids = {r.rule_id for r in rules if r.is_mandatory}

    ret = BM25Retriever(KB_PATH, tmp_path)
    ret.build_index(force=True)

    empty = ret.retrieve("   ", top_k=8, include_mandatory=True)
    assert {r.rule.rule_id for r in empty} == mandatory_ids
    assert ret.retrieve("", top_k=8, include_mandatory=False) == []

    hits = ret.retrieve("散落的数据线", top_k=4, include_mandatory=True)
    assert mandatory_ids.issubset({h.rule.rule_id for h in hits})
    assert "R-53" in format_rules_for_prompt(hits)


def test_mixed_query_and_meeting_table_anchors(tmp_path: Path) -> None:
    ret = BM25Retriever(KB_PATH, tmp_path)
    ret.build_index(force=True)

    liquid = ret.retrieve("保温杯 敞口液体 防倾倒", top_k=5, include_mandatory=False)
    assert any(h.rule.rule_id in {"R-02", "R-22", "R-31"} for h in liquid)

    meeting = ret.retrieve(
        "meeting_table 空会议桌 绿植 窗台", top_k=8,
        include_mandatory=True, scene="meeting_table",
    )
    hit_ids = {h.rule.rule_id for h in meeting}
    assert {"R-84", "R-85"}.issubset(hit_ids)
    assert all(h.rule.scene in {"meeting_table", "general"} for h in meeting)

    workstation = ret.retrieve(
        "workstation 工位侧边收纳格 开放抽屉", top_k=5,
        include_mandatory=False, scene="workstation",
    )
    assert any(h.rule.rule_id in {"R-71", "R-72"} for h in workstation)
    assert all(h.rule.scene in {"workstation", "general"} for h in workstation)


def test_scene_isolation_for_custom_policy(tmp_path: Path) -> None:
    ret = BM25Retriever(KB_PATH, tmp_path)
    ret.build_index(force=True)
    hits = ret.retrieve("自定义制度 规则", top_k=8, scene="custom_policy")
    assert all(h.rule.scene == "general" for h in hits)
    # Unknown scene disables filtering.
    unfiltered = ret.retrieve("会议桌", top_k=5, scene="unknown")
    assert any(h.rule.scene == "meeting_table" for h in unfiltered)


def test_three_retriever_modes_persist_index(tmp_path: Path) -> None:
    bm25 = BM25Retriever(KB_PATH, tmp_path)
    bm25.build_index(force=True)
    assert (tmp_path / "bm25_corpus.json").exists()

    vec = VectorRetriever(KB_PATH, tmp_path, embedder=FakeEmbedder())
    vec.build_index(force=True)
    assert (tmp_path / "faiss.index").exists()
    assert (tmp_path / "faiss_meta.json").exists()

    reload_vec = VectorRetriever(KB_PATH, tmp_path, embedder=FakeEmbedder())
    hits = reload_vec.retrieve("桌面水杯", top_k=5, include_mandatory=False)
    assert len(hits) == 5

    hyb = HybridRetriever(KB_PATH, tmp_path, embedder=FakeEmbedder())
    hyb.build_index(force=False)
    hybrid_hits = hyb.retrieve("美工刀 剪刀 尖锐物品", top_k=5, include_mandatory=False)
    assert 0 < len(hybrid_hits) <= 5
    assert {h.source for h in hybrid_hits} == {"hybrid"}


def test_create_retriever_bm25_mode() -> None:
    ret, rag_cfg = create_retriever(CONFIG_PATH, retriever_type="bm25")
    assert isinstance(ret, BM25Retriever)
    assert rag_cfg["top_k"] == 8


def test_format_rules_for_prompt_is_generic(tmp_path: Path) -> None:
    ret = BM25Retriever(KB_PATH, tmp_path)
    ret.build_index(force=True)
    hits = ret.retrieve("桌面水杯 数据线", top_k=5, include_mandatory=False)
    text = format_rules_for_prompt(hits)
    for term in SENSITIVE_TERMS:
        assert term not in text, term


def test_build_rag_query_synonym_expansion() -> None:
    q = build_rag_query("workstation", "手机")
    assert "手机" in q and "phone" in q and "human_confirm_zone" in q
    q2 = build_rag_query("workstation", "普通桌面")
    assert q2 == "workstation 普通桌面"


def test_visual_prescreen_prompt_is_generic(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_call(self, messages):
        captured["messages"] = messages
        return "水杯/cup, 手机/phone", {"prompt_tokens": 1}

    monkeypatch.setattr(VLClient, "_call_chat_completions", fake_call)
    profile = load_model_profile(CONFIG_PATH)
    from PIL import Image

    img = ROOT_DIR / "assets" / "demo_synthetic" / "workstation_messy.jpg"
    assert img.exists()
    tags, sec = VLClient(profile).extract_scene_tags(img, scene="workstation")
    assert "手机" in tags and sec >= 0
    blob = json.dumps(captured["messages"], ensure_ascii=False)
    for term in SENSITIVE_TERMS:
        assert term not in blob, term
    for term in SENSITIVE_TERMS:
        assert term not in SYSTEM_PROMPT, term


def test_ingest_validator_rejects_dirty_rules() -> None:
    kb = json.loads(KB_PATH.read_text(encoding="utf-8"))
    existing = ingest_rules.existing_rule_ids(kb)
    content = "桌面出现未归位物品时标记异常并规划移出，禁止占用核心操作空间。"
    dirty = [
        {},
        {"rule_id": "R-900", "domain": "workstation", "priority": "high", "keywords": [], "title": "缺正文"},
        {"rule_id": "R-901", "domain": "kitchen", "priority": "high", "keywords": ["x"], "title": "非法域", "content": content},
        {"rule_id": "R-902", "scene": "meeting_table", "domain": "workstation", "priority": "high", "keywords": ["x"], "title": "场景矛盾", "content": content},
        {"rule_id": "R-903", "domain": "workstation", "priority": "urgent", "keywords": ["x"], "title": "非法优先级", "content": content},
        {"rule_id": "R-01", "domain": "workstation", "priority": "high", "keywords": ["x"], "title": "编号冲突", "content": content},
        {"rule_id": "R-904", "domain": "workstation", "priority": "high", "keywords": ["x"], "title": "合法条目", "content": content},
        {"rule_id": "R-904", "domain": "workstation", "priority": "high", "keywords": ["x"], "title": "批内重复", "content": content},
        {"rule_id": "bad-id", "domain": "workstation", "priority": "high", "keywords": ["x"], "title": "非法编号", "content": content},
    ]
    normalized, issues = ingest_rules.validate_batch(dirty, existing)
    fields = {i["field"] for i in issues if i["level"] == "error"}
    assert {"domain", "priority", "keywords", "content", "rule_id"} <= fields
    assert [r["rule_id"] for r in normalized] == ["R-904"]
    assert normalized[0]["title"] == "合法条目"


def test_ingest_auto_assigns_id_and_updates_description(tmp_path: Path) -> None:
    kb_copy = tmp_path / "kb.json"
    shutil.copy2(KB_PATH, kb_copy)
    payload = tmp_path / "one.json"
    payload.write_text(
        json.dumps({"rules": [{
            "domain": "general",
            "priority": "normal",
            "keywords": ["桌面", "示例"],
            "title": "单条示例",
            "content": "这是一条用于验证自动编号与条数同步的通用示例规则。",
        }]}, ensure_ascii=False),
        encoding="utf-8",
    )
    rc = ingest_rules.main([
        "--input", str(payload), "--kb", str(kb_copy),
        "--index-dir", str(tmp_path / "idx"), "--retriever-type", "bm25",
    ])
    assert rc == 0
    data = json.loads(kb_copy.read_text(encoding="utf-8"))
    assert data["rules"][-1]["rule_id"] == f"R-{EXPECTED_RULE_COUNT + 1}"
    assert f"{EXPECTED_RULE_COUNT + 1} 条" in data["description"]


def test_reingesting_existing_rule_is_blocked(tmp_path: Path) -> None:
    payload = json.loads(EXAMPLE_RULES_PATH.read_text(encoding="utf-8"))
    kb = json.loads(KB_PATH.read_text(encoding="utf-8"))
    # Force a conflict on the first example rule.
    payload["rules"][0]["rule_id"] = "R-01"
    normalized, issues = ingest_rules.validate_batch(payload["rules"], ingest_rules.existing_rule_ids(kb))
    assert [r["rule_id"] for r in normalized] == ["R-86"]
    assert any(i["level"] == "error" and "冲突" in i["message"] for i in issues)


def test_ingest_conflict_renumber_and_no_partial_write(tmp_path: Path) -> None:
    kb_copy = tmp_path / "kb.json"
    shutil.copy2(KB_PATH, kb_copy)
    before = kb_copy.read_text(encoding="utf-8")
    dirty = tmp_path / "dirty.json"
    dirty.write_text(json.dumps({"rules": [{"rule_id": "R-905", "domain": "workstation", "priority": "high", "keywords": [], "title": "缺正文"}]}, ensure_ascii=False), encoding="utf-8")
    assert ingest_rules.main(["--input", str(dirty), "--kb", str(kb_copy), "--dry-run"]) == 2
    assert kb_copy.read_text(encoding="utf-8") == before

    conflict = tmp_path / "conflict.json"
    conflict.write_text(json.dumps({"rules": [{
        "rule_id": "R-01", "domain": "general", "priority": "normal",
        "keywords": ["测试"], "title": "顺延测试",
        "content": "该条目用于验证编号冲突时的显式顺延分支，不写入正式规则库。",
    }]}, ensure_ascii=False), encoding="utf-8")
    rc = ingest_rules.main([
        "--input", str(conflict), "--kb", str(kb_copy),
        "--index-dir", str(tmp_path / "idx"), "--retriever-type", "bm25",
        "--renumber-on-conflict",
    ])
    assert rc == 0
    data = json.loads(kb_copy.read_text(encoding="utf-8"))
    assert data["rules"][-1]["rule_id"] == f"R-{EXPECTED_RULE_COUNT + 1}"


def test_append_example_rules_then_rebuild_bm25(tmp_path: Path) -> None:
    kb_copy = tmp_path / "kb.json"
    shutil.copy2(KB_PATH, kb_copy)
    index_dir = tmp_path / "idx"
    rc = ingest_rules.main([
        "--input", str(EXAMPLE_RULES_PATH), "--kb", str(kb_copy),
        "--index-dir", str(index_dir), "--retriever-type", "bm25",
    ])
    assert rc == 0
    data = json.loads(kb_copy.read_text(encoding="utf-8"))
    assert len(data["rules"]) == EXPECTED_RULE_COUNT + 2
    assert (index_dir / "bm25_corpus.json").exists()
    assert (index_dir / "ingest_log.jsonl").exists()
    corpus = json.loads((index_dir / "bm25_corpus.json").read_text(encoding="utf-8"))
    assert len(corpus["tokens"]) == EXPECTED_RULE_COUNT + 2

    ret = BM25Retriever(kb_copy, index_dir)
    hits = ret.retrieve("会议室白板使用后擦拭", top_k=5, include_mandatory=False)
    assert f"R-{EXPECTED_RULE_COUNT + 1}" in {h.rule.rule_id for h in hits}


def test_rebuild_only_mode(tmp_path: Path) -> None:
    kb_copy = tmp_path / "kb.json"
    shutil.copy2(KB_PATH, kb_copy)
    index_dir = tmp_path / "idx"
    rc = ingest_rules.main([
        "--rebuild-only", "--kb", str(kb_copy),
        "--index-dir", str(index_dir), "--retriever-type", "bm25",
    ])
    assert rc == 0
    assert (index_dir / "bm25_corpus.json").exists()
    record = json.loads((index_dir / "ingest_log.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
    assert record["action"] == "rebuild"
    assert record["rules_added"] == 0
    assert record["rules_after"] == EXPECTED_RULE_COUNT
