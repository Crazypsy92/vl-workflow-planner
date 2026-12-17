#!/usr/bin/env python
"""规则库一键入库工具：校验 → 追加到 sop_long_kb.json → 重建本地检索索引。

用法：
    # 追加新规则（--input 支持 {"rules": [...]} 或裸数组）
    python scripts/ingest_rules.py --input rules/custom_rules.example.json

    # 只校验现有规则库并重建索引
    python scripts/ingest_rules.py --rebuild-only

    # 只校验、不落盘、不重建（CI/预检用）
    python scripts/ingest_rules.py --input xxx.rules.json --dry-run

约束：
    * 校验失败一律不写库、不重建索引，非零退出；
    * 不引入 OCR / PDF 解析依赖，原始资料提炼流程见 rules/raw_sources/README.md；
    * 索引重建复用 src/retriever.py 的 BM25 / FAISS / Hybrid 实现，不重复实现检索逻辑。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

DEFAULT_KB = ROOT_DIR / "rules" / "sop_long_kb.json"
DEFAULT_CONFIG = ROOT_DIR / "config" / "model_config.yaml"

# Scene enum: two visual scenes + general + an optional user-defined policy domain.
# custom_policy is isolated from planning scenes unless a user opts in.
SCENE_ENUM: tuple[str, ...] = ("workstation", "meeting_table", "general", "custom_policy")
LEGACY_DOMAINS: tuple[str, ...] = (
    "office_desk",
    "liquid_fragile_safety",
    "sharp_hazard_safety",
    "confidential_cable_mgmt",
    "dining_conflict_arbitration",
    "drink_tea_zone",
)
KNOWN_DOMAINS: tuple[str, ...] = SCENE_ENUM + LEGACY_DOMAINS
PRIORITY_ENUM: tuple[str, ...] = ("high", "normal", "mandatory_safety")
ACTION_SKILLS: tuple[str, ...] = (
    "pick_and_place",
    "upright_move",
    "group_organize",
    "wipe_surface",
    "ask_human",
)
TARGET_ZONES: tuple[str, ...] = (
    "drink_zone",
    "stationery_zone",
    "digital_zone",
    "book_zone",
    "trash_zone",
    "human_confirm_zone",
    "clear_out_zone",
    "other_zone",
)

REQUIRED_FIELDS: tuple[str, ...] = ("domain", "priority", "keywords", "title", "content")
OPTIONAL_FIELDS: tuple[str, ...] = (
    "rule_id",
    "scene",
    "source",
    "action_skill",
    "target_zone",
    "action_steps",
)
ALLOWED_FIELDS: frozenset[str] = frozenset(REQUIRED_FIELDS + OPTIONAL_FIELDS)

RULE_ID_RE = re.compile(r"^R-(\d{2,})$")
DESC_COUNT_RE = re.compile(r"（\s*\d+\s*条")

# 索引重建后的冒烟查询（验证新规则确实进入检索空间）
SMOKE_QUERY = "工位桌面有玩偶、零食和手机"
SMOKE_TOP_K = 8


class IngestError(RuntimeError):
    """校验或入库过程中的致命错误。"""


# --------------------------------------------------------------------------- #
# 基础读写
# --------------------------------------------------------------------------- #
def load_kb(kb_path: Path) -> dict[str, Any]:
    data = json.loads(Path(kb_path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("rules"), list):
        raise IngestError(f"{kb_path} 不是合法的规则库（缺少 rules 数组）")
    return data


def dump_kb(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def _indent_block(rule: dict[str, Any], spaces: int = 4) -> str:
    block = json.dumps(rule, ensure_ascii=False, indent=2)
    pad = " " * spaces
    return "\n".join(pad + line for line in block.splitlines())


def _update_desc_count(text: str, total: int) -> str:
    return DESC_COUNT_RE.sub(f"（{total} 条", text, count=1)


def splice_rules_text(text: str, new_rules: list[dict[str, Any]], total: int) -> str | None:
    """在原有文本上原地追加规则，保留文件既有的混合排版（避免全库重排噪音）。

    返回 None 表示锚点不匹配，调用方应回退到整体重新序列化。
    """
    if not new_rules:
        return _update_desc_count(text, total)
    marker = '\n  ],\n  "anomaly_playbook"'
    if marker not in text or not text.rstrip().endswith("}"):
        return None
    idx = text.index(marker)
    blocks = ",\n".join(_indent_block(r) for r in new_rules)
    spliced = text[:idx] + ",\n" + blocks + text[idx:]
    return _update_desc_count(spliced, total)


def save_kb(kb_path: Path, data: dict[str, Any], new_rules: list[dict[str, Any]] | None = None) -> str:
    """写回规则库；能原地拼接就拼接，并用 json 往返校验兜底。返回最终写入模式。"""
    kb_path = Path(kb_path)
    expected = json.loads(json.dumps(data, ensure_ascii=False))
    mode = "reserialized"
    text = dump_kb(expected)
    if new_rules:
        original = kb_path.read_text(encoding="utf-8")
        candidate = splice_rules_text(original, new_rules, len(expected["rules"]))
        if candidate is not None:
            try:
                if json.loads(candidate) == expected:
                    text, mode = candidate, "spliced"
            except json.JSONDecodeError:
                pass
    kb_path.write_text(text, encoding="utf-8")
    return mode


def extract_payload_rules(payload: Any) -> tuple[list[Any], list[dict[str, Any]]]:
    """从 --input 文件内容里取出待入库规则数组，并返回顶层告警。"""
    warnings: list[dict[str, Any]] = []
    if isinstance(payload, list):
        return payload, warnings
    if isinstance(payload, dict):
        meta_keys = {"source_notice", "notice_title", "extracted_at", "extracted_note", "description"}
        for key in payload:
            if key != "rules" and key not in meta_keys:
                warnings.append(_issue("warning", None, key, f"未知的顶层字段 {key!r}，已忽略"))
        if "source_notice" in payload:
            src = payload["source_notice"]
            if isinstance(src, str) and not (ROOT_DIR / src).exists():
                warnings.append(
                    _issue("warning", None, "source_notice", f"原始通知 {src} 不存在，请确认归档路径")
                )
        rules = payload.get("rules")
        if not isinstance(rules, list):
            raise IngestError("--input 文件的 rules 字段缺失或不是数组")
        return rules, warnings
    raise IngestError("--input 文件必须是 JSON 对象（含 rules 数组）或 JSON 数组")


def _issue(level: str, index: int | None, field: str, message: str) -> dict[str, Any]:
    return {"level": level, "index": index, "field": field, "message": message}


# --------------------------------------------------------------------------- #
# 校验
# --------------------------------------------------------------------------- #
def existing_rule_ids(kb_data: dict[str, Any]) -> list[str]:
    return [str(r.get("rule_id", "")) for r in kb_data.get("rules", []) if isinstance(r, dict)]


def next_rule_number(used: set[str]) -> int:
    numbers = [int(m.group(1)) for m in (RULE_ID_RE.match(i) for i in used) if m]
    return (max(numbers) + 1) if numbers else 1


def _format_rule_id(number: int) -> str:
    return f"R-{number:02d}"


def validate_batch(
    raw_rules: list[Any],
    existing_ids: list[str],
    renumber_on_conflict: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """逐条校验并规范化待入库规则。

    返回 (normalized_rules, issues)。issues 中 level=="error" 表示该批数据不可入库。
    """
    issues: list[dict[str, Any]] = []
    normalized: list[dict[str, Any]] = []
    existing = set(existing_ids)
    assigned: set[str] = set()
    next_num = next_rule_number(existing)

    for idx, raw in enumerate(raw_rules):
        if not isinstance(raw, dict):
            issues.append(_issue("error", idx, "-", "规则条目必须是 JSON 对象"))
            continue

        for key in raw:
            if key not in ALLOWED_FIELDS:
                issues.append(_issue("warning", idx, key, f"未知字段 {key!r}，不会写入规则库"))

        before = len([i for i in issues if i["level"] == "error" and i["index"] == idx])

        # --- 场景域：domain 与 scene 互为别名，写两个则必须一致 ---
        domain = raw.get("domain")
        scene = raw.get("scene")
        if scene is not None:
            if not isinstance(scene, str) or scene not in SCENE_ENUM:
                issues.append(
                    _issue("error", idx, "scene", f"scene 非法枚举 {scene!r}，允许值：{list(SCENE_ENUM)}")
                )
        if domain is not None and (not isinstance(domain, str) or not domain.strip()):
            issues.append(_issue("error", idx, "domain", "domain 必须是非空字符串"))
        if domain is None and scene is None:
            issues.append(_issue("error", idx, "domain", "缺少 domain/scene 场景字段"))
        elif domain is not None and isinstance(domain, str):
            if scene is not None and isinstance(scene, str) and domain != scene:
                issues.append(
                    _issue("error", idx, "domain", f"domain={domain!r} 与 scene={scene!r} 不一致")
                )
            if domain not in KNOWN_DOMAINS:
                issues.append(
                    _issue(
                        "error",
                        idx,
                        "domain",
                        f"domain 非法枚举 {domain!r}，允许值：{list(KNOWN_DOMAINS)}",
                    )
                )

        # --- priority ---
        priority = raw.get("priority")
        if priority is None:
            issues.append(_issue("error", idx, "priority", "缺少必填字段 priority"))
        elif not isinstance(priority, str) or priority not in PRIORITY_ENUM:
            issues.append(
                _issue("error", idx, "priority", f"priority 非法枚举 {priority!r}，允许值：{list(PRIORITY_ENUM)}")
            )

        # --- keywords ---
        keywords = raw.get("keywords")
        if not isinstance(keywords, list) or not keywords:
            issues.append(_issue("error", idx, "keywords", "keywords 必须是非空数组"))
        else:
            bad = [k for k in keywords if not isinstance(k, str) or not k.strip()]
            if bad:
                issues.append(_issue("error", idx, "keywords", f"keywords 含非法元素：{bad[:3]}"))
            else:
                dup_kw = sorted({k for k in keywords if keywords.count(k) > 1})
                if dup_kw:
                    issues.append(_issue("warning", idx, "keywords", f"重复关键词已保留一份：{dup_kw}"))

        # --- title / content ---
        title = raw.get("title")
        if not isinstance(title, str) or not title.strip():
            issues.append(_issue("error", idx, "title", "缺少必填字段 title（非空字符串）"))
        elif len(title) > 60:
            issues.append(_issue("warning", idx, "title", f"title 过长（{len(title)} 字）"))

        content = raw.get("content")
        if not isinstance(content, str) or not content.strip():
            issues.append(_issue("error", idx, "content", "缺少必填字段 content（非空字符串）"))
        elif len(content) < 10:
            issues.append(_issue("warning", idx, "content", f"content 过短（{len(content)} 字），召回质量可能不足"))

        # --- source（可选，追溯原始通知） ---
        source = raw.get("source")
        if source is not None:
            if not isinstance(source, str) or not source.strip():
                issues.append(_issue("error", idx, "source", "source 必须是非空字符串（相对项目根目录）"))
            elif not (ROOT_DIR / source).exists():
                issues.append(_issue("warning", idx, "source", f"source 指向的原始文件不存在：{source}"))

        # --- 可执行处置字段（可选，用于把视觉现场条款落到 steps） ---
        action_skill = raw.get("action_skill")
        if action_skill is not None:
            if not isinstance(action_skill, str) or action_skill not in ACTION_SKILLS:
                issues.append(
                    _issue(
                        "warning",
                        idx,
                        "action_skill",
                        f"action_skill 不在枚举内：{action_skill!r}，允许值：{list(ACTION_SKILLS)}",
                    )
                )
        target_zone = raw.get("target_zone")
        if target_zone is not None:
            if not isinstance(target_zone, str) or target_zone not in TARGET_ZONES:
                issues.append(
                    _issue(
                        "warning",
                        idx,
                        "target_zone",
                        f"target_zone 不在枚举内：{target_zone!r}，允许值：{list(TARGET_ZONES)}",
                    )
                )
        action_steps = raw.get("action_steps")
        normalized_steps: list[str] | None = None
        if action_steps is not None:
            if isinstance(action_steps, str) and action_steps.strip():
                normalized_steps = [action_steps.strip()]
            elif isinstance(action_steps, list) and action_steps and all(
                isinstance(s, str) and s.strip() for s in action_steps
            ):
                normalized_steps = [s.strip() for s in action_steps]
            else:
                issues.append(
                    _issue(
                        "warning",
                        idx,
                        "action_steps",
                        "action_steps 必须是字符串或非空字符串数组",
                    )
                )

        # --- rule_id：缺省自动顺延；冲突默认报错（可显式顺延）；批内重复一律报错 ---
        rule_id = raw.get("rule_id")
        resolved_id: str | None = None
        if rule_id is None or (isinstance(rule_id, str) and not rule_id.strip()):
            while _format_rule_id(next_num) in existing or _format_rule_id(next_num) in assigned:
                next_num += 1
            resolved_id = _format_rule_id(next_num)
            next_num += 1
            issues.append(_issue("info", idx, "rule_id", f"未指定 rule_id，自动顺延分配 {resolved_id}"))
        elif not isinstance(rule_id, str) or not RULE_ID_RE.match(rule_id.strip()):
            issues.append(_issue("error", idx, "rule_id", f"rule_id 格式非法 {rule_id!r}，应为 R-<数字>"))
        else:
            candidate = rule_id.strip()
            if candidate in assigned:
                issues.append(_issue("error", idx, "rule_id", f"批内重复 rule_id {candidate}"))
            elif candidate in existing:
                if renumber_on_conflict:
                    while (
                        _format_rule_id(next_num) in existing
                        or _format_rule_id(next_num) in assigned
                    ):
                        next_num += 1
                    resolved_id = _format_rule_id(next_num)
                    next_num += 1
                    issues.append(
                        _issue(
                            "warning",
                            idx,
                            "rule_id",
                            f"rule_id {candidate} 与现有规则冲突，已顺延为 {resolved_id}",
                        )
                    )
                else:
                    issues.append(
                        _issue(
                            "error",
                            idx,
                            "rule_id",
                            f"rule_id {candidate} 与现有规则库冲突（可用 --renumber-on-conflict 顺延）",
                        )
                    )
            else:
                resolved_id = candidate

        if resolved_id is not None:
            assigned.add(resolved_id)

        if len([i for i in issues if i["level"] == "error" and i["index"] == idx]) > before:
            continue  # 该条已有错误，不再产出规范化结果

        item: dict[str, Any] = {"rule_id": resolved_id, "domain": domain if domain is not None else scene}
        if scene is not None:
            item["scene"] = scene
        item["priority"] = priority
        item["keywords"] = list(keywords)
        item["title"] = title.strip()
        item["content"] = content.strip()
        if source is not None:
            item["source"] = source
        if action_skill is not None:
            item["action_skill"] = action_skill
        if target_zone is not None:
            item["target_zone"] = target_zone
        if normalized_steps is not None:
            item["action_steps"] = normalized_steps
        normalized.append(item)

    # 交叉校验：整库 scene/domain 一致性
    for idx, item in enumerate(normalized):
        if "scene" in item and item["scene"] != item["domain"]:
            issues.append(_issue("error", idx, "scene", "scene 与 domain 不一致"))

    return normalized, issues


def validate_existing_kb(kb_data: dict[str, Any]) -> list[dict[str, Any]]:
    """校验存量规则库：字段完整性 + 枚举合法性 + 编号唯一性 + 处置卡引用完整性。"""
    issues: list[dict[str, Any]] = []
    ids: list[str] = []
    for idx, rule in enumerate(kb_data.get("rules", [])):
        if not isinstance(rule, dict):
            issues.append(_issue("error", idx, "-", "存量规则条目不是对象"))
            continue
        rid = rule.get("rule_id")
        if not isinstance(rid, str) or not RULE_ID_RE.match(rid):
            issues.append(_issue("error", idx, "rule_id", f"存量规则 rule_id 非法：{rid!r}"))
        else:
            ids.append(rid)
        for field in REQUIRED_FIELDS:
            value = rule.get(field)
            if field == "keywords":
                if not isinstance(value, list) or not value:
                    issues.append(_issue("error", idx, "keywords", "存量规则 keywords 缺失或为空"))
            elif not isinstance(value, str) or not value.strip():
                issues.append(_issue("error", idx, field, f"存量规则缺少字段 {field}"))
        domain = rule.get("domain")
        if isinstance(domain, str) and domain not in KNOWN_DOMAINS:
            issues.append(
                _issue(
                    "warning",
                    idx,
                    "domain",
                    f"存量域 {domain!r} 不在登记枚举内（历史业务域，仅提示）",
                )
            )
        priority = rule.get("priority")
        if isinstance(priority, str) and priority not in PRIORITY_ENUM:
            issues.append(_issue("warning", idx, "priority", f"存量 priority {priority!r} 不在枚举内"))
        action_skill = rule.get("action_skill")
        if action_skill not in (None, "") and action_skill not in ACTION_SKILLS:
            issues.append(
                _issue("warning", idx, "action_skill", f"存量 action_skill {action_skill!r} 不在枚举内")
            )
        target_zone = rule.get("target_zone")
        if target_zone not in (None, "") and target_zone not in TARGET_ZONES:
            issues.append(
                _issue("warning", idx, "target_zone", f"存量 target_zone {target_zone!r} 不在枚举内")
            )

    dup = sorted({rid for rid in ids if ids.count(rid) > 1})
    if dup:
        issues.append(_issue("error", None, "rule_id", f"存量规则库存在重复编号：{dup}"))

    playbook = kb_data.get("anomaly_playbook") or {}
    known = set(ids)
    for card in playbook.get("cards", []) or []:
        for rid in card.get("trigger_rule_ids", []) or []:
            if rid not in known:
                issues.append(
                    _issue(
                        "warning",
                        None,
                        "anomaly_playbook",
                        f"处置卡 {card.get('severity')} 引用了不存在的规则 {rid}",
                    )
                )
        for rid in playbook.get("escalate_rule_ids", []) or []:
            if rid not in known:
                issues.append(_issue("warning", None, "anomaly_playbook", f"升级规则 {rid} 不存在"))
    return issues


def append_rules(kb_data: dict[str, Any], new_rules: list[dict[str, Any]]) -> dict[str, Any]:
    """把校验通过的规则追加到规则库，并同步 description 中的条数。"""
    for rule in new_rules:
        kb_data.setdefault("rules", []).append(rule)
    total = len(kb_data["rules"])
    desc = kb_data.get("description")
    if isinstance(desc, str) and DESC_COUNT_RE.search(desc):
        kb_data["description"] = DESC_COUNT_RE.sub(f"（{total} 条", desc)
    return kb_data


# --------------------------------------------------------------------------- #
# 索引重建
# --------------------------------------------------------------------------- #
def rebuild_index(
    kb_path: Path = DEFAULT_KB,
    config_path: Path = DEFAULT_CONFIG,
    index_dir: Path | None = None,
    retriever_type: str | None = None,
    smoke_query: str = SMOKE_QUERY,
) -> dict[str, Any]:
    """调用 src/retriever.py 的检索器强制重建 BM25 + FAISS 索引，并做一次召回冒烟。"""
    import yaml

    from src.retriever import (
        BM25Retriever,
        HybridRetriever,
        VectorRetriever,
        build_embedder_from_cfg,
    )

    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    rag_cfg = cfg.get("rag", {}) or {}
    mode = (retriever_type or rag_cfg.get("retriever_type", "hybrid")).lower()
    target_dir = Path(index_dir) if index_dir is not None else Path(rag_cfg.get("index_dir", "outputs/rag_index"))
    if not target_dir.is_absolute():
        target_dir = ROOT_DIR / target_dir

    if mode == "bm25":
        retriever = BM25Retriever(Path(kb_path), target_dir)
    elif mode == "vector":
        retriever = VectorRetriever(
            Path(kb_path), target_dir, embedder=build_embedder_from_cfg(rag_cfg.get("embedding", {}))
        )
    elif mode == "hybrid":
        retriever = HybridRetriever(
            Path(kb_path),
            target_dir,
            embedder=build_embedder_from_cfg(rag_cfg.get("embedding", {})),
            rrf_k=int(rag_cfg.get("rrf_k", 60)),
        )
    else:
        raise IngestError(f"未知 retriever_type：{mode}")

    retriever.build_index(force=True)
    hits = retriever.retrieve(smoke_query, top_k=SMOKE_TOP_K, include_mandatory=False)
    files = sorted(
        ({"name": p.name, "bytes": p.stat().st_size} for p in target_dir.glob("*") if p.is_file()),
        key=lambda x: x["name"],
    )
    return {
        "mode": mode,
        "index_dir": str(target_dir.relative_to(ROOT_DIR)) if target_dir.is_relative_to(ROOT_DIR) else str(target_dir),
        "rule_count": len(retriever.rules),
        "kb_hash": retriever.kb_hash,
        "index_files": files,
        "smoke_query": smoke_query,
        "smoke_hits": [{"rule_id": h.rule.rule_id, "title": h.rule.title, "rank": h.rank, "score": round(h.score, 6)} for h in hits],
        "built_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    }


def append_ingest_log(index_dir: Path | None, record: dict[str, Any]) -> Path:
    """把重建记录追加到 <index_dir>/ingest_log.jsonl。"""
    if index_dir is None:
        index_dir = ROOT_DIR / "outputs" / "rag_index"
    index_dir = Path(index_dir)
    if not index_dir.is_absolute():
        index_dir = ROOT_DIR / index_dir
    index_dir.mkdir(parents=True, exist_ok=True)
    log_path = index_dir / "ingest_log.jsonl"
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return log_path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ingest_rules.py",
        description="校验并入库 SOP 规则，随后重建本地 BM25/FAISS 检索索引",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", type=Path, help="待入库规则 JSON（含 rules 数组或裸数组）")
    src.add_argument("--rebuild-only", action="store_true", help="只校验现有规则库并重建索引")
    p.add_argument("--kb", type=Path, default=DEFAULT_KB, help=f"规则库路径（默认 {DEFAULT_KB.name}）")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="模型/检索配置（默认 config/model_config.yaml）")
    p.add_argument("--index-dir", type=Path, default=None, help="索引输出目录（默认取配置 rag.index_dir）")
    p.add_argument("--retriever-type", default=None, choices=["bm25", "vector", "hybrid"], help="覆盖配置中的检索器类型")
    p.add_argument("--renumber-on-conflict", action="store_true", help="rule_id 与现有编号冲突时自动顺延，而非报错")
    p.add_argument("--dry-run", action="store_true", help="只校验，不写库、不重建索引")
    p.add_argument("--no-rebuild", action="store_true", help="写库但不重建索引")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    kb_path = Path(args.kb)
    if not kb_path.is_absolute():
        kb_path = ROOT_DIR / kb_path
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT_DIR / config_path

    print(f"[ingest] 规则库：{kb_path}")
    kb_data = load_kb(kb_path)
    before_count = len(kb_data["rules"])
    existing_ids = existing_rule_ids(kb_data)
    print(f"[ingest] 现有规则：{before_count} 条")

    issues: list[dict[str, Any]] = list(validate_existing_kb(kb_data))
    new_rules: list[dict[str, Any]] = []

    if args.input:
        input_path = Path(args.input)
        if not input_path.is_absolute():
            input_path = ROOT_DIR / input_path
        if not input_path.exists():
            print(f"[ingest] 错误：--input 文件不存在：{input_path}", file=sys.stderr)
            return 2
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        raw_rules, payload_issues = extract_payload_rules(payload)
        issues.extend(payload_issues)
        new_rules, batch_issues = validate_batch(
            raw_rules, existing_ids, renumber_on_conflict=args.renumber_on_conflict
        )
        issues.extend(batch_issues)
        print(f"[ingest] 待入库：{len(raw_rules)} 条（校验通过 {len(new_rules)} 条）")
    else:
        print("[ingest] 模式：--rebuild-only（仅校验存量 + 重建索引）")

    errors = [i for i in issues if i["level"] == "error"]
    warnings = [i for i in issues if i["level"] == "warning"]
    infos = [i for i in issues if i["level"] == "info"]

    for item in errors:
        loc = f"#{item['index']}" if item["index"] is not None else "-"
        print(f"[ingest][ERROR] {loc} {item['field']}: {item['message']}", file=sys.stderr)
    for item in warnings:
        loc = f"#{item['index']}" if item["index"] is not None else "-"
        print(f"[ingest][WARN ] {loc} {item['field']}: {item['message']}", file=sys.stderr)
    for item in infos:
        loc = f"#{item['index']}" if item["index"] is not None else "-"
        print(f"[ingest][INFO ] {loc} {item['field']}: {item['message']}")

    if errors:
        print(f"[ingest] 校验失败：{len(errors)} 个错误，未写库、未重建索引", file=sys.stderr)
        return 2

    if args.dry_run:
        print(f"[ingest] dry-run：校验通过（{len(warnings)} 个告警），未写库、未重建索引")
        for rule in new_rules:
            print(f"  + {rule['rule_id']} [{rule['domain']}] {rule['title']}")
        return 0

    written = 0
    write_mode = "unchanged"
    if new_rules:
        append_rules(kb_data, new_rules)
        write_mode = save_kb(kb_path, kb_data, new_rules=new_rules)
        written = len(new_rules)
        print(f"[ingest] 已写入 {written} 条（{write_mode}），规则库现共 {len(kb_data['rules'])} 条")
        for rule in new_rules:
            print(f"  + {rule['rule_id']} [{rule['domain']}] {rule['title']}")
    else:
        print("[ingest] 无新增规则，规则库未变更")

    record: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "action": "ingest" if written else "rebuild",
        "input": str(Path(args.input)) if args.input else None,
        "kb_path": str(kb_path.name),
        "rules_before": before_count,
        "rules_added": written,
        "rules_after": len(kb_data["rules"]),
        "write_mode": write_mode,
        "new_rule_ids": [r["rule_id"] for r in new_rules],
        "errors": len(errors),
        "warnings": len(warnings),
    }

    if args.no_rebuild:
        record["index"] = "skipped(--no-rebuild)"
        print("[ingest] 已跳过索引重建（--no-rebuild），检索索引仍为旧版本")
    else:
        try:
            stats = rebuild_index(
                kb_path=kb_path,
                config_path=config_path,
                index_dir=args.index_dir,
                retriever_type=args.retriever_type,
            )
        except Exception as exc:  # noqa: BLE001 - 显式暴露重建失败原因
            print(f"[ingest] 索引重建失败：{type(exc).__name__}: {exc}", file=sys.stderr)
            record["index"] = f"failed:{type(exc).__name__}"
            record["error"] = str(exc)
            append_ingest_log(args.index_dir, record)
            return 3
        record["index"] = stats
        print(
            f"[ingest] 索引已重建：mode={stats['mode']} dir={stats['index_dir']} "
            f"rules={stats['rule_count']} kb_hash={stats['kb_hash']}"
        )
        for f in stats["index_files"]:
            print(f"        - {f['name']} ({f['bytes']} bytes)")
        print(f"[ingest] 冒烟查询「{stats['smoke_query']}」Top{SMOKE_TOP_K}：")
        for hit in stats["smoke_hits"]:
            print(f"        {hit['rank']}. {hit['rule_id']} {hit['title']} ({hit['score']})")

    log_path = append_ingest_log(args.index_dir, record)
    print(f"[ingest] 重建记录已追加：{log_path}")
    print(f"[ingest] 完成：{record['rules_before']} -> {record['rules_after']} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
