"""Pluggable SOP rule retrievers: BM25, FAISS Vector, and RRF Hybrid."""

from __future__ import annotations

import hashlib
import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jieba
import numpy as np
import requests
import yaml
from rank_bm25 import BM25Okapi

jieba.setLogLevel(20)

ROOT_DIR = Path(__file__).resolve().parent.parent
PLANNING_SCENES: tuple[str, ...] = ("workstation", "meeting_table", "custom_policy")


def _require_faiss() -> Any:
    """Import FAISS lazily so the default BM25 mode needs no vector extras."""
    try:
        import faiss  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - depends on optional extras
        raise ImportError(
            "Vector/hybrid retrieval requires the optional 'faiss-cpu' package. "
            "Install it or keep rag.retriever_type at 'bm25'."
        ) from exc
    return faiss


@dataclass
class RuleItem:
    rule_id: str
    domain: str
    priority: str
    keywords: list[str]
    title: str
    content: str
    scene: str = "general"
    action_skill: str = ""
    target_zone: str = ""
    action_steps: tuple[str, ...] = ()
    source: str = ""

    @property
    def is_mandatory(self) -> bool:
        return self.priority == "mandatory_safety"

    def to_index_text(self) -> str:
        kw = " ".join(self.keywords)
        action = " ".join(
            part
            for part in (self.action_skill, self.target_zone, " ".join(self.action_steps))
            if part
        )
        return f"{self.rule_id} {self.domain} {self.scene} {self.title} {kw} {self.content} {action}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "domain": self.domain,
            "priority": self.priority,
            "keywords": self.keywords,
            "title": self.title,
            "content": self.content,
            "scene": self.scene,
            "action_skill": self.action_skill,
            "target_zone": self.target_zone,
            "action_steps": list(self.action_steps),
            "source": self.source,
        }


@dataclass
class RetrievalResult:
    rule: RuleItem
    score: float
    source: str  # bm25 | vector | hybrid | mandatory_anchor
    rank: int = 0


def load_sop_kb(kb_path: Path) -> tuple[list[RuleItem], list[str], str]:
    """Load rules from sop_long_kb.json and return (rules, target_zones, sha256)."""
    raw_bytes = kb_path.read_bytes()
    kb_hash = hashlib.sha256(raw_bytes).hexdigest()[:16]
    data = json.loads(raw_bytes.decode("utf-8"))
    rules = []
    for r in data.get("rules", []):
        raw_steps = r.get("action_steps") or []
        if isinstance(raw_steps, str):
            raw_steps = [raw_steps]
        rules.append(
            RuleItem(
                rule_id=r["rule_id"],
                domain=r["domain"],
                priority=r.get("priority", "normal"),
                keywords=list(r.get("keywords", [])),
                title=r["title"],
                content=r["content"],
                # Rules without an explicit scene fall back to the general pool.
                scene=r.get("scene") or "general",
                action_skill=str(r.get("action_skill") or ""),
                target_zone=str(r.get("target_zone") or ""),
                action_steps=tuple(str(step) for step in raw_steps if str(step).strip()),
                source=str(r.get("source") or ""),
            )
        )
    zones = list(data.get("target_zones", []))
    return rules, zones, kb_hash


def tokenize_mixed(text: str) -> list[str]:
    """Tokenize Chinese + English mixed text for BM25."""
    if not text or not text.strip():
        return []
    tokens: list[str] = []
    for seg in jieba.lcut_for_search(text.lower()):
        s = seg.strip()
        if not s or re.fullmatch(r"[\W_]+", s):
            continue
        tokens.append(s)
    # Also extract full alphanumeric identifiers like R-02, keep_upright, wine glass
    for en in re.findall(r"[a-z0-9_]+(?:-[a-z0-9_]+)*", text.lower()):
        if en not in tokens:
            tokens.append(en)
    return tokens


class BaseEmbedder(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalized float32 embeddings of shape (N, D)."""


class LocalOnnxEmbedder(BaseEmbedder):
    """CPU ONNX embedder using local Xenova/bge-small-zh-v1.5."""

    def __init__(
        self,
        model_dir: Path,
        onnx_file: str = "onnx/model_quantized.onnx",
        max_length: int = 192,
    ) -> None:
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
            from tokenizers import Tokenizer  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - depends on optional extras
            raise ImportError(
                "Local ONNX embedding requires 'onnxruntime' and 'tokenizers'. "
                "Install the optional vector extras or use rag.retriever_type='bm25'."
            ) from exc
        tok_path = model_dir / "tokenizer.json"
        onnx_path = model_dir / onnx_file
        if not tok_path.exists() or not onnx_path.exists():
            raise FileNotFoundError(f"ONNX embedder files not found under {model_dir}")
        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]", length=max_length)
        self.tokenizer.enable_truncation(max_length=max_length)
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 512), dtype=np.float32)
        encs = self.tokenizer.encode_batch(texts)
        input_ids = np.array([e.ids for e in encs], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        feed: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self.input_names:
            feed["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)
        out = self.session.run(None, feed)[0]
        cls_vec = out[:, 0, :]
        norms = np.linalg.norm(cls_vec, axis=1, keepdims=True)
        return (cls_vec / np.clip(norms, 1e-12, None)).astype(np.float32)


class OllamaEmbedder(BaseEmbedder):
    """HTTP /api/embed client for local Ollama embedding models."""

    def __init__(self, base_url: str, model: str, timeout_sec: int = 30) -> None:
        self.url = f"{base_url.rstrip('/')}/api/embed"
        self.model = model
        self.timeout_sec = timeout_sec
        self.session = requests.Session()
        self.session.trust_env = False

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        resp = self.session.post(
            self.url,
            json={"model": self.model, "input": texts},
            timeout=self.timeout_sec,
        )
        resp.raise_for_status()
        embs = np.array(resp.json()["embeddings"], dtype=np.float32)
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        return (embs / np.clip(norms, 1e-12, None)).astype(np.float32)


class RuleRetriever(ABC):
    """Abstract pluggable retriever interface for SOP rules."""

    def __init__(self, kb_path: Path, index_dir: Path) -> None:
        self.kb_path = Path(kb_path)
        self.index_dir = Path(index_dir)
        self.rules, self.target_zones, self.kb_hash = load_sop_kb(self.kb_path)

    @abstractmethod
    def build_index(self, force: bool = False) -> None:
        """Build and persist retrieval index to self.index_dir."""

    @abstractmethod
    def _score_query(
        self,
        query: str,
        top_k: int,
        allowed_indices: set[int] | None = None,
    ) -> list[RetrievalResult]:
        """Return top_k scored RetrievalResult items without mandatory injection."""

    def _allowed_indices(self, scene: str | None) -> set[int] | None:
        """Scene isolation: planning scenes only see their own + general rules."""
        if scene not in PLANNING_SCENES:
            return None
        allowed_scenes = {scene, "general"}
        return {idx for idx, rule in enumerate(self.rules) if rule.scene in allowed_scenes}

    def _inject_mandatory(
        self,
        ranked: list[RetrievalResult],
        include_mandatory: bool,
        allowed_indices: set[int] | None = None,
    ) -> list[RetrievalResult]:
        if not include_mandatory:
            return ranked
        seen_ids = {r.rule.rule_id for r in ranked}
        injected = list(ranked)
        for idx, rule in enumerate(self.rules):
            if allowed_indices is not None and idx not in allowed_indices:
                continue
            if rule.is_mandatory and rule.rule_id not in seen_ids:
                injected.append(
                    RetrievalResult(
                        rule=rule,
                        score=0.0,
                        source="mandatory_anchor",
                        rank=len(injected) + 1,
                    )
                )
        return injected

    def retrieve(
        self,
        query: str,
        top_k: int = 8,
        include_mandatory: bool = True,
        scene: str | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve relevant rules for query, optionally appending mandatory_safety anchors.

        Args:
            scene: When ``workstation``, ``meeting_table`` or ``custom_policy``,
                only rules whose scene is the current scene or ``general`` are
                eligible. Any other scene value disables scene filtering.
        """
        allowed_indices = self._allowed_indices(scene)
        if not query or not query.strip():
            return self._inject_mandatory([], include_mandatory, allowed_indices)
        ranked = self._score_query(
            query.strip(), top_k=top_k, allowed_indices=allowed_indices
        )
        return self._inject_mandatory(ranked, include_mandatory, allowed_indices)


class BM25Retriever(RuleRetriever):
    """Pure-CPU lexical retriever using jieba + BM25Okapi."""

    def __init__(self, kb_path: Path, index_dir: Path) -> None:
        super().__init__(kb_path, index_dir)
        self.bm25: BM25Okapi | None = None
        self.corpus_tokens: list[list[str]] = []

    def build_index(self, force: bool = False) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        cache_path = self.index_dir / "bm25_corpus.json"
        if not force and cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("kb_hash") == self.kb_hash and len(cached.get("tokens", [])) == len(self.rules):
                self.corpus_tokens = cached["tokens"]
                self.bm25 = BM25Okapi(self.corpus_tokens)
                return

        self.corpus_tokens = [tokenize_mixed(r.to_index_text()) for r in self.rules]
        self.bm25 = BM25Okapi(self.corpus_tokens)
        cache_path.write_text(
            json.dumps({"kb_hash": self.kb_hash, "tokens": self.corpus_tokens}, ensure_ascii=False),
            encoding="utf-8",
        )

    def _ensure_loaded(self) -> None:
        if self.bm25 is None:
            self.build_index(force=False)

    def _score_query(
        self,
        query: str,
        top_k: int,
        allowed_indices: set[int] | None = None,
    ) -> list[RetrievalResult]:
        if top_k <= 0:
            return []
        self._ensure_loaded()
        assert self.bm25 is not None
        q_tokens = tokenize_mixed(query)
        if not q_tokens:
            return []
        scores = self.bm25.get_scores(q_tokens)
        candidates = (
            sorted(allowed_indices) if allowed_indices is not None else list(range(len(self.rules)))
        )
        order = sorted(candidates, key=lambda idx: -float(scores[idx]))[:top_k]
        results: list[RetrievalResult] = []
        for rank_idx, idx in enumerate(order, start=1):
            results.append(
                RetrievalResult(
                    rule=self.rules[int(idx)],
                    score=float(scores[int(idx)]),
                    source="bm25",
                    rank=rank_idx,
                )
            )
        return results


class VectorRetriever(RuleRetriever):
    """Dense semantic retriever backed by persisted local FAISS IndexFlatIP."""

    def __init__(self, kb_path: Path, index_dir: Path, embedder: BaseEmbedder) -> None:
        super().__init__(kb_path, index_dir)
        self.embedder = embedder
        self.index: Any = None

    def build_index(self, force: bool = False) -> None:
        faiss = _require_faiss()
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss_path = self.index_dir / "faiss.index"
        meta_path = self.index_dir / "faiss_meta.json"

        if not force and faiss_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("kb_hash") == self.kb_hash and meta.get("count") == len(self.rules):
                self.index = faiss.read_index(str(faiss_path))
                return

        texts = [r.to_index_text() for r in self.rules]
        vecs = self.embedder.embed(texts)
        dim = int(vecs.shape[1])
        index = faiss.IndexFlatIP(dim)
        index.add(vecs)
        faiss.write_index(index, str(faiss_path))
        meta_path.write_text(
            json.dumps(
                {
                    "kb_hash": self.kb_hash,
                    "count": len(self.rules),
                    "dim": dim,
                    "rule_ids": [r.rule_id for r in self.rules],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        self.index = index

    def _ensure_loaded(self) -> None:
        if self.index is None:
            self.build_index(force=False)

    def _score_query(
        self,
        query: str,
        top_k: int,
        allowed_indices: set[int] | None = None,
    ) -> list[RetrievalResult]:
        if top_k <= 0:
            return []
        self._ensure_loaded()
        assert self.index is not None
        q_vec = self.embedder.embed([query])
        k = len(self.rules) if allowed_indices is not None else min(top_k, len(self.rules))
        scores, indices = self.index.search(q_vec, k)
        results: list[RetrievalResult] = []
        for sc, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            idx_int = int(idx)
            if allowed_indices is not None and idx_int not in allowed_indices:
                continue
            results.append(
                RetrievalResult(
                    rule=self.rules[idx_int],
                    score=float(sc),
                    source="vector",
                    rank=len(results) + 1,
                )
            )
            if len(results) >= top_k:
                break
        return results


class HybridRetriever(RuleRetriever):
    """Reciprocal Rank Fusion (RRF) combining BM25Retriever and VectorRetriever."""

    def __init__(
        self,
        kb_path: Path,
        index_dir: Path,
        embedder: BaseEmbedder,
        rrf_k: int = 60,
    ) -> None:
        super().__init__(kb_path, index_dir)
        self.bm25 = BM25Retriever(kb_path, index_dir)
        self.vector = VectorRetriever(kb_path, index_dir, embedder=embedder)
        self.rrf_k = rrf_k
        self._rule_by_id = {r.rule_id: r for r in self.rules}

    def build_index(self, force: bool = False) -> None:
        self.bm25.build_index(force=force)
        self.vector.build_index(force=force)

    def _score_query(
        self,
        query: str,
        top_k: int,
        allowed_indices: set[int] | None = None,
    ) -> list[RetrievalResult]:
        if top_k <= 0:
            return []
        if allowed_indices is None:
            pool_k = min(len(self.rules), max(top_k * 3, 20))
        else:
            pool_k = len(allowed_indices)
        bm25_hits = self.bm25._score_query(
            query, top_k=pool_k, allowed_indices=allowed_indices
        )
        vec_hits = self.vector._score_query(
            query, top_k=pool_k, allowed_indices=allowed_indices
        )

        rrf_scores: dict[str, float] = {}
        for item in bm25_hits:
            rid = item.rule.rule_id
            rrf_scores[rid] = rrf_scores.get(rid, 0.0) + 1.0 / (self.rrf_k + item.rank)
        for item in vec_hits:
            rid = item.rule.rule_id
            rrf_scores[rid] = rrf_scores.get(rid, 0.0) + 1.0 / (self.rrf_k + item.rank)

        sorted_ids = sorted(rrf_scores.keys(), key=lambda rid: -rrf_scores[rid])[:top_k]
        return [
            RetrievalResult(
                rule=self._rule_by_id[rid],
                score=float(rrf_scores[rid]),
                source="hybrid",
                rank=rank_idx,
            )
            for rank_idx, rid in enumerate(sorted_ids, start=1)
        ]


def build_embedder_from_cfg(emb_cfg: dict[str, Any]) -> BaseEmbedder:
    provider = emb_cfg.get("provider", "local_onnx")
    if provider == "local_onnx":
        model_dir = Path(emb_cfg["model_dir"])
        if not model_dir.is_absolute():
            model_dir = ROOT_DIR / model_dir
        return LocalOnnxEmbedder(
            model_dir=model_dir,
            onnx_file=emb_cfg.get("onnx_file", "onnx/model_quantized.onnx"),
            max_length=int(emb_cfg.get("max_length", 192)),
        )
    if provider == "ollama":
        return OllamaEmbedder(
            base_url=emb_cfg.get("ollama_base_url", "http://127.0.0.1:11434"),
            model=emb_cfg.get("ollama_model", "bge-m3"),
        )
    raise ValueError(f"Unsupported embedding provider: {provider}")


def create_retriever(
    config_path: Path = ROOT_DIR / "config" / "model_config.yaml",
    retriever_type: str | None = None,
) -> tuple[RuleRetriever, dict[str, Any]]:
    """Instantiate configured RuleRetriever from config/model_config.yaml."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    rag_cfg = cfg.get("rag", {})
    mode = (retriever_type or rag_cfg.get("retriever_type", "hybrid")).lower()

    kb_path = Path(rag_cfg.get("kb_path", "rules/sop_long_kb.json"))
    if not kb_path.is_absolute():
        kb_path = ROOT_DIR / kb_path
    index_dir = Path(rag_cfg.get("index_dir", "outputs/rag_index"))
    if not index_dir.is_absolute():
        index_dir = ROOT_DIR / index_dir

    if mode == "bm25":
        return BM25Retriever(kb_path, index_dir), rag_cfg
    embedder = build_embedder_from_cfg(rag_cfg.get("embedding", {}))
    if mode == "vector":
        return VectorRetriever(kb_path, index_dir, embedder=embedder), rag_cfg
    if mode == "hybrid":
        return HybridRetriever(
            kb_path,
            index_dir,
            embedder=embedder,
            rrf_k=int(rag_cfg.get("rrf_k", 60)),
        ), rag_cfg
    raise ValueError(f"Unknown retriever_type: {mode}")


def format_rules_for_prompt(results: list[RetrievalResult], header: str = "动态召回 SOP 规则") -> str:
    """Format retrieved SOP rules into manual_context text."""
    lines = [
        f"# 办公桌与工位清理收纳操作手册（{header}，共 {len(results)} 条）",
        "",
        "## 目标区域定义",
        "- `drink_zone`：饮品与杯具存放区",
        "- `stationery_zone`：文具与小型工具收纳区",
        "- `digital_zone`：数码办公核心区",
        "- `book_zone`：书籍与纸质文件叠放区",
        "- `trash_zone`：空瓶、废纸或一次性垃圾回收区",
        "- `human_confirm_zone`：暂不移动，等待人工确认或交由人工处理",
        "- `clear_out_zone`：清场移出区（专用于将会议桌异物移离桌面）",
        "- `other_zone`：其他兜底区域（餐具、摆件、花瓶等域外物品）",
        "",
        "## 适用编号规则",
    ]
    for res in results:
        r = res.rule
        tag = " [强制安全底线]" if r.is_mandatory else ""
        action_parts: list[str] = []
        if r.action_skill:
            action_parts.append(f"action_skill={r.action_skill}")
        if r.target_zone:
            action_parts.append(f"target_zone={r.target_zone}")
        if r.action_steps:
            action_parts.append("操作步骤：" + "；".join(r.action_steps))
        action_txt = f"【可执行处置】{'；'.join(action_parts)}" if action_parts else ""
        lines.append(f"- **{r.rule_id}（{r.title}{tag}）**：{r.content}{action_txt}")
    lines.extend(
        [
            "",
            "## 输出约束",
            "- 画面中存在命中以上规则的待整理物品、异物或安全风险时，必须在 steps 中逐项输出具体可执行处置动作（action_skill）、目标分区（target_zone）与命中规则编号（params.rule_ids）；不得只在 scene_summary 中一笔带过。",
            "- 仅对图像中真实可见且属于当前场景的物品生成检测框与步骤；不确定、被严重遮挡或涉及贵重/涉密物品时，使用 ask_human 交由人工确认。",
            "- 除 wipe_surface 等全桌面级动作外，target_id 必须对应 objects 中的真实 id；禁止编造不存在的物体、规则编号或目标分区。",
        ]
    )
    return "\n".join(lines)


# 视觉初筛标签 → RAG 查询词的同义扩展：中英文常见物体词都能命中对应规则。
_QUERY_SYNONYMS: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("手机", "phone", "smartphone"),
        "手机 phone 贵重物品 个人设备 人工确认 human_confirm_zone",
    ),
    (
        ("零食", "早餐", "餐盒", "外卖", "食物", "food", "snack", "breakfast"),
        "零食 早餐 餐盒 食物 food snack 异物 清场 clear_out_zone trash_zone",
    ),
    (
        ("玩偶", "公仔", "手办", "摆件", "装饰", "镜子", "toy", "doll", "decoration", "mirror"),
        "玩偶 摆件 装饰 镜子 toy decoration 域外物品 other_zone",
    ),
    (("杯子", "水杯", "马克杯", "保温杯", "cup", "mug", "bottle"), "杯子 cup 液体 防倾倒 upright_move drink_zone"),
    (
        ("电脑", "笔记本", "屏幕", "laptop", "computer", "monitor"),
        "电脑 笔记本 laptop 数码办公设备 归位 digital_zone",
    ),
    (("文件", "纸张", "文档", "document", "paper", "file"), "文件 文档 涉密 保密文件柜 book_zone"),
    (
        ("平板", "ipad", "u盘", "usb", "相机", "camera", "电子设备"),
        "个人电子设备 平板 U盘 相机 贵重物品 人工确认 human_confirm_zone",
    ),
    (
        ("剪刀", "美工刀", "裁纸刀", "刀", "scissors", "knife", "cutter"),
        "剪刀 美工刀 裁纸刀 尖锐物品 文具 人工确认",
    ),
    (
        ("数据线", "充电线", "线缆", "cable", "type-c", "hdmi"),
        "数据线 充电线 线缆 归位 stationery_zone",
    ),
    (
        ("钥匙", "钱包", "证件", "key", "wallet", "badge"),
        "钥匙 钱包 证件 贵重物品 人工确认 human_confirm_zone",
    ),
    (
        ("背包", "雨伞", "手提包", "backpack", "umbrella", "bag"),
        "背包 雨伞 大件杂物 清场 other_zone clear_out_zone",
    ),
    (
        ("花瓶", "相框", "vase", "frame", "ceramic"),
        "花瓶 相框 陶瓷摆件 易碎 域外 other_zone",
    ),
    (
        ("垃圾", "废纸", "包装", "trash", "waste"),
        "垃圾 废纸 包装袋 纸巾团 trash_zone",
    ),
)


def build_rag_query(scene: str, tags: str) -> str:
    """Build a retrieval query from scene + visual pre-screen tags with synonym expansion."""
    base = f"{scene} {tags}".strip()
    lowered = (tags or "").lower()
    extras: list[str] = []
    for triggers, expansion in _QUERY_SYNONYMS:
        if any(trigger.lower() in lowered for trigger in triggers):
            extras.append(expansion)
    return " ".join([base, *extras]).strip()
