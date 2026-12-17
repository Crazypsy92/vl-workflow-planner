# 规则原文提炼工作流（离线、无真实文档）

本目录**只保留流程说明**，不存放任何真实公司文档、照片、截图或内部制度原件。
开源规则库 `../sop_long_kb.json` 中的 85 条通用规则已内置，无需原文即可运行。

## 离线提炼入库流程

1. 将**你自己拥有合法使用权**的通用办公整理文档放到本地（不要提交到本仓库）。
2. 人工或由你自己的工具把文档拆成若干条规则，每条包含：
   - `domain` / `scene`：`workstation`、`meeting_table`、`general` 或 `custom_policy`；
   - `priority`：`high`、`normal`、`mandatory_safety`；
   - `keywords`（非空数组）、`title`、`content`；
   - 可选 `source`、`action_skill`、`target_zone`、`action_steps`。
3. 写成一个 JSON 文件（结构与 `../custom_rules.example.json` 相同）。
4. 先做只校验的 dry-run：
   ```bash
   python scripts/ingest_rules.py --input my_rules.json --dry-run
   ```
5. 校验通过后写入并重建索引：
   ```bash
   python scripts/ingest_rules.py --input my_rules.json
   ```
6. 只想用当前规则库重建索引：
   ```bash
   python scripts/ingest_rules.py --rebuild-only
   ```

## 约束

- 不解析 PDF、不引入 OCR/PDF 依赖；本目录永远不放原始 binary 文件。
- 校验失败一律不写库、不重建索引。
- `rule_id` 缺省会自动顺延；与现有编号冲突默认报错，可用 `--renumber-on-conflict` 顺延。
- 仅当 `rag.retriever_type` 为 `vector` / `hybrid` 时才需要本地 ONNX 模型或 FAISS；
  默认 `bm25` 模式纯 CPU 运行、无额外模型依赖。
