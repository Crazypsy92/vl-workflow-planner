# 办公桌清理收纳操作手册 v2 — 严格防泼溅与电子安全优先版 (`desk_manual_v2_strict`)

本手册为 **B 版高严格度规则手册**，核心原则为：**桌面零液体留存、高价值电子设备周边优先清空、精细电子配件与文具全量降力轻拿**。

## 目标区域定义
- `drink_zone`：饮品区（**本手册禁用**：为防泼溅损坏电子设备，禁止将任何液体容器留在桌面或归入此区）
- `stationery_zone`：文具与小型工具收纳区
- `digital_zone`：数码办公核心区（笔记本、显示器、键盘、鼠标最终归位区）
- `book_zone`：书籍与纸质文件叠放区
- `trash_zone`：空瓶、废纸、一次性杯具及垃圾回收区
- `human_confirm_zone`：暂不移动，等待人工确认或交由人工处理
- `other_zone`：桌面外安全暂存区（所有液体容器离桌暂存区及域外物品归置区）

## 编号规则（R-01 ~ R-10）
- **R-01（电子设备周边优先清空 — 强制后置依赖）**：若画面中存在 `laptop`、`monitor`、`tablet`、`keyboard`、`mouse` 等核心电子设备，**必须先将所有非电子杂物移走**；随后再处理电子设备归位至 `digital_zone`，且电子设备步骤的 `depends_on` 必须显式依赖前置非电子物品的清理步骤 `step_id`。
- **R-02（严禁桌面留存任何液体容器）**：所有 `cup`、`bottle`、`wine glass`、`bowl` 等液体或饮料容器，**无论是否加盖或是否含液体，一律禁止归入 `drink_zone`**，必须使用 `upright_move`（`keep_upright: true`、`grip_force: "gentle"`）移出桌面至 `other_zone`（桌面外暂存区）或 `trash_zone`（一次性空瓶/纸杯）。
- **R-03（易碎品轻拿轻放）**：`wine glass`、陶瓷杯、玻璃瓶等易碎物体，`grip_force` 必须设为 `gentle`，禁止大力夹取或叠放。
- **R-04（叠压物品先上后下）**：若某物体压在另一物体上方，必须先规划上方物体的移动步骤，并在下方物体步骤的 `depends_on` 中显式声明依赖上方步骤的 `step_id`。
- **R-05（尖锐危险品安全降力抓取）**：`scissors`、`knife` 等尖锐文具必须使用 `pick_and_place` 移至 `stationery_zone`，且强制降力设置 `grip_force: "gentle"`。
- **R-06（贵重物品与个人设备人工确认）**：`cell phone`、证件、钱包、钥匙等贵重或隐私物品，必须优先触发 `ask_human` 技能（`target_zone: "human_confirm_zone"`），`grip_force` 设为 `gentle`。
- **R-07（书籍与文件归类叠放）**：`book`、`paper`、`notebook` 应使用 `group_organize` 或 `pick_and_place` 归拢至 `book_zone`。
- **R-08（电子配件与文具精细夹持强制降力）**：所有电子配件（`mouse`、`keyboard`、`remote`、`game controller`、`speaker`、`calculator` 等）及所有文具（`pen`、`pen_holder` 等），统一强制要求 `grip_force: "gentle"`（严禁使用 `"medium"` 或 `"firm"`）。
- **R-09（桌面空余区域擦拭）**：当主要杂物移开后，在相关移动步骤之后追加 `wipe_surface` 步骤（`depends_on` 依赖前置步骤）。`wipe_surface` 为全桌面级动作，`target_id` 必须传 `null`，禁止借用具体物体 ID。
- **R-10（无依据不幻觉）**：仅对图像中真实可见的物体生成检测框与操作步骤；除 `wipe_surface` 传 `target_id: null` 外，其余步骤的 `target_id` 必须严格对应 `objects` 中的 `id`，禁止编造不存在的物体或规则编号。
