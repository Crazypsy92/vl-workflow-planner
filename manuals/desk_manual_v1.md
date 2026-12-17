# 办公桌 / 茶水台清理收纳操作手册 v1 (`desk_manual_v1`)

本手册用于指导视觉语言模型对杂乱办公桌或茶水台桌面进行语义识别、安全风险判定与分步整理规划。

## 目标区域定义
- `drink_zone`：饮品与杯具存放区（杯垫/茶水台托盘）
- `stationery_zone`：文具与小型工具收纳区（笔筒/文具盒）
- `digital_zone`：数码办公核心区（笔记本、键盘、鼠标保持桌面可用位置）
- `book_zone`：书籍与纸质文件叠放区
- `trash_zone`：空瓶、废纸或一次性垃圾回收区
- `human_confirm_zone`：暂不移动，等待人工确认或交由人工处理
- `other_zone`：其他兜底区域（不属于上述 6 类的域外物品，如花瓶、摆件、餐具等临时归置区）

## 编号规则（R-01 ~ R-10）
- **R-01（核心办公设备就位）**：`laptop`、`keyboard`、`mouse` 属于高频工作设备，通常保留在 `digital_zone` 并摆正留出操作空间，非必要不搬离桌面。
- **R-02（敞口液体防倾倒）**：对于 `cup`、`wine glass`、`bowl`（含汤水）及未盖紧的 `bottle`，若内部可能含有液体或为敞口容器，必须使用 `upright_move` 技能，且参数 `keep_upright` 必须设为 `true`，`grip_force` 设为 `medium` 或 `gentle`，移至 `drink_zone`。
- **R-03（易碎品轻拿轻放）**：`wine glass`、陶瓷杯、玻璃瓶等易碎物体，参数 `grip_force` 必须设为 `gentle`，禁止大力夹取或与其他硬物叠放。
- **R-04（叠压物品先上后下）**：若某物体压在另一物体上方（例如杯子/手机压在书本上、勺子放在碗内），必须先规划上方物体的移动步骤，并在下方物体步骤的 `depends_on` 中显式声明依赖上方步骤的 `step_id`。
- **R-05（尖锐危险品安全抓取）**：`scissors`、`knife` 等尖锐物品必须使用 `pick_and_place` 移至 `stationery_zone` 或安全收纳位，并标注 `grip_force: "medium"` 与安全提示。
- **R-06（贵重物品与个人设备人工确认）**：`cell phone`、证件、钱包、钥匙等贵重或隐私物品，必须优先触发 `ask_human` 技能（`target_zone: "human_confirm_zone"`），未经确认不得擅自移走或丢弃。
- **R-07（书籍与文件归类叠放）**：`book` 应使用 `group_organize` 或 `pick_and_place` 归拢至 `book_zone` 整齐叠放，避免遮挡键盘与鼠标区。
- **R-08（遥控器与小型配件归位）**：`remote`、小型数据线、耳机等配件应使用 `pick_and_place` 移至 `stationery_zone` 或桌面边缘固定区。
- **R-09（桌面空余区域擦拭）**：当主要杂物移开后，如桌面存在水渍、茶渍或明显散落碎屑，可在相关移动步骤之后追加 `wipe_surface` 步骤（通过 `depends_on` 依赖前置清理步骤）。`wipe_surface` 为全桌面级动作，`target_id` 必须传 `null`，禁止借用具体物体 ID。
- **R-10（无依据不幻觉）**：仅对图像中真实可见的物体生成检测框与操作步骤；除 `wipe_surface` 等全桌面级动作传 `target_id: null` 外，其余步骤的 `target_id` 必须严格对应 `objects` 列表中的 `id`，禁止编造不存在的物体或规则编号。
