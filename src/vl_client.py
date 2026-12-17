"""OpenAI-compatible VL client with image resizing, 3-part prompt, and schema retry."""

from __future__ import annotations

import base64
import io
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
import yaml
from PIL import Image
from pydantic import ValidationError

from schemas.workflow_schema import WorkflowPlan

SYSTEM_PROMPT = """你是一个面向办公桌、工位与会议桌清理场景的视觉工作流规划大脑。
你的任务是：
1. 识别画面中真实可见的桌面物体，输出准确的 2D 边界框（bbox_2d，格式为 [xmin, ymin, xmax, ymax]，范围 0~1000 归一化坐标）和语义属性。
2. 严格依据提供的《操作手册》规则（manual_context）规划分步清理收纳工作流；manual_context 中带【可执行处置】的规则，必须遵循其中的 action_skill、target_zone 与操作步骤。
3. 只能使用以下 5 个原子技能（skill）：
   - pick_and_place：常规抓取并放置到目标区
   - upright_move：保持竖直防倾倒移动（敞口液体/杯碗必须使用，且 keep_upright=true）
   - group_organize：同类物品归拢叠放（如多本书籍）
   - wipe_surface：擦拭清理桌面空余区域（全桌面级动作，target_id 必须传 null，禁止借用具体物体 ID）
   - ask_human：贵重物品、个人设备、涉密物品、被严重遮挡或性质不确定的物品请求人工确认，以及其他需要人工执行或确认的处置（target_zone 必须为 human_confirm_zone）
4. target_zone 只能是：drink_zone, stationery_zone, digital_zone, book_zone, trash_zone, human_confirm_zone, clear_out_zone（会议桌异物清场移出区）, other_zone（不属于前 7 类的域外物品请归入 other_zone）。
5. grip_force 只能是：gentle, medium, firm。
6. 若存在叠压（A 在 B 上方），必须先规划上方物体 A 的步骤，并在下方物体 B 的 depends_on 中填入 A 的 step_id。严禁依赖成环。
7. 除 wipe_surface 等全桌面级动作将 target_id 设为 null 外，其余步骤的 target_id 必须严格对应 objects 中的 id。
8. 输出瘦身要求：scene_summary 严格控制在 30 字以内；每步 params.reason 严格控制在 15 字以内（只写触发规则的关键依据，不写套话）。
9. 必须只输出合法的 JSON 对象，不要输出任何额外解释文字。
10. 只要画面中存在命中检索规则的待整理物品、异物或安全风险（如桌面杂物、敞口液体、尖锐物品、散落线缆、遗留手机/证件/涉密文件等），必须先在 objects 中登记对应对象，并必须在 steps 列表中逐项输出具体可执行的处置动作、目标分区与命中规则编号（params.rule_ids），禁止只在 scene_summary 中一笔带过；画面整洁且无待处理物品或风险时才允许 steps 为空。

JSON 输出结构必须严格符合：
{
  "scene_summary": "30字以内中文场景概括",
  "objects": [
    {
      "id": "obj_1",
      "label": "中文物体名",
      "category": "英文标准类别名",
      "bbox_2d": [xmin, ymin, xmax, ymax],
      "attributes": {
        "is_liquid": false,
        "is_fragile": false,
        "is_valuable": false,
        "is_sharp": false,
        "is_out_of_place": false,
        "stacked_on": null
      }
    }
  ],
  "steps": [
    {
      "step_id": "step_1",
      "skill": "pick_and_place",
      "target_id": "obj_1",
      "target_zone": "stationery_zone",
      "depends_on": [],
      "params": {
        "keep_upright": false,
        "grip_force": "medium",
        "rule_ids": ["R-08"],
        "reason": "15字以内规则依据"
      }
    }
  ]
}"""


@dataclass
class ModelProfile:
    name: str
    provider: str
    base_url: str
    api_key: str
    model: str
    max_image_size: int
    num_ctx: int
    temperature: float
    max_tokens: int
    bbox_format: str
    timeout_sec: int
    max_retries: int
    disable_thinking: bool = False


def load_model_profile(config_path: Path, profile_name: str | None = None) -> ModelProfile:
    """Load a named profile (or active_profile) from config/model_config.yaml."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    selected = profile_name or cfg.get("active_profile")
    profiles = cfg.get("profiles", {})
    if selected not in profiles:
        raise ValueError(f"Profile '{selected}' not found in {config_path}. Available: {list(profiles)}")

    p = profiles[selected]
    return ModelProfile(
        name=selected,
        provider=p.get("provider", "openai_compatible"),
        base_url=p["base_url"].rstrip("/"),
        api_key=p.get("api_key", "EMPTY"),
        model=p["model"],
        max_image_size=int(p.get("max_image_size", 640)),
        num_ctx=int(p.get("num_ctx", 4096)),
        temperature=float(p.get("temperature", 0.1)),
        max_tokens=int(p.get("max_tokens", 2048)),
        bbox_format=p.get("bbox_format", "norm_1000"),
        timeout_sec=int(p.get("timeout_sec", 180)),
        max_retries=int(p.get("max_retries", 1)),
        disable_thinking=bool(p.get("disable_thinking", False)),
    )


def encode_resized_image_base64(image_path: Path, max_image_size: int) -> tuple[str, tuple[int, int], tuple[int, int]]:
    """Resize image proportionally so max(w, h) <= max_image_size, return (b64, orig_size, resized_size)."""
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        orig_w, orig_h = im.size
        scale = min(1.0, max_image_size / max(orig_w, orig_h))
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        if (new_w, new_h) != (orig_w, orig_h):
            im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return b64, (orig_w, orig_h), (new_w, new_h)


def strip_thinking_and_extract_json(raw_text: str) -> str:
    """Remove <think>...</think> blocks and extract JSON object string."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    if "<think>" in cleaned.lower():
        cleaned = re.sub(r"<think>.*?(?=\{)", "", cleaned, flags=re.DOTALL | re.IGNORECASE).strip()

    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()

    unclosed_fence = re.search(r"```(?:json)?\s*(\{.*)", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if unclosed_fence:
        cleaned = unclosed_fence.group(1).strip()

    first_brace = cleaned.find("{")
    if first_brace != -1:
        decoder = json.JSONDecoder()
        try:
            _, end_idx = decoder.raw_decode(cleaned[first_brace:])
            return cleaned[first_brace : first_brace + end_idx].strip()
        except json.JSONDecodeError:
            pass
        last_brace = cleaned.rfind("}")
        if last_brace > first_brace:
            return cleaned[first_brace : last_brace + 1].strip()
    return cleaned


def parse_json_lenient(json_str: str) -> Any:
    """Parse JSON string, tolerating trailing commas and missing newline-separated commas."""
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        repaired = re.sub(r",\s*([}\]])", r"\1", json_str)
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            # Insert missing commas between newline-separated JSON properties or array items
            repaired2 = re.sub(
                r'(["}\]\d]|true|false|null)\s*\n(\s*["{\[])',
                r"\1,\n\2",
                repaired,
            )
            repaired2 = re.sub(r",\s*([}\]])", r"\1", repaired2)
            return json.loads(repaired2)


SCENE_DESCRIPTIONS = {
    "workstation": "个人工位（仅整理主桌面区域，侧边收纳格、开放抽屉或桌下架子内已存放物品默认忽略）",
    "meeting_table": (
        "会议桌巡检与异物清场（会议设备/公用文具/大型正式会议桌礼仪玻璃水杯与中心桌花留存摆正；"
        "私人水杯、外卖、零食、包袋等异物标记 is_out_of_place=true 并清场至 clear_out_zone；"
        "遗留手机、证件、钥匙、钱包、印章、涉密文件等个人贵重/涉密物标记 is_out_of_place=true 并强制触发 ask_human。"
        "请按桌面左/中/右及边缘、暗色或反光区域逐一细粒度扫视，严防漏检手机、证件、卡片、钥匙、耳机等小件遗留物；"
        "只关注直接位于目标会议桌台面上的物品，严禁将地面绿植、窗台物品及背景陈设纳入检测或标为异物；台面干净时直接输出空列表。）"
    ),
    "custom_policy": "自定义制度域（仅检索 custom_policy 与 general 规则，供用户扩展自己的规则）",
}


def build_three_part_messages(
    manual_context: str,
    image_b64: str,
    user_task: str = "请分析当前桌面图像，识别可见物体并生成符合手册规则的清理收纳工作流 JSON。",
    scene: str = "workstation",
) -> list[dict[str, Any]]:
    """Assemble strict 3-part prompt: system_prompt + manual_context + user_task."""
    scene_desc = SCENE_DESCRIPTIONS.get(scene, SCENE_DESCRIPTIONS["workstation"])
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "### [manual_context] 操作手册规则\n"
                        f"{manual_context.strip()}\n\n"
                        "### [user_task] 当前任务\n"
                        f"当前场景标识：{scene}（{scene_desc}）\n"
                        f"{user_task}"
                    ),
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                },
            ],
        },
    ]


class VLClient:
    """Unified OpenAI-compatible HTTP client for local or remote inference endpoints."""

    def __init__(self, profile: ModelProfile) -> None:
        self.profile = profile
        self.session = requests.Session()
        if any(
            host in profile.base_url
            for host in ("127.0.0.1", "localhost", "10.", "192.168.", "172.")
        ):
            self.session.trust_env = False
        self.session.headers.update(
            {
                "Authorization": f"Bearer {profile.api_key}",
                "Content-Type": "application/json",
            }
        )

    def _call_chat_completions(self, messages: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        url = f"{self.profile.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.profile.model,
            "messages": messages,
            "temperature": self.profile.temperature,
            "max_tokens": self.profile.max_tokens,
        }
        # Pass Ollama num_ctx only when targeting local Ollama endpoint
        if "11434" in self.profile.base_url or self.profile.api_key == "ollama":
            payload["options"] = {"num_ctx": self.profile.num_ctx}
        elif self.profile.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        resp = self.session.post(url, json=payload, timeout=self.profile.timeout_sec)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"], data.get("usage") or {}

    def extract_scene_tags(
        self,
        image_path: Path,
        scene: str = "workstation",
        pre_screen_max_size: int = 448,
    ) -> tuple[str, float]:
        """Lightweight visual pre-screen: extract concise object/hazard tags for RAG query."""
        b64, _, _ = encode_resized_image_base64(image_path, min(self.profile.max_image_size, pre_screen_max_size))
        scene_hint = SCENE_DESCRIPTIONS.get(scene, scene)
        if scene == "meeting_table":
            extra_scan = (
                "请按桌面边缘、暗色与反光区域细粒度扫视，特别排查是否遗留手机、证件、卡片、钥匙、耳机、印章、涉密文件等小件物品；"
                "只检查直接位于会议桌台面的物品。"
            )
        else:
            extra_scan = (
                "请重点检查桌面杂物、液体容器、尖锐物品、散落线缆、电子设备、文件与个人贵重物品；"
                "只检查主桌面区域。"
            )
        messages = [
            {
                "role": "system",
                "content": (
                    "你是桌面与办公区域视觉初筛器。仅用一句简短关键词列表（120字以内，逗号分隔，"
                    "使用中英文对照格式，例如 杯子/cup、剪刀/scissors、手机/phone），列出图中可见物体、"
                    "桌面风险与状态。必须逐项检查："
                    "① 桌面杂物（水杯、零食、玩偶、摆件、散落文具等）；"
                    "② 液体容器与电子设备是否相邻；"
                    "③ 是否存在尖锐物品、线缆缠绕、破损玻璃等风险；"
                    "④ 是否有手机、证件、钥匙、印章、涉密文件等贵重/敏感物品。"
                    "发现异常时必须把对应异常对象写入关键词列表，固定用词：桌面手机、敞口液体、"
                    "尖锐物品、散落线缆、涉密文件、个人证件、易碎品。"
                    "不要输出JSON或解释。"
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"当前场景：{scene}（{scene_hint}）。{extra_scan}请列出图中所有桌面物体与风险关键词："},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            },
        ]
        t0 = time.perf_counter()
        text, _ = self._call_chat_completions(messages)
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
        return cleaned[:240], round(time.perf_counter() - t0, 3)

    def plan_image(
        self,
        image_path: Path,
        manual_context: str,
        user_task: str = "请分析当前桌面图像，识别可见物体并生成符合手册规则的清理收纳工作流 JSON。",
        scene: str = "workstation",
    ) -> dict[str, Any]:
        """Run VL inference on a single image with automatic schema-error retry."""
        b64, orig_size, resized_size = encode_resized_image_base64(
            image_path, self.profile.max_image_size
        )
        messages = build_three_part_messages(manual_context, b64, user_task, scene=scene)

        t0 = time.perf_counter()
        retry_count = 0
        retry_reasons: list[str] = []
        last_error: str | None = None
        raw_response = ""
        last_usage: dict[str, Any] = {}
        prompt_chars = len(SYSTEM_PROMPT) + len(manual_context.strip()) + len(user_task)

        for attempt in range(self.profile.max_retries + 1):
            raw_response, last_usage = self._call_chat_completions(messages)
            json_str = strip_thinking_and_extract_json(raw_response)
            try:
                parsed = parse_json_lenient(json_str)
                plan = WorkflowPlan.model_validate(parsed)
                elapsed = round(time.perf_counter() - t0, 3)
                return {
                    "schema_valid": True,
                    "plan": plan.model_dump(),
                    "meta": {
                        "profile": self.profile.name,
                        "model": self.profile.model,
                        "bbox_format": self.profile.bbox_format,
                        "orig_size": list(orig_size),
                        "resized_size": list(resized_size),
                        "latency_sec": elapsed,
                        "retry_count": retry_count,
                        "retry_reasons": retry_reasons,
                        "prompt_chars": prompt_chars,
                        "usage": last_usage,
                    },
                    "raw_response": raw_response,
                }
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_error = str(exc)
                if attempt < self.profile.max_retries:
                    retry_count += 1
                    retry_reasons.append(last_error[:500])
                    messages.append({"role": "assistant", "content": raw_response})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "你上一次输出的 JSON 未通过严格 Schema 校验，请仅输出修正后的纯 JSON 对象，"
                                f"不要输出解释文字。错误信息：\n{last_error}"
                            ),
                        }
                    )

        elapsed = round(time.perf_counter() - t0, 3)
        return {
            "schema_valid": False,
            "error": last_error,
            "plan": None,
            "meta": {
                "profile": self.profile.name,
                "model": self.profile.model,
                "bbox_format": self.profile.bbox_format,
                "orig_size": list(orig_size),
                "resized_size": list(resized_size),
                "latency_sec": elapsed,
                "retry_count": retry_count,
                "retry_reasons": retry_reasons,
                "prompt_chars": prompt_chars,
                "usage": last_usage,
            },
            "raw_response": raw_response,
        }
