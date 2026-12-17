#!/usr/bin/env python3
"""Interactive Streamlit Web Demo for vl_workflow_planner (P4-T2)."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import requests
import streamlit as st
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.planner import PRE_SCREEN_MAX_IMAGE_SIZE
from src.retriever import build_rag_query, create_retriever, format_rules_for_prompt
from src.visualizer import render_workflow_annotation
from src.vl_client import VLClient, load_model_profile

CONFIG_PATH = ROOT_DIR / "config" / "model_config.yaml"
STATIC_MANUAL_PATH = ROOT_DIR / "manuals" / "desk_manual_v1.md"

QUICK_SAMPLES: dict[str, dict[str, str]] = {
    "个人工位（整洁·合成）": {
        "path": "assets/demo_synthetic/workstation_tidy.jpg",
        "scene": "workstation",
    },
    "个人工位（杂乱·合成）": {
        "path": "assets/demo_synthetic/workstation_messy.jpg",
        "scene": "workstation",
    },
    "干净会议桌（合成）": {
        "path": "assets/demo_synthetic/meeting_table_tidy.jpg",
        "scene": "meeting_table",
    },
    "异物会议桌（合成）": {
        "path": "assets/demo_synthetic/meeting_table_messy.jpg",
        "scene": "meeting_table",
    },
}


@st.cache_resource
def get_retriever_cached():
    retriever, rag_cfg = create_retriever(CONFIG_PATH)
    return retriever, rag_cfg


def check_server_health(base_url: str) -> tuple[bool, str]:
    try:
        sess = requests.Session()
        sess.trust_env = False
        resp = sess.get(f"{base_url.rstrip('/')}/models", timeout=3.0)
        if resp.status_code == 200:
            data = resp.json()
            models = [m.get("id") or m.get("name") for m in data.get("data", data.get("models", []))]
            return True, f"在线（{', '.join(models[:2]) or 'ready'}）"
        return False, f"HTTP {resp.status_code}"
    except Exception as exc:
        return False, f"离线或不可达（{exc}）"


def run_inference(image_path: Path, scene: str, use_rag: bool) -> dict[str, Any]:
    profile = load_model_profile(CONFIG_PATH)
    client = VLClient(profile)

    tag_sec = 0.0
    ret_ms = 0.0
    tags = ""
    hit_summaries: list[str] = []

    if use_rag:
        retriever, rag_cfg = get_retriever_cached()
        top_k = int(rag_cfg.get("top_k", 8))
        include_mandatory = bool(rag_cfg.get("include_mandatory", True))
        tags, tag_sec = client.extract_scene_tags(
            image_path, scene=scene, pre_screen_max_size=PRE_SCREEN_MAX_IMAGE_SIZE
        )
        t0 = time.perf_counter()
        hits = retriever.retrieve(
            build_rag_query(scene, tags),
            top_k=top_k,
            include_mandatory=include_mandatory,
            scene=scene,
        )
        ret_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        manual_ctx = format_rules_for_prompt(hits, header=f"Hybrid-RAG ({scene})")
        hit_summaries = [f"**{h.rule.rule_id}**（{h.rule.title}）：{h.rule.content}" for h in hits]
    else:
        manual_ctx = STATIC_MANUAL_PATH.read_text(encoding="utf-8")
        hit_summaries = ["使用静态基线手册 `manuals/desk_manual_v1.md`（R-01 ~ R-10）"]

    res = client.plan_image(image_path, manual_ctx, scene=scene)
    plan_sec = float(res.get("meta", {}).get("latency_sec", 0.0))
    total_sec = round(tag_sec + ret_ms / 1000.0 + plan_sec, 3)

    annotated_path: Path | None = None
    if res.get("schema_valid") and res.get("plan") is not None:
        tmp_out = Path(tempfile.gettempdir()) / f"vl_demo_{int(time.time() * 1000)}.jpg"
        render_workflow_annotation(image_path, res["plan"], tmp_out, bbox_format=profile.bbox_format)
        annotated_path = tmp_out

    return {
        "result": res,
        "annotated_path": annotated_path,
        "tag_sec": tag_sec,
        "ret_ms": ret_ms,
        "plan_sec": plan_sec,
        "total_sec": total_sec,
        "tags": tags,
        "hit_summaries": hit_summaries,
    }


def main() -> None:
    st.set_page_config(page_title="VL 桌面清理工作流规划 Demo", layout="wide")
    st.title("桌面清理与会议桌巡检 VL 工作流规划系统")
    st.caption("Hybrid-RAG 规则检索 + 开源视觉大模型推理 + 结构化动作规划与中文可视化标注")

    profile = load_model_profile(CONFIG_PATH)
    server_ok, server_msg = check_server_health(profile.base_url)

    with st.sidebar:
        st.header("服务状态与参数配置")
        if server_ok:
            st.success(f"Sim 推理后端：{server_msg}")
        else:
            st.error(f"Sim 推理后端离线：{server_msg}。请检查 {profile.base_url} 服务是否启动。")

        input_mode = st.radio(
            "图像输入方式",
            ["内置快捷样例", "上传本地图片", "外接摄像头拍照"],
            index=0,
        )

        sample_choice: str | None = None
        uploaded = None
        camera_photo = None
        default_scene_idx = 0

        if input_mode == "内置快捷样例":
            sample_choice = st.radio(
                "选择快捷样例（免找图体验）",
                list(QUICK_SAMPLES.keys()),
                index=0,
            )
            if QUICK_SAMPLES[sample_choice]["scene"] == "meeting_table":
                default_scene_idx = 1
        elif input_mode == "上传本地图片":
            uploaded = st.file_uploader("上传本地桌面 RGB 图片", type=["jpg", "jpeg", "png", "webp"])
        else:
            camera_photo = st.camera_input("拍摄当前桌面（支持外接 USB 摄像头）")
            st.caption("提示：保持桌面完整入镜、光线充足，点击拍照后即触发单帧规划（非实时视频流）。")

        scene_label = st.radio(
            "场景模式",
            ["个人工位 (workstation)", "会议桌巡检清场 (meeting_table)"],
            index=default_scene_idx,
        )
        scene = "workstation" if "workstation" in scene_label else "meeting_table"
        use_rag = st.toggle("开启本地 Hybrid-RAG 动态规则检索", value=True)
        run_btn = st.button("开始规划推理", type="primary", use_container_width=True, disabled=not server_ok)

    active_image_path: Path | None = None
    is_new_camera_capture = False
    if input_mode == "内置快捷样例" and sample_choice in QUICK_SAMPLES:
        active_image_path = ROOT_DIR / QUICK_SAMPLES[sample_choice]["path"]
    elif input_mode == "上传本地图片" and uploaded is not None:
        tmp_in = Path(tempfile.gettempdir()) / f"vl_upload_{uploaded.name}"
        tmp_in.write_bytes(uploaded.getvalue())
        active_image_path = tmp_in
    elif input_mode == "外接摄像头拍照":
        if camera_photo is not None:
            raw_bytes = camera_photo.getvalue()
            cam_sig = hashlib.sha1(raw_bytes).hexdigest()[:12]
            tmp_cam = Path(tempfile.gettempdir()) / f"vl_camera_{cam_sig}.jpg"
            if not tmp_cam.exists():
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    img.convert("RGB").save(tmp_cam, format="JPEG", quality=95)
            active_image_path = tmp_cam
            if st.session_state.get("last_camera_sig") != cam_sig:
                st.session_state["last_camera_sig"] = cam_sig
                is_new_camera_capture = True
        else:
            st.session_state.pop("last_camera_sig", None)

    col_left, col_right = st.columns([1, 1.35], gap="large")
    with col_left:
        st.subheader("输入图像")
        if active_image_path and active_image_path.exists():
            st.image(Image.open(active_image_path), caption=f"当前输入：{active_image_path.name} | 场景：{scene}", use_container_width=True)
        else:
            st.info("请在左侧选择内置样例、上传本地图片或使用外接摄像头拍照。")

    with col_right:
        st.subheader("规划结果与可视化标注")
        should_run = active_image_path is not None and server_ok and (run_btn or is_new_camera_capture)
        if should_run:
            with st.spinner("正在执行视觉初筛、规则召回与工作流规划..."):
                try:
                    out = run_inference(active_image_path, scene=scene, use_rag=use_rag)
                    st.session_state["last_out"] = out
                except Exception as exc:
                    st.error(f"推理过程发生异常：{exc}")

        out = st.session_state.get("last_out")
        if out:
            res = out["result"]
            if res.get("schema_valid") and res.get("plan") is not None:
                plan = res["plan"]
                if out["annotated_path"] and out["annotated_path"].exists():
                    st.image(Image.open(out["annotated_path"]), caption="中文 2D 框与红框 [异物] 标注结果", use_container_width=True)

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("初筛耗时", f"{out['tag_sec']:.2f}s")
                m2.metric("RAG 检索", f"{out['ret_ms']:.1f}ms")
                m3.metric("主规划耗时", f"{out['plan_sec']:.2f}s")
                m4.metric("端到端总计", f"{out['total_sec']:.2f}s")

                st.info(f"**场景概括**：{plan.get('scene_summary', '')}")

                obj_map = {o["id"]: o for o in plan.get("objects", [])}
                table_rows = []
                for s in plan.get("steps", []):
                    tid = s.get("target_id")
                    obj = obj_map.get(tid) if tid else None
                    attrs = (obj or {}).get("attributes", {})
                    flags = []
                    if attrs.get("is_out_of_place"):
                        flags.append("异物")
                    if attrs.get("is_liquid") or s.get("params", {}).get("keep_upright"):
                        flags.append("防倾倒")
                    if attrs.get("is_fragile"):
                        flags.append("易碎")
                    if attrs.get("is_valuable"):
                        flags.append("贵重")
                    if attrs.get("is_sharp"):
                        flags.append("尖锐")
                    table_rows.append({
                        "步骤": s.get("step_id"),
                        "目标物体": obj.get("label") if obj else "全桌面",
                        "动作技能": s.get("skill"),
                        "目标分区": s.get("target_zone"),
                        "前置依赖": ", ".join(s.get("depends_on") or []) or "无",
                        "安全属性": "、".join(flags) or "常规",
                        "命中规则": ", ".join(s.get("params", {}).get("rule_ids") or []),
                        "理由": s.get("params", {}).get("reason", ""),
                    })
                st.markdown("#### 结构化动作步骤")
                if table_rows:
                    st.dataframe(table_rows, use_container_width=True, hide_index=True)
                else:
                    st.success("当前桌面完全整洁，无需执行清理动作（objects=[], steps=[]）。")

                with st.expander(f"命中规则摘要（共 {len(out['hit_summaries'])} 条）", expanded=False):
                    if out["tags"]:
                        st.caption(f"视觉初筛关键词：{out['tags']}")
                    for line in out["hit_summaries"]:
                        st.markdown(f"- {line}")

                with st.expander("标准 WorkflowPlan JSON 输出（可复制）", expanded=False):
                    st.code(json.dumps(plan, ensure_ascii=False, indent=2), language="json")
            else:
                st.error(f"规划输出未通过 Schema 校验：{res.get('error')}")
        else:
            st.info("点击左侧 **开始规划推理** 查看实时标注与工作流结果。")


if __name__ == "__main__":
    main()
