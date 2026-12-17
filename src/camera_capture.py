"""RealSense D435i 摄像头采集封装（vl_workflow_planner 外接图像入口）。

设计原则：
- 只依赖 pyrealsense2 + numpy，与 VL 推理 / RAG / 规划主链路解耦；
- 配置集中在 config/camera_config.yaml，不在业务代码里硬编码分辨率或序列号；
- 摄像头未连接时给出明确异常，不静默返回伪造图像。

典型用法：
    from src.camera_capture import RealsenseCamera
    with RealsenseCamera() as cam:
        frame = cam.capture()
        bgr = frame.color          # uint8, HxWx3, 可直接送入 planner / visualizer
        depth = frame.depth        # uint16, 米 = depth * depth_scale
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT_DIR / "config" / "camera_config.yaml"


class CameraDriverError(RuntimeError):
    """摄像头驱动不可用（未安装 pyrealsense2 或 SDK 加载失败）。"""


class CameraNotConnectedError(CameraDriverError):
    """驱动正常但未枚举到可用摄像头。"""


@dataclass
class CameraFrame:
    color: np.ndarray                 # BGR uint8, shape (H, W, 3)
    depth: Optional[np.ndarray]       # uint16, shape (H, W)；未启用时为 None
    intrinsics: Dict[str, Any]        # 彩色流内参：fx/fy/ppx/ppy/width/height/depth_scale
    timestamp: float                  # time.time()，采集时刻
    device_serial: str


def _import_rs():
    try:
        import pyrealsense2 as rs
    except Exception as exc:  # noqa: BLE001 - 明确转成项目异常
        raise CameraDriverError(
            "pyrealsense2 不可用，请先执行: "
            "python -m pip install pyrealsense2"
        ) from exc
    return rs


def load_camera_config(path: Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """读取摄像头配置；缺失字段使用内置默认值补齐。"""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    defaults = {
        "driver": "pyrealsense2",
        "device": {"serial": "", "product_id": ""},
        "stream": {
            "color": {"enabled": True, "width": 1280, "height": 720, "fps": 30, "format": "bgr8"},
            "depth": {"enabled": True, "width": 1280, "height": 720, "fps": 30, "format": "z16"},
            "align_to_color": True,
        },
        "capture": {"timeout_ms": 5000, "warmup_frames": 3, "retry_on_timeout": 1},
        "output": {"save_dir": "outputs/camera_captures"},
    }
    merged = dict(defaults)
    for key, value in cfg.items():
        if isinstance(value, dict) and isinstance(defaults.get(key), dict):
            merged[key] = {**defaults[key], **value}
        else:
            merged[key] = value
    return merged


def list_devices() -> List[Dict[str, str]]:
    """枚举当前连接的 RealSense 设备；驱动异常时抛 CameraDriverError。"""
    rs = _import_rs()
    ctx = rs.context()
    devices = []
    for dev in ctx.query_devices():
        def info(field):
            try:
                return dev.get_info(field)
            except Exception:  # noqa: BLE001 - 个别固件字段可能缺失
                return ""

        devices.append({
            "name": info(rs.camera_info.name),
            "serial": info(rs.camera_info.serial_number),
            "product_id": info(rs.camera_info.product_id),
            "firmware": info(rs.camera_info.firmware_version),
        })
    return devices


class RealsenseCamera:
    """RealSense 摄像头上下文管理器，退出时自动释放设备。"""

    def __init__(self, config: Optional[Dict[str, Any]] = None, serial: Optional[str] = None):
        self.cfg = config or load_camera_config()
        self.serial = serial if serial is not None else str(self.cfg["device"].get("serial") or "")
        self.rs = _import_rs()
        self.pipeline = None
        self.align = None
        self._depth_scale = 0.0
        self._color_profile = None

    def __enter__(self) -> "RealsenseCamera":
        if not list_devices():
            raise CameraNotConnectedError(
                "未枚举到 RealSense 摄像头。请确认 D435i 已插好 USB3 并安装了 "
                "Intel RealSense SDK 2.0 的 WinUSB 驱动。"
            )

        rs = self.rs
        config = rs.config()
        color = self.cfg["stream"]["color"]
        depth = self.cfg["stream"]["depth"]

        if self.serial:
            config.enable_device(self.serial)

        if color.get("enabled", True):
            color_format = getattr(rs.format, color.get("format", "bgr8"), rs.format.bgr8)
            config.enable_stream(
                rs.stream.color, int(color["width"]), int(color["height"]),
                color_format, int(color["fps"]),
            )
        if depth.get("enabled", True):
            depth_format = getattr(rs.format, depth.get("format", "z16"), rs.format.z16)
            config.enable_stream(
                rs.stream.depth, int(depth["width"]), int(depth["height"]),
                depth_format, int(depth["fps"]),
            )

        self.pipeline = rs.pipeline()
        profile = self.pipeline.start(config)
        device = profile.get_device()
        depth_sensor = device.first_depth_sensor()
        if depth_sensor:
            self._depth_scale = depth_sensor.get_depth_scale()

        # 彩色流内参（用于后续像素 -> 相机 XYZ 换算）
        for stream_profile in profile.get_streams():
            if stream_profile.stream_type() == rs.stream.color:
                self._color_profile = stream_profile.as_video_stream_profile()
                break

        if self.cfg["stream"].get("align_to_color", True) and depth.get("enabled", True):
            self.align = rs.align(rs.stream.color)

        for _ in range(int(self.cfg["capture"].get("warmup_frames", 3))):
            self.pipeline.wait_for_frames()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            finally:
                self.pipeline = None

    def _intrinsics(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {"depth_scale": self._depth_scale}
        if self._color_profile is not None:
            intr = self._color_profile.intrinsics
            result.update({
                "fx": intr.fx, "fy": intr.fy,
                "ppx": intr.ppx, "ppy": intr.ppy,
                "width": intr.width, "height": intr.height,
                "model": str(intr.model),
                "coefficients": list(intr.coefficients),
            })
        return result

    def capture(self, timeout_ms: Optional[int] = None) -> CameraFrame:
        """采集一帧；返回彩色 BGR 图、对齐深度图与彩色流内参。"""
        if self.pipeline is None:
            raise CameraDriverError("摄像头未启动，请在 with 语句内调用 capture()。")

        rs = self.rs
        timeout = int(timeout_ms or self.cfg["capture"].get("timeout_ms", 5000))
        attempts = int(self.cfg["capture"].get("retry_on_timeout", 1)) + 1
        frames = None
        last_error = None
        for _ in range(attempts):
            try:
                frames = self.pipeline.wait_for_frames(timeout)
                break
            except RuntimeError as exc:
                last_error = exc
        if frames is None:
            raise CameraNotConnectedError(f"等待摄像头帧超时（{timeout} ms）: {last_error}")

        if self.align is not None:
            frames = self.align.process(frames)

        color_frame = frames.get_color_frame()
        if not color_frame:
            raise CameraNotConnectedError("该帧缺少彩色图像流。")

        color = np.asanyarray(color_frame.get_data()).copy()
        depth = None
        if self.cfg["stream"]["depth"].get("enabled", True):
            depth_frame = frames.get_depth_frame()
            if depth_frame:
                depth = np.asanyarray(depth_frame.get_data()).copy()

        return CameraFrame(
            color=color,
            depth=depth,
            intrinsics=self._intrinsics(),
            timestamp=time.time(),
            device_serial=self.serial,
        )
