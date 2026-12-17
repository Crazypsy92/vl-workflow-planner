#!/usr/bin/env python3
"""Native PySide6 Desktop Host Application (上位机) for vl_workflow_planner."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import cv2
import numpy as np
import requests
import yaml
from PySide6.QtCore import (
    QEvent,
    QPointF,
    QRect,
    QRectF,
    Qt,
    QThread,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QClipboard,
    QCloseEvent,
    QColor,
    QDesktopServices,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QImage,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.planner import PRE_SCREEN_MAX_IMAGE_SIZE
from src.remote_model import (
    RemoteActionResult,
    RemoteControlConfig,
    load_remote_control_config,
    release_remote_model,
    start_remote_model,
)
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

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# --- USB camera policy (cross-platform) ---
# Windows: DirectShow first, MSMF fallback. Linux: V4L2. macOS: AVFoundation.
_CAP = lambda name, fallback: int(getattr(cv2, name, fallback))
if sys.platform.startswith("win"):
    CAMERA_BACKENDS: tuple[tuple[str, int], ...] = (
        ("DSHOW", _CAP("CAP_DSHOW", cv2.CAP_ANY)),
        ("MSMF", _CAP("CAP_MSMF", cv2.CAP_ANY)),
    )
    REALSENSE_BACKEND = CAMERA_BACKENDS[0]
elif sys.platform == "darwin":
    CAMERA_BACKENDS = (
        ("AVFOUNDATION", _CAP("CAP_AVFOUNDATION", cv2.CAP_ANY)),
        ("DEFAULT", cv2.CAP_ANY),
    )
    REALSENSE_BACKEND = CAMERA_BACKENDS[0]
else:
    CAMERA_BACKENDS = (
        ("V4L2", _CAP("CAP_V4L2", cv2.CAP_ANY)),
        ("DEFAULT", cv2.CAP_ANY),
    )
    REALSENSE_BACKEND = CAMERA_BACKENDS[0]

# Kept as an alias for backward compatibility with existing callers/tests.
REALSENSE_DSHOW_BACKEND = REALSENSE_BACKEND
CAMERA_SCAN_MAX_INDEX = 5
CAMERA_SCAN_READ_TIMEOUT_SEC = 0.8
CAMERA_OPEN_READ_TIMEOUT_SEC = 2.5
CAMERA_READ_FAIL_LIMIT = 30  # ~1 s at 33 ms per tick
CAMERA_FRAME_MAX_AGE_SEC = 2.0
CAMERA_DISCARD_FRAMES = 2
CAMERA_BURST_FRAMES = 5
ROI_OUTSIDE_FACTOR = 0.15
ROI_MIN_NORM_SIZE = 0.02
LEFT_PANEL_MIN_WIDTH = 420
RIGHT_PANEL_MIN_WIDTH = 520
DEFAULT_LEFT_SPLIT_RATIO = 0.42

# --- RealSense 435i capture policy (offline, never falls back to the built-in camera) ---
CAPTURE_435I_ROOT = ROOT_DIR / "outputs" / "captures_435i"
CAPTURE_435I_SCENES: dict[str, str] = {
    "workstation": "个人工位",
    "meeting_table": "会议桌",
    "objects_check": "物品特写",
    "other": "其他",
}
CAPTURE_435I_JPEG_QUALITY = 95
CAPTURE_435I_NOT_FOUND = "未检测到 Intel RealSense D435i（已屏蔽电脑自带摄像头）"
# On Windows the historically verified RGB index is 2; on other platforms the
# V4L2/RGB node is discovered by name below, so start from index 0 fallback.
REALSENSE_PREFERRED_INDEX = 2 if sys.platform.startswith("win") else 0
REALSENSE_NAME_KEYWORDS = ("realsense", "435i")
REALSENSE_BLOCKED_CAMERA_KEYWORDS = (
    "integrated",
    "built-in",
    "builtin",
    "front",
    "usb2.0 hd uvc",
)
REALSENSE_NON_RGB_NAME_KEYWORDS = (
    "infrared",
    "infra-red",
    "ir camera",
    "depth stream",
)


def _camera_device_name(device: dict[str, Any]) -> str:
    for key in ("name", "device_name", "friendly_name"):
        value = device.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _realsense_name_allowed(name: str) -> bool:
    if not name:
        return True
    lowered = name.casefold()
    has_realsense = any(keyword in lowered for keyword in REALSENSE_NAME_KEYWORDS)
    if any(
        keyword in lowered for keyword in REALSENSE_BLOCKED_CAMERA_KEYWORDS
    ) and not has_realsense:
        return False
    if not has_realsense:
        return False
    if any(
        keyword in lowered for keyword in REALSENSE_NON_RGB_NAME_KEYWORDS
    ):
        return False
    return True


def filter_realsense_d435i_devices(
    devices: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Keep only RGB-capable external RealSense 435i candidates.

    Index 0, built-in camera names and non-RGB channels are always dropped.
    A missing DirectShow name is allowed because ``scan_realsense_435i_devices``
    only probes indices >= 1 and validates that a real color frame is readable.
    """
    filtered: list[dict[str, Any]] = []
    # Windows must skip DirectShow index 0 (built-in camera). On Linux V4L2 the
    # RealSense RGB node may legitimately be /dev/video0, so filtering is by
    # name there rather than by index.
    skip_zero = sys.platform.startswith("win")
    for raw in devices or []:
        if not isinstance(raw, dict):
            continue
        try:
            index = int(raw.get("index"))
        except (TypeError, ValueError):
            continue
        if index < 0 or (skip_zero and index == 0):
            continue

        name = _camera_device_name(raw)
        if not _realsense_name_allowed(name):
            continue

        if "color" in raw and raw.get("color") is False:
            continue
        if "channels" in raw and raw.get("channels") is not None:
            try:
                channels = int(raw.get("channels"))
            except (TypeError, ValueError):
                continue
            if channels < 3:
                continue

        item = dict(raw)
        item["name"] = name
        filtered.append(item)
    return filtered


def select_realsense_435i_device(
    devices: list[dict[str, Any]] | None,
) -> dict[str, Any] | None:
    """Prefer the RealSense RGB channel, then DSHOW / resolution."""
    candidates = filter_realsense_d435i_devices(devices)
    if not candidates:
        return None

    def rank(device: dict[str, Any]) -> tuple[int, int, int, int]:
        name = str(device.get("name") or "").casefold()
        rgb_name = int("rgb" in name or "color" in name)
        try:
            index = int(device.get("index", 0))
        except (TypeError, ValueError):
            index = 0
        try:
            resolution = int(device.get("width", 0)) * int(device.get("height", 0))
        except (TypeError, ValueError):
            resolution = 0
        return (
            rgb_name,
            int(str(device.get("backend") or "").upper() == "DSHOW"),
            resolution,
            index,
        )

    return max(candidates, key=rank)


def list_camera_device_names() -> list[str]:
    """Return platform camera names, index-aligned where possible.

    Windows uses optional ``pygrabber`` DirectShow friendly names; Linux reads
    ``/sys/class/video4linux/video*/name`` (no extra dependency); macOS and
    unknown platforms return an empty list and rely on the frame probe.
    """
    if sys.platform.startswith("win"):
        try:
            from pygrabber.dshow_graph import FilterGraph

            return [str(name) for name in FilterGraph().get_input_devices()]
        except Exception:
            return []
    if sys.platform.startswith("linux"):
        names: dict[int, str] = {}
        try:
            for node in sorted(Path("/sys/class/video4linux").glob("video*")):
                match = re.match(r"video(\d+)$", node.name)
                if not match:
                    continue
                name_file = node / "name"
                if name_file.is_file():
                    names[int(match.group(1))] = name_file.read_text(
                        encoding="utf-8", errors="replace"
                    ).strip()
        except (OSError, ValueError):
            return []
        if not names:
            return []
        return [names[i] for i in sorted(names)]
    return []


def scan_realsense_435i_devices(
    max_index: int = CAMERA_SCAN_MAX_INDEX,
    read_timeout_sec: float = CAMERA_SCAN_READ_TIMEOUT_SEC,
) -> list[dict[str, Any]]:
    """Probe indices >= 1 with DSHOW and lock the first readable RealSense RGB.

    On Windows index 2 is the historically verified RGB index and DirectShow is
    the backend; on Linux the V4L2 node with a RealSense/RGB name is preferred.
    Known non-RealSense devices and non-RGB channels are always skipped.
    """
    names = list_camera_device_names()
    max_index = max(1, int(max_index))
    if sys.platform.startswith("win"):
        start = REALSENSE_PREFERRED_INDEX or 2
        scan_order = [start] + [i for i in range(1, max_index + 1) if i != start]
        scan_order = [i for i in scan_order if 1 <= i <= max_index]
    else:
        # Linux/macOS: prefer a name-matched RGB node, then probe all indices.
        named = [i for i, name in enumerate(names) if name and _realsense_name_allowed(name)]
        start = named[0] if named else 0
        scan_order = [start] + [i for i in range(0, max_index + 1) if i != start]
    backend_name, backend_id = REALSENSE_BACKEND
    for index in scan_order:
        name = names[index] if index < len(names) else ""
        if name and not _realsense_name_allowed(name):
            continue
        cap, _ = _open_camera_capture(index, backend_id)
        if cap is None:
            continue
        try:
            frame = _read_camera_frame(cap, read_timeout_sec)
        finally:
            cap.release()
        if frame is None or frame.ndim != 3 or frame.shape[2] < 3:
            # Unreadable or non-color streams (depth / infrared) are not usable.
            continue
        height, width = frame.shape[:2]
        candidate = {
            "index": index,
            "backend": backend_name,
            "width": int(width),
            "height": int(height),
            "name": name,
            "channels": int(frame.shape[2]),
            "color": True,
        }
        filtered = filter_realsense_d435i_devices([candidate])
        if filtered:
            return filtered
    return []


def sanitize_capture_prefix(value: str, fallback: str = "capture") -> str:
    """Make a Windows-safe filename prefix while preserving Chinese text."""
    raw = str(value or "").strip()
    cleaned = "".join(
        "_" if ch in '<>:"/\\|?*' or ord(ch) < 32 else ch for ch in raw
    )
    cleaned = "_".join(cleaned.split()).strip(" .")
    if not cleaned:
        cleaned = fallback
    if cleaned.upper() in {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        "COM1",
        "COM2",
        "COM3",
        "COM4",
        "COM5",
        "COM6",
        "COM7",
        "COM8",
        "COM9",
        "LPT1",
        "LPT2",
        "LPT3",
        "LPT4",
        "LPT5",
        "LPT6",
        "LPT7",
        "LPT8",
        "LPT9",
    }:
        cleaned = f"_{cleaned}"
    return cleaned[:60]


def build_capture_path(
    directory: Path,
    prefix: str,
    score: float,
    when: float | None = None,
) -> Path:
    """Build a unique ``<prefix>_<timestamp>_s<score>.jpg`` target path."""
    stamp = time.strftime(
        "%Y%m%d_%H%M%S", time.localtime(time.time() if when is None else when)
    )
    safe_prefix = sanitize_capture_prefix(prefix)
    stem = f"{safe_prefix}_{stamp}_s{max(0.0, float(score)):.1f}"
    candidate = Path(directory) / f"{stem}.jpg"
    sequence = 2
    while candidate.exists():
        candidate = Path(directory) / f"{stem}_{sequence}.jpg"
        sequence += 1
    return candidate


def save_capture_frame(
    frame: Any,
    directory: Path,
    prefix: str,
    score: float,
    *,
    quality: int = CAPTURE_435I_JPEG_QUALITY,
    when: float | None = None,
) -> Path:
    """Create the target directory, encode JPEG in memory and write safely."""
    if frame is None or getattr(frame, "size", 0) == 0:
        raise ValueError("空图像，无法保存")
    target_dir = Path(directory)
    target_dir.mkdir(parents=True, exist_ok=True)
    path = build_capture_path(target_dir, prefix, score, when)
    ok, encoded = cv2.imencode(
        ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    if not ok:
        raise OSError("OpenCV JPEG 编码失败")
    path.write_bytes(encoded.tobytes())
    return path


def frame_sharpness(frame: Any) -> float:
    """Return the variance of the Laplacian; higher means a sharper frame."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return 0.0
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def select_sharpest_frame(frames: list[Any]) -> tuple[Any | None, float]:
    """Pick the frame with the highest Laplacian variance."""
    best: Any | None = None
    best_score = 0.0
    for frame in frames:
        if frame is None or getattr(frame, "size", 0) == 0:
            continue
        score = frame_sharpness(frame)
        if best is None or score > best_score:
            best = frame
            best_score = score
    return best, best_score


def roi_norm_to_pixels(
    roi_norm: tuple[float, float, float, float] | None, width: int, height: int
) -> tuple[int, int, int, int] | None:
    """Convert a normalized (x, y, w, h) ROI to clamped pixel bounds."""
    if roi_norm is None or width <= 0 or height <= 0:
        return None
    x, y, w, h = roi_norm
    x0 = int(round(min(max(x, 0.0), 1.0) * width))
    y0 = int(round(min(max(y, 0.0), 1.0) * height))
    x1 = int(round(min(max(x + w, 0.0), 1.0) * width))
    y1 = int(round(min(max(y + h, 0.0), 1.0) * height))
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    return x0, y0, x1 - x0, y1 - y0


def apply_desk_roi_mask(
    image: Any,
    roi_norm: tuple[float, float, float, float] | None,
    outside_factor: float = ROI_OUTSIDE_FACTOR,
) -> Any:
    """Dim everything outside the ROI while keeping original coordinates."""
    if image is None:
        return image
    if roi_norm is None:
        return image.copy()
    height, width = image.shape[:2]
    bounds = roi_norm_to_pixels(roi_norm, width, height)
    if bounds is None:
        return image.copy()
    x, y, w, h = bounds
    if w <= 0 or h <= 0:
        return image.copy()
    mask = np.full((height, width), float(outside_factor), dtype=np.float32)
    mask[y : y + h, x : x + w] = 1.0
    if image.ndim == 3:
        mask = mask[..., None]
    return np.clip(image.astype(np.float32) * mask, 0, 255).astype(image.dtype)


def _open_camera_capture(index: int, backend_id: int) -> tuple[cv2.VideoCapture | None, str]:
    """Open one index with one backend and request MJPG + 720p explicitly."""
    cap = cv2.VideoCapture(index, backend_id)
    if not cap.isOpened():
        cap.release()
        return None, "打开失败"
    # Some UVC cameras negotiate a format that OpenCV cannot decode; MJPG is
    # the most compatible fallback. If the driver ignores it, read() still works.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap, ""


def _read_camera_frame(cap: cv2.VideoCapture, timeout_sec: float) -> Any:
    """Read until one non-empty frame arrives or the deadline expires."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        ok, frame = cap.read()
        if ok and frame is not None and getattr(frame, "size", 0) > 0:
            return frame
        QApplication.processEvents()
        time.sleep(0.02)
    return None


def _frame_to_qimage(frame: Any) -> QImage:
    """Convert BGR/BGRA/gray OpenCV frame to a detached RGB QImage."""
    if frame.ndim == 2:
        rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
    elif frame.shape[2] == 4:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
    else:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()


def read_bgr_image(path: Path) -> Any:
    """Read a BGR image with Unicode-safe path handling."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def scan_camera_devices(
    max_index: int = CAMERA_SCAN_MAX_INDEX,
    read_timeout_sec: float = CAMERA_SCAN_READ_TIMEOUT_SEC,
) -> list[dict[str, Any]]:
    """Probe index 0..max_index and return only indices that deliver a frame."""
    found: list[dict[str, Any]] = []
    for index in range(max_index + 1):
        for backend_name, backend_id in CAMERA_BACKENDS:
            cap, _ = _open_camera_capture(index, backend_id)
            if cap is None:
                continue
            try:
                frame = _read_camera_frame(cap, read_timeout_sec)
            finally:
                cap.release()
            if frame is not None:
                h, w = frame.shape[:2]
                found.append(
                    {
                        "index": index,
                        "backend": backend_name,
                        "width": int(w),
                        "height": int(h),
                    }
                )
                break
    return found


def load_available_profiles() -> list[str]:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    profiles = list(cfg.get("profiles", {}).keys())
    active = cfg.get("active_profile")
    if active in profiles:
        profiles.remove(str(active))
        profiles.insert(0, str(active))
    return profiles


def check_server_health(
    base_url: str,
    expected_model: str | None = None,
    *,
    timeout: float = 4.0,
    attempts: int = 2,
    retry_delay: float = 0.8,
) -> tuple[bool, str]:
    """Probe /models; retry transient stalls and verify the configured model exists."""
    last_error = "离线或不可达"
    for attempt in range(max(1, int(attempts))):
        try:
            sess = requests.Session()
            sess.trust_env = False
            resp = sess.get(f"{base_url.rstrip('/')}/models", timeout=max(0.2, float(timeout)))
            if resp.status_code != 200:
                last_error = f"HTTP {resp.status_code}"
            else:
                data = resp.json()
                models = [
                    str(m.get("id") or m.get("name") or "")
                    for m in data.get("data", data.get("models", []))
                ]
                if expected_model and models:
                    wanted = expected_model.casefold()
                    if not any(model.casefold() == wanted for model in models):
                        return False, (
                            f"服务在线但未提供模型 {expected_model}"
                            f"（现有: {', '.join(models[:3])}）"
                        )
                return True, f"在线（{', '.join(models[:2]) or 'ready'}）"
        except Exception as exc:
            last_error = f"离线或不可达（{exc}）"
        if attempt + 1 < max(1, int(attempts)):
            time.sleep(max(0.0, float(retry_delay)))
    return False, last_error


def fit_window_geometry(
    available: QRect,
    preferred_size: tuple[int, int] = (1380, 860),
    margin: int = 24,
) -> QRect:
    """Clamp the preferred window size to the screen's available area and center it."""
    max_width = max(1, available.width() - 2 * max(0, int(margin)))
    max_height = max(1, available.height() - 2 * max(0, int(margin)))
    width = min(int(preferred_size[0]), max_width)
    height = min(int(preferred_size[1]), max_height)
    x = available.x() + (available.width() - width) // 2
    y = available.y() + (available.height() - height) // 2
    return QRect(x, y, width, height)


def clamp_frame_to_available(geometry: QRect, frame: QRect, available: QRect) -> QRect:
    """Shift a window so its outer frame (title bar included) stays on screen."""
    dx = 0
    if frame.left() < available.left():
        dx = available.left() - frame.left()
    elif frame.right() > available.right():
        dx = available.right() - frame.right()
    dy = 0
    if frame.top() < available.top():
        dy = available.top() - frame.top()
    elif frame.bottom() > available.bottom():
        dy = available.bottom() - frame.bottom()
    return geometry.translated(dx, dy)


def format_endpoint(base_url: str) -> str:
    """Return host:port for the top-bar status text (fall back to the raw URL)."""
    parsed = urlsplit(base_url or "")
    if parsed.netloc:
        return parsed.netloc
    return (base_url or "").rstrip("/")


def format_status_text(state: str, endpoint: str, model: str) -> str:
    """Compact status: ``● 在线 | <host>:<port> | <model>``."""
    parts = [part for part in (endpoint, model) if part]
    return "● " + state + (" | " + " | ".join(parts) if parts else "")


def format_remote_failure_status(result: RemoteActionResult, action: str = "start") -> str:
    """Concise top-bar failure text that keeps the root cause visible."""
    verb = "启动" if action == "start" else "释放"
    reason = (result.short_message or result.message or result.category or "未知错误").strip()
    if result.category and result.category not in reason:
        reason = f"{result.category}：{reason}"
    return f"● {verb}失败：{reason}"


class ScaledImageLabel(QLabel):
    """QLabel that keeps aspect ratio cleanly when resized."""

    roi_changed = Signal()

    def __init__(
        self,
        placeholder: str = "",
        parent: QWidget | None = None,
        enable_roi: bool = False,
    ) -> None:
        super().__init__(placeholder, parent)
        self._pixmap: QPixmap | None = None
        self._enable_roi = enable_roi
        self._roi_norm: tuple[float, float, float, float] | None = None
        self._drag_start: QPointF | None = None
        self._drag_current: QPointF | None = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(320, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(
            "QLabel { background-color: #181c24; color: #9aa4b2; border: 1px solid #2d3442; "
            "border-radius: 6px; padding: 6px; }"
        )
        if enable_roi:
            self.setCursor(Qt.CursorShape.CrossCursor)

    def set_image_pixmap(self, pixmap: QPixmap | None, placeholder: str = "") -> None:
        self._pixmap = pixmap
        if pixmap is None or pixmap.isNull():
            self.setPixmap(QPixmap())
            self.setText(placeholder)
        else:
            self.setText("")
            self._refresh_scaled()
        self.update()

    def set_image_path(self, path: Path | None, placeholder: str = "暂无图像") -> None:
        if path is None or not path.exists():
            self.set_image_pixmap(None, placeholder)
            return
        pix = QPixmap(str(path))
        self.set_image_pixmap(pix if not pix.isNull() else None, f"无法加载图像：{path.name}")

    # --- ROI helpers ---
    def roi_norm(self) -> tuple[float, float, float, float] | None:
        return self._roi_norm

    def set_roi_norm(self, roi_norm: tuple[float, float, float, float] | None) -> None:
        self._roi_norm = roi_norm
        self.update()
        self.roi_changed.emit()

    def clear_roi(self) -> None:
        self._drag_start = None
        self._drag_current = None
        self.set_roi_norm(None)

    def _display_rect(self) -> QRectF:
        pixmap = self.pixmap()
        if pixmap is None or pixmap.isNull():
            pixmap = self._pixmap
        if pixmap is None or pixmap.isNull():
            return QRectF()
        avail_w = max(self.width() - 12, 1)
        avail_h = max(self.height() - 12, 1)
        scale = min(avail_w / pixmap.width(), avail_h / pixmap.height())
        width = pixmap.width() * scale
        height = pixmap.height() * scale
        return QRectF((self.width() - width) / 2.0, (self.height() - height) / 2.0, width, height)

    def _widget_to_norm(self, pos: QPointF) -> tuple[float, float]:
        rect = self._display_rect()
        if rect.isEmpty():
            return 0.0, 0.0
        nx = (pos.x() - rect.left()) / rect.width()
        ny = (pos.y() - rect.top()) / rect.height()
        return min(max(nx, 0.0), 1.0), min(max(ny, 0.0), 1.0)

    def _rect_for_roi(self, roi: tuple[float, float, float, float]) -> QRectF:
        rect = self._display_rect()
        x, y, w, h = roi
        return QRectF(
            rect.left() + x * rect.width(),
            rect.top() + y * rect.height(),
            w * rect.width(),
            h * rect.height(),
        )

    def mousePressEvent(self, event) -> None:
        if (
            self._enable_roi
            and event.button() == Qt.MouseButton.LeftButton
            and self._pixmap is not None
            and not self._pixmap.isNull()
        ):
            pos = QPointF(event.position())
            self._drag_start = pos
            self._drag_current = pos
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._enable_roi and self._drag_start is not None:
            self._drag_current = QPointF(event.position())
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if (
            self._enable_roi
            and event.button() == Qt.MouseButton.LeftButton
            and self._drag_start is not None
        ):
            self._drag_current = QPointF(event.position())
            p1 = self._drag_start
            p2 = self._drag_current
            x1, y1 = self._widget_to_norm(p1)
            x2, y2 = self._widget_to_norm(p2)
            self._drag_start = None
            self._drag_current = None
            x0, x1 = sorted((x1, x2))
            y0, y1 = sorted((y1, y2))
            if x1 - x0 >= ROI_MIN_NORM_SIZE and y1 - y0 >= ROI_MIN_NORM_SIZE:
                self.set_roi_norm((x0, y0, x1 - x0, y1 - y0))
            else:
                self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if self._enable_roi and event.button() == Qt.MouseButton.LeftButton:
            self.clear_roi()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if not self._enable_roi:
            return
        roi = self._roi_norm
        drag_rect: QRectF | None = None
        if self._drag_start is not None and self._drag_current is not None:
            x1, y1 = self._widget_to_norm(self._drag_start)
            x2, y2 = self._widget_to_norm(self._drag_current)
            drag_rect = self._rect_for_roi(
                (min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))
            )
        if roi is None and drag_rect is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor("#22c55e"), 2, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        if roi is not None:
            painter.drawRect(self._rect_for_roi(roi))
        if drag_rect is not None:
            painter.drawRect(drag_rect)
        painter.end()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh_scaled()

    def _refresh_scaled(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        target = self.size()
        if target.width() <= 12 or target.height() <= 12:
            return
        scaled = self._pixmap.scaled(
            target.width() - 12,
            target.height() - 12,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)


class ElidedInfoLabel(QLabel):
    """Keep the full text for tooltips/logic while displaying an elided two-line summary."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__("", parent)
        self._full_text = ""
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(0)
        self.setWordWrap(False)
        self.setText(text)

    def setText(self, text: str) -> None:  # type: ignore[override]
        self._full_text = text or ""
        self.setToolTip(self._full_text)
        self._refresh_elided()

    def text(self) -> str:  # type: ignore[override]
        return self._full_text

    def displayed_text(self) -> str:
        """Text actually painted after Qt.ElideMiddle truncation."""
        return QLabel.text(self)

    def _refresh_elided(self) -> None:
        width = max(self.width() - 8, 40)
        fm = self.fontMetrics()
        lines = self._full_text.splitlines() or [""]
        shown = [fm.elidedText(line, Qt.TextElideMode.ElideMiddle, width) for line in lines]
        QLabel.setText(self, "\n".join(shown))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh_elided()


class AdaptiveStepsTable(QTableWidget):
    """Steps table with proportional column widths and a stretching reason column."""

    COLUMN_WEIGHTS = (0.07, 0.14, 0.12, 0.11, 0.08, 0.10, 0.11, 0.27)
    MIN_SECTION_WIDTHS = (40, 52, 52, 52, 42, 46, 52, 76)

    def __init__(self, rows: int, columns: int, parent: QWidget | None = None) -> None:
        super().__init__(rows, columns, parent)
        header = self.horizontalHeader()
        header.setMinimumSectionSize(32)
        # The last (reason) column is stretched by fit_columns() to the exact
        # remaining viewport width, so no horizontal scrollbar is needed.
        header.setStretchLastSection(False)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.setWordWrap(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.fit_columns()

    def fit_columns(self) -> None:
        count = self.columnCount()
        if count < 2:
            return
        total = self.viewport().width()
        if total <= 0:
            return
        weights = self.COLUMN_WEIGHTS[:count]
        weight_sum = sum(weights) or 1.0
        widths = [
            max(int(round(total * weights[i] / weight_sum)), self.MIN_SECTION_WIDTHS[i])
            for i in range(count - 1)
        ]
        last_width = total - sum(widths)
        if last_width < self.MIN_SECTION_WIDTHS[-1]:
            deficit = self.MIN_SECTION_WIDTHS[-1] - last_width
            for i in sorted(range(count - 1), key=lambda j: widths[j], reverse=True):
                reducible = min(deficit, widths[i] - self.MIN_SECTION_WIDTHS[i])
                widths[i] -= max(reducible, 0)
                deficit -= max(reducible, 0)
                if deficit <= 0:
                    break
            last_width = total - sum(widths)
        widths.append(max(last_width, 0))
        for i, width in enumerate(widths):
            self.setColumnWidth(i, width)


class HealthCheckWorker(QThread):
    finished_check = Signal(str, bool, str)

    def __init__(self, profile_name: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.profile_name = profile_name

    def run(self) -> None:
        try:
            profile = load_model_profile(CONFIG_PATH, self.profile_name)
            ok, msg = check_server_health(profile.base_url, profile.model)
            self.finished_check.emit(self.profile_name, ok, f"{profile.base_url} | {msg}")
        except Exception as exc:
            self.finished_check.emit(self.profile_name, False, f"配置读取失败：{exc}")


class RemoteModelWorker(QThread):
    """Run start/release off the GUI thread; network work never blocks the UI."""

    finished_action = Signal(str, object)

    def __init__(
        self,
        action: str,
        cfg: RemoteControlConfig,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.action = action
        self.cfg = cfg
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        try:
            if self.action == "start":
                result = start_remote_model(self.cfg, cancel_event=self._cancel)
            elif self.action == "release":
                result = release_remote_model(self.cfg)
            else:
                result = RemoteActionResult(
                    action=self.action,
                    ok=False,
                    status="failed",
                    message=f"未知远端控制动作：{self.action}",
                )
        except Exception as exc:  # noqa: BLE001 - report via signal
            result = RemoteActionResult(
                action=self.action,
                ok=False,
                status="failed",
                message=f"{type(exc).__name__}: {exc}",
            )
        self.finished_action.emit(self.action, result)


class RemoteDiagnosticDialog(QDialog):
    """Non-modal, scrollable, copyable remote failure diagnostics."""

    def __init__(
        self,
        title: str,
        diagnostic_text: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(900, 600)
        layout = QVBoxLayout(self)
        heading = QLabel(title)
        heading.setStyleSheet("font-weight: bold; color: #f87171;")
        layout.addWidget(heading)

        self.text_edit = QPlainTextEdit()
        self.text_edit.setReadOnly(True)
        self.text_edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.text_edit.setPlainText(diagnostic_text)
        layout.addWidget(self.text_edit, 1)

        button_row = QHBoxLayout()
        self.status_lbl = QLabel("")
        self.status_lbl.setStyleSheet("color: #9aa4b2;")
        button_row.addWidget(self.status_lbl, 1)
        self.copy_btn = QPushButton("复制诊断内容")
        self.copy_btn.clicked.connect(self._copy_diagnostic)
        button_row.addWidget(self.copy_btn)
        self.close_btn = QPushButton("关闭")
        self.close_btn.clicked.connect(self.close)
        button_row.addWidget(self.close_btn)
        layout.addLayout(button_row)

    def diagnostic_text(self) -> str:
        return self.text_edit.toPlainText()

    def _copy_diagnostic(self) -> None:
        text = self.diagnostic_text()
        QApplication.clipboard().setText(text)
        QApplication.processEvents()
        ok = QApplication.clipboard().text() == text
        self.status_lbl.setText(
            f"已复制 {len(text)} 个字符到剪贴板" if ok else "剪贴板不可用，请手动全选复制"
        )


class InferenceWorker(QThread):
    finished_plan = Signal(dict)
    failed_plan = Signal(str)

    def __init__(
        self,
        image_path: Path,
        scene: str,
        use_rag: bool,
        profile_name: str,
        retriever_bundle: tuple[Any, dict[str, Any]] | None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.image_path = image_path
        self.scene = scene
        self.use_rag = use_rag
        self.profile_name = profile_name
        self.retriever_bundle = retriever_bundle

    def run(self) -> None:
        try:
            profile = load_model_profile(CONFIG_PATH, self.profile_name)
            client = VLClient(profile)

            tag_sec = 0.0
            ret_ms = 0.0
            tags = ""
            hit_summaries: list[str] = []
            retriever_bundle = self.retriever_bundle

            if self.use_rag:
                if retriever_bundle is None:
                    retriever_bundle = create_retriever(CONFIG_PATH)
                retriever, rag_cfg = retriever_bundle
                top_k = int(rag_cfg.get("top_k", 8))
                include_mandatory = bool(rag_cfg.get("include_mandatory", True))
                tags, tag_sec = client.extract_scene_tags(
                    self.image_path, scene=self.scene, pre_screen_max_size=PRE_SCREEN_MAX_IMAGE_SIZE
                )
                t0 = time.perf_counter()
                hits = retriever.retrieve(
                    build_rag_query(self.scene, tags),
                    top_k=top_k,
                    include_mandatory=include_mandatory,
                    scene=self.scene,
                )
                ret_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                manual_ctx = format_rules_for_prompt(hits, header=f"Hybrid-RAG ({self.scene})")
                hit_summaries = [f"[{h.rule.rule_id}] {h.rule.title}：{h.rule.content}" for h in hits]
            else:
                manual_ctx = STATIC_MANUAL_PATH.read_text(encoding="utf-8")
                hit_summaries = ["使用静态基线手册 manuals/desk_manual_v1.md（R-01 ~ R-10）"]

            res = client.plan_image(self.image_path, manual_ctx, scene=self.scene)
            plan_sec = float(res.get("meta", {}).get("latency_sec", 0.0))
            total_sec = round(tag_sec + ret_ms / 1000.0 + plan_sec, 3)

            annotated_path: Path | None = None
            if res.get("schema_valid") and res.get("plan") is not None:
                tmp_out = Path(tempfile.gettempdir()) / f"vl_desktop_out_{int(time.time() * 1000)}.jpg"
                render_workflow_annotation(self.image_path, res["plan"], tmp_out, bbox_format=profile.bbox_format)
                annotated_path = tmp_out

            self.finished_plan.emit(
                {
                    "result": res,
                    "annotated_path": annotated_path,
                    "input_path": self.image_path,
                    "tag_sec": tag_sec,
                    "ret_ms": ret_ms,
                    "plan_sec": plan_sec,
                    "total_sec": total_sec,
                    "tags": tags,
                    "hit_summaries": hit_summaries,
                    "retriever_bundle": retriever_bundle,
                }
            )
        except Exception as exc:
            self.failed_plan.emit(str(exc))


class RealSenseCaptureWidget(QWidget):
    """Offline-only Intel RealSense D435i capture page.

    This widget never touches HTTP/SSH services and never falls back to the
    computer's built-in camera. Its only camera access is the filtered DSHOW
    RGB channel selected by :func:`scan_realsense_435i_devices`.
    """

    def __init__(
        self,
        output_root: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.output_root = (
            Path(output_root) if output_root is not None else CAPTURE_435I_ROOT
        )
        self.devices: list[dict[str, Any]] = []
        self.device: dict[str, Any] | None = None
        self.cap: cv2.VideoCapture | None = None
        self.last_frame: Any = None
        self.last_score: float = 0.0
        self.captured_files: list[Path] = []
        self.last_saved_path: Path | None = None
        self._scanned: bool = False
        self._scanning: bool = False
        self._scan_pending: bool = False
        self._capturing: bool = False
        self._active: bool = False
        self._preview_failures: int = 0

        self.preview_timer = QTimer(self)
        self.preview_timer.timeout.connect(self._on_preview_tick)

        self._build_ui()
        self.capture_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Space), self)
        self.capture_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self.capture_shortcut.activated.connect(self._capture_and_save)
        self.capture_shortcut.setEnabled(False)
        self.prefix_edit.installEventFilter(self)
        self._refresh_target_path(create=False)
        self._update_capture_stats()

    # --- UI ---
    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(8)

        device_row = QHBoxLayout()
        self.device_status_lbl = QLabel(
            "● 尚未扫描：等待检测 Intel RealSense D435i（不会使用电脑自带摄像头）"
        )
        self.device_status_lbl.setStyleSheet("color: #f59e0b; font-weight: bold;")
        self.device_status_lbl.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        device_row.addWidget(self.device_status_lbl, 1)
        self.rescan_btn = QPushButton("重新扫描 435i")
        self.rescan_btn.clicked.connect(self._rescan_devices)
        device_row.addWidget(self.rescan_btn)
        self.preview_toggle_btn = QPushButton("打开预览")
        self.preview_toggle_btn.setEnabled(False)
        self.preview_toggle_btn.clicked.connect(self._toggle_preview)
        device_row.addWidget(self.preview_toggle_btn)
        root_layout.addLayout(device_row)

        self.capture_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.capture_splitter.setObjectName("CaptureSplitter")
        self.capture_splitter.setHandleWidth(8)
        self.capture_splitter.setChildrenCollapsible(False)
        self.capture_splitter.setStyleSheet(
            "QSplitter::handle { background-color: #3b4a63; }"
            "QSplitter::handle:hover { background-color: #5b7bb0; }"
        )

        preview_panel = QWidget()
        preview_layout = QVBoxLayout(preview_panel)
        preview_layout.setContentsMargins(0, 0, 6, 0)
        preview_layout.setSpacing(6)
        self.preview_lbl = ScaledImageLabel(
            "等待扫描 Intel RealSense D435i（仅外接 RGB 通道）"
        )
        self.preview_lbl.setMinimumWidth(480)
        preview_layout.addWidget(self.preview_lbl, 1)
        self.sharpness_lbl = QLabel("实时清晰度（拉普拉斯方差）：--")
        self.sharpness_lbl.setStyleSheet("color: #9aa4b2;")
        preview_layout.addWidget(self.sharpness_lbl)
        self.capture_splitter.addWidget(preview_panel)

        control_panel = QWidget()
        control_layout = QVBoxLayout(control_panel)
        control_layout.setContentsMargins(4, 0, 4, 4)
        control_layout.setSpacing(8)

        save_box = QGroupBox("保存目录与场景")
        save_layout = QVBoxLayout(save_box)
        scene_row = QHBoxLayout()
        scene_row.addWidget(QLabel("场景分类:"))
        self.scene_combo = QComboBox()
        for scene, label in CAPTURE_435I_SCENES.items():
            self.scene_combo.addItem(f"{label} ({scene})", scene)
        self.scene_combo.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.scene_combo.currentIndexChanged.connect(self._on_scene_changed)
        scene_row.addWidget(self.scene_combo, 1)
        save_layout.addLayout(scene_row)

        prefix_row = QHBoxLayout()
        prefix_row.addWidget(QLabel("文件名前缀:"))
        self.prefix_edit = QLineEdit()
        self.prefix_edit.setPlaceholderText("可选；留空则使用场景分类")
        self.prefix_edit.setClearButtonEnabled(True)
        prefix_row.addWidget(self.prefix_edit, 1)
        save_layout.addLayout(prefix_row)

        save_layout.addWidget(QLabel("当前目标保存路径:"))
        self.target_path_lbl = QLabel("")
        self.target_path_lbl.setWordWrap(True)
        self.target_path_lbl.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.target_path_lbl.setStyleSheet(
            "background-color: #181c24; border: 1px solid #2d3442; "
            "border-radius: 6px; padding: 6px 8px; color: #dbe4f0;"
        )
        save_layout.addWidget(self.target_path_lbl)

        folder_row = QHBoxLayout()
        self.change_folder_btn = QPushButton("更换目录...")
        self.change_folder_btn.clicked.connect(self._choose_output_root)
        folder_row.addWidget(self.change_folder_btn, 1)
        self.open_folder_btn = QPushButton("打开保存文件夹")
        self.open_folder_btn.clicked.connect(self._open_target_folder)
        folder_row.addWidget(self.open_folder_btn, 1)
        save_layout.addLayout(folder_row)
        control_layout.addWidget(save_box)

        capture_box = QGroupBox("采集控制")
        capture_layout = QVBoxLayout(capture_box)
        self.capture_btn = QPushButton("抓拍并保存 (空格键)")
        self.capture_btn.setObjectName("PrimaryBtn")
        self.capture_btn.setMinimumHeight(46)
        self.capture_btn.clicked.connect(self._capture_and_save)
        capture_layout.addWidget(self.capture_btn)
        self.delete_last_btn = QPushButton("删除上一张")
        self.delete_last_btn.clicked.connect(self._delete_last_capture)
        capture_layout.addWidget(self.delete_last_btn)
        self.capture_count_lbl = QLabel("本次会话已采集：0 张")
        self.capture_count_lbl.setStyleSheet("color: #cdd6e5; font-weight: bold;")
        capture_layout.addWidget(self.capture_count_lbl)
        self.capture_status_lbl = QLabel(
            "操作流：扫描 435i → 打开预览 → 选择场景 → 抓拍并保存。"
        )
        self.capture_status_lbl.setWordWrap(True)
        self.capture_status_lbl.setStyleSheet("color: #9aa4b2;")
        capture_layout.addWidget(self.capture_status_lbl)
        control_layout.addWidget(capture_box)

        last_box = QGroupBox("最近 1 张保存")
        last_layout = QVBoxLayout(last_box)
        self.last_path_lbl = QLabel("尚未保存图像")
        self.last_path_lbl.setWordWrap(True)
        self.last_path_lbl.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.last_path_lbl.setStyleSheet("color: #9aa4b2;")
        last_layout.addWidget(self.last_path_lbl)
        self.last_thumb_lbl = QLabel("最近保存的图像缩略图")
        self.last_thumb_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.last_thumb_lbl.setMinimumHeight(130)
        self.last_thumb_lbl.setWordWrap(True)
        self.last_thumb_lbl.setStyleSheet(
            "background-color: #181c24; border: 1px solid #2d3442; "
            "border-radius: 6px; color: #9aa4b2;"
        )
        last_layout.addWidget(self.last_thumb_lbl)
        control_layout.addWidget(last_box)
        control_layout.addStretch(1)

        control_scroll = QScrollArea()
        control_scroll.setWidgetResizable(True)
        control_scroll.setFrameShape(QFrame.Shape.NoFrame)
        control_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        control_scroll.setMinimumWidth(360)
        control_scroll.setWidget(control_panel)
        self.capture_splitter.addWidget(control_scroll)
        self.capture_splitter.setStretchFactor(0, 1)
        self.capture_splitter.setStretchFactor(1, 0)
        self.capture_splitter.setSizes([820, 440])
        root_layout.addWidget(self.capture_splitter, 1)

    # --- Lifecycle / mode switching ---
    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self.activate()

    def activate(self) -> None:
        self._active = True
        self._refresh_target_path(create=True)
        self._update_shortcut_enabled()
        if not self._scanned and not self._scanning and not self._scan_pending:
            self._scan_pending = True
            QTimer.singleShot(0, self._run_pending_scan)

    def deactivate(self) -> None:
        self._active = False
        self._update_shortcut_enabled()
        self.stop_preview()

    def _run_pending_scan(self) -> None:
        self._scan_pending = False
        if self._active and not self._scanned and not self._scanning:
            self.rescan_devices()

    def _update_shortcut_enabled(self) -> None:
        if not hasattr(self, "capture_shortcut"):
            return
        self.capture_shortcut.setEnabled(
            self._active and QApplication.focusWidget() is not self.prefix_edit
        )

    def eventFilter(self, watched: Any, event: QEvent) -> bool:
        if watched is self.prefix_edit:
            if event.type() == QEvent.Type.FocusIn:
                self.capture_shortcut.setEnabled(False)
            elif event.type() == QEvent.Type.FocusOut:
                QTimer.singleShot(0, self._update_shortcut_enabled)
        return super().eventFilter(watched, event)

    # --- Directory / scene ---
    def current_target_dir(self) -> Path:
        scene = str(self.scene_combo.currentData() or "other")
        return self.output_root / scene

    def set_output_root(self, path: Path) -> None:
        self.output_root = Path(path)
        self._refresh_target_path(create=True)
        self.capture_status_lbl.setText(f"保存根目录已更换：{self.output_root}")

    def _refresh_target_path(self, *, create: bool) -> None:
        target = self.current_target_dir()
        if create:
            target.mkdir(parents=True, exist_ok=True)
        shown = str(target)
        if not shown.endswith(os.sep):
            shown += os.sep
        self.target_path_lbl.setText(shown)
        self.target_path_lbl.setToolTip(shown)

    def _on_scene_changed(self, _index: int) -> None:
        self._refresh_target_path(create=True)

    def _choose_output_root(self) -> None:
        start = self.output_root if self.output_root.exists() else ROOT_DIR
        selected = QFileDialog.getExistingDirectory(
            self, "选择 435i 图像保存根目录", str(start)
        )
        if selected:
            self.set_output_root(Path(selected))

    def _open_target_folder(self) -> None:
        target = self.current_target_dir()
        try:
            target.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self.capture_status_lbl.setText(f"无法创建保存目录：{exc}")
            return
        opened = QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))
        if not opened:
            self.capture_status_lbl.setText(f"无法打开保存文件夹：{target}")

    # --- Device scan / preview ---
    def _rescan_devices(self, _checked: bool = False) -> None:
        self.rescan_devices()

    def rescan_devices(self) -> None:
        if self._scanning:
            return
        self.stop_preview(placeholder="正在扫描 Intel RealSense D435i...")
        self._scanning = True
        self.rescan_btn.setEnabled(False)
        self.rescan_btn.setText("扫描中...")
        self.preview_toggle_btn.setEnabled(False)
        self.device_status_lbl.setText(
            "● 正在扫描 RealSense 435i（已跳过电脑自带摄像头索引 0）..."
        )
        self.device_status_lbl.setStyleSheet("color: #f59e0b; font-weight: bold;")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        error = ""
        devices: list[dict[str, Any]] = []
        try:
            devices = scan_realsense_435i_devices()
            self.device = select_realsense_435i_device(devices)
        except Exception as exc:  # noqa: BLE001 - surface scan errors inline
            error = f"{type(exc).__name__}: {exc}"
            self.device = None
        finally:
            QApplication.restoreOverrideCursor()
            self._scanning = False
            self._scanned = True
            self.rescan_btn.setEnabled(True)
            self.rescan_btn.setText("重新扫描 435i")

        self.devices = devices
        if self.device is None:
            self.preview_toggle_btn.setText("打开预览")
            self.preview_toggle_btn.setEnabled(False)
            self.preview_lbl.set_image_pixmap(
                None, "未检测到 Intel RealSense D435i（已屏蔽电脑自带摄像头）"
            )
            self.device_status_lbl.setText(f"● {CAPTURE_435I_NOT_FOUND}")
            self.device_status_lbl.setStyleSheet(
                "color: #ef4444; font-weight: bold;"
            )
            detail = f"\n扫描异常：{error}" if error else ""
            self.device_status_lbl.setToolTip(
                "仅扫描 DSHOW 外接 RGB 通道，index 0 与内置摄像头名称已屏蔽。"
                + detail
            )
            self.sharpness_lbl.setText("实时清晰度（拉普拉斯方差）：--")
            return

        index = int(self.device.get("index", -1))
        backend = str(self.device.get("backend") or "")
        width = int(self.device.get("width", 0))
        height = int(self.device.get("height", 0))
        raw_name = str(self.device.get("name") or "")
        self.device_status_lbl.setText(
            f"● 已锁定: Intel RealSense D435i | {width}x{height} | {backend}"
        )
        self.device_status_lbl.setStyleSheet("color: #22c55e; font-weight: bold;")
        if raw_name:
            tooltip = (
                f"{raw_name}\n索引 {index} | {backend} | {width}x{height} | RGB"
            )
        else:
            tooltip = (
                f"DirectShow 名称不可用，已按外接 DSHOW RGB 通道策略锁定"
                f"\n索引 {index} | {backend} | {width}x{height}"
            )
        self.device_status_lbl.setToolTip(tooltip)
        self.preview_toggle_btn.setText("打开预览")
        self.preview_toggle_btn.setEnabled(True)
        self.preview_lbl.set_image_pixmap(
            None,
            f"已锁定 Intel RealSense D435i（索引 {index}）。\n点击“打开预览”开始实时画面。",
        )
        self.sharpness_lbl.setText("实时清晰度（拉普拉斯方差）：--")

    def _toggle_preview(self) -> None:
        if self.cap is not None:
            self.stop_preview()
            self.capture_status_lbl.setText("预览已关闭，设备句柄已释放。")
            return
        if self.device is None:
            self.rescan_devices()
        if self.device is None:
            return
        self._open_preview()

    def _open_preview(self) -> bool:
        if self.cap is not None:
            return True
        if self.device is None:
            self.capture_status_lbl.setText(CAPTURE_435I_NOT_FOUND)
            return False
        index = int(self.device.get("index", -1))
        backend_name = str(self.device.get("backend") or "DSHOW").upper()
        backend_id = dict(CAMERA_BACKENDS).get(backend_name, CAMERA_BACKENDS[0][1])
        self.preview_toggle_btn.setEnabled(False)
        cap: cv2.VideoCapture | None = None
        frame: Any = None
        error = ""
        try:
            cap, open_error = _open_camera_capture(index, backend_id)
            if cap is None:
                error = open_error or "打开失败"
            else:
                frame = _read_camera_frame(cap, CAMERA_OPEN_READ_TIMEOUT_SEC)
                if frame is None:
                    error = f"{CAMERA_OPEN_READ_TIMEOUT_SEC:g} 秒内未读到有效帧"
                elif frame.ndim != 3 or frame.shape[2] < 3:
                    error = "检测到非 RGB 通道，已拒绝使用"
            if cap is None or frame is None or error:
                if cap is not None:
                    cap.release()
                self.preview_lbl.set_image_pixmap(
                    None, f"RealSense 435i 预览打开失败：{error}"
                )
                self.capture_status_lbl.setText(
                    f"无法打开 Intel RealSense D435i（索引 {index}）：{error}"
                )
                return False
        finally:
            self.preview_toggle_btn.setEnabled(True)

        self.cap = cap
        self._preview_failures = 0
        self.preview_toggle_btn.setText("关闭预览")
        self.capture_status_lbl.setText(
            f"预览已打开（索引 {index} / {backend_name}），空格键可抓拍并保存。"
        )
        self._show_preview_frame(frame)
        self.preview_timer.start(33)
        return True

    def stop_preview(self, placeholder: str | None = "预览已关闭") -> None:
        self.preview_timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self._preview_failures = 0
        self.last_frame = None
        self.preview_toggle_btn.setText("打开预览")
        if not self._scanning:
            self.preview_toggle_btn.setEnabled(self.device is not None)
        if placeholder is not None:
            self.preview_lbl.set_image_pixmap(None, placeholder)
        self.sharpness_lbl.setText("实时清晰度（拉普拉斯方差）：--")

    def _show_preview_frame(self, frame: Any) -> None:
        self.last_score = frame_sharpness(frame)
        self.preview_lbl.set_image_pixmap(QPixmap.fromImage(_frame_to_qimage(frame)))
        self.sharpness_lbl.setText(
            f"实时清晰度（拉普拉斯方差）：{self.last_score:.1f}"
        )

    def _on_preview_tick(self) -> None:
        if self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok or frame is None or getattr(frame, "size", 0) == 0:
            if self._preview_failures < CAMERA_READ_FAIL_LIMIT:
                self._preview_failures += 1
                return
            self._preview_failures = 0
            self.stop_preview("RealSense 预览读帧失败，设备已自动释放")
            self.capture_status_lbl.setText(
                "连续读帧失败，已释放 RealSense 设备。请重新扫描并打开预览。"
            )
            return
        self._preview_failures = 0
        self.last_frame = frame
        self._show_preview_frame(frame)

    # --- Capture / save / undo ---
    def _grab_sharpest_frame(self) -> tuple[Any | None, float, str]:
        if self.cap is None:
            return None, 0.0, "RealSense 预览未打开"
        for _ in range(CAMERA_DISCARD_FRAMES):
            self.cap.read()
            QApplication.processEvents()
        frames: list[Any] = []
        for _ in range(CAMERA_BURST_FRAMES):
            ok, frame = self.cap.read()
            if ok and frame is not None and getattr(frame, "size", 0) > 0:
                frames.append(frame)
            QApplication.processEvents()
        if not frames:
            return (
                None,
                0.0,
                f"连续读取 {CAMERA_BURST_FRAMES} 帧均失败，请检查设备占用或连接",
            )
        best, score = select_sharpest_frame(frames)
        return best, score, ""

    def _capture_and_save(self) -> bool:
        if self._capturing:
            return False
        if self.cap is None:
            self.capture_status_lbl.setText(
                "抓拍失败：请先完成 435i 扫描并打开预览（不会回退电脑自带摄像头）。"
            )
            return False

        self._capturing = True
        self.preview_timer.stop()
        self.capture_btn.setEnabled(False)
        try:
            best_frame, score, error = self._grab_sharpest_frame()
            if best_frame is None:
                self.capture_status_lbl.setText(f"抓拍失败：{error}")
                return False
            scene = str(self.scene_combo.currentData() or "other")
            prefix = self.prefix_edit.text().strip() or scene
            target_dir = self.current_target_dir()
            try:
                path = save_capture_frame(best_frame, target_dir, prefix, score)
            except Exception as exc:  # noqa: BLE001 - surface save errors inline
                self.capture_status_lbl.setText(
                    f"保存失败：{type(exc).__name__}: {exc}"
                )
                return False

            self.last_frame = best_frame
            self._show_preview_frame(best_frame)
            self.captured_files.append(path)
            self.last_saved_path = path
            self._update_capture_stats()
            self.capture_status_lbl.setText(
                f"已保存（清晰度 {score:.1f}）：{path.name}"
            )
            return True
        finally:
            self._capturing = False
            self.capture_btn.setEnabled(True)
            if self.cap is not None:
                self.preview_timer.start(33)

    def _delete_last_capture(self) -> bool:
        if not self.captured_files:
            self.capture_status_lbl.setText("没有可删除的上一张图像。")
            return False
        path = self.captured_files[-1]
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            self.capture_status_lbl.setText(f"删除失败：{exc}")
            return False
        self.captured_files.pop()
        self.last_saved_path = self.captured_files[-1] if self.captured_files else None
        self._update_capture_stats()
        self.capture_status_lbl.setText(f"已删除上一张：{path.name}")
        return True

    def _update_capture_stats(self) -> None:
        count = len(self.captured_files)
        self.capture_count_lbl.setText(f"本次会话已采集：{count} 张")
        self.delete_last_btn.setEnabled(count > 0)
        if count == 0:
            self.last_saved_path = None
            self.last_path_lbl.setText("尚未保存图像")
            self.last_path_lbl.setToolTip("")
            self.last_thumb_lbl.clear()
            self.last_thumb_lbl.setText("最近保存的图像缩略图")
            return

        path = self.captured_files[-1]
        self.last_saved_path = path
        self.last_path_lbl.setText(str(path))
        self.last_path_lbl.setToolTip(str(path))
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            frame = read_bgr_image(path)
            if frame is not None:
                pixmap = QPixmap.fromImage(_frame_to_qimage(frame))
        if not pixmap.isNull():
            self.last_thumb_lbl.setPixmap(
                pixmap.scaled(
                    300,
                    128,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        else:
            self.last_thumb_lbl.setText(f"无法加载缩略图：{path.name}")


class DesktopPlannerWindow(QMainWindow):
    def __init__(self, capture_only: bool = False) -> None:
        super().__init__()
        self.setWindowTitle("VL 桌面清理与会议桌巡检规划上位机")
        self.resize(1380, 860)
        self.setAcceptDrops(True)
        self._capture_only = bool(capture_only)
        self._mode = "planner"

        self.active_image_path: Path | None = None
        self.active_image_desc: str = ""
        self.active_image_captured_at: float | None = None
        self.last_output: dict[str, Any] | None = None
        self.retriever_bundle: tuple[Any, dict[str, Any]] | None = None
        self.server_ok: bool = False
        # Keep a persistent reference: a temporary QClipboard wrapper can lose
        # ownership of the text as soon as it is garbage-collected.
        self.clipboard = QApplication.clipboard()

        self.cap: cv2.VideoCapture | None = None
        self.last_camera_frame: Any = None
        self.last_camera_frame_ts: float = 0.0
        self.cam_backend_name: str = ""
        self.cam_index: int | None = None
        self.cam_read_failures: int = 0
        self.cam_scanned: bool = False
        self.cam_scanning: bool = False
        self.cam_opening: bool = False
        self.cam_timer = QTimer(self)
        self.cam_timer.timeout.connect(self._on_camera_tick)

        self.health_worker: HealthCheckWorker | None = None
        self.infer_worker: InferenceWorker | None = None
        self.remote_worker: RemoteModelWorker | None = None
        self._health_seq: int = 0
        self.remote_action_pending: bool = False
        self.remote_online: bool = False
        self.remote_state_known: bool = False
        self.remote_model_used: bool = False
        self.last_remote_diagnostic_text: str = ""
        self.last_remote_diagnostic_title: str = ""
        self.remote_diagnostic_dialog: RemoteDiagnosticDialog | None = None
        self._close_release_message: str = ""
        self._splitter_initialized: bool = False
        try:
            self.remote_cfg: RemoteControlConfig | None = load_remote_control_config(CONFIG_PATH)
        except Exception:
            self.remote_cfg = None

        self._apply_style()
        self._build_ui()
        self.health_timer = QTimer(self)
        self.health_timer.setInterval(12000)
        self.health_timer.timeout.connect(lambda: self._trigger_health_check(quiet=True))
        self._apply_initial_window_geometry()
        self._load_quick_sample(list(QUICK_SAMPLES.keys())[0])
        if self._capture_only:
            self._set_mode("capture")
        else:
            self.health_timer.start()
            self._trigger_health_check()

    def _apply_initial_window_geometry(self) -> None:
        """Start centered and inside the usable screen area (taskbar included)."""
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        self.setGeometry(fit_window_geometry(screen.availableGeometry()))

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        if not getattr(self, "_frame_fitted", False):
            self._frame_fitted = True
            QTimer.singleShot(0, self._fit_frame_to_screen)
        if not self._splitter_initialized:
            self._splitter_initialized = True
            QTimer.singleShot(0, self._apply_default_splitter_ratio)

    def _fit_frame_to_screen(self) -> None:
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            return
        self.setGeometry(
            clamp_frame_to_available(
                self.geometry(), self.frameGeometry(), screen.availableGeometry()
            )
        )

    def _apply_default_splitter_ratio(self) -> None:
        """Size the main splitter to the 42:58 (left:right) default while honoring min widths."""
        splitter = self.main_splitter
        total = max(splitter.width() - splitter.handleWidth(), 0)
        if total <= 0:
            total = sum(splitter.sizes())
        if total <= LEFT_PANEL_MIN_WIDTH + RIGHT_PANEL_MIN_WIDTH:
            return
        left = int(round(total * DEFAULT_LEFT_SPLIT_RATIO))
        left = max(LEFT_PANEL_MIN_WIDTH, min(left, total - RIGHT_PANEL_MIN_WIDTH))
        splitter.setSizes([left, total - left])

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #11141a;
                color: #e6ebf2;
                font-family: "Microsoft YaHei UI", "Microsoft YaHei", sans-serif;
                font-size: 13px;
            }
            QGroupBox {
                border: 1px solid #2a3140;
                border-radius: 8px;
                margin-top: 10px;
                padding: 10px;
                font-weight: bold;
                color: #cdd6e5;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 6px;
            }
            QPushButton {
                background-color: #232a38;
                border: 1px solid #384357;
                border-radius: 6px;
                padding: 7px 14px;
                color: #eef2f8;
            }
            QPushButton:hover {
                background-color: #2e384b;
                border-color: #4f6385;
            }
            QPushButton:disabled {
                background-color: #1a1f29;
                color: #6b7688;
                border-color: #242b38;
            }
            QPushButton#PrimaryBtn {
                background-color: #2563eb;
                border: 1px solid #3b82f6;
                font-weight: bold;
                font-size: 14px;
                padding: 10px 18px;
            }
            QPushButton#PrimaryBtn:hover {
                background-color: #1d4ed8;
            }
            QPushButton#PrimaryBtn:disabled {
                background-color: #1e2d4d;
                border-color: #253659;
                color: #7d8da6;
            }
            QComboBox, QPlainTextEdit, QTableWidget {
                background-color: #181c24;
                border: 1px solid #2d3442;
                border-radius: 6px;
                color: #e6ebf2;
            }
            QComboBox {
                padding: 5px 10px;
            }
            QTableWidget, QTableView {
                background-color: #181c24;
                alternate-background-color: #263244;
                color: #e6ebf2;
                gridline-color: #2a3140;
                selection-background-color: #1d4ed8;
                selection-color: #ffffff;
            }
            QTableWidget::item, QTableView::item {
                background-color: #181c24;
                color: #e6ebf2;
                padding: 4px;
            }
            QTableWidget::item:alternate, QTableView::item:alternate {
                background-color: #263244;
                color: #e6ebf2;
            }
            QTableCornerButton::section {
                background-color: #1f2633;
                border: none;
            }
            QTabWidget::pane {
                border: 1px solid #2a3140;
                border-radius: 6px;
                background-color: #141820;
            }
            QTabBar::tab {
                background-color: #1b202b;
                color: #9aa4b2;
                padding: 7px 10px;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                margin-right: 3px;
            }
            QTabBar::tab:selected {
                background-color: #2563eb;
                color: #ffffff;
                font-weight: bold;
            }
            QHeaderView::section {
                background-color: #1f2633;
                color: #d6deeb;
                padding: 6px;
                border: none;
                border-bottom: 1px solid #2f394a;
                font-weight: bold;
            }
            QFrame#MetricCard {
                background-color: #181d27;
                border: 1px solid #2a3242;
                border-radius: 6px;
                padding: 6px;
            }
            """
        )

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(12, 10, 12, 8)
        root_layout.setSpacing(10)

        # --- Top Bar ---
        top_bar = QHBoxLayout()
        mode_lbl = QLabel("模式:")
        mode_font = QFont()
        mode_font.setPointSize(11)
        mode_font.setBold(True)
        mode_lbl.setFont(mode_font)
        top_bar.addWidget(mode_lbl)
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("VL 规划推理", "planner")
        self.mode_combo.addItem("435i 图像采集", "capture")
        self.mode_combo.setMinimumContentsLength(8)
        self.mode_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.mode_combo.setToolTip("切换模式会自动释放另一模式占用的摄像头句柄")
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        top_bar.addWidget(self.mode_combo)

        top_bar.addSpacing(8)
        self.profile_combo = QComboBox()
        self.profile_combo.setMinimumContentsLength(16)
        self.profile_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.profile_combo.addItems(load_available_profiles())
        self.profile_combo.currentTextChanged.connect(
            lambda _: self._trigger_health_check(force=True)
        )
        top_bar.addWidget(self.profile_combo)

        self.health_lbl = QLabel("● 正在检测推理后端...")
        # IP:port + model must never be squeezed/elided at 1380x776.
        self.health_lbl.setMinimumWidth(360)
        self.health_lbl.setSizePolicy(
            QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.Preferred
        )
        self.health_lbl.setStyleSheet("color: #f59e0b; font-weight: bold;")
        top_bar.addWidget(self.health_lbl, 1)

        self.refresh_health_btn = QPushButton("刷新状态")
        self.refresh_health_btn.clicked.connect(lambda *_: self._trigger_health_check())
        top_bar.addWidget(self.refresh_health_btn)

        self.start_model_btn = QPushButton("启动模型")
        self.start_model_btn.setToolTip("通过 SSH 在远端后台启动 vl-model（端口 8001）")
        self.start_model_btn.clicked.connect(lambda: self._trigger_remote_action("start"))
        self.start_model_btn.setEnabled(False)
        top_bar.addWidget(self.start_model_btn)

        self.release_model_btn = QPushButton("释放模型")
        self.release_model_btn.setToolTip("仅释放监听 8001 且属于本会话托管的 vl-model 进程")
        self.release_model_btn.clicked.connect(lambda: self._trigger_remote_action("release"))
        self.release_model_btn.setEnabled(False)
        top_bar.addWidget(self.release_model_btn)

        self.diag_btn = QPushButton("诊断")
        self.diag_btn.setToolTip("查看最近一次远端启动/释放失败的完整诊断详情")
        self.diag_btn.setEnabled(False)
        self.diag_btn.clicked.connect(self._show_last_remote_diagnostic)
        top_bar.addWidget(self.diag_btn)
        if self.remote_cfg is None:
            tip = "远端控制配置读取失败，已禁用远端启停按钮"
            self.start_model_btn.setToolTip(tip)
            self.release_model_btn.setToolTip(tip)

        root_layout.addLayout(top_bar)

        # --- Main Splitter ---
        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.setObjectName("MainSplitter")
        self.main_splitter.setHandleWidth(8)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setStyleSheet(
            "QSplitter::handle { background-color: #3b4a63; }"
            "QSplitter::handle:hover { background-color: #5b7bb0; }"
        )
        root_layout.addWidget(self.main_splitter, stretch=1)

        # Left Panel: Input & Camera & Parameters
        left_widget = QWidget()
        left_widget.setObjectName("LeftPanel")
        left_widget.setMinimumWidth(LEFT_PANEL_MIN_WIDTH)
        left_widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 6, 0)
        left_layout.setSpacing(8)

        # Input Mode Tabs
        self.input_tabs = QTabWidget()
        self.input_tabs.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        # Tab 1: Quick Samples
        sample_tab = QWidget()
        sample_layout = QVBoxLayout(sample_tab)
        self.sample_combo = QComboBox()
        self.sample_combo.setMinimumWidth(0)
        self.sample_combo.setMinimumContentsLength(10)
        self.sample_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.sample_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.sample_combo.addItems(list(QUICK_SAMPLES.keys()))
        sample_layout.addWidget(QLabel("选择内置典型样例（自动匹配场景模式）："))
        sample_layout.addWidget(self.sample_combo)
        sample_layout.addStretch(1)
        self.input_tabs.addTab(sample_tab, "内置快捷样例")

        # Tab 2: Local File
        file_tab = QWidget()
        file_layout = QVBoxLayout(file_tab)
        open_file_btn = QPushButton("选择本地桌面 RGB 图片...")
        open_file_btn.setMinimumWidth(0)
        open_file_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        open_file_btn.clicked.connect(self._choose_local_image)
        file_layout.addWidget(open_file_btn)
        file_hint = QLabel("提示：也可以直接将本地 jpg / png / webp 图片拖放到窗口中。")
        file_hint.setStyleSheet("color: #9aa4b2;")
        file_hint.setWordWrap(True)
        file_layout.addWidget(file_hint)
        file_layout.addStretch(1)
        self.input_tabs.addTab(file_tab, "本地图片文件")

        # Tab 3: USB Camera
        cam_tab = QWidget()
        cam_layout = QVBoxLayout(cam_tab)
        cam_row1 = QHBoxLayout()
        cam_row1.addWidget(QLabel("摄像头编号:"))
        self.cam_idx_combo = QComboBox()
        self.cam_idx_combo.setMinimumWidth(0)
        self.cam_idx_combo.setMinimumContentsLength(8)
        self.cam_idx_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.cam_idx_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        cam_row1.addWidget(self.cam_idx_combo, 1)
        cam_layout.addLayout(cam_row1)

        cam_row2 = QHBoxLayout()
        self.cam_scan_btn = QPushButton("扫描可用摄像头")
        self.cam_scan_btn.setMinimumWidth(0)
        self.cam_scan_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.cam_scan_btn.clicked.connect(self._scan_cameras)
        cam_row2.addWidget(self.cam_scan_btn, 1)
        self.cam_toggle_btn = QPushButton("打开摄像头")
        self.cam_toggle_btn.setMinimumWidth(0)
        self.cam_toggle_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.cam_toggle_btn.clicked.connect(self._toggle_camera)
        cam_row2.addWidget(self.cam_toggle_btn, 1)
        cam_layout.addLayout(cam_row2)

        cam_row3 = QHBoxLayout()
        self.cam_snap_plan_btn = QPushButton("抓拍并立即规划")
        self.cam_snap_plan_btn.setEnabled(False)
        self.cam_snap_plan_btn.setMinimumWidth(0)
        self.cam_snap_plan_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.cam_snap_plan_btn.clicked.connect(lambda: self._capture_camera_frame(auto_plan=True))
        cam_row3.addWidget(self.cam_snap_plan_btn, 1)

        self.cam_snap_only_btn = QPushButton("仅抓拍画面")
        self.cam_snap_only_btn.setEnabled(False)
        self.cam_snap_only_btn.setMinimumWidth(0)
        self.cam_snap_only_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.cam_snap_only_btn.clicked.connect(lambda: self._capture_camera_frame(auto_plan=False))
        cam_row3.addWidget(self.cam_snap_only_btn, 1)
        cam_layout.addLayout(cam_row3)

        cam_hint = QLabel("事件触发单帧模式：保持桌面完整入镜、光线充足，点击抓拍即冻结当前帧送入规划。")
        cam_hint.setStyleSheet("color: #9aa4b2;")
        cam_hint.setWordWrap(True)
        cam_layout.addWidget(cam_hint)
        self.input_tabs.addTab(cam_tab, "USB 摄像头直连")

        self.input_tabs.setMaximumHeight(190)
        left_layout.addWidget(self.input_tabs)

        # Scene Mode Box
        scene_box = QGroupBox("场景模式")
        scene_layout = QHBoxLayout(scene_box)
        self.scene_workstation_rb = QRadioButton("个人工位 (workstation)")
        self.scene_meeting_rb = QRadioButton("会议桌巡检清场 (meeting_table)")
        self.scene_workstation_rb.setChecked(True)
        self.scene_group = QButtonGroup(self)
        self.scene_group.addButton(self.scene_workstation_rb)
        self.scene_group.addButton(self.scene_meeting_rb)
        scene_layout.addWidget(self.scene_workstation_rb)
        scene_layout.addWidget(self.scene_meeting_rb)
        left_layout.addWidget(scene_box)

        # Input Preview
        preview_box = QGroupBox("当前输入画面 / 摄像头实时预览")
        preview_layout = QVBoxLayout(preview_box)
        self.input_image_lbl = ScaledImageLabel(
            "请选择样例、拖入图片或打开 USB 摄像头（可拖拽框选桌面 ROI）",
            enable_roi=True,
        )
        preview_layout.addWidget(self.input_image_lbl)
        self.input_info_lbl = ElidedInfoLabel("未选择输入图像")
        self.input_info_lbl.setStyleSheet("color: #9aa4b2;")
        preview_layout.addWidget(self.input_info_lbl)

        roi_row = QHBoxLayout()
        self.roi_hint_lbl = QLabel("ROI：未设置（全图推理）")
        self.roi_hint_lbl.setStyleSheet("color: #9aa4b2;")
        roi_row.addWidget(self.roi_hint_lbl, 1)
        self.clear_roi_btn = QPushButton("清除 ROI")
        self.clear_roi_btn.setEnabled(False)
        self.clear_roi_btn.clicked.connect(self._clear_roi)
        roi_row.addWidget(self.clear_roi_btn)
        preview_layout.addLayout(roi_row)

        left_layout.addWidget(preview_box, stretch=1)

        # Action Button & Progress
        self.rag_checkbox = QCheckBox("开启本地 Hybrid-RAG 动态规则检索")
        self.rag_checkbox.setChecked(True)
        left_layout.addWidget(self.rag_checkbox)
        self.run_btn = QPushButton("开始规划推理")
        self.run_btn.setObjectName("PrimaryBtn")
        self.run_btn.clicked.connect(self._start_inference)
        left_layout.addWidget(self.run_btn)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(False)
        self.progress_bar.setFixedHeight(8)
        left_layout.addWidget(self.progress_bar)

        self.main_splitter.addWidget(left_widget)

        # Right Panel: Result Image + Metrics + Structured Output
        self.right_splitter = QSplitter(Qt.Orientation.Vertical)
        self.right_splitter.setObjectName("RightPanel")
        self.right_splitter.setMinimumWidth(RIGHT_PANEL_MIN_WIDTH)
        self.right_splitter.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )

        # Top Right: Annotated Image + Metrics
        top_right = QWidget()
        tr_layout = QVBoxLayout(top_right)
        tr_layout.setContentsMargins(6, 0, 0, 4)
        tr_layout.setSpacing(8)

        res_header = QHBoxLayout()
        res_header.addWidget(QLabel("规划结果与中文 2D 红框可视化标注"))
        res_header.addStretch(1)
        self.save_img_btn = QPushButton("保存标注图...")
        self.save_img_btn.setEnabled(False)
        self.save_img_btn.clicked.connect(self._save_annotated_image)
        res_header.addWidget(self.save_img_btn)
        tr_layout.addLayout(res_header)

        self.result_image_lbl = ScaledImageLabel("点击左侧「开始规划推理」或「抓拍并立即规划」查看标注结果")
        tr_layout.addWidget(self.result_image_lbl, stretch=1)

        # Metrics row
        metrics_grid = QGridLayout()
        self.metric_labels: dict[str, QLabel] = {}
        for idx, (key, title) in enumerate(
            [("tag", "初筛耗时"), ("rag", "RAG 检索"), ("plan", "主规划耗时"), ("total", "端到端总计")]
        ):
            card = QFrame()
            card.setObjectName("MetricCard")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(8, 4, 8, 4)
            t_lbl = QLabel(title)
            t_lbl.setStyleSheet("color: #9aa4b2; font-size: 11px;")
            v_lbl = QLabel("--")
            v_lbl.setStyleSheet("color: #ffffff; font-size: 15px; font-weight: bold;")
            cl.addWidget(t_lbl)
            cl.addWidget(v_lbl)
            metrics_grid.addWidget(card, 0, idx)
            self.metric_labels[key] = v_lbl
        tr_layout.addLayout(metrics_grid)

        self.summary_lbl = QLabel("场景概括：等待推理...")
        self.summary_lbl.setWordWrap(True)
        self.summary_lbl.setStyleSheet(
            "background-color: #172033; border: 1px solid #26395c; border-radius: 6px; padding: 7px 10px;"
        )
        tr_layout.addWidget(self.summary_lbl)

        self.right_splitter.addWidget(top_right)

        # Bottom Right: Tabs (Steps Table / Rules / JSON)
        bottom_right = QWidget()
        br_layout = QVBoxLayout(bottom_right)
        br_layout.setContentsMargins(6, 4, 0, 0)

        self.result_tabs = QTabWidget()
        self.result_tabs.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.result_tabs.tabBar().setElideMode(Qt.TextElideMode.ElideNone)
        self.result_tabs.tabBar().setUsesScrollButtons(False)

        # Tab A: Steps Table
        self.steps_table = AdaptiveStepsTable(0, 8)
        self.steps_table.setHorizontalHeaderLabels(
            ["步骤", "目标物体", "动作技能", "目标分区", "前置依赖", "安全属性", "命中规则", "理由"]
        )
        self.steps_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.steps_table.setAlternatingRowColors(True)
        self.result_tabs.addTab(self.steps_table, "结构化动作步骤")

        # Tab B: Hit Rules
        self.rules_text = QPlainTextEdit()
        self.rules_text.setReadOnly(True)
        self.rules_text.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.rules_text.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.result_tabs.addTab(self.rules_text, "命中规则摘要")

        # Tab C: Standard JSON
        json_tab = QWidget()
        json_layout = QVBoxLayout(json_tab)
        json_btn_row = QHBoxLayout()
        self.copy_json_btn = QPushButton("复制 JSON")
        self.copy_json_btn.setEnabled(False)
        self.copy_json_btn.clicked.connect(self._copy_json)
        self.export_json_btn = QPushButton("导出 JSON...")
        self.export_json_btn.setEnabled(False)
        self.export_json_btn.clicked.connect(self._export_json)
        json_btn_row.addWidget(self.copy_json_btn)
        json_btn_row.addWidget(self.export_json_btn)
        json_btn_row.addStretch(1)
        json_layout.addLayout(json_btn_row)

        self.json_text = QPlainTextEdit()
        self.json_text.setReadOnly(True)
        self.json_text.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.json_text.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        json_layout.addWidget(self.json_text)
        self.result_tabs.addTab(json_tab, "标准 WorkflowPlan JSON")

        br_layout.addWidget(self.result_tabs)
        self.right_splitter.addWidget(bottom_right)
        self.right_splitter.setSizes([470, 310])

        self.main_splitter.addWidget(self.right_splitter)
        self.main_splitter.setStretchFactor(0, 42)
        self.main_splitter.setStretchFactor(1, 58)
        self.main_splitter.setSizes([560, 780])

        self.capture_widget = RealSenseCaptureWidget(parent=central)
        self.capture_widget.setVisible(False)
        root_layout.addWidget(self.capture_widget, stretch=1)

        self.setStatusBar(QStatusBar(self))
        self.statusBar().showMessage("就绪：可直接双击样例、拖入图片或连接 USB 摄像头开始规划。")
        self.input_tabs.currentChanged.connect(self._on_input_tab_changed)
        self.sample_combo.currentTextChanged.connect(self._load_quick_sample)
        self.input_image_lbl.roi_changed.connect(self._on_roi_changed)

    # --- Mode switching ---
    def _on_mode_changed(self, index: int) -> None:
        mode = "capture" if self.mode_combo.itemData(index) == "capture" else "planner"
        self._set_mode(mode)

    def _set_planner_controls_visible(self, visible: bool) -> None:
        for widget in (
            self.profile_combo,
            self.health_lbl,
            self.refresh_health_btn,
            self.start_model_btn,
            self.release_model_btn,
            self.diag_btn,
        ):
            widget.setVisible(visible)

    def _pause_planner_network(self) -> None:
        self.health_timer.stop()
        self._health_seq += 1

    def _set_mode(self, mode: str) -> None:
        mode = "capture" if mode == "capture" else "planner"
        if mode == self._mode:
            return
        combo_index = 1 if mode == "capture" else 0
        if self.mode_combo.currentIndex() != combo_index:
            self.mode_combo.blockSignals(True)
            self.mode_combo.setCurrentIndex(combo_index)
            self.mode_combo.blockSignals(False)

        if mode == "capture":
            self._stop_camera()
            self._pause_planner_network()
            self._set_planner_controls_visible(False)
            self.main_splitter.setVisible(False)
            self.capture_widget.setVisible(True)
            if self.isVisible():
                self.capture_widget.activate()
            self._mode = "capture"
            self.setWindowTitle("RealSense 435i 图像采集（离线）")
            self.statusBar().showMessage(
                "已切换至 435i 图像采集（纯本地离线，不调用大模型/远端服务）。"
            )
            return

        self.capture_widget.deactivate()
        self.capture_widget.setVisible(False)
        self.main_splitter.setVisible(True)
        self._set_planner_controls_visible(True)
        self._mode = "planner"
        self.setWindowTitle("VL 桌面清理与会议桌巡检规划上位机")
        self.statusBar().showMessage("已切换至 VL 规划推理。")
        self.health_timer.start()
        self._trigger_health_check(quiet=True)

    # --- Helpers ---
    def _current_scene(self) -> str:
        return "meeting_table" if self.scene_meeting_rb.isChecked() else "workstation"

    def _set_scene(self, scene: str) -> None:
        if scene == "meeting_table":
            self.scene_meeting_rb.setChecked(True)
        else:
            self.scene_workstation_rb.setChecked(True)

    def clear_result_panel(self, status_text: str) -> None:
        """Reset every right-side result widget so stale output never survives."""
        self.last_output = None
        self.result_image_lbl.set_image_pixmap(None, "等待推理结果...")
        self.save_img_btn.setEnabled(False)
        for value_lbl in self.metric_labels.values():
            value_lbl.setText("--")
        self.summary_lbl.setText(status_text)
        self.steps_table.clearSpans()
        self.steps_table.setRowCount(0)
        self.rules_text.clear()
        self.json_text.clear()
        self.copy_json_btn.setEnabled(False)
        self.export_json_btn.setEnabled(False)

    # --- ROI ---
    def _clear_roi(self) -> None:
        self.input_image_lbl.clear_roi()

    def _on_roi_changed(self) -> None:
        roi = self.input_image_lbl.roi_norm()
        self.clear_roi_btn.setEnabled(roi is not None)
        if roi is None:
            self.roi_hint_lbl.setText("ROI：未设置（全图推理）")
            return
        x, y, w, h = roi
        self.roi_hint_lbl.setText(
            f"ROI：x={x:.2f} y={y:.2f} w={w:.2f} h={h:.2f}（框外压暗 85%）"
        )

    # --- Drag & Drop ---
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if Path(url.toLocalFile()).suffix.lower() in IMAGE_EXTS:
                    event.acceptProposedAction()
                    return

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            path = Path(url.toLocalFile())
            if path.exists() and path.suffix.lower() in IMAGE_EXTS:
                self._stop_camera()
                self.input_tabs.setCurrentIndex(1)
                self._set_active_image(path, f"拖入本地图片：{path.name}")
                break

    # --- Input Handlers ---
    def _on_input_tab_changed(self, idx: int) -> None:
        if idx != 2 and self.cap is not None:
            self._stop_camera()
        if idx == 0:
            self._load_quick_sample(self.sample_combo.currentText())
        if idx == 2 and not self.cam_scanned and self.cap is None:
            self._scan_cameras()

    def _load_quick_sample(self, name: str) -> None:
        info = QUICK_SAMPLES.get(name)
        if not info:
            return
        self._set_scene(info["scene"])
        img_path = ROOT_DIR / info["path"]
        self._set_active_image(img_path, f"内置样例：{name} ({img_path.name})")

    def _choose_local_image(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择本地桌面图片",
            str(ROOT_DIR),
            "图像文件 (*.jpg *.jpeg *.png *.bmp *.webp)",
        )
        if file_path:
            p = Path(file_path)
            self._set_active_image(p, f"本地图片：{p.name}")

    def _set_active_image(
        self,
        path: Path,
        desc: str,
        captured_at: float | None = None,
        *,
        keep_roi: bool = False,
    ) -> None:
        self.active_image_path = path
        self.active_image_desc = desc
        self.active_image_captured_at = captured_at
        # Sample/local-image switches start with a fresh ROI. A camera recapture
        # keeps the normalized ROI the user drew on the live preview; the masked
        # temp file is still regenerated from the new frame in _start_inference.
        if not keep_roi:
            self.input_image_lbl.clear_roi()
        self.input_image_lbl.set_image_path(path)
        self.input_info_lbl.setText(desc)
        self.input_info_lbl.setToolTip(f"{desc}\n输入图像：{path}")
        self.clear_result_panel("已更新输入画面，等待开始推理...")
        self.statusBar().showMessage(f"已加载输入图像：{path}")

    # --- USB Camera ---
    def _scan_cameras(self, _checked: bool = False) -> None:
        if self.cam_scanning or self.cam_opening:
            return
        if self.cap is not None:
            self._stop_camera()
        previous = self.cam_idx_combo.currentData() or {}
        self.cam_scanning = True
        self.cam_scan_btn.setEnabled(False)
        self.cam_scan_btn.setText("扫描中...")
        self.input_info_lbl.setText(
            f"正在探测摄像头编号 0-{CAMERA_SCAN_MAX_INDEX}（DSHOW / MSMF），请稍候..."
        )
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            devices = scan_camera_devices()
        finally:
            QApplication.restoreOverrideCursor()
            self.cam_scanning = False
            self.cam_scan_btn.setEnabled(True)
            self.cam_scan_btn.setText("扫描可用摄像头")

        self.cam_scanned = True
        self.cam_idx_combo.blockSignals(True)
        self.cam_idx_combo.clear()
        if devices:
            for dev in devices:
                label = (
                    f"编号 {dev['index']} | {dev['backend']} | "
                    f"{dev['width']}x{dev['height']}"
                )
                self.cam_idx_combo.addItem(label, dev)
            for pos in range(self.cam_idx_combo.count()):
                data = self.cam_idx_combo.itemData(pos) or {}
                if data.get("index") == previous.get("index"):
                    self.cam_idx_combo.setCurrentIndex(pos)
                    break
            self.input_info_lbl.setText(
                f"扫描完成：发现 {len(devices)} 个能出帧的摄像头，请选择后点击“打开摄像头”。"
            )
        else:
            # No verified device: keep manual indices available instead of a
            # dead combo box, but label them clearly as unverified.
            for index in range(CAMERA_SCAN_MAX_INDEX + 1):
                self.cam_idx_combo.addItem(
                    f"编号 {index}（未验证）",
                    {"index": index, "backend": "", "width": 0, "height": 0},
                )
            self.input_info_lbl.setText(
                "未探测到能出帧的摄像头。请检查 USB 连接、设备管理器状态或是否被其他程序占用。"
            )
        self.cam_idx_combo.blockSignals(False)

    def _toggle_camera(self) -> None:
        if self.cam_opening or self.cam_scanning:
            return
        if self.cap is not None:
            self._stop_camera()
            self.input_info_lbl.setText("摄像头已关闭。")
            return
        if self.cam_idx_combo.count() == 0:
            self._scan_cameras()
            if self.cam_idx_combo.count() == 0:
                return

        data = self.cam_idx_combo.currentData() or {}
        try:
            cam_idx = int(data.get("index", self.cam_idx_combo.currentIndex()))
        except (TypeError, ValueError):
            cam_idx = self.cam_idx_combo.currentIndex()
        preferred = str(data.get("backend") or "")
        backend_ids = dict(CAMERA_BACKENDS)
        attempts: list[str] = []
        if preferred in backend_ids:
            attempts.append(preferred)
        attempts.extend(name for name, _ in CAMERA_BACKENDS if name not in attempts)

        self.cam_opening = True
        self.cam_toggle_btn.setEnabled(False)
        self.input_info_lbl.setText(f"正在打开摄像头编号 {cam_idx} ...")
        cap: cv2.VideoCapture | None = None
        first_frame: Any = None
        chosen_backend = ""
        failures: list[str] = []
        try:
            for backend_name in attempts:
                candidate, err = _open_camera_capture(cam_idx, backend_ids[backend_name])
                if candidate is None:
                    failures.append(f"{backend_name}: {err}")
                    continue
                frame = _read_camera_frame(candidate, CAMERA_OPEN_READ_TIMEOUT_SEC)
                if frame is None:
                    candidate.release()
                    failures.append(
                        f"{backend_name}: 已打开，但 {CAMERA_OPEN_READ_TIMEOUT_SEC:g} 秒内未读到有效帧"
                    )
                    continue
                cap = candidate
                first_frame = frame
                chosen_backend = backend_name
                break

            if cap is None or first_frame is None:
                detail = "\n".join(failures) or "没有可尝试的采集后端"
                QMessageBox.warning(
                    self,
                    "无法获取摄像头画面",
                    f"摄像头编号 {cam_idx} 打开失败或无有效画面：\n{detail}\n\n"
                    "请确认：\n"
                    "1. 设备已连接且未被其他软件占用；\n"
                    "2. 点击“扫描可用摄像头”选择真实出帧的编号；\n"
                    "3. 外接摄像头优先使用 USB 3.0 接口。",
                )
                self.input_info_lbl.setText(f"摄像头编号 {cam_idx} 不可用：{detail}")
                self.input_image_lbl.set_image_pixmap(None, "摄像头无有效画面")
                return

            self.cap = cap
            self.cam_index = cam_idx
            self.cam_backend_name = chosen_backend
            self.cam_read_failures = 0
            self.last_camera_frame = first_frame
            self.last_camera_frame_ts = time.monotonic()
            self._show_camera_frame(first_frame)
            self.cam_toggle_btn.setText("关闭摄像头")
            self.cam_snap_plan_btn.setEnabled(True)
            self.cam_snap_only_btn.setEnabled(True)
            h, w = first_frame.shape[:2]
            self.input_info_lbl.setText(
                f"USB 摄像头 {cam_idx}（{chosen_backend}）实时预览中：{w}x{h}"
            )
            self.cam_timer.start(33)
        finally:
            self.cam_opening = False
            self.cam_toggle_btn.setEnabled(True)

    def _stop_camera(self) -> None:
        self.cam_timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.cam_toggle_btn.setText("打开摄像头")
        self.cam_snap_plan_btn.setEnabled(False)
        self.cam_snap_only_btn.setEnabled(False)
        self.last_camera_frame = None
        self.last_camera_frame_ts = 0.0
        self.cam_read_failures = 0
        self.cam_backend_name = ""
        self.cam_index = None

    def _show_camera_frame(self, frame: Any) -> None:
        self.input_image_lbl.set_image_pixmap(QPixmap.fromImage(_frame_to_qimage(frame)))

    def _on_camera_tick(self) -> None:
        if self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok or frame is None or getattr(frame, "size", 0) == 0:
            self.cam_read_failures += 1
            if self.cam_read_failures >= CAMERA_READ_FAIL_LIMIT:
                bad_index = self.cam_index
                bad_backend = self.cam_backend_name
                self._stop_camera()
                msg = (
                    f"摄像头编号 {bad_index}（{bad_backend}）连续 "
                    f"{CAMERA_READ_FAIL_LIMIT} 次读帧失败，设备已自动释放。\n"
                    "可能原因：被其他程序占用、USB 连接松动、驱动异常或编号不对。"
                )
                self.input_info_lbl.setText(msg)
                self.input_image_lbl.set_image_pixmap(None, "摄像头读帧失败，设备已释放")
                QMessageBox.warning(self, "摄像头读帧失败", msg)
            return
        self.cam_read_failures = 0
        self.last_camera_frame = frame
        self.last_camera_frame_ts = time.monotonic()
        self._show_camera_frame(frame)

    def _capture_sharpest_camera_frame(self) -> tuple[Any | None, float, str]:
        """Drop stale buffers, sample a short burst, keep the sharpest frame."""
        if self.cap is None:
            return None, 0.0, "摄像头未打开"
        for _ in range(CAMERA_DISCARD_FRAMES):
            self.cap.read()
            QApplication.processEvents()
        frames: list[Any] = []
        for _ in range(CAMERA_BURST_FRAMES):
            ok, frame = self.cap.read()
            if ok and frame is not None and getattr(frame, "size", 0) > 0:
                frames.append(frame)
            QApplication.processEvents()
        if not frames:
            return None, 0.0, f"连续读取 {CAMERA_BURST_FRAMES} 帧均失败，请检查设备占用或连接"
        best, score = select_sharpest_frame(frames)
        return best, score, ""

    def _capture_camera_frame(self, auto_plan: bool) -> bool:
        if self.cap is None:
            QMessageBox.information(
                self, "提示", "摄像头未打开，请先在“USB 摄像头直连”页点击“打开摄像头”。"
            )
            return False
        if self.last_camera_frame is None:
            QMessageBox.information(
                self, "提示", "尚未获取到摄像头画面：设备已打开但还没有读到有效帧，请稍候再试。"
            )
            return False
        age = time.monotonic() - self.last_camera_frame_ts
        if age > CAMERA_FRAME_MAX_AGE_SEC:
            QMessageBox.warning(
                self,
                "摄像头画面已过期",
                f"最后一帧距今 {age:.1f} 秒，可能已停止刷新。请关闭后重新打开摄像头。",
            )
            return False
        best_frame, score, error = self._capture_sharpest_camera_frame()
        if best_frame is None:
            QMessageBox.warning(self, "抓拍失败", error)
            self.statusBar().showMessage(f"抓拍失败：{error}")
            return False
        self.last_camera_frame = best_frame
        self.last_camera_frame_ts = time.monotonic()
        self._show_camera_frame(best_frame)
        captured_at = time.time()
        ts = int(time.time() * 1000)
        out_path = Path(tempfile.gettempdir()) / f"vl_desktop_cam_{ts}.jpg"
        if not cv2.imwrite(str(out_path), best_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
            QMessageBox.warning(self, "抓拍失败", f"无法写入临时图片：{out_path}")
            return False
        self._stop_camera()
        capture_time_text = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(captured_at))
        self._set_active_image(
            out_path,
            f"摄像头抓拍帧：{out_path.name}（抓拍时间：{capture_time_text}）",
            captured_at=captured_at,
            keep_roi=True,
        )
        self.statusBar().showMessage(
            f"已抓拍最优帧：清晰度 {score:.1f}（丢弃 {CAMERA_DISCARD_FRAMES} 帧，"
            f"采样 {CAMERA_BURST_FRAMES} 帧）"
        )
        if auto_plan:
            self._start_inference()
        return True


    # --- Health Check ---
    def _profile_status_text(self, profile_name: str, state: str) -> str:
        """Build compact ``● state | host:port | model`` for the top bar."""
        try:
            profile = load_model_profile(CONFIG_PATH, profile_name)
        except Exception:
            return format_status_text(state, "", "")
        return format_status_text(state, format_endpoint(profile.base_url), profile.model)

    def _set_health_label(self, text: str, tooltip: str | None = None) -> None:
        """Set top-bar status and guarantee it is wide enough to show in full."""
        self.health_lbl.setText(text)
        self.health_lbl.setMinimumWidth(
            max(360, self.health_lbl.sizeHint().width())
        )
        self.health_lbl.setToolTip(tooltip if tooltip is not None else text)

    def _trigger_health_check(self, *, quiet: bool = False, force: bool = False) -> None:
        if getattr(self, "_mode", "planner") == "capture":
            return
        profile_name = self.profile_combo.currentText()
        if not profile_name:
            return
        worker = self.health_worker
        running = worker is not None and worker.isRunning()
        if not quiet:
            # Visible checks (startup / manual / profile switch) take priority over
            # an in-flight periodic check; older results are discarded by seq.
            force = True
            if self.remote_cfg is not None and profile_name == self.remote_cfg.profile:
                self.remote_state_known = False
                self._update_remote_buttons()
            self._set_health_label("● 正在检测推理后端...")
            self.health_lbl.setStyleSheet("color: #f59e0b; font-weight: bold;")
            self.refresh_health_btn.setEnabled(False)
        if running and not force:
            return
        self._health_seq += 1
        seq = self._health_seq
        worker = HealthCheckWorker(profile_name, self)
        worker.finished_check.connect(
            lambda pn, ok, msg, q=quiet, s=seq: self._on_health_checked(
                pn, ok, msg, quiet=q, seq=s
            )
        )
        self.health_worker = worker
        worker.start()

    def _on_health_checked(
        self,
        profile_name: str,
        ok: bool,
        msg: str,
        *,
        quiet: bool = False,
        seq: int | None = None,
    ) -> None:
        if seq is not None and seq != self._health_seq:
            return  # a newer check superseded this one; do not overwrite its state
        if not quiet:
            self.refresh_health_btn.setEnabled(True)
        if profile_name != self.profile_combo.currentText():
            return
        self.server_ok = ok
        if self.remote_cfg is not None and profile_name == self.remote_cfg.profile:
            self.remote_online = ok
            self.remote_state_known = True
            self._update_remote_buttons()
        if ok:
            text = self._profile_status_text(profile_name, "在线")
            self.health_lbl.setStyleSheet("color: #22c55e; font-weight: bold;")
        else:
            text = self._profile_status_text(profile_name, "离线")
            self.health_lbl.setStyleSheet("color: #ef4444; font-weight: bold;")
        self._set_health_label(text, f"{text}\n{msg}")

    # --- Remote model lifecycle ---
    def _is_remote_profile_selected(self) -> bool:
        return self.remote_cfg is not None and self.profile_combo.currentText() == self.remote_cfg.profile

    def _update_remote_buttons(self) -> None:
        if not hasattr(self, "start_model_btn"):
            return
        ready = (
            self.remote_cfg is not None
            and self.remote_state_known
            and not self.remote_action_pending
        )
        self.start_model_btn.setEnabled(ready and not self.remote_online)
        self.release_model_btn.setEnabled(ready and self.remote_online)

    def _trigger_remote_action(self, action: str) -> None:
        if getattr(self, "_mode", "planner") == "capture":
            return
        if self.remote_cfg is None or self.remote_action_pending:
            return
        if action not in {"start", "release"}:
            return
        label = "正在启动远端模型…" if action == "start" else "正在释放远端模型…"
        state = "启动中…" if action == "start" else "释放中…"
        self._set_health_label(
            self._profile_status_text(self.profile_combo.currentText(), state), label
        )
        self.health_lbl.setStyleSheet("color: #f59e0b; font-weight: bold;")
        self.statusBar().showMessage(label, 30000)
        self.remote_action_pending = True
        worker = RemoteModelWorker(action, self.remote_cfg, self)
        self.remote_worker = worker
        worker.finished_action.connect(self._on_remote_action_finished)
        worker.start()
        self._update_remote_buttons()

    def _on_remote_action_finished(self, action: str, result: object) -> None:
        self.remote_action_pending = False
        if not isinstance(result, RemoteActionResult):
            result = RemoteActionResult(
                action=action, ok=False, status="failed", message=str(result)
            )
        self.statusBar().showMessage(result.message, 10000)
        profile_name = self.remote_cfg.profile if self.remote_cfg is not None else self.profile_combo.currentText()
        if result.ok:
            if action == "start":
                self.remote_online = True
                self.remote_state_known = True
                self.remote_model_used = True
                if self._is_remote_profile_selected():
                    self.server_ok = True
                self._set_health_label(
                    self._profile_status_text(profile_name, "在线"), result.message
                )
            else:
                self.remote_online = False
                self.remote_state_known = True
                self.remote_model_used = False
                if self._is_remote_profile_selected():
                    self.server_ok = False
                self._set_health_label(
                    self._profile_status_text(profile_name, "离线"), result.message
                )
            self.health_lbl.setStyleSheet("color: #22c55e; font-weight: bold;")
        else:
            if action == "release":
                self.remote_state_known = True
            verb = "启动" if action == "start" else "释放"
            self._set_health_label(
                format_remote_failure_status(result, action),
                result.detail or result.message,
            )
            self.health_lbl.setStyleSheet("color: #ef4444; font-weight: bold;")
            if result.detail:
                self.last_remote_diagnostic_text = result.detail
                self.last_remote_diagnostic_title = (
                    f"远端{verb}失败诊断：{result.category or result.status}"
                )
                self.diag_btn.setEnabled(True)
                if action == "start":
                    self._open_remote_diagnostic_dialog()
        self._update_remote_buttons()

    def _open_remote_diagnostic_dialog(self) -> RemoteDiagnosticDialog | None:
        text = self.last_remote_diagnostic_text.strip()
        if not text:
            return None
        if self.remote_diagnostic_dialog is not None:
            try:
                self.remote_diagnostic_dialog.close()
            except Exception:  # noqa: BLE001 - already destroyed
                pass
        dialog = RemoteDiagnosticDialog(
            self.last_remote_diagnostic_title or "远端诊断", text, self
        )
        self.remote_diagnostic_dialog = dialog
        dialog.show()
        return dialog

    def _show_last_remote_diagnostic(self) -> None:
        if not self.last_remote_diagnostic_text.strip():
            QMessageBox.information(self, "远端诊断", "还没有可查看的远端诊断详情。")
            return
        self._open_remote_diagnostic_dialog()

    # --- Inference ---
    def _start_inference(self) -> None:
        if self.infer_worker is not None and self.infer_worker.isRunning():
            return
        # Live USB preview: always capture a fresh sharpest frame first. The old
        # frozen capture file must never be silently reused for a new request.
        if self.cap is not None:
            if not self._capture_camera_frame(auto_plan=False):
                return
        if self.active_image_path is None or not self.active_image_path.exists():
            QMessageBox.information(self, "提示", "请先选择快捷样例、打开本地图片或用摄像头抓拍一张桌面画面。")
            return
        if not self.server_ok:
            reply = QMessageBox.question(
                self,
                "后端未就绪",
                "当前检测推理后端处于离线状态，是否仍要尝试发送推理请求？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        inference_path = self.active_image_path
        roi = self.input_image_lbl.roi_norm()
        if roi is not None:
            source = read_bgr_image(self.active_image_path)
            if source is None:
                QMessageBox.warning(self, "ROI 处理失败", f"无法读取输入图片：{self.active_image_path}")
                return
            masked = apply_desk_roi_mask(source, roi)
            ts = time.time_ns()
            roi_path = Path(tempfile.gettempdir()) / f"vl_desktop_roi_{ts}.jpg"
            if not cv2.imwrite(str(roi_path), masked, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                QMessageBox.warning(self, "ROI 处理失败", f"无法写入 ROI 遮罩图片：{roi_path}")
                return
            inference_path = roi_path

        send_text = f"送检图像：{inference_path.name}"
        if self.active_image_captured_at is not None:
            send_text += "（抓拍时间：" + time.strftime(
                "%Y-%m-%d %H:%M:%S", time.localtime(self.active_image_captured_at)
            ) + "）"
        self.input_info_lbl.setText(f"{self.active_image_desc}\n{send_text}")
        self.input_info_lbl.setToolTip(
            f"输入图像：{self.active_image_path}\n送检图像：{inference_path}\n{self.active_image_desc}"
        )

        if self._is_remote_profile_selected():
            self.remote_model_used = True
        self.clear_result_panel("正在推理中，请稍候...")
        self.run_btn.setEnabled(False)
        self.run_btn.setText("正在执行视觉初筛、RAG 召回与工作流规划...")
        self.progress_bar.setVisible(True)
        if roi is None:
            self.statusBar().showMessage("正在推理中，请稍候...")
        else:
            self.statusBar().showMessage("正在推理中（ROI 外区域已压暗），请稍候...")

        self.infer_worker = InferenceWorker(
            image_path=inference_path,
            scene=self._current_scene(),
            use_rag=self.rag_checkbox.isChecked(),
            profile_name=self.profile_combo.currentText(),
            retriever_bundle=self.retriever_bundle,
            parent=self,
        )
        self.infer_worker.finished_plan.connect(self._on_inference_finished)
        self.infer_worker.failed_plan.connect(self._on_inference_failed)
        self.infer_worker.start()

    def _on_inference_finished(self, out: dict[str, Any]) -> None:
        self.run_btn.setEnabled(True)
        self.run_btn.setText("开始规划推理")
        self.progress_bar.setVisible(False)
        self.last_output = out
        if out.get("retriever_bundle") is not None:
            self.retriever_bundle = out["retriever_bundle"]

        self.metric_labels["tag"].setText(f"{out['tag_sec']:.2f}s")
        self.metric_labels["rag"].setText(f"{out['ret_ms']:.1f}ms")
        self.metric_labels["plan"].setText(f"{out['plan_sec']:.2f}s")
        self.metric_labels["total"].setText(f"{out['total_sec']:.2f}s")

        res = out["result"]
        if not (res.get("schema_valid") and res.get("plan") is not None):
            err = res.get("error") or "未知校验错误"
            self.summary_lbl.setText(f"规划输出未通过 Schema 校验：{err}")
            self.statusBar().showMessage(f"规划失败：{err}")
            return

        plan = res["plan"]
        ann_path: Path | None = out.get("annotated_path")
        fresh_pix = QPixmap()
        if ann_path is not None and ann_path.exists():
            fresh_pix.load(str(ann_path))
        if fresh_pix.isNull():
            self.result_image_lbl.set_image_pixmap(None, "标注图像生成失败")
            self.save_img_btn.setEnabled(False)
        else:
            self.result_image_lbl.set_image_pixmap(fresh_pix)
            self.result_image_lbl._refresh_scaled()
            self.save_img_btn.setEnabled(True)

        self.summary_lbl.setText(f"场景概括：{plan.get('scene_summary', '')}")
        self._populate_steps_table(plan)

        rules_lines = []
        if out.get("tags"):
            rules_lines.append(f"视觉初筛关键词：{out['tags']}\n")
        for line in out.get("hit_summaries", []):
            rules_lines.append(f"• {line}")
        self.rules_text.setPlainText("\n".join(rules_lines))

        self.json_text.setPlainText(json.dumps(plan, ensure_ascii=False, indent=2))
        self.copy_json_btn.setEnabled(True)
        self.export_json_btn.setEnabled(True)

        step_cnt = len(plan.get("steps", []))
        self.statusBar().showMessage(f"规划完成：共 {step_cnt} 个动作步骤，端到端耗时 {out['total_sec']:.2f}s。")

    def _on_inference_failed(self, error_msg: str) -> None:
        self.run_btn.setEnabled(True)
        self.run_btn.setText("开始规划推理")
        self.progress_bar.setVisible(False)
        self.clear_result_panel(f"推理失败：{error_msg}")
        self.statusBar().showMessage(f"推理异常：{error_msg}")
        QMessageBox.critical(self, "推理异常", f"推理过程发生错误：\n{error_msg}")

    def _populate_steps_table(self, plan: dict[str, Any]) -> None:
        obj_map = {o["id"]: o for o in plan.get("objects", [])}
        steps = plan.get("steps", [])
        self.steps_table.setRowCount(0)
        if not steps:
            self.steps_table.setRowCount(1)
            item = QTableWidgetItem("当前桌面完全整洁，无需执行清理动作（objects=[], steps=[]）。")
            item.setForeground(QColor("#22c55e"))
            self.steps_table.setItem(0, 0, item)
            self.steps_table.setSpan(0, 0, 1, 8)
            return

        self.steps_table.clearSpans()
        self.steps_table.setRowCount(len(steps))
        for row_idx, s in enumerate(steps):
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

            values = [
                str(s.get("step_id", "")),
                str(obj.get("label") if obj else "全桌面"),
                str(s.get("skill", "")),
                str(s.get("target_zone", "")),
                ", ".join(s.get("depends_on") or []) or "无",
                "、".join(flags) or "常规",
                ", ".join(s.get("params", {}).get("rule_ids") or []),
                str(s.get("params", {}).get("reason", "")),
            ]
            for col_idx, val in enumerate(values):
                cell = QTableWidgetItem(val)
                if attrs.get("is_out_of_place") and col_idx in (1, 5):
                    cell.setForeground(QColor("#f87171"))
                self.steps_table.setItem(row_idx, col_idx, cell)
        self.steps_table.fit_columns()
        self.steps_table.resizeRowsToContents()

    # --- Export Actions ---
    def _save_annotated_image(self) -> None:
        if not self.last_output or not self.last_output.get("annotated_path"):
            return
        src_path: Path = self.last_output["annotated_path"]
        dst_path, _ = QFileDialog.getSaveFileName(
            self, "保存中文标注图", str(ROOT_DIR / "annotated_plan.jpg"), "JPEG 图像 (*.jpg);;PNG 图像 (*.png)"
        )
        if dst_path:
            shutil.copy2(src_path, dst_path)
            self.statusBar().showMessage(f"标注图已保存至：{dst_path}")

    def _copy_json(self) -> None:
        text = self.json_text.toPlainText()
        if not text.strip():
            QMessageBox.warning(self, "复制失败", "当前还没有可复制的 JSON，请先完成一次规划推理。")
            return

        # Primary path: persistent QClipboard object, explicitly target the
        # system clipboard (not the X11 selection) and verify by reading back.
        self.clipboard.setText(text, QClipboard.Mode.Clipboard)
        QApplication.processEvents()
        ok = self.clipboard.text(QClipboard.Mode.Clipboard) == text

        # Fallback path: let the text widget own the copy operation. Some
        # platforms ignore programmatic setText but honor a widget copy().
        if not ok:
            self.json_text.setFocus()
            self.json_text.selectAll()
            self.json_text.copy()
            QApplication.processEvents()
            ok = self.clipboard.text(QClipboard.Mode.Clipboard).strip() == text.strip()

        if ok:
            self.statusBar().showMessage(f"WorkflowPlan JSON 已复制到剪贴板（{len(text)} 字符）。")
            QMessageBox.information(
                self, "复制成功", f"已复制 {len(text)} 个字符到剪贴板，可直接粘贴使用。"
            )
        else:
            QMessageBox.warning(
                self,
                "复制失败",
                "剪贴板不可用。JSON 已全选，请按 Ctrl+C 手动复制。",
            )

    def _export_json(self) -> None:
        dst_path, _ = QFileDialog.getSaveFileName(
            self, "导出 WorkflowPlan JSON", str(ROOT_DIR / "workflow_plan.json"), "JSON 文件 (*.json)"
        )
        if dst_path:
            Path(dst_path).write_text(self.json_text.toPlainText(), encoding="utf-8")
            self.statusBar().showMessage(f"JSON 已导出至：{dst_path}")

    def _confirm_remote_release_on_close(self) -> str:
        target = self.remote_cfg.base_url if self.remote_cfg is not None else "8001"
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("释放远端模型")
        box.setText(f"检测到远端模型服务在线或本会话使用过（{target}，vl-model）。")
        box.setInformativeText(
            "关闭窗口前是否释放远端模型进程以回收显存？\n"
            "若其他人可能正在使用该服务，请选择“仅关闭本地窗口”。"
        )
        release_btn = box.addButton("释放并关闭", QMessageBox.ButtonRole.AcceptRole)
        local_btn = box.addButton("仅关闭本地窗口", QMessageBox.ButtonRole.RejectRole)
        cancel_btn = box.addButton("取消", QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(release_btn)
        box.setEscapeButton(cancel_btn)
        box.exec()
        clicked = box.clickedButton()
        if clicked is release_btn:
            return "release"
        if clicked is local_btn:
            return "local"
        return "cancel"

    def _stop_background_workers(self) -> None:
        for worker in (self.health_worker, self.infer_worker, self.remote_worker):
            if worker is None or not worker.isRunning():
                continue
            if isinstance(worker, RemoteModelWorker):
                worker.cancel()
            worker.quit()
            worker.wait(1500)
        self.remote_action_pending = False

    def closeEvent(self, event: QCloseEvent) -> None:
        # 1) Stop local camera capture and release the hardware immediately.
        self._stop_camera()
        self.capture_widget.deactivate()
        # 2) Optionally release the remote model with a strictly bounded timeout.
        if self.remote_cfg is not None and (self.remote_online or self.remote_model_used):
            choice = self._confirm_remote_release_on_close()
            if choice == "cancel":
                event.ignore()
                return
            if choice == "release":
                try:
                    result = release_remote_model(self.remote_cfg)
                    self._close_release_message = result.message
                    if result.ok:
                        self.remote_online = False
                        self.remote_model_used = False
                except Exception as exc:  # noqa: BLE001 - never block closing
                    self._close_release_message = (
                        f"远端模型释放失败：{type(exc).__name__}: {exc}"
                    )
        # 3) Stop background workers with a bounded wait.
        self._stop_background_workers()
        super().closeEvent(event)


def parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VL 桌面巡检规划上位机")
    parser.add_argument(
        "--capture-only",
        action="store_true",
        help="启动后直接进入 RealSense 435i 图像采集界面（离线）",
    )
    args, _unknown = parser.parse_known_args(argv)
    return args


def main() -> None:
    args = parse_cli_args(sys.argv[1:])
    qt_argv = [arg for arg in sys.argv if arg != "--capture-only"]
    app = QApplication(qt_argv)
    win = DesktopPlannerWindow(capture_only=args.capture_only)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
