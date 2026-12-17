"""Offline tests for desktop UI reset, ROI masking and camera frame picking."""

from __future__ import annotations

import os
import subprocess
import json
import re
from dataclasses import replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QCloseEvent, QPixmap
from PySide6.QtWidgets import QApplication

from app import desktop_app as ui
from src import remote_model as rm


def _checkerboard(size: int = 64, square: int = 4) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    return (((xx // square) + (yy // square)) % 2 * 255).astype(np.uint8)


def test_frame_sharpness_prefers_sharp_pattern() -> None:
    sharp = _checkerboard()
    blurred = cv2.GaussianBlur(sharp, (0, 0), 8)
    assert ui.frame_sharpness(sharp) > ui.frame_sharpness(blurred) > 0
    assert ui.frame_sharpness(None) == 0.0


def test_select_sharpest_frame_returns_best_and_score() -> None:
    sharp = _checkerboard()
    blurred = cv2.GaussianBlur(sharp, (0, 0), 8)
    best, score = ui.select_sharpest_frame([blurred, None, sharp])
    assert best is sharp
    assert score == pytest.approx(ui.frame_sharpness(sharp))


def test_select_sharpest_frame_empty() -> None:
    assert ui.select_sharpest_frame([]) == (None, 0.0)


def test_roi_norm_to_pixels_and_clamp() -> None:
    assert ui.roi_norm_to_pixels((0.1, 0.2, 0.3, 0.4), 200, 100) == (20, 20, 60, 40)
    assert ui.roi_norm_to_pixels((-0.5, -0.5, 2.0, 2.0), 200, 100) == (0, 0, 200, 100)
    assert ui.roi_norm_to_pixels(None, 200, 100) is None


def test_apply_desk_roi_mask_dims_outside_only() -> None:
    image = np.full((100, 200, 3), 255, dtype=np.uint8)
    masked = ui.apply_desk_roi_mask(image, (0.25, 0.5, 0.5, 0.5))

    assert masked.shape == image.shape
    assert masked.dtype == image.dtype
    assert not np.shares_memory(masked, image)
    assert np.all(masked[0:50, :] == int(255 * ui.ROI_OUTSIDE_FACTOR))
    assert np.all(masked[55:95, 60:140] == 255)
    # Original image must stay untouched.
    assert np.all(image == 255)


def test_apply_desk_roi_mask_none_returns_copy() -> None:
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    masked = ui.apply_desk_roi_mask(image, None)
    assert np.array_equal(masked, image)
    assert not np.shares_memory(masked, image)


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def test_scaled_label_roi_set_and_clear(qapp) -> None:
    label = ui.ScaledImageLabel("placeholder", enable_roi=True)
    label.resize(400, 300)
    pixmap = QPixmap(200, 100)
    pixmap.fill(Qt.GlobalColor.red)
    label.set_image_pixmap(pixmap)

    changes: list[tuple[float, float, float, float] | None] = []
    label.roi_changed.connect(lambda: changes.append(label.roi_norm()))

    label.set_roi_norm((0.1, 0.2, 0.3, 0.4))
    assert label.roi_norm() == (0.1, 0.2, 0.3, 0.4)
    label.clear_roi()
    assert label.roi_norm() is None
    assert changes[-1] is None


@pytest.fixture
def window(qapp, monkeypatch):
    monkeypatch.setattr(
        ui.DesktopPlannerWindow, "_trigger_health_check", lambda self, *args, **kwargs: None
    )
    monkeypatch.setattr(ui.DesktopPlannerWindow, "_load_quick_sample", lambda self, name: None)
    monkeypatch.setattr(
        ui.DesktopPlannerWindow, "_confirm_remote_release_on_close", lambda self: "local"
    )
    win = ui.DesktopPlannerWindow()
    if win.remote_cfg is not None:
        win.profile_combo.setCurrentText(win.remote_cfg.profile)
    yield win
    win.close()


def _show_layout_window(window, qapp, monkeypatch, size: tuple[int, int] = (1380, 776)) -> None:
    """Show the window without letting the offscreen screen clamp it to 800x600."""
    monkeypatch.setattr(window, "_fit_frame_to_screen", lambda: None)
    window.resize(*size)
    window.show()
    qapp.processEvents()
    qapp.processEvents()


def test_fit_window_geometry_clamps_and_centers() -> None:
    laptop = QRect(0, 0, 1536, 824)
    fitted = ui.fit_window_geometry(laptop)
    assert (fitted.width(), fitted.height()) == (1380, 776)
    assert (fitted.x(), fitted.y()) == (78, 24)

    small = ui.fit_window_geometry(QRect(0, 0, 800, 600), margin=20)
    assert (small.width(), small.height()) == (760, 560)
    assert (small.x(), small.y()) == (20, 20)

    large = ui.fit_window_geometry(QRect(100, 50, 2560, 1400))
    assert (large.width(), large.height()) == (1380, 860)
    assert (large.x(), large.y()) == (690, 320)


def test_window_layout_fits_normal_screen(window) -> None:
    hint = window.minimumSizeHint()
    assert hint.width() <= 1250, "top bar / splitter min width must fit a 1366-wide screen"
    assert hint.height() <= 760


def test_main_splitter_default_ratio_and_bidirectional_resize(window, qapp, monkeypatch) -> None:
    _show_layout_window(window, qapp, monkeypatch)
    splitter = window.main_splitter
    assert isinstance(splitter, ui.QSplitter)
    assert splitter.orientation() == Qt.Orientation.Horizontal
    assert splitter.childrenCollapsible() is False
    assert splitter.handleWidth() >= 6
    assert splitter.count() == 2
    assert window.main_splitter.widget(0).minimumWidth() == ui.LEFT_PANEL_MIN_WIDTH
    assert window.main_splitter.widget(0).minimumWidth() <= 450
    assert window.main_splitter.widget(1).minimumWidth() == ui.RIGHT_PANEL_MIN_WIDTH

    sizes = splitter.sizes()
    left, right = sizes
    total = left + right
    assert total > 0
    assert left >= ui.LEFT_PANEL_MIN_WIDTH
    assert right >= ui.RIGHT_PANEL_MIN_WIDTH
    assert right > left, f"默认应右大于左，实际 {sizes}"
    assert abs(left / total - ui.DEFAULT_LEFT_SPLIT_RATIO) < 0.03, sizes

    # 向左拖动：左侧可收缩至 <=460px，右侧随之扩大
    splitter.setSizes([ui.LEFT_PANEL_MIN_WIDTH, total - ui.LEFT_PANEL_MIN_WIDTH])
    qapp.processEvents()
    assert splitter.sizes()[0] <= 460, splitter.sizes()

    # 向右拖动：左侧可自由扩大，右侧保持最小宽度且可再次向右扩展
    splitter.setSizes([total - ui.RIGHT_PANEL_MIN_WIDTH, ui.RIGHT_PANEL_MIN_WIDTH])
    qapp.processEvents()
    expanded = splitter.sizes()
    assert expanded[1] >= ui.RIGHT_PANEL_MIN_WIDTH
    assert expanded[0] > left, f"左侧应可向右自由扩大，实际 {expanded}"


def test_info_label_two_line_elide_and_full_path_tooltip(window, tmp_path) -> None:
    label = window.input_info_lbl
    assert isinstance(label, ui.ElidedInfoLabel)
    first = "摄像头抓拍帧：vl_desktop_cam_20261216101010_1234567890123.jpg（抓拍时间：2026-12-16 10:10:10）"
    second = "送检图像：vl_desktop_cam_20261216101010_1234567890123.jpg（抓拍时间：2026-12-16 10:10:10）"
    label.resize(260, 40)
    label.setText(first + "\n" + second)

    assert label.text() == first + "\n" + second
    assert label.toolTip() == first + "\n" + second
    shown = label.displayed_text()
    assert shown.count("\n") == 1
    assert "…" in shown

    image_path = tmp_path / "long_capture_name_for_tooltip.jpg"
    assert cv2.imwrite(str(image_path), np.full((20, 30, 3), 100, dtype=np.uint8))
    window._set_active_image(image_path, "摄像头抓拍帧：long_capture_name_for_tooltip.jpg")
    assert str(image_path) in label.toolTip()


def test_result_tabs_and_steps_table_fit_without_horizontal_arrow(window, qapp, monkeypatch) -> None:
    _show_layout_window(window, qapp, monkeypatch)
    window.result_tabs.setCurrentIndex(0)
    plan = {
        "scene_summary": "工位桌面有手机",
        "objects": [
            {
                "id": "obj_1",
                "label": "桌面手机",
                "category": "phone",
                "bbox_2d": [100, 100, 300, 300],
                "attributes": {"is_out_of_place": True, "is_valuable": True},
            }
        ],
        "steps": [
            {
                "step_id": "step_1",
                "skill": "ask_human",
                "target_id": "obj_1",
                "target_zone": "human_confirm_zone",
                "depends_on": [],
                "params": {
                    "rule_ids": ["R-88", "R-148"],
                    "reason": "桌面遗留贵重物需人工确认",
                },
            }
        ],
    }
    window._populate_steps_table(plan)
    window.rules_text.setPlainText("很长的命中规则摘要 " * 80)
    window.json_text.setPlainText(json.dumps(plan, ensure_ascii=False, indent=2))
    qapp.processEvents()

    assert window.result_tabs.sizePolicy().horizontalPolicy() == ui.QSizePolicy.Policy.Expanding
    assert window.result_tabs.tabBar().elideMode() == Qt.TextElideMode.ElideNone
    assert window.result_tabs.tabBar().sizeHint().width() <= window.result_tabs.width()
    for edit in (window.rules_text, window.json_text):
        assert edit.lineWrapMode() == ui.QPlainTextEdit.LineWrapMode.WidgetWidth
        assert edit.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff

    table = window.steps_table
    assert isinstance(table, ui.AdaptiveStepsTable)
    assert table.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    assert not table.horizontalScrollBar().isVisible()
    total = sum(table.columnWidth(i) for i in range(table.columnCount()))
    assert total <= table.viewport().width() + 2, (total, table.viewport().width())
    assert table.columnWidth(7) > table.columnWidth(0)
    other_widths = sum(table.columnWidth(i) for i in range(7))
    assert abs(table.columnWidth(7) - (table.viewport().width() - other_widths)) <= 1


def test_clamp_frame_to_available_keeps_title_bar_visible() -> None:
    available = QRect(0, 0, 1536, 824)
    geometry = QRect(78, 24, 1380, 776)
    frame = QRect(78, -6, 1380, 806)  # native title bar sticks above the screen
    adjusted = ui.clamp_frame_to_available(geometry, frame, available)
    assert adjusted == QRect(78, 30, 1380, 776)
    assert adjusted.top() - 30 >= available.top()
    assert adjusted.bottom() <= available.bottom()

    inside = ui.clamp_frame_to_available(geometry, QRect(70, 18, 1380, 806), available)
    assert inside == geometry


class _DummyResponse:
    def __init__(self, status_code: int, payload: dict | None = None) -> None:
        self.status_code = status_code
        self._payload = payload or {}

    def json(self) -> dict:
        return self._payload


def test_health_check_retries_transient_failure(monkeypatch) -> None:
    calls: list[str] = []

    class _DummySession:
        trust_env = True

        def get(self, url, timeout=None):
            calls.append(url)
            if len(calls) == 1:
                raise TimeoutError("transient stall")
            return _DummyResponse(200, {"models": [{"name": "vl-model"}]})

    monkeypatch.setattr(ui.requests, "Session", _DummySession)
    monkeypatch.setattr(ui.time, "sleep", lambda _s: None)
    ok, msg = ui.check_server_health(
        "http://127.0.0.1:8001/v1", "vl-model", attempts=2
    )
    assert ok is True
    assert "vl-model" in msg
    assert len(calls) == 2


def test_health_check_rejects_missing_model(monkeypatch) -> None:
    class _DummySession:
        trust_env = True

        def get(self, url, timeout=None):
            return _DummyResponse(200, {"data": [{"id": "some-other-model"}]})

    monkeypatch.setattr(ui.requests, "Session", _DummySession)
    ok, msg = ui.check_server_health("http://127.0.0.1:11434/v1", "qwen3-vl:4b", attempts=1)
    assert ok is False
    assert "未提供模型 qwen3-vl:4b" in msg


def test_stale_health_result_is_ignored(window) -> None:
    window._health_seq = 2
    before = window.health_lbl.text()
    window._on_health_checked(window.remote_cfg.profile, True, "stale", seq=1)
    assert window.server_ok is False
    assert window.health_lbl.text() == before
    window._on_health_checked(window.remote_cfg.profile, True, "fresh", seq=2)
    assert window.server_ok is True
    assert "fresh" in window.health_lbl.toolTip()


def test_clear_result_panel_resets_every_widget(window) -> None:
    pixmap = QPixmap(20, 20)
    pixmap.fill(Qt.GlobalColor.red)
    window.result_image_lbl.set_image_pixmap(pixmap)
    for label in window.metric_labels.values():
        label.setText("1.23s")
    window.summary_lbl.setText("旧场景概括")
    window.steps_table.setRowCount(2)
    window.steps_table.setItem(0, 0, ui.QTableWidgetItem("旧步骤"))
    window.rules_text.setPlainText("旧规则")
    window.json_text.setPlainText('{"old": true}')
    window.save_img_btn.setEnabled(True)
    window.copy_json_btn.setEnabled(True)
    window.export_json_btn.setEnabled(True)
    window.last_output = {"annotated_path": "old.jpg"}

    window.clear_result_panel("已更新输入画面，等待开始推理...")

    assert window.last_output is None
    assert window.result_image_lbl._pixmap is None
    assert window.result_image_lbl.text() == "等待推理结果..."
    assert all(label.text() == "--" for label in window.metric_labels.values())
    assert window.summary_lbl.text() == "已更新输入画面，等待开始推理..."
    assert window.steps_table.rowCount() == 0
    assert window.rules_text.toPlainText() == ""
    assert window.json_text.toPlainText() == ""
    assert not window.save_img_btn.isEnabled()
    assert not window.copy_json_btn.isEnabled()
    assert not window.export_json_btn.isEnabled()


def test_set_active_image_clears_stale_result(window, tmp_path) -> None:
    image_path = tmp_path / "new_input.jpg"
    assert cv2.imwrite(str(image_path), np.full((40, 60, 3), 128, dtype=np.uint8))

    window.metric_labels["total"].setText("9.99s")
    window.summary_lbl.setText("旧结果")
    window.json_text.setPlainText('{"old": true}')

    window._set_active_image(image_path, "新输入")

    assert window.active_image_path == image_path
    assert window.summary_lbl.text() == "已更新输入画面，等待开始推理..."
    assert window.metric_labels["total"].text() == "--"
    assert window.json_text.toPlainText() == ""


def test_start_inference_clears_stale_result(window, monkeypatch, tmp_path) -> None:
    image_path = tmp_path / "input.jpg"
    assert cv2.imwrite(str(image_path), np.full((40, 60, 3), 128, dtype=np.uint8))
    window.active_image_path = image_path
    window.server_ok = True
    window.rag_checkbox.setChecked(False)

    stale_pixmap = QPixmap(10, 10)
    stale_pixmap.fill(Qt.GlobalColor.red)
    window.result_image_lbl.set_image_pixmap(stale_pixmap)
    window.metric_labels["total"].setText("8.88s")
    window.summary_lbl.setText("旧结果")
    window.json_text.setPlainText('{"old": true}')

    started: list[bool] = []
    monkeypatch.setattr(ui.InferenceWorker, "start", lambda self: started.append(True))

    window._start_inference()

    assert started == [True]
    assert window.summary_lbl.text() == "正在推理中，请稍候..."
    assert window.metric_labels["total"].text() == "--"
    assert window.json_text.toPlainText() == ""
    assert window.result_image_lbl._pixmap is None
    window.run_btn.setEnabled(True)
    window.progress_bar.setVisible(False)


def test_start_inference_captures_fresh_camera_frame(window, monkeypatch, tmp_path) -> None:
    """Live USB preview must capture a new sharpest frame, never reuse an old file."""
    old_path = tmp_path / "old_capture.jpg"
    assert cv2.imwrite(str(old_path), np.full((40, 60, 3), 90, dtype=np.uint8))
    window.active_image_path = old_path
    window.active_image_desc = "旧抓拍"
    window.server_ok = True
    window.rag_checkbox.setChecked(False)

    class _FakeCap:
        def __init__(self) -> None:
            self.released = False

        def release(self) -> None:
            self.released = True

    fake_cap = _FakeCap()
    window.cap = fake_cap
    window.last_camera_frame = np.full((40, 60, 3), 120, dtype=np.uint8)
    window.last_camera_frame_ts = ui.time.monotonic()
    fresh_frame = np.full((40, 60, 3), 220, dtype=np.uint8)
    monkeypatch.setattr(
        window, "_capture_sharpest_camera_frame", lambda: (fresh_frame, 321.0, "")
    )
    monkeypatch.setattr(ui.tempfile, "gettempdir", lambda: str(tmp_path))

    started: list[bool] = []
    monkeypatch.setattr(ui.InferenceWorker, "start", lambda self: started.append(True))

    window._start_inference()

    assert started == [True]
    assert fake_cap.released
    assert window.cap is None
    assert window.active_image_path != old_path
    assert window.active_image_path.name.startswith("vl_desktop_cam_")
    assert window.active_image_path.exists()
    assert window.infer_worker.image_path == window.active_image_path
    assert "抓拍时间" in window.input_info_lbl.text()
    assert "送检图像：" in window.input_info_lbl.text()
    window.run_btn.setEnabled(True)
    window.progress_bar.setVisible(False)


def test_health_status_shows_full_ip_port_and_model(window) -> None:
    profile = window.remote_cfg.profile
    window._health_seq += 1
    window._on_health_checked(profile, True, "online detail", seq=window._health_seq)

    text = window.health_lbl.text()
    assert ":8001" in text
    assert "vl-model" in text
    assert "在线 | 在线" not in text
    assert "http://" not in text
    assert window.health_lbl.sizePolicy().horizontalPolicy() != ui.QSizePolicy.Policy.Ignored
    assert window.health_lbl.minimumWidth() >= 340
    assert window.health_lbl.sizeHint().width() <= window.health_lbl.minimumWidth()
    assert "online detail" in window.health_lbl.toolTip()


def _remote_cfg() -> rm.RemoteControlConfig:
    return rm.load_remote_control_config(ui.CONFIG_PATH)


def _fake_close_event() -> QCloseEvent:
    event = QCloseEvent()
    event.setAccepted(False)
    return event


class _FakeCapture:
    def __init__(self) -> None:
        self.released = False

    def release(self) -> None:
        self.released = True


def test_remote_control_scripts_only_target_managed_8001_pid() -> None:
    cfg = _remote_cfg()
    inspect = rm.RemoteInspect(
        ssh_ok=True,
        ssh_user="operator",
        port_listening=True,
        listeners=[
            rm.RemoteListener(
                4321,
                "operator",
                "/opt/vl-server/llama.cpp/build/bin/llama-server "
                "-m /models/VL-Model.gguf --alias vl-model --port 8001",
            ),
            rm.RemoteListener(
                999,
                "otheruser",
                "llama-server -m /models/VL-Model.gguf --port 8001",
            ),
            rm.RemoteListener(777, "operator", "python unrelated_worker.py --port 8001"),
        ],
    )

    managed = rm.select_managed_listeners(inspect, cfg)
    assert [item.pid for item in managed] == [4321]

    inspect_script = rm.build_inspect_script(cfg)
    assert "ss -H -ltnp" in inspect_script
    assert "[:.]8001$" in inspect_script
    assert "/proc/$pid/cmdline" in inspect_script
    assert "pkill" not in inspect_script and "killall" not in inspect_script

    terminate_script = rm.build_terminate_script(cfg, [4321])
    assert 'pids="4321"' in terminate_script
    assert 'kill -TERM "$pid"' in terminate_script
    assert 'kill -KILL "$pid"' in terminate_script
    assert "grep -Fq -- \"$marker\"" in terminate_script
    assert "999" not in terminate_script and "777" not in terminate_script
    assert "pkill" not in terminate_script
    assert "killall" not in terminate_script
    assert ("reload" + "_llama.sh") not in terminate_script
    assert "[:.]8001$" in terminate_script


def test_release_remote_model_noop_when_port_not_listening() -> None:
    cfg = _remote_cfg()
    calls: list[str] = []

    def fake_ssh(script: str, timeout: float) -> tuple[int, str, str]:
        calls.append(script)
        return 0, "SSH_USER=operator\nPORT_LISTENING=0\n", ""

    result = rm.release_remote_model(cfg, ssh_runner=fake_ssh)
    assert result.ok
    assert result.status == "not_running"
    assert result.port_listening is False
    assert len(calls) == 1
    assert "kill -TERM" not in calls[0]


def test_release_remote_model_refuses_unmanaged_listener() -> None:
    cfg = _remote_cfg()
    calls: list[str] = []

    def fake_ssh(script: str, timeout: float) -> tuple[int, str, str]:
        calls.append(script)
        listener = (
            "LISTENER=555\totheruser\t"
            "llama-server -m /models/VL-Model.gguf --alias vl-model --port 8001\n"
        )
        return 0, "SSH_USER=operator\nPORT_LISTENING=1\n" + listener, ""

    result = rm.release_remote_model(cfg, ssh_runner=fake_ssh)
    assert not result.ok
    assert result.status == "unmanaged_listener"
    assert "未执行任何终止操作" in result.message
    assert len(calls) == 1
    assert "kill -TERM" not in calls[0]
    assert "kill -KILL" not in calls[0]


def test_release_remote_model_terminates_exact_managed_pid() -> None:
    cfg = _remote_cfg()
    calls: list[str] = []

    def fake_ssh(script: str, timeout: float) -> tuple[int, str, str]:
        calls.append(script)
        if len(calls) == 1:
            listeners = (
                "LISTENER=4321\toperator\t"
                "/opt/vl-server/llama.cpp/build/bin/llama-server "
                "-m /models/VL-Model.gguf --alias vl-model --port 8001\n"
                "LISTENER=777\toperator\tpython unrelated_worker.py --port 8001\n"
            )
            return 0, "SSH_USER=operator\nPORT_LISTENING=1\n" + listeners, ""
        return 0, "ALIVE_PIDS=\nPORT_LISTENING=0\nMODELS_HTTP=000\n", ""

    result = rm.release_remote_model(cfg, ssh_runner=fake_ssh)
    assert result.ok
    assert result.status == "released"
    assert result.pids == [4321]
    assert "显存已回收" in result.message
    assert len(calls) == 2
    terminate_script = calls[1]
    assert 'pids="4321"' in terminate_script
    assert "777" not in terminate_script
    assert "pkill" not in terminate_script and "killall" not in terminate_script


def test_release_remote_model_ssh_timeout_returns_failure() -> None:
    cfg = _remote_cfg()

    def timeout_ssh(script: str, timeout: float) -> tuple[int, str, str]:
        raise subprocess.TimeoutExpired(cmd="ssh", timeout=timeout)

    result = rm.release_remote_model(cfg, ssh_runner=timeout_ssh)
    assert not result.ok
    assert result.status == "ssh_failed"
    assert "超时" in result.message or "TimeoutExpired" in result.message


def test_start_remote_model_reuses_online_service() -> None:
    cfg = _remote_cfg()
    ssh_calls: list[str] = []
    probe_calls: list[str] = []

    def fake_ssh(script: str, timeout: float) -> tuple[int, str, str]:
        ssh_calls.append(script)
        return 0, "", ""

    def fake_probe(base_url: str, timeout: float) -> tuple[bool, str]:
        probe_calls.append(base_url)
        return True, "在线"

    result = rm.start_remote_model(cfg, ssh_runner=fake_ssh, http_probe=fake_probe)
    assert result.ok
    assert result.status == "reused"
    assert not ssh_calls
    assert probe_calls


def test_start_remote_model_launches_and_polls_models() -> None:
    cfg = replace(_remote_cfg(), start_ready_timeout_sec=0.5, poll_interval_sec=0.01)
    ssh_calls: list[str] = []
    probe_results = iter([(False, "不可达"), (True, "在线")])

    def fake_ssh(script: str, timeout: float) -> tuple[int, str, str]:
        ssh_calls.append(script)
        if len(ssh_calls) == 1:
            return 0, "SSH_USER=operator\nPORT_LISTENING=0\n", ""
        return (
            0,
            "STARTED_PID=4321\nALIVE=1\nCMDLINE=llama-server -m "
            "/models/VL-Model.gguf --alias vl-model --port 8001\n",
            "",
        )

    def fake_probe(base_url: str, timeout: float) -> tuple[bool, str]:
        return next(probe_results)

    result = rm.start_remote_model(
        cfg, ssh_runner=fake_ssh, http_probe=fake_probe, sleep=lambda _: None
    )
    assert result.ok
    assert result.status == "started"
    assert result.pids == [4321]
    assert len(ssh_calls) == 2
    launch_script = ssh_calls[1]
    assert "setsid nohup" in launch_script
    assert "--port 8001" in launch_script
    assert "vl-model" in launch_script
    assert ("reload" + "_llama.sh") not in launch_script


def test_remote_config_has_vram_preflight_and_log_tail_defaults() -> None:
    cfg = _remote_cfg()
    assert cfg.min_free_vram_mb == 20000
    assert cfg.failure_log_tail_lines == 30
    preflight = rm.build_preflight_script(cfg)
    assert "nvidia-smi" in preflight
    assert "--query-compute-apps" in preflight
    assert "ss -H -ltnp" in preflight
    assert "tail -n 30" in preflight
    diag = rm.build_failure_diagnostics_script(cfg, 4321)
    assert "kill -0 4321" in diag
    assert "tail -n 30" in diag
    for script in (preflight, diag):
        assert "kill -TERM" not in script
        assert "kill -KILL" not in script
        assert "pkill" not in script and "killall" not in script


def test_start_preflight_blocks_insufficient_vram() -> None:
    cfg = replace(_remote_cfg(), min_free_vram_mb=20000)
    calls: list[str] = []

    def fake_ssh(script: str, timeout: float) -> tuple[int, str, str]:
        calls.append(script)
        return (
            0,
            "SSH_USER=operator\nPORT_LISTENING=0\n"
            "GPU=0, NVIDIA GeForce RTX 4090, 49140, 37640, 11500\n"
            "GPUPROC=12345, python, 12700\n",
            "",
        )

    result = rm.start_remote_model(
        cfg,
        ssh_runner=fake_ssh,
        http_probe=lambda *_: (False, "不可达"),
        sleep=lambda _: None,
    )
    assert not result.ok
    assert result.status == "preflight_vram_insufficient"
    assert result.category == rm.FAILURE_CATEGORY_VRAM
    assert "11.2GB" in result.short_message
    assert "19.5GB" in result.short_message
    assert "PID 12345 python" in result.message
    assert "12.4 GB" in result.message
    assert "PID 12345 python" in result.detail
    assert len(calls) == 1
    assert "setsid nohup" not in calls[0]


@pytest.mark.parametrize(
    ("log_text", "expected_category"),
    [
        (
            "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 23605.05 MiB failed\n"
            "CUDA error: out of memory",
            rm.FAILURE_CATEGORY_OOM,
        ),
        (
            "error: failed to bind socket: Address already in use",
            rm.FAILURE_CATEGORY_PORT,
        ),
        (
            "error: failed to load model: No such file or directory",
            rm.FAILURE_CATEGORY_MISSING,
        ),
    ],
)
def test_start_process_exit_fetches_log_tail_and_classifies(
    log_text: str, expected_category: str
) -> None:
    cfg = replace(_remote_cfg(), start_ready_timeout_sec=1.0, poll_interval_sec=0.01)
    diag_script = ""

    def fake_ssh(script: str, timeout: float) -> tuple[int, str, str]:
        nonlocal diag_script
        if "SSH_USER=" in script:
            return (
                0,
                "SSH_USER=operator\nPORT_LISTENING=0\n"
                "GPU=0, NVIDIA GeForce RTX 4090, 49140, 2000, 47000\n",
                "",
            )
        if 'echo "STARTED_PID=' in script:
            return (
                0,
                "STARTED_PID=4321\nALIVE=1\nCMDLINE=llama-server -m "
                "/models/VL-Model.gguf --alias vl-model --port 8001\n",
                "",
            )
        if "PROC_ALIVE=" in script:
            return 0, "PROC_ALIVE=0\n", ""
        if "LOG_BEGIN=1" in script:
            diag_script = script
            return (
                0,
                "PID_ALIVE=0\nPORT_LISTENING=0\n"
                "GPU=0, NVIDIA GeForce RTX 4090, 49140, 2000, 47000\n"
                "GPUPROC=12345, python, 12700\n"
                f"LOG_BEGIN=1\n{log_text}\nLOG_END=1\n",
                "",
            )
        raise AssertionError(f"unexpected ssh script: {script[:80]}")

    result = rm.start_remote_model(
        cfg,
        ssh_runner=fake_ssh,
        http_probe=lambda *_: (False, "不可达"),
        sleep=lambda _: None,
    )
    assert not result.ok
    assert result.status == "process_exited"
    assert result.category == expected_category
    assert log_text in result.log_tail
    assert "PID 4321" in result.detail
    assert "PID 12345 python" in result.detail
    assert "LOG_BEGIN" not in result.detail
    assert diag_script


def test_failure_category_labels_cover_ssh_and_health_timeout() -> None:
    assert (
        rm.classify_failure_category("", ssh_failed=True, ssh_timeout=True)
        == rm.FAILURE_CATEGORY_SSH
    )
    assert (
        rm.classify_failure_category("", timed_out=True)
        == rm.FAILURE_CATEGORY_HEALTH_TIMEOUT
    )


def test_remote_start_failure_updates_status_and_opens_diagnostic(window) -> None:
    detail = (
        "失败原因分类：显存不足\n"
        "失败摘要：服务器显存不足（当前最大空闲 11.2 GB < 启动所需 19.5 GB）\n\n"
        "【服务器显存与占卡进程快照】\n"
        "GPU 0 NVIDIA GeForce RTX 4090: 总 49140 MB / 已用 37640 MB / 空闲 11500 MB\n"
        "占卡进程:\n  PID 12345 python (12.4 GB / 12700 MB)\n\n"
        "【远端启动日志最后 30 行】\n（未获取到远端启动日志）"
    )
    result = rm.RemoteActionResult(
        action="start",
        ok=False,
        status="preflight_vram_insufficient",
        message="服务器显存不足（当前最大空闲 11.2 GB < 启动所需 19.5 GB），"
        "当前占卡进程：PID 12345 python (12.4 GB)",
        category=rm.FAILURE_CATEGORY_VRAM,
        short_message="显存不足（空闲 11.2GB < 19.5GB）",
        detail=detail,
    )
    window.remote_action_pending = True

    window._on_remote_action_finished("start", result)

    assert window.health_lbl.text().startswith("● 启动失败：")
    assert "显存不足" in window.health_lbl.text()
    assert "11.2GB" in window.health_lbl.text()
    assert detail in window.health_lbl.toolTip()
    assert window.last_remote_diagnostic_text == detail
    assert window.diag_btn.isEnabled()
    dialog = window.remote_diagnostic_dialog
    assert dialog is not None
    assert dialog.diagnostic_text() == detail
    assert dialog.copy_btn.text() == "复制诊断内容"
    dialog.close()
    window.remote_diagnostic_dialog = None


def test_remote_buttons_follow_health_and_action_state(window) -> None:
    profile = window.remote_cfg.profile
    window._on_health_checked(profile, True, "online")
    assert window.release_model_btn.isEnabled()
    assert not window.start_model_btn.isEnabled()

    window._on_health_checked(profile, False, "offline")
    assert window.start_model_btn.isEnabled()
    assert not window.release_model_btn.isEnabled()

    window.remote_action_pending = True
    window._update_remote_buttons()
    assert not window.start_model_btn.isEnabled()
    assert not window.release_model_btn.isEnabled()
    window.remote_action_pending = False

    window._on_health_checked(profile, True, "online")
    window.remote_action_pending = True
    window._on_remote_action_finished(
        "release",
        rm.RemoteActionResult(
            action="release",
            ok=True,
            status="released",
            message="远端模型已释放（显存已回收）",
            online=False,
        ),
    )
    assert not window.remote_online
    assert window.start_model_btn.isEnabled()
    assert not window.release_model_btn.isEnabled()
    assert "显存已回收" in window.health_lbl.toolTip()
    assert "离线" in window.health_lbl.text()


def test_top_bar_start_button_runs_background_worker(window, monkeypatch) -> None:
    window._on_health_checked(window.remote_cfg.profile, False, "offline")
    created: dict[str, object] = {}

    class DummySignal:
        def __init__(self) -> None:
            self.slot = None

        def connect(self, slot) -> None:
            self.slot = slot

    class DummyWorker:
        def __init__(self, action: str, cfg, parent=None) -> None:
            self.action = action
            self.cfg = cfg
            self.started = False
            self.finished_action = DummySignal()
            created["worker"] = self

        def start(self) -> None:
            self.started = True

        def isRunning(self) -> bool:
            return self.started

        def cancel(self) -> None:
            pass

        def quit(self) -> None:
            pass

        def wait(self, timeout_ms: int) -> bool:
            return True

    monkeypatch.setattr(ui, "RemoteModelWorker", DummyWorker)
    assert window.start_model_btn.isEnabled()
    window.start_model_btn.click()
    worker = created["worker"]
    assert worker.action == "start"
    assert worker.started
    assert window.remote_action_pending
    assert not window.start_model_btn.isEnabled()
    assert not window.release_model_btn.isEnabled()
    assert "启动中" in window.health_lbl.text()
    assert "正在启动远端模型" in window.health_lbl.toolTip()
    window.remote_worker = None
    window.remote_action_pending = False
    window._update_remote_buttons()


def test_close_event_online_releases_remote_and_stops_camera(window, monkeypatch) -> None:
    window.remote_online = True
    window.remote_model_used = False
    monkeypatch.setattr(window, "_confirm_remote_release_on_close", lambda: "release")
    release_calls: list[rm.RemoteControlConfig] = []

    def fake_release(cfg: rm.RemoteControlConfig) -> rm.RemoteActionResult:
        release_calls.append(cfg)
        return rm.RemoteActionResult(
            action="release",
            ok=True,
            status="released",
            message="远端模型已释放（显存已回收）",
            online=False,
        )

    monkeypatch.setattr(ui, "release_remote_model", fake_release)
    fake_cap = _FakeCapture()
    window.cap = fake_cap
    window.cam_timer.start(50)
    event = _fake_close_event()

    window.closeEvent(event)

    assert event.isAccepted()
    assert fake_cap.released
    assert not window.cam_timer.isActive()
    assert len(release_calls) == 1
    assert not window.remote_online
    assert window._close_release_message == "远端模型已释放（显存已回收）"


def test_close_event_offline_skips_prompt_and_releases_camera(window, monkeypatch) -> None:
    window.remote_online = False
    window.remote_model_used = False

    def fail(*args, **kwargs):
        raise AssertionError("offline close must not prompt or call release")

    monkeypatch.setattr(window, "_confirm_remote_release_on_close", fail)
    monkeypatch.setattr(ui, "release_remote_model", fail)
    fake_cap = _FakeCapture()
    window.cap = fake_cap
    window.cam_timer.start(50)
    event = _fake_close_event()

    window.closeEvent(event)

    assert event.isAccepted()
    assert fake_cap.released
    assert not window.cam_timer.isActive()
    assert window._close_release_message == ""


def test_close_event_network_timeout_still_closes(window, monkeypatch) -> None:
    window.remote_online = False
    window.remote_model_used = True
    monkeypatch.setattr(window, "_confirm_remote_release_on_close", lambda: "release")

    def timeout_release(cfg: rm.RemoteControlConfig) -> rm.RemoteActionResult:
        return rm.RemoteActionResult(
            action="release",
            ok=False,
            status="ssh_failed",
            message="SSH 不可达或执行失败：ssh timeout",
        )

    monkeypatch.setattr(ui, "release_remote_model", timeout_release)
    fake_cap = _FakeCapture()
    window.cap = fake_cap
    window.cam_timer.start(50)
    event = _fake_close_event()

    window.closeEvent(event)

    assert event.isAccepted()
    assert fake_cap.released
    assert not window.cam_timer.isActive()
    assert "ssh timeout" in window._close_release_message
    window.remote_model_used = False  # avoid a second prompt in fixture teardown


def test_close_event_cancel_keeps_window_open_and_keeps_camera(window, monkeypatch) -> None:
    window.remote_online = True
    monkeypatch.setattr(window, "_confirm_remote_release_on_close", lambda: "cancel")

    def fail(cfg):
        raise AssertionError("cancel must not call release")

    monkeypatch.setattr(ui, "release_remote_model", fail)
    fake_cap = _FakeCapture()
    window.cap = fake_cap
    event = _fake_close_event()

    window.closeEvent(event)

    assert not event.isAccepted()
    assert fake_cap.released
    assert window.remote_online
    window.remote_online = False  # avoid a prompt in fixture teardown


def test_inference_finished_loads_latest_annotation(window, tmp_path) -> None:
    annotated = tmp_path / "annotated.jpg"
    assert cv2.imwrite(str(annotated), np.full((40, 60, 3), 200, dtype=np.uint8))
    plan = {
        "scene_summary": "桌面整洁",
        "objects": [],
        "steps": [
            {
                "step_id": "S1",
                "skill": "move",
                "target_zone": "cabinet",
                "depends_on": [],
                "params": {"rule_ids": ["R-01"], "reason": "归位"},
            }
        ],
    }
    out = {
        "result": {"schema_valid": True, "plan": plan},
        "annotated_path": annotated,
        "input_path": annotated,
        "tag_sec": 0.1,
        "ret_ms": 2.0,
        "plan_sec": 0.3,
        "total_sec": 0.4,
        "tags": "desk",
        "hit_summaries": ["[R-01] 归位"],
        "retriever_bundle": None,
    }

    window._on_inference_finished(out)

    assert window.result_image_lbl._pixmap is not None
    assert not window.result_image_lbl._pixmap.isNull()
    assert window.save_img_btn.isEnabled()
    assert "桌面整洁" in window.summary_lbl.text()
    assert window.steps_table.rowCount() == 1
    assert window.json_text.toPlainText().strip() != ""


def _forbid_network(monkeypatch) -> None:
    def fail(*args, **kwargs):
        raise AssertionError("435i capture must stay offline and never call HTTP/SSH")

    monkeypatch.setattr(ui.requests.Session, "get", fail)
    monkeypatch.setattr(ui, "start_remote_model", fail)
    monkeypatch.setattr(ui, "release_remote_model", fail)


def test_filter_realsense_d435i_devices_blocks_builtin_and_non_rgb() -> None:
    devices = [
        {
            "index": 0,
            "name": "Integrated Camera",
            "backend": "DSHOW",
            "width": 1280,
            "height": 720,
            "channels": 3,
        },
        {
            "index": 1,
            "name": "Intel(R) RealSense(TM) Depth Camera 435i",
            "backend": "DSHOW",
            "width": 1280,
            "height": 720,
            "channels": 3,
        },
        {
            "index": 2,
            "name": "USB2.0 HD UVC WebCam",
            "backend": "DSHOW",
            "width": 640,
            "height": 480,
            "channels": 3,
        },
        {
            "index": 3,
            "name": "Intel(R) RealSense(TM) Depth Camera 435i",
            "backend": "DSHOW",
            "width": 1280,
            "height": 720,
            "channels": 1,
        },
        {
            "index": 4,
            "name": "Built-in Front Camera",
            "backend": "MSMF",
            "width": 1280,
            "height": 720,
            "channels": 3,
        },
    ]

    filtered = ui.filter_realsense_d435i_devices(devices)

    assert [device["index"] for device in filtered] == [1]
    assert filtered[0]["name"] == "Intel(R) RealSense(TM) Depth Camera 435i"
    assert ui.select_realsense_435i_device(devices)["index"] == 1

    # Name-less fallback still excludes index 0 and non-color channels.
    fallback = ui.filter_realsense_d435i_devices(
        [
            {"index": 0, "name": "", "backend": "DSHOW", "channels": 3},
            {
                "index": 2,
                "name": "",
                "backend": "DSHOW",
                "width": 1280,
                "height": 720,
                "channels": 3,
            },
        ]
    )
    assert [device["index"] for device in fallback] == [2]


def test_scan_realsense_never_opens_builtin_index_zero(monkeypatch) -> None:
    frame = cv2.cvtColor(_checkerboard(32), cv2.COLOR_GRAY2BGR)
    opened_indices: list[int] = []

    class _FrameCapture:
        def read(self):
            return True, frame.copy()

        def release(self) -> None:
            pass

    def fake_open(index: int, backend_id: int):
        opened_indices.append(index)
        expected_backend = ui.REALSENSE_BACKEND[1]
        if index == ui.REALSENSE_PREFERRED_INDEX and backend_id == expected_backend:
            return _FrameCapture(), ""
        return None, "打开失败"

    monkeypatch.setattr(
        ui,
        "list_camera_device_names",
        lambda: [
            "Integrated Camera",
            "Intel(R) RealSense(TM) Depth Camera 435i",
            "Intel(R) RealSense(TM) Depth Camera 435i",
        ],
    )
    monkeypatch.setattr(ui, "_open_camera_capture", fake_open)

    found = ui.scan_realsense_435i_devices(max_index=3, read_timeout_sec=0.01)

    assert 0 not in opened_indices
    assert [device["index"] for device in found] == [2]
    assert found[0]["backend"] == "DSHOW"
    assert found[0]["channels"] == 3
    assert found[0]["name"] == "Intel(R) RealSense(TM) Depth Camera 435i"


def test_realsense_capture_widget_saves_scene_file_and_deletes_last(
    qapp, tmp_path, monkeypatch
) -> None:
    _forbid_network(monkeypatch)
    root = tmp_path / "captures_435i"
    widget = ui.RealSenseCaptureWidget(output_root=root)
    try:
        widget.scene_combo.setCurrentIndex(
            widget.scene_combo.findData("meeting_table")
        )
        target_dir = root / "meeting_table"
        assert target_dir.is_dir()
        assert str(target_dir) in widget.target_path_lbl.text()
        assert widget.target_path_lbl.text().endswith(os.sep)

        frame = cv2.cvtColor(_checkerboard(64), cv2.COLOR_GRAY2BGR)
        widget.cap = _FakeCapture()
        monkeypatch.setattr(widget, "_grab_sharpest_frame", lambda: (frame.copy(), 42.8, ""))

        assert widget._capture_and_save()
        first_files = list(target_dir.glob("*.jpg"))
        assert len(first_files) == 1
        first = first_files[0]
        assert re.fullmatch(
            r"meeting_table_\d{8}_\d{6}_s42\.8\.jpg", first.name
        ), first.name
        assert first.stat().st_size > 0
        assert cv2.imread(str(first)).shape == frame.shape
        assert widget.capture_count_lbl.text() == "本次会话已采集：1 张"
        assert widget.last_path_lbl.text() == str(first)
        assert widget.last_path_lbl.toolTip() == str(first)
        assert widget.delete_last_btn.isEnabled()
        assert not widget.last_thumb_lbl.pixmap().isNull()

        widget.prefix_edit.setText("custom/desk")
        assert widget._capture_and_save()
        second_files = list(target_dir.glob("*.jpg"))
        assert len(second_files) == 2
        second = next(path for path in second_files if path != first)
        assert re.fullmatch(
            r"custom_desk_\d{8}_\d{6}_s42\.8(?:_2)?\.jpg", second.name
        ), second.name
        assert widget.capture_count_lbl.text() == "本次会话已采集：2 张"

        assert widget._delete_last_capture()
        assert not second.exists()
        assert first.exists()
        assert widget.capture_count_lbl.text() == "本次会话已采集：1 张"
        assert widget.last_path_lbl.text() == str(first)
        assert widget.capture_status_lbl.text().startswith("已删除上一张")
    finally:
        widget.stop_preview()
        widget.close()


def test_mode_switch_releases_camera_handles_without_network(window, monkeypatch) -> None:
    _forbid_network(monkeypatch)
    planner_cap = _FakeCapture()
    window.cap = planner_cap
    window.cam_timer.start(50)

    window.mode_combo.setCurrentIndex(1)

    assert window._mode == "capture"
    assert planner_cap.released
    assert window.cap is None
    assert not window.cam_timer.isActive()
    assert not window.health_timer.isActive()
    assert window.main_splitter.isHidden()
    assert not window.capture_widget.isHidden()

    capture_cap = _FakeCapture()
    window.capture_widget.cap = capture_cap
    window.capture_widget.preview_timer.start(50)
    window.mode_combo.setCurrentIndex(0)

    assert window._mode == "planner"
    assert capture_cap.released
    assert window.capture_widget.cap is None
    assert not window.capture_widget.preview_timer.isActive()
    assert not window.main_splitter.isHidden()
    assert window.capture_widget.isHidden()


def test_capture_only_cli_starts_capture_page_without_window_overflow(
    qapp, monkeypatch
) -> None:
    _forbid_network(monkeypatch)

    def fail_health(*args, **kwargs):
        raise AssertionError("--capture-only startup must not run health checks")

    monkeypatch.setattr(
        ui.DesktopPlannerWindow,
        "_trigger_health_check",
        lambda self, *args, **kwargs: fail_health(),
    )
    monkeypatch.setattr(
        ui.DesktopPlannerWindow, "_load_quick_sample", lambda self, name: None
    )
    monkeypatch.setattr(
        ui.DesktopPlannerWindow, "_confirm_remote_release_on_close", lambda self: "local"
    )
    monkeypatch.setattr(ui, "check_server_health", fail_health)
    monkeypatch.setattr(ui, "scan_realsense_435i_devices", lambda: [])

    assert ui.parse_cli_args(["--capture-only"]).capture_only is True
    assert ui.parse_cli_args([]).capture_only is False

    win = ui.DesktopPlannerWindow(capture_only=True)
    try:
        assert win._mode == "capture"
        assert win.mode_combo.currentData() == "capture"
        assert not win.health_timer.isActive()

        _show_layout_window(win, qapp, monkeypatch, (1380, 776))
        qapp.processEvents()
        qapp.processEvents()

        assert win.capture_widget.isVisible()
        assert win.main_splitter.isHidden()
        assert "未检测到 Intel RealSense D435i" in win.capture_widget.device_status_lbl.text()
        assert win.minimumSizeHint().width() <= 1380
        assert win.minimumSizeHint().height() <= 776
    finally:
        win.close()
