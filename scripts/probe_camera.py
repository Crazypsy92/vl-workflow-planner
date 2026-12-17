"""外接深度摄像头自检：驱动 -> 设备枚举 -> 可选抓帧落盘。

用法（项目根目录执行）：
    python scripts/probe_camera.py                 # 只检查驱动与设备
    python scripts/probe_camera.py --capture       # 额外抓 1 帧并保存到 outputs/camera_captures
    python scripts/probe_camera.py --capture --count 3 --show
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.camera_capture import (  # noqa: E402
    CameraDriverError,
    CameraNotConnectedError,
    list_devices,
    load_camera_config,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="RealSense D435i 摄像头自检")
    parser.add_argument("--capture", action="store_true", help="抓取彩色帧并保存为 PNG")
    parser.add_argument("--count", type=int, default=1, help="抓取帧数（默认 1）")
    parser.add_argument("--show", action="store_true", help="用 OpenCV 窗口显示彩色帧")
    parser.add_argument("--serial", default="", help="指定设备序列号（默认取配置）")
    args = parser.parse_args()

    try:
        import pyrealsense2 as rs
        version = getattr(rs, "__version__", "unknown")
        print(f"[1/3] 驱动 pyrealsense2: OK (version {version})")
    except Exception as exc:  # noqa: BLE001
        print(f"[1/3] 驱动 pyrealsense2: 失败 ({exc})")
        return 2

    try:
        devices = list_devices()
    except CameraDriverError as exc:
        print(f"[2/3] 设备枚举: 失败 ({exc})")
        return 2

    print(f"[2/3] 设备枚举: 找到 {len(devices)} 台")
    for i, dev in enumerate(devices, 1):
        print(f"      #{i} {dev['name']} | serial={dev['serial']} | pid={dev['product_id']}")

    if not devices:
        print("      提示：设备当前未连接。插上 USB3 后重试；若仍为 0，需安装 Intel RealSense SDK 2.0 的 WinUSB 驱动。")
        return 1

    if not args.capture:
        print("[3/3] 跳过抓帧（加 --capture 抓取真实帧）")
        return 0

    from src.camera_capture import RealsenseCamera  # noqa: E402
    import cv2  # noqa: E402

    cfg = load_camera_config()
    save_dir = ROOT_DIR / cfg["output"]["save_dir"]
    save_dir.mkdir(parents=True, exist_ok=True)

    try:
        with RealsenseCamera(serial=args.serial or None) as cam:
            print(f"[3/3] 摄像头已启动: {cam.serial or devices[0]['serial']}")
            for i in range(args.count):
                frame = cam.capture()
                path = save_dir / f"d435i_{i + 1:03d}.png"
                cv2.imwrite(str(path), frame.color)
                intr = frame.intrinsics
                print(
                    f"      帧 {i + 1}: color={frame.color.shape}, "
                    f"depth={'None' if frame.depth is None else frame.depth.shape}, "
                    f"fx={intr.get('fx', 0):.2f}, depth_scale={intr.get('depth_scale', 0):.6f}, "
                    f"saved={path.name}"
                )
                if args.show:
                    cv2.imshow("D435i color", frame.color)
                    cv2.waitKey(500)
        if args.show:
            cv2.destroyAllWindows()
    except (CameraDriverError, CameraNotConnectedError) as exc:
        print(f"[3/3] 抓帧失败: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
