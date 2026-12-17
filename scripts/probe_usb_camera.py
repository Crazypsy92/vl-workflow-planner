#!/usr/bin/env python3
"""一次性底层 USB 摄像头探查：索引 x 后端 x 编码格式。

用法（项目根目录）：
    python scripts/probe_usb_camera.py
    python scripts/probe_usb_camera.py --indices 0 1 2 3 4 --reads 5

说明：
- 仅使用 OpenCV，不依赖 PySide6 / 上位机代码。
- 每个成功打开的组合，实际连续 read() 指定次数，统计非空帧与耗时。
- 输出机器可读的 JSON 到 stdout 末尾，便于归档。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

import cv2

def _cap(name: str, fallback: int) -> int:
    return int(getattr(cv2, name, fallback))


if sys.platform.startswith("win"):
    BACKENDS: list[tuple[str, int]] = [
        ("DSHOW", _cap("CAP_DSHOW", cv2.CAP_ANY)),
        ("MSMF", _cap("CAP_MSMF", cv2.CAP_ANY)),
        ("DEFAULT", cv2.CAP_ANY),
    ]
elif sys.platform == "darwin":
    BACKENDS = [
        ("AVFOUNDATION", _cap("CAP_AVFOUNDATION", cv2.CAP_ANY)),
        ("DEFAULT", cv2.CAP_ANY),
    ]
else:
    BACKENDS = [
        ("V4L2", _cap("CAP_V4L2", cv2.CAP_ANY)),
        ("DEFAULT", cv2.CAP_ANY),
    ]

FORMATS: list[tuple[str, str]] = [
    ("default", ""),
    ("MJPG", "MJPG"),
]


def _open(index: int, backend_name: str, backend_id: int, fourcc: str) -> tuple[Any, float, str]:
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(index, backend_id)
    open_sec = time.perf_counter() - t0
    note = ""
    if not cap.isOpened():
        cap.release()
        return None, open_sec, note
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    # 部分后端不支持这两个属性，失败不影响后续 read
    cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 2000)
    cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2000)
    try:
        ok = cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        ok = ok and cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        note = "set_1280x720=ok" if ok else "set_1280x720=ignored"
    except Exception as exc:  # noqa: BLE001
        note = f"set_1280x720=error:{exc}"
    return cap, open_sec, note


def probe(index: int, backend_name: str, backend_id: int, fmt_name: str, fourcc: str, reads: int) -> dict[str, Any]:
    row: dict[str, Any] = {
        "index": index,
        "backend": backend_name,
        "format": fmt_name,
        "opened": False,
        "open_sec": None,
        "note": "",
        "reads_ok": 0,
        "reads_attempted": reads,
        "shape": None,
        "first_read_sec": None,
        "total_read_sec": None,
        "actual_fourcc": None,
        "actual_fps": None,
    }
    cap = None
    try:
        cap, open_sec, note = _open(index, backend_name, backend_id, fourcc)
        row["open_sec"] = round(open_sec, 3)
        row["note"] = note
        if cap is None:
            return row
        row["opened"] = True
        fourcc_val = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        if fourcc_val:
            row["actual_fourcc"] = "".join(chr((fourcc_val >> (8 * i)) & 0xFF) for i in range(4))
        row["actual_fps"] = round(float(cap.get(cv2.CAP_PROP_FPS) or 0), 2)

        t0 = time.perf_counter()
        for _ in range(reads):
            ok, frame = cap.read()
            if ok and frame is not None and getattr(frame, "size", 0) > 0:
                row["reads_ok"] += 1
                if row["shape"] is None:
                    row["shape"] = list(frame.shape)
                    row["first_read_sec"] = round(time.perf_counter() - t0, 3)
        row["total_read_sec"] = round(time.perf_counter() - t0, 3)
    except Exception as exc:  # noqa: BLE001
        row["note"] = f"{row['note']}; exception={exc}".strip("; ")
    finally:
        if cap is not None:
            cap.release()
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="USB 摄像头索引/后端/编码一次性探查")
    parser.add_argument("--indices", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--reads", type=int, default=5)
    parser.add_argument("--json-out", default="", help="把完整结果写入该 JSON 路径")
    args = parser.parse_args()

    print(f"OpenCV {cv2.__version__}")
    rows: list[dict[str, Any]] = []
    for index in args.indices:
        for backend_name, backend_id in BACKENDS:
            for fmt_name, fourcc in FORMATS:
                row = probe(index, backend_name, backend_id, fmt_name, fourcc, args.reads)
                rows.append(row)
                state = "OPEN" if row["opened"] else "FAIL"
                print(
                    f"[idx={index} backend={backend_name:<7} fmt={fmt_name:<7}] {state} "
                    f"open={row['open_sec']}s reads={row['reads_ok']}/{row['reads_attempted']} "
                    f"shape={row['shape']} fps={row['actual_fps']} fourcc={row['actual_fourcc']} "
                    f"note={row['note']}"
                )

    usable = [r for r in rows if r["reads_ok"] > 0]
    print("\n=== 可用组合汇总（至少读到 1 帧非空画面） ===")
    if not usable:
        print("NONE")
    for r in usable:
        print(
            f"idx={r['index']} backend={r['backend']} fmt={r['format']} "
            f"reads={r['reads_ok']}/{r['reads_attempted']} shape={r['shape']} "
            f"first_read={r['first_read_sec']}s total_read={r['total_read_sec']}s"
        )
    print("\n=== JSON ===")
    payload = {"opencv": cv2.__version__, "rows": rows, "usable": usable}
    print(json.dumps(payload, ensure_ascii=False))
    if args.json_out:
        from pathlib import Path

        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nJSON written to {out_path}")
    return 0 if usable else 1


if __name__ == "__main__":
    raise SystemExit(main())
