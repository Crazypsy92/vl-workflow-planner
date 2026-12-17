# -*- coding: utf-8 -*-
"""Cross-platform Chinese font discovery for Pillow rendering.

The visualizer, report generator and optional chart scripts all use this
module so that a missing Windows font never crashes a Linux/macOS run.
Set ``VL_FONT_PATH`` to force a specific font file.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PIL import ImageFont

WINDOWS_FONTS = (
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
)
LINUX_FONTS = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansSC-Regular.otf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
MACOS_FONTS = (
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
)


def font_candidates(bold: bool = False) -> list[Path]:
    """Return candidate font paths in platform-priority order."""
    override = os.environ.get("VL_FONT_PATH", "").strip()
    if sys.platform.startswith("win"):
        platform_fonts = WINDOWS_FONTS
    elif sys.platform == "darwin":
        platform_fonts = MACOS_FONTS
    else:
        platform_fonts = LINUX_FONTS

    ordered: list[str] = []
    if override:
        ordered.append(override)
    ordered.extend(platform_fonts)
    ordered.extend(WINDOWS_FONTS)
    ordered.extend(LINUX_FONTS)

    seen: set[str] = set()
    result: list[Path] = []
    for raw in ordered:
        key = raw.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(Path(raw))
    return result


def find_chinese_font(bold: bool = False) -> Path | None:
    """Return the first existing Chinese-capable font, or ``None``."""
    for path in font_candidates(bold=bold):
        try:
            if path.is_file():
                return path
        except OSError:
            continue
    return None


def load_chinese_font(
    size: int, bold: bool = False
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a Chinese font and degrade gracefully to Pillow's default."""
    for path in font_candidates(bold=bold):
        try:
            if path.is_file():
                return ImageFont.truetype(str(path), size=size)
        except OSError:
            continue
    return ImageFont.load_default()
