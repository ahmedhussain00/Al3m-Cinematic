"""Lightweight stdlib PNG integrity validation and frame spec helpers."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import List, Optional, Tuple

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_IEND_CHUNK = b"\x00\x00\x00\x00IEND\xaeB`\x82"


def validate_png(
    path: Path,
    expected_size: Optional[Tuple[int, int]] = None,
    min_bytes: int = 1024,
) -> Tuple[bool, str]:
    """Verify a PNG file is complete, uncorrupted, and optionally matches WxH.

    Checks file existence, minimum byte size, PNG magic signature, IHDR width/height,
    and trailing IEND chunk (detects truncated writes cleanly without PIL).
    """
    try:
        if not path.is_file():
            return False, "missing"
        size = path.stat().st_size
        if size < min_bytes:
            return False, f"too_small:{size}B"
        with path.open("rb") as f:
            header = f.read(33)
            if len(header) < 24 or header[:8] != PNG_SIGNATURE:
                return False, "bad_signature"
            if header[12:16] != b"IHDR":
                return False, "missing_ihdr"
            width, height = struct.unpack(">II", header[16:24])
            if width <= 0 or height <= 0:
                return False, f"invalid_dims:{width}x{height}"
            if expected_size is not None and (width, height) != expected_size:
                return False, f"wrong_dims:{width}x{height}!= {expected_size[0]}x{expected_size[1]}"
            f.seek(max(0, size - 12))
            tail = f.read(12)
            if tail != PNG_IEND_CHUNK:
                return False, "missing_iend"
        return True, f"ok:{width}x{height}:{size}B"
    except OSError as exc:
        return False, f"os_error:{exc}"


def parse_frame_spec(spec: str, max_frame: int) -> List[int]:
    """Parse frame specs like '1,10,20', '1..50', '1-50', or '1-10,25,30..35'."""
    frames: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ".." in part:
            a, b = part.split("..", 1)
            start, end = int(a), int(b)
            frames.update(range(max(1, start), min(max_frame, end) + 1))
        elif "-" in part:
            a, b = part.split("-", 1)
            start, end = int(a), int(b)
            frames.update(range(max(1, start), min(max_frame, end) + 1))
        else:
            val = int(part)
            if 1 <= val <= max_frame:
                frames.add(val)
    return sorted(frames)


def keyframe_indices(num_frames: int, count: int = 5) -> List[int]:
    """Return evenly spaced 1-indexed keyframe numbers including first and last."""
    if num_frames <= count:
        return list(range(1, num_frames + 1))
    if count <= 1:
        return [max(1, num_frames // 2)]
    indices = []
    for i in range(count):
        f = 1 + int(round(i * (num_frames - 1) / float(count - 1)))
        if f not in indices:
            indices.append(f)
    return indices
