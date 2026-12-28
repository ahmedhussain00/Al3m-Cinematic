"""Stitch verified PNG frame sequences and mux soundtrack into the final MP4.

Guarantees:
- Exact 60.000s total duration at native rendered FPS and native resolution
- Zero fake upscaling (no scale filter) and zero frame interpolation (no fps/minterpolate)
- H.264 libx264 High profile, yuv420p, CRF 18, slow preset, +faststart
- AAC 256kbps 48kHz stereo audio
- Full ffprobe inspection + full decode error check saved to renders/final/media_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline import config  # noqa: E402
from src.pipeline.png_utils import validate_png  # noqa: E402


def _probe_media(path: Path) -> Dict[str, object]:
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        raise RuntimeError("`ffprobe` executable not found on PATH.")
    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def _decode_check(path: Path) -> Tuple[bool, str]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("`ffmpeg` executable not found on PATH.")
    proc = subprocess.run(
        [ffmpeg_bin, "-v", "error", "-i", str(path), "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    stderr = proc.stderr.strip()
    return (proc.returncode == 0 and stderr == ""), stderr


def _collect_and_verify_frames(
    frames_root: Path,
    fps: int,
    expected_size: Tuple[int, int],
) -> List[Path]:
    ordered: List[Path] = []
    for spec in config.SCENES:
        sdir = frames_root / spec.scene_id
        n = spec.frame_count(fps)
        for i in range(1, n + 1):
            p = sdir / f"frame_{i:04d}.png"
            ok, reason = validate_png(p, expected_size=expected_size)
            if not ok:
                raise RuntimeError(f"Frame validation failed for {p}: {reason}")
            ordered.append(p)
    return ordered


def _build_dip_filter(fps: int, total_frames: int) -> str:
    """Optional subtle 4-frame dip-to-black at hard scene boundaries preserving exact frame count."""
    parts = []
    half = max(2, int(round(fps * 0.16)))  # ~0.16s per side
    cum = 0
    for idx, spec in enumerate(config.SCENES[:-1]):
        cum += spec.frame_count(fps)
        # Fade out last `half` frames of scene idx
        t_out_start = (cum - half) / float(fps)
        t_dur = half / float(fps)
        parts.append(f"fade=t=out:st={t_out_start:.6f}:d={t_dur:.6f}")
        # Fade in first `half` frames of scene idx+1
        t_in_start = cum / float(fps)
        parts.append(f"fade=t=in:st={t_in_start:.6f}:d={t_dur:.6f}")
    return ",".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stitch PNG sequences and mux final MP4")
    parser.add_argument("--frames-root", type=Path, default=config.FINAL_RENDERS_DIR)
    parser.add_argument("--audio", type=Path, default=config.AUDIO_PATH)
    parser.add_argument("--output", type=Path, default=config.FINAL_MP4_PATH)
    parser.add_argument("--report", type=Path, default=config.MEDIA_REPORT_PATH)
    parser.add_argument("--width", type=int, default=config.FINAL_PROFILE.width)
    parser.add_argument("--height", type=int, default=config.FINAL_PROFILE.height)
    parser.add_argument("--fps", type=int, default=config.FINAL_PROFILE.fps)
    parser.add_argument("--crf", type=int, default=config.FFMPEG_CRF)
    parser.add_argument("--preset", default=config.FFMPEG_PRESET)
    parser.add_argument(
        "--transition",
        choices=("hard", "dip"),
        default="hard",
        help="hard: frame-exact cuts (default); dip: subtle boundary dip-to-black preserving exact frame count",
    )
    args = parser.parse_args()

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("`ffmpeg` executable not found on PATH.")

    expected_size = (args.width, args.height)
    expected_total_frames = config.get_total_frames(args.fps)

    print(
        f"[mux] Verifying {expected_total_frames} PNG frames @ {args.width}x{args.height} "
        f"({args.fps}fps)...",
        flush=True,
    )
    ordered_frames = _collect_and_verify_frames(args.frames_root, args.fps, expected_size)
    if len(ordered_frames) != expected_total_frames:
        raise RuntimeError(
            f"Frame count mismatch: got {len(ordered_frames)}, expected {expected_total_frames}"
        )

    if not args.audio.is_file():
        raise FileNotFoundError(f"Soundtrack not found: {args.audio}")

    audio_probe = _probe_media(args.audio)
    audio_dur = float(audio_probe.get("format", {}).get("duration", 0.0))
    if abs(audio_dur - config.TOTAL_DURATION_SEC) > 0.25:
        raise RuntimeError(
            f"Audio duration {audio_dur:.4f}s deviates too far from {config.TOTAL_DURATION_SEC:.3f}s"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = args.output.with_suffix(".tmp.mp4")

    with tempfile.TemporaryDirectory(prefix="mux_seq_") as tmpdir:
        tmp = Path(tmpdir)
        for idx, src in enumerate(ordered_frames, start=1):
            os.symlink(src.resolve(), tmp / f"{idx:06d}.png")

        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "warning",
            "-framerate",
            str(args.fps),
            "-start_number",
            "1",
            "-i",
            str(tmp / "%06d.png"),
            "-i",
            str(args.audio),
        ]
        if args.transition == "dip":
            cmd.extend(["-vf", _build_dip_filter(args.fps, expected_total_frames)])

        cmd.extend(
            [
                "-frames:v",
                str(expected_total_frames),
                "-c:v",
                config.FFMPEG_VIDEO_CODEC,
                "-profile:v",
                config.FFMPEG_VIDEO_PROFILE,
                "-pix_fmt",
                config.FFMPEG_PIX_FMT,
                "-crf",
                str(args.crf),
                "-preset",
                args.preset,
                "-c:a",
                config.FFMPEG_AUDIO_CODEC,
                "-b:a",
                config.FFMPEG_AUDIO_BITRATE,
                "-ar",
                str(config.FFMPEG_AUDIO_SAMPLE_RATE),
                "-ac",
                str(config.FFMPEG_AUDIO_CHANNELS),
                "-movflags",
                "+faststart",
                "-metadata",
                f"title={config.FILM_TITLE}",
                str(tmp_output),
            ]
        )

        print(f"[mux] Encoding {args.output} ({args.transition} transitions)...", flush=True)
        subprocess.run(cmd, check=True)
        os.replace(tmp_output, args.output)

    probe = _probe_media(args.output)
    decode_ok, decode_err = _decode_check(args.output)

    v_stream = next((s for s in probe.get("streams", []) if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in probe.get("streams", []) if s.get("codec_type") == "audio"), {})
    fmt = probe.get("format", {})

    file_size = int(fmt.get("size", args.output.stat().st_size))
    out_dur = float(fmt.get("duration", 0.0))
    nb_frames_str = v_stream.get("nb_frames")
    nb_frames = int(nb_frames_str) if nb_frames_str and str(nb_frames_str).isdigit() else None

    report = {
        "film_title": config.FILM_TITLE,
        "output_path": str(args.output),
        "file_size_bytes": file_size,
        "file_size_mb": round(file_size / (1024 * 1024), 2),
        "duration_sec": round(out_dur, 4),
        "target_duration_sec": config.TOTAL_DURATION_SEC,
        "duration_error_sec": round(out_dur - config.TOTAL_DURATION_SEC, 4),
        "transition_mode": args.transition,
        "native_resolution": f"{v_stream.get('width')}x{v_stream.get('height')}",
        "upscaled": False,
        "frame_interpolated": False,
        "video": {
            "codec": v_stream.get("codec_name"),
            "profile": v_stream.get("profile"),
            "pix_fmt": v_stream.get("pix_fmt"),
            "width": v_stream.get("width"),
            "height": v_stream.get("height"),
            "r_frame_rate": v_stream.get("r_frame_rate"),
            "avg_frame_rate": v_stream.get("avg_frame_rate"),
            "nb_frames": nb_frames,
            "expected_frames": expected_total_frames,
            "bit_rate": int(v_stream["bit_rate"]) if v_stream.get("bit_rate") else None,
        },
        "audio": {
            "codec": a_stream.get("codec_name"),
            "sample_rate": int(a_stream["sample_rate"]) if a_stream.get("sample_rate") else None,
            "channels": a_stream.get("channels"),
            "bit_rate": int(a_stream["bit_rate"]) if a_stream.get("bit_rate") else None,
            "source_duration_sec": round(audio_dur, 4),
        },
        "decode_check_passed": decode_ok,
        "decode_errors": decode_err,
        "scenes": [
            {
                "scene_id": s.scene_id,
                "start_sec": s.start_sec,
                "end_sec": s.end_sec,
                "frames": s.frame_count(args.fps),
            }
            for s in config.SCENES
        ],
        "ffprobe_raw": probe,
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")

    if not decode_ok:
        raise RuntimeError(f"FFmpeg full decode check failed: {decode_err}")
    if nb_frames is not None and nb_frames != expected_total_frames:
        raise RuntimeError(f"Output video has {nb_frames} frames, expected {expected_total_frames}")
    if abs(out_dur - config.TOTAL_DURATION_SEC) > 0.15:
        raise RuntimeError(f"Output duration {out_dur:.4f}s out of tolerance")

    print(
        f"[mux][OK] {args.output} | {report['native_resolution']} @ {args.fps}fps | "
        f"{report['duration_sec']:.3f}s | {report['file_size_mb']} MB | "
        f"frames={nb_frames} | decode_ok={decode_ok}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
