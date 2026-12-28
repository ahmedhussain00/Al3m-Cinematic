"""Render preview keyframes, contact sheets, and low-res 60s preview MP4.

Examples:
    # Fast keyframe + contact sheets for every scene
    python3 src/pipeline/render_preview.py --keyframes-only

    # Full QA preview (keyframes + contact sheets + 640x360 @ 12fps preview MP4)
    python3 src/pipeline/render_preview.py --all

    # Single scene test
    python3 src/pipeline/render_preview.py --scenes scene_01_orbit --keyframes-only
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline import config  # noqa: E402
from src.pipeline.png_utils import keyframe_indices, validate_png  # noqa: E402

WORKER_SCRIPT = Path(__file__).resolve().parent / "_blender_render_scene.py"


def _run_blender_scene(
    scene_id: str,
    output_dir: Path,
    width: int,
    height: int,
    fps: int,
    samples: int,
    engine: str,
    frames_spec: str | None = None,
    resume: bool = True,
    filename_prefix: str = "frame_",
    no_denoise: bool = False,
    stats_json: Path | None = None,
) -> int:
    blender_bin = shutil.which("blender")
    if not blender_bin:
        raise RuntimeError("`blender` executable not found on PATH.")

    cmd = [
        blender_bin,
        "--background",
        "--python-exit-code",
        "1",
        "--python",
        str(WORKER_SCRIPT),
        "--",
        "--scene-id",
        scene_id,
        "--output-dir",
        str(output_dir),
        "--mode",
        "preview",
        "--width",
        str(width),
        "--height",
        str(height),
        "--fps",
        str(fps),
        "--samples",
        str(samples),
        "--engine",
        engine,
        "--filename-prefix",
        filename_prefix,
    ]
    if frames_spec:
        cmd.extend(["--frames", frames_spec])
    if resume:
        cmd.append("--resume")
    if no_denoise:
        cmd.append("--no-denoise")
    if stats_json is not None:
        cmd.extend(["--stats-json", str(stats_json)])

    env = os.environ.copy()
    env.setdefault("PYTHONPATH", str(REPO_ROOT))
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
    return proc.returncode


def _build_contact_sheet_ffmpeg(
    images: List[Path],
    output_path: Path,
    cols: int,
    rows: int,
    tile_w: int = 384,
    tile_h: int = 216,
) -> None:
    """Assemble PNG images into a clean tiled contact sheet using FFmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("`ffmpeg` executable not found on PATH.")
    valid_imgs = [p for p in images if p.is_file()]
    if not valid_imgs:
        raise RuntimeError(f"No images available for contact sheet {output_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="csheet_") as tmpdir:
        tmp = Path(tmpdir)
        for idx, src in enumerate(valid_imgs, start=1):
            os.symlink(src.resolve(), tmp / f"tile_{idx:04d}.png")

        vf = f"scale={tile_w}:{tile_h}:flags=lanczos,tile={cols}x{rows}:margin=4:padding=4:color=0x0b0e14"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            "1",
            "-start_number",
            "1",
            "-i",
            str(tmp / "tile_%04d.png"),
            "-frames:v",
            "1",
            "-vf",
            vf,
            str(output_path),
        ]
        subprocess.run(cmd, check=True)


def _mux_preview_mp4(
    scene_specs: List[config.SceneSpec],
    preview_dir: Path,
    output_mp4: Path,
    fps: int,
    audio_path: Path,
) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("`ffmpeg` executable not found on PATH.")

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="prev_seq_") as tmpdir:
        tmp = Path(tmpdir)
        counter = 0
        for spec in scene_specs:
            n = spec.frame_count(fps)
            sdir = preview_dir / spec.scene_id / "animatic"
            for i in range(1, n + 1):
                src = sdir / f"frame_{i:04d}.png"
                if not src.is_file():
                    raise FileNotFoundError(f"Missing preview frame: {src}")
                counter += 1
                os.symlink(src.resolve(), tmp / f"{counter:06d}.png")

        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-start_number",
            "1",
            "-i",
            str(tmp / "%06d.png"),
        ]
        has_audio = audio_path.is_file() and len(scene_specs) == len(config.SCENES)
        if has_audio:
            cmd.extend(["-i", str(audio_path)])
        cmd.extend(
            [
                "-frames:v",
                str(counter),
                "-c:v",
                "libx264",
                "-profile:v",
                "high",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "23",
                "-preset",
                "medium",
                "-movflags",
                "+faststart",
            ]
        )
        if has_audio:
            cmd.extend(["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-shortest"])
        cmd.append(str(output_mp4))
        subprocess.run(cmd, check=True)
        print(
            f"[preview] Wrote {output_mp4} ({counter} frames @ {fps}fps, "
            f"audio={'yes' if has_audio else 'no'})",
            flush=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Render preview keyframes and animatic MP4")
    parser.add_argument("--scenes", nargs="*", default=None, help="Subset of scene IDs")
    parser.add_argument("--keyframes-only", action="store_true")
    parser.add_argument("--animatic-only", action="store_true")
    parser.add_argument("--all", action="store_true", help="Render both keyframes and 60s preview MP4")
    parser.add_argument("--num-keyframes", type=int, default=5)
    parser.add_argument("--width", type=int, default=config.PREVIEW_PROFILE.width)
    parser.add_argument("--height", type=int, default=config.PREVIEW_PROFILE.height)
    parser.add_argument("--fps", type=int, default=config.PREVIEW_PROFILE.fps)
    parser.add_argument("--samples", type=int, default=config.PREVIEW_PROFILE.samples)
    parser.add_argument("--engine", default=config.PREVIEW_PROFILE.engine)
    parser.add_argument("--no-denoise", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    do_keyframes = not args.animatic_only
    do_animatic = args.all or args.animatic_only or (not args.keyframes_only)
    resume = not args.no_resume

    selected_specs = (
        [config.get_scene_by_id(sid) for sid in args.scenes]
        if args.scenes
        else list(config.SCENES)
    )

    preview_dir = config.PREVIEW_RENDERS_DIR
    preview_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    master_tiles: List[Path] = []
    preview_report = {"scenes": {}, "width": args.width, "height": args.height, "fps": args.fps}

    for spec in selected_specs:
        n_frames = spec.frame_count(args.fps)
        scene_preview_dir = preview_dir / spec.scene_id
        scene_stats = {}

        if do_keyframes:
            kf_dir = scene_preview_dir / "keyframes"
            kf_dir.mkdir(parents=True, exist_ok=True)
            kf_list = keyframe_indices(n_frames, args.num_keyframes)
            kf_spec = ",".join(str(i) for i in kf_list)
            stats_path = scene_preview_dir / "keyframes_stats.json"
            rc = _run_blender_scene(
                scene_id=spec.scene_id,
                output_dir=kf_dir,
                width=args.width,
                height=args.height,
                fps=args.fps,
                samples=args.samples,
                engine=args.engine,
                frames_spec=kf_spec,
                resume=resume,
                filename_prefix="frame_",
                no_denoise=args.no_denoise,
                stats_json=stats_path,
            )
            if rc != 0:
                print(f"[preview][FAIL] Keyframes failed for {spec.scene_id}", flush=True)
                return rc

            kf_paths = [kf_dir / f"frame_{i:04d}.png" for i in kf_list]
            for p in kf_paths:
                ok, reason = validate_png(p, expected_size=(args.width, args.height))
                if not ok:
                    raise RuntimeError(f"Invalid keyframe {p}: {reason}")
            cs_path = preview_dir / f"{spec.scene_id}_contact_sheet.png"
            _build_contact_sheet_ffmpeg(
                kf_paths,
                cs_path,
                cols=len(kf_paths),
                rows=1,
                tile_w=min(480, args.width),
                tile_h=min(270, args.height),
            )
            master_tiles.extend(kf_paths)
            print(f"[preview] Built contact sheet {cs_path}", flush=True)
            if stats_path.is_file():
                scene_stats["keyframes"] = json.loads(stats_path.read_text())

        if do_animatic:
            anim_dir = scene_preview_dir / "animatic"
            stats_path = scene_preview_dir / "animatic_stats.json"
            rc = _run_blender_scene(
                scene_id=spec.scene_id,
                output_dir=anim_dir,
                width=args.width,
                height=args.height,
                fps=args.fps,
                samples=args.samples,
                engine=args.engine,
                frames_spec=None,
                resume=resume,
                filename_prefix="frame_",
                no_denoise=args.no_denoise,
                stats_json=stats_path,
            )
            if rc != 0:
                print(f"[preview][FAIL] Animatic failed for {spec.scene_id}", flush=True)
                return rc
            if stats_path.is_file():
                scene_stats["animatic"] = json.loads(stats_path.read_text())

        preview_report["scenes"][spec.scene_id] = scene_stats

    if do_keyframes and len(selected_specs) > 1 and master_tiles:
        master_cs = preview_dir / "all_scenes_contact_sheet.png"
        _build_contact_sheet_ffmpeg(
            master_tiles,
            master_cs,
            cols=args.num_keyframes,
            rows=len(selected_specs),
            tile_w=384,
            tile_h=216,
        )
        print(f"[preview] Built master contact sheet {master_cs}", flush=True)

    if do_animatic:
        _mux_preview_mp4(
            selected_specs,
            preview_dir,
            config.PREVIEW_MP4_PATH,
            fps=args.fps,
            audio_path=config.AUDIO_PATH,
        )

    preview_report["elapsed_sec"] = round(time.perf_counter() - t_start, 2)
    report_path = preview_dir / "preview_report.json"
    report_path.write_text(json.dumps(preview_report, indent=2) + "\n")
    print(f"[preview][OK] Complete in {preview_report['elapsed_sec']}s -> {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
