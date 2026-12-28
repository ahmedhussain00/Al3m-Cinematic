"""Blender headless worker script that builds and renders one scene.

Invoked via:
    blender --background --python-exit-code 1 \
        --python src/pipeline/_blender_render_scene.py -- \
        --scene-id scene_01_orbit --output-dir renders/final/scene_01_orbit \
        --mode final --resume
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import List

# Ensure repository root is importable inside Blender's embedded Python
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import bpy  # noqa: E402

from src.pipeline import blender_utils, config  # noqa: E402
from src.pipeline.png_utils import parse_frame_spec, validate_png  # noqa: E402


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    parser = argparse.ArgumentParser(description="Headless Blender scene renderer")
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", choices=("preview", "final"), default="preview")
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--engine", default=None)
    parser.add_argument("--no-denoise", action="store_true")
    parser.add_argument("--no-motion-blur", action="store_true")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--frames", default=None, help="Optional subset, e.g. '1,60,120' or '1..50'")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--filename-prefix", default="frame_")
    parser.add_argument("--stats-json", default=None)
    return parser.parse_args(argv)


def _enforce_output_settings(
    scene: bpy.types.Scene,
    width: int,
    height: int,
    fps: int,
    samples: int,
    num_frames: int,
    engine: str,
    use_motion_blur: bool,
    shutter: float,
    use_denoise: bool,
    adaptive_sampling: bool,
    adaptive_threshold: float,
    threads: int | None,
) -> None:
    """Enforce pipeline-owned render output settings after build_scene() returns."""
    r = scene.render
    r.resolution_x = int(width)
    r.resolution_y = int(height)
    r.resolution_percentage = 100
    r.pixel_aspect_x = 1.0
    r.pixel_aspect_y = 1.0
    r.fps = int(fps)
    r.fps_base = 1.0
    r.use_stamp = False
    r.use_sequencer = False
    r.use_motion_blur = bool(use_motion_blur)
    r.motion_blur_shutter = float(shutter)
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.image_settings.color_depth = "8"
    r.image_settings.compression = 15

    if threads is not None and threads > 0:
        r.threads_mode = "FIXED"
        r.threads = int(threads)
    else:
        r.threads_mode = "AUTO"

    scene.frame_start = 1
    scene.frame_end = int(num_frames)

    if r.engine == "CYCLES":
        c = scene.cycles
        c.device = "CPU"
        c.samples = int(samples)
        c.use_adaptive_sampling = bool(adaptive_sampling)
        c.adaptive_threshold = float(adaptive_threshold)
        c.use_denoising = bool(use_denoise)
        if use_denoise and blender_utils.is_oidn_available():
            try:
                c.denoiser = "OPENIMAGEDENOISE"
            except Exception:
                pass
    elif r.engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        if hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = int(samples)


def main() -> int:
    args = _parse_args()
    spec = config.get_scene_by_id(args.scene_id)
    base_profile = config.PREVIEW_PROFILE if args.mode == "preview" else config.FINAL_PROFILE

    width = args.width if args.width is not None else base_profile.width
    height = args.height if args.height is not None else base_profile.height
    fps = args.fps if args.fps is not None else base_profile.fps
    samples = args.samples if args.samples is not None else base_profile.samples
    engine = args.engine if args.engine is not None else base_profile.engine
    use_denoise = False if args.no_denoise else base_profile.use_denoise
    use_motion_blur = False if args.no_motion_blur else base_profile.use_motion_blur
    is_preview = args.mode == "preview"

    num_frames = spec.frame_count(fps)
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    target_frames: List[int]
    if args.frames:
        target_frames = parse_frame_spec(args.frames, num_frames)
    else:
        target_frames = list(range(1, num_frames + 1))

    if not target_frames:
        print(f"[render] No frames selected for {spec.scene_id}", flush=True)
        return 0

    # Check which frames are already valid when resuming (skip building scene if all done!)
    expected_size = (width, height)
    pending_frames: List[int] = []
    skipped_frames = 0
    for f in target_frames:
        dst = out_dir / f"{args.filename_prefix}{f:04d}.png"
        if args.resume:
            ok, _ = validate_png(dst, expected_size=expected_size)
            if ok:
                skipped_frames += 1
                continue
        pending_frames.append(f)

    if not pending_frames:
        print(
            f"[render] {spec.scene_id}: all {len(target_frames)} target frames valid; skipping.",
            flush=True,
        )
        return 0

    # Construct runtime config dictionary
    runtime_cfg = config.build_scene_runtime_config(spec, base_profile)
    runtime_cfg.update(
        {
            "width": width,
            "height": height,
            "fps": fps,
            "samples": samples,
            "engine": engine,
            "preview": is_preview,
        }
    )

    print(
        f"[render] Building {spec.scene_id} ({spec.title}) | "
        f"mode={args.mode} | {width}x{height} @ {fps}fps | samples={samples} | "
        f"engine={engine} | frames={len(pending_frames)}/{len(target_frames)} "
        f"(skipped={skipped_frames})",
        flush=True,
    )

    t_build_start = time.perf_counter()
    blender_utils.clear_scene()
    resolved_cfg = blender_utils.configure_render(
        bpy.context.scene,
        width=width,
        height=height,
        fps=fps,
        samples=samples,
        engine=engine,
        use_motion_blur=use_motion_blur,
        shutter=base_profile.shutter,
        use_denoise=use_denoise,
        color_look=base_profile.color_look,
        adaptive_sampling=base_profile.adaptive_sampling,
        adaptive_threshold=base_profile.adaptive_threshold,
        max_bounces=base_profile.max_bounces,
        diffuse_bounces=base_profile.diffuse_bounces,
        glossy_bounces=base_profile.glossy_bounces,
        transmission_bounces=base_profile.transmission_bounces,
        transparent_bounces=base_profile.transparent_bounces,
        volume_bounces=base_profile.volume_bounces,
        threads=args.threads,
    )

    scene_mod = importlib.import_module(spec.module)
    if not hasattr(scene_mod, "build_scene"):
        raise AttributeError(f"{spec.module} does not define build_scene(...)")

    scene_mod.build_scene(
        config=runtime_cfg,
        num_frames=num_frames,
        fps=fps,
        assets_dir=str(config.ASSETS_DIR),
        preview=is_preview,
    )

    scene = bpy.context.scene
    if scene.camera is None:
        raise RuntimeError(f"{spec.scene_id} did not set bpy.context.scene.camera")

    _enforce_output_settings(
        scene=scene,
        width=width,
        height=height,
        fps=fps,
        samples=samples,
        num_frames=num_frames,
        engine=engine,
        use_motion_blur=use_motion_blur,
        shutter=base_profile.shutter,
        use_denoise=use_denoise,
        adaptive_sampling=base_profile.adaptive_sampling,
        adaptive_threshold=base_profile.adaptive_threshold,
        threads=args.threads,
    )
    build_sec = time.perf_counter() - t_build_start
    print(
        f"[render] Built {spec.scene_id} in {build_sec:.2f}s | "
        f"engine={scene.render.engine} | vt={scene.view_settings.view_transform} | "
        f"look={scene.view_settings.look} | denoiser={resolved_cfg.get('denoiser')}",
        flush=True,
    )

    # Render frames deterministically with atomic temp-file writes and retries
    frame_times: List[float] = []
    failed_frames: List[int] = []
    t_all_start = time.perf_counter()

    for idx, f in enumerate(pending_frames, start=1):
        dst = out_dir / f"{args.filename_prefix}{f:04d}.png"
        tmp = out_dir / f".tmp_{args.filename_prefix}{f:04d}.png"

        success = False
        last_err = ""
        for attempt in range(1, args.retries + 2):
            t0 = time.perf_counter()
            try:
                if tmp.exists():
                    tmp.unlink()
                scene.frame_set(f)
                scene.render.filepath = str(tmp)
                bpy.ops.render.render(write_still=True)

                ok, reason = validate_png(tmp, expected_size=expected_size)
                if not ok:
                    raise RuntimeError(f"Rendered frame failed validation: {reason}")
                os.replace(tmp, dst)
                dt = time.perf_counter() - t0
                frame_times.append(dt)
                avg_dt = sum(frame_times) / len(frame_times)
                eta = avg_dt * (len(pending_frames) - idx)
                print(
                    f"[render] {spec.scene_id} frame {f:04d}/{num_frames:04d} "
                    f"({idx}/{len(pending_frames)}) done in {dt:.2f}s | "
                    f"avg={avg_dt:.2f}s/f | ETA={eta:.1f}s",
                    flush=True,
                )
                success = True
                break
            except Exception as exc:
                last_err = str(exc)
                print(
                    f"[render][WARN] {spec.scene_id} frame {f:04d} attempt {attempt} failed: {exc}",
                    flush=True,
                )
                if attempt == args.retries + 1:
                    traceback.print_exc()

        if not success:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            failed_frames.append(f)
            print(f"[render][ERROR] {spec.scene_id} frame {f:04d} permanently failed: {last_err}", flush=True)

    total_render_sec = time.perf_counter() - t_all_start
    stats = {
        "scene_id": spec.scene_id,
        "mode": args.mode,
        "width": width,
        "height": height,
        "fps": fps,
        "samples": samples,
        "engine": scene.render.engine,
        "view_transform": scene.view_settings.view_transform,
        "look": scene.view_settings.look,
        "denoiser": resolved_cfg.get("denoiser"),
        "build_sec": round(build_sec, 3),
        "total_render_sec": round(total_render_sec, 3),
        "rendered_count": len(frame_times),
        "skipped_count": skipped_frames,
        "failed_frames": failed_frames,
        "avg_sec_per_frame": round(sum(frame_times) / len(frame_times), 3) if frame_times else 0.0,
        "min_sec_per_frame": round(min(frame_times), 3) if frame_times else 0.0,
        "max_sec_per_frame": round(max(frame_times), 3) if frame_times else 0.0,
    }

    if args.stats_json:
        stats_path = Path(args.stats_json)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(json.dumps(stats, indent=2) + "\n")

    if failed_frames:
        print(f"[render][FAIL] {spec.scene_id} failed frames: {failed_frames}", flush=True)
        return 2

    print(
        f"[render][OK] {spec.scene_id} completed {len(frame_times)} frames in {total_render_sec:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
