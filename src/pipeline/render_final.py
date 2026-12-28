"""Coordinated, resumable final render orchestrator across all 6 scenes.

Skips already-verified valid PNG frames, retries failed frames, logs ETA and
average frame render time, supports `--scenes`, `--resume`, and `--workers`,
verifies zero missing/corrupt frames, and calls `mux_video.py`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline import config  # noqa: E402
from src.pipeline.png_utils import validate_png  # noqa: E402

WORKER_SCRIPT = Path(__file__).resolve().parent / "_blender_render_scene.py"
MUX_SCRIPT = Path(__file__).resolve().parent / "mux_video.py"


def _verify_scene_frames(
    spec: config.SceneSpec,
    scene_dir: Path,
    fps: int,
    expected_size: Tuple[int, int],
) -> Tuple[int, List[Tuple[int, str]]]:
    total = spec.frame_count(fps)
    bad: List[Tuple[int, str]] = []
    valid = 0
    for f in range(1, total + 1):
        p = scene_dir / f"frame_{f:04d}.png"
        ok, reason = validate_png(p, expected_size=expected_size)
        if ok:
            valid += 1
        else:
            bad.append((f, reason))
    return valid, bad


def _render_scene_job(
    spec: config.SceneSpec,
    out_dir: Path,
    width: int,
    height: int,
    fps: int,
    samples: int,
    engine: str,
    resume: bool,
    retries: int,
    threads: int | None,
    no_denoise: bool,
    no_motion_blur: bool,
) -> Dict[str, object]:
    blender_bin = shutil.which("blender")
    if not blender_bin:
        raise RuntimeError("`blender` executable not found on PATH.")

    stats_path = out_dir / "render_stats.json"
    cmd = [
        blender_bin,
        "--background",
        "--python-exit-code",
        "1",
        "--python",
        str(WORKER_SCRIPT),
        "--",
        "--scene-id",
        spec.scene_id,
        "--output-dir",
        str(out_dir),
        "--mode",
        "final",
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
        "--retries",
        str(retries),
        "--stats-json",
        str(stats_path),
    ]
    if resume:
        cmd.append("--resume")
    if threads is not None and threads > 0:
        cmd.extend(["--threads", str(threads)])
    if no_denoise:
        cmd.append("--no-denoise")
    if no_motion_blur:
        cmd.append("--no-motion-blur")

    env = os.environ.copy()
    env.setdefault("PYTHONPATH", str(REPO_ROOT))
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
    elapsed = time.perf_counter() - t0

    stats: Dict[str, object] = {}
    if stats_path.is_file():
        try:
            stats = json.loads(stats_path.read_text())
        except Exception:
            pass
    stats.setdefault("scene_id", spec.scene_id)
    stats["returncode"] = proc.returncode
    stats["wall_sec"] = round(elapsed, 2)
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Resumable final render orchestrator")
    parser.add_argument("--scenes", nargs="*", default=None, help="Subset of scene IDs")
    parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--workers", type=int, default=1, help="Parallel Blender scene processes")
    parser.add_argument("--threads-per-worker", type=int, default=None)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--width", type=int, default=config.FINAL_PROFILE.width)
    parser.add_argument("--height", type=int, default=config.FINAL_PROFILE.height)
    parser.add_argument("--fps", type=int, default=config.FINAL_PROFILE.fps)
    parser.add_argument("--samples", type=int, default=config.FINAL_PROFILE.samples)
    parser.add_argument("--engine", default=config.FINAL_PROFILE.engine)
    parser.add_argument("--no-denoise", action="store_true")
    parser.add_argument("--no-motion-blur", action="store_true")
    parser.add_argument("--no-mux", action="store_true")
    parser.add_argument("--transition", choices=("hard", "dip"), default="hard")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    selected_specs = (
        [config.get_scene_by_id(sid) for sid in args.scenes]
        if args.scenes
        else list(config.SCENES)
    )
    expected_size = (args.width, args.height)
    final_dir = config.FINAL_RENDERS_DIR
    final_dir.mkdir(parents=True, exist_ok=True)

    cpu_count = os.cpu_count() or 1
    threads = args.threads_per_worker
    if threads is None and args.workers > 1:
        threads = max(1, cpu_count // args.workers)

    total_expected = sum(s.frame_count(args.fps) for s in selected_specs)
    print(
        f"[final] Plan: {len(selected_specs)} scenes, {total_expected} frames @ "
        f"{args.width}x{args.height} {args.fps}fps, samples={args.samples}, "
        f"engine={args.engine}, workers={args.workers}, threads/worker={threads or 'AUTO'}, "
        f"resume={args.resume}",
        flush=True,
    )

    if args.dry_run:
        for spec in selected_specs:
            sdir = final_dir / spec.scene_id
            valid, bad = _verify_scene_frames(spec, sdir, args.fps, expected_size)
            print(
                f"  - {spec.scene_id}: {valid}/{spec.frame_count(args.fps)} valid, "
                f"{len(bad)} missing/invalid",
                flush=True,
            )
        return 0

    t_start = time.perf_counter()
    results: List[Dict[str, object]] = []

    if args.workers <= 1:
        for spec in selected_specs:
            sdir = final_dir / spec.scene_id
            sdir.mkdir(parents=True, exist_ok=True)
            res = _render_scene_job(
                spec=spec,
                out_dir=sdir,
                width=args.width,
                height=args.height,
                fps=args.fps,
                samples=args.samples,
                engine=args.engine,
                resume=args.resume,
                retries=args.retries,
                threads=threads,
                no_denoise=args.no_denoise,
                no_motion_blur=args.no_motion_blur,
            )
            results.append(res)
            if res["returncode"] != 0:
                print(f"[final][ERROR] {spec.scene_id} exited with {res['returncode']}", flush=True)
                return int(res["returncode"])
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {}
            for spec in selected_specs:
                sdir = final_dir / spec.scene_id
                sdir.mkdir(parents=True, exist_ok=True)
                fut = pool.submit(
                    _render_scene_job,
                    spec,
                    sdir,
                    args.width,
                    args.height,
                    args.fps,
                    args.samples,
                    args.engine,
                    args.resume,
                    args.retries,
                    threads,
                    args.no_denoise,
                    args.no_motion_blur,
                )
                futs[fut] = spec.scene_id
            for fut in concurrent.futures.as_completed(futs):
                sid = futs[fut]
                res = fut.result()
                results.append(res)
                if res["returncode"] != 0:
                    print(f"[final][ERROR] {sid} exited with {res['returncode']}", flush=True)
                    return int(res["returncode"])

    # Verify ZERO missing or corrupt PNG frames across all selected scenes
    verification: Dict[str, object] = {}
    any_bad = False
    for spec in selected_specs:
        sdir = final_dir / spec.scene_id
        valid, bad = _verify_scene_frames(spec, sdir, args.fps, expected_size)
        verification[spec.scene_id] = {
            "expected": spec.frame_count(args.fps),
            "valid": valid,
            "missing_or_corrupt": bad[:20],
            "bad_count": len(bad),
        }
        if bad:
            any_bad = True
            print(
                f"[final][FAIL] {spec.scene_id} has {len(bad)} invalid/missing frames "
                f"(first: {bad[:5]})",
                flush=True,
            )

    summary = {
        "film_title": config.FILM_TITLE,
        "width": args.width,
        "height": args.height,
        "fps": args.fps,
        "samples": args.samples,
        "engine": args.engine,
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
        "scene_results": sorted(results, key=lambda r: str(r.get("scene_id", ""))),
        "verification": verification,
    }
    stats_file = final_dir / "render_stats.json"
    stats_file.write_text(json.dumps(summary, indent=2) + "\n")

    if any_bad:
        print(f"[final][FAIL] Frame verification failed. See {stats_file}", flush=True)
        return 2

    all_selected = len(selected_specs) == len(config.SCENES)
    if all_selected and not args.no_mux:
        print("[final] All 6 scenes verified! Running mux_video.py...", flush=True)
        mux_cmd = [
            sys.executable,
            str(MUX_SCRIPT),
            "--width",
            str(args.width),
            "--height",
            str(args.height),
            "--fps",
            str(args.fps),
            "--transition",
            args.transition,
        ]
        mux_proc = subprocess.run(mux_cmd, cwd=str(REPO_ROOT))
        if mux_proc.returncode != 0:
            return mux_proc.returncode

    print(
        f"[final][OK] Completed in {summary['total_wall_sec']}s -> {stats_file}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
