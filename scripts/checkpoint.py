#!/usr/bin/env python3
"""Persistent checkpointing for 'Earth: The Final Rotation' rendered frames.

Safely validates completed PNG frames (without touching Blender or deleting any
source files), builds uncompressed .tar backups outside the git tree, optionally
assembles a playable partial MP4 of contiguous completed scenes, updates
CHECKPOINT.json, and uploads assets to GitHub pre-release 'checkpoint-frames'.

Usage:
    python3 scripts/checkpoint.py --update
    python3 scripts/checkpoint.py --archive --partial-mp4 --update --upload
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline.config import (  # noqa: E402
    AUDIO_PATH,
    FFMPEG_AUDIO_BITRATE,
    FFMPEG_AUDIO_CHANNELS,
    FFMPEG_AUDIO_CODEC,
    FFMPEG_AUDIO_SAMPLE_RATE,
    FFMPEG_CRF,
    FFMPEG_PIX_FMT,
    FFMPEG_PRESET,
    FFMPEG_VIDEO_CODEC,
    FFMPEG_VIDEO_PROFILE,
    FILM_SLUG,
    FILM_TITLE,
    FINAL_PROFILE,
    FINAL_RENDERS_DIR,
    GITHUB_REPO,
    SCENES,
    get_total_frames,
)
from src.pipeline.png_utils import validate_png  # noqa: E402

DEFAULT_BACKUP_DIR = Path("/home/antigravity/Al3m-Cinematic-backups")
CHECKPOINT_PATH = PROJECT_ROOT / "CHECKPOINT.json"
RELEASE_TAG = "checkpoint-frames"


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def get_git_info() -> Dict[str, str]:
    info: Dict[str, str] = {}
    for key, args in (
        ("branch", ["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        ("commit", ["git", "rev-parse", "HEAD"]),
        ("commit_short", ["git", "rev-parse", "--short", "HEAD"]),
    ):
        try:
            out = subprocess.check_output(
                args, cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
            ).strip()
            info[key] = out
        except Exception:
            info[key] = "unknown"
    return info


def compress_missing_ranges(missing: List[int]) -> List[str]:
    if not missing:
        return []
    ranges: List[str] = []
    start = prev = missing[0]
    for n in missing[1:]:
        if n == prev + 1:
            prev = n
        else:
            ranges.append(f"{start}" if start == prev else f"{start}..{prev}")
            start = prev = n
    ranges.append(f"{start}" if start == prev else f"{start}..{prev}")
    return ranges


def scan_scene(scene_id: str, expected_frames: int, expected_size: Tuple[int, int]) -> Dict[str, object]:
    scene_dir = FINAL_RENDERS_DIR / scene_id
    valid_frames: List[int] = []
    invalid_frames: List[Dict[str, str]] = []
    total_bytes = 0
    latest_mtime = 0.0
    for f in range(1, expected_frames + 1):
        p = scene_dir / f"frame_{f:04d}.png"
        if not p.exists():
            continue
        ok, reason = validate_png(p, expected_size=expected_size)
        if ok:
            valid_frames.append(f)
            st = p.stat()
            total_bytes += st.st_size
            if st.st_mtime > latest_mtime:
                latest_mtime = st.st_mtime
        else:
            invalid_frames.append({"frame": f, "reason": reason})

    valid_set = set(valid_frames)
    missing = [f for f in range(1, expected_frames + 1) if f not in valid_set]
    status = "complete" if not missing else ("in_progress" if valid_frames else "pending")

    stats_files = sorted(p.name for p in scene_dir.glob("stats*.json")) if scene_dir.is_dir() else []
    return {
        "scene_id": scene_id,
        "dir": str(scene_dir.relative_to(PROJECT_ROOT)),
        "expected_frames": expected_frames,
        "valid_frames": len(valid_frames),
        "missing_count": len(missing),
        "missing_ranges": compress_missing_ranges(missing),
        "missing_frames": missing,
        "invalid_frames": invalid_frames,
        "status": status,
        "valid_bytes": total_bytes,
        "latest_mtime": latest_mtime,
        "stats_files": stats_files,
        "_valid_frame_nums": valid_frames,
    }


def archive_scene(
    scene_info: Dict[str, object],
    backup_dir: Path,
    include_partial: bool = False,
) -> Optional[Dict[str, object]]:
    scene_id = str(scene_info["scene_id"])
    status = str(scene_info["status"])
    valid_nums: List[int] = scene_info["_valid_frame_nums"]  # type: ignore[assignment]
    if not valid_nums:
        return None
    if status != "complete" and not include_partial:
        return None

    backup_dir.mkdir(parents=True, exist_ok=True)
    suffix = "frames" if status == "complete" else "partial_frames"
    tar_path = backup_dir / f"{scene_id}_{suffix}.tar"
    latest_src_mtime = float(scene_info["latest_mtime"])

    # Reuse existing archive if already up-to-date and non-empty
    reuse = False
    if tar_path.is_file() and tar_path.stat().st_size > 1024 and tar_path.stat().st_mtime >= latest_src_mtime:
        try:
            with tarfile.open(tar_path, "r") as tf:
                png_members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".png")]
                if len(png_members) == len(valid_nums):
                    reuse = True
        except Exception:
            reuse = False

    if not reuse:
        scene_dir = FINAL_RENDERS_DIR / scene_id
        tmp_tar = backup_dir / f".{tar_path.name}.tmp"
        print(f"[CKPT] Archiving {scene_id} ({len(valid_nums)} valid PNGs) -> {tar_path.name} ...", flush=True)
        with tarfile.open(tmp_tar, "w") as tf:
            for f in valid_nums:
                p = scene_dir / f"frame_{f:04d}.png"
                tf.add(p, arcname=f"renders/final/{scene_id}/frame_{f:04d}.png")
            for stats_name in scene_info["stats_files"]:  # type: ignore[attr-defined]
                sp = scene_dir / stats_name
                if sp.is_file():
                    tf.add(sp, arcname=f"renders/final/{scene_id}/{stats_name}")
        tmp_tar.replace(tar_path)
    else:
        print(f"[CKPT] Reusing up-to-date archive {tar_path.name} ({len(valid_nums)} PNGs).", flush=True)

    size_bytes = tar_path.stat().st_size
    digest = sha256_file(tar_path)
    return {
        "scene_id": scene_id,
        "archive_name": tar_path.name,
        "path": str(tar_path),
        "partial": status != "complete",
        "frame_count": len(valid_nums),
        "size_bytes": size_bytes,
        "sha256": digest,
    }


def inspect_existing_archive(scene_id: str, backup_dir: Path, expected_frames: int) -> Optional[Dict[str, object]]:
    for suffix, partial in (("frames", False), ("partial_frames", True)):
        tar_path = backup_dir / f"{scene_id}_{suffix}.tar"
        if tar_path.is_file() and tar_path.stat().st_size > 1024:
            return {
                "scene_id": scene_id,
                "archive_name": tar_path.name,
                "path": str(tar_path),
                "partial": partial,
                "frame_count": expected_frames if not partial else -1,
                "size_bytes": tar_path.stat().st_size,
                "sha256": sha256_file(tar_path),
            }
    return None


def ffprobe_json(path: Path) -> Dict[str, object]:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        text=True,
    )
    return json.loads(out)


def build_partial_mp4(scene_infos: List[Dict[str, object]], backup_dir: Path) -> Optional[Dict[str, object]]:
    """Assemble contiguous completed leading scenes into a playable native-res partial MP4."""
    contiguous: List[Dict[str, object]] = []
    for info in scene_infos:
        if info["status"] == "complete":
            contiguous.append(info)
        else:
            break
    if not contiguous:
        print("[CKPT] No contiguous completed leading scenes for partial MP4.", flush=True)
        return None

    fps = FINAL_PROFILE.fps
    total_frames = sum(int(s["expected_frames"]) for s in contiguous)
    duration_sec = round(total_frames / float(fps), 6)
    dur_label = int(round(duration_sec))
    out_mp4 = backup_dir / f"{FILM_SLUG}-partial-{dur_label}s.mp4"
    tmp_mp4 = backup_dir / f".{out_mp4.name}.tmp.mp4"
    backup_dir.mkdir(parents=True, exist_ok=True)

    fade_start = max(0.0, duration_sec - 1.0)
    print(
        f"[CKPT] Assembling partial MP4 ({len(contiguous)} scenes, {total_frames} frames, {duration_sec:.2f}s) -> {out_mp4.name} ...",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="al3m_partial_") as tmpdir:
        seq_dir = Path(tmpdir)
        idx = 1
        for info in contiguous:
            sid = str(info["scene_id"])
            nframes = int(info["expected_frames"])
            for f in range(1, nframes + 1):
                src = FINAL_RENDERS_DIR / sid / f"frame_{f:04d}.png"
                dst = seq_dir / f"frame_{idx:05d}.png"
                os.symlink(src, dst)
                idx += 1

        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "warning",
            "-framerate",
            str(fps),
            "-start_number",
            "1",
            "-i",
            str(seq_dir / "frame_%05d.png"),
        ]
        if AUDIO_PATH.is_file():
            cmd.extend(
                [
                    "-t",
                    f"{duration_sec:.6f}",
                    "-i",
                    str(AUDIO_PATH),
                    "-af",
                    f"afade=t=out:st={fade_start:.3f}:d=1.0",
                ]
            )
        cmd.extend(
            [
                "-frames:v",
                str(total_frames),
                "-c:v",
                FFMPEG_VIDEO_CODEC,
                "-profile:v",
                FFMPEG_VIDEO_PROFILE,
                "-pix_fmt",
                FFMPEG_PIX_FMT,
                "-crf",
                str(FFMPEG_CRF),
                "-preset",
                FFMPEG_PRESET,
                "-r",
                str(fps),
            ]
        )
        if AUDIO_PATH.is_file():
            cmd.extend(
                [
                    "-c:a",
                    FFMPEG_AUDIO_CODEC,
                    "-b:a",
                    FFMPEG_AUDIO_BITRATE,
                    "-ar",
                    str(FFMPEG_AUDIO_SAMPLE_RATE),
                    "-ac",
                    str(FFMPEG_AUDIO_CHANNELS),
                    "-t",
                    f"{duration_sec:.6f}",
                ]
            )
        cmd.extend(["-movflags", "+faststart", str(tmp_mp4)])
        subprocess.run(cmd, check=True)

    # Full decode integrity check
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(tmp_mp4), "-f", "null", "-"],
        check=True,
    )
    tmp_mp4.replace(out_mp4)

    probe = ffprobe_json(out_mp4)
    fmt = probe.get("format", {})
    vstream = next((s for s in probe.get("streams", []) if s.get("codec_type") == "video"), {})
    astream = next((s for s in probe.get("streams", []) if s.get("codec_type") == "audio"), {})
    result = {
        "name": out_mp4.name,
        "path": str(out_mp4),
        "scenes_included": [str(s["scene_id"]) for s in contiguous],
        "frame_count": total_frames,
        "duration_sec": float(fmt.get("duration", duration_sec)),
        "size_bytes": out_mp4.stat().st_size,
        "sha256": sha256_file(out_mp4),
        "video": {
            "codec": vstream.get("codec_name"),
            "profile": vstream.get("profile"),
            "pix_fmt": vstream.get("pix_fmt"),
            "width": vstream.get("width"),
            "height": vstream.get("height"),
            "r_frame_rate": vstream.get("r_frame_rate"),
            "nb_frames": vstream.get("nb_frames"),
        },
        "audio": {
            "codec": astream.get("codec_name"),
            "sample_rate": astream.get("sample_rate"),
            "channels": astream.get("channels"),
            "bit_rate": astream.get("bit_rate"),
            "fade_out_sec": [round(fade_start, 3), round(duration_sec, 3)],
        },
        "decode_check": "ok",
    }
    print(
        f"[CKPT] Partial MP4 verified: {out_mp4.name} ({result['size_bytes']} B, "
        f"{result['video']['width']}x{result['video']['height']}, {result['duration_sec']:.3f}s, decode=ok)",
        flush=True,
    )
    return result


def write_sha256sums(backup_dir: Path, files: List[Path]) -> Path:
    sums_path = backup_dir / "SHA256SUMS.txt"
    lines = []
    for p in sorted(files, key=lambda x: x.name):
        if p.is_file():
            lines.append(f"{sha256_file(p)}  {p.name}")
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sums_path


def query_release_assets() -> Tuple[Optional[str], Dict[str, Dict[str, object]]]:
    proc = subprocess.run(
        ["gh", "release", "view", RELEASE_TAG, "--repo", GITHUB_REPO, "--json", "url,assets"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return None, {}
    data = json.loads(proc.stdout)
    assets_map: Dict[str, Dict[str, object]] = {}
    for a in data.get("assets", []):
        assets_map[a["name"]] = {
            "url": a.get("url"),
            "size": a.get("size"),
            "state": a.get("state"),
        }
    return data.get("url"), assets_map


def ensure_and_upload_release(upload_files: List[Path], release_notes: str) -> Tuple[Optional[str], Dict[str, Dict[str, object]]]:
    url, _ = query_release_assets()
    if url is None:
        print(f"[CKPT] Creating GitHub pre-release '{RELEASE_TAG}' on {GITHUB_REPO} ...", flush=True)
        subprocess.run(
            [
                "gh",
                "release",
                "create",
                RELEASE_TAG,
                "--repo",
                GITHUB_REPO,
                "--prerelease",
                "--title",
                f"{FILM_TITLE} — Frame Checkpoints",
                "--notes",
                release_notes,
            ],
            check=True,
        )
    else:
        print(f"[CKPT] Updating existing GitHub pre-release '{RELEASE_TAG}' ...", flush=True)
        subprocess.run(
            [
                "gh",
                "release",
                "edit",
                RELEASE_TAG,
                "--repo",
                GITHUB_REPO,
                "--notes",
                release_notes,
            ],
            check=True,
        )

    existing_files = [str(p) for p in upload_files if p.is_file()]
    if existing_files:
        print(f"[CKPT] Uploading {len(existing_files)} asset(s) to '{RELEASE_TAG}' ...", flush=True)
        subprocess.run(
            ["gh", "release", "upload", RELEASE_TAG, "--repo", GITHUB_REPO, "--clobber", *existing_files],
            check=True,
        )
    return query_release_assets()


def build_checkpoint_payload(
    scene_infos: List[Dict[str, object]],
    archives: List[Dict[str, object]],
    partial_mp4: Optional[Dict[str, object]],
    backup_dir: Path,
    release_url: Optional[str],
    release_assets: Dict[str, Dict[str, object]],
) -> Dict[str, object]:
    fps = FINAL_PROFILE.fps
    total_expected = get_total_frames(fps)
    total_valid = sum(int(s["valid_frames"]) for s in scene_infos)
    total_remaining = total_expected - total_valid

    # Attach download URLs to archives and partial_mp4 when present
    arch_list = []
    for a in archives:
        item = dict(a)
        ra = release_assets.get(str(a["archive_name"]))
        if ra:
            item["release_url"] = ra.get("url")
            item["release_size"] = ra.get("size")
        arch_list.append(item)

    partial_out = dict(partial_mp4) if partial_mp4 else None
    if partial_out:
        ra = release_assets.get(str(partial_out["name"]))
        if ra:
            partial_out["release_url"] = ra.get("url")
            partial_out["release_size"] = ra.get("size")

    scenes_clean = []
    for s in scene_infos:
        d = {k: v for k, v in s.items() if not k.startswith("_") and k != "latest_mtime"}
        scenes_clean.append(d)

    pending_scenes = [str(s["scene_id"]) for s in scene_infos if s["status"] != "complete"]
    resume_scene_arg = ",".join(pending_scenes) if pending_scenes else ""

    resume_steps = [
        f"git clone https://github.com/{GITHUB_REPO}.git && cd Al3m-Cinematic",
        f"# Download scene tar archives from: https://github.com/{GITHUB_REPO}/releases/tag/{RELEASE_TAG}",
        "mkdir -p ../Al3m-Cinematic-backups && cd ../Al3m-Cinematic-backups && sha256sum -c SHA256SUMS.txt",
        "for f in *_frames.tar; do tar -xf \"$f\" -C ../Al3m-Cinematic; done && cd ../Al3m-Cinematic",
    ]
    if resume_scene_arg:
        resume_steps.append(
            f"python3 src/pipeline/render_final.py --scenes {resume_scene_arg} --resume --workers 1"
        )
    else:
        resume_steps.append("# All 720 frames are already complete!")
    resume_steps.append("python3 src/pipeline/mux_video.py")

    return {
        "film_title": FILM_TITLE,
        "repository": GITHUB_REPO,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "git": get_git_info(),
        "render_profile": {
            "name": FINAL_PROFILE.name,
            "width": FINAL_PROFILE.width,
            "height": FINAL_PROFILE.height,
            "fps": FINAL_PROFILE.fps,
            "samples": FINAL_PROFILE.samples,
            "engine": FINAL_PROFILE.engine,
            "denoiser": "OPENIMAGEDENOISE (OIDN 2.3.0)",
            "color_management": f"AgX ({FINAL_PROFILE.color_look})",
            "use_motion_blur": FINAL_PROFILE.use_motion_blur,
            "shutter": FINAL_PROFILE.shutter,
            "adaptive_sampling": FINAL_PROFILE.adaptive_sampling,
            "adaptive_threshold": FINAL_PROFILE.adaptive_threshold,
            "max_bounces": FINAL_PROFILE.max_bounces,
            "diffuse_bounces": FINAL_PROFILE.diffuse_bounces,
            "glossy_bounces": FINAL_PROFILE.glossy_bounces,
            "transmission_bounces": FINAL_PROFILE.transmission_bounces,
            "transparent_max_bounces_note": "Scene-specific preserved (32 on scene_02, 64 on scenes 03/04).",
        },
        "scene_format_note": (
            "No binary .blend files are used: all 6 scenes are 100% deterministic procedural Python "
            "scripts under src/scenes/*.py consuming assets/textures/*.png and assets/audio/soundtrack.wav."
        ),
        "progress": {
            "total_frames_target": total_expected,
            "valid_frames_completed": total_valid,
            "remaining_frames": total_remaining,
            "percent_complete": round((total_valid / float(total_expected)) * 100.0, 2),
            "pending_scenes": pending_scenes,
            "all_frames_complete": total_remaining == 0,
        },
        "scenes": scenes_clean,
        "backup_dir": str(backup_dir),
        "backup_archives": arch_list,
        "partial_mp4": partial_out,
        "github_release": {
            "tag": RELEASE_TAG,
            "prerelease": True,
            "url": release_url or f"https://github.com/{GITHUB_REPO}/releases/tag/{RELEASE_TAG}",
            "assets": release_assets,
        },
        "resume_instructions": resume_steps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Checkpoint verified rendered frames and backups.")
    parser.add_argument("--backup-dir", type=Path, default=DEFAULT_BACKUP_DIR)
    parser.add_argument("--archive", action="store_true", help="Create/refresh uncompressed .tar archives for completed scenes.")
    parser.add_argument("--include-partial", action="store_true", help="Also archive in-progress scenes as *_partial_frames.tar.")
    parser.add_argument("--partial-mp4", action="store_true", help="Build playable partial MP4 of contiguous completed scenes.")
    parser.add_argument("--update", action="store_true", help="Write/refresh CHECKPOINT.json.")
    parser.add_argument("--upload", action="store_true", help="Upload archives, partial MP4, checksums, and CHECKPOINT.json to pre-release checkpoint-frames.")
    args = parser.parse_args()

    if not any((args.archive, args.partial_mp4, args.update, args.upload)):
        args.update = True

    expected_size = (FINAL_PROFILE.width, FINAL_PROFILE.height)
    fps = FINAL_PROFILE.fps
    scene_infos = [scan_scene(s.scene_id, s.frame_count(fps), expected_size) for s in SCENES]

    # Preserve previous partial_mp4 metadata if not rebuilding this run
    prev_partial: Optional[Dict[str, object]] = None
    if CHECKPOINT_PATH.is_file():
        try:
            prev_data = json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
            prev_partial = prev_data.get("partial_mp4")
        except Exception:
            prev_partial = None

    archives: List[Dict[str, object]] = []
    if args.archive or args.upload:
        for info in scene_infos:
            rec = archive_scene(info, args.backup_dir, include_partial=args.include_partial)
            if rec:
                archives.append(rec)
    else:
        for info in scene_infos:
            rec = inspect_existing_archive(str(info["scene_id"]), args.backup_dir, int(info["expected_frames"]))
            if rec:
                archives.append(rec)

    partial_mp4 = prev_partial
    if args.partial_mp4:
        built = build_partial_mp4(scene_infos, args.backup_dir)
        if built:
            partial_mp4 = built

    # Recompute SHA256SUMS.txt across backup files
    checksum_targets: List[Path] = [Path(str(a["path"])) for a in archives]
    if partial_mp4 and Path(str(partial_mp4.get("path", ""))).is_file():
        checksum_targets.append(Path(str(partial_mp4["path"])))
    sums_path: Optional[Path] = None
    if checksum_targets:
        sums_path = write_sha256sums(args.backup_dir, checksum_targets)

    release_url, release_assets = query_release_assets()
    payload = build_checkpoint_payload(scene_infos, archives, partial_mp4, args.backup_dir, release_url, release_assets)

    if args.update or args.upload:
        CHECKPOINT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(
            f"[CKPT] Wrote {CHECKPOINT_PATH} ({payload['progress']['valid_frames_completed']}/"
            f"{payload['progress']['total_frames_target']} valid frames, {payload['progress']['percent_complete']}%).",
            flush=True,
        )

    if args.upload:
        upload_list = list(checksum_targets)
        if sums_path and sums_path.is_file():
            upload_list.append(sums_path)
        upload_list.append(CHECKPOINT_PATH)
        prog = payload["progress"]
        notes = (
            f"Persistent checkpoint backup for **{FILM_TITLE}** (`{FINAL_PROFILE.width}×{FINAL_PROFILE.height}` "
            f"@ `{FINAL_PROFILE.fps} FPS`, `{FINAL_PROFILE.samples} spp` Cycles CPU + OIDN 2.3.0 + AgX + motion blur).\n\n"
            f"- **Progress:** `{prog['valid_frames_completed']}/{prog['total_frames_target']}` valid PNG frames "
            f"(`{prog['percent_complete']}%`)\n"
            f"- **Pending scenes:** `{', '.join(prog['pending_scenes']) or 'none'}`\n"
            f"- Verify downloads with `sha256sum -c SHA256SUMS.txt` and see `CHECKPOINT.json` for exact resume commands."
        )
        release_url, release_assets = ensure_and_upload_release(upload_list, notes)
        # Re-write CHECKPOINT.json with exact live Release download URLs & re-upload manifest once
        payload = build_checkpoint_payload(scene_infos, archives, partial_mp4, args.backup_dir, release_url, release_assets)
        CHECKPOINT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        subprocess.run(
            ["gh", "release", "upload", RELEASE_TAG, "--repo", GITHUB_REPO, "--clobber", str(CHECKPOINT_PATH)],
            check=True,
        )
        release_url, release_assets = query_release_assets()
        print(f"[CKPT] Uploaded {len(upload_list)} assets to {release_url}", flush=True)


if __name__ == "__main__":
    main()
