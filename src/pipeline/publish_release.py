"""Commit/push source code and publish GitHub Release v1.0.0 with the final MP4.

Respects .gitignore so raw PNG sequences and MP4 binaries are NEVER committed
to git history. Uploads `renders/final/Earth-The-Final-Rotation.mp4` as a
GitHub Release asset and outputs the exact direct download URL.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline import config  # noqa: E402


def _run(cmd: list[str], check: bool = True, capture: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        check=check,
        capture_output=capture,
        text=True,
    )


def _format_release_notes(media_report: dict) -> str:
    video = media_report.get("video", {})
    audio = media_report.get("audio", {})
    lines = [
        f"# {config.FILM_TITLE}",
        "",
        "Procedural 3D CGI short film rendered in headless Blender Cycles, "
        "scored with 100% original Python (NumPy/SciPy) procedural audio, and "
        "mastered with FFmpeg.",
        "",
        "## Technical Specifications (Native — Zero Upscaling / Zero Frame Interpolation)",
        f"- **Resolution:** {media_report.get('native_resolution')}",
        f"- **Frame Rate:** {video.get('r_frame_rate')} fps ({video.get('nb_frames')} frames)",
        f"- **Duration:** {media_report.get('duration_sec')} seconds",
        f"- **Video Codec:** {video.get('codec')} ({video.get('profile')}, {video.get('pix_fmt')}, CRF {config.FFMPEG_CRF}, `+faststart`)",
        f"- **Audio Codec:** {audio.get('codec')} ({audio.get('sample_rate')} Hz, {audio.get('channels')}ch, ~{config.FFMPEG_AUDIO_BITRATE})",
        f"- **File Size:** {media_report.get('file_size_mb')} MB",
        f"- **Full Decode Check:** {'PASS (0 errors)' if media_report.get('decode_check_passed') else 'FAIL'}",
        "",
        "## Sequence Timeline",
    ]
    for s in config.SCENES:
        lines.append(
            f"- **{s.start_sec:02.0f}–{s.end_sec:02.0f}s (`{s.scene_id}`):** {s.description}"
        )
    return "\n".join(lines) + "\n"


def _ensure_no_large_binaries_staged() -> None:
    res = _run(["git", "diff", "--cached", "--name-only"], capture=True)
    for rel in res.stdout.splitlines():
        if rel.endswith((".mp4", ".mov", ".mkv", ".exr")) or rel.startswith(
            ("renders/preview/", "renders/final/")
        ):
            if not rel.endswith(".gitkeep"):
                raise RuntimeError(f"Refusing to commit binary/render artifact: {rel}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Publish GitHub Release v1.0.0")
    parser.add_argument("--tag", default=config.RELEASE_TAG)
    parser.add_argument("--repo", default=config.GITHUB_REPO)
    parser.add_argument("--mp4", type=Path, default=config.FINAL_MP4_PATH)
    parser.add_argument("--media-report", type=Path, default=config.MEDIA_REPORT_PATH)
    parser.add_argument("--push-code", action="store_true", help="Commit & push source files first")
    parser.add_argument("--commit-message", default="feat: complete Earth: The Final Rotation production pipeline")
    parser.add_argument("--clobber", action="store_true", help="Replace existing release asset if present")
    args = parser.parse_args()

    if not shutil.which("gh"):
        raise RuntimeError("`gh` CLI not found on PATH.")
    if not args.mp4.is_file():
        raise FileNotFoundError(f"Final MP4 missing: {args.mp4}")
    if not args.media_report.is_file():
        raise FileNotFoundError(f"Media report missing: {args.media_report}")

    media_report = json.loads(args.media_report.read_text())
    if not media_report.get("decode_check_passed"):
        raise RuntimeError("Refusing to publish: media_report.json indicates decode check failed.")

    if args.push_code:
        # Stage respecting .gitignore
        _run(["git", "add", "-A"])
        _ensure_no_large_binaries_staged()
        status = _run(["git", "status", "--porcelain"], capture=True).stdout.strip()
        if status:
            _run(["git", "commit", "-m", args.commit_message])
        else:
            print("[release] Working tree clean; no new commit needed.", flush=True)
        branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], capture=True).stdout.strip()
        _run(["git", "push", "origin", branch])
        print(f"[release] Pushed branch '{branch}' to origin.", flush=True)

    notes = _format_release_notes(media_report)
    notes_file = config.FINAL_RENDERS_DIR / "release_notes.md"
    notes_file.parent.mkdir(parents=True, exist_ok=True)
    notes_file.write_text(notes)

    exists = _run(
        ["gh", "release", "view", args.tag, "--repo", args.repo],
        check=False,
        capture=True,
    ).returncode == 0

    if exists:
        print(f"[release] Release {args.tag} already exists; uploading asset...", flush=True)
        upload_cmd = [
            "gh",
            "release",
            "upload",
            args.tag,
            str(args.mp4),
            "--repo",
            args.repo,
        ]
        if args.clobber:
            upload_cmd.append("--clobber")
        _run(upload_cmd)
        _run(
            [
                "gh",
                "release",
                "edit",
                args.tag,
                "--repo",
                args.repo,
                "--title",
                f"{config.FILM_TITLE} ({args.tag})",
                "--notes-file",
                str(notes_file),
            ]
        )
    else:
        print(f"[release] Creating release {args.tag} on {args.repo}...", flush=True)
        _run(
            [
                "gh",
                "release",
                "create",
                args.tag,
                str(args.mp4),
                "--repo",
                args.repo,
                "--title",
                f"{config.FILM_TITLE} ({args.tag})",
                "--notes-file",
                str(notes_file),
            ]
        )

    info_raw = _run(
        [
            "gh",
            "release",
            "view",
            args.tag,
            "--repo",
            args.repo,
            "--json",
            "tagName,url,assets",
        ],
        capture=True,
    ).stdout
    info = json.loads(info_raw)
    asset_url = None
    for asset in info.get("assets", []):
        if asset.get("name") == args.mp4.name:
            asset_url = asset.get("url") or (
                f"https://github.com/{args.repo}/releases/download/{args.tag}/{args.mp4.name}"
            )
            break
    direct_download_url = (
        f"https://github.com/{args.repo}/releases/download/{args.tag}/{args.mp4.name}"
    )

    report = {
        "repo": args.repo,
        "tag": args.tag,
        "release_url": info.get("url"),
        "asset_name": args.mp4.name,
        "asset_api_url": asset_url,
        "direct_download_url": direct_download_url,
        "assets": info.get("assets", []),
    }
    rel_report_path = config.FINAL_RENDERS_DIR / "release_report.json"
    rel_report_path.write_text(json.dumps(report, indent=2) + "\n")

    print(f"[release][OK] Release URL: {report['release_url']}", flush=True)
    print(f"[release][OK] Direct Download URL: {direct_download_url}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
