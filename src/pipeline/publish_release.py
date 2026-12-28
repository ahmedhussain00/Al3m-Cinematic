"""Commit/push source code and publish GitHub Release v1.0.0 with the final MP4.

Respects .gitignore so raw PNG sequences and MP4 binaries are NEVER committed
to `main`. Attempts native `gh release upload` to `uploads.github.com` first;
if the environment's GitHub proxy blocks `uploads.github.com` (HTTP 401), cleanly
mirrors the final MP4 + `media_report.json` + SHA256 checksum onto a dedicated
orphan branch (`release-v1.0.0`), creates/edits the GitHub Release pointing to
the verified HTTP 200 raw download URL, and saves `renders/final/release_report.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline import config  # noqa: E402


def _run(
    cmd: list[str],
    check: bool = True,
    capture: bool = False,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd if cwd is not None else REPO_ROOT),
        check=check,
        capture_output=capture,
        text=True,
    )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _format_release_notes(
    media_report: dict,
    direct_url: str,
    sha256_hex: str,
    upload_method: str,
) -> str:
    video = media_report.get("video", {})
    audio = media_report.get("audio", {})
    lines = [
        f"# {config.FILM_TITLE}",
        "",
        "Procedural 3D CGI short film rendered in headless Blender `4.2.3 LTS` Cycles CPU "
        "(+ OpenImageDenoise `2.3.0` + `AgX - Medium High Contrast`), scored with 100% original "
        "Python (NumPy/SciPy) procedural audio, and mastered with FFmpeg.",
        "",
        "## Direct Download",
        f"- **Final MP4:** [{Path(media_report.get('output_path', config.FINAL_MP4_PATH)).name}]({direct_url})",
        f"- **SHA-256:** `{sha256_hex}`",
        f"- **Hosting method:** {upload_method}",
        "",
        "## Technical Specifications (Native — Zero Upscaling / Zero Frame Interpolation)",
        f"- **Resolution:** {media_report.get('native_resolution')}",
        f"- **Frame Rate:** {video.get('r_frame_rate')} fps ({video.get('nb_frames')} native frames)",
        f"- **Duration:** {media_report.get('duration_sec')} seconds",
        f"- **Video Codec:** {video.get('codec')} ({video.get('profile')}, {video.get('pix_fmt')}, CRF {config.FFMPEG_CRF}, `+faststart`)",
        f"- **Audio Codec:** {audio.get('codec')} ({audio.get('sample_rate')} Hz, {audio.get('channels')}ch, ~{config.FFMPEG_AUDIO_BITRATE})",
        f"- **File Size:** {media_report.get('file_size_mb')} MB ({media_report.get('file_size_bytes')} bytes)",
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
                raise RuntimeError(f"Refusing to commit binary/render artifact on main: {rel}")


def _mirror_to_orphan_branch(
    repo: str,
    branch: str,
    mp4_path: Path,
    media_report_path: Path,
    sha256_hex: str,
) -> dict[str, object]:
    """Push final MP4 + metadata to a dedicated orphan branch without touching `main`."""
    remote_url = _run(["git", "remote", "get-url", "origin"], capture=True).stdout.strip()
    with tempfile.TemporaryDirectory(prefix="rel_mirror_") as td:
        work = Path(td)
        shutil.copy2(mp4_path, work / mp4_path.name)
        shutil.copy2(media_report_path, work / "media_report.json")
        (work / "SHA256SUMS.txt").write_text(f"{sha256_hex}  {mp4_path.name}\n")

        _run(["git", "init", "-b", branch], cwd=work)
        # Copy git user config if configured locally
        for key in ("user.name", "user.email"):
            val = _run(["git", "config", "--get", key], check=False, capture=True).stdout.strip()
            if val:
                _run(["git", "config", key, val], cwd=work)
        _run(["git", "add", "-A"], cwd=work)
        _run(["git", "commit", "-m", f"release: {config.FILM_TITLE} ({branch})"], cwd=work)
        _run(["git", "remote", "add", "origin", remote_url], cwd=work)
        _run(["git", "push", "--force", "origin", branch], cwd=work)

    raw_url = f"https://raw.githubusercontent.com/{repo}/{branch}/{mp4_path.name}"
    sha_url = f"https://raw.githubusercontent.com/{repo}/{branch}/SHA256SUMS.txt"
    report_url = f"https://raw.githubusercontent.com/{repo}/{branch}/media_report.json"

    # Verify HTTP 200 and exact byte size
    req = urllib.request.Request(raw_url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as resp:
        status = resp.status
        cl = int(resp.headers.get("Content-Length", "0") or 0)
    expected = mp4_path.stat().st_size
    if status != 200 or (cl and cl != expected):
        raise RuntimeError(
            f"Mirror verification failed: status={status}, content_length={cl}, expected={expected}"
        )
    return {
        "branch": branch,
        "direct_download_url": raw_url,
        "sha256_url": sha_url,
        "media_report_url": report_url,
        "http_status": status,
        "content_length": cl or expected,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Publish GitHub Release v1.0.0")
    parser.add_argument("--tag", default=config.RELEASE_TAG)
    parser.add_argument("--repo", default=config.GITHUB_REPO)
    parser.add_argument("--mp4", type=Path, default=config.FINAL_MP4_PATH)
    parser.add_argument("--media-report", type=Path, default=config.MEDIA_REPORT_PATH)
    parser.add_argument("--push-code", action="store_true", help="Commit & push source files on main first")
    parser.add_argument("--commit-message", default="feat: finalize Earth: The Final Rotation v1.0.0")
    parser.add_argument("--clobber", action="store_true", help="Replace existing release asset if present")
    parser.add_argument("--fallback-branch", default="release-v1.0.0", help="Orphan branch mirror if uploads.github.com rejects")
    parser.add_argument("--no-fallback", action="store_true")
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

    sha256_hex = _sha256(args.mp4)

    if args.push_code:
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

    notes_file = config.FINAL_RENDERS_DIR / "release_notes.md"
    notes_file.parent.mkdir(parents=True, exist_ok=True)
    # Initial release notes (updated once final download URL & method are confirmed)
    default_asset_url = (
        f"https://github.com/{args.repo}/releases/download/{args.tag}/{args.mp4.name}"
    )
    notes_file.write_text(
        _format_release_notes(media_report, default_asset_url, sha256_hex, "GitHub Release asset")
    )

    exists = (
        _run(
            ["gh", "release", "view", args.tag, "--repo", args.repo],
            check=False,
            capture=True,
        ).returncode
        == 0
    )

    if not exists:
        print(f"[release] Creating release {args.tag} on {args.repo}...", flush=True)
        _run(
            [
                "gh",
                "release",
                "create",
                args.tag,
                "--repo",
                args.repo,
                "--title",
                f"{config.FILM_TITLE} ({args.tag})",
                "--notes-file",
                str(notes_file),
            ]
        )

    # Attempt native GitHub Release asset upload first
    upload_cmd = ["gh", "release", "upload", args.tag, str(args.mp4), "--repo", args.repo]
    if args.clobber:
        upload_cmd.append("--clobber")
    up_res = _run(upload_cmd, check=False, capture=True)

    upload_method = "GitHub Release asset"
    direct_download_url = default_asset_url
    mirror_info = None

    if up_res.returncode != 0:
        print(
            f"[release][WARN] Native release upload failed (rc={up_res.returncode}): "
            f"{up_res.stderr.strip()[:240]}",
            flush=True,
        )
        if args.no_fallback:
            raise RuntimeError(f"Release asset upload failed: {up_res.stderr}")
        print(
            f"[release] Falling back to orphan branch mirror '{args.fallback_branch}'...",
            flush=True,
        )
        mirror_info = _mirror_to_orphan_branch(
            args.repo, args.fallback_branch, args.mp4, args.media_report, sha256_hex
        )
        direct_download_url = str(mirror_info["direct_download_url"])
        upload_method = (
            f"Orphan branch `{args.fallback_branch}` mirror "
            f"(verified HTTP {mirror_info['http_status']}; `uploads.github.com` returned auth error)"
        )

    # Update release notes with exact verified direct download URL & checksum
    notes_file.write_text(
        _format_release_notes(media_report, direct_download_url, sha256_hex, upload_method)
    )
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

    report = {
        "repo": args.repo,
        "tag": args.tag,
        "release_url": info.get("url"),
        "asset_name": args.mp4.name,
        "sha256": sha256_hex,
        "upload_method": upload_method,
        "direct_download_url": direct_download_url,
        "mirror_info": mirror_info,
        "assets": info.get("assets", []),
    }
    rel_report_path = config.FINAL_RENDERS_DIR / "release_report.json"
    rel_report_path.write_text(json.dumps(report, indent=2) + "\n")

    print(f"[release][OK] Release URL: {report['release_url']}", flush=True)
    print(f"[release][OK] Direct Download URL: {direct_download_url}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
