"""Single source of truth for 'Earth: The Final Rotation' pipeline configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

FILM_TITLE = "Earth: The Final Rotation"
FILM_SLUG = "Earth-The-Final-Rotation"
RELEASE_TAG = "v1.0.0"
GITHUB_REPO = "ahmedhussain00/Al3m-Cinematic"
TOTAL_DURATION_SEC = 60.0

# Repository layout
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
SCENES_DIR = SRC_DIR / "scenes"
ASSETS_DIR = PROJECT_ROOT / "assets"
TEXTURES_DIR = ASSETS_DIR / "textures"
AUDIO_DIR = ASSETS_DIR / "audio"
AUDIO_PATH = AUDIO_DIR / "soundtrack.wav"
AUDIO_REPORT_PATH = AUDIO_DIR / "audio_report.json"
BENCHMARKS_DIR = PROJECT_ROOT / "benchmarks"
BENCHMARK_REPORT_PATH = BENCHMARKS_DIR / "benchmark_report.json"

RENDERS_DIR = PROJECT_ROOT / "renders"
PREVIEW_RENDERS_DIR = RENDERS_DIR / "preview"
FINAL_RENDERS_DIR = RENDERS_DIR / "final"
FINAL_MP4_PATH = FINAL_RENDERS_DIR / f"{FILM_SLUG}.mp4"
MEDIA_REPORT_PATH = FINAL_RENDERS_DIR / "media_report.json"
PREVIEW_MP4_PATH = PREVIEW_RENDERS_DIR / f"{FILM_SLUG}-preview.mp4"


@dataclass(frozen=True)
class SceneSpec:
    scene_id: str
    module: str
    title: str
    start_sec: float
    end_sec: float
    seed: int
    fade_in_sec: float = 0.0
    fade_out_sec: float = 0.0
    description: str = ""

    @property
    def duration_sec(self) -> float:
        return round(self.end_sec - self.start_sec, 6)

    def frame_count(self, fps: int) -> int:
        return int(round(self.duration_sec * fps))

    def global_frame_range(self, fps: int) -> Tuple[int, int]:
        start_frame = int(round(self.start_sec * fps)) + 1
        end_frame = int(round(self.end_sec * fps))
        return start_frame, end_frame


@dataclass(frozen=True)
class RenderProfile:
    name: str
    width: int
    height: int
    fps: int
    samples: int
    engine: str = "CYCLES"
    use_motion_blur: bool = True
    shutter: float = 0.5
    use_denoise: bool = True
    color_look: str = "AgX - Medium High Contrast"
    adaptive_sampling: bool = True
    adaptive_threshold: float = 0.03
    max_bounces: int = 6
    diffuse_bounces: int = 2
    glossy_bounces: int = 3
    transmission_bounces: int = 4
    transparent_bounces: int = 8
    volume_bounces: int = 1
    preview: bool = False
    note: str = ""


SCENES: List[SceneSpec] = [
    SceneSpec(
        scene_id="scene_01_orbit",
        module="src.scenes.scene_01_orbit",
        title="Orbital Approach",
        start_sec=0.0,
        end_sec=10.0,
        seed=101,
        fade_in_sec=0.8,
        fade_out_sec=0.0,
        description="Photorealistic Earth from orbit; camera slowly approaches sunlit coastal horizon.",
    ),
    SceneSpec(
        scene_id="scene_02_city",
        module="src.scenes.scene_02_city",
        title="Atmospheric Instability",
        start_sec=10.0,
        end_sec=20.0,
        seed=202,
        fade_in_sec=0.0,
        fade_out_sec=0.0,
        description="Modern coastal metropolis destabilizing under storm winds, lightning, and swelling sea.",
    ),
    SceneSpec(
        scene_id="scene_03_waves",
        module="src.scenes.scene_03_waves",
        title="The Colossal Wave",
        start_sec=20.0,
        end_sec=35.0,
        seed=303,
        fade_in_sec=0.0,
        fade_out_sec=0.0,
        description="Enormous tsunami wall rising and slamming the coastline with spray and debris.",
    ),
    SceneSpec(
        scene_id="scene_04_aerial",
        module="src.scenes.scene_04_aerial",
        title="Flooded Ruins",
        start_sec=35.0,
        end_sec=45.0,
        seed=404,
        fade_in_sec=0.0,
        fade_out_sec=0.0,
        description="Sweeping aerial sequence over the flooded, collapsing coastal skyline beneath storm clouds.",
    ),
    SceneSpec(
        scene_id="scene_05_ascent",
        module="src.scenes.scene_05_ascent",
        title="Ascent Through the Storm",
        start_sec=45.0,
        end_sec=55.0,
        seed=505,
        fade_in_sec=0.0,
        fade_out_sec=0.0,
        description="Climb out of turbulent storm clouds into space, revealing the cataclysm-altered Earth.",
    ),
    SceneSpec(
        scene_id="scene_06_pullback",
        module="src.scenes.scene_06_pullback",
        title="The Final Rotation",
        start_sec=55.0,
        end_sec=60.0,
        seed=606,
        fade_in_sec=0.0,
        fade_out_sec=1.2,
        description="Solemn cinematic pullback from the scarred Earth into deep cosmic darkness.",
    ),
]

assert abs(sum(s.duration_sec for s in SCENES) - TOTAL_DURATION_SEC) < 1e-6, (
    "Scene durations must sum to TOTAL_DURATION_SEC (60.0s)"
)


# Fast preview profile for visual QA across all 6 scenes (keyframe contact sheets + 60s animatic).
PREVIEW_PROFILE = RenderProfile(
    name="preview",
    width=640,
    height=360,
    fps=12,
    samples=16,
    engine="CYCLES",
    use_motion_blur=False,
    shutter=0.5,
    use_denoise=True,
    color_look="AgX - Medium High Contrast",
    adaptive_sampling=True,
    adaptive_threshold=0.05,
    max_bounces=4,
    diffuse_bounces=2,
    glossy_bounces=2,
    transmission_bounces=3,
    transparent_bounces=12,
    volume_bounces=0,
    preview=True,
    note="Native 640x360 @ 12 fps preview for QA visual review before final render.",
)

# Final native profile — approved from uncontended CPU benchmarks (#23) and
# real-scene Cycles vs EEVEE Next parity check (#32, #35).
# Zero fake upscaling and zero frame interpolation are ever used.
FINAL_PROFILE = RenderProfile(
    name="final",
    width=960,
    height=540,
    fps=12,
    samples=6,
    engine="CYCLES",
    use_motion_blur=True,
    shutter=0.5,
    use_denoise=True,
    color_look="AgX - Medium High Contrast",
    adaptive_sampling=True,
    adaptive_threshold=0.06,
    max_bounces=4,
    diffuse_bounces=2,
    glossy_bounces=2,
    transmission_bounces=4,
    transparent_bounces=16,
    volume_bounces=0,
    preview=False,
    note=(
        "Approved honest native profile: 960x540 qHD @ 12fps (720 frames), "
        "Cycles CPU + OIDN 2.3.0 + AgX, 6 spp adaptive (0.06), motion blur 0.5."
    ),
)


# FFmpeg encoding settings for final master (native resolution & FPS, no scaling/interpolation).
FFMPEG_VIDEO_CODEC = "libx264"
FFMPEG_VIDEO_PROFILE = "high"
FFMPEG_PIX_FMT = "yuv420p"
FFMPEG_CRF = 18
FFMPEG_PRESET = "slow"
FFMPEG_AUDIO_CODEC = "aac"
FFMPEG_AUDIO_BITRATE = "256k"
FFMPEG_AUDIO_SAMPLE_RATE = 48000
FFMPEG_AUDIO_CHANNELS = 2


def get_scene_by_id(scene_id: str) -> SceneSpec:
    for spec in SCENES:
        if spec.scene_id == scene_id:
            return spec
    valid = ", ".join(s.scene_id for s in SCENES)
    raise ValueError(f"Unknown scene_id '{scene_id}'. Valid scenes: {valid}")


def get_total_frames(fps: int) -> int:
    return sum(s.frame_count(fps) for s in SCENES)


def build_scene_runtime_config(spec: SceneSpec, profile: RenderProfile) -> Dict[str, object]:
    """Build the config dict passed to each scene module's build_scene(...)."""
    cfg = asdict(spec)
    cfg.update(
        {
            "duration_sec": spec.duration_sec,
            "width": profile.width,
            "height": profile.height,
            "fps": profile.fps,
            "samples": profile.samples,
            "engine": profile.engine,
            "preview": profile.preview,
            "film_title": FILM_TITLE,
            "total_duration_sec": TOTAL_DURATION_SEC,
            "assets_dir": str(ASSETS_DIR),
            "textures_dir": str(TEXTURES_DIR),
        }
    )
    return cfg
