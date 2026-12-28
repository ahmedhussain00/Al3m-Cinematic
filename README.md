# Earth: The Final Rotation

A 60-second procedural 3D CGI short film created with **Blender** (Cycles CPU), **Python**, and **FFmpeg**, paired with a 100% original procedural soundtrack synthesized with **NumPy** and **SciPy**.

> No stock footage, no copyrighted audio, no watermarks, no text overlays, no fake upscaling, and no frame interpolation.

## Sequence Timeline (60.0s total)

| Time | Scene ID | Title | Description |
| --- | --- | --- | --- |
| 00–10s | `scene_01_orbit` | Orbital Approach | Photorealistic Earth from orbit; camera slowly approaches sunlit coastal horizon. |
| 10–20s | `scene_02_city` | Atmospheric Instability | Modern coastal metropolis destabilizing under storm winds, lightning, and swelling sea. |
| 20–35s | `scene_03_waves` | The Colossal Wave | Enormous tsunami wall rising and slamming the coastline with spray and debris. |
| 35–45s | `scene_04_aerial` | Flooded Ruins | Sweeping aerial sequence over the flooded, collapsing coastal skyline beneath storm clouds. |
| 45–55s | `scene_05_ascent` | Ascent Through the Storm | Climb out of turbulent storm clouds into space, revealing the cataclysm-altered Earth. |
| 55–60s | `scene_06_pullback` | The Final Rotation | Solemn cinematic pullback from the scarred Earth into deep cosmic darkness. |

## Repository Structure

```text
src/
  pipeline/
    config.py                 # Single source of truth for timeline, profiles, paths
    blender_utils.py          # Blender 4.0–4.3 safe helpers (AgX/OIDN, BSDF, camera, compositor)
    png_utils.py              # Stdlib PNG header/IEND integrity checker & frame spec parser
    _blender_render_scene.py  # Headless Blender per-scene renderer with atomic writes & retries
    render_preview.py         # Keyframes, contact sheets & low-res 60s preview MP4
    render_final.py           # Coordinated resumable multi-scene final renderer
    mux_video.py              # Frame-exact stitching, AAC muxing, ffprobe & decode verification
    publish_release.py        # GitHub Release v1.0.0 publisher (respects .gitignore)
  scenes/
    scene_01_orbit.py
    scene_02_city.py
    scene_03_waves.py
    scene_04_aerial.py
    scene_05_ascent.py
    scene_06_pullback.py
    _city_shared.py
  audio/
    generate_soundtrack.py    # Original 60.0s procedural score & foley/SFX synthesis
assets/
  textures/                   # 4096×2048 equirectangular Earth textures + provenance README
  audio/                      # soundtrack.wav + audio_report.json
benchmarks/
  bench_render.py             # CPU rendering benchmark across resolutions
  benchmark_report.json       # Measured hardware benchmark results
renders/
  preview/                    # Preview keyframes, contact sheets, animatic MP4 (gitignored)
  final/                      # Final PNG sequences, MP4, media/release reports (gitignored)
```

## Scene Builder Contract

Every scene module implements:

```python
def build_scene(config: dict, num_frames: int, fps: int, assets_dir: str, preview: bool = False) -> None:
```

The runner clears the scene, applies baseline render settings, calls `build_scene(...)`, and then enforces exact native resolution, FPS, frame range (`1..num_frames`), sample count, and PNG RGB output path.

## Pipeline Usage

```bash
# 1. Generate original soundtrack (48 kHz stereo, 60.000s)
python3 src/audio/generate_soundtrack.py

# 2. Render QA preview keyframes, contact sheets, and low-res 60s animatic
python3 src/pipeline/render_preview.py --all

# 3. Render final frames (resumable, skips verified valid PNGs, retries failures)
python3 src/pipeline/render_final.py --resume

# 4. Stitch PNG frames + mux soundtrack into final MP4 (called automatically by render_final.py)
python3 src/pipeline/mux_video.py

# 5. Publish source code & GitHub Release v1.0.0 with MP4 asset
python3 src/pipeline/publish_release.py --push-code
```

## Technical Specs & Hardware (Honest Native Delivery)

- **Native Resolution:** `960 × 540` (16:9 qHD — zero fake upscaling)
- **Native Frame Rate:** `12 FPS` (`720` rendered frames across exact `60.0 s`: `120 + 120 + 180 + 120 + 120 + 60` — zero frame interpolation)
- **Render Engine:** Blender `4.2.3 LTS` Cycles (CPU) + **OpenImageDenoise 2.3.0** + **AgX - Medium High Contrast**
- **Sampling & Light Paths:** `6 spp`, adaptive sampling (`threshold=0.06`), `use_persistent_data=True`, `max_bounces=4`, `diffuse=2`, `glossy=2`, `transmission=4`, `transparent_max_bounces=16` (Scenes 02/03/04 override to `32`/`64` for layered storm/spray/smoke transparency), motion blur enabled (`shutter=0.5`)
- **Video Mastering:** FFmpeg `libx264` High profile, `yuv420p`, `CRF 18`, `slow` preset, `-movflags +faststart`
- **Audio Mastering:** 100% original procedural Python synthesis (`src/audio/generate_soundtrack.py`, NumPy + SciPy, 2-pass EBU R128 `loudnorm`, `seed=20261227`), zero copyrighted samples, zero narration — mastered to `48 kHz` 24-bit stereo WAV (`-14.4 LUFS`, `-1.18 dBFS` true peak, `0` clipped samples), muxed as AAC `256 kbps` `48 kHz` stereo
- **Hardware:** 4-core `Intel Xeon Platinum 8581C @ 2.10 GHz` (CPU-only, no GPU), `15.6 GiB` RAM (+`8 GiB` swap)
- **Benchmark Rationale (`benchmarks/benchmark_report.json` & `renders/preview/engine_test/`):**
  - Uncontended `cycles_8spp_oidn` took `5.3s/f` at `640×360`, `19.8s/f` at `720p`, `42.4s/f` at `1080p`, and `171.9s/f` at `4K` (where `4K @ 60 fps` would require ~7+ days on 4 CPU cores).
  - Real-scene parity tests showed `CYCLES` (`960×540`, `6 spp`, OIDN) ran at **10.5–10.9 s/f** while preserving Rayleigh atmospheric limb halos, wet-asphalt reflections, and clean spray transparency; `BLENDER_EEVEE_NEXT` (software llvmpipe) was **slower** on orbital shots (`17.8 s/f`) and lost the atmospheric halo.
  - `960×540 @ 12 FPS` (`720` native frames) is the highest genuinely sustainable native Cycles quality level on this hardware (~2.1–2.4 h total render).

## Assets & Attribution

- **Earth Base Textures (`assets/textures/`):** `4096×2048` equirectangular maps generated reproducibly by `assets/textures/generate_earth_textures.py` (NASA / Solar System Scope CC-BY-4.0 base maps + procedural PBR bump/roughness/city-light/altered-Earth/hyper-cyclone layers; full provenance in `assets/textures/README.md`).
- **Original Soundtrack (`assets/audio/soundtrack.wav`):** 100% original procedural synthesis in Python (`src/audio/README.md` for full cue sheet and DSP notes).

