#!/usr/bin/env python3
"""Generate 4096x2048 equirectangular Earth texture maps for 'Earth: The Final Rotation'.

Uses high-resolution CC-BY 4.0 / public-domain NASA-derived base maps when available
(downloaded to --src-dir if missing) and processes them into calibrated PBR maps:
  1. earth_albedo.png         (RGB 8-bit)
  2. earth_bump.png           (16-bit grayscale, flat oceans, crisp mountain ridges)
  3. earth_roughness.png      (8-bit grayscale, low-roughness oceans, matte land)
  4. earth_lights.png         (RGB 8-bit, zero-floor amber/white urban clusters, land-masked)
  5. earth_clouds.png         (8-bit grayscale cloud density, seamless)
  6. earth_altered_albedo.png (RGB 8-bit, cataclysm-altered Earth w/ sediment plumes & flooding)
  7. earth_altered_clouds.png (8-bit grayscale hyper-cyclones & sheared storm bands)

Usage:
    /opt/pyenv/shims/python3 assets/textures/generate_earth_textures.py [--src-dir /tmp/earth_src] [--cleanup]
"""

import argparse
import math
import os
import shutil
import sys
import urllib.request

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

TARGET_W = 4096
TARGET_H = 2048

SOURCES = {
    "8k_earth_daymap.jpg": "https://www.solarsystemscope.com/textures/download/8k_earth_daymap.jpg",
    "8k_earth_nightmap.jpg": "https://www.solarsystemscope.com/textures/download/8k_earth_nightmap.jpg",
    "8k_earth_clouds.jpg": "https://www.solarsystemscope.com/textures/download/8k_earth_clouds.jpg",
    "elev_bump_4k.jpg": "https://raw.githubusercontent.com/turban/webgl-earth/master/images/elev_bump_4k.jpg",
    "water_4k.png": "https://raw.githubusercontent.com/turban/webgl-earth/master/images/water_4k.png",
}


def ensure_sources(src_dir):
    os.makedirs(src_dir, exist_ok=True)
    for fname, url in SOURCES.items():
        path = os.path.join(src_dir, fname)
        if os.path.exists(path) and os.path.getsize(path) > 50_000:
            continue
        print(f"[TEX] Downloading {fname} ...", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=45) as resp, open(path, "wb") as out:
            shutil.copyfileobj(resp, out)


def load_resized_rgb(path, w=TARGET_W, h=TARGET_H):
    im = Image.open(path).convert("RGB")
    if im.size != (w, h):
        im = im.resize((w, h), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def load_resized_gray(path, w=TARGET_W, h=TARGET_H):
    im = Image.open(path).convert("L")
    if im.size != (w, h):
        im = im.resize((w, h), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def make_spherical_fbm(h, w, octaves=5, seed=42, base_freq=4.0):
    """Mathematically seamless (in longitude) multi-octave noise using wrapped cubic interpolation."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), dtype=np.float32)
    amp = 0.5
    norm = 0.0
    yy = np.linspace(0.0, 1.0, h, endpoint=False, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, endpoint=False, dtype=np.float32)[None, :]
    for i in range(octaves):
        freq = int(base_freq * (2**i))
        gh = max(4, freq)
        gw = max(8, freq * 2)
        grid = rng.standard_normal((gh, gw)).astype(np.float32)
        # Pad longitude periodically and latitude by edge reflection for clean cubic interpolation
        pad = 3
        g_pad_x = np.concatenate([grid[:, -pad:], grid, grid[:, :pad]], axis=1)
        g_pad = np.pad(g_pad_x, ((pad, pad), (0, 0)), mode="edge")
        cy = np.broadcast_to(yy * gh + pad, (h, w))
        cx = np.broadcast_to(xx * gw + pad, (h, w))
        layer = map_coordinates(g_pad, [cy, cx], order=3, mode="nearest").astype(np.float32)
        acc += amp * layer
        norm += amp
        amp *= 0.52
    acc /= max(norm, 1e-6)
    acc = (acc - acc.mean()) / (acc.std() + 1e-6)
    return np.clip(0.5 + 0.22 * acc, 0.0, 1.0)


def coastal_distance_wrapped(ocean_mask):
    """Distance in pixels from nearest land pixel into the ocean, seamlessly wrapping longitude."""
    # Pad horizontally by 256px (more than max plume reach) so plumes wrap across +/-180 deg
    pad = 256
    padded = np.concatenate([ocean_mask[:, -pad:], ocean_mask, ocean_mask[:, :pad]], axis=1)
    # distance_transform_edt measures distance to nearest zero pixel (land)
    dist = distance_transform_edt(padded)
    return dist[:, pad:-pad].astype(np.float32)


def save_rgb(path, arr):
    out = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(out, mode="RGB").save(path, compress_level=6)
    print(f"[TEX] Saved {path} ({out.shape[1]}x{out.shape[0]} RGB)", flush=True)


def save_gray8(path, arr):
    out = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(out, mode="L").save(path, compress_level=6)
    print(f"[TEX] Saved {path} ({out.shape[1]}x{out.shape[0]} L)", flush=True)


def save_gray16(path, arr):
    out = np.clip(arr * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
    Image.fromarray(out).save(path, compress_level=6)
    print(f"[TEX] Saved {path} ({out.shape[1]}x{out.shape[0]} I;16)", flush=True)


def apply_hyper_cyclones(cloud_base, turb, h, w):
    """Warp cloud map with 5 massive logarithmic spiral hyper-cyclones & zonal shear."""
    # Zonal latitude-dependent shear mimicking violent atmospheric angular momentum redistribution
    lats = np.linspace(0.5 * math.pi, -0.5 * math.pi, h, dtype=np.float32)[:, None]
    lons = np.linspace(-math.pi, math.pi, w, endpoint=False, dtype=np.float32)[None, :]

    # Equirectangular pixel coordinates
    y_idx = np.broadcast_to(np.arange(h, dtype=np.float32)[:, None], (h, w)).copy()
    x_idx = np.broadcast_to(np.arange(w, dtype=np.float32)[None, :], (h, w)).copy()

    # Equatorial super-rotation shear stream
    shear_deg = 26.0 * np.cos(lats) ** 2 + 12.0 * np.sin(3.0 * lats) + 8.0 * (turb - 0.5)
    x_idx = (x_idx + (shear_deg / 360.0) * w) % w

    # 5 cataclysmic storm vortices: (lat_deg, lon_deg, radius_deg, twist, handedness, eye_strength)
    cyclones = [
        (24.0, -58.0, 26.0, 5.2, 1.0, 1.0),     # Massive Atlantic hyper-cane off Americas/Caribbean
        (19.0, 138.0, 28.0, 5.6, 1.0, 1.0),     # Western Pacific super-typhoon
        (-22.0, 74.0, 25.0, 5.0, -1.0, 0.95),   # Indian Ocean colossal cyclone
        (42.0, -148.0, 24.0, 4.4, 1.0, 0.9),    # North Pacific extratropical megastorm
        (-38.0, -28.0, 27.0, 4.6, -1.0, 0.9),   # South Atlantic vortex
    ]

    vortex_density = np.zeros((h, w), dtype=np.float32)

    for lat0_deg, lon0_deg, rad_deg, twist, hand, strength in cyclones:
        lat0 = math.radians(lat0_deg)
        lon0 = math.radians(lon0_deg)
        rad = math.radians(rad_deg)

        # Shortest wrapped longitude delta scaled by cos(lat0) for near-circular spherical shape
        dlon = np.arctan2(np.sin(lons - lon0), np.cos(lons - lon0))
        dx = np.broadcast_to(dlon * max(0.35, math.cos(lat0)), (h, w))
        dy = np.broadcast_to(lats - lat0, (h, w))
        r = np.sqrt(dx * dx + dy * dy) + 1e-6

        mask = r < rad * 1.45
        if not np.any(mask):
            continue

        rn = r[mask] / rad
        # Smooth cubic fade reaching exactly 0 at rn=1.45 so no boundary seam is ever visible
        edge_taper = 1.0 - smoothstep(0.60, 1.44, rn)
        falloff = np.exp(-2.6 * rn * rn) * edge_taper
        angle = hand * twist * falloff

        ca = np.cos(angle)
        sa = np.sin(angle)
        # Apply spiral swirl offset into sampling coordinates
        rx = dx[mask]
        ry = dy[mask]
        new_dx = rx * ca - ry * sa
        new_dy = rx * sa + ry * ca

        cos_scale = max(0.35, math.cos(lat0))
        shift_x = ((new_dx - rx) / cos_scale) / (2.0 * math.pi) * w
        shift_y = -(new_dy - ry) / math.pi * h
        x_idx[mask] = (x_idx[mask] + shift_x) % w
        y_idx[mask] = np.clip(y_idx[mask] + shift_y, 0.0, h - 1.0)

        # Ragged satellite-style feeder arms driven by turbulence rather than smooth sine rings
        t_val = turb[mask]
        rn_w = np.maximum(0.01, rn + 0.14 * (t_val - 0.5))
        theta = np.arctan2(ry, rx) + 0.45 * (t_val - 0.5)
        spiral_phase = 2.0 * theta - hand * 9.5 * np.log(rn_w + 0.09) + 4.8 * (t_val - 0.5)
        arms = smoothstep(0.15, 0.85, 0.5 + 0.5 * np.sin(spiral_phase))
        arms2 = smoothstep(0.25, 0.90, 0.5 + 0.5 * np.sin(3.0 * theta - hand * 14.0 * np.log(rn_w + 0.10) + 3.2 * t_val))
        env = smoothstep(0.055, 0.14, rn_w) * (1.0 - smoothstep(0.45, 1.32, rn_w))
        eyewall = np.exp(-((rn_w - 0.125) / 0.068) ** 2) * (0.65 + 0.55 * t_val)
        ragged = smoothstep(0.22, 0.78, t_val)
        spiral_cloud = strength * (env * (0.20 + 0.48 * arms * ragged + 0.30 * arms2 * t_val) + 0.62 * eyewall) * edge_taper
        vortex_density[mask] = np.maximum(vortex_density[mask], np.clip(spiral_cloud, 0.0, 0.95))

        # Subtle eye softening
        eye_hole = np.exp(-((rn_w) / 0.052) ** 2) * strength
        vortex_density[mask] *= (1.0 - 0.88 * eye_hole)

    # Sample warped original clouds (periodic horizontally)
    warped = map_coordinates(cloud_base, [y_idx, x_idx], order=1, mode="wrap")

    # Combine with turbulent global storm overcast & ash shear streaks
    streak_fbm = make_spherical_fbm(h, w, octaves=4, seed=137, base_freq=8.0)
    streak_band = gaussian_filter(streak_fbm, sigma=(1.6, 26.0), mode=("nearest", "wrap"))
    detail_fbm = make_spherical_fbm(h, w, octaves=4, seed=555, base_freq=20.0)
    # Use detail noise to break up synthetic vortex arms into crisp wispy cloud puffs
    vortex_wispy = vortex_density * (0.58 + 0.72 * detail_fbm)
    combined = np.clip(
        warped * 1.15
        + vortex_wispy * 0.85
        + 0.24 * smoothstep(0.42, 0.74, streak_band) * (0.5 + 0.8 * detail_fbm),
        0.0,
        1.0,
    )
    # Carve clear dramatic storm eyes
    eye_carve = np.zeros((h, w), dtype=np.float32)
    for lat0_deg, lon0_deg, rad_deg, _, _, strength in cyclones:
        lat0 = math.radians(lat0_deg)
        lon0 = math.radians(lon0_deg)
        rad = math.radians(rad_deg)
        dlon = np.arctan2(np.sin(lons - lon0), np.cos(lons - lon0))
        dx = np.broadcast_to(dlon * max(0.35, math.cos(lat0)), (h, w))
        dy = np.broadcast_to(lats - lat0, (h, w))
        rn = np.sqrt(dx * dx + dy * dy) / rad
        eye_carve = np.maximum(eye_carve, np.exp(-((rn) / 0.056) ** 2) * strength)

    combined *= (1.0 - 0.84 * eye_carve)
    combined = smoothstep(0.08, 0.92, combined) * 0.95
    return np.clip(combined, 0.0, 1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-dir", default="/tmp/earth_src")
    parser.add_argument("--out-dir", default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--cleanup", action="store_true", help="Remove --src-dir after generating textures")
    args = parser.parse_args()

    ensure_sources(args.src_dir)
    os.makedirs(args.out_dir, exist_ok=True)

    print("[TEX] Loading & supersampling base maps to 4096x2048 ...", flush=True)
    day = load_resized_rgb(os.path.join(args.src_dir, "8k_earth_daymap.jpg"))
    night = load_resized_rgb(os.path.join(args.src_dir, "8k_earth_nightmap.jpg"))
    clouds_raw = load_resized_gray(os.path.join(args.src_dir, "8k_earth_clouds.jpg"))
    elev_raw = load_resized_gray(os.path.join(args.src_dir, "elev_bump_4k.jpg"))
    water_raw = load_resized_gray(os.path.join(args.src_dir, "water_4k.png"))

    ocean_mask = (water_raw > 0.5).astype(np.float32)
    land_mask = 1.0 - ocean_mask
    soft_ocean = gaussian_filter(ocean_mask, sigma=(1.2, 1.2), mode=("nearest", "wrap"))
    soft_land = 1.0 - soft_ocean

    # Precompute spherical fBM turbulence fields (seamless across longitude)
    print("[TEX] Synthesizing seamless spherical turbulence fields ...", flush=True)
    turb_macro = make_spherical_fbm(TARGET_H, TARGET_W, octaves=5, seed=2026, base_freq=4.0)
    turb_detail = make_spherical_fbm(TARGET_H, TARGET_W, octaves=4, seed=9001, base_freq=16.0)

    # ------------------------------------------------------------------
    # 1. earth_albedo.png — rich photorealistic Blue Marble color grading
    # ------------------------------------------------------------------
    albedo = day.copy()
    # Slight linear-ish contrast & deeper ocean sapphire tones without crushing shelf turquoise
    lum = 0.2126 * albedo[..., 0] + 0.7152 * albedo[..., 1] + 0.0722 * albedo[..., 2]
    # Deepen open ocean slightly for cinematic orbital contrast
    deep_ocean_tint = np.array([0.82, 0.90, 1.04], dtype=np.float32)
    ocean_graded = np.clip((albedo ** 1.08) * deep_ocean_tint, 0.0, 1.0)
    # Gently enrich land greens/deserts and keep polar snow clean
    is_ice = smoothstep(0.66, 0.86, lum) * (1.0 - smoothstep(0.08, 0.25, np.abs(albedo[..., 0] - albedo[..., 2])))
    land_graded = np.clip(albedo ** 1.04, 0.0, 1.0)
    sat_boost = 1.08 * (1.0 - is_ice) + 1.0 * is_ice
    land_lum = (0.2126 * land_graded[..., 0] + 0.7152 * land_graded[..., 1] + 0.0722 * land_graded[..., 2])[..., None]
    land_graded = np.clip(land_lum + (land_graded - land_lum) * sat_boost[..., None], 0.0, 1.0)
    albedo = ocean_graded * soft_ocean[..., None] + land_graded * soft_land[..., None]
    save_rgb(os.path.join(args.out_dir, "earth_albedo.png"), albedo)

    # ------------------------------------------------------------------
    # 2. earth_bump.png — 16-bit grayscale topographic elevation (flat ocean)
    # ------------------------------------------------------------------
    # In elev_bump_4k.jpg ocean floor sits around ~0.086, mountains up to ~0.82+
    elev_land = np.clip((elev_raw - 0.082) / 0.76, 0.0, 1.0)
    # Add subtle micro-ridge relief on mountains only
    micro = (turb_detail - 0.5) * 0.06 * smoothstep(0.08, 0.45, elev_land)
    bump = np.clip((elev_land + micro) * soft_land, 0.0, 1.0)
    # Subtle coastal shelf lip for crisp raking terminator relief
    bump = np.clip(bump + 0.015 * soft_land, 0.0, 1.0)
    save_gray16(os.path.join(args.out_dir, "earth_bump.png"), bump)

    # ------------------------------------------------------------------
    # 3. earth_roughness.png — crisp glossy ocean sun glint, matte land
    # ------------------------------------------------------------------
    # Compute coastal shelf distance (px) for very subtle nearshore roughness variation
    print("[TEX] Computing coastal distance transform (longitude-wrapped) ...", flush=True)
    coast_dist = coastal_distance_wrapped(ocean_mask)
    shore_band = np.exp(-coast_dist / 14.0) * soft_ocean

    ocean_rough = 0.16 + 0.045 * (turb_detail - 0.5) + 0.07 * shore_band
    # Arid/bright desert pixels slightly rougher than dense green forests; ice moderately reflective
    aridity = smoothstep(0.04, 0.20, albedo[..., 0] - albedo[..., 1] * 0.85)
    land_rough = 0.76 + 0.11 * aridity + 0.06 * (turb_detail - 0.5)
    land_rough = land_rough * (1.0 - is_ice) + (0.48 + 0.06 * turb_detail) * is_ice
    roughness = np.clip(ocean_rough * soft_ocean + land_rough * soft_land, 0.10, 0.96)
    save_gray8(os.path.join(args.out_dir, "earth_roughness.png"), roughness)

    # ------------------------------------------------------------------
    # 4. earth_lights.png — clean zero-floor city lights strictly on land
    # ------------------------------------------------------------------
    # Remove the ambient blue floor present in the raw Solar System Scope nightmap
    # True city lights are strongly warm (high R, G relative to ambient blue floor)
    ambient_r = 0.032
    ambient_g = 0.038
    ambient_b = 0.095
    ex_r = np.maximum(0.0, night[..., 0] - ambient_r)
    ex_g = np.maximum(0.0, night[..., 1] - ambient_g)
    ex_b = np.maximum(0.0, night[..., 2] - ambient_b)
    # Warmth score isolates yellow/amber/white lights over blue atmospheric tint
    intensity = np.clip(0.55 * ex_r + 0.35 * ex_g + 0.10 * ex_b, 0.0, 1.0)
    # Suppress tiny compression noise below floor
    intensity = smoothstep(0.045, 0.55, intensity)
    # Dilate land mask slightly (~3px) so coastal mega-cities (Tokyo, NYC, Mumbai, Dubai) keep piers/bridges
    land_city_mask = np.clip(gaussian_filter(land_mask, sigma=(1.8, 1.8), mode=("nearest", "wrap")) * 1.4, 0.0, 1.0)
    intensity *= land_city_mask

    # Crisp cores + subtle warm atmospheric glow halo around major urban clusters
    core = np.clip(intensity ** 0.85 * 1.45, 0.0, 1.0)
    halo = gaussian_filter(core, sigma=(2.6, 2.6), mode=("nearest", "wrap")) * 0.45
    halo *= land_city_mask

    # Warm golden-amber sodium vapor tint transitioning to crisp white-gold in ultra-bright cores
    amber = np.array([1.00, 0.68, 0.28], dtype=np.float32)
    core_white = np.array([1.00, 0.94, 0.80], dtype=np.float32)
    blend = smoothstep(0.50, 0.95, core)[..., None]
    lights = (
        halo[..., None] * np.array([1.00, 0.56, 0.20], dtype=np.float32)
        + core[..., None] * (amber * (1.0 - blend) + core_white * blend)
    )
    lights = np.clip(lights, 0.0, 1.0)
    # Guarantee clean digital zero on open oceans
    lights[coast_dist > 10.0] = 0.0
    save_rgb(os.path.join(args.out_dir, "earth_lights.png"), lights)

    # ------------------------------------------------------------------
    # 5. earth_clouds.png — clean wispy 8-bit grayscale cloud density
    # ------------------------------------------------------------------
    clouds = smoothstep(0.07, 0.86, clouds_raw)
    # Add subtle wispy modulation so edges aren't overly soft
    clouds = np.clip(clouds * (0.88 + 0.24 * turb_detail), 0.0, 1.0)
    clouds = np.where(clouds < 0.02, 0.0, clouds)
    save_gray8(os.path.join(args.out_dir, "earth_clouds.png"), clouds)

    # ------------------------------------------------------------------
    # 6. earth_altered_albedo.png — cataclysm-altered post-rotation Earth
    # ------------------------------------------------------------------
    print("[TEX] Generating post-cataclysm altered Earth albedo & hyper-cyclones ...", flush=True)
    # Deep darkened slate-abyssal oceans (subtle swirling current darkness)
    alt_ocean_base = albedo * np.array([0.42, 0.49, 0.52], dtype=np.float32)
    alt_ocean_base = alt_ocean_base * (0.76 + 0.34 * turb_macro[..., None])
    # Compute distance from CONTINENTAL coastlines (ignore tiny 1-3px mid-ocean islets so no yellow dots appear)
    major_land = (gaussian_filter(land_mask, sigma=(5.0, 5.0), mode=("nearest", "wrap")) > 0.28).astype(np.float32)
    major_ocean = 1.0 - major_land
    shelf_dist = coastal_distance_wrapped(major_ocean)
    plume_reach = 18.0 + 36.0 * turb_macro
    plume_mask = np.exp(-shelf_dist / (plume_reach + 1e-4)) * soft_ocean
    plume_wisps = smoothstep(0.28, 0.78, turb_detail * 0.62 + turb_macro * 0.38)
    sediment_amt = np.clip(plume_mask * (0.35 + 0.78 * plume_wisps), 0.0, 0.85)
    sediment_col = (
        np.array([0.24, 0.25, 0.20], dtype=np.float32) * (1.0 - plume_wisps[..., None])
        + np.array([0.48, 0.38, 0.23], dtype=np.float32) * plume_wisps[..., None]
    )
    alt_ocean = alt_ocean_base * (1.0 - sediment_amt[..., None]) + sediment_col * sediment_amt[..., None]

    # Flooded low-elevation coastal plains (elev_land < threshold modulated by turbulence)
    flood_thresh = 0.045 + 0.030 * turb_macro
    flood_mask = soft_land * (1.0 - smoothstep(flood_thresh * 0.55, flood_thresh * 1.25, elev_land))
    land_dist = coastal_distance_wrapped(land_mask)
    flood_mask *= np.exp(-land_dist / 85.0)
    flood_col = np.array([0.13, 0.16, 0.15], dtype=np.float32) * (0.8 + 0.4 * turb_detail[..., None])

    # Scorched/desaturated ochre-ash stained continents (100% seamless)
    land_desat = 0.30 * albedo[..., 0] + 0.59 * albedo[..., 1] + 0.11 * albedo[..., 2]
    ash_stain = smoothstep(0.24, 0.78, turb_macro) * 0.50 + 0.20
    alt_land_base = (
        albedo * 0.46 + land_desat[..., None] * 0.54
    ) * np.array([0.90, 0.76, 0.58], dtype=np.float32)
    dust_ochre = np.array([0.52, 0.36, 0.21], dtype=np.float32) * (0.72 + 0.42 * turb_detail[..., None])
    alt_land = alt_land_base * (1.0 - ash_stain[..., None] * 0.55) + dust_ochre * (ash_stain[..., None] * 0.55)
    # Darkened soot streaks across polar ice sheets
    ice_ash = is_ice * (0.30 + 0.45 * smoothstep(0.32, 0.74, turb_macro))
    alt_land = alt_land * (1.0 - ice_ash[..., None] * 0.50) + np.array([0.40, 0.36, 0.32], dtype=np.float32) * (ice_ash[..., None] * 0.50)
    # Blend coastal flooding onto altered land
    alt_land = alt_land * (1.0 - flood_mask[..., None] * 0.85) + flood_col * (flood_mask[..., None] * 0.85)

    alt_albedo = np.clip(alt_ocean * soft_ocean[..., None] + alt_land * soft_land[..., None], 0.0, 1.0)
    save_rgb(os.path.join(args.out_dir, "earth_altered_albedo.png"), alt_albedo)

    # ------------------------------------------------------------------
    # 7. earth_altered_clouds.png — hyper-cyclones & sheared dust storms
    # ------------------------------------------------------------------
    alt_clouds = apply_hyper_cyclones(clouds, turb_macro, TARGET_H, TARGET_W)
    save_gray8(os.path.join(args.out_dir, "earth_altered_clouds.png"), alt_clouds)

    if args.cleanup and os.path.isdir(args.src_dir):
        shutil.rmtree(args.src_dir, ignore_errors=True)
        print(f"[TEX] Cleaned up temporary sources in {args.src_dir}", flush=True)

    print("[TEX] All 7 Earth textures generated successfully.", flush=True)


if __name__ == "__main__":
    main()
