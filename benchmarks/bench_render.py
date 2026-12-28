#!/usr/bin/env python3
"""Benchmark Blender Cycles CPU (+OIDN) vs EEVEE/Workbench on a lit Earth test scene.

Run via:
    blender --background --python benchmarks/bench_render.py -- [options]
or with Xvfb for EEVEE:
    xvfb-run -a blender --background --python benchmarks/bench_render.py -- [options]
"""

import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone

import bpy


RESOLUTIONS = [
    (640, 360),
    (1280, 720),
    (1920, 1080),
    (3840, 2160),
]


def get_blender_info():
    info = {
        "version_string": bpy.app.version_string,
        "version": list(bpy.app.version),
        "build_platform": bpy.app.build_platform.decode("utf-8", errors="ignore")
        if isinstance(bpy.app.build_platform, bytes)
        else str(bpy.app.build_platform),
        "python_version": sys.version.split()[0],
    }
    try:
        import numpy

        info["numpy_version"] = numpy.__version__
    except Exception as exc:
        info["numpy_error"] = str(exc)

    # Check OIDN availability in Blender Cycles (dynamic RNA enums populate lazily, so test setting directly)
    try:
        scene = bpy.context.scene
        scene.render.engine = "CYCLES"
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        info["oidn_available"] = (scene.cycles.denoiser == "OPENIMAGEDENOISE")
        info["cycles_denoiser_tested"] = scene.cycles.denoiser
    except Exception as exc:
        info["oidn_available"] = False
        info["oidn_error"] = str(exc)

    # Check AgX availability
    available_vt = []
    for vt in ("AgX", "Filmic", "Standard"):
        try:
            bpy.context.scene.view_settings.view_transform = vt
            available_vt.append(vt)
        except Exception:
            pass
    info["view_transforms"] = available_vt
    info["agx_available"] = "AgX" in available_vt

    # Check render engine identifiers
    available_engines = []
    for eng in ("CYCLES", "BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "BLENDER_WORKBENCH"):
        try:
            bpy.context.scene.render.engine = eng
            available_engines.append(eng)
        except Exception:
            pass
    info["render_engines"] = available_engines
    return info


def get_hardware_info():
    hw = {
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    try:
        out = subprocess.check_output(["lscpu"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if "Model name:" in line:
                hw["cpu_model"] = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    hw["ram_gb"] = round(kb / (1024 * 1024), 2)
                elif line.startswith("SwapTotal:"):
                    kb = int(line.split()[1])
                    hw["swap_gb"] = round(kb / (1024 * 1024), 2)
    except Exception:
        pass
    return hw


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def set_bsdf_input(bsdf, names, value):
    for name in names:
        sock = bsdf.inputs.get(name)
        if sock is not None:
            sock.default_value = value
            return True
    return False


def load_image_safe(path, colorspace="sRGB"):
    if not os.path.exists(path):
        return None
    img = bpy.data.images.load(path, check_existing=True)
    try:
        img.colorspace_settings.name = colorspace
    except Exception:
        pass
    return img


def build_test_scene(textures_dir):
    clear_scene()
    scene = bpy.context.scene

    # World: dark space
    world = bpy.data.worlds.new("BenchWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.002, 0.003, 0.006, 1.0)
        bg.inputs["Strength"].default_value = 1.0

    # Earth sphere (surface + ocean roughness)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=2.0, location=(0, 0, 0))
    earth = bpy.context.active_object
    earth.name = "Earth_Surface"
    bpy.ops.object.shade_smooth()

    mat_earth = bpy.data.materials.new("Mat_Earth")
    mat_earth.use_nodes = True
    nt = mat_earth.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    albedo_img = load_image_safe(os.path.join(textures_dir, "earth_albedo.png"), "sRGB")
    rough_img = load_image_safe(os.path.join(textures_dir, "earth_roughness.png"), "Non-Color")
    bump_img = load_image_safe(os.path.join(textures_dir, "earth_bump.png"), "Non-Color")
    lights_img = load_image_safe(os.path.join(textures_dir, "earth_lights.png"), "sRGB")
    clouds_img = load_image_safe(os.path.join(textures_dir, "earth_clouds.png"), "Non-Color")

    if albedo_img:
        tex_a = nt.nodes.new("ShaderNodeTexImage")
        tex_a.image = albedo_img
        nt.links.new(tex_coord.outputs["UV"], tex_a.inputs["Vector"])
        nt.links.new(tex_a.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (0.08, 0.22, 0.45, 1.0)

    if rough_img:
        tex_r = nt.nodes.new("ShaderNodeTexImage")
        tex_r.image = rough_img
        nt.links.new(tex_coord.outputs["UV"], tex_r.inputs["Vector"])
        nt.links.new(tex_r.outputs["Color"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = 0.28

    if bump_img:
        tex_b = nt.nodes.new("ShaderNodeTexImage")
        tex_b.image = bump_img
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.2
        bump.inputs["Distance"].default_value = 0.02
        nt.links.new(tex_coord.outputs["UV"], tex_b.inputs["Vector"])
        nt.links.new(tex_b.outputs["Color"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    if lights_img:
        tex_l = nt.nodes.new("ShaderNodeTexImage")
        tex_l.image = lights_img
        nt.links.new(tex_coord.outputs["UV"], tex_l.inputs["Vector"])
        em_sock = bsdf.inputs.get("Emission Color") or bsdf.inputs.get("Emission")
        if em_sock:
            nt.links.new(tex_l.outputs["Color"], em_sock)
        set_bsdf_input(bsdf, ["Emission Strength"], 0.6)

    set_bsdf_input(bsdf, ["Specular IOR Level", "Specular"], 0.55)
    earth.data.materials.append(mat_earth)

    # Cloud shell
    bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=2.035, location=(0, 0, 0))
    clouds = bpy.context.active_object
    clouds.name = "Earth_Clouds"
    bpy.ops.object.shade_smooth()

    mat_clouds = bpy.data.materials.new("Mat_Clouds")
    mat_clouds.use_nodes = True
    nt = mat_clouds.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.94, 0.96, 1.0, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.85
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if clouds_img:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        tex_c = nt.nodes.new("ShaderNodeTexImage")
        tex_c.image = clouds_img
        nt.links.new(tc.outputs["UV"], tex_c.inputs["Vector"])
        nt.links.new(tex_c.outputs["Color"], bsdf.inputs["Alpha"])
    else:
        bsdf.inputs["Alpha"].default_value = 0.3
    clouds.data.materials.append(mat_clouds)

    # Subtle atmosphere rim shell (Fresnel additive/transparent)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=2.09, location=(0, 0, 0))
    atmo = bpy.context.active_object
    atmo.name = "Earth_Atmosphere"
    bpy.ops.object.shade_smooth()
    mat_atmo = bpy.data.materials.new("Mat_Atmosphere")
    mat_atmo.use_nodes = True
    nt = mat_atmo.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.25
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.22, 0.52, 1.0, 1.0)
    em.inputs["Strength"].default_value = 1.6
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    ramp.color_ramp.elements[1].position = 0.85
    ramp.color_ramp.elements[1].color = (0.75, 0.75, 0.75, 1.0)
    nt.links.new(lw.outputs["Facing"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(em.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    atmo.data.materials.append(mat_atmo)

    # Reflective water strip foreground-proxy? Keep it clean orbital + ocean specularity on Earth sphere.

    # Sun light
    bpy.ops.object.light_add(type="SUN", location=(6.0, -4.0, 3.0))
    sun = bpy.context.active_object
    sun.name = "Key_Sun"
    sun.data.energy = 4.5
    sun.data.angle = math.radians(0.53)
    sun.rotation_euler = (math.radians(65), math.radians(10), math.radians(48))

    # Camera framing the terminator + limb
    cam_data = bpy.data.cameras.new("BenchCam")
    cam_data.lens = 50.0
    cam_obj = bpy.data.objects.new("BenchCam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, -6.2, 1.2)
    direction = cam_obj.location * -1.0
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj

    # Output settings
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.resolution_percentage = 100
    scene.render.use_persistent_data = True
    try:
        scene.view_settings.view_transform = "AgX"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.render.threads_mode = "AUTO"
    return scene


def run_single(scene, engine, width, height, samples=None, use_oidn=False, out_path="/tmp/bench.png"):
    scene.render.engine = engine
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.filepath = out_path

    if engine == "CYCLES":
        scene.cycles.device = "CPU"
        scene.cycles.samples = samples or 16
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.03
        scene.cycles.max_bounces = 6
        scene.cycles.diffuse_bounces = 3
        scene.cycles.glossy_bounces = 3
        scene.cycles.transmission_bounces = 4
        scene.cycles.transparent_max_bounces = 6
        scene.cycles.volume_bounces = 0
        scene.cycles.use_denoising = bool(use_oidn)
        if use_oidn:
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
            try:
                scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
            except Exception:
                pass
    elif engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            scene.eevee.taa_render_samples = samples or 16
        except Exception:
            pass
    elif engine == "BLENDER_WORKBENCH":
        pass

    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    dt = time.perf_counter() - t0
    size_bytes = os.path.getsize(out_path) if os.path.exists(out_path) else 0
    return round(dt, 3), size_bytes


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    textures_dir = os.path.join(repo_root, "assets", "textures")
    out_json = os.path.join(repo_root, "benchmarks", "benchmark_report.json")
    tmp_dir = "/tmp/blender_bench_out"
    os.makedirs(tmp_dir, exist_ok=True)

    argv = sys.argv
    extra = argv[argv.index("--") + 1 :] if "--" in argv else []
    only_mode = None
    if "--mode" in extra:
        only_mode = extra[extra.index("--mode") + 1]

    blender_info = get_blender_info()
    hw_info = get_hardware_info()
    scene = build_test_scene(textures_dir)
    oidn_ok = blender_info.get("oidn_available", False)

    eevee_engine = None
    for cand in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        if cand in blender_info.get("render_engines", []):
            eevee_engine = cand
            break

    # Load existing results if running separate passes (e.g. Cycles headless vs EEVEE under Xvfb)
    if os.path.exists(out_json) and only_mode:
        with open(out_json, "r", encoding="utf-8") as f:
            report = json.load(f)
    else:
        report = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "hardware": hw_info,
            "blender": blender_info,
            "textures_present": sorted(
                f for f in os.listdir(textures_dir) if f.endswith(".png")
            )
            if os.path.isdir(textures_dir)
            else [],
            "results": [],
        }

    configs = []
    if only_mode in (None, "cycles"):
        configs.extend(
            [
                ("CYCLES", 8, oidn_ok, "cycles_8spp_oidn" if oidn_ok else "cycles_8spp"),
                ("CYCLES", 16, oidn_ok, "cycles_16spp_oidn" if oidn_ok else "cycles_16spp"),
            ]
        )
    if only_mode in (None, "cycles32"):
        configs.append(("CYCLES", 32, oidn_ok, "cycles_32spp_oidn" if oidn_ok else "cycles_32spp"))
    if only_mode in (None, "eevee") and eevee_engine:
        configs.append((eevee_engine, 16, False, "eevee_16spp"))
    if only_mode in (None, "workbench"):
        configs.append(("BLENDER_WORKBENCH", None, False, "workbench"))

    # Quick warmup render so image textures are decoded and cached before timing
    run_single(scene, "CYCLES", 320, 180, samples=4, use_oidn=False, out_path=os.path.join(tmp_dir, "warmup.png"))

    for engine, samples, use_oidn, label in configs:
        for w, h in RESOLUTIONS:
            out_png = os.path.join(tmp_dir, f"{label}_{w}x{h}.png")
            load1 = round(os.getloadavg()[0], 2)
            entry = {
                "profile": label,
                "engine": engine,
                "samples": samples,
                "oidn": use_oidn,
                "width": w,
                "height": h,
                "load_avg_1m_start": load1,
            }
            print(f"[BENCH] Running {label} @ {w}x{h} ...", flush=True)
            try:
                sec, fsize = run_single(scene, engine, w, h, samples=samples, use_oidn=use_oidn, out_path=out_png)
                entry["seconds_per_frame"] = sec
                entry["png_bytes"] = fsize
                entry["status"] = "ok"
                # Estimate total render time for 60s at 24fps (1440 frames) and 12fps (720 frames)
                entry["est_60s_12fps_min"] = round((sec * 720) / 60.0, 1)
                entry["est_60s_24fps_min"] = round((sec * 1440) / 60.0, 1)
                print(
                    f"[BENCH]   {label} @ {w}x{h}: {sec:.3f}s/frame | 60s@24fps={entry['est_60s_24fps_min']}m | 60s@12fps={entry['est_60s_12fps_min']}m",
                    flush=True,
                )
            except Exception as exc:
                entry["status"] = "error"
                entry["error"] = str(exc)
                print(f"[BENCH]   {label} @ {w}x{h}: ERROR {exc}", flush=True)
            report["results"].append(entry)

            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)

    # Clean temp images
    for fname in os.listdir(tmp_dir):
        try:
            os.remove(os.path.join(tmp_dir, fname))
        except OSError:
            pass
    try:
        os.rmdir(tmp_dir)
    except OSError:
        pass

    print(f"[BENCH] Wrote report to {out_json}", flush=True)


if __name__ == "__main__":
    main()
