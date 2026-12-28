"""Scene 03 (20-35s): Colossal Tsunami Wall Slamming the Coastline.

Visual arc over 15s:
- Low-mid dramatic waterfront angle looking along the wet promenade, cars,
  swaying palms, and foreground pier toward the left-flank skyscrapers and
  the open ocean + suspension bridge.
- Analytical curling tsunami wave baked into native Blender Absolute Shape Keys
  (100% deterministic, random-frame-safe, .blend-safe, Cycles motion-blur safe):
  rises from 26m swell to a towering 56m curling wall with a backlit translucent
  sea-green crest, swallows the suspension bridge, rips apart the pier, slams
  the seawall with erupting spray plumes & flying concrete debris, and surges
  across the flooded boulevard between the towers.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Vector

_SCENE_DIR = str(Path(__file__).resolve().parent)
if _SCENE_DIR not in sys.path:
    sys.path.insert(0, _SCENE_DIR)

import _city_shared as cs  # noqa: E402


def _wave_crest_state(t: float) -> tuple[float, float, float, float, float]:
    """Return (y_crest, height, width, curl_amp, surge_z) at normalized time t in [0, 1]."""
    # Wave accelerates toward seawall strike (t=0.60) then spreads as turbulent inland flood bore.
    if t <= 0.60:
        u = t / 0.60
        y_crest = 295.0 - 255.0 * (u ** 1.06)  # 295m -> 40m (slams pier & seawall right ahead of lens)
    else:
        u = (t - 0.60) / 0.40
        y_crest = 40.0 - 92.0 * (u ** 0.85)    # 40m -> -52m (roars inland across boulevard)

    # Height profile: swells 24m -> 52m towering wall -> collapses explosively after impact.
    if t < 0.48:
        u = t / 0.48
        height = 22.0 + 30.0 * math.sin(u * math.pi * 0.5)
    elif t < 0.64:
        u = (t - 0.48) / 0.16
        height = 52.0 - 26.0 * (u * u)
    else:
        u = (t - 0.64) / 0.36
        height = 26.0 * (1.0 - 0.48 * (u ** 0.72))

    # Crest width tightens during pitching then broadens into rushing turbulent bore.
    if t < 0.58:
        width = 50.0 - 16.0 * (t / 0.58)
    else:
        width = 34.0 + 52.0 * ((t - 0.58) / 0.42)

    # Forward pitching overhang curl (clean dramatic arch without self-intersection).
    curl_amp = 0.0
    if 0.18 <= t <= 0.66:
        cu = (t - 0.18) / 0.48
        curl_amp = 14.5 * (math.sin(cu * math.pi) ** 1.2)

    # Trailing floodwater level behind the wall rises smoothly to ~11.5m (matches Scene 04 continuity!).
    if t < 0.52:
        surge_z = 2.0 + 5.0 * (t / 0.52)
    else:
        surge_z = 7.0 + 5.2 * math.sin(min(1.0, (t - 0.52) / 0.34) * math.pi * 0.5)

    return y_crest, height, width, curl_amp, surge_z


def _compute_wave_coords(
    base_x: np.ndarray,
    base_y: np.ndarray,
    t: float,
    time_sec: float,
) -> np.ndarray:
    """Compute displaced (x, y, z) vertices for curling tsunami + multi-octave Gerstner chop."""
    y_crest, height, width, curl_amp, surge_z = _wave_crest_state(t)

    # Signed distance relative to crest (+ = seaward behind wave, - = shoreward ahead of wave)
    dy = base_y - y_crest

    # Slight organic shoreline curvature along X so wave doesn't look ruler-straight.
    crest_bend = 14.0 * np.sin(base_x * 0.011 + 0.6) + 6.5 * np.sin(base_x * 0.027 - 0.4)
    dy_eff = dy + crest_bend

    # Main asymmetric wall profile: steep concave front face (-dy), thicker surging back (+dy).
    sigma_front = max(14.0, width * 0.62)
    sigma_back = max(28.0, width * 2.15)
    gauss_front = np.exp(-0.5 * (np.minimum(dy_eff, 0.0) / sigma_front) ** 2)
    gauss_back = np.exp(-0.5 * (np.maximum(dy_eff, 0.0) / sigma_back) ** 2)
    wall_env = np.where(dy_eff < 0.0, gauss_front, gauss_back)

    # Height variation along crest (jagged dramatic peaks, not uniform bar).
    ridge_var = 1.0 + 0.14 * np.sin(base_x * 0.024 + time_sec * 0.4) + 0.08 * np.cos(base_x * 0.057 - time_sec * 0.65)
    z = wall_env * height * ridge_var

    # Elevated churning water behind the wall; slight pre-wave draw-down ahead of it.
    behind_mask = 1.0 / (1.0 + np.exp(-dy_eff / 18.0))
    z += behind_mask * surge_z
    drawdown = -2.2 * np.exp(-0.5 * ((dy_eff + 56.0) / 34.0) ** 2) * (1.0 - max(0.0, (t - 0.55) / 0.25))
    z += drawdown

    # Keep water surface ahead of the breaking bore below the dry boulevard until strike.
    z = np.where((base_y < 18.0) & (dy_eff < -sigma_front * 1.15), -3.5, z)

    # Forward pitching curling crest overhang (displaces Y toward -Y city and arches Z slightly over).
    lip_mask = np.exp(-0.5 * ((dy_eff - 2.0) / max(10.0, width * 0.34)) ** 2)
    # Crest folds forward strongly at the top of the wave face.
    curl_y = -curl_amp * lip_mask * (0.78 + 0.22 * np.sin(base_x * 0.035 + time_sec * 0.9))
    curl_z = -0.22 * curl_amp * np.exp(-0.5 * ((dy_eff + 10.0) / max(9.0, width * 0.26)) ** 2)

    # Multi-octave turbulent Gerstner chop across water surface.
    chop = (
        1.65 * np.sin(base_x * 0.075 + base_y * 0.095 + time_sec * 1.8)
        + 1.05 * np.cos(base_x * 0.145 - base_y * 0.130 + time_sec * 2.5)
        + 0.65 * np.sin(base_x * 0.270 + base_y * 0.240 - time_sec * 3.1)
    )
    chop_amp = 0.45 + 1.15 * np.clip(wall_env + 0.35 * behind_mask, 0.0, 1.3)

    x_out = base_x + 0.9 * np.sin(base_y * 0.06 + time_sec * 1.4)
    y_out = base_y + curl_y
    z_out = z + curl_z + chop * chop_amp

    # Clamp flat far ahead so boulevard asphalt stays visible until tsunami actually floods it.
    pre_dry = (base_y < 20.5) & (dy_eff < -sigma_front * 1.25)
    z_out = np.where(pre_dry, -4.0, z_out)

    coords = np.empty((base_x.size, 3), dtype=np.float32)
    coords[:, 0] = x_out
    coords[:, 1] = y_out
    coords[:, 2] = z_out
    return coords


def _build_tsunami_mesh(num_frames: int, fps: int, col: bpy.types.Collection) -> bpy.types.Object:
    """Build curling tsunami ocean mesh using native Blender Absolute Shape Keys."""
    nx, ny = 104, 86
    xs = np.linspace(-520.0, 340.0, nx, dtype=np.float32)
    # Denser sampling between y=-120 and y=340 where the hero wave curls & crashes!
    v = np.linspace(0.0, 1.0, ny, dtype=np.float32)
    ys = -125.0 + 780.0 * (0.58 * v + 0.42 * (v ** 1.65))
    gx, gy = np.meshgrid(xs, ys)
    base_x = gx.ravel()
    base_y = gy.ravel()

    bm = bmesh.new()
    verts = [[bm.verts.new((float(gx[j, i]), float(gy[j, i]), 0.0)) for i in range(nx)] for j in range(ny)]
    for j in range(ny - 1):
        for i in range(nx - 1):
            bm.faces.new((verts[j][i], verts[j][i + 1], verts[j + 1][i + 1], verts[j + 1][i]))
    mesh = bpy.data.meshes.new("Scene03_TsunamiMesh")
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True

    obj = bpy.data.objects.new("Scene03_Tsunami", mesh)
    cs.link_obj(obj, col)

    # Bake 28 smooth relative shape keys spanning t=0..1 (100% Blender 4.0-4.3 safe!).
    duration = max(1.0, num_frames / max(1, fps))
    n_keys = 28
    basis = obj.shape_key_add(name="Basis", from_mix=False)
    c0 = _compute_wave_coords(base_x, base_y, 0.0, 0.0)
    basis.data.foreach_set("co", c0.ravel())

    key_blocks = [basis]
    for k in range(1, n_keys):
        t = k / (n_keys - 1)
        sk = obj.shape_key_add(name=f"Wave_{k:02d}", from_mix=False)
        ck = _compute_wave_coords(base_x, base_y, t, t * duration)
        sk.data.foreach_set("co", ck.ravel())
        key_blocks.append(sk)

    sk_data = mesh.shape_keys
    sk_data.use_relative = True
    # Keyframe triangular linear weights across sequential frames so wave morphs smoothly.
    key_frames = [1 + round((k / (n_keys - 1)) * (num_frames - 1)) for k in range(n_keys)]
    for k in range(1, n_keys):
        kb = key_blocks[k]
        kb.value = 0.0
        if k > 1:
            kb.keyframe_insert("value", frame=key_frames[k - 1])
        else:
            kb.keyframe_insert("value", frame=1)
        kb.value = 1.0
        kb.keyframe_insert("value", frame=key_frames[k])
        if k < n_keys - 1:
            kb.value = 0.0
            kb.keyframe_insert("value", frame=key_frames[k + 1])
    cs.set_keyframe_interpolation(sk_data, "LINEAR")

    # Backlit sea-green translucent wave shader with height+slope whitewater foam lace!
    mat = bpy.data.materials.new("Scene03_TsunamiMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")

    geom = nodes.new("ShaderNodeNewGeometry")
    sep_p = nodes.new("ShaderNodeSeparateXYZ")
    links.new(geom.outputs["Position"], sep_p.inputs["Vector"])
    sep_n = nodes.new("ShaderNodeSeparateXYZ")
    links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])

    # Scrolling multi-scale foam & water surface ripple noise
    mp = nodes.new("ShaderNodeMapping")
    mp.name = "TsunamiFlow"
    links.new(geom.outputs["Position"], mp.inputs["Vector"])

    n_foam = nodes.new("ShaderNodeTexNoise")
    n_foam.inputs["Scale"].default_value = 0.14
    n_foam.inputs["Detail"].default_value = 8.0
    n_foam.inputs["Roughness"].default_value = 0.68
    links.new(mp.outputs["Vector"], n_foam.inputs["Vector"])

    n_fine = nodes.new("ShaderNodeTexNoise")
    n_fine.inputs["Scale"].default_value = 0.62
    n_fine.inputs["Detail"].default_value = 6.0
    links.new(mp.outputs["Vector"], n_fine.inputs["Vector"])

    # Steepness mask (1 on sheer vertical/overhanging wall face, 0 on flat water)
    steep = cs.make_map_range(nodes, links, sep_n.outputs["Z"], 0.10, 0.78, 1.0, 0.0, True)
    # Crest height mask (bright foam + translucent glow peaks high on the wave wall)
    high_mask = cs.make_map_range(nodes, links, sep_p.outputs["Z"], 18.0, 48.0, 0.0, 1.0, True)
    mid_mask = cs.make_map_range(nodes, links, sep_p.outputs["Z"], 10.0, 40.0, 0.0, 1.0, True)

    # Foam combines crest height, overhanging lip (normal Z < 0.25), and lacey noise streaks.
    raw_foam = cs.make_math(
        nodes,
        links,
        "ADD",
        cs.make_math(nodes, links, "MULTIPLY", high_mask, 0.72),
        cs.make_math(nodes, links, "MULTIPLY", steep, 0.42),
    )
    foam_mask = cs.make_map_range(
        nodes,
        links,
        cs.make_math(nodes, links, "MULTIPLY", raw_foam, cs.make_map_range(nodes, links, n_foam.outputs["Fac"], 0.25, 0.76, 0.15, 1.35)),
        0.34,
        0.74,
        0.0,
        1.0,
        True,
    )

    # Base water color: deep abyssal slate -> stormy North Atlantic slate-teal -> crisp whitewater foam
    body_col = cs.make_mix_rgba(
        nodes,
        links,
        mid_mask,
        (0.008, 0.020, 0.030, 1.0),
        (0.018, 0.088, 0.106, 1.0),
    )
    final_col = cs.make_mix_rgba(nodes, links, foam_mask, body_col, (0.86, 0.90, 0.92, 1.0))

    links.new(final_col, bsdf.inputs["Base Color"])
    links.new(cs.make_map_range(nodes, links, foam_mask, 0.0, 1.0, 0.05, 0.68), bsdf.inputs["Roughness"])
    cs.set_bsdf_input(bsdf, ("Specular IOR Level", "Specular"), 0.96)
    cs.set_bsdf_input(bsdf, ("Coat Weight", "Clearcoat"), 0.92)
    cs.set_bsdf_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.04)

    # Subtle backlit storm-break scatter through upper crest wall (stormy teal, NOT neon turquoise!).
    emit_col = cs.make_mix_rgba(nodes, links, foam_mask, (0.032, 0.145, 0.165, 1.0), (0.72, 0.78, 0.82, 1.0))
    ec_sock = cs.get_bsdf_socket(bsdf, ("Emission Color", "Emission"))
    es_sock = cs.get_bsdf_socket(bsdf, ("Emission Strength",))
    if ec_sock is not None:
        links.new(emit_col, ec_sock)
    if es_sock is not None:
        glow_str = cs.make_math(nodes, links, "MULTIPLY", mid_mask, 0.42)
        links.new(glow_str, es_sock)

    # Crisp rippled water bump
    bump_h = cs.make_math(nodes, links, "ADD", cs.make_math(nodes, links, "MULTIPLY", n_foam.outputs["Fac"], 0.6), cs.make_math(nodes, links, "MULTIPLY", n_fine.outputs["Fac"], 0.4))
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.75
    bump.inputs["Distance"].default_value = 0.95
    links.new(bump_h, bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    # Animate water texture flow rushing shoreward (-Y).
    mp.inputs["Location"].default_value = (0.0, 0.0, 0.0)
    mp.inputs["Location"].keyframe_insert("default_value", frame=1)
    mp.inputs["Location"].default_value = (14.0, 195.0, 6.0)
    mp.inputs["Location"].keyframe_insert("default_value", frame=num_frames)
    cs.set_keyframe_interpolation(nt, "LINEAR")

    cs.attach_depth_haze(nodes, links, bsdf.outputs["BSDF"], out, (0.14, 0.22, 0.26, 1.0), 115.0, 960.0, 0.82)
    mesh.materials.append(mat)
    return obj


def _build_spray_plumes_and_debris(num_frames: int, col: bpy.types.Collection, debris_mat: bpy.types.Material) -> None:
    """Erupting crisp foamy white crest spray + soft impact mist + flying concrete debris."""
    rng = random.Random(309)
    spray_mat = cs.make_soft_cloud_material(
        "Scene03_Spray", color_rgb=(0.86, 0.90, 0.92), opacity=0.58, noise_scale=3.8, emit_strength=0.68
    )
    mist_mat = cs.make_soft_cloud_material(
        "Scene03_ImpactMist", color_rgb=(0.76, 0.82, 0.86), opacity=0.48, noise_scale=3.2, emit_strength=0.55
    )

    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
    mesh_sp = bpy.data.meshes.new("Scene03_SprayPuff")
    bm.to_mesh(mesh_sp)
    bm.free()
    for p in mesh_sp.polygons:
        p.use_smooth = True

    # 1. Cresting whitewater spray line riding the moving tsunami lip (spaced cleanly, shadow-free!)
    for i in range(9):
        obj = bpy.data.objects.new(f"CrestSpray_{i:02d}", mesh_sp.copy())
        obj.data.materials.append(spray_mat)
        obj.visible_shadow = False
        sx = -155.0 + i * 26.0 + rng.uniform(-6.0, 6.0)
        base_sc = rng.uniform(12.0, 21.0)
        z_off = rng.uniform(-2.0, 7.0)
        step = max(2, num_frames // 20)
        for f in range(1, num_frames + 1, step):
            t = (f - 1) / max(1, num_frames - 1)
            yc, h, _, _, _ = _wave_crest_state(t)
            bend = 14.0 * math.sin(sx * 0.011 + 0.6)
            obj.location = (sx, yc - bend - 4.0, max(6.0, h * 0.88 + z_off))
            grow = 0.45 + 1.05 * math.sin(min(1.0, max(0.0, (t - 0.08) / 0.78)) * math.pi)
            obj.scale = (base_sc * grow * 1.35, base_sc * grow * 0.85, base_sc * grow * 0.75)
            obj.keyframe_insert("location", frame=f)
            obj.keyframe_insert("scale", frame=f)
        cs.link_obj(obj, col)

    # 2. Seawall impact mist explosion plumes (erupt cleanly at t=0.50..0.95)
    for i in range(6):
        obj = bpy.data.objects.new(f"ImpactPlume_{i:02d}", mesh_sp.copy())
        obj.data.materials.append(mist_mat)
        obj.visible_shadow = False
        ix = -90.0 + i * 24.0 + rng.uniform(-5.0, 5.0)
        iy = rng.uniform(-2.0, 28.0)
        f_start = max(1, min(num_frames - 4, round((0.48 + rng.uniform(0.0, 0.14)) * num_frames)))
        obj.location = (ix, iy, 6.0)
        obj.scale = (0.1, 0.1, 0.1)
        obj.keyframe_insert("location", frame=max(1, f_start - 1))
        obj.keyframe_insert("scale", frame=max(1, f_start - 1))

        obj.location = (ix - rng.uniform(4.0, 12.0), iy - rng.uniform(16.0, 42.0), rng.uniform(32.0, 62.0))
        obj.scale = (rng.uniform(22.0, 38.0), rng.uniform(18.0, 30.0), rng.uniform(24.0, 44.0))
        obj.keyframe_insert("location", frame=min(num_frames, f_start + int(num_frames * 0.34)))
        obj.keyframe_insert("scale", frame=min(num_frames, f_start + int(num_frames * 0.34)))
        cs.set_keyframe_interpolation(obj, "BEZIER")
        cs.link_obj(obj, col)

    # 3. Flying ballistic concrete/wood debris blasting off the pier & seawall!
    chunks = cs.make_debris_chunks("WaveDebris", 38, debris_mat, seed=312, scale_range=(0.40, 1.8), col=col)
    for ch in chunks:
        t0 = rng.uniform(0.45, 0.72)
        f0 = max(1, min(num_frames - 6, 1 + round(t0 * (num_frames - 1))))
        f_end = min(num_frames, f0 + rng.randint(max(8, num_frames // 5), max(16, num_frames // 2)))
        x0 = rng.uniform(-45.0, 28.0)
        y0 = rng.uniform(12.0, 82.0)
        z0 = rng.uniform(4.5, 16.0)
        if f0 > 1:
            ch.location = (x0, y0, -40.0)
            ch.keyframe_insert("location", frame=f0 - 1)
        ch.location = (x0, y0, z0)
        ch.rotation_euler = (0.0, 0.0, rng.uniform(0, math.tau))
        ch.keyframe_insert("location", frame=f0)
        ch.keyframe_insert("rotation_euler", frame=f0)

        x_mid = x0 + rng.uniform(-16.0, 22.0)
        y_mid = y0 - rng.uniform(25.0, 62.0)
        z_mid = z0 + rng.uniform(12.0, 34.0)
        fm = (f0 + f_end) // 2
        ch.location = (x_mid, y_mid, z_mid)
        ch.keyframe_insert("location", frame=fm)

        ch.location = (x_mid + rng.uniform(-14.0, 18.0), y_mid - rng.uniform(28.0, 58.0), rng.uniform(3.0, 18.0))
        ch.rotation_euler = (rng.uniform(5.0, 14.0), rng.uniform(4.0, 12.0), rng.uniform(5.0, 16.0))
        ch.keyframe_insert("location", frame=f_end)
        ch.keyframe_insert("rotation_euler", frame=f_end)


def _build_storm_backdrop_and_lights(scene: bpy.types.Scene, num_frames: int, col_fx: bpy.types.Collection, col_lights: bpy.types.Collection) -> None:
    """Stormy rolling overcast sky with dramatic backlit pale horizon slit behind wave crest + lightning strobes."""
    world = scene.world
    wn = world.node_tree.nodes
    wl = world.node_tree.links
    wn.clear()

    out = wn.new("ShaderNodeOutputWorld")
    bg = wn.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.95
    tc = wn.new("ShaderNodeTexCoord")
    sep = wn.new("ShaderNodeSeparateXYZ")
    wl.new(tc.outputs["Generated"], sep.inputs["Vector"])

    # Dramatic pale sea-mist break right behind the wave crest horizon so sea-green lip pops!
    z_fac = cs.make_map_range(wn, wl, sep.outputs["Z"], -0.02, 0.36, 0.0, 1.0, True)
    sky_grad = cs.make_mix_rgba(wn, wl, z_fac, (0.48, 0.62, 0.68, 1.0), (0.045, 0.075, 0.105, 1.0))

    # Procedural rolling storm clouds across upper sky (zero floating saucer discs!)
    mp_sky = wn.new("ShaderNodeMapping")
    mp_sky.inputs["Scale"].default_value = (2.6, 2.6, 11.0)
    wl.new(tc.outputs["Generated"], mp_sky.inputs["Vector"])
    sn = wn.new("ShaderNodeTexNoise")
    sn.inputs["Scale"].default_value = 3.4
    sn.inputs["Detail"].default_value = 8.0
    sn.inputs["Roughness"].default_value = 0.65
    sn.inputs["Distortion"].default_value = 0.45
    wl.new(mp_sky.outputs["Vector"], sn.inputs["Vector"])
    elev = cs.make_map_range(wn, wl, sep.outputs["Z"], 0.04, 0.28, 0.0, 1.0, True)
    cmask = cs.make_math(wn, wl, "MULTIPLY", cs.make_map_range(wn, wl, sn.outputs["Fac"], 0.38, 0.72, 0.0, 0.85, True), elev)
    sky_out = cs.make_mix_rgba(wn, wl, cmask, sky_grad, (0.032, 0.052, 0.068, 1.0))

    mp_sky.inputs["Location"].default_value = (0.0, 0.0, 0.0)
    mp_sky.inputs["Location"].keyframe_insert("default_value", frame=1)
    mp_sky.inputs["Location"].default_value = (1.8, 1.1, 0.0)
    mp_sky.inputs["Location"].keyframe_insert("default_value", frame=num_frames)

    wl.new(sky_out, bg.inputs["Color"])
    wl.new(bg.outputs["Background"], out.inputs["Surface"])

    # Strong backlit storm-break Sun shining straight through the tsunami crest toward camera.
    sun_d = bpy.data.lights.new("Scene03_BacklightSun", type="SUN")
    sun_d.energy = 3.8
    sun_d.color = (0.78, 0.92, 0.96)
    sun_d.angle = math.radians(3.5)
    sun_o = bpy.data.objects.new("Scene03_BacklightSun", sun_d)
    sun_o.rotation_euler = (math.radians(74.0), math.radians(-8.0), math.radians(156.0))
    cs.link_obj(sun_o, col_lights)

    # Soft cool fill from above-right so wet skyscrapers & pier keep crisp form.
    fill_d = bpy.data.lights.new("Scene03_SkyFill", type="AREA")
    fill_d.size = 180.0
    fill_d.energy = 1.6e6
    fill_d.color = (0.52, 0.68, 0.80)
    fill_o = bpy.data.objects.new("Scene03_SkyFill", fill_d)
    fill_o.location = (60.0, -40.0, 160.0)
    fill_o.rotation_euler = (math.radians(28.0), 0.0, math.radians(-20.0))
    cs.link_obj(fill_o, col_lights)

    # Lightning strobe inside storm ceiling behind tsunami crest.
    lt_d = bpy.data.lights.new("Scene03_Lightning", type="AREA")
    lt_d.shape = "RECTANGLE"
    lt_d.size = 340.0
    lt_d.size_y = 110.0
    lt_d.color = (0.76, 0.90, 1.0)
    lt_d.energy = 0.0
    lt_o = bpy.data.objects.new("Scene03_Lightning", lt_d)
    lt_o.location = (-120.0, 290.0, 155.0)
    lt_o.rotation_euler = (math.radians(115.0), 0.0, math.radians(-148.0))
    cs.link_obj(lt_o, col_lights)

    lt_d.energy = 0.0
    lt_d.keyframe_insert("energy", frame=1)
    for t_flash, peak in ((0.36, 9.0e6), (0.58, 1.5e7), (0.81, 1.1e7)):
        fc = max(3, min(num_frames - 3, 1 + round(t_flash * (num_frames - 1))))
        for df, mult in ((-2, 0.0), (0, 1.0), (1, 0.4), (2, 0.85), (4, 0.0)):
            ff = max(1, min(num_frames, fc + df))
            lt_d.energy = peak * mult
            lt_d.keyframe_insert("energy", frame=ff)
            if mult > 0.7:
                bg.inputs["Strength"].default_value = 1.9
                bg.inputs["Strength"].keyframe_insert("default_value", frame=ff)
            elif mult == 0.0:
                bg.inputs["Strength"].default_value = 0.95
                bg.inputs["Strength"].keyframe_insert("default_value", frame=ff)
    _ = col_fx


def _animate_destruction(num_frames: int, city_refs: dict) -> None:
    """Rip apart the foreground pier, thrash palms, and jostle boulevard cars as wave strikes."""
    rng = random.Random(318)
    # Foreground pier breaks & lifts sharply as wave crest slams it (~t=0.45..0.68).
    for pobj in city_refs["pier_objs"]:
        pobj.location = (0.0, 0.0, 0.0)
        pobj.rotation_euler = (0.0, 0.0, 0.0)
        pobj.keyframe_insert("location", frame=max(1, round(num_frames * 0.44)))
        pobj.keyframe_insert("rotation_euler", frame=max(1, round(num_frames * 0.44)))

        pobj.location = (4.5, -18.0, 5.5)
        pobj.rotation_euler = (-0.18, 0.24, -0.09)
        pobj.keyframe_insert("location", frame=max(1, round(num_frames * 0.64)))
        pobj.keyframe_insert("rotation_euler", frame=max(1, round(num_frames * 0.64)))

        pobj.location = (12.0, -34.0, -4.5)
        pobj.rotation_euler = (-0.34, 0.42, -0.18)
        pobj.keyframe_insert("location", frame=num_frames)
        pobj.keyframe_insert("rotation_euler", frame=num_frames)
        cs.set_keyframe_interpolation(pobj, "BEZIER")

    # Cars washed violently inland once surge clears seawall (t > 0.58)
    for cobj in city_refs["cars"]:
        f_hit = max(1, round(num_frames * rng.uniform(0.57, 0.68)))
        p0 = cobj.location.copy()
        r0 = cobj.rotation_euler.copy()
        cobj.keyframe_insert("location", frame=f_hit)
        cobj.keyframe_insert("rotation_euler", frame=f_hit)
        cobj.location = (p0.x + rng.uniform(-12.0, 14.0), p0.y - rng.uniform(18.0, 42.0), p0.z + rng.uniform(1.0, 4.5))
        cobj.rotation_euler = (r0.x + rng.uniform(-0.4, 0.4), r0.y + rng.uniform(-0.5, 0.5), r0.z + rng.uniform(-1.5, 1.5))
        cobj.keyframe_insert("location", frame=num_frames)
        cobj.keyframe_insert("rotation_euler", frame=num_frames)

    # Palm trees whip violently in onshore gale.
    for tobj in city_refs["trees"]:
        phase = rng.uniform(0.0, math.tau)
        base_z = tobj.rotation_euler.z
        step = max(2, num_frames // 30)
        for f in range(1, num_frames + 1, step):
            u = (f - 1) / max(1, num_frames - 1)
            lean = 0.28 + 0.45 * min(1.0, u * 1.4)
            gust = 0.16 * math.sin(f * 0.58 + phase)
            tobj.rotation_euler = (-(lean + gust), 0.3 * gust, base_z)
            tobj.keyframe_insert("rotation_euler", frame=f)


def build_scene(config: dict, num_frames: int, fps: int, assets_dir: str, preview: bool = False) -> None:
    """Build Scene 03 (20-35s): Colossal ocean waves slamming the coastal city."""
    _ = (config, assets_dir)
    scene = cs.reset_scene_contents()
    num_frames = max(2, int(num_frames))

    mats = cs.build_city_materials(fog_color=(0.14, 0.22, 0.26, 1.0), fog_start=115.0, fog_end=960.0, fog_max=0.82)
    city_refs = cs.build_coastal_environment(mats, ruined=False, include_pier=True, include_cars=True, include_trees=True, seed=777)

    col_fx = cs.get_or_create_collection("Scene03_FX")
    col_lights = cs.get_or_create_collection("Scene03_Lights")

    _build_tsunami_mesh(num_frames, fps, col_fx)
    _build_spray_plumes_and_debris(num_frames, col_fx, mats["Debris"])
    _build_storm_backdrop_and_lights(scene, num_frames, col_fx, col_lights)
    _animate_destruction(num_frames, city_refs)

    # Low-mid dramatic hero angle framing skyline scale (left), pier (center), 58m curling tsunami wall (right-center!).
    cam_obj, tgt_obj = cs.make_camera(
        "Scene03_Camera",
        location=(72.0, 42.0, 13.0),
        target=(-44.0, 30.0, 26.0),
        lens_mm=19.0,
        col=col_lights,
    )
    cam_obj.location = (72.0, 42.0, 13.0)
    cam_obj.keyframe_insert("location", frame=1)
    cam_obj.location = (84.0, 14.0, 28.0)
    cam_obj.keyframe_insert("location", frame=round(num_frames * 0.50))
    cam_obj.location = (104.0, -24.0, 44.0)
    cam_obj.keyframe_insert("location", frame=round(num_frames * 0.72))
    cam_obj.location = (118.0, -48.0, 52.0)
    cam_obj.keyframe_insert("location", frame=num_frames)
    cs.set_keyframe_interpolation(cam_obj, "BEZIER")

    tgt_obj.location = (-44.0, 30.0, 26.0)
    tgt_obj.keyframe_insert("location", frame=1)
    tgt_obj.location = (-38.0, 26.0, 28.0)
    tgt_obj.keyframe_insert("location", frame=round(num_frames * 0.52))
    tgt_obj.location = (-42.0, -18.0, 20.0)
    tgt_obj.keyframe_insert("location", frame=num_frames)
    cs.set_keyframe_interpolation(tgt_obj, "BEZIER")

    # Massive impact camera jolt synced right at seawall strike (t=0.58-0.66)!
    def _loc_amp(t: float) -> float:
        impact = math.exp(-((t - 0.60) / 0.08) ** 2)
        return 0.08 + 0.22 * t + 1.15 * impact

    def _rot_amp(t: float) -> float:
        impact = math.exp(-((t - 0.60) / 0.08) ** 2)
        return 0.002 + 0.007 * t + 0.032 * impact

    cs.add_procedural_shake(cam_obj, num_frames, _loc_amp, _rot_amp, seed=303)

    if scene.render.engine == "CYCLES":
        scene.cycles.transparent_max_bounces = 64
        scene.cycles.max_bounces = 6
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 3
        scene.cycles.transmission_bounces = 2
        if not preview:
            scene.render.use_motion_blur = True
    if preview:
        scene.render.use_motion_blur = False
