"""Scene 02 (10-20s): Modern Coastal City Destabilizing.

Visual arc over 10s:
- Starts in ominous late golden-hour clarity over the gleaming waterfront
  metropolis, wet asphalt boulevard, pier, and distant suspension bridge.
- Atmosphere rapidly destabilizes: sky darkens to bruised teal-slate storm,
  overhead storm clouds race inland, coastal palms bend in strengthening gusts,
  blowing dust/debris and slanted rain streaks whip across the lens,
  streetlights & tower windows flicker, distant sheet lightning illuminates
  the cloud bellies (synced toward 18-20s), and the ocean recedes ominously
  before swelling darkly toward the seawall.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import bpy
import bmesh
from mathutils import Vector

_SCENE_DIR = str(Path(__file__).resolve().parent)
if _SCENE_DIR not in sys.path:
    sys.path.insert(0, _SCENE_DIR)

import _city_shared as cs  # noqa: E402


def _build_scene02_ocean(num_frames: int, fps: int, col: bpy.types.Collection) -> bpy.types.Object:
    """Create a subdivided dark storm ocean plane with animated recede-then-swell motion."""
    bm = bmesh.new()
    nx, ny = 96, 68
    x_min, x_max = -680.0, 420.0
    y_min, y_max = 21.5, 1180.0
    verts = []
    for j in range(ny + 1):
        v = j / ny
        # Denser near shoreline for crisp swells & reflections.
        y = y_min + (y_max - y_min) * (v ** 1.35)
        row = []
        for i in range(nx + 1):
            u = i / nx
            x = x_min + (x_max - x_min) * u
            row.append(bm.verts.new((x, y, 0.0)))
        verts.append(row)
    for j in range(ny):
        for i in range(nx):
            bm.faces.new((verts[j][i], verts[j][i + 1], verts[j + 1][i + 1], verts[j + 1][i]))

    mesh = bpy.data.meshes.new("Scene02_OceanMesh")
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True

    obj = bpy.data.objects.new("Scene02_Ocean", mesh)
    cs.link_obj(obj, col)

    # Rich dark glossy sea shader with animated scrolling multi-scale ripples + shoreline foam edge.
    mat = bpy.data.materials.new("Scene02_OceanMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")

    tc = nodes.new("ShaderNodeTexCoord")
    mp1 = nodes.new("ShaderNodeMapping")
    mp1.name = "WaveScroll1"
    mp2 = nodes.new("ShaderNodeMapping")
    mp2.name = "WaveScroll2"
    links.new(tc.outputs["Object"], mp1.inputs["Vector"])
    links.new(tc.outputs["Object"], mp2.inputs["Vector"])

    n1 = nodes.new("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 0.095
    n1.inputs["Detail"].default_value = 7.0
    n1.inputs["Roughness"].default_value = 0.56
    links.new(mp1.outputs["Vector"], n1.inputs["Vector"])

    n2 = nodes.new("ShaderNodeTexNoise")
    n2.inputs["Scale"].default_value = 0.28
    n2.inputs["Detail"].default_value = 6.0
    n2.inputs["Roughness"].default_value = 0.6
    links.new(mp2.outputs["Vector"], n2.inputs["Vector"])

    h_mix = cs.make_math(nodes, links, "ADD", cs.make_math(nodes, links, "MULTIPLY", n1.outputs["Fac"], 0.68), cs.make_math(nodes, links, "MULTIPLY", n2.outputs["Fac"], 0.32))

    bump = nodes.new("ShaderNodeBump")
    bump.name = "WaveBump"
    bump.inputs["Strength"].default_value = 0.28
    bump.inputs["Distance"].default_value = 0.85
    links.new(h_mix, bump.inputs["Height"])

    # Subtle shoreline foam streaks near y < 65 m or choppy wave crests
    sep = nodes.new("ShaderNodeSeparateXYZ")
    links.new(tc.outputs["Object"], sep.inputs["Vector"])
    shore = cs.make_map_range(nodes, links, sep.outputs["Y"], 22.0, 72.0, 0.72, 0.0, True)
    crest = cs.make_map_range(nodes, links, h_mix, 0.60, 0.78, 0.0, 0.55, True)
    foam = cs.make_math(nodes, links, "MAXIMUM", shore, crest, clamp=True)
    foam_mul = nodes.new("ShaderNodeMath")
    foam_mul.name = "FoamIntensity"
    foam_mul.operation = "MULTIPLY"
    foam_mul.use_clamp = True
    foam_mul.inputs[1].default_value = 0.45
    links.new(foam, foam_mul.inputs[0])

    sea_col = cs.make_mix_rgba(nodes, links, foam_mul.outputs["Value"], (0.012, 0.036, 0.052, 1.0), (0.62, 0.69, 0.72, 1.0))
    links.new(sea_col, bsdf.inputs["Base Color"])
    links.new(cs.make_map_range(nodes, links, foam_mul.outputs["Value"], 0.0, 1.0, 0.045, 0.68), bsdf.inputs["Roughness"])
    cs.set_bsdf_input(bsdf, ("Specular IOR Level", "Specular"), 0.96)
    cs.set_bsdf_input(bsdf, ("Coat Weight", "Clearcoat"), 0.85)
    cs.set_bsdf_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.04)
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    cs.attach_depth_haze(nodes, links, bsdf.outputs["BSDF"], out, (0.36, 0.30, 0.25, 1.0), 120.0, 1150.0, 0.86)
    mesh.materials.append(mat)

    # Animate shader ripples & foam intensity ramping with instability.
    for f, loc1, loc2, b_str, f_str in (
        (1, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.22, 0.32),
        (int(num_frames * 0.55), (8.0, 18.0, 1.2), (-6.0, 26.0, 2.0), 0.50, 0.58),
        (num_frames, (24.0, 62.0, 3.6), (-18.0, 78.0, 5.2), 0.95, 0.96),
    ):
        mp1.inputs["Location"].default_value = loc1
        mp1.inputs["Location"].keyframe_insert("default_value", frame=max(1, f))
        mp2.inputs["Location"].default_value = loc2
        mp2.inputs["Location"].keyframe_insert("default_value", frame=max(1, f))
        bump.inputs["Strength"].default_value = b_str
        bump.inputs["Strength"].keyframe_insert("default_value", frame=max(1, f))
        foam_mul.inputs[1].default_value = f_str
        foam_mul.inputs[1].keyframe_insert("default_value", frame=max(1, f))

    # Animate ocean Z height: calm -> ominous recede -> dark swelling rise toward seawall.
    keys = [
        (0.0, 0.15, (0.0, 0.0, 0.0)),
        (0.28, -0.35, (0.002, 0.0, 0.0)),
        (0.58, -2.90, (0.006, 0.003, 0.0)),
        (0.76, -1.60, (-0.008, -0.004, 0.0)),
        (0.92, 1.95, (0.014, 0.006, 0.0)),
        (1.0, 3.10, (0.018, 0.008, 0.0)),
    ]
    for t, z_val, rot in keys:
        f = max(1, min(num_frames, 1 + round(t * (num_frames - 1))))
        obj.location = (0.0, 0.0, z_val)
        obj.rotation_euler = rot
        obj.keyframe_insert("location", frame=f)
        obj.keyframe_insert("rotation_euler", frame=f)
    cs.set_keyframe_interpolation(obj, "BEZIER")
    return obj


def _build_storm_clouds(num_frames: int, col: bpy.types.Collection) -> list[bpy.types.Object]:
    """Subtle wispy low scud cloud banks drifting past skyscraper crowns (main storm deck lives in World shader)."""
    rng = random.Random(204)
    cloud_mat = cs.make_soft_cloud_material(
        "Scene02_CloudLow", color_rgb=(0.24, 0.28, 0.34), opacity=0.36, noise_scale=3.4, emit_strength=0.22
    )

    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
    for v in bm.verts:
        v.co.z *= 0.34
    mesh_c = bpy.data.meshes.new("Scene02_CloudPuff")
    bm.to_mesh(mesh_c)
    bm.free()
    for p in mesh_c.polygons:
        p.use_smooth = True

    clouds = []
    for i in range(6):
        obj = bpy.data.objects.new(f"StormCloud_{i:02d}", mesh_c.copy())
        obj.data.materials.append(cloud_mat)
        x0 = rng.uniform(-480.0, 20.0)
        y0 = rng.uniform(60.0, 420.0)
        z0 = rng.uniform(135.0, 195.0)
        obj.scale = (rng.uniform(110.0, 190.0), rng.uniform(75.0, 130.0), rng.uniform(28.0, 48.0))
        obj.location = (x0, y0, z0)
        obj.keyframe_insert("location", frame=1)
        obj.location = (x0 - rng.uniform(55.0, 120.0), y0 - rng.uniform(120.0, 210.0), z0 - 12.0)
        obj.keyframe_insert("location", frame=num_frames)
        cs.set_keyframe_interpolation(obj, "LINEAR")
        obj.visible_shadow = False
        cs.link_obj(obj, col)
        clouds.append(obj)

    op_node = cloud_mat.node_tree.nodes.get("CloudOpacity")
    if op_node:
        op_node.inputs[1].default_value = 0.08
        op_node.inputs[1].keyframe_insert("default_value", frame=1)
        op_node.inputs[1].default_value = 0.44
        op_node.inputs[1].keyframe_insert("default_value", frame=num_frames)
    emit_n = cloud_mat.node_tree.nodes.get("CloudEmit")
    if emit_n:
        emit_n.inputs["Strength"].default_value = 0.90
        emit_n.inputs["Strength"].keyframe_insert("default_value", frame=1)
        emit_n.inputs["Strength"].default_value = 0.34
        emit_n.inputs["Strength"].keyframe_insert("default_value", frame=num_frames)
    return clouds


def _build_rain_and_blowing_debris(num_frames: int, col: bpy.types.Collection, debris_mat: bpy.types.Material) -> None:
    """Fine wind-slanted rain streaks + smaller angular airborne debris kept clear of lens near-plane."""
    rng = random.Random(208)

    rmat = bpy.data.materials.new("Scene02_RainStreak")
    rmat.use_nodes = True
    nt = rmat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    emit = nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (0.56, 0.68, 0.78, 1.0)
    emit.inputs["Strength"].default_value = 0.85
    transp = nodes.new("ShaderNodeBsdfTransparent")
    mix_s = nodes.new("ShaderNodeMixShader")
    mix_s.name = "RainAlpha"
    mix_s.inputs["Fac"].default_value = 0.0
    links.new(transp.outputs["BSDF"], mix_s.inputs[1])
    links.new(emit.outputs["Emission"], mix_s.inputs[2])
    links.new(mix_s.outputs["Shader"], out.inputs["Surface"])

    # Fade driving rain in softly after t=0.42
    for t, a in ((0.0, 0.0), (0.42, 0.0), (0.68, 0.14), (1.0, 0.22)):
        f = max(1, min(num_frames, 1 + round(t * (num_frames - 1))))
        mix_s.inputs["Fac"].default_value = a
        mix_s.inputs["Fac"].keyframe_insert("default_value", frame=f)

    bm_r = bmesh.new()
    for _ in range(220):
        px = rng.uniform(-75.0, 52.0)
        py = rng.uniform(-35.0, 62.0)
        pz = rng.uniform(5.0, 42.0)
        cs._add_box(bm_r, (px, py, pz), (0.007, 0.008, rng.uniform(0.95, 1.55)), mat_idx=0)
    mesh_r = bpy.data.meshes.new("Scene02_RainSheet")
    bm_r.to_mesh(mesh_r)
    bm_r.free()
    mesh_r.materials.append(rmat)

    for layer in range(3):
        ro = bpy.data.objects.new(f"RainLayer_{layer}", mesh_r)
        ro.rotation_euler = (0.34, 0.38, 0.0)
        ro.location = (layer * 14.0, 14.0 + layer * 8.0, 14.0 + layer * 6.0)
        ro.keyframe_insert("location", frame=1)
        ro.location = (layer * 14.0 - 48.0, -52.0 + layer * 8.0, -32.0 + layer * 6.0)
        ro.keyframe_insert("location", frame=num_frames)
        cs.set_keyframe_interpolation(ro, "LINEAR")
        cs.link_obj(ro, col)

    # Small flat wind-blown debris shards kept mid-ground (never blocking camera lens!).
    chunks = cs.make_debris_chunks("WindDebris", 24, debris_mat, seed=215, scale_range=(0.14, 0.42), col=col)
    for ch in chunks:
        ch.scale.z *= 0.28
        t0 = rng.uniform(0.36, 0.80)
        f0 = max(1, min(num_frames - 4, 1 + round(t0 * (num_frames - 1))))
        f1 = min(num_frames, f0 + rng.randint(max(6, num_frames // 5), max(12, num_frames // 2)))
        sx = rng.uniform(-18.0, 12.0)
        sy = rng.uniform(18.0, 72.0)
        sz = rng.uniform(6.0, 26.0)
        ch.location = (sx, sy, sz)
        ch.rotation_euler = (0.0, 0.0, rng.uniform(0, math.tau))
        ch.keyframe_insert("location", frame=f0)
        ch.keyframe_insert("rotation_euler", frame=f0)
        if f0 > 1:
            ch.location = (sx, sy, -50.0)
            ch.keyframe_insert("location", frame=f0 - 1)
        ch.location = (sx - rng.uniform(55.0, 115.0), sy - rng.uniform(45.0, 95.0), sz + rng.uniform(-2.0, 10.0))
        ch.rotation_euler = (rng.uniform(4.0, 12.0), rng.uniform(3.0, 10.0), rng.uniform(4.0, 14.0))
        ch.keyframe_insert("location", frame=f1)
        ch.keyframe_insert("rotation_euler", frame=f1)


def _setup_world_and_lights(
    scene: bpy.types.Scene,
    num_frames: int,
    mats: dict,
    col_lights: bpy.types.Collection,
) -> None:
    """Golden-hour -> bruised teal-amber storm-dark transition with distant lightning flashes."""
    world = scene.world
    wn = world.node_tree.nodes
    wl = world.node_tree.links
    wn.clear()

    out = wn.new("ShaderNodeOutputWorld")
    bg = wn.new("ShaderNodeBackground")
    tc = wn.new("ShaderNodeTexCoord")
    sep = wn.new("ShaderNodeSeparateXYZ")
    wl.new(tc.outputs["Generated"], sep.inputs["Vector"])

    # Sky gradient: warm horizon -> bruised teal-slate zenith
    z_fac = cs.make_map_range(nodes=wn, links=wl, val=sep.outputs["Z"], from_min=-0.02, from_max=0.48, to_min=0.0, to_max=1.0, clamp=True)
    hor_col = wn.new("ShaderNodeRGB")
    hor_col.name = "SkyHorizon"
    zen_col = wn.new("ShaderNodeRGB")
    zen_col.name = "SkyZenith"
    mix_sky = cs.make_mix_rgba(wn, wl, z_fac, hor_col.outputs["Color"], zen_col.outputs["Color"])

    # Dramatic procedural rolling storm cloud deck directly in World Sky Dome (fast, zero saucers!)
    mp_sky = wn.new("ShaderNodeMapping")
    mp_sky.name = "SkyCloudScroll"
    mp_sky.inputs["Scale"].default_value = (2.8, 2.8, 12.0)
    wl.new(tc.outputs["Generated"], mp_sky.inputs["Vector"])

    sn = wn.new("ShaderNodeTexNoise")
    sn.inputs["Scale"].default_value = 3.2
    sn.inputs["Detail"].default_value = 8.0
    sn.inputs["Roughness"].default_value = 0.65
    sn.inputs["Distortion"].default_value = 0.45
    wl.new(mp_sky.outputs["Vector"], sn.inputs["Vector"])

    # Only thicken clouds above horizon (z > 0.03)
    elev_mask = cs.make_map_range(wn, wl, sep.outputs["Z"], 0.02, 0.22, 0.0, 1.0, True)
    cloud_amt = cs.make_math(
        wn, wl, "MULTIPLY",
        cs.make_map_range(wn, wl, sn.outputs["Fac"], 0.40, 0.72, 0.0, 1.0, True),
        elev_mask,
    )
    cloud_cov = wn.new("ShaderNodeMath")
    cloud_cov.name = "CloudCoverage"
    cloud_cov.operation = "MULTIPLY"
    cloud_cov.use_clamp = True
    cloud_cov.inputs[1].default_value = 0.42
    wl.new(cloud_amt, cloud_cov.inputs[0])

    # Dark storm cloud underbelly color
    cloud_col_node = wn.new("ShaderNodeRGB")
    cloud_col_node.name = "CloudTint"
    cloud_col_node.outputs["Color"].default_value = (0.14, 0.14, 0.16, 1.0)
    sky_mod = cs.make_mix_rgba(wn, wl, cloud_cov.outputs["Value"], mix_sky, cloud_col_node.outputs["Color"])

    mp_sky.inputs["Location"].default_value = (0.0, 0.0, 0.0)
    mp_sky.inputs["Location"].keyframe_insert("default_value", frame=1)
    mp_sky.inputs["Location"].default_value = (1.6, 0.9, 0.0)
    mp_sky.inputs["Location"].keyframe_insert("default_value", frame=num_frames)
    cloud_cov.inputs[1].default_value = 0.36
    cloud_cov.inputs[1].keyframe_insert("default_value", frame=1)
    cloud_cov.inputs[1].default_value = 0.88
    cloud_cov.inputs[1].keyframe_insert("default_value", frame=num_frames)
    cloud_col_node.outputs["Color"].default_value = (0.28, 0.24, 0.22, 1.0)
    cloud_col_node.outputs["Color"].keyframe_insert("default_value", frame=1)
    cloud_col_node.outputs["Color"].default_value = (0.032, 0.052, 0.068, 1.0)
    cloud_col_node.outputs["Color"].keyframe_insert("default_value", frame=num_frames)

    wl.new(sky_mod, bg.inputs["Color"])
    bg.name = "WorldBG"
    wl.new(bg.outputs["Background"], out.inputs["Surface"])

    # Key Sun light: low warm golden -> weak occluded cold storm directional light
    sun_d = bpy.data.lights.new("Scene02_Sun", type="SUN")
    sun_d.angle = math.radians(1.8)
    sun_o = bpy.data.objects.new("Scene02_Sun", sun_d)
    sun_o.rotation_euler = (math.radians(78.0), math.radians(8.0), math.radians(122.0))
    cs.link_obj(sun_o, col_lights)

    # Distant Sheet-Lightning Area Light perched inside the ocean storm deck
    lt_d = bpy.data.lights.new("Scene02_Lightning", type="AREA")
    lt_d.shape = "RECTANGLE"
    lt_d.size = 260.0
    lt_d.size_y = 95.0
    lt_d.color = (0.72, 0.86, 1.0)
    lt_d.energy = 0.0
    lt_o = bpy.data.objects.new("Scene02_Lightning", lt_d)
    lt_o.location = (-160.0, 260.0, 145.0)
    lt_o.rotation_euler = (math.radians(118.0), 0.0, math.radians(-140.0))
    cs.link_obj(lt_o, col_lights)

    # Animate sky/sun/haze progression: golden-amber -> ominous bruised teal-dark
    sky_states = [
        # (t, horizon_rgba, zenith_rgba, bg_strength, sun_col, sun_energy, sun_elev_deg, haze_col, haze_start, haze_end)
        (0.0, (0.94, 0.56, 0.28, 1.0), (0.14, 0.26, 0.42, 1.0), 1.35, (1.0, 0.72, 0.42), 5.6, 78.5, (0.48, 0.36, 0.28, 1.0), 130.0, 1180.0),
        (0.32, (0.62, 0.42, 0.26, 1.0), (0.09, 0.16, 0.26, 1.0), 1.05, (0.96, 0.66, 0.42), 3.4, 82.0, (0.28, 0.26, 0.24, 1.0), 105.0, 980.0),
        (0.65, (0.22, 0.28, 0.30, 1.0), (0.045, 0.085, 0.125, 1.0), 0.72, (0.65, 0.74, 0.82), 1.4, 85.0, (0.11, 0.16, 0.20, 1.0), 75.0, 760.0),
        (1.0, (0.13, 0.19, 0.23, 1.0), (0.025, 0.048, 0.075, 1.0), 0.55, (0.52, 0.68, 0.82), 0.85, 86.5, (0.07, 0.11, 0.14, 1.0), 58.0, 620.0),
    ]
    all_mats = list(mats.values())
    oc = bpy.data.materials.get("Scene02_OceanMat")
    if oc:
        all_mats.append(oc)

    for t, hc, zc, bgs, sc, se, s_elev, hazec, h_s, h_e in sky_states:
        f = max(1, min(num_frames, 1 + round(t * (num_frames - 1))))
        hor_col.outputs["Color"].default_value = hc
        hor_col.outputs["Color"].keyframe_insert("default_value", frame=f)
        zen_col.outputs["Color"].default_value = zc
        zen_col.outputs["Color"].keyframe_insert("default_value", frame=f)
        bg.inputs["Strength"].default_value = bgs
        bg.inputs["Strength"].keyframe_insert("default_value", frame=f)
        sun_d.color = sc
        sun_d.keyframe_insert("color", frame=f)
        sun_d.energy = se
        sun_d.keyframe_insert("energy", frame=f)
        sun_o.rotation_euler = (math.radians(s_elev), math.radians(8.0), math.radians(122.0))
        sun_o.keyframe_insert("rotation_euler", frame=f)
        cs.update_materials_haze(all_mats, f, hazec, h_s, h_e, max_factor=0.88, strength=1.0)

    # Lightning flashes at t ~ 0.54, 0.78, 0.92 (aligns with thunder hits near 18-20s)
    lt_d.energy = 0.0
    lt_d.keyframe_insert("energy", frame=1)
    for t_flash, peak in ((0.54, 4.2e6), (0.78, 6.8e6), (0.92, 9.5e6)):
        fc = max(3, min(num_frames - 3, 1 + round(t_flash * (num_frames - 1))))
        for df, mult in ((-2, 0.0), (0, 1.0), (1, 0.35), (2, 0.82), (4, 0.0)):
            ff = max(1, min(num_frames, fc + df))
            lt_d.energy = peak * mult
            lt_d.keyframe_insert("energy", frame=ff)
            # Subtle sky boost during flash
            if mult > 0.7:
                bg.inputs["Strength"].default_value = 1.45
                bg.inputs["Strength"].keyframe_insert("default_value", frame=ff)
    lt_d.energy = 0.0
    lt_d.keyframe_insert("energy", frame=num_frames)


def _animate_instability_effects(num_frames: int, city_refs: dict, mats: dict) -> None:
    """Bend palm trees with escalating wind gusts + flicker streetlights & tower windows."""
    rng = random.Random(220)
    for idx, t_obj in enumerate(city_refs["trees"]):
        phase = rng.uniform(0.0, math.tau)
        base_z = t_obj.rotation_euler.z
        step = 3 if num_frames > 140 else 2
        for f in range(1, num_frames + 1, step):
            u = (f - 1) / max(1, num_frames - 1)
            lean = 0.03 + 0.34 * (u ** 1.55)
            gust = (0.04 + 0.14 * u) * math.sin(f * 0.42 + phase)
            t_obj.rotation_euler = (-(lean + gust), 0.25 * gust, base_z)
            t_obj.keyframe_insert("rotation_euler", frame=f)

    # Flicker amber streetlights as power grid falters late in Scene 02.
    st_mat = mats.get("StreetAmber")
    if st_mat and st_mat.use_nodes:
        emit = st_mat.node_tree.nodes.get("CityEmit")
        if emit:
            for t, s in (
                (0.0, 14.0), (0.45, 20.0), (0.64, 24.0), (0.66, 6.0), (0.68, 26.0),
                (0.81, 24.0), (0.83, 3.5), (0.85, 22.0), (0.88, 9.0), (0.91, 28.0), (1.0, 18.0),
            ):
                f = max(1, min(num_frames, 1 + round(t * (num_frames - 1))))
                emit.inputs["Strength"].default_value = s
                emit.inputs["Strength"].keyframe_insert("default_value", frame=f)

    # Slightly intensify glowing interior windows as daylight vanishes + brief dip.
    for gkey in ("GlassDark", "GlassTeal", "GlassBronze"):
        gm = mats.get(gkey)
        if gm and gm.use_nodes:
            mult = gm.node_tree.nodes.get("CityWindowEmitMult")
            if mult:
                for t, val in ((0.0, 1.4), (0.45, 3.2), (0.67, 1.8), (0.72, 4.2), (0.84, 2.1), (0.92, 4.4), (1.0, 3.8)):
                    f = max(1, min(num_frames, 1 + round(t * (num_frames - 1))))
                    mult.inputs[1].default_value = val
                    mult.inputs[1].keyframe_insert("default_value", frame=f)


def build_scene(config: dict, num_frames: int, fps: int, assets_dir: str, preview: bool = False) -> None:
    """Build Scene 02 (10-20s): Modern coastal city as atmosphere destabilizes."""
    _ = (config, fps, assets_dir)
    scene = cs.reset_scene_contents()
    num_frames = max(2, int(num_frames))

    mats = cs.build_city_materials(fog_color=(0.48, 0.36, 0.28, 1.0), fog_start=130.0, fog_end=1180.0, fog_max=0.88)
    city_refs = cs.build_coastal_environment(mats, ruined=False, include_pier=True, include_cars=True, include_trees=True, seed=777)

    col_fx = cs.get_or_create_collection("Scene02_FX")
    col_lights = cs.get_or_create_collection("Scene02_Lights")

    _build_scene02_ocean(num_frames, fps, col_fx)
    _build_storm_clouds(num_frames, col_fx)
    _build_rain_and_blowing_debris(num_frames, col_fx, mats["Debris"])
    _setup_world_and_lights(scene, num_frames, mats, col_lights)
    _animate_instability_effects(num_frames, city_refs, mats)

    # Wide cinema waterfront camera clearing foreground palms, framing skyline (left), wet promenade/pier (center), receding ocean + bridge (right).
    cam_obj, tgt_obj = cs.make_camera(
        "Scene02_Camera",
        location=(66.0, 4.5, 18.8),
        target=(-68.0, 16.0, 29.0),
        lens_mm=21.0,
        col=col_lights,
    )
    cam_obj.location = (66.0, 4.5, 18.8)
    cam_obj.keyframe_insert("location", frame=1)
    cam_obj.location = (20.0, 12.5, 16.5)
    cam_obj.keyframe_insert("location", frame=num_frames)
    cs.set_keyframe_interpolation(cam_obj, "BEZIER")

    tgt_obj.location = (-68.0, 16.0, 29.0)
    tgt_obj.keyframe_insert("location", frame=1)
    tgt_obj.location = (-96.0, 32.0, 24.5)
    tgt_obj.keyframe_insert("location", frame=num_frames)
    cs.set_keyframe_interpolation(tgt_obj, "BEZIER")

    # Escalating wind-buffeted handheld camera shake over the 10s arc.
    cs.add_procedural_shake(
        cam_obj,
        num_frames,
        loc_amp_fn=lambda t: 0.04 + 0.34 * (t ** 1.7),
        rot_amp_fn=lambda t: 0.001 + 0.011 * (t ** 1.6),
        seed=202,
    )

    # Lean CPU bounce settings if Cycles is active (high transparent bounces prevent black overlap!).
    if scene.render.engine == "CYCLES":
        scene.cycles.transparent_max_bounces = 32
        scene.cycles.max_bounces = 5
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 3
        scene.cycles.transmission_bounces = 2
    if preview:
        scene.render.use_motion_blur = False
