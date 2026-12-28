"""Scene 04 (35-45s): Dramatic Aerial Sequence Over Flooded Ruined City.

Visual arc over 10s:
- Sweeping high-angle drone/helicopter camera over the inundated coastal
  metropolis (same exact layout & hero towers as Scenes 02 and 03!).
- Swirling dark turbid floodwater at z ~ 11.8 m reflects storm sky and warm
  orange hazard fires nestled between ruptured tower bases (teal-and-orange
  cinema contrast).
- HERO_TOWER_A shears & topples sideways (synced near 37.5s / t=0.25),
  HERO_TOWER_B buckles & collapses across the canyon (synced near 41.5s / t=0.65),
  HERO_TOWER_C leans & sheds debris late in the shot (t=0.70..1.0), each
  erupting in animated ballistic debris chunks and billowing dust/smoke plumes.
- Layered drifting slate storm clouds wrap the upper skyscraper spires with
  diagonal pale shafts of storm light breaking through the overcast deck;
  camera lifts into the cloud deck in the final 1.5s to hand off into
  Scene 05's ascent to space.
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


def _build_floodwater(num_frames: int, col: bpy.types.Collection) -> bpy.types.Object:
    """Dark churning floodwater submerging the boulevard, seawall, pier & lower city floors."""
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=64, y_segments=64, size=680.0)
    mesh = bpy.data.meshes.new("Scene04_FloodMesh")
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True

    obj = bpy.data.objects.new("Scene04_Floodwater", mesh)
    obj.location = (0.0, -40.0, 11.8)
    cs.link_obj(obj, col)

    mat = bpy.data.materials.new("Scene04_FloodMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")

    tc = nodes.new("ShaderNodeTexCoord")
    mp = nodes.new("ShaderNodeMapping")
    mp.name = "FloodScroll"
    links.new(tc.outputs["Object"], mp.inputs["Vector"])

    n1 = nodes.new("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 0.055
    n1.inputs["Detail"].default_value = 7.0
    n1.inputs["Roughness"].default_value = 0.62
    links.new(mp.outputs["Vector"], n1.inputs["Vector"])

    n2 = nodes.new("ShaderNodeTexNoise")
    n2.inputs["Scale"].default_value = 0.24
    n2.inputs["Detail"].default_value = 6.0
    links.new(mp.outputs["Vector"], n2.inputs["Vector"])

    # Muddy dark slate-teal water with swirling sediment & pale foam ribbons.
    foam = cs.make_map_range(nodes, links, n1.outputs["Fac"], 0.60, 0.78, 0.0, 0.65, True)
    base_col = cs.make_mix_rgba(nodes, links, n1.outputs["Fac"], (0.012, 0.025, 0.032, 1.0), (0.042, 0.058, 0.062, 1.0))
    water_col = cs.make_mix_rgba(nodes, links, foam, base_col, (0.34, 0.38, 0.40, 1.0))
    links.new(water_col, bsdf.inputs["Base Color"])
    links.new(cs.make_map_range(nodes, links, foam, 0.0, 1.0, 0.14, 0.52), bsdf.inputs["Roughness"])
    cs.set_bsdf_input(bsdf, ("Specular IOR Level", "Specular"), 0.90)
    cs.set_bsdf_input(bsdf, ("Coat Weight", "Clearcoat"), 0.65)
    cs.set_bsdf_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.14)

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.62
    bump.inputs["Distance"].default_value = 0.85
    links.new(cs.make_math(nodes, links, "ADD", n1.outputs["Fac"], cs.make_math(nodes, links, "MULTIPLY", n2.outputs["Fac"], 0.5)), bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    mp.inputs["Location"].default_value = (0.0, 0.0, 0.0)
    mp.inputs["Location"].keyframe_insert("default_value", frame=1)
    mp.inputs["Location"].default_value = (18.0, 42.0, 2.5)
    mp.inputs["Location"].keyframe_insert("default_value", frame=num_frames)
    cs.set_keyframe_interpolation(nt, "LINEAR")

    cs.attach_depth_haze(nodes, links, bsdf.outputs["BSDF"], out, (0.14, 0.18, 0.22, 1.0), 110.0, 860.0, 0.88)
    mesh.materials.append(mat)

    # Gentle flood surge bobbing over 10s.
    obj.location = (0.0, -40.0, 11.4)
    obj.keyframe_insert("location", frame=1)
    obj.location = (0.0, -40.0, 12.6)
    obj.keyframe_insert("location", frame=round(num_frames * 0.55))
    obj.location = (0.0, -40.0, 12.1)
    obj.keyframe_insert("location", frame=num_frames)
    cs.set_keyframe_interpolation(obj, "BEZIER")
    return obj


def _animate_tower_collapses(
    num_frames: int,
    hero_towers: dict,
    debris_mat: bpy.types.Material,
    col_fx: bpy.types.Collection,
) -> None:
    """Animate 3 dramatic skyscraper collapses with rising dust plumes & ballistic debris."""
    rng = random.Random(414)
    dust_mat = cs.make_soft_cloud_material(
        "Scene04_CollapseDust", color_rgb=(0.44, 0.40, 0.36), opacity=0.56, noise_scale=3.6, emit_strength=0.48
    )
    smoke_mat = cs.make_soft_cloud_material(
        "Scene04_DarkSmoke", color_rgb=(0.24, 0.23, 0.22), opacity=0.48, noise_scale=3.1, emit_strength=0.34
    )

    bm_p = bmesh.new()
    bmesh.ops.create_icosphere(bm_p, subdivisions=3, radius=1.0)
    puff_mesh = bpy.data.meshes.new("Scene04_DustPuff")
    bm_p.to_mesh(puff_mesh)
    bm_p.free()
    for p in puff_mesh.polygons:
        p.use_smooth = True

    def _spawn_collapse_fx(origin: Vector, t_start: float, t_peak: float, dir_vec: Vector, count_puffs: int = 5, count_debris: int = 24) -> None:
        f_s = max(1, min(num_frames - 4, 1 + round(t_start * (num_frames - 1))))
        f_p = max(f_s + 2, min(num_frames, 1 + round(t_peak * (num_frames - 1))))

        # Billowing expanding dust/smoke plumes (shadow-free, smoothly feathered, kept below frame 120 camera!)
        for i in range(min(count_puffs, 6)):
            po = bpy.data.objects.new(f"Dust_{i}_{f_s}", puff_mesh.copy())
            po.data.materials.append(dust_mat if i % 3 != 0 else smoke_mat)
            po.visible_shadow = False
            off = Vector((rng.uniform(-12.0, 12.0), rng.uniform(-12.0, 12.0), rng.uniform(-10.0, 8.0)))
            po.location = origin + off
            po.scale = (0.2, 0.2, 0.2)
            po.keyframe_insert("location", frame=max(1, f_s - 1))
            po.keyframe_insert("scale", frame=max(1, f_s - 1))

            po.location = origin + off + dir_vec * rng.uniform(6.0, 26.0) + Vector((0.0, 0.0, rng.uniform(12.0, 36.0)))
            sc = rng.uniform(16.0, 28.0)
            po.scale = (sc, sc * 1.12, sc * 0.88)
            po.keyframe_insert("location", frame=f_p)
            po.keyframe_insert("scale", frame=f_p)

            po.location = po.location + Vector((rng.uniform(-10.0, 10.0), rng.uniform(-18.0, -4.0), rng.uniform(8.0, 22.0)))
            po.scale = (sc * 1.45, sc * 1.55, sc * 1.15)
            po.keyframe_insert("location", frame=num_frames)
            po.keyframe_insert("scale", frame=num_frames)
            cs.set_keyframe_interpolation(po, "BEZIER")
            cs.link_obj(po, col_fx)

        # Ballistic falling concrete/steel chunks from shear zone
        chunks = cs.make_debris_chunks(f"CollapseDebris_{f_s}", count_debris, debris_mat, seed=rng.randint(1, 9999), scale_range=(0.8, 3.2), col=col_fx)
        for ch in chunks:
            f0 = max(1, min(num_frames - 4, f_s + rng.randint(0, max(2, (f_p - f_s) // 2))))
            f1 = min(num_frames, f0 + rng.randint(max(10, num_frames // 4), max(18, num_frames // 2)))
            p0 = origin + Vector((rng.uniform(-12.0, 12.0), rng.uniform(-12.0, 12.0), rng.uniform(-6.0, 18.0)))
            if f0 > 1:
                ch.location = (p0.x, p0.y, -40.0)
                ch.keyframe_insert("location", frame=f0 - 1)
            ch.location = p0
            ch.rotation_euler = (0.0, 0.0, rng.uniform(0.0, math.tau))
            ch.keyframe_insert("location", frame=f0)
            ch.keyframe_insert("rotation_euler", frame=f0)

            drift = dir_vec * rng.uniform(12.0, 42.0) + Vector((rng.uniform(-18.0, 18.0), rng.uniform(-18.0, 18.0), -origin.z + 8.0))
            ch.location = p0 + drift
            ch.rotation_euler = (rng.uniform(3.0, 10.0), rng.uniform(2.0, 9.0), rng.uniform(3.0, 11.0))
            ch.keyframe_insert("location", frame=f1)
            ch.keyframe_insert("rotation_euler", frame=f1)

    # 1. HERO_TOWER_A: shears & topples sideways toward +X/+Y (hits ~37.5s / t=0.25!)
    ta = hero_towers["HERO_TOWER_A"]["upper"]
    p_a0 = ta.location.copy()
    for t, rot, dz in (
        (0.0, (0.0, 0.05, 0.0), 0.0),
        (0.10, (0.08, 0.16, 0.02), -1.5),
        (0.24, (0.34, 0.72, 0.09), -14.0),
        (0.42, (0.58, 1.32, 0.18), -38.0),
        (0.75, (0.64, 1.48, 0.22), -56.0),
        (1.0, (0.64, 1.50, 0.22), -58.0),
    ):
        f = max(1, min(num_frames, 1 + round(t * (num_frames - 1))))
        ta.location = (p_a0.x + dz * -0.22, p_a0.y + dz * -0.15, p_a0.z + dz)
        ta.rotation_euler = rot
        ta.keyframe_insert("location", frame=f)
        ta.keyframe_insert("rotation_euler", frame=f)
    cs.set_keyframe_interpolation(ta, "BEZIER")
    _spawn_collapse_fx(p_a0, 0.09, 0.34, Vector((1.0, 0.6, 0.0)).normalized(), count_puffs=10, count_debris=26)

    # 2. HERO_TOWER_B: buckles & crashes across the flooded canyon toward -X (~41.5s / t=0.65!)
    tb = hero_towers["HERO_TOWER_B"]["upper"]
    p_b0 = tb.location.copy()
    for t, rot, dz in (
        (0.0, (0.0, -0.04, 0.0), 0.0),
        (0.42, (-0.03, -0.10, 0.0), -0.8),
        (0.58, (-0.12, -0.42, -0.05), -8.5),
        (0.74, (-0.28, -1.10, -0.14), -29.0),
        (0.95, (-0.36, -1.44, -0.20), -49.0),
        (1.0, (-0.37, -1.46, -0.21), -51.0),
    ):
        f = max(1, min(num_frames, 1 + round(t * (num_frames - 1))))
        tb.location = (p_b0.x + dz * 0.24, p_b0.y, p_b0.z + dz)
        tb.rotation_euler = rot
        tb.keyframe_insert("location", frame=f)
        tb.keyframe_insert("rotation_euler", frame=f)
    cs.set_keyframe_interpolation(tb, "BEZIER")
    _spawn_collapse_fx(p_b0, 0.48, 0.74, Vector((-1.0, 0.25, 0.0)).normalized(), count_puffs=10, count_debris=26)

    # 3. HERO_TOWER_C: ominously tilts & shears late in the shot
    tc = hero_towers["HERO_TOWER_C"]["upper"]
    p_c0 = tc.location.copy()
    for t, rot, dz in (
        (0.0, (0.02, 0.0, 0.0), 0.0),
        (0.62, (0.06, 0.04, 0.0), -0.5),
        (0.84, (0.34, 0.22, -0.04), -12.0),
        (1.0, (0.58, 0.36, -0.08), -26.0),
    ):
        f = max(1, min(num_frames, 1 + round(t * (num_frames - 1))))
        tc.location = (p_c0.x, p_c0.y, p_c0.z + dz)
        tc.rotation_euler = rot
        tc.keyframe_insert("location", frame=f)
        tc.keyframe_insert("rotation_euler", frame=f)
    cs.set_keyframe_interpolation(tc, "BEZIER")
    _spawn_collapse_fx(p_c0, 0.68, 0.90, Vector((0.35, -0.9, 0.0)).normalized(), count_puffs=6, count_debris=14)


def _build_fires_and_smoke(num_frames: int, mats: dict, col_fx: bpy.types.Collection, col_lights: bpy.types.Collection) -> None:
    """Warm orange hazard fires & dark rising smoke columns for teal-vs-orange reflection drama."""
    rng = random.Random(420)
    fire_spots = [
        (-28.0, -48.0, 14.5),
        (24.0, -64.0, 18.0),
        (52.0, -72.0, 56.0),
        (-52.0, -108.0, 22.0),
        (12.0, -135.0, 16.0),
    ]
    # Use soft warm-lit ash smoke columns + deep amber flickering firelight (ZERO glowing white mirror orbs!)
    smoke_mat = cs.make_soft_cloud_material("Scene04_FireSmoke", color_rgb=(0.28, 0.23, 0.21), opacity=0.40, noise_scale=3.4, emit_strength=0.36)
    bm_s = bmesh.new()
    bmesh.ops.create_icosphere(bm_s, subdivisions=3, radius=1.0)
    ms = bpy.data.meshes.new("Scene04_SmokeWisp")
    bm_s.to_mesh(ms)
    bm_s.free()
    for p in ms.polygons:
        p.use_smooth = True
    ms.materials.append(smoke_mat)

    for idx, pos in enumerate(fire_spots):
        # Broad warm ambient bounce (invisible in glossy mirror reflections so ZERO white spheres!)
        ld = bpy.data.lights.new(f"FireLight_{idx}", type="POINT")
        ld.color = (1.0, 0.28, 0.04)
        ld.shadow_soft_size = 6.0
        lo = bpy.data.objects.new(f"FireLight_{idx}", ld)
        lo.location = (pos[0], pos[1], pos[2] + 6.0)
        lo.visible_glossy = False
        lo.visible_camera = False
        cs.link_obj(lo, col_lights)

        # Subtle tight amber sparkle point for realistic rippled water streaks (not giant orbs!).
        gd = bpy.data.lights.new(f"FireGlint_{idx}", type="POINT")
        gd.color = (1.0, 0.26, 0.03)
        gd.shadow_soft_size = 0.75
        gd.energy = 1.6e4
        go = bpy.data.objects.new(f"FireGlint_{idx}", gd)
        go.location = (pos[0], pos[1], pos[2] + 2.5)
        go.visible_camera = False
        cs.link_obj(go, col_lights)

        # Flickering firelight energy (rich amber glow, never clipped white!)
        step = max(2, num_frames // 18)
        for f in range(1, num_frames + 1, step):
            ld.energy = rng.uniform(1.4e5, 3.2e5)
            ld.keyframe_insert("energy", frame=f)

        # 1 wispy drifting smoke plume rising from each fire zone (shadow-free!)
        so = bpy.data.objects.new(f"FireSmoke_{idx}", ms)
        so.visible_shadow = False
        so.location = (pos[0], pos[1], pos[2] + 20.0)
        so.scale = (18.0, 18.0, 26.0)
        so.keyframe_insert("location", frame=1)
        so.location = (pos[0] - 24.0, pos[1] - 46.0, pos[2] + 58.0)
        so.keyframe_insert("location", frame=num_frames)
        cs.set_keyframe_interpolation(so, "LINEAR")
        cs.link_obj(so, col_fx)


def _build_clouds_and_godrays(scene: bpy.types.Scene, num_frames: int, col_fx: bpy.types.Collection, col_lights: bpy.types.Collection) -> None:
    """Heavy slate storm cloud ceiling with real raking storm-break light beams (zero hard cone shells!)."""
    world = scene.world
    wn = world.node_tree.nodes
    wl = world.node_tree.links
    wn.clear()

    out = wn.new("ShaderNodeOutputWorld")
    bg = wn.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.78
    tc = wn.new("ShaderNodeTexCoord")
    sep = wn.new("ShaderNodeSeparateXYZ")
    wl.new(tc.outputs["Generated"], sep.inputs["Vector"])
    z_fac = cs.make_map_range(wn, wl, sep.outputs["Z"], -0.04, 0.42, 0.0, 1.0, True)
    sky = cs.make_mix_rgba(wn, wl, z_fac, (0.26, 0.32, 0.36, 1.0), (0.038, 0.060, 0.084, 1.0))

    mp_sky = wn.new("ShaderNodeMapping")
    mp_sky.inputs["Scale"].default_value = (2.6, 2.6, 10.0)
    wl.new(tc.outputs["Generated"], mp_sky.inputs["Vector"])
    sn = wn.new("ShaderNodeTexNoise")
    sn.inputs["Scale"].default_value = 3.2
    sn.inputs["Detail"].default_value = 8.0
    sn.inputs["Roughness"].default_value = 0.65
    wl.new(mp_sky.outputs["Vector"], sn.inputs["Vector"])
    elev = cs.make_map_range(wn, wl, sep.outputs["Z"], 0.01, 0.24, 0.0, 0.85, True)
    cmask = cs.make_math(wn, wl, "MULTIPLY", cs.make_map_range(wn, wl, sn.outputs["Fac"], 0.36, 0.72, 0.0, 1.0, True), elev)
    sky_out = cs.make_mix_rgba(wn, wl, cmask, sky, (0.030, 0.048, 0.064, 1.0))
    wl.new(sky_out, bg.inputs["Color"])
    wl.new(bg.outputs["Background"], out.inputs["Surface"])

    # Dramatic pale silver-gold storm-break sun raking across broken tower silhouettes.
    sun_d = bpy.data.lights.new("Scene04_StormSun", type="SUN")
    sun_d.energy = 3.6
    sun_d.color = (0.86, 0.90, 0.85)
    sun_d.angle = math.radians(2.8)
    sun_o = bpy.data.objects.new("Scene04_StormSun", sun_d)
    sun_o.rotation_euler = (math.radians(52.0), math.radians(-18.0), math.radians(138.0))
    cs.link_obj(sun_o, col_lights)

    # Focused overhead storm-break SPOT lights carving pools of light across hero collapsing towers!
    for idx, (lx, ly, lz, tx, ty, tz, energy) in enumerate((
        (-95.0, -18.0, 265.0, -46.0, -68.0, 50.0, 4.2e6),
        (115.0, -32.0, 255.0, 52.0, -74.0, 45.0, 3.8e6),
    )):
        sp_d = bpy.data.lights.new(f"StormBreakSpot_{idx}", type="SPOT")
        sp_d.energy = energy
        sp_d.color = (0.86, 0.92, 0.96)
        sp_d.spot_size = math.radians(38.0)
        sp_d.spot_blend = 0.65
        sp_d.shadow_soft_size = 18.0
        sp_o = bpy.data.objects.new(f"StormBreakSpot_{idx}", sp_d)
        sp_o.location = (lx, ly, lz)
        direction = Vector((tx, ty, tz)) - Vector((lx, ly, lz))
        sp_o.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        cs.link_obj(sp_o, col_lights)

    # High wispy slate storm clouds kept strictly well above towers/frame-120 camera line!
    rng = random.Random(434)
    cmat_high = cs.make_soft_cloud_material("Scene04_CloudHigh", color_rgb=(0.24, 0.28, 0.32), opacity=0.38, noise_scale=3.2, emit_strength=0.34)

    bm_c = bmesh.new()
    bmesh.ops.create_icosphere(bm_c, subdivisions=3, radius=1.0)
    for v in bm_c.verts:
        v.co.z *= 0.30
    mc = bpy.data.meshes.new("Scene04_CloudPuff")
    bm_c.to_mesh(mc)
    bm_c.free()
    for p in mc.polygons:
        p.use_smooth = True

    for i in range(6):
        co = bpy.data.objects.new(f"AerialCloud_{i:02d}", mc.copy())
        co.data.materials.append(cmat_high)
        co.visible_shadow = False
        x0 = rng.uniform(-280.0, 180.0)
        y0 = rng.uniform(-340.0, -140.0)
        z0 = rng.uniform(195.0, 255.0)
        co.scale = (rng.uniform(95.0, 165.0), rng.uniform(75.0, 130.0), rng.uniform(24.0, 42.0))
        co.location = (x0, y0, z0)
        co.keyframe_insert("location", frame=1)
        co.location = (x0 - rng.uniform(35.0, 85.0), y0 - rng.uniform(45.0, 95.0), z0)
        co.keyframe_insert("location", frame=num_frames)
        cs.set_keyframe_interpolation(co, "LINEAR")
        cs.link_obj(co, col_fx)


def build_scene(config: dict, num_frames: int, fps: int, assets_dir: str, preview: bool = False) -> None:
    """Build Scene 04 (35-45s): Sweeping aerial destruction over the flooded ruined city."""
    _ = (config, fps, assets_dir)
    scene = cs.reset_scene_contents()
    num_frames = max(2, int(num_frames))

    mats = cs.build_city_materials(fog_color=(0.14, 0.18, 0.22, 1.0), fog_start=110.0, fog_end=860.0, fog_max=0.88)
    city_refs = cs.build_coastal_environment(mats, ruined=True, include_pier=False, include_cars=False, include_trees=False, seed=777)

    col_fx = cs.get_or_create_collection("Scene04_FX")
    col_lights = cs.get_or_create_collection("Scene04_Lights")

    _build_floodwater(num_frames, col_fx)
    _animate_tower_collapses(num_frames, city_refs["hero_towers"], mats["Debris"], col_fx)
    _build_fires_and_smoke(num_frames, mats, col_fx, col_lights)
    _build_clouds_and_godrays(scene, num_frames, col_fx, col_lights)

    # Sweeping helicopter/drone shot over flooded bay & collapsing towers, staying outside footprints/smoke & lifting cleanly skyward -> Scene 05!
    cam_obj, tgt_obj = cs.make_camera(
        "Scene04_Camera",
        location=(138.0, 148.0, 128.0),
        target=(-18.0, -56.0, 56.0),
        lens_mm=24.0,
        col=col_lights,
    )
    cam_keys = [
        (0.0, (138.0, 148.0, 128.0), (-18.0, -56.0, 56.0)),
        (0.42, (86.0, 108.0, 114.0), (-22.0, -68.0, 52.0)),
        (0.74, (12.0, 84.0, 112.0), (24.0, -74.0, 58.0)),
        (1.0, (-42.0, 78.0, 174.0), (-16.0, -120.0, 188.0)),  # Cleanly above spires & dust plumes -> Scene 05!
    ]
    for t, loc, tgt in cam_keys:
        f = max(1, min(num_frames, 1 + round(t * (num_frames - 1))))
        cam_obj.location = loc
        cam_obj.keyframe_insert("location", frame=f)
        tgt_obj.location = tgt
        tgt_obj.keyframe_insert("location", frame=f)
    cs.set_keyframe_interpolation(cam_obj, "BEZIER")
    cs.set_keyframe_interpolation(tgt_obj, "BEZIER")

    # Subtle aerial turbulence + slight shock jolt during Tower A (0.25) & Tower B (0.66) falls.
    def _loc_amp(t: float) -> float:
        j1 = math.exp(-((t - 0.28) / 0.08) ** 2)
        j2 = math.exp(-((t - 0.68) / 0.08) ** 2)
        return 0.22 + 0.45 * (j1 + j2)

    def _rot_amp(t: float) -> float:
        j1 = math.exp(-((t - 0.28) / 0.08) ** 2)
        j2 = math.exp(-((t - 0.68) / 0.08) ** 2)
        return 0.004 + 0.012 * (j1 + j2)

    cs.add_procedural_shake(cam_obj, num_frames, _loc_amp, _rot_amp, seed=404)

    if scene.render.engine == "CYCLES":
        scene.cycles.transparent_max_bounces = 64
        scene.cycles.max_bounces = 6
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 3
        scene.cycles.transmission_bounces = 2
    if preview:
        scene.render.use_motion_blur = False
