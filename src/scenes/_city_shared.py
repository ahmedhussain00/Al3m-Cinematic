"""Shared procedural coastal metropolis builder, shaders, and animation helpers.

Used by scene_02_city.py, scene_03_waves.py, and scene_04_aerial.py so the
waterfront skyline, hero skyscrapers, seawall, pier, suspension bridge, cars,
trees, streetlights, and atmospheric materials remain visually continuous
across the entire coastal sequence of "Earth: The Final Rotation".

Blender 4.0 - 4.3 compatible. Zero external textures, zero text/logos/HUD.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector


# ---------------------------------------------------------------------------
# Master Spatial Constants (1 unit = 1 meter, Z up)
# Ocean: +Y (y > 22). Coastline seawall: y = 0..22. Boulevard: y = -32..0.
# City skyline: -Y (y < -36). Ground deck elevation: z = 4.2 m.
# ---------------------------------------------------------------------------
DECK_Z = 4.2
ROAD_Y_MIN = -32.0
ROAD_Y_MAX = 0.0
PROMENADE_Y_MAX = 22.0
MEAN_SEA_Z = 0.0

HERO_TOWER_SPECS = {
    "HERO_TOWER_A": {
        "pos": (-46.0, -68.0, DECK_Z),
        "sx": 24.0,
        "sy": 24.0,
        "height": 148.0,
        "spire": 28.0,
        "style": "chamfer_glass",
        "seed": 101,
        "shear_z": 68.0,
    },
    "HERO_TOWER_B": {
        "pos": (52.0, -74.0, DECK_Z),
        "sx": 26.0,
        "sy": 20.0,
        "height": 132.0,
        "spire": 22.0,
        "style": "stepped_fin",
        "seed": 202,
        "shear_z": 58.0,
    },
    "HERO_TOWER_C": {
        "pos": (-14.0, -142.0, DECK_Z),
        "sx": 22.0,
        "sy": 22.0,
        "height": 118.0,
        "spire": 16.0,
        "style": "brutalist_core",
        "seed": 303,
        "shear_z": 50.0,
    },
}


# ---------------------------------------------------------------------------
# Scene Cleanup & Blender 4.x Compatibility Helpers
# ---------------------------------------------------------------------------
def reset_scene_contents() -> bpy.types.Scene:
    """Remove all objects and orphan datablocks without wiping render settings."""
    scene = bpy.context.scene

    # Strip any tagged handlers from previous builds in the same process.
    for handler_list in (bpy.app.handlers.frame_change_pre, bpy.app.handlers.frame_change_post):
        for h in list(handler_list):
            if getattr(h, "_al3m_tag", None) == "city_ocean":
                handler_list.remove(h)

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for col in list(bpy.data.collections):
        bpy.data.collections.remove(col, do_unlink=True)
    for block_store in (
        bpy.data.meshes,
        bpy.data.materials,
        bpy.data.lights,
        bpy.data.cameras,
        bpy.data.curves,
        bpy.data.actions,
        bpy.data.node_groups,
        bpy.data.particles,
        bpy.data.shape_keys if hasattr(bpy.data, "shape_keys") else (),
    ):
        for block in list(block_store):
            try:
                if block.users == 0:
                    block_store.remove(block, do_unlink=True)
            except Exception:
                pass

    # Reset world to clean state.
    if scene.world is None:
        scene.world = bpy.data.worlds.new("CityWorld")
    scene.world.use_nodes = True
    return scene


def get_or_create_collection(name: str, parent: Optional[bpy.types.Collection] = None) -> bpy.types.Collection:
    if name in bpy.data.collections:
        return bpy.data.collections[name]
    col = bpy.data.collections.new(name)
    if parent is None:
        bpy.context.scene.collection.children.link(col)
    else:
        parent.children.link(col)
    return col


def link_obj(obj: bpy.types.Object, col: Optional[bpy.types.Collection] = None) -> bpy.types.Object:
    target = col if col is not None else bpy.context.scene.collection
    if obj.name not in target.objects:
        target.objects.link(obj)
    return obj


def set_bsdf_input(bsdf: bpy.types.Node, names: Sequence[str], value) -> bool:
    """Safely set a Principled BSDF socket across Blender 3.x / 4.x naming."""
    for name in names:
        sock = bsdf.inputs.get(name)
        if sock is not None:
            sock.default_value = value
            return True
    return False


def get_bsdf_socket(bsdf: bpy.types.Node, names: Sequence[str]):
    for name in names:
        sock = bsdf.inputs.get(name)
        if sock is not None:
            return sock
    return None


def make_mix_rgba(nodes, links, fac, col_a, col_b, blend_type: str = "MIX"):
    """Blender 3.4 - 4.3 safe RGBA color mix node."""
    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = blend_type
    mix.clamp_factor = True
    if hasattr(fac, "node"):
        links.new(fac, mix.inputs[0])
    else:
        mix.inputs[0].default_value = float(fac)
    if hasattr(col_a, "node"):
        links.new(col_a, mix.inputs[6])
    else:
        mix.inputs[6].default_value = col_a
    if hasattr(col_b, "node"):
        links.new(col_b, mix.inputs[7])
    else:
        mix.inputs[7].default_value = col_b
    return mix.outputs[2]


def make_math(nodes, links, op: str, a, b=None, clamp: bool = False):
    n = nodes.new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = clamp
    if hasattr(a, "node"):
        links.new(a, n.inputs[0])
    else:
        n.inputs[0].default_value = float(a)
    if b is not None:
        if hasattr(b, "node"):
            links.new(b, n.inputs[1])
        else:
            n.inputs[1].default_value = float(b)
    return n.outputs[0]


def make_map_range(nodes, links, val, from_min, from_max, to_min, to_max, clamp: bool = True):
    mr = nodes.new("ShaderNodeMapRange")
    mr.clamp = clamp
    if hasattr(val, "node"):
        links.new(val, mr.inputs["Value"])
    else:
        mr.inputs["Value"].default_value = float(val)
    mr.inputs["From Min"].default_value = float(from_min)
    mr.inputs["From Max"].default_value = float(from_max)
    mr.inputs["To Min"].default_value = float(to_min)
    mr.inputs["To Max"].default_value = float(to_max)
    return mr.outputs["Result"]


def attach_depth_haze(
    nodes,
    links,
    shader_socket,
    output_node: bpy.types.Node,
    fog_color: Tuple[float, float, float, float] = (0.14, 0.21, 0.26, 1.0),
    start_dist: float = 95.0,
    end_dist: float = 980.0,
    max_factor: float = 0.88,
    name_prefix: str = "Haze",
):
    """Fast CPU-zero-noise aerial perspective via Camera Data View Z Depth."""
    cam_data = nodes.new("ShaderNodeCameraData")
    cam_data.name = f"{name_prefix}_CamData"
    mr = nodes.new("ShaderNodeMapRange")
    mr.name = f"{name_prefix}_Range"
    mr.clamp = True
    mr.inputs["From Min"].default_value = start_dist
    mr.inputs["From Max"].default_value = end_dist
    mr.inputs["To Min"].default_value = 0.0
    mr.inputs["To Max"].default_value = max_factor
    links.new(cam_data.outputs["View Z Depth"], mr.inputs["Value"])

    # Slight power curve so near objects stay crisp and distant towers fade smoothly.
    pwr = nodes.new("ShaderNodeMath")
    pwr.operation = "POWER"
    pwr.use_clamp = True
    pwr.inputs[1].default_value = 1.25
    links.new(mr.outputs["Result"], pwr.inputs[0])

    fog_emit = nodes.new("ShaderNodeEmission")
    fog_emit.name = f"{name_prefix}_Emit"
    fog_emit.inputs["Color"].default_value = fog_color
    fog_emit.inputs["Strength"].default_value = 1.0

    mix_s = nodes.new("ShaderNodeMixShader")
    mix_s.name = f"{name_prefix}_Mix"
    links.new(pwr.outputs["Value"], mix_s.inputs["Fac"])
    links.new(shader_socket, mix_s.inputs[1])
    links.new(fog_emit.outputs["Emission"], mix_s.inputs[2])
    links.new(mix_s.outputs["Shader"], output_node.inputs["Surface"])
    return fog_emit, mr


def update_materials_haze(
    materials: Sequence[bpy.types.Material],
    frame: int,
    fog_color: Tuple[float, float, float, float],
    start_dist: float,
    end_dist: float,
    max_factor: float = 0.88,
    strength: float = 1.0,
) -> None:
    """Keyframe atmospheric depth haze consistently across all scene materials."""
    for mat in materials:
        if not mat or not mat.use_nodes:
            continue
        nt = mat.node_tree
        emit = nt.nodes.get("Haze_Emit")
        mr = nt.nodes.get("Haze_Range")
        if emit is not None:
            emit.inputs["Color"].default_value = fog_color
            emit.inputs["Color"].keyframe_insert(data_path="default_value", frame=frame)
            emit.inputs["Strength"].default_value = strength
            emit.inputs["Strength"].keyframe_insert(data_path="default_value", frame=frame)
        if mr is not None:
            mr.inputs["From Min"].default_value = start_dist
            mr.inputs["From Min"].keyframe_insert(data_path="default_value", frame=frame)
            mr.inputs["From Max"].default_value = end_dist
            mr.inputs["From Max"].keyframe_insert(data_path="default_value", frame=frame)
            mr.inputs["To Max"].default_value = max_factor
            mr.inputs["To Max"].keyframe_insert(data_path="default_value", frame=frame)


def set_keyframe_interpolation(obj_or_data, interp: str = "BEZIER") -> None:
    anim = getattr(obj_or_data, "animation_data", None)
    if anim is None or anim.action is None:
        return
    for fc in anim.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = interp
            if interp == "BEZIER":
                kp.handle_left_type = "AUTO_CLAMPED"
                kp.handle_right_type = "AUTO_CLAMPED"


def make_camera(
    name: str,
    location: Sequence[float],
    target: Sequence[float],
    lens_mm: float = 28.0,
    clip_start: float = 0.25,
    clip_end: float = 5000.0,
    col: Optional[bpy.types.Collection] = None,
) -> Tuple[bpy.types.Object, bpy.types.Object]:
    cam_data = bpy.data.cameras.new(name)
    cam_data.lens = lens_mm
    cam_data.sensor_width = 36.0
    cam_data.clip_start = clip_start
    cam_data.clip_end = clip_end
    cam_obj = bpy.data.objects.new(name, cam_data)
    cam_obj.location = Vector(location)
    link_obj(cam_obj, col)

    tgt = bpy.data.objects.new(f"{name}_Target", None)
    tgt.empty_display_type = "PLAIN_AXES"
    tgt.empty_display_size = 1.0
    tgt.location = Vector(target)
    link_obj(tgt, col)

    c = cam_obj.constraints.new(type="TRACK_TO")
    c.target = tgt
    c.track_axis = "TRACK_NEGATIVE_Z"
    c.up_axis = "UP_Y"

    bpy.context.scene.camera = cam_obj
    return cam_obj, tgt


def add_procedural_shake(
    cam_obj: bpy.types.Object,
    num_frames: int,
    loc_amp_fn,
    rot_amp_fn,
    seed: int = 42,
) -> None:
    """Apply subtle deterministic camera buffeting using a dedicated delta keyframe pass."""
    rng = random.Random(seed)
    # Build smooth sum-of-sines components for organic wind/impact shake (no jittery strobe).
    freqs = [rng.uniform(0.35, 1.4) for _ in range(9)]
    phases = [rng.uniform(0.0, math.tau) for _ in range(9)]

    step = 2 if num_frames > 160 else 1
    for f in range(1, num_frames + 1, step):
        t = (f - 1) / max(1, num_frames - 1)
        la = float(loc_amp_fn(t))
        ra = float(rot_amp_fn(t))
        # High-frequency jitter layered smoothly.
        sx = math.sin(f * freqs[0] + phases[0]) * 0.6 + math.sin(f * freqs[3] * 1.9 + phases[3]) * 0.4
        sy = math.sin(f * freqs[1] + phases[1]) * 0.6 + math.sin(f * freqs[4] * 1.7 + phases[4]) * 0.4
        sz = math.sin(f * freqs[2] + phases[2]) * 0.6 + math.sin(f * freqs[5] * 2.1 + phases[5]) * 0.4
        rx = math.sin(f * freqs[6] + phases[6])
        ry = math.sin(f * freqs[7] + phases[7])
        rz = math.sin(f * freqs[8] + phases[8])

        cam_obj.delta_location = (sx * la, sy * la, sz * la)
        cam_obj.delta_rotation_euler = (rx * ra, ry * ra, rz * ra)
        cam_obj.keyframe_insert(data_path="delta_location", frame=f)
        cam_obj.keyframe_insert(data_path="delta_rotation_euler", frame=f)


# ---------------------------------------------------------------------------
# Procedural City Materials (Fast, Zero-Noise, High-Contrast PBR)
# ---------------------------------------------------------------------------
def build_city_materials(
    fog_color: Tuple[float, float, float, float] = (0.14, 0.21, 0.26, 1.0),
    fog_start: float = 95.0,
    fog_end: float = 980.0,
    fog_max: float = 0.85,
) -> Dict[str, bpy.types.Material]:
    """Create shared coastal city PBR materials with aerial depth haze."""
    mats: Dict[str, bpy.types.Material] = {}

    def _new_mat(name: str):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        return mat, nt, nt.nodes, nt.links, bsdf, out

    # 1. Architectural Curtain-Wall Glass (sleek modern office grid + subtle interior glow)
    for variant, base_tint, emit_thresh, warm_tint, cool_tint, emit_str in (
        ("GlassDark", (0.022, 0.044, 0.062, 1.0), 0.78, (1.0, 0.64, 0.28, 1.0), (0.64, 0.84, 1.0, 1.0), 2.4),
        ("GlassTeal", (0.016, 0.040, 0.056, 1.0), 0.74, (1.0, 0.60, 0.24, 1.0), (0.56, 0.78, 1.0, 1.0), 2.8),
        ("GlassBronze", (0.042, 0.038, 0.034, 1.0), 0.75, (1.0, 0.70, 0.34, 1.0), (0.82, 0.88, 1.0, 1.0), 3.0),
        ("GlassRuined", (0.014, 0.020, 0.024, 1.0), 0.91, (1.0, 0.38, 0.10, 1.0), (0.35, 0.48, 0.58, 1.0), 2.2),
    ):
        mat, nt, nodes, links, bsdf, out = _new_mat(f"City_{variant}")
        tc = nodes.new("ShaderNodeTexCoord")

        # Object coords on X+Y / Z -> sleek ~2.2m wide x 3.2m tall modern glass bays.
        sep = nodes.new("ShaderNodeSeparateXYZ")
        links.new(tc.outputs["Object"], sep.inputs["Vector"])
        xy_sum = make_math(nodes, links, "ADD", sep.outputs["X"], sep.outputs["Y"])
        comb = nodes.new("ShaderNodeCombineXYZ")
        links.new(xy_sum, comb.inputs["X"])
        links.new(sep.outputs["Z"], comb.inputs["Y"])

        # Brick grid defines crisp mullions & thicker horizontal floor slabs.
        brick = nodes.new("ShaderNodeTexBrick")
        brick.offset = 0.0
        brick.inputs["Scale"].default_value = 0.48
        brick.inputs["Mortar Size"].default_value = 0.065
        brick.inputs["Mortar Smooth"].default_value = 0.015
        brick.inputs["Bias"].default_value = -0.35
        brick.inputs["Brick Width"].default_value = 1.15
        brick.inputs["Row Height"].default_value = 1.55
        brick.inputs["Color1"].default_value = (0.0, 0.0, 0.0, 1.0)
        brick.inputs["Color2"].default_value = (0.35, 0.35, 0.35, 1.0)
        brick.inputs["Mortar"].default_value = (1.0, 1.0, 1.0, 1.0)
        links.new(comb.outputs["Vector"], brick.inputs["Vector"])

        # Stretch Voronoi identically to Brick cell size so per-pane IDs align tightly!
        mp_v = nodes.new("ShaderNodeMapping")
        mp_v.inputs["Scale"].default_value = (0.48 / 1.15, 0.48 / 1.55, 1.0)
        links.new(comb.outputs["Vector"], mp_v.inputs["Vector"])

        vor = nodes.new("ShaderNodeTexVoronoi")
        vor.feature = "F1"
        vor.inputs["Scale"].default_value = 1.0
        vor.inputs["Randomness"].default_value = 0.0
        links.new(mp_v.outputs["Vector"], vor.inputs["Vector"])

        sep_v = nodes.new("ShaderNodeSeparateColor")
        sep_v.mode = "RGB"
        links.new(vor.outputs["Color"], sep_v.inputs["Color"])

        # Mask out mullions (where brick Fac is high mortar = 0, glass pane = 1)
        pane_mask = make_map_range(nodes, links, brick.outputs["Fac"], 0.12, 0.50, 1.0, 0.0, True)

        # Occasional lit office clusters (horizontal floor banding for realistic towers!)
        floor_n = nodes.new("ShaderNodeTexNoise")
        floor_n.inputs["Scale"].default_value = 0.11
        floor_n.inputs["Detail"].default_value = 2.0
        links.new(tc.outputs["Object"], floor_n.inputs["Vector"])
        occ = make_map_range(nodes, links, floor_n.outputs["Fac"], 0.42, 0.68, 0.08, 1.0, True)
        lit_cell = make_map_range(nodes, links, sep_v.outputs["Red"], emit_thresh, emit_thresh + 0.05, 0.0, 1.0, True)
        lit_final = make_math(nodes, links, "MULTIPLY", make_math(nodes, links, "MULTIPLY", lit_cell, pane_mask), occ)

        # Warm amber vs cool fluorescent office interior glow.
        wc_fac = make_map_range(nodes, links, sep_v.outputs["Green"], 0.35, 0.65, 0.0, 1.0, True)
        win_col = make_mix_rgba(nodes, links, wc_fac, warm_tint, cool_tint)

        frame_col = (0.025, 0.028, 0.032, 1.0)
        glass_var = make_mix_rgba(
            nodes,
            links,
            make_map_range(nodes, links, sep_v.outputs["Blue"], 0.0, 1.0, 0.0, 0.28),
            base_tint,
            (base_tint[0] * 1.65, base_tint[1] * 1.85, base_tint[2] * 2.05, 1.0),
        )
        final_col = make_mix_rgba(nodes, links, pane_mask, frame_col, glass_var)

        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.055 if variant != "GlassRuined" else 0.22
        bump.inputs["Distance"].default_value = 0.04
        links.new(sep_v.outputs["Blue"], bump.inputs["Height"])

        r_final = make_map_range(nodes, links, pane_mask, 0.0, 1.0, 0.45, 0.055)

        links.new(final_col, bsdf.inputs["Base Color"])
        set_bsdf_input(bsdf, ("Metallic",), 0.24 if variant != "GlassRuined" else 0.30)
        links.new(r_final, bsdf.inputs["Roughness"])
        set_bsdf_input(bsdf, ("Specular IOR Level", "Specular"), 0.94)
        set_bsdf_input(bsdf, ("Coat Weight", "Clearcoat"), 1.0)
        set_bsdf_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.025)
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

        emit_col_sock = get_bsdf_socket(bsdf, ("Emission Color", "Emission"))
        emit_str_sock = get_bsdf_socket(bsdf, ("Emission Strength",))
        if emit_col_sock is not None:
            links.new(win_col, emit_col_sock)
        if emit_str_sock is not None:
            mult_emit = nodes.new("ShaderNodeMath")
            mult_emit.name = "CityWindowEmitMult"
            mult_emit.operation = "MULTIPLY"
            mult_emit.inputs[1].default_value = emit_str
            links.new(lit_final, mult_emit.inputs[0])
            links.new(mult_emit.outputs["Value"], emit_str_sock)

        attach_depth_haze(nodes, links, bsdf.outputs["BSDF"], out, fog_color, fog_start, fog_end, fog_max)
        mats[variant] = mat

    # 2. Weathered Concrete (seawall, podiums, brutalist cores, pier pilings, bridge pylons)
    for cname, col_a, col_b, r_low, r_high, bump_s in (
        ("Concrete", (0.068, 0.075, 0.084, 1.0), (0.145, 0.155, 0.165, 1.0), 0.24, 0.56, 0.36),
        ("ConcreteWet", (0.045, 0.052, 0.060, 1.0), (0.105, 0.115, 0.125, 1.0), 0.12, 0.38, 0.40),
        ("ConcreteDark", (0.042, 0.048, 0.056, 1.0), (0.095, 0.102, 0.112, 1.0), 0.34, 0.68, 0.44),
    ):
        mat, nt, nodes, links, bsdf, out = _new_mat(f"City_{cname}")
        tc = nodes.new("ShaderNodeTexCoord")
        n1 = nodes.new("ShaderNodeTexNoise")
        n1.inputs["Scale"].default_value = 0.18
        n1.inputs["Detail"].default_value = 7.0
        n1.inputs["Roughness"].default_value = 0.62
        links.new(tc.outputs["Object"], n1.inputs["Vector"])

        n2 = nodes.new("ShaderNodeTexNoise")
        n2.inputs["Scale"].default_value = 1.4
        n2.inputs["Detail"].default_value = 4.0
        links.new(tc.outputs["Object"], n2.inputs["Vector"])

        col = make_mix_rgba(nodes, links, make_map_range(nodes, links, n1.outputs["Fac"], 0.28, 0.72, 0.0, 1.0), col_a, col_b)
        links.new(col, bsdf.inputs["Base Color"])
        links.new(make_map_range(nodes, links, n2.outputs["Fac"], 0.2, 0.8, r_low, r_high), bsdf.inputs["Roughness"])
        set_bsdf_input(bsdf, ("Coat Weight", "Clearcoat"), 0.55 if cname == "ConcreteWet" else 0.15)
        set_bsdf_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.12 if cname == "ConcreteWet" else 0.35)

        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = bump_s
        bump.inputs["Distance"].default_value = 0.12
        links.new(n1.outputs["Fac"], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

        attach_depth_haze(nodes, links, bsdf.outputs["BSDF"], out, fog_color, fog_start, fog_end, fog_max)
        mats[cname] = mat

    # 3. Wet Dark Asphalt with Mirror Puddles
    mat, nt, nodes, links, bsdf, out = _new_mat("City_WetAsphalt")
    tc = nodes.new("ShaderNodeTexCoord")
    puddle_n = nodes.new("ShaderNodeTexNoise")
    puddle_n.inputs["Scale"].default_value = 0.085
    puddle_n.inputs["Detail"].default_value = 5.0
    puddle_n.inputs["Roughness"].default_value = 0.55
    links.new(tc.outputs["Object"], puddle_n.inputs["Vector"])

    grain_n = nodes.new("ShaderNodeTexNoise")
    grain_n.inputs["Scale"].default_value = 6.5
    grain_n.inputs["Detail"].default_value = 6.0
    links.new(tc.outputs["Object"], grain_n.inputs["Vector"])

    puddle_mask = make_map_range(nodes, links, puddle_n.outputs["Fac"], 0.44, 0.56, 0.0, 1.0, True)
    col = make_mix_rgba(nodes, links, puddle_mask, (0.048, 0.050, 0.055, 1.0), (0.018, 0.021, 0.026, 1.0))
    links.new(col, bsdf.inputs["Base Color"])
    rough = make_map_range(nodes, links, puddle_mask, 0.0, 1.0, 0.42, 0.032, True)
    links.new(rough, bsdf.inputs["Roughness"])
    set_bsdf_input(bsdf, ("Specular IOR Level", "Specular"), 0.85)
    set_bsdf_input(bsdf, ("Coat Weight", "Clearcoat"), 0.9)
    set_bsdf_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.04)

    # Suppress aggregate bump inside puddles.
    bump_amt = make_math(nodes, links, "MULTIPLY", make_map_range(nodes, links, puddle_mask, 0.0, 1.0, 1.0, 0.05), 0.22)
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.02
    links.new(bump_amt, bump.inputs["Strength"])
    links.new(grain_n.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    attach_depth_haze(nodes, links, bsdf.outputs["BSDF"], out, fog_color, fog_start, fog_end, fog_max)
    mats["WetAsphalt"] = mat

    # 4. Brushed Dark Steel (bridge cables, light poles, tower mullions, antennas, railings)
    mat, nt, nodes, links, bsdf, out = _new_mat("City_Steel")
    bsdf.inputs["Base Color"].default_value = (0.14, 0.16, 0.18, 1.0)
    set_bsdf_input(bsdf, ("Metallic",), 0.88)
    bsdf.inputs["Roughness"].default_value = 0.28
    attach_depth_haze(nodes, links, bsdf.outputs["BSDF"], out, fog_color, fog_start, fog_end, fog_max)
    mats["Steel"] = mat

    # 5. Lane Paint Stripe (pure geometric dashes, no text)
    mat, nt, nodes, links, bsdf, out = _new_mat("City_RoadStripe")
    bsdf.inputs["Base Color"].default_value = (0.68, 0.62, 0.44, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.22
    set_bsdf_input(bsdf, ("Coat Weight", "Clearcoat"), 0.7)
    attach_depth_haze(nodes, links, bsdf.outputs["BSDF"], out, fog_color, fog_start, fog_end, fog_max)
    mats["RoadStripe"] = mat

    # 6. Emissives: Streetlight Amber, Aviation Red Beacon, Car Head/Tail Lights, Fire Glow
    for ename, color, strength in (
        ("StreetAmber", (1.0, 0.64, 0.24, 1.0), 18.0),
        ("BeaconRed", (1.0, 0.10, 0.06, 1.0), 22.0),
        ("CarHead", (1.0, 0.92, 0.78, 1.0), 16.0),
        ("CarTail", (1.0, 0.09, 0.05, 1.0), 12.0),
        ("FireGlow", (1.0, 0.34, 0.06, 1.0), 28.0),
    ):
        mat, nt, nodes, links, bsdf, out = _new_mat(f"City_{ename}")
        emit = nodes.new("ShaderNodeEmission")
        emit.name = "CityEmit"
        emit.inputs["Color"].default_value = color
        emit.inputs["Strength"].default_value = strength
        attach_depth_haze(nodes, links, emit.outputs["Emission"], out, fog_color, fog_start, fog_end, fog_max * 0.7)
        mats[ename] = mat

    # 7. Car Bodies (glossy dark metallic silhouettes)
    for cname, col in (
        ("CarDark", (0.04, 0.05, 0.07, 1.0)),
        ("CarSilver", (0.28, 0.31, 0.34, 1.0)),
        ("CarCrimson", (0.24, 0.045, 0.045, 1.0)),
    ):
        mat, nt, nodes, links, bsdf, out = _new_mat(f"City_{cname}")
        bsdf.inputs["Base Color"].default_value = col
        set_bsdf_input(bsdf, ("Metallic",), 0.78)
        bsdf.inputs["Roughness"].default_value = 0.16
        set_bsdf_input(bsdf, ("Coat Weight", "Clearcoat"), 1.0)
        set_bsdf_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.03)
        attach_depth_haze(nodes, links, bsdf.outputs["BSDF"], out, fog_color, fog_start, fog_end, fog_max)
        mats[cname] = mat

    # 8. Coastal Palm Trunk & Fronds
    mat, nt, nodes, links, bsdf, out = _new_mat("City_Bark")
    bsdf.inputs["Base Color"].default_value = (0.14, 0.11, 0.08, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.85
    attach_depth_haze(nodes, links, bsdf.outputs["BSDF"], out, fog_color, fog_start, fog_end, fog_max)
    mats["Bark"] = mat

    mat, nt, nodes, links, bsdf, out = _new_mat("City_PalmLeaf")
    bsdf.inputs["Base Color"].default_value = (0.08, 0.16, 0.09, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.42
    set_bsdf_input(bsdf, ("Subsurface Weight", "Subsurface"), 0.22)
    attach_depth_haze(nodes, links, bsdf.outputs["BSDF"], out, fog_color, fog_start, fog_end, fog_max)
    mats["PalmLeaf"] = mat

    # 9. Broken Debris / Concrete Chunks
    mat, nt, nodes, links, bsdf, out = _new_mat("City_Debris")
    tc = nodes.new("ShaderNodeTexCoord")
    dn = nodes.new("ShaderNodeTexNoise")
    dn.inputs["Scale"].default_value = 0.9
    dn.inputs["Detail"].default_value = 6.0
    links.new(tc.outputs["Object"], dn.inputs["Vector"])
    dcol = make_mix_rgba(nodes, links, dn.outputs["Fac"], (0.08, 0.09, 0.10, 1.0), (0.28, 0.27, 0.25, 1.0))
    links.new(dcol, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.72
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.5
    links.new(dn.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    attach_depth_haze(nodes, links, bsdf.outputs["BSDF"], out, fog_color, fog_start, fog_end, fog_max)
    mats["Debris"] = mat

    return mats


# ---------------------------------------------------------------------------
# Fast BMesh Geometry Builders
# ---------------------------------------------------------------------------
def _add_box(bm: bmesh.types.BMesh, center: Sequence[float], size: Sequence[float], mat_idx: int = 0) -> None:
    mat = Matrix.Translation(Vector(center)) @ Matrix.Diagonal((size[0], size[1], size[2], 1.0))
    res = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    verts = set(res["verts"])
    for f in bm.faces:
        if all(v in verts for v in f.verts):
            f.material_index = mat_idx


def _build_tower_mesh(
    name: str,
    sx: float,
    sy: float,
    height: float,
    spire: float,
    style: str,
    seed: int,
    mats: Dict[str, bpy.types.Material],
    glass_key: str = "GlassTeal",
    z_base: float = 0.0,
) -> bpy.types.Mesh:
    """Build a detailed architectural tower mesh with chamfered corners, fins, spandrels, penthouse, antennas."""
    rng = random.Random(seed)
    bm = bmesh.new()

    # Material slots: 0=Glass, 1=Concrete, 2=Steel, 3=BeaconRed
    # Podium base (lower 12-18% slightly wider)
    pod_h = min(18.0, height * 0.16)
    _add_box(bm, (0, 0, z_base + pod_h * 0.5), (sx * 1.12, sy * 1.12, pod_h), mat_idx=1)

    # Main shaft
    shaft_h = max(8.0, height - pod_h)
    shaft_bm = bmesh.new()
    bmesh.ops.create_cube(
        shaft_bm,
        size=1.0,
        matrix=Matrix.Translation((0, 0, z_base + pod_h + shaft_h * 0.5)) @ Matrix.Diagonal((sx, sy, shaft_h, 1.0)),
    )
    if style == "chamfer_glass":
        vertical_edges = [e for e in shaft_bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) > shaft_h * 0.5]
        bmesh.ops.bevel(
            shaft_bm,
            geom=vertical_edges,
            offset=min(sx, sy) * 0.12,
            segments=2,
            affect="EDGES",
            clamp_overlap=True,
        )
    for f in shaft_bm.faces:
        f.material_index = 0
    # Copy shaft_bm into bm
    vert_map = {v.index: bm.verts.new(v.co) for v in shaft_bm.verts}
    for f in shaft_bm.faces:
        nf = bm.faces.new([vert_map[v.index] for v in f.verts])
        nf.material_index = 0
    shaft_bm.free()

    # Architectural corner fins & horizontal mechanical bands
    fin_w = max(0.7, min(sx, sy) * 0.045)
    for cx in (-0.5, 0.5):
        for cy in (-0.5, 0.5):
            _add_box(
                bm,
                (cx * sx * 0.98, cy * sy * 0.98, z_base + pod_h + shaft_h * 0.5),
                (fin_w, fin_w, shaft_h),
                mat_idx=2 if style != "brutalist_core" else 1,
            )

    if style == "stepped_fin":
        # Vertical blade fins along broad facades
        for k in (-0.28, 0.0, 0.28):
            _add_box(bm, (k * sx, sy * 0.51, z_base + pod_h + shaft_h * 0.52), (0.65, 0.9, shaft_h * 0.94), mat_idx=2)
            _add_box(bm, (k * sx, -sy * 0.51, z_base + pod_h + shaft_h * 0.52), (0.65, 0.9, shaft_h * 0.94), mat_idx=2)

    # Mechanical spandrel bands every ~28 m
    n_bands = max(1, int(shaft_h // 28.0))
    for i in range(1, n_bands + 1):
        bz = z_base + pod_h + i * (shaft_h / (n_bands + 1))
        _add_box(bm, (0, 0, bz), (sx * 1.03, sy * 1.03, 1.9), mat_idx=1)

    # Stepped crown / parapet / penthouse
    crown_h = min(14.0, height * 0.11)
    top_z = z_base + height
    _add_box(bm, (0, 0, top_z - 0.6), (sx * 1.04, sy * 1.04, 1.4), mat_idx=1)
    _add_box(bm, (0, 0, top_z + crown_h * 0.45), (sx * 0.68, sy * 0.68, crown_h), mat_idx=1)
    # Recessed upper glass cap
    if style in ("chamfer_glass", "stepped_fin"):
        _add_box(bm, (0, 0, top_z + crown_h * 0.95), (sx * 0.48, sy * 0.48, crown_h * 0.55), mat_idx=0)
        roof_z = top_z + crown_h * 1.22
    else:
        roof_z = top_z + crown_h * 0.9

    # Rooftop HVAC boxes
    for _ in range(rng.randint(2, 4)):
        hx = rng.uniform(-sx * 0.28, sx * 0.28)
        hy = rng.uniform(-sy * 0.28, sy * 0.28)
        _add_box(bm, (hx, hy, roof_z + 1.1), (rng.uniform(2.0, 4.2), rng.uniform(2.0, 3.6), rng.uniform(1.6, 2.8)), mat_idx=2)

    # Spire / communication mast + aviation red beacon
    if spire > 2.0:
        bmesh.ops.create_cone(
            bm,
            cap_ends=True,
            cap_tris=False,
            segments=8,
            radius1=0.65,
            radius2=0.12,
            depth=spire,
            matrix=Matrix.Translation((0, 0, roof_z + spire * 0.5)),
        )
        for f in bm.faces:
            if f.calc_center_median().z > roof_z + 2.5 and f.material_index == 0:
                f.material_index = 2
        _add_box(bm, (0, 0, roof_z + spire + 0.45), (0.95, 0.95, 0.95), mat_idx=3)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = False

    mesh.materials.append(mats[glass_key])
    mesh.materials.append(mats["Concrete"])
    mesh.materials.append(mats["Steel"])
    mesh.materials.append(mats["BeaconRed"])
    return mesh


def _build_split_hero_tower(
    name: str,
    spec: dict,
    mats: Dict[str, bpy.types.Material],
    col: bpy.types.Collection,
    ruined: bool = False,
) -> Dict[str, bpy.types.Object]:
    """Build a hero skyscraper split into lower base + upper shearable section (for Scene 04 collapse)."""
    sx, sy = spec["sx"], spec["sy"]
    height = spec["height"]
    spire = spec["spire"]
    shear_z = spec["shear_z"]
    pos = Vector(spec["pos"])
    style = spec["style"]
    glass_key = "GlassRuined" if ruined else ("GlassTeal" if name.endswith("A") else ("GlassBronze" if name.endswith("B") else "GlassDark"))

    # Lower intact base (pivot at ground pos)
    bm_low = bmesh.new()
    pod_h = 16.0
    _add_box(bm_low, (0, 0, pod_h * 0.5), (sx * 1.18, sy * 1.18, pod_h), mat_idx=1)
    _add_box(bm_low, (0, 0, pod_h + (shear_z - pod_h) * 0.5), (sx, sy, shear_z - pod_h), mat_idx=0)
    # Corner fins
    for cx in (-0.5, 0.5):
        for cy in (-0.5, 0.5):
            _add_box(bm_low, (cx * sx * 0.99, cy * sy * 0.99, shear_z * 0.5), (1.3, 1.3, shear_z), mat_idx=2)
    # Bands
    for bz in (28.0, 48.0):
        if bz < shear_z - 3.0:
            _add_box(bm_low, (0, 0, bz), (sx * 1.04, sy * 1.04, 2.0), mat_idx=1)
    # Jagged exposed concrete core cap at shear line (visible during collapse)
    _add_box(bm_low, (0, 0, shear_z - 1.0), (sx * 0.72, sy * 0.72, 2.8), mat_idx=1)

    mesh_low = bpy.data.meshes.new(f"{name}_BaseMesh")
    bm_low.to_mesh(mesh_low)
    bm_low.free()
    for p in mesh_low.polygons:
        p.use_smooth = False
    for k in (glass_key, "ConcreteWet" if ruined else "Concrete", "Steel", "BeaconRed"):
        mesh_low.materials.append(mats[k])
    obj_low = bpy.data.objects.new(f"{name}_Base", mesh_low)
    obj_low.location = pos
    link_obj(obj_low, col)

    # Upper collapsing section (pivot right at the shear hinge so tipping feels heavy & physical!)
    upper_h = height - shear_z
    mesh_up = _build_tower_mesh(
        f"{name}_UpperMesh",
        sx * 0.97,
        sy * 0.97,
        upper_h,
        spire,
        style,
        spec["seed"],
        mats,
        glass_key=glass_key,
        z_base=0.0,
    )
    obj_up = bpy.data.objects.new(f"{name}_Upper", mesh_up)
    obj_up.location = Vector((pos.x, pos.y, pos.z + shear_z))
    link_obj(obj_up, col)

    return {"base": obj_low, "upper": obj_up}


def build_coastal_environment(
    mats: Dict[str, bpy.types.Material],
    ruined: bool = False,
    include_pier: bool = True,
    include_cars: bool = True,
    include_trees: bool = True,
    seed: int = 777,
) -> Dict[str, object]:
    """Build the complete continuous coastal metropolis.

    Returns dict of key references (hero_towers, streetlights, trees, pier_objs, cars, bridge_objs).
    """
    rng = random.Random(seed)
    col_ground = get_or_create_collection("City_Ground")
    col_skyline = get_or_create_collection("City_Skyline")
    col_props = get_or_create_collection("City_Props")
    col_bridge = get_or_create_collection("City_Bridge")

    # 1. Ground deck, wet asphalt boulevard, sidewalks, seawall & submerged seabed
    bm_road = bmesh.new()
    _add_box(bm_road, (0, (ROAD_Y_MIN + ROAD_Y_MAX) * 0.5, DECK_Z - 1.5), (980.0, ROAD_Y_MAX - ROAD_Y_MIN, 3.0), mat_idx=0)
    mesh_road = bpy.data.meshes.new("Boulevard_Asphalt")
    bm_road.to_mesh(mesh_road)
    bm_road.free()
    mesh_road.materials.append(mats["WetAsphalt"])
    obj_road = bpy.data.objects.new("Boulevard_Asphalt", mesh_road)
    link_obj(obj_road, col_ground)

    # Dashed geometric road stripes (pure geometry, zero text)
    bm_str = bmesh.new()
    for x in range(-380, 381, 14):
        for ly in (-22.0, -16.0, -10.0):
            _add_box(bm_str, (x, ly, DECK_Z + 0.02), (5.5, 0.24, 0.04), mat_idx=0)
    # Continuous double median
    _add_box(bm_str, (0, -16.6, DECK_Z + 0.025), (860.0, 0.20, 0.04), mat_idx=0)
    mesh_str = bpy.data.meshes.new("Road_Stripes")
    bm_str.to_mesh(mesh_str)
    bm_str.free()
    mesh_str.materials.append(mats["RoadStripe"])
    link_obj(bpy.data.objects.new("Road_Stripes", mesh_str), col_ground)

    # Concrete promenade, seawall slope, city ground slab & dark seabed
    bm_cw = bmesh.new()
    # Promenade deck (y = 0..22)
    _add_box(bm_cw, (0, 11.0, DECK_Z - 2.0), (980.0, 22.0, 4.45), mat_idx=0)
    # Low seawall parapet (y = 21.4)
    _add_box(bm_cw, (0, 21.4, DECK_Z + 0.65), (980.0, 1.3, 1.3), mat_idx=0)
    # Stepped seawall revetment facing the ocean
    for s in range(4):
        _add_box(bm_cw, (0, 22.8 + s * 1.4, DECK_Z - 1.2 - s * 1.35), (980.0, 1.7, 2.2), mat_idx=0)
    # Inland city ground slab (y = -480..-32)
    _add_box(bm_cw, (0, -256.0, DECK_Z - 1.9), (980.0, 448.0, 4.1), mat_idx=0)
    # Inland raised sidewalk (y = -36..-32)
    _add_box(bm_cw, (0, -34.0, DECK_Z + 0.12), (980.0, 4.0, 0.35), mat_idx=0)

    mesh_cw = bpy.data.meshes.new("Seawall_Promenade")
    bm_cw.to_mesh(mesh_cw)
    bm_cw.free()
    mesh_cw.materials.append(mats["ConcreteWet"])
    mesh_cw.materials.append(mats["ConcreteDark"])
    link_obj(bpy.data.objects.new("Seawall_Promenade", mesh_cw), col_ground)

    # 2. Foreground Coastal Pier (juts into ocean at x = -11..-1, y = 22..118)
    pier_objs: List[bpy.types.Object] = []
    if include_pier:
        bm_p = bmesh.new()
        _add_box(bm_p, (-6.0, 68.0, DECK_Z - 0.35), (10.5, 96.0, 0.9), mat_idx=0)
        # Side railings
        for rx in (-10.9, -1.1):
            _add_box(bm_p, (rx, 68.0, DECK_Z + 0.7), (0.28, 95.0, 0.18), mat_idx=1)
            for py in range(24, 118, 8):
                _add_box(bm_p, (rx, py, DECK_Z + 0.35), (0.26, 0.26, 1.1), mat_idx=1)
        # Heavy concrete pilings
        for py in range(28, 116, 11):
            for px in (-10.2, -1.8):
                _add_box(bm_p, (px, py, 0.2), (1.15, 1.15, 8.6), mat_idx=0)
        # Pier end pavilion frame
        _add_box(bm_p, (-6.0, 114.5, DECK_Z + 0.1), (14.5, 9.0, 1.2), mat_idx=0)
        mesh_p = bpy.data.meshes.new("Coastal_Pier")
        bm_p.to_mesh(mesh_p)
        bm_p.free()
        mesh_p.materials.append(mats["ConcreteWet"])
        mesh_p.materials.append(mats["Steel"])
        obj_pier = bpy.data.objects.new("Coastal_Pier", mesh_p)
        link_obj(obj_pier, col_props)
        pier_objs.append(obj_pier)

        # Warm bollard lights along the pier
        bm_b = bmesh.new()
        for py in range(30, 112, 16):
            for px in (-10.4, -1.6):
                _add_box(bm_b, (px, py, DECK_Z + 1.05), (0.38, 0.38, 0.55), mat_idx=0)
        mesh_b = bpy.data.meshes.new("Pier_Bollards")
        bm_b.to_mesh(mesh_b)
        bm_b.free()
        mesh_b.materials.append(mats["StreetAmber"])
        obj_b = bpy.data.objects.new("Pier_Bollards", mesh_b)
        link_obj(obj_b, col_props)
        pier_objs.append(obj_b)

    # 3. Iconic Distant Suspension Bridge spanning continuously across the bay (y = 265)
    bridge_objs: List[bpy.types.Object] = []
    bm_br = bmesh.new()
    bridge_y = 265.0
    deck_z = 26.0
    # Bridge road deck spanning well beyond frame edge (-580 .. +180)
    _add_box(bm_br, (-215.0, bridge_y, deck_z), (780.0, 14.0, 2.8), mat_idx=0)
    # Support viaduct piers on both approach spans so bridge never floats!
    for vx in (-520.0, -455.0, -395.0, -45.0, 18.0, 82.0, 145.0):
        _add_box(bm_br, (vx, bridge_y, deck_z * 0.5 - 3.0), (4.8, 9.0, deck_z + 6.0), mat_idx=0)
    # Two dramatic twin-leg H-frame pylons
    pylon_xs = (-295.0, -135.0)
    pylon_h = 108.0
    for px in pylon_xs:
        for dy in (-6.5, 6.5):
            _add_box(bm_br, (px, bridge_y + dy, pylon_h * 0.5 - 4.0), (5.5, 4.5, pylon_h + 8.0), mat_idx=0)
        for cz in (24.0, 56.0, 86.0, 102.0):
            _add_box(bm_br, (px, bridge_y, cz), (4.2, 15.0, 3.6), mat_idx=0)

    # Catenary main suspension cables & vertical suspenders anchored down onto deck
    for dy in (-6.2, 6.2):
        pts = []
        for i in range(41):
            u = i / 40.0
            x = -410.0 + u * 390.0
            if -295.0 <= x <= -135.0:
                s = (x - (-215.0)) / 80.0
                z = deck_z + 6.0 + (pylon_h - deck_z - 6.0) * (s * s)
            elif x < -295.0:
                s = max(0.0, (x - (-410.0)) / 115.0)
                z = deck_z + 2.0 + (pylon_h - deck_z - 2.0) * (s ** 1.35)
            else:
                s = max(0.0, 1.0 - (x - (-135.0)) / 115.0)
                z = deck_z + 2.0 + (pylon_h - deck_z - 2.0) * (s ** 1.35)
            pts.append(Vector((x, bridge_y + dy, z)))
        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            mid = (p0 + p1) * 0.5
            vec = p1 - p0
            length = vec.length
            quat = vec.normalized().to_track_quat("X", "Z")
            mat_seg = Matrix.Translation(mid) @ quat.to_matrix().to_4x4() @ Matrix.Diagonal((length + 0.4, 0.95, 0.95, 1.0))
            res = bmesh.ops.create_cube(bm_br, size=1.0, matrix=mat_seg)
            verts = set(res["verts"])
            for f in bm_br.faces:
                if all(v in verts for v in f.verts):
                    f.material_index = 1
            if i % 2 == 0 and p0.z > deck_z + 4.0:
                sh = p0.z - deck_z
                _add_box(bm_br, (p0.x, p0.y, deck_z + sh * 0.5), (0.35, 0.35, sh), mat_idx=1)

    mesh_br = bpy.data.meshes.new("Suspension_Bridge")
    bm_br.to_mesh(mesh_br)
    bm_br.free()
    mesh_br.materials.append(mats["ConcreteDark"])
    mesh_br.materials.append(mats["Steel"])
    obj_br = bpy.data.objects.new("Suspension_Bridge", mesh_br)
    link_obj(obj_br, col_bridge)
    bridge_objs.append(obj_br)

    # 4. Hero Collapsing Skyscrapers
    hero_towers = {}
    for hname, hspec in HERO_TOWER_SPECS.items():
        hero_towers[hname] = _build_split_hero_tower(hname, hspec, mats, col_skyline, ruined=ruined)

    # 5. Instanced Surrounding Multi-Tier Skyline (rich waterfront silhouette, low RAM)
    templates = []
    template_defs = [
        ("Tpl_TallGlass", 20.0, 18.0, 118.0, 18.0, "chamfer_glass", "GlassDark"),
        ("Tpl_TallTeal", 22.0, 17.0, 102.0, 14.0, "stepped_fin", "GlassTeal"),
        ("Tpl_MidBronze", 18.0, 18.0, 74.0, 8.0, "chamfer_glass", "GlassBronze"),
        ("Tpl_MidCore", 21.0, 16.0, 62.0, 5.0, "brutalist_core", "GlassDark"),
        ("Tpl_LowPodium", 24.0, 18.0, 38.0, 0.0, "brutalist_core", "GlassTeal"),
    ]
    for tname, sx, sy, h, sp, st, gk in template_defs:
        actual_gk = "GlassRuined" if (ruined and rng.random() < 0.55) else gk
        templates.append(_build_tower_mesh(tname, sx, sy, h, sp, st, rng.randint(1, 9999), mats, glass_key=actual_gk))

    # Avoid colliding with hero footprints or the main center canyon (-22..+22, y > -120)
    def _clear_of_heroes(x: float, y: float, min_d: float = 34.0) -> bool:
        for hspec in HERO_TOWER_SPECS.values():
            hx, hy, _ = hspec["pos"]
            if math.hypot(x - hx, y - hy) < min_d:
                return False
        # Sightline corridor along x=0 into city
        if abs(x) < 19.0 and y > -115.0:
            return False
        return True

    row_configs = [
        # (y_center, x_range, x_step, z_scale_range, allowed_indices)
        (-56.0, (-270, 270), 34, (0.55, 0.92), (2, 3, 4)),
        (-96.0, (-290, 290), 36, (0.72, 1.15), (0, 1, 2, 3)),
        (-146.0, (-310, 310), 40, (0.80, 1.32), (0, 1, 2)),
        (-205.0, (-340, 340), 46, (0.75, 1.38), (0, 1, 2, 3)),
        (-275.0, (-360, 360), 54, (0.65, 1.25), (0, 1, 3)),
    ]
    b_idx = 0
    for y_row, (xmin, xmax), xstep, (s_lo, s_hi), idxs in row_configs:
        x = xmin
        while x <= xmax:
            jx = x + rng.uniform(-5.5, 5.5)
            jy = y_row + rng.uniform(-6.5, 6.5)
            if _clear_of_heroes(jx, jy):
                tpl = templates[rng.choice(idxs)]
                obj = bpy.data.objects.new(f"CityBldg_{b_idx:03d}", tpl)
                sx_f = rng.uniform(0.84, 1.18)
                sy_f = rng.uniform(0.82, 1.16)
                sz_f = rng.uniform(s_lo, s_hi)
                obj.location = (jx, jy, DECK_Z)
                obj.scale = (sx_f, sy_f, sz_f)
                obj.rotation_euler = (
                    rng.uniform(-0.04, 0.04) if ruined else 0.0,
                    rng.uniform(-0.04, 0.04) if ruined else 0.0,
                    rng.choice((0.0, math.pi * 0.5, math.pi, math.pi * 1.5)) + rng.uniform(-0.04, 0.04),
                )
                link_obj(obj, col_skyline)
                b_idx += 1
            x += xstep

    # 6. Streetlights along waterfront promenade & boulevard median
    bm_pole = bmesh.new()
    _add_box(bm_pole, (0, 0, 4.2), (0.24, 0.24, 8.4), mat_idx=0)
    _add_box(bm_pole, (0, -0.95, 8.35), (0.18, 2.0, 0.18), mat_idx=0)
    _add_box(bm_pole, (0, -1.75, 8.18), (0.55, 0.95, 0.24), mat_idx=1)
    mesh_pole = bpy.data.meshes.new("Streetlight_Mesh")
    bm_pole.to_mesh(mesh_pole)
    bm_pole.free()
    mesh_pole.materials.append(mats["Steel"])
    mesh_pole.materials.append(mats["StreetAmber"])

    streetlights: List[bpy.types.Object] = []
    for x in range(-180, 181, 24):
        for sy, rot_z in ((1.8, 0.0), (-32.4, math.pi)):
            sl = bpy.data.objects.new(f"Streetlight_{x}_{int(sy)}", mesh_pole)
            sl.location = (float(x), sy, DECK_Z)
            sl.rotation_euler = (0.0, 0.0, rot_z)
            link_obj(sl, col_props)
            streetlights.append(sl)

    # 7. Coastal Palm Trees (shared curved trunk + gracefully arched tapered frond canopy)
    trees: List[bpy.types.Object] = []
    if include_trees:
        bm_tr = bmesh.new()
        segs = 8
        for i in range(segs):
            z0 = i * 1.28
            cx = math.sin(i * 0.28) * 0.65
            r1 = max(0.15, 0.34 - i * 0.024)
            r2 = max(0.13, r1 - 0.02)
            tilt = Matrix.Rotation(math.cos(i * 0.28) * 0.14, 4, "Y")
            bmesh.ops.create_cone(
                bm_tr,
                cap_ends=True,
                segments=8,
                radius1=r1,
                radius2=r2,
                depth=1.42,
                matrix=Matrix.Translation((cx, 0.0, z0 + 0.66)) @ tilt,
            )
        for f in bm_tr.faces:
            f.material_index = 0
        top_x = math.sin((segs - 1) * 0.28) * 0.65
        top_z = segs * 1.28
        # 12 gracefully drooping arched curved fronds (5 tapered leaflets per frond!)
        for k in range(12):
            ang = k * (math.tau / 12.0) + rng.uniform(-0.08, 0.08)
            base_pitch = -0.35 if k % 2 == 0 else 0.05
            f_len = rng.uniform(3.9, 5.1)
            for s in range(5):
                u0 = s / 5.0
                u1 = (s + 1) / 5.0
                um = 0.5 * (u0 + u1)
                r_dist = f_len * um
                dz = - (u0 ** 1.75) * 2.1 - base_pitch * r_dist * 0.4
                pitch = base_pitch + (um ** 1.3) * 1.15
                w = (0.72 * math.sin(max(0.1, um) * math.pi * 0.92)) + 0.12
                seg_len = (f_len / 5.0) * 1.15
                mat_fr = (
                    Matrix.Translation((top_x, 0.0, top_z))
                    @ Matrix.Rotation(ang, 4, "Z")
                    @ Matrix.Translation((r_dist, 0.0, dz))
                    @ Matrix.Rotation(pitch, 4, "Y")
                    @ Matrix.Diagonal((seg_len, w, 0.06, 1.0))
                )
                res = bmesh.ops.create_cube(bm_tr, size=1.0, matrix=mat_fr)
                verts = set(res["verts"])
                for f in bm_tr.faces:
                    if all(v in verts for v in f.verts):
                        f.material_index = 1
        mesh_tr = bpy.data.meshes.new("Coastal_Palm")
        bm_tr.to_mesh(mesh_tr)
        bm_tr.free()
        for p in mesh_tr.polygons:
            p.use_smooth = True
        mesh_tr.materials.append(mats["Bark"])
        mesh_tr.materials.append(mats["PalmLeaf"])

        for x in range(-150, 151, 22):
            if -16 < x < 6:
                continue  # Keep pier entrance clear
            t_obj = bpy.data.objects.new(f"Palm_{x}", mesh_tr)
            t_obj.location = (float(x) + rng.uniform(-2.0, 2.0), 10.5 + rng.uniform(-1.5, 1.5), DECK_Z)
            t_obj.rotation_euler = (0.0, 0.0, rng.uniform(0.0, math.tau))
            sc = rng.uniform(0.88, 1.28)
            t_obj.scale = (sc, sc, sc)
            link_obj(t_obj, col_props)
            trees.append(t_obj)

    # 8. Sleek Aerodynamic Car Silhouettes (beveled sedan profile + headlight/taillight reflections)
    cars: List[bpy.types.Object] = []
    if include_cars:
        car_meshes = []
        for mat_key in ("CarDark", "CarSilver", "CarCrimson"):
            bm_c = bmesh.new()
            _add_box(bm_c, (0, 0, 0.56), (4.6, 1.88, 0.68), mat_idx=0)
            _add_box(bm_c, (-0.28, 0, 1.10), (2.35, 1.56, 0.54), mat_idx=0)
            bmesh.ops.bevel(bm_c, geom=bm_c.edges, offset=0.14, segments=2, affect="EDGES", clamp_overlap=True)
            # Headlights (+X front) & Taillights (-X rear)
            _add_box(bm_c, (2.26, 0.62, 0.62), (0.14, 0.36, 0.14), mat_idx=1)
            _add_box(bm_c, (2.26, -0.62, 0.62), (0.14, 0.36, 0.14), mat_idx=1)
            _add_box(bm_c, (-2.26, 0.62, 0.65), (0.14, 0.42, 0.14), mat_idx=2)
            _add_box(bm_c, (-2.26, -0.62, 0.65), (0.14, 0.42, 0.14), mat_idx=2)
            mc = bpy.data.meshes.new(f"Car_{mat_key}")
            bm_c.to_mesh(mc)
            bm_c.free()
            for p in mc.polygons:
                p.use_smooth = True
            mc.materials.append(mats[mat_key])
            mc.materials.append(mats["CarHead"])
            mc.materials.append(mats["CarTail"])
            car_meshes.append(mc)

        car_spots = [
            (-92.0, -7.0, 0.0), (-64.0, -13.0, 0.04), (-38.0, -6.5, -0.02), (-18.0, -12.8, 0.0),
            (14.0, -7.0, 0.05), (42.0, -13.2, 0.0), (74.0, -6.8, -0.03), (112.0, -12.8, 0.02),
            (-78.0, -21.5, math.pi), (-46.0, -27.2, math.pi + 0.03), (-12.0, -21.2, math.pi),
            (26.0, -26.8, math.pi - 0.04), (62.0, -21.4, math.pi), (98.0, -27.0, math.pi),
        ]
        for idx, (cx, cy, rot_z) in enumerate(car_spots):
            c_obj = bpy.data.objects.new(f"Car_{idx:02d}", rng.choice(car_meshes))
            c_obj.location = (cx, cy, DECK_Z)
            c_obj.rotation_euler = (0.0, 0.0, rot_z)
            link_obj(c_obj, col_props)
            cars.append(c_obj)

    return {
        "hero_towers": hero_towers,
        "streetlights": streetlights,
        "trees": trees,
        "pier_objs": pier_objs,
        "cars": cars,
        "bridge_objs": bridge_objs,
    }


def make_soft_cloud_material(
    name: str,
    color_rgb: Tuple[float, float, float] = (0.28, 0.34, 0.40),
    opacity: float = 0.55,
    noise_scale: float = 3.2,
    emit_strength: float = 0.35,
) -> bpy.types.Material:
    """Fast zero-edge wispy cloud/spray/smoke material using Generated coords + strong falloff."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    tc = nodes.new("ShaderNodeTexCoord")

    # Convert Generated [0..1] to centered radial falloff so outer shell ALWAYS fades to zero!
    vec_sub = nodes.new("ShaderNodeVectorMath")
    vec_sub.operation = "SUBTRACT"
    vec_sub.inputs[1].default_value = (0.5, 0.5, 0.5)
    links.new(tc.outputs["Generated"], vec_sub.inputs[0])

    # LayerWeight Facing: 0 at center facing camera, 1 at grazing silhouette.
    # Fade smoothly to 0 at 0.50 so ZERO polygon rim or sphere ring ever appears!
    lw = nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.55
    inv_f = make_map_range(nodes, links, lw.outputs["Facing"], 0.0, 0.50, 1.0, 0.0, True)
    edge_soft = make_math(nodes, links, "POWER", inv_f, 3.6, clamp=True)

    # Proper Generated-space billowing FBM noise (works identically at ANY object scale!).
    ns = max(1.8, min(8.0, float(noise_scale) if noise_scale >= 1.0 else 3.2))
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = ns
    noise.inputs["Detail"].default_value = 7.0
    noise.inputs["Roughness"].default_value = 0.65
    noise.inputs["Distortion"].default_value = 0.65
    links.new(vec_sub.outputs["Vector"], noise.inputs["Vector"])

    density = make_map_range(nodes, links, noise.outputs["Fac"], 0.46, 0.82, 0.0, 1.0, True)
    d_edge = make_math(nodes, links, "MULTIPLY", density, edge_soft)
    alpha_node = make_math(nodes, links, "MULTIPLY", d_edge, opacity, clamp=True)
    alpha_node.node.name = "CloudOpacity"

    # Soft shaded emission avoids dark Cycles self-shadow banding.
    shade_col = make_mix_rgba(
        nodes,
        links,
        make_map_range(nodes, links, noise.outputs["Fac"], 0.35, 0.78, 0.0, 1.0),
        (color_rgb[0] * 0.72, color_rgb[1] * 0.74, color_rgb[2] * 0.78, 1.0),
        (min(1.0, color_rgb[0] * 1.20), min(1.0, color_rgb[1] * 1.20), min(1.0, color_rgb[2] * 1.20), 1.0),
    )
    emit = nodes.new("ShaderNodeEmission")
    emit.name = "CloudEmit"
    emit.inputs["Strength"].default_value = max(0.38, emit_strength * 2.1)
    links.new(shade_col, emit.inputs["Color"])

    transp = nodes.new("ShaderNodeBsdfTransparent")
    mix_s = nodes.new("ShaderNodeMixShader")
    links.new(alpha_node, mix_s.inputs["Fac"])
    links.new(transp.outputs["BSDF"], mix_s.inputs[1])
    links.new(emit.outputs["Emission"], mix_s.inputs[2])

    # Route shadow & diffuse-shadow rays straight to Transparent BSDF so puffs never self-blacken!
    lp = nodes.new("ShaderNodeLightPath")
    mix_sh = nodes.new("ShaderNodeMixShader")
    links.new(lp.outputs["Is Shadow Ray"], mix_sh.inputs["Fac"])
    links.new(mix_s.outputs["Shader"], mix_sh.inputs[1])
    links.new(transp.outputs["BSDF"], mix_sh.inputs[2])
    links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    return mat


def make_debris_chunks(
    name_prefix: str,
    count: int,
    mat: bpy.types.Material,
    seed: int = 99,
    scale_range: Tuple[float, float] = (0.6, 2.8),
    col: Optional[bpy.types.Collection] = None,
) -> List[bpy.types.Object]:
    """Create angular concrete/glass debris meshes ready for ballistic animation."""
    rng = random.Random(seed)
    templates = []
    for k in range(4):
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.55)
        for v in bm.verts:
            v.co.x *= rng.uniform(0.55, 1.55)
            v.co.y *= rng.uniform(0.45, 1.35)
            v.co.z *= rng.uniform(0.28, 0.95)
        m = bpy.data.meshes.new(f"{name_prefix}_Tpl{k}")
        bm.to_mesh(m)
        bm.free()
        for p in m.polygons:
            p.use_smooth = False
        m.materials.append(mat)
        templates.append(m)

    objs = []
    for i in range(count):
        obj = bpy.data.objects.new(f"{name_prefix}_{i:03d}", rng.choice(templates))
        s = rng.uniform(scale_range[0], scale_range[1])
        obj.scale = (s, s * rng.uniform(0.65, 1.25), s * rng.uniform(0.45, 1.15))
        link_obj(obj, col)
        objs.append(obj)
    return objs
