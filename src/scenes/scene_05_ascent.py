"""Scene 05: Atmospheric Ascent & Altered Earth Reveal (45-55s).

Begins deep inside dense, turbulent slate-and-ochre storm clouds rushing past
the camera with muffled lightning pulses from below. As the camera climbs
rapidly upward, it punches through a thin luminous dusty-amber and cobalt
horizon veil into silent, pitch-black star-studded space, then arcs smoothly
back to reveal the cataclysm-scarred altered Earth (darkened muddy oceans,
ash-stained continents, hyper-cyclone vortex, amber-ochre dust limb, and
fragmented dying city lights).

The ending orbital pose matches ``scene_06_pullback.py`` frame 1 exactly for
a seamless continuous transition.
"""

from __future__ import annotations

import math
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

try:
    import bpy
    from mathutils import Euler, Matrix, Vector
except ImportError:  # pragma: no cover - allows syntax/py_compile outside Blender
    bpy = None  # type: ignore[assignment]
    Euler = None  # type: ignore[assignment]
    Matrix = None  # type: ignore[assignment]
    Vector = None  # type: ignore[assignment]

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    from src.scenes import scene_01_orbit as _orb
except ImportError:
    import scene_01_orbit as _orb  # type: ignore[no-redef]

try:
    from src.pipeline import blender_utils as _bu
except ImportError:
    _bu = None  # type: ignore[assignment]


# Shared continuity constants between Scene 05 end and Scene 06 start
ALTERED_AXIS_TILT_DEG: Tuple[float, float, float] = (-11.0, 16.0, 0.0)
ALTERED_SUN_DIR: Tuple[float, float, float] = (-0.24, -0.92, 0.30)
ALTERED_EARTH_ROT_END_DEG: float = -4.0
ALTERED_CLOUD_ROT_END_DEG: float = 12.0
HANDOFF_CAM_LOC: Tuple[float, float, float] = (30.5, -15.8, 8.2)
HANDOFF_CAM_TARGET: Tuple[float, float, float] = (0.0, 0.0, 0.0)
HANDOFF_CAM_ROLL_DEG: float = 1.5
HANDOFF_CAM_LENS_MM: float = 45.0
HANDOFF_CITY_STRENGTH: float = 1.25


# ---------------------------------------------------------------------------
# Fast CPU-friendly stacked storm cloud deck for the atmospheric climb
# ---------------------------------------------------------------------------

def _build_storm_card_material(
    name: str,
    base_color: Sequence[float],
    lit_color: Sequence[float],
    noise_scale: float,
    density_max: float,
    emit_strength: float,
    fade_out_frame_start: int,
    fade_out_frame_end: int,
    seed_offset: float,
) -> Tuple[Any, Any]:
    """Build a translucent swirling storm-cloud card shader with soft radial edges."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    tex_coord = nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-1350, 120)

    # Radial soft falloff from UV center (0.5, 0.5) so zero hard square borders appear
    mapping_rad = nodes.new("ShaderNodeMapping")
    mapping_rad.location = (-1150, 320)
    mapping_rad.inputs["Location"].default_value = (-0.5, -0.5, 0.0)
    mapping_rad.inputs["Scale"].default_value = (2.0, 2.0, 1.0)
    links.new(tex_coord.outputs["UV"], mapping_rad.inputs["Vector"])

    vec_len = nodes.new("ShaderNodeVectorMath")
    vec_len.operation = "LENGTH"
    vec_len.location = (-940, 320)
    links.new(mapping_rad.outputs["Vector"], vec_len.inputs[0])

    radial_mask = _orb.make_map_range(
        nodes, links, vec_len.outputs["Value"], 0.08, 0.78, 1.0, 0.0,
        interpolation="SMOOTHSTEP", clamp=True, location=(-720, 320),
    )

    # Swirling turbulent FBM noise (animated via mapping offset!)
    mapping_n = nodes.new("ShaderNodeMapping")
    mapping_n.name = "CloudDrift"
    mapping_n.location = (-1150, -40)
    mapping_n.inputs["Location"].default_value = (seed_offset, seed_offset * 0.63, 0.0)
    links.new(tex_coord.outputs["UV"], mapping_n.inputs["Vector"])

    noise = nodes.new("ShaderNodeTexNoise")
    noise.location = (-940, -40)
    noise.noise_type = "FBM"
    noise.inputs["Scale"].default_value = float(noise_scale)
    noise.inputs["Detail"].default_value = 7.0
    noise.inputs["Roughness"].default_value = 0.64
    noise.inputs["Distortion"].default_value = 1.25
    links.new(mapping_n.outputs["Vector"], noise.inputs["Vector"])

    noise_mask = _orb.make_map_range(
        nodes, links, noise.outputs["Fac"], 0.32, 0.78, 0.0, 1.0,
        interpolation="SMOOTHSTEP", clamp=True, location=(-700, -40),
    )

    # Combine radial mask x noise mask x animated fade factor
    raw_alpha = _orb.make_math(
        nodes, links, "MULTIPLY",
        radial_mask.outputs["Result"], noise_mask.outputs["Result"],
        use_clamp=True, location=(-460, 120),
    )
    fade_mult = _orb.make_math(
        nodes, links, "MULTIPLY", raw_alpha.outputs["Value"], float(density_max),
        use_clamp=True, location=(-260, 120),
    )
    fade_sock = fade_mult.inputs[1]
    fade_sock.default_value = float(density_max)
    fade_sock.keyframe_insert(data_path="default_value", frame=1)
    fade_sock.default_value = float(density_max)
    fade_sock.keyframe_insert(data_path="default_value", frame=fade_out_frame_start)
    fade_sock.default_value = 0.0
    fade_sock.keyframe_insert(data_path="default_value", frame=fade_out_frame_end)
    _orb.set_bezier_auto_clamped(mat.node_tree)

    # Cloud color blends bruised dark base with sunlit/scattered edges
    cloud_col = _orb.mix_rgba(
        nodes, links, "MIX", noise_mask.outputs["Result"],
        base_color, lit_color, location=(-420, -180),
    )

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (-80, -120)
    links.new(cloud_col.outputs[2], bsdf.inputs["Base Color"])
    _orb.set_bsdf_input(bsdf, "Roughness", 0.94)
    _orb.set_bsdf_input(bsdf, "Specular IOR Level", 0.05)
    _orb.set_bsdf_input(bsdf, "Subsurface Weight", 0.0)

    em_col_sock = _orb.get_bsdf_input(bsdf, "Emission Color")
    if em_col_sock is not None:
        links.new(cloud_col.outputs[2], em_col_sock)
    _orb.set_bsdf_input(bsdf, "Emission Strength", float(emit_strength))

    transp = nodes.new("ShaderNodeBsdfTransparent")
    transp.location = (-80, 140)

    mix_sh = nodes.new("ShaderNodeMixShader")
    mix_sh.location = (240, 40)
    links.new(fade_mult.outputs["Value"], mix_sh.inputs["Fac"])
    links.new(transp.outputs["BSDF"], mix_sh.inputs[1])
    links.new(bsdf.outputs["BSDF"], mix_sh.inputs[2])

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (460, 40)
    links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    if hasattr(mat, "blend_method"):
        try:
            mat.blend_method = "BLEND"
        except Exception:
            pass

    return mat, mapping_n


def build_ascent_cloud_deck(
    launch_dir: Any,
    t1: Any,
    t2: Any,
    num_frames: int,
    collection: Any,
    preview: bool = False,
    seed: int = 505,
) -> Tuple[List[Any], Any]:
    """Build layered translucent storm clouds enveloping the ascent corridor."""
    rng = random.Random(seed)
    n_layers = 12 if preview else 18
    fade_start = max(2, int(round(num_frames * 0.30)))
    fade_end = max(fade_start + 2, int(round(num_frames * 0.44)))
    hide_frame = fade_end + 1

    # Orient planes perpendicular to radial outward vector launch_dir
    rot_quat = Vector((0.0, 0.0, 1.0)).rotation_difference(launch_dir)
    base_euler = rot_quat.to_euler()

    cards: List[Any] = []
    for i in range(n_layers):
        u = i / float(max(1, n_layers - 1))  # 0 = deep dark storm base, 1 = high sunlit horizon veil
        alt = 0.08 + u * 1.48
        r_dist = _orb.EARTH_RADIUS + alt
        size = 6.2 + u * 10.5

        lat_x = rng.uniform(-1.1, 1.1) * (1.0 - 0.35 * u)
        lat_y = rng.uniform(-0.8, 1.4) * (1.0 - 0.35 * u)
        pos = launch_dir * r_dist + t1 * lat_x + t2 * (lat_y + u * 0.55)

        bpy.ops.mesh.primitive_plane_add(size=size, location=pos)
        card = bpy.context.active_object
        card.name = f"Ascent_StormLayer_{i:02d}"
        card.rotation_euler = base_euler
        # Slight organic pitch/bank variation
        card.rotation_euler.rotate_axis("Z", rng.uniform(0.0, math.tau))
        card.visible_shadow = False  # keeps Cycles CPU fast & prevents self-blackening
        card.visible_diffuse = False
        card.visible_glossy = False
        _orb.link_to_collection(card, collection)

        # Color progression from bruised slate/amber storm belly -> bright dusty-cyan ceiling
        if u < 0.45:
            base_c = (0.045, 0.052, 0.068, 1.0)
            lit_c = (0.34, 0.22, 0.13, 1.0)
            emit = 0.18 + 0.16 * u
            dens = 0.90
        elif u < 0.80:
            k = (u - 0.45) / 0.35
            base_c = (0.08 + 0.14 * k, 0.10 + 0.12 * k, 0.14 + 0.12 * k, 1.0)
            lit_c = (0.64 + 0.20 * k, 0.42 + 0.18 * k, 0.26 + 0.26 * k, 1.0)
            emit = 0.32 + 0.28 * k
            dens = 0.82 - 0.14 * k
        else:
            k = (u - 0.80) / 0.20
            base_c = (0.28, 0.44, 0.64, 1.0)
            lit_c = (0.86, 0.78, 0.68, 1.0)
            emit = 0.68 + 0.25 * k
            dens = 0.56 - 0.22 * k

        mat, drift_map = _build_storm_card_material(
            name=f"Mat_StormLayer_{i:02d}",
            base_color=base_c,
            lit_color=lit_c,
            noise_scale=2.2 + rng.uniform(0.0, 2.0),
            density_max=dens,
            emit_strength=emit,
            fade_out_frame_start=max(2, int(round(fade_start - 0.04 * (1.0 - u) * num_frames))),
            fade_out_frame_end=min(fade_end, max(fade_start + 1, int(round(fade_end - (1.0 - u) * 0.02 * num_frames)))),
            seed_offset=rng.uniform(0.0, 50.0),
        )
        card.data.materials.append(mat)

        # Rush storm noise sideways/backward past the climbing camera
        loc_sock = drift_map.inputs["Location"]
        loc_sock.default_value = (rng.uniform(0.0, 10.0), rng.uniform(0.0, 10.0), 0.0)
        loc_sock.keyframe_insert(data_path="default_value", frame=1)
        loc_sock.default_value = (
            loc_sock.default_value[0] + rng.uniform(-0.8, 0.8),
            loc_sock.default_value[1] - (1.4 + 0.9 * (1.0 - u)),
            0.0,
        )
        loc_sock.keyframe_insert(data_path="default_value", frame=fade_end)

        # Gentle downward parallax sweep for rushing speed sensation
        card.keyframe_insert(data_path="location", frame=1)
        card.location = pos - launch_dir * (0.28 + 0.16 * (1.0 - u)) - t2 * 0.45
        card.keyframe_insert(data_path="location", frame=fade_end)
        _orb.set_bezier_auto_clamped(card)

        # Hide completely from render after fade-out so orbital reveal is spotless
        card.hide_render = False
        card.keyframe_insert(data_path="hide_render", frame=1)
        card.hide_render = False
        card.keyframe_insert(data_path="hide_render", frame=fade_end)
        card.hide_render = True
        card.keyframe_insert(data_path="hide_render", frame=hide_frame)

        cards.append(card)

    # Muffled subterranean storm-flash light tucked under the lower cloud deck
    flash_data = bpy.data.lights.new("StormFlash_UnderDeck", type="POINT")
    flash_data.color = (1.0, 0.62, 0.34)
    flash_data.shadow_soft_size = 1.6
    flash_data.energy = 0.0
    flash_obj = bpy.data.objects.new("StormFlash_UnderDeck", flash_data)
    flash_obj.location = launch_dir * (_orb.EARTH_RADIUS + 0.04) + t2 * 0.3
    collection.objects.link(flash_obj)

    # Two subtle amber lightning pulses during the turbulent first ~2.2s
    p1 = max(2, int(round(num_frames * 0.08)))
    p2 = max(p1 + 4, int(round(num_frames * 0.19)))
    pulse_kf = {
        1: 0.0,
        max(1, p1 - 2): 0.0,
        p1: 420.0,
        p1 + 3: 60.0,
        p1 + 5: 190.0,
        p1 + 8: 0.0,
        max(p1 + 9, p2 - 2): 0.0,
        p2: 310.0,
        p2 + 4: 0.0,
        num_frames: 0.0,
    }
    for f, energy in sorted(pulse_kf.items()):
        flash_data.energy = float(energy)
        flash_data.keyframe_insert(data_path="energy", frame=f)

    return cards, flash_obj


# ---------------------------------------------------------------------------
# Giant Hyper-Cyclone Vortex accent shell on altered Earth (continuity w/ Sc 06)
# ---------------------------------------------------------------------------

def build_hyper_cyclone_overlay(
    collection: Any,
    radius: float = 10.115,
    sub_center_dir: Sequence[float] = (0.58, -0.52, 0.63),
    scale: float = 1.0,
    sun_dir_init: Sequence[float] = ALTERED_SUN_DIR,
    rot_start_deg: float = 0.0,
    rot_end_deg: float = 18.0,
    num_frames: int = 120,
) -> Tuple[Any, Any]:
    """Build a dramatic animated spiral super-storm patch hugging the globe."""
    # Curved spherical cap centered around +Z then oriented to sub_center_dir
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=72, ring_count=36, radius=float(radius), location=(0.0, 0.0, 0.0)
    )
    obj = bpy.context.active_object
    obj.name = "Altered_HyperCyclone"
    mesh = obj.data
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    _orb.link_to_collection(obj, collection)

    # Rotate so local +Z points at the chosen sunlit ocean/coast shoulder
    target_dir = Vector(sub_center_dir).normalized()
    align_quat = Vector((0.0, 0.0, 1.0)).rotation_difference(target_dir)

    # Keep spinning smoothly around local +Z (vortex axis) via parent empty
    pivot = bpy.data.objects.new("HyperCyclone_Pivot", None)
    pivot.rotation_euler = align_quat.to_euler()
    collection.objects.link(pivot)
    obj.parent = pivot
    obj.visible_shadow = False

    obj.rotation_euler = (0.0, 0.0, math.radians(rot_start_deg))
    obj.keyframe_insert(data_path="rotation_euler", frame=1)
    obj.rotation_euler = (0.0, 0.0, math.radians(rot_end_deg))
    obj.keyframe_insert(data_path="rotation_euler", frame=num_frames)
    _orb.set_bezier_auto_clamped(obj)

    mat = bpy.data.materials.new("Mat_HyperCyclone")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    tex_coord = nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-1500, 120)
    dot_out, sun_node = _orb._build_sun_dot_nodes(
        nodes, links, sun_dir_init=sun_dir_init, location=(-1380, -480)
    )

    sep = nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-1260, 220)
    links.new(tex_coord.outputs["Object"], sep.inputs["Vector"])

    # Polar coordinates around local +Z cap
    comb_xy = nodes.new("ShaderNodeCombineXYZ")
    comb_xy.location = (-1060, 280)
    links.new(sep.outputs["X"], comb_xy.inputs["X"])
    links.new(sep.outputs["Y"], comb_xy.inputs["Y"])

    r_len = nodes.new("ShaderNodeVectorMath")
    r_len.operation = "LENGTH"
    r_len.location = (-860, 320)
    links.new(comb_xy.outputs["Vector"], r_len.inputs[0])

    # Only on +Z hemisphere and within cap radius (~3.8 units across Earth of R=10)
    z_ok = _orb.make_map_range(
        nodes, links, sep.outputs["Z"], 7.5, 8.8, 0.0, 1.0,
        interpolation="SMOOTHSTEP", clamp=True, location=(-860, 120),
    )
    outer_r = _orb.make_map_range(
        nodes, links, r_len.outputs["Value"], 1.3 * scale, 3.8 * scale, 1.0, 0.0,
        interpolation="SMOOTHSTEP", clamp=True, location=(-640, 340),
    )
    # Dark tight hurricane eye!
    eye_r = _orb.make_map_range(
        nodes, links, r_len.outputs["Value"], 0.16 * scale, 0.62 * scale, 0.06, 1.0,
        interpolation="SMOOTHSTEP", clamp=True, location=(-640, 140),
    )
    cap_mask = _orb.make_math(
        nodes, links, "MULTIPLY",
        _orb.make_math(nodes, links, "MULTIPLY", outer_r.outputs["Result"], eye_r.outputs["Result"],
                       use_clamp=True, location=(-420, 260)).outputs["Value"],
        z_ok.outputs["Result"], use_clamp=True, location=(-240, 240),
    )

    # Spiral twist distortion via Vector Rotate around Z proportional to radius
    twist_angle = _orb.make_math(
        nodes, links, "MULTIPLY", r_len.outputs["Value"], 1.65 / max(0.3, scale),
        location=(-860, -80),
    )
    vrot = nodes.new("ShaderNodeVectorRotate")
    vrot.rotation_type = "Z_AXIS"
    vrot.location = (-640, -100)
    links.new(tex_coord.outputs["Object"], vrot.inputs["Vector"])
    links.new(twist_angle.outputs["Value"], vrot.inputs["Angle"])

    swirl_n = nodes.new("ShaderNodeTexNoise")
    swirl_n.location = (-420, -100)
    swirl_n.noise_type = "FBM"
    swirl_n.inputs["Scale"].default_value = 0.85
    swirl_n.inputs["Detail"].default_value = 8.0
    swirl_n.inputs["Roughness"].default_value = 0.62
    swirl_n.inputs["Distortion"].default_value = 1.6
    links.new(vrot.outputs["Vector"], swirl_n.inputs["Vector"])

    arm_mask = _orb.make_map_range(
        nodes, links, swirl_n.outputs["Fac"], 0.34, 0.72, 0.0, 0.86,
        interpolation="SMOOTHSTEP", clamp=True, location=(-200, -100),
    )
    final_alpha = _orb.make_math(
        nodes, links, "MULTIPLY", cap_mask.outputs["Value"], arm_mask.outputs["Result"],
        use_clamp=True, location=(10, 140),
    )

    # Dusty ochre-slate storm spiral tinted warm near terminator
    t_band = _orb.make_map_range(
        nodes, links, dot_out, -0.10, 0.25, 0.65, 0.0,
        interpolation="SMOOTHSTEP", clamp=True, location=(-420, -400),
    )
    col_cyc = _orb.mix_rgba(
        nodes, links, "MIX", t_band.outputs["Result"],
        (0.76, 0.68, 0.56, 1.0), (0.96, 0.52, 0.26, 1.0), location=(-20, -120),
    )

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (180, -40)
    links.new(col_cyc.outputs[2], bsdf.inputs["Base Color"])
    _orb.set_bsdf_input(bsdf, "Roughness", 0.90)
    _orb.set_bsdf_input(bsdf, "Specular IOR Level", 0.08)
    _orb.set_bsdf_input(bsdf, "Subsurface Weight", 0.0)

    transp = nodes.new("ShaderNodeBsdfTransparent")
    transp.location = (180, 160)

    mix_sh = nodes.new("ShaderNodeMixShader")
    mix_sh.location = (440, 80)
    links.new(final_alpha.outputs["Value"], mix_sh.inputs["Fac"])
    links.new(transp.outputs["BSDF"], mix_sh.inputs[1])
    links.new(bsdf.outputs["BSDF"], mix_sh.inputs[2])

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (660, 80)
    links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    obj.data.materials.append(mat)
    return pivot, sun_node


# ---------------------------------------------------------------------------
# Scene 05 Entry Point
# ---------------------------------------------------------------------------

def build_scene(
    config: Dict[str, Any],
    num_frames: int,
    fps: int,
    assets_dir: str,
    preview: bool = False,
) -> None:
    """Build Scene 05 (45-55s): Turbulent atmospheric ascent -> altered Earth."""
    if bpy is None:
        raise RuntimeError("scene_05_ascent.build_scene must run inside Blender.")

    scene = bpy.context.scene
    textures_dir = os.path.join(assets_dir, "textures")
    col = _orb.ensure_collection("Scene05_Ascent")

    # Sky transitions: stormy slate-amber interior -> bruised twilight upper atmosphere -> star-studded pitch-black space
    f_twilight = max(2, int(round(num_frames * 0.24)))
    f_space = max(f_twilight + 3, int(round(num_frames * 0.42)))
    world = _orb.build_starfield_world(
        scene,
        brightness=2.40,
        milky_way_strength=0.016,
        background_floor=0.00012,
        anim_brightness_keyframes={
            1: 0.70,
            f_twilight: 1.00,
            f_space: 2.40,
            num_frames: 2.40,
        },
    )
    sky_floor = world.node_tree.nodes.get("SkyFloorMix")
    if sky_floor is not None:
        fl_in = sky_floor.inputs[7]
        for frame, col_rgba in (
            (1,          (0.028, 0.032, 0.044, 1.0)),
            (f_twilight, (0.048, 0.088, 0.165, 1.0)),
            (f_space,    (0.00012, 0.00014, 0.00020, 1.0)),
            (num_frames, (0.00012, 0.00014, 0.00020, 1.0)),
        ):
            fl_in.default_value = col_rgba
            fl_in.keyframe_insert(data_path="default_value", frame=int(frame))
        _orb.set_bezier_auto_clamped(world.node_tree)

    # Low raking sunlight for scarred crescent altered Earth
    sun_dir = Vector(ALTERED_SUN_DIR).normalized()
    _orb.add_sun_lamp(
        name="Sun_Key_Altered",
        dir_toward_sun=sun_dir,
        energy=5.6,
        color=(1.0, 0.90, 0.78),
        angle_deg=0.58,
        collection=col,
    )

    # Altered scarred Earth assembly
    rig = _orb.build_planet_assembly(
        textures_dir=textures_dir,
        collection=col,
        sun_dir_init=sun_dir,
        altered=True,
        preview=preview,
        earth_rot_z_deg=ALTERED_EARTH_ROT_END_DEG - 6.0,
        cloud_rot_z_deg=ALTERED_CLOUD_ROT_END_DEG - 11.0,
        city_lights_strength=HANDOFF_CITY_STRENGTH,
    )

    # Parent Earth/Clouds/Halos under tilted axis root (matched to Scene 06)
    axis_root = bpy.data.objects.new("Planet_TiltRig_Altered", None)
    axis_root.rotation_euler = tuple(math.radians(a) for a in ALTERED_AXIS_TILT_DEG)
    col.objects.link(axis_root)
    for key in ("earth", "clouds", "halo_inner", "halo_outer"):
        rig[key].parent = axis_root

    # Slow heavy altered rotation ending EXACTLY at Scene 06 starting angles
    earth = rig["earth"]
    clouds = rig["clouds"]
    earth.rotation_euler = (0.0, 0.0, math.radians(ALTERED_EARTH_ROT_END_DEG - 6.0))
    earth.keyframe_insert(data_path="rotation_euler", frame=1)
    earth.rotation_euler = (0.0, 0.0, math.radians(ALTERED_EARTH_ROT_END_DEG))
    earth.keyframe_insert(data_path="rotation_euler", frame=num_frames)
    _orb.set_bezier_auto_clamped(earth)

    clouds.rotation_euler = (0.0, 0.0, math.radians(ALTERED_CLOUD_ROT_END_DEG - 11.0))
    clouds.keyframe_insert(data_path="rotation_euler", frame=1)
    clouds.rotation_euler = (0.0, 0.0, math.radians(ALTERED_CLOUD_ROT_END_DEG))
    clouds.keyframe_insert(data_path="rotation_euler", frame=num_frames)
    _orb.set_bezier_auto_clamped(clouds)

    # Add dramatic rotating hyper-cyclone vortex on sunlit shoulder facing handoff cam
    cyc_pivot, _ = build_hyper_cyclone_overlay(
        collection=col,
        radius=10.115,
        sub_center_dir=(0.48, -0.78, 0.40),
        scale=0.95,
        sun_dir_init=sun_dir,
        rot_start_deg=-16.0,
        rot_end_deg=0.0,
        num_frames=num_frames,
    )
    cyc_pivot.parent = axis_root

    # Ramp outer/inner atmospheric halo shells in as camera punches toward the limb
    f_halo_start = max(2, int(round(num_frames * 0.14)))
    f_halo_full = max(f_halo_start + 3, int(round(num_frames * 0.36)))
    target_peaks = (2.05, 1.15)
    for sock, peak in zip(rig["halo_strength_sockets"], target_peaks):
        sock.default_value = 0.0
        sock.keyframe_insert(data_path="default_value", frame=1)
        sock.default_value = 0.0
        sock.keyframe_insert(data_path="default_value", frame=f_halo_start)
        sock.default_value = float(peak)
        sock.keyframe_insert(data_path="default_value", frame=f_halo_full)
        sock.default_value = float(peak)
        sock.keyframe_insert(data_path="default_value", frame=num_frames)

    # Build orthonormal launch corridor above sunlit-to-twilight upper shoulder
    launch_dir = Vector((0.36, -0.58, 0.73)).normalized()
    t1 = Vector((0.0, 0.0, 1.0)).cross(launch_dir).normalized()
    t2 = launch_dir.cross(t1).normalized()

    build_ascent_cloud_deck(
        launch_dir=launch_dir,
        t1=t1,
        t2=t2,
        num_frames=num_frames,
        collection=col,
        preview=preview,
        seed=int(config.get("seed", 505)),
    )

    # Continuous camera flight: inside storm -> punch through limb -> orbital reveal
    p0 = launch_dir * 10.22
    t0 = launch_dir * 11.45 + t2 * 4.4 + t1 * 0.7

    p1 = launch_dir * 11.08 + t2 * 0.55
    t1_look = launch_dir * 11.8 + t2 * 5.2 + t1 * 0.2

    p2 = launch_dir * 12.65 + t2 * 1.45
    t2_look = launch_dir * 10.4 + t2 * 4.8

    p3 = Vector((20.4, -10.8, 12.8))
    t3_look = Vector((0.0, -0.3, 0.5))

    p4 = Vector(HANDOFF_CAM_LOC)
    t4_look = Vector(HANDOFF_CAM_TARGET)

    f1 = max(2, int(round(num_frames * 0.24)))
    f2 = max(f1 + 2, int(round(num_frames * 0.40)))
    f3 = max(f2 + 2, int(round(num_frames * 0.68)))

    cam = _orb.create_camera(
        name="Cam_Ascent",
        loc=p0,
        target=t0,
        lens_mm=24.0,
        clip_start=0.05,
        clip_end=1000.0,
    )
    _orb.link_to_collection(cam, col)

    _orb.animate_camera_with_roll(
        cam,
        waypoints=[
            (1,          p0, t0,      -5.5),
            (f1,         p1, t1_look, -2.5),
            (f2,         p2, t2_look,  0.5),
            (f3,         p3, t3_look,  2.2),
            (num_frames, p4, t4_look,  HANDOFF_CAM_ROLL_DEG),
        ],
        lens_keyframes={
            1: 24.0,
            f2: 30.0,
            f3: 42.0,
            num_frames: HANDOFF_CAM_LENS_MM,
        },
    )

    # Atmospheric turbulence shake tapering cleanly to 0 upon hitting vacuum silence
    if _bu is not None:
        env = {
            1: 1.0,
            f1: 0.85,
            f2: 0.16,
            min(num_frames, f2 + max(3, int(round(num_frames * 0.08)))): 0.0,
            num_frames: 0.0,
        }
        _bu.add_camera_shake(
            cam_obj=cam,
            frames=range(1, num_frames + 1),
            amp_loc=0.035,
            amp_rot=0.012,
            seed=int(config.get("seed", 505)) + 7,
            freq=0.55,
            envelope=env,
        )

    # Subtle bloom & slightly desaturated somber grade
    _orb.setup_compositor(
        scene,
        glare_threshold=1.25,
        glare_mix=-0.58,
        glare_size=7,
        saturation=0.95,
        contrast=0.05,
        vignette=True,
        vignette_strength=0.34,
        fade_in_frames=0,
        fade_out_frames=0,
        total_frames=num_frames,
    )

    if scene.render.engine == "CYCLES":
        scene.cycles.transparent_max_bounces = max(12, scene.cycles.transparent_max_bounces)
