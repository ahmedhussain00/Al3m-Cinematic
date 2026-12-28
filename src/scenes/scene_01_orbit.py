"""Scene 01: Earth From Orbit (00-10s) — plus shared orbital builders.

Photorealistic orbital view of a healthy, vibrant Earth suspended in deep
space. A dramatic low-raking Sun carves a glowing crescent terminator across
oceans, drifting cloud decks, and continents, while warm golden city lights
sparkle strictly on the dark night hemisphere. The camera pushes slowly inward
toward the luminous blue-cyan horizon limb.

This module also exposes reusable, Blender 4.0-4.3 safe orbital helpers
(starfield, Earth shader, cloud shell, analytic Rayleigh/Mie halo shells, Sun
rig, and compositor setup) imported by ``scene_05_ascent.py`` and
``scene_06_pullback.py`` to guarantee seamless visual continuity.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import bpy
    from mathutils import Euler, Matrix, Vector
except ImportError:  # pragma: no cover - allows syntax/py_compile outside Blender
    bpy = None  # type: ignore[assignment]
    Euler = None  # type: ignore[assignment]
    Matrix = None  # type: ignore[assignment]
    Vector = None  # type: ignore[assignment]

# Ensure sibling pipeline imports resolve cleanly regardless of cwd
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from src.pipeline import blender_utils as _bu
except ImportError:  # pragma: no cover - fallback for isolated syntax checks
    _bu = None  # type: ignore[assignment]


# Shared planet dimensions (single source of truth for Scenes 01, 05, 06)
EARTH_RADIUS: float = 10.0
CLOUD_RADIUS_HEALTHY: float = 10.048
CLOUD_RADIUS_ALTERED: float = 10.072


# ---------------------------------------------------------------------------
# Blender 4.x-safe local fallbacks (used only if blender_utils isn't loaded)
# ---------------------------------------------------------------------------

def ensure_collection(name: str) -> Any:
    if _bu is not None:
        return _bu.ensure_collection(name)
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(col)
    return col


def link_to_collection(obj: Any, col: Any) -> Any:
    if _bu is not None:
        return _bu.link_to_collection(obj, col)
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    if obj.name not in col.objects:
        col.objects.link(obj)
    return obj


def set_bsdf_input(bsdf: Any, name: str, value: Any) -> Any:
    if _bu is not None:
        return _bu.set_bsdf_input(bsdf, name, value)
    aliases = {
        "Specular IOR Level": ("Specular IOR Level", "Specular"),
        "Subsurface Weight": ("Subsurface Weight", "Subsurface"),
        "Transmission Weight": ("Transmission Weight", "Transmission"),
        "Coat Weight": ("Coat Weight", "Clearcoat"),
        "Emission Color": ("Emission Color", "Emission"),
    }
    for cand in aliases.get(name, (name,)):
        sock = bsdf.inputs.get(cand)
        if sock is not None:
            sock.default_value = value
            return sock
    return None


def get_bsdf_input(bsdf: Any, name: str) -> Any:
    if _bu is not None and hasattr(_bu, "get_bsdf_input"):
        return _bu.get_bsdf_input(bsdf, name)
    aliases = {
        "Specular IOR Level": ("Specular IOR Level", "Specular"),
        "Subsurface Weight": ("Subsurface Weight", "Subsurface"),
        "Transmission Weight": ("Transmission Weight", "Transmission"),
        "Coat Weight": ("Coat Weight", "Clearcoat"),
        "Emission Color": ("Emission Color", "Emission"),
    }
    for cand in aliases.get(name, (name,)):
        sock = bsdf.inputs.get(cand)
        if sock is not None:
            return sock
    return None


def load_image_cached(filepath: str, colorspace: str = "sRGB") -> Any:
    if _bu is not None:
        return _bu.load_image_cached(filepath, colorspace=colorspace)
    path = Path(filepath)
    if not path.is_file():
        return None
    img = bpy.data.images.load(str(path), check_existing=True)
    try:
        img.colorspace_settings.name = colorspace
    except Exception:
        pass
    return img


def point_at(obj: Any, target: Sequence[float]) -> None:
    if _bu is not None:
        _bu.point_at(obj, target)
        return
    direction = Vector(target) - obj.location
    if direction.length > 1e-6:
        obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def create_camera(
    name: str,
    loc: Sequence[float],
    target: Sequence[float],
    lens_mm: float = 50.0,
    clip_start: float = 0.05,
    clip_end: float = 2000.0,
) -> Any:
    if _bu is not None:
        return _bu.create_camera(
            name=name,
            loc=loc,
            target=target,
            lens_mm=lens_mm,
            fstop=11.0,
            clip_start=clip_start,
            clip_end=clip_end,
            use_dof=False,
            make_active=True,
        )
    cam_data = bpy.data.cameras.new(name)
    cam_data.lens = float(lens_mm)
    cam_data.clip_start = float(clip_start)
    cam_data.clip_end = float(clip_end)
    cam_obj = bpy.data.objects.new(name, cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)
    cam_obj.location = Vector(loc)
    point_at(cam_obj, target)
    bpy.context.scene.camera = cam_obj
    return cam_obj


def set_bezier_auto_clamped(id_block: Any) -> None:
    """Force smooth auto-clamped Bezier interpolation on all f-curves."""
    anim = getattr(id_block, "animation_data", None)
    if anim is None or anim.action is None:
        return
    fcurves = getattr(anim.action, "fcurves", None)
    if not fcurves:
        return
    for fc in fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "BEZIER"
            try:
                kp.handle_left_type = "AUTO_CLAMPED"
                kp.handle_right_type = "AUTO_CLAMPED"
            except Exception:
                pass
        fc.update()


def setup_compositor(
    scene: Any,
    glare_threshold: float = 1.35,
    glare_mix: float = -0.62,
    glare_size: int = 7,
    saturation: float = 1.04,
    contrast: float = 0.04,
    vignette: bool = True,
    vignette_strength: float = 0.28,
    fade_in_frames: int = 0,
    fade_out_frames: int = 0,
    total_frames: Optional[int] = None,
) -> None:
    if _bu is not None:
        _bu.setup_cinematic_compositor(
            scene,
            glare_threshold=glare_threshold,
            glare_mix=glare_mix,
            glare_size=glare_size,
            saturation=saturation,
            contrast=contrast,
            vignette=vignette,
            vignette_strength=vignette_strength,
            fade_in_frames=fade_in_frames,
            fade_out_frames=fade_out_frames,
            total_frames=total_frames,
        )
        return
    scene.use_nodes = True


def mix_rgba(
    nodes: Any,
    links: Any,
    blend_type: str = "MIX",
    factor: Any = 0.5,
    color_a: Any = (0.0, 0.0, 0.0, 1.0),
    color_b: Any = (1.0, 1.0, 1.0, 1.0),
    clamp_factor: bool = True,
    clamp_result: bool = False,
    location: Tuple[float, float] = (0.0, 0.0),
) -> Any:
    """Blender 4.x-safe RGBA ShaderNodeMix helper (avoids duplicate socket names)."""
    node = nodes.new("ShaderNodeMix")
    node.data_type = "RGBA"
    node.blend_type = blend_type
    node.clamp_factor = clamp_factor
    node.clamp_result = clamp_result
    node.location = location

    fac_in = node.inputs[0]
    a_in = node.inputs[6]
    b_in = node.inputs[7]

    if hasattr(factor, "node"):
        links.new(factor, fac_in)
    else:
        fac_in.default_value = float(factor)

    if hasattr(color_a, "node"):
        links.new(color_a, a_in)
    else:
        a_in.default_value = _ensure_rgba(color_a)

    if hasattr(color_b, "node"):
        links.new(color_b, b_in)
    else:
        b_in.default_value = _ensure_rgba(color_b)

    return node


def _ensure_rgba(col: Sequence[float]) -> Tuple[float, float, float, float]:
    if len(col) == 4:
        return (float(col[0]), float(col[1]), float(col[2]), float(col[3]))
    return (float(col[0]), float(col[1]), float(col[2]), 1.0)


def make_math(
    nodes: Any,
    links: Any,
    operation: str,
    val_a: Any = 0.0,
    val_b: Any = 0.0,
    use_clamp: bool = False,
    location: Tuple[float, float] = (0.0, 0.0),
) -> Any:
    node = nodes.new("ShaderNodeMath")
    node.operation = operation
    node.use_clamp = use_clamp
    node.location = location
    if hasattr(val_a, "node"):
        links.new(val_a, node.inputs[0])
    else:
        node.inputs[0].default_value = float(val_a)
    if len(node.inputs) > 1:
        if hasattr(val_b, "node"):
            links.new(val_b, node.inputs[1])
        else:
            node.inputs[1].default_value = float(val_b)
    return node


def make_map_range(
    nodes: Any,
    links: Any,
    value: Any,
    from_min: float,
    from_max: float,
    to_min: float = 0.0,
    to_max: float = 1.0,
    interpolation: str = "SMOOTHSTEP",
    clamp: bool = True,
    location: Tuple[float, float] = (0.0, 0.0),
) -> Any:
    node = nodes.new("ShaderNodeMapRange")
    node.clamp = clamp
    try:
        node.interpolation_type = interpolation
    except Exception:
        node.interpolation_type = "LINEAR"
    node.location = location
    node.inputs[1].default_value = float(from_min)
    node.inputs[2].default_value = float(from_max)
    node.inputs[3].default_value = float(to_min)
    node.inputs[4].default_value = float(to_max)
    if hasattr(value, "node"):
        links.new(value, node.inputs[0])
    else:
        node.inputs[0].default_value = float(value)
    return node


def _build_sun_dot_nodes(
    nodes: Any,
    links: Any,
    sun_dir_init: Sequence[float],
    location: Tuple[float, float] = (-1100.0, -500.0),
) -> Tuple[Any, Any]:
    """Create Geometry.Normal dot CombineXYZ(sun_dir) inside a shader tree.

    Returns ``(dot_output_socket, sun_dir_combine_node)`` so the caller can
    keyframe ``sun_dir_combine_node.inputs[0..2]`` to stay 100% synced with
    the Sun lamp on every frame.
    """
    geom = nodes.new("ShaderNodeNewGeometry")
    geom.location = (location[0], location[1] + 120)

    sun_vec = Vector(sun_dir_init).normalized()
    sun_node = nodes.new("ShaderNodeCombineXYZ")
    sun_node.name = "SunDirectionVec"
    sun_node.label = "Sun Direction (Toward Sun)"
    sun_node.location = (location[0], location[1] - 60)
    sun_node.inputs[0].default_value = float(sun_vec.x)
    sun_node.inputs[1].default_value = float(sun_vec.y)
    sun_node.inputs[2].default_value = float(sun_vec.z)

    dot_node = nodes.new("ShaderNodeVectorMath")
    dot_node.operation = "DOT_PRODUCT"
    dot_node.location = (location[0] + 220, location[1] + 20)
    links.new(geom.outputs["Normal"], dot_node.inputs[0])
    links.new(sun_node.outputs["Vector"], dot_node.inputs[1])

    return dot_node.outputs["Value"], sun_node


def keyframe_sun_dir_nodes(
    sun_obj: Any,
    sun_dir_nodes: Sequence[Any],
    frames: Sequence[int],
) -> None:
    """Sync shader CombineXYZ sun-direction nodes with a (possibly animated) Sun."""
    scene = bpy.context.scene
    for frame in frames:
        scene.frame_set(frame)
        # In Blender, SUN lamps shine along local -Z, so local +Z points toward the Sun
        vec = (sun_obj.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
        for node in sun_dir_nodes:
            if node is None:
                continue
            for idx, val in enumerate((vec.x, vec.y, vec.z)):
                node.inputs[idx].default_value = float(val)
                node.inputs[idx].keyframe_insert(data_path="default_value", frame=frame)
    scene.frame_set(1)


def add_sun_lamp(
    name: str,
    dir_toward_sun: Sequence[float],
    energy: float = 5.5,
    color: Sequence[float] = (1.0, 0.96, 0.90),
    angle_deg: float = 0.54,
    collection: Optional[Any] = None,
) -> Any:
    """Create a distant directional Sun lamp shining from ``dir_toward_sun``."""
    light_data = bpy.data.lights.new(name=name, type="SUN")
    light_data.energy = float(energy)
    light_data.color = tuple(float(c) for c in color[:3])
    light_data.angle = math.radians(float(angle_deg))

    light_obj = bpy.data.objects.new(name=name, object_data=light_data)
    col = collection if collection is not None else bpy.context.scene.collection
    col.objects.link(light_obj)

    sun_vec = Vector(dir_toward_sun).normalized()
    # Local -Z shines opposite sun_vec (so local +Z points toward sun_vec)
    light_obj.location = sun_vec * 100.0
    light_obj.rotation_euler = (-sun_vec).to_track_quat("-Z", "Y").to_euler()
    return light_obj


def create_uv_sphere(
    name: str,
    radius: float,
    segments: int,
    rings: int,
    collection: Any,
    rotation_z_deg: float = 0.0,
) -> Any:
    """Create a smooth-shaded high-subdivision UV sphere for planets/shells."""
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=int(segments),
        ring_count=int(rings),
        radius=float(radius),
        location=(0.0, 0.0, 0.0),
    )
    obj = bpy.context.active_object
    obj.name = name
    obj.rotation_euler = (0.0, 0.0, math.radians(float(rotation_z_deg)))
    # Smooth shading without relying on context-sensitive mesh ops
    mesh = obj.data
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    link_to_collection(obj, collection)
    return obj


def _detect_image_has_meaningful_alpha(img: Any) -> bool:
    """Return True if an RGBA texture actually carries alpha transparency variation."""
    if img is None:
        return False
    try:
        if getattr(img, "channels", 3) < 4:
            return False
        w, h = img.size[0], img.size[1]
        if w == 0 or h == 0:
            return False
        # Fast sparse probe on pixel buffer without allocating huge Python lists
        total_pixels = w * h
        step = max(1, total_pixels // 2048)
        pixels = img.pixels
        min_a = 1.0
        max_a = 0.0
        for p in range(0, total_pixels, step):
            a = pixels[p * 4 + 3]
            if a < min_a:
                min_a = a
            if a > max_a:
                max_a = a
            if max_a - min_a > 0.15:
                return True
        return (max_a - min_a) > 0.08
    except Exception:
        return False


def _create_image_node(
    nodes: Any,
    img: Any,
    extension: str = "REPEAT",
    interpolation: str = "Linear",
    location: Tuple[float, float] = (0.0, 0.0),
) -> Any:
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.extension = extension
    tex.interpolation = interpolation
    tex.location = location
    return tex


# ---------------------------------------------------------------------------
# Deep-space starfield world shader
# ---------------------------------------------------------------------------

def build_starfield_world(
    scene: Any,
    brightness: float = 1.0,
    milky_way_strength: float = 0.022,
    background_floor: float = 0.00025,
    anim_brightness_keyframes: Optional[Dict[int, float]] = None,
) -> Any:
    """Build a crisp, photorealistic deep-space world shader with realistic stars.

    Features two scales of pinpoint Voronoi stars with subtle blackbody color
    temperatures (cool blue-white, white, soft gold, faint amber) and a delicate
    tilted Milky Way dust band over pitch-black cosmic void.
    """
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("SpaceWorld")
        scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    nodes.clear()

    tex_coord = nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-1350, 0)

    # Layer 1: Primary bright pinpoint stars (realistic color temperatures)
    vor1 = nodes.new("ShaderNodeTexVoronoi")
    vor1.location = (-1060, 260)
    vor1.feature = "F1"
    vor1.inputs["Scale"].default_value = 115.0
    vor1.inputs["Randomness"].default_value = 0.96
    links.new(tex_coord.outputs["Generated"], vor1.inputs["Vector"])

    star_core1 = make_map_range(
        nodes, links, vor1.outputs["Distance"], 0.0, 0.145, 1.0, 0.0,
        interpolation="SMOOTHSTEP", clamp=True, location=(-820, 320),
    )
    star_sharp1 = make_math(
        nodes, links, "POWER", star_core1.outputs["Result"], 2.0,
        use_clamp=True, location=(-620, 320),
    )

    # Brightness variation mask so only sparse stars pop brilliantly
    sep_col = nodes.new("ShaderNodeSeparateColor")
    sep_col.location = (-820, 120)
    links.new(vor1.outputs["Color"], sep_col.inputs["Color"])

    star_keep = make_map_range(
        nodes, links, sep_col.outputs["Green"], 0.18, 0.92, 0.0, 1.0,
        interpolation="LINEAR", clamp=True, location=(-620, 120),
    )
    star_gain1 = make_math(
        nodes, links, "MULTIPLY", star_sharp1.outputs["Value"],
        make_math(nodes, links, "POWER", star_keep.outputs["Result"], 1.35, location=(-440, 120)).outputs["Value"],
        location=(-240, 240),
    )

    # Blackbody-inspired subtle star tints from Voronoi color Red channel
    ramp_col = nodes.new("ShaderNodeValToRGB")
    ramp_col.location = (-560, 500)
    elems = ramp_col.color_ramp.elements
    elems[0].position = 0.0
    elems[0].color = (0.68, 0.80, 1.0, 1.0)  # Blue-white O/B
    elems[1].position = 1.0
    elems[1].color = (1.0, 0.80, 0.58, 1.0)  # Pale warm K/M
    e_mid1 = ramp_col.color_ramp.elements.new(0.45)
    e_mid1.color = (0.97, 0.98, 1.0, 1.0)    # Pure white A/F
    e_mid2 = ramp_col.color_ramp.elements.new(0.78)
    e_mid2.color = (1.0, 0.94, 0.82, 1.0)    # Warm cream G
    links.new(sep_col.outputs["Red"], ramp_col.inputs["Fac"])

    primary_stars = mix_rgba(
        nodes, links, "MULTIPLY", 1.0, ramp_col.outputs["Color"],
        star_gain1.outputs["Value"], location=(-20, 320),
    )

    # Layer 2: Dense faint background dust stars
    vor2 = nodes.new("ShaderNodeTexVoronoi")
    vor2.location = (-1060, -80)
    vor2.feature = "F1"
    vor2.inputs["Scale"].default_value = 260.0
    vor2.inputs["Randomness"].default_value = 1.0
    links.new(tex_coord.outputs["Generated"], vor2.inputs["Vector"])

    star_core2 = make_map_range(
        nodes, links, vor2.outputs["Distance"], 0.0, 0.13, 0.72, 0.0,
        interpolation="SMOOTHSTEP", clamp=True, location=(-820, -80),
    )
    star_sharp2 = make_math(
        nodes, links, "POWER", star_core2.outputs["Result"], 3.0,
        use_clamp=True, location=(-620, -80),
    )
    sep_col2 = nodes.new("ShaderNodeSeparateColor")
    sep_col2.location = (-820, -240)
    links.new(vor2.outputs["Color"], sep_col2.inputs["Color"])
    faint_keep = make_map_range(
        nodes, links, sep_col2.outputs["Blue"], 0.45, 1.0, 0.0, 1.0,
        interpolation="LINEAR", clamp=True, location=(-620, -240),
    )
    star_gain2 = make_math(
        nodes, links, "MULTIPLY", star_sharp2.outputs["Value"],
        faint_keep.outputs["Result"], location=(-400, -140),
    )

    faint_stars = mix_rgba(
        nodes, links, "MULTIPLY", 1.0, (0.86, 0.90, 0.98, 1.0),
        star_gain2.outputs["Value"], location=(-180, -100),
    )

    # Layer 3: Ultra-subtle tilted Milky Way band (zero neon noise!)
    mapping_mw = nodes.new("ShaderNodeMapping")
    mapping_mw.location = (-1140, -520)
    mapping_mw.inputs["Rotation"].default_value = (
        math.radians(32.0), math.radians(-18.0), math.radians(22.0)
    )
    links.new(tex_coord.outputs["Generated"], mapping_mw.inputs["Vector"])

    sep_mw = nodes.new("ShaderNodeSeparateXYZ")
    sep_mw.location = (-940, -480)
    links.new(mapping_mw.outputs["Vector"], sep_mw.inputs["Vector"])

    abs_z = make_math(nodes, links, "ABSOLUTE", sep_mw.outputs["Z"], location=(-760, -480))
    band = make_map_range(
        nodes, links, abs_z.outputs["Value"], 0.0, 0.34, 1.0, 0.0,
        interpolation="SMOOTHSTEP", clamp=True, location=(-580, -480),
    )
    band_pow = make_math(nodes, links, "POWER", band.outputs["Result"], 2.3, location=(-400, -480))

    mw_noise = nodes.new("ShaderNodeTexNoise")
    mw_noise.location = (-940, -680)
    mw_noise.noise_type = "FBM"
    mw_noise.inputs["Scale"].default_value = 6.5
    mw_noise.inputs["Detail"].default_value = 7.0
    mw_noise.inputs["Roughness"].default_value = 0.62
    mw_noise.inputs["Distortion"].default_value = 0.35
    links.new(mapping_mw.outputs["Vector"], mw_noise.inputs["Vector"])

    dust_ramp = make_map_range(
        nodes, links, mw_noise.outputs["Fac"], 0.36, 0.78, 0.0, milky_way_strength,
        interpolation="SMOOTHSTEP", clamp=True, location=(-620, -680),
    )
    mw_intensity = make_math(
        nodes, links, "MULTIPLY", band_pow.outputs["Value"],
        dust_ramp.outputs["Result"], location=(-240, -560),
    )

    mw_color = mix_rgba(
        nodes, links, "MULTIPLY", 1.0, (0.58, 0.66, 0.88, 1.0),
        mw_intensity.outputs["Value"], location=(-60, -540),
    )

    # Combine stars + Milky Way + tiny pitch-black void floor
    stars_sum = mix_rgba(
        nodes, links, "ADD", 1.0, primary_stars.outputs[2],
        faint_stars.outputs[2], location=(180, 120),
    )
    sky_sum = mix_rgba(
        nodes, links, "ADD", 1.0, stars_sum.outputs[2],
        mw_color.outputs[2], location=(360, 0),
    )
    sky_final = mix_rgba(
        nodes, links, "ADD", 1.0, sky_sum.outputs[2],
        (background_floor, background_floor * 1.15, background_floor * 1.5, 1.0),
        location=(540, 0),
    )
    sky_final.name = "SkyFloorMix"

    bg = nodes.new("ShaderNodeBackground")
    bg.name = "StarfieldBackground"
    bg.location = (740, 0)
    bg.inputs["Strength"].default_value = float(brightness)
    links.new(sky_final.outputs[2], bg.inputs["Color"])

    out = nodes.new("ShaderNodeOutputWorld")
    out.location = (940, 0)
    links.new(bg.outputs["Background"], out.inputs["Surface"])

    if anim_brightness_keyframes:
        for frame, val in sorted(anim_brightness_keyframes.items()):
            bg.inputs["Strength"].default_value = float(val)
            bg.inputs["Strength"].keyframe_insert(data_path="default_value", frame=int(frame))
        set_bezier_auto_clamped(world.node_tree)

    return world


# ---------------------------------------------------------------------------
# Earth surface shader (healthy & altered modes)
# ---------------------------------------------------------------------------

def build_earth_material(
    name: str,
    textures_dir: str,
    altered: bool = False,
    sun_dir_init: Sequence[float] = (-0.62, -0.70, 0.35),
    city_lights_strength: Optional[float] = None,
) -> Tuple[Any, Any, Any]:
    """Build photorealistic Earth surface material with sun-locked night lights.

    Returns ``(material, sun_dir_combine_node, city_strength_socket)``.
    Gracefully falls back to multi-octave procedural shaders if textures are
    not yet present.
    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    tex_coord = nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-1600, 120)

    # Sun dot product: +1 at subsolar point, 0 at terminator, -1 at midnight
    dot_out, sun_dir_node = _build_sun_dot_nodes(
        nodes, links, sun_dir_init=sun_dir_init, location=(-1420, -680)
    )

    # Texture paths
    albedo_file = "earth_altered_albedo.png" if altered else "earth_albedo.png"
    albedo_img = load_image_cached(os.path.join(textures_dir, albedo_file), "sRGB")
    if altered and albedo_img is None:
        albedo_img = load_image_cached(os.path.join(textures_dir, "earth_albedo.png"), "sRGB")

    bump_img = load_image_cached(os.path.join(textures_dir, "earth_bump.png"), "Non-Color")
    rough_img = load_image_cached(os.path.join(textures_dir, "earth_roughness.png"), "Non-Color")
    lights_img = load_image_cached(os.path.join(textures_dir, "earth_lights.png"), "sRGB")

    # --- Albedo ---
    if albedo_img is not None:
        alb_node = _create_image_node(nodes, albedo_img, location=(-1200, 420))
        links.new(tex_coord.outputs["UV"], alb_node.inputs["Vector"])
        albedo_sock = alb_node.outputs["Color"]
    else:
        # Procedural fallback so syntax checks / early tests look credible
        proc_n = nodes.new("ShaderNodeTexNoise")
        proc_n.location = (-1250, 420)
        proc_n.noise_type = "FBM"
        proc_n.inputs["Scale"].default_value = 3.2
        proc_n.inputs["Detail"].default_value = 8.0
        proc_n.inputs["Roughness"].default_value = 0.58
        links.new(tex_coord.outputs["Object"], proc_n.inputs["Vector"])

        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.location = (-1000, 420)
        e0, e1 = ramp.color_ramp.elements[0], ramp.color_ramp.elements[1]
        if altered:
            e0.position, e0.color = 0.44, (0.04, 0.06, 0.07, 1.0)
            e1.position, e1.color = 0.62, (0.28, 0.21, 0.14, 1.0)
        else:
            e0.position, e0.color = 0.46, (0.018, 0.075, 0.22, 1.0)
            e1.position, e1.color = 0.56, (0.14, 0.24, 0.11, 1.0)
            ec = ramp.color_ramp.elements.new(0.50)
            ec.color = (0.04, 0.18, 0.30, 1.0)
        links.new(proc_n.outputs["Fac"], ramp.inputs["Fac"])
        albedo_sock = ramp.outputs["Color"]

    # Grade altered Earth gently cooler/ochre-ashy so cataclysm reads unmistakably
    if altered:
        hsv_alt = nodes.new("ShaderNodeHueSaturation")
        hsv_alt.location = (-820, 420)
        hsv_alt.inputs["Saturation"].default_value = 0.86
        hsv_alt.inputs["Value"].default_value = 0.78
        links.new(albedo_sock, hsv_alt.inputs["Color"])
        albedo_sock = mix_rgba(
            nodes, links, "MULTIPLY", 0.32, hsv_alt.outputs["Color"],
            (0.95, 0.78, 0.58, 1.0), location=(-640, 420),
        ).outputs[2]
    else:
        hsv_ok = nodes.new("ShaderNodeHueSaturation")
        hsv_ok.location = (-820, 420)
        hsv_ok.inputs["Saturation"].default_value = 1.08
        hsv_ok.inputs["Value"].default_value = 1.02
        links.new(albedo_sock, hsv_ok.inputs["Color"])
        albedo_sock = hsv_ok.outputs["Color"]

    # Subtle golden/amber (or ochre-red) atmospheric reddening near the terminator
    term_lo = make_map_range(
        nodes, links, dot_out, -0.08, 0.07, 0.0, 1.0,
        interpolation="SMOOTHSTEP", clamp=True, location=(-960, -420),
    )
    term_hi = make_map_range(
        nodes, links, dot_out, 0.07, 0.26, 1.0, 0.0,
        interpolation="SMOOTHSTEP", clamp=True, location=(-960, -240),
    )
    term_band = make_math(
        nodes, links, "MULTIPLY", term_lo.outputs["Result"], term_hi.outputs["Result"],
        use_clamp=True, location=(-760, -340),
    )
    term_tint = (1.0, 0.52, 0.28, 1.0) if altered else (1.0, 0.68, 0.44, 1.0)
    term_mix = mix_rgba(
        nodes, links, "MULTIPLY",
        make_math(nodes, links, "MULTIPLY", term_band.outputs["Value"],
                  0.48 if altered else 0.32, location=(-560, -340)).outputs["Value"],
        albedo_sock, term_tint, location=(-420, 380),
    )
    final_albedo = term_mix.outputs[2]

    # --- Roughness (sharp glint on oceans, matte land/ice) ---
    if rough_img is not None:
        rgh_node = _create_image_node(nodes, rough_img, location=(-1200, 60))
        links.new(tex_coord.outputs["UV"], rgh_node.inputs["Vector"])
        rgh_raw = rgh_node.outputs["Color"]
    else:
        rgh_noise = nodes.new("ShaderNodeTexNoise")
        rgh_noise.location = (-1200, 60)
        rgh_noise.inputs["Scale"].default_value = 3.2
        rgh_noise.inputs["Detail"].default_value = 6.0
        links.new(tex_coord.outputs["Object"], rgh_noise.inputs["Vector"])
        rgh_raw = rgh_noise.outputs["Fac"]

    if altered:
        # Muddy, sediment-churned oceans still catch dim warm glint but rougher
        rgh_map = make_map_range(
            nodes, links, rgh_raw, 0.16, 0.82, 0.24, 0.94,
            interpolation="LINEAR", clamp=True, location=(-740, 60),
        )
    else:
        # Crisp photorealistic ocean sun glint (0.11) vs matte continents (0.90)
        rgh_map = make_map_range(
            nodes, links, rgh_raw, 0.16, 0.82, 0.11, 0.90,
            interpolation="LINEAR", clamp=True, location=(-740, 60),
        )

    # --- Bump / topographic micro-relief ---
    bump_node = nodes.new("ShaderNodeBump")
    bump_node.location = (-420, -100)
    bump_node.inputs["Strength"].default_value = 0.46 if altered else 0.36
    bump_node.inputs["Distance"].default_value = 0.085
    if bump_img is not None:
        bmp_tex = _create_image_node(nodes, bump_img, location=(-1200, -180))
        links.new(tex_coord.outputs["UV"], bmp_tex.inputs["Vector"])
        links.new(bmp_tex.outputs["Color"], bump_node.inputs["Height"])
    else:
        bmp_n = nodes.new("ShaderNodeTexNoise")
        bmp_n.location = (-1200, -180)
        bmp_n.inputs["Scale"].default_value = 18.0
        bmp_n.inputs["Detail"].default_value = 9.0
        links.new(tex_coord.outputs["Object"], bmp_n.inputs["Vector"])
        links.new(bmp_n.outputs["Fac"], bump_node.inputs["Height"])

    # --- Night-side city lights (strictly masked by Sun dot product!) ---
    # Transitions smoothly off right behind the twilight terminator
    night_mask_raw = make_map_range(
        nodes, links, dot_out, -0.22, 0.04, 1.0, 0.0,
        interpolation="SMOOTHSTEP", clamp=True, location=(-960, -680),
    )
    night_mask = make_math(
        nodes, links, "POWER", night_mask_raw.outputs["Result"], 1.35,
        use_clamp=True, location=(-760, -680),
    )

    if lights_img is not None:
        lts_tex = _create_image_node(nodes, lights_img, location=(-1200, -900))
        links.new(tex_coord.outputs["UV"], lts_tex.inputs["Vector"])
        lights_raw = lts_tex.outputs["Color"]
    else:
        lts_v = nodes.new("ShaderNodeTexVoronoi")
        lts_v.location = (-1200, -900)
        lts_v.inputs["Scale"].default_value = 55.0
        links.new(tex_coord.outputs["Object"], lts_v.inputs["Vector"])
        lts_map = make_map_range(
            nodes, links, lts_v.outputs["Distance"], 0.0, 0.14, 1.0, 0.0,
            interpolation="SMOOTHSTEP", clamp=True, location=(-980, -900),
        )
        lights_raw = lts_map.outputs["Result"]

    # Slight warm sodium/amber city hue variation
    city_tint = (1.0, 0.62, 0.28, 1.0) if altered else (1.0, 0.78, 0.46, 1.0)
    city_colored = mix_rgba(
        nodes, links, "MULTIPLY", 1.0, lights_raw, city_tint, location=(-720, -900),
    ).outputs[2]

    # For altered Earth, extinguish large patchy regions of the power grid
    city_final_mask = night_mask.outputs["Value"]
    if altered:
        outage = nodes.new("ShaderNodeTexNoise")
        outage.location = (-960, -1100)
        outage.noise_type = "FBM"
        outage.inputs["Scale"].default_value = 9.0
        outage.inputs["Detail"].default_value = 4.0
        outage.inputs["Roughness"].default_value = 0.65
        links.new(tex_coord.outputs["Object"], outage.inputs["Vector"])

        grid_alive = make_map_range(
            nodes, links, outage.outputs["Fac"], 0.49, 0.68, 0.0, 1.0,
            interpolation="SMOOTHSTEP", clamp=True, location=(-740, -1100),
        )
        city_final_mask = make_math(
            nodes, links, "MULTIPLY", city_final_mask, grid_alive.outputs["Result"],
            use_clamp=True, location=(-520, -820),
        ).outputs["Value"]

    city_em = mix_rgba(
        nodes, links, "MULTIPLY", 1.0, city_colored, city_final_mask,
        location=(-340, -760),
    )

    # --- Principled BSDF ---
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (20, 140)
    links.new(final_albedo, bsdf.inputs["Base Color"])
    links.new(rgh_map.outputs["Result"], bsdf.inputs["Roughness"])
    links.new(bump_node.outputs["Normal"], bsdf.inputs["Normal"])

    set_bsdf_input(bsdf, "IOR", 1.333)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.42 if altered else 0.56)
    set_bsdf_input(bsdf, "Coat Weight", 0.0)

    em_col_sock = get_bsdf_input(bsdf, "Emission Color")
    if em_col_sock is not None:
        links.new(city_em.outputs[2], em_col_sock)

    default_strength = 1.25 if altered else 5.4
    if city_lights_strength is not None:
        default_strength = float(city_lights_strength)
    em_str_sock = set_bsdf_input(bsdf, "Emission Strength", default_strength)

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (360, 140)
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    return mat, sun_dir_node, em_str_sock


# ---------------------------------------------------------------------------
# Drifting Cloud Shell shader (healthy & altered hyper-storm modes)
# ---------------------------------------------------------------------------

def build_clouds_material(
    name: str,
    textures_dir: str,
    altered: bool = False,
    sun_dir_init: Sequence[float] = (-0.62, -0.70, 0.35),
    opacity_scale: float = 1.0,
) -> Tuple[Any, Any]:
    """Build translucent drifting cloud layer casting crisp shadows on Earth."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    tex_coord = nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-1400, 100)

    dot_out, sun_dir_node = _build_sun_dot_nodes(
        nodes, links, sun_dir_init=sun_dir_init, location=(-1280, -480)
    )

    cloud_file = "earth_altered_clouds.png" if altered else "earth_clouds.png"
    cloud_img = load_image_cached(os.path.join(textures_dir, cloud_file), "Non-Color")
    if altered and cloud_img is None:
        cloud_img = load_image_cached(os.path.join(textures_dir, "earth_clouds.png"), "Non-Color")

    if cloud_img is not None:
        has_alpha = _detect_image_has_meaningful_alpha(cloud_img)
        cld_tex = _create_image_node(nodes, cloud_img, location=(-1080, 140))
        links.new(tex_coord.outputs["UV"], cld_tex.inputs["Vector"])
        if has_alpha:
            raw_density = cld_tex.outputs["Alpha"]
        else:
            rgb2bw = nodes.new("ShaderNodeRGBToBW")
            rgb2bw.location = (-800, 140)
            links.new(cld_tex.outputs["Color"], rgb2bw.inputs["Color"])
            raw_density = rgb2bw.outputs["Val"]
    else:
        proc = nodes.new("ShaderNodeTexNoise")
        proc.location = (-1080, 140)
        proc.noise_type = "FBM"
        proc.inputs["Scale"].default_value = 5.4 if altered else 4.8
        proc.inputs["Detail"].default_value = 9.0
        proc.inputs["Roughness"].default_value = 0.62
        proc.inputs["Distortion"].default_value = 1.15 if altered else 0.72
        links.new(tex_coord.outputs["Object"], proc.inputs["Vector"])
        raw_density = proc.outputs["Fac"]

    # Crisp wispy cloud edge shaping
    if altered:
        dens_map = make_map_range(
            nodes, links, raw_density, 0.14, 0.82, 0.0, 0.96 * opacity_scale,
            interpolation="SMOOTHSTEP", clamp=True, location=(-580, 140),
        )
    else:
        dens_map = make_map_range(
            nodes, links, raw_density, 0.18, 0.84, 0.0, 0.90 * opacity_scale,
            interpolation="SMOOTHSTEP", clamp=True, location=(-580, 140),
        )
    density_sock = make_math(
        nodes, links, "MINIMUM", dens_map.outputs["Result"], 1.0,
        use_clamp=True, location=(-360, 140),
    ).outputs["Value"]

    # Sunset warm edge scatter along terminator
    t_lo = make_map_range(
        nodes, links, dot_out, -0.10, 0.06, 0.0, 1.0,
        interpolation="SMOOTHSTEP", clamp=True, location=(-820, -340),
    )
    t_hi = make_map_range(
        nodes, links, dot_out, 0.06, 0.24, 1.0, 0.0,
        interpolation="SMOOTHSTEP", clamp=True, location=(-820, -160),
    )
    t_band = make_math(
        nodes, links, "MULTIPLY", t_lo.outputs["Result"], t_hi.outputs["Result"],
        use_clamp=True, location=(-600, -260),
    )

    base_col = (0.76, 0.68, 0.58, 1.0) if altered else (0.94, 0.96, 1.0, 1.0)
    sunset_col = (0.98, 0.48, 0.22, 1.0) if altered else (1.0, 0.66, 0.42, 1.0)
    cloud_col = mix_rgba(
        nodes, links, "MIX",
        make_math(nodes, links, "MULTIPLY", t_band.outputs["Value"],
                  0.68 if altered else 0.52, location=(-400, -260)).outputs["Value"],
        base_col, sunset_col, location=(-200, -80),
    )

    # Subtle 3D cloud-top relief bump
    cbump = nodes.new("ShaderNodeBump")
    cbump.location = (-220, 260)
    cbump.inputs["Strength"].default_value = 0.22 if altered else 0.14
    cbump.inputs["Distance"].default_value = 0.04
    links.new(raw_density, cbump.inputs["Height"])

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (40, -20)
    links.new(cloud_col.outputs[2], bsdf.inputs["Base Color"])
    links.new(cbump.outputs["Normal"], bsdf.inputs["Normal"])
    set_bsdf_input(bsdf, "Roughness", 0.94)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.06)
    set_bsdf_input(bsdf, "Subsurface Weight", 0.0)

    transp = nodes.new("ShaderNodeBsdfTransparent")
    transp.location = (40, 220)

    mix_sh = nodes.new("ShaderNodeMixShader")
    mix_sh.location = (340, 80)
    links.new(density_sock, mix_sh.inputs["Fac"])
    links.new(transp.outputs["BSDF"], mix_sh.inputs[1])
    links.new(bsdf.outputs["BSDF"], mix_sh.inputs[2])

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (560, 80)
    links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    # Ensure transparency works cleanly if ever previewed in EEVEE
    if hasattr(mat, "blend_method"):
        try:
            mat.blend_method = "BLEND"
        except Exception:
            pass

    return mat, sun_dir_node


# ---------------------------------------------------------------------------
# Analytic Rayleigh / Mie Atmospheric Halo Shell (zero outer hard edge!)
# ---------------------------------------------------------------------------

def build_atmosphere_halo(
    name: str,
    shell_radius: float,
    earth_radius: float,
    color_limb: Sequence[float],
    color_zenith: Sequence[float],
    color_twilight: Sequence[float],
    peak_strength: float,
    sun_dir_init: Sequence[float],
    collection: Any,
    twilight_weight: float = 0.50,
    night_leak: float = 0.035,
    inner_falloff_power: float = 2.6,
    outer_feather: float = 0.92,
    segments: int = 128,
    rings: int = 64,
) -> Tuple[Any, Any, Any]:
    """Create a physically motivated thin Rayleigh/Mie glowing halo shell.

    Uses ``mu = dot(N, I)`` and the exact geometric tangent angle
    ``mu_limb = sqrt(1 - (R_earth / R_shell)^2)`` so brightness peaks right at
    Earth's curved horizon limb and smoothly reaches **exact zero** before the
    outer shell edge (eliminating any visible hard bubble silhouette).

    Returns ``(shell_object, sun_dir_combine_node, emission_strength_socket)``.
    """
    obj = create_uv_sphere(name, shell_radius, segments, rings, collection)
    obj.visible_shadow = False
    obj.visible_diffuse = False
    obj.visible_glossy = False
    obj.visible_transmission = False
    obj.visible_volume_scatter = False

    mat = bpy.data.materials.new(name=f"Mat_{name}")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    geom = nodes.new("ShaderNodeNewGeometry")
    geom.location = (-1350, 260)

    # Front-face dot(N, I): 1.0 at planet center, 0.0 at outer shell edge
    mu_dot = nodes.new("ShaderNodeVectorMath")
    mu_dot.operation = "DOT_PRODUCT"
    mu_dot.location = (-1120, 280)
    links.new(geom.outputs["Normal"], mu_dot.inputs[0])
    links.new(geom.outputs["Incoming"], mu_dot.inputs[1])

    # Clamp negative values (backfaces) to 0 so inside camera never sees a wall
    mu_front = make_math(
        nodes, links, "MAXIMUM", mu_dot.outputs["Value"], 0.0,
        use_clamp=True, location=(-920, 280),
    )

    ratio = min(0.996, float(earth_radius) / max(float(shell_radius), float(earth_radius) + 1e-4))
    mu_limb = math.sqrt(max(0.0, 1.0 - ratio * ratio))

    # Outer edge feather: exact zero at outer silhouette (mu -> 0), full at mu_limb
    outer_ramp = make_map_range(
        nodes, links, mu_front.outputs["Value"],
        0.0, max(0.04, mu_limb * outer_feather), 0.0, 1.0,
        interpolation="SMOOTHSTEP", clamp=True, location=(-700, 360),
    )
    outer_pow = make_math(
        nodes, links, "POWER", outer_ramp.outputs["Result"], 1.8,
        use_clamp=True, location=(-500, 360),
    )

    # Inner disk falloff: brightest at horizon limb, silky transparent aerial veil inward
    inner_ramp = make_map_range(
        nodes, links, mu_front.outputs["Value"],
        max(0.02, mu_limb * 0.86), 0.96, 1.0, 0.0,
        interpolation="SMOOTHSTEP", clamp=True, location=(-700, 160),
    )
    inner_pow = make_math(
        nodes, links, "POWER", inner_ramp.outputs["Result"], inner_falloff_power,
        use_clamp=True, location=(-500, 160),
    )

    limb_profile = make_math(
        nodes, links, "MULTIPLY", outer_pow.outputs["Value"], inner_pow.outputs["Value"],
        use_clamp=True, location=(-280, 260),
    )

    # Sun-side modulation (bright crescent limb, silky darkness behind terminator)
    sun_vec = Vector(sun_dir_init).normalized()
    sun_node = nodes.new("ShaderNodeCombineXYZ")
    sun_node.name = "SunDirectionVec"
    sun_node.location = (-1350, -260)
    sun_node.inputs[0].default_value = float(sun_vec.x)
    sun_node.inputs[1].default_value = float(sun_vec.y)
    sun_node.inputs[2].default_value = float(sun_vec.z)

    sun_dot = nodes.new("ShaderNodeVectorMath")
    sun_dot.operation = "DOT_PRODUCT"
    sun_dot.location = (-1120, -200)
    links.new(geom.outputs["Normal"], sun_dot.inputs[0])
    links.new(sun_node.outputs["Vector"], sun_dot.inputs[1])

    # Fade halo cleanly WITH the sunlit surface terminator (no floating smudge on dark limb!)
    day_ramp = make_map_range(
        nodes, links, sun_dot.outputs["Value"], 0.0, 0.44, night_leak, 1.0,
        interpolation="SMOOTHSTEP", clamp=True, location=(-700, -160),
    )

    # Warm twilight scatter band kept strictly along the sunlit terminator cusp
    tw_lo = make_map_range(
        nodes, links, sun_dot.outputs["Value"], 0.02, 0.14, 0.0, 1.0,
        interpolation="SMOOTHSTEP", clamp=True, location=(-700, -380),
    )
    tw_hi = make_map_range(
        nodes, links, sun_dot.outputs["Value"], 0.14, 0.34, 1.0, 0.0,
        interpolation="SMOOTHSTEP", clamp=True, location=(-700, -560),
    )
    tw_band = make_math(
        nodes, links, "MULTIPLY", tw_lo.outputs["Result"], tw_hi.outputs["Result"],
        use_clamp=True, location=(-460, -460),
    )

    # Color blend: bright cyan-blue limb -> deeper cobalt zenith -> warm sunset cusp
    col_grad = mix_rgba(
        nodes, links, "MIX", inner_pow.outputs["Value"],
        color_zenith, color_limb, location=(-180, -120),
    )
    col_final = mix_rgba(
        nodes, links, "MIX",
        make_math(nodes, links, "MULTIPLY", tw_band.outputs["Value"],
                  twilight_weight, use_clamp=True, location=(-240, -460)).outputs["Value"],
        col_grad.outputs[2], color_twilight, location=(40, -140),
    )

    # Mask out backfaces explicitly: Cycles flips Normal on backfaces, which
    # otherwise lights the far-side halo shell behind Earth's night limb!
    front_mask = make_math(
        nodes, links, "SUBTRACT", 1.0, geom.outputs["Backfacing"],
        use_clamp=True, location=(-240, 80),
    )

    # Combined intensity
    total_mask = make_math(
        nodes, links, "MULTIPLY",
        make_math(nodes, links, "MULTIPLY", limb_profile.outputs["Value"], day_ramp.outputs["Result"],
                  use_clamp=True, location=(-140, 260)).outputs["Value"],
        front_mask.outputs["Value"],
        use_clamp=True, location=(-20, 260),
    )
    em_strength_mult = make_math(
        nodes, links, "MULTIPLY", total_mask.outputs["Value"], peak_strength,
        use_clamp=False, location=(140, 260),
    )
    # Expose the constant multiplier socket so Scene 05 can smoothly ramp halo in
    strength_sock = em_strength_mult.inputs[1]

    emission = nodes.new("ShaderNodeEmission")
    emission.location = (340, 60)
    links.new(col_final.outputs[2], emission.inputs["Color"])
    links.new(em_strength_mult.outputs["Value"], emission.inputs["Strength"])

    transp = nodes.new("ShaderNodeBsdfTransparent")
    transp.location = (340, 240)

    # Additive scattering against deep space produces zero dark edge fringes
    add_sh = nodes.new("ShaderNodeAddShader")
    add_sh.location = (560, 140)
    links.new(transp.outputs["BSDF"], add_sh.inputs[0])
    links.new(emission.outputs["Emission"], add_sh.inputs[1])

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (760, 140)
    links.new(add_sh.outputs["Shader"], out.inputs["Surface"])

    obj.data.materials.append(mat)
    return obj, sun_node, strength_sock


def build_planet_assembly(
    textures_dir: str,
    collection: Any,
    sun_dir_init: Sequence[float],
    altered: bool = False,
    preview: bool = False,
    earth_rot_z_deg: float = 18.0,
    cloud_rot_z_deg: float = 24.0,
    city_lights_strength: Optional[float] = None,
) -> Dict[str, Any]:
    """Assemble Earth sphere + drifting clouds + multi-layer atmospheric halos."""
    earth_seg = 128 if preview else 256
    earth_rng = 64 if preview else 128
    shell_seg = 96 if preview else 160
    shell_rng = 48 if preview else 80

    earth_obj = create_uv_sphere(
        "Earth_Altered" if altered else "Earth_Healthy",
        EARTH_RADIUS, earth_seg, earth_rng, collection,
        rotation_z_deg=earth_rot_z_deg,
    )
    earth_mat, earth_sun_node, city_str_sock = build_earth_material(
        "Mat_Earth_Altered" if altered else "Mat_Earth_Healthy",
        textures_dir=textures_dir,
        altered=altered,
        sun_dir_init=sun_dir_init,
        city_lights_strength=city_lights_strength,
    )
    earth_obj.data.materials.append(earth_mat)

    cloud_r = CLOUD_RADIUS_ALTERED if altered else CLOUD_RADIUS_HEALTHY
    clouds_obj = create_uv_sphere(
        "Clouds_Altered" if altered else "Clouds_Healthy",
        cloud_r, shell_seg, shell_rng, collection,
        rotation_z_deg=cloud_rot_z_deg,
    )
    clouds_mat, clouds_sun_node = build_clouds_material(
        "Mat_Clouds_Altered" if altered else "Mat_Clouds_Healthy",
        textures_dir=textures_dir,
        altered=altered,
        sun_dir_init=sun_dir_init,
    )
    clouds_obj.data.materials.append(clouds_mat)

    if altered:
        # Inner dusty ochre-amber lower atmosphere + depleted dusty cyan upper rim
        halo_inner, halo_in_sun, halo_in_str = build_atmosphere_halo(
            name="Atmo_DustInner",
            shell_radius=10.19,
            earth_radius=EARTH_RADIUS,
            color_limb=(0.94, 0.54, 0.24, 1.0),
            color_zenith=(0.54, 0.30, 0.16, 1.0),
            color_twilight=(0.98, 0.46, 0.20, 1.0),
            peak_strength=2.05,
            sun_dir_init=sun_dir_init,
            collection=collection,
            twilight_weight=0.22,
            night_leak=0.002,
            inner_falloff_power=3.8,
            outer_feather=0.90,
            segments=shell_seg,
            rings=shell_rng,
        )
        halo_outer, halo_out_sun, halo_out_str = build_atmosphere_halo(
            name="Atmo_RayleighAltered",
            shell_radius=10.45,
            earth_radius=EARTH_RADIUS,
            color_limb=(0.40, 0.58, 0.78, 1.0),
            color_zenith=(0.14, 0.24, 0.44, 1.0),
            color_twilight=(0.86, 0.48, 0.26, 1.0),
            peak_strength=1.15,
            sun_dir_init=sun_dir_init,
            collection=collection,
            twilight_weight=0.18,
            night_leak=0.001,
            inner_falloff_power=3.5,
            outer_feather=0.88,
            segments=shell_seg,
            rings=shell_rng,
        )
    else:
        # Healthy vibrant Earth: crisp electric NASA cobalt-cyan limb + delicate outer Rayleigh bloom
        halo_inner, halo_in_sun, halo_in_str = build_atmosphere_halo(
            name="Atmo_RayleighInner",
            shell_radius=10.18,
            earth_radius=EARTH_RADIUS,
            color_limb=(0.28, 0.72, 1.0, 1.0),
            color_zenith=(0.08, 0.34, 0.90, 1.0),
            color_twilight=(1.0, 0.58, 0.30, 1.0),
            peak_strength=2.35,
            sun_dir_init=sun_dir_init,
            collection=collection,
            twilight_weight=0.16,
            night_leak=0.002,
            inner_falloff_power=4.0,
            outer_feather=0.92,
            segments=shell_seg,
            rings=shell_rng,
        )
        halo_outer, halo_out_sun, halo_out_str = build_atmosphere_halo(
            name="Atmo_RayleighOuter",
            shell_radius=10.44,
            earth_radius=EARTH_RADIUS,
            color_limb=(0.14, 0.48, 1.0, 1.0),
            color_zenith=(0.05, 0.22, 0.78, 1.0),
            color_twilight=(0.94, 0.52, 0.28, 1.0),
            peak_strength=1.25,
            sun_dir_init=sun_dir_init,
            collection=collection,
            twilight_weight=0.14,
            night_leak=0.001,
            inner_falloff_power=3.6,
            outer_feather=0.88,
            segments=shell_seg,
            rings=shell_rng,
        )

    return {
        "earth": earth_obj,
        "clouds": clouds_obj,
        "halo_inner": halo_inner,
        "halo_outer": halo_outer,
        "sun_nodes": [earth_sun_node, clouds_sun_node, halo_in_sun, halo_out_sun],
        "halo_strength_sockets": [halo_in_str, halo_out_str],
        "city_strength_socket": city_str_sock,
    }


def animate_camera_with_roll(
    cam_obj: Any,
    waypoints: Sequence[Tuple[int, Sequence[float], Sequence[float], float]],
    lens_keyframes: Optional[Dict[int, float]] = None,
) -> None:
    """Animate camera along ``(frame, location, target, roll_deg)`` waypoints.

    Uses smooth auto-clamped Bezier curves and preserves continuous roll angle
    without Euler gimbal flips.
    """
    prev_euler = None
    for frame, loc, target, roll_deg in waypoints:
        cam_obj.location = Vector(loc)
        direction = Vector(target) - cam_obj.location
        base_quat = direction.to_track_quat("-Z", "Y")
        roll_quat = Euler((0.0, 0.0, math.radians(float(roll_deg))), "XYZ").to_quaternion()
        final_quat = base_quat @ roll_quat
        euler = final_quat.to_euler("XYZ", prev_euler) if prev_euler is not None else final_quat.to_euler("XYZ")
        prev_euler = euler

        cam_obj.rotation_euler = euler
        cam_obj.keyframe_insert(data_path="location", frame=int(frame))
        cam_obj.keyframe_insert(data_path="rotation_euler", frame=int(frame))

    if lens_keyframes:
        for frame, lens_mm in sorted(lens_keyframes.items()):
            cam_obj.data.lens = float(lens_mm)
            cam_obj.data.keyframe_insert(data_path="lens", frame=int(frame))

    set_bezier_auto_clamped(cam_obj)
    if cam_obj.data is not None:
        set_bezier_auto_clamped(cam_obj.data)


# ---------------------------------------------------------------------------
# Scene 01 Entry Point
# ---------------------------------------------------------------------------

def build_scene(
    config: Dict[str, Any],
    num_frames: int,
    fps: int,
    assets_dir: str,
    preview: bool = False,
) -> None:
    """Build Scene 01 (00-10s): Photorealistic Earth from orbit, slow push-in."""
    if bpy is None:
        raise RuntimeError("scene_01_orbit.build_scene must run inside Blender.")

    scene = bpy.context.scene
    textures_dir = os.path.join(assets_dir, "textures")
    col = ensure_collection("Scene01_Orbit")

    # Crisp starfield world with faint Milky Way band
    build_starfield_world(
        scene,
        brightness=2.80,
        milky_way_strength=0.018,
        background_floor=0.00014,
    )

    # Dramatic ~77° phase angle: blazing sunlit ocean/continents/glint + rich twilight city lights
    sun_dir = Vector((-0.26, -0.92, 0.28)).normalized()
    add_sun_lamp(
        name="Sun_Key",
        dir_toward_sun=sun_dir,
        energy=6.2,
        color=(1.0, 0.96, 0.88),
        angle_deg=0.54,
        collection=col,
    )

    # Assemble healthy vibrant Earth rotated so Atlantic/Europe/Mediterranean straddle terminator
    rig = build_planet_assembly(
        textures_dir=textures_dir,
        collection=col,
        sun_dir_init=sun_dir,
        altered=False,
        preview=preview,
        earth_rot_z_deg=-8.0,
        cloud_rot_z_deg=-1.0,
    )

    # Subtle living rotation of planet and faster drifting cloud deck
    earth = rig["earth"]
    clouds = rig["clouds"]
    earth.rotation_euler = (0.0, 0.0, math.radians(-8.0))
    earth.keyframe_insert(data_path="rotation_euler", frame=1)
    earth.rotation_euler = (0.0, 0.0, math.radians(-2.0))
    earth.keyframe_insert(data_path="rotation_euler", frame=num_frames)
    set_bezier_auto_clamped(earth)

    clouds.rotation_euler = (0.0, 0.0, math.radians(-1.0))
    clouds.keyframe_insert(data_path="rotation_euler", frame=1)
    clouds.rotation_euler = (0.0, 0.0, math.radians(8.5))
    clouds.keyframe_insert(data_path="rotation_euler", frame=num_frames)
    set_bezier_auto_clamped(clouds)

    # Subtle axial tilt for poetic natural framing
    axis_root = bpy.data.objects.new("Planet_TiltRig", None)
    axis_root.rotation_euler = (math.radians(-11.0), math.radians(16.0), 0.0)
    col.objects.link(axis_root)
    for key in ("earth", "clouds", "halo_inner", "halo_outer"):
        rig[key].parent = axis_root

    # Majestic orbital establishing frame pulling smoothly toward sunlit limb & terminator
    f_mid = max(2, int(round(num_frames * 0.50)))
    cam = create_camera(
        name="Cam_Orbit",
        loc=(37.5, -18.0, 8.8),
        target=(-0.5, -0.4, 0.3),
        lens_mm=48.0,
        clip_start=0.05,
        clip_end=1000.0,
    )
    link_to_collection(cam, col)

    animate_camera_with_roll(
        cam,
        waypoints=[
            (1,          (37.5, -18.0, 8.8), (-0.5, -0.4, 0.3), -2.8),
            (f_mid,      (31.2, -15.2, 7.5), (-1.1, -0.6, 0.6), -0.5),
            (num_frames, (25.4, -12.4, 6.2), (-1.8, -0.9, 0.9),  1.8),
        ],
        lens_keyframes={
            1: 48.0,
            num_frames: 52.0,
        },
    )

    # Subtle compositor bloom & filmic contrast (no fade-out on Scene 01)
    fade_in_sec = float(config.get("fade_in_sec", 0.0) or 0.0)
    setup_compositor(
        scene,
        glare_threshold=1.35,
        glare_mix=-0.62,
        glare_size=7,
        saturation=1.05,
        contrast=0.04,
        vignette=True,
        vignette_strength=0.26,
        fade_in_frames=int(round(fade_in_sec * fps)) if fade_in_sec > 0 else 0,
        fade_out_frames=0,
        total_frames=num_frames,
    )

    # Use slightly lower transparency bounces only where safe; halos + clouds need >= 6
    if scene.render.engine == "CYCLES":
        scene.cycles.transparent_max_bounces = max(8, scene.cycles.transparent_max_bounces)
