"""Shared Blender 4.0–4.3 utilities for 'Earth: The Final Rotation'.

Provides deterministic scene cleanup, render/color-management setup with safe
fallbacks (AgX / OIDN), Principled BSDF socket compatibility wrappers, camera
rigging + procedural shake, smooth Bezier keyframe animation, and a clean
cinematic compositor (no text, logos, watermarks, or title cards).
"""

from __future__ import annotations

import math
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

try:
    import bpy
    from mathutils import Euler, Vector
except ImportError as exc:  # pragma: no cover - allows syntax/import check outside Blender
    bpy = None  # type: ignore[assignment]
    Euler = None  # type: ignore[assignment]
    Vector = None  # type: ignore[assignment]
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


def _require_bpy() -> None:
    if bpy is None:
        raise RuntimeError(
            "This function must be executed inside Blender (bpy unavailable)."
        ) from _IMPORT_ERROR


def seed_everything(seed: int) -> random.Random:
    """Seed Python's global RNG and return an isolated Random instance."""
    random.seed(seed)
    return random.Random(seed)


def clear_scene() -> None:
    """Completely reset the active Blender file to a clean empty scene."""
    _require_bpy()
    bpy.ops.wm.read_factory_settings(use_empty=True)

    scene = bpy.context.scene
    # Ensure a world exists so shaders can attach safely
    if scene.world is None:
        world = bpy.data.worlds.new("World")
        scene.world = world

    # Defensive orphan purge
    for block_collection in (
        bpy.data.meshes,
        bpy.data.materials,
        bpy.data.images,
        bpy.data.lights,
        bpy.data.cameras,
        bpy.data.curves,
        bpy.data.textures,
        bpy.data.node_groups,
    ):
        for block in list(block_collection):
            if block.users == 0:
                block_collection.remove(block)


def ensure_collection(
    name: str, parent: Optional["bpy.types.Collection"] = None
) -> "bpy.types.Collection":
    """Return an existing collection or create and link a new one."""
    _require_bpy()
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        target_parent = parent if parent is not None else bpy.context.scene.collection
        target_parent.children.link(col)
    return col


def link_to_collection(
    obj: "bpy.types.Object", collection: "bpy.types.Collection"
) -> "bpy.types.Object":
    """Move an object cleanly into the given collection."""
    _require_bpy()
    for col in list(obj.users_collection):
        col.objects.unlink(obj)
    if obj.name not in collection.objects:
        collection.objects.link(obj)
    return obj


def load_image_cached(
    filepath: Union[str, os.PathLike[str]],
    colorspace: str = "sRGB",
) -> Optional["bpy.types.Image"]:
    """Load an image texture once (cached by resolved path) and set colorspace safely."""
    _require_bpy()
    path = Path(filepath).expanduser().resolve()
    if not path.is_file():
        return None

    for img in bpy.data.images:
        try:
            if img.filepath and Path(bpy.path.abspath(img.filepath)).resolve() == path:
                _apply_colorspace(img, colorspace)
                return img
        except OSError:
            continue

    img = bpy.data.images.load(str(path), check_existing=True)
    _apply_colorspace(img, colorspace)
    return img


def _apply_colorspace(img: "bpy.types.Image", colorspace: str) -> None:
    try:
        img.colorspace_settings.name = colorspace
    except Exception:
        # Fallback for older/non-standard OCIO configs
        if colorspace.lower() in ("non-color", "linear", "raw"):
            for candidate in ("Non-Color", "Linear Rec.709", "Linear", "Raw"):
                try:
                    img.colorspace_settings.name = candidate
                    return
                except Exception:
                    continue


def _set_enum_with_fallback(
    container: Any, attr: str, candidates: Sequence[str]
) -> Optional[str]:
    """Try setting an enum property from an ordered list of candidates."""
    for value in candidates:
        try:
            setattr(container, attr, value)
            return value
        except Exception:
            continue
    return None


def is_oidn_available() -> bool:
    """Check whether Blender's Cycles build supports OpenImageDenoise."""
    _require_bpy()
    try:
        import _cycles  # type: ignore[import-not-found]

        if hasattr(_cycles, "with_openimagedenoise"):
            return bool(_cycles.with_openimagedenoise)
    except Exception:
        pass
    try:
        bo = bpy.app.build_options
        if hasattr(bo, "openimagedenoise"):
            return bool(bo.openimagedenoise)
    except Exception:
        pass
    # Blender 4.x dynamic enum fallback: try setting denoiser on active scene
    try:
        c = bpy.context.scene.cycles
        prev = c.denoiser
        c.denoiser = "OPENIMAGEDENOISE"
        c.denoiser = prev
        return True
    except Exception:
        return False


def configure_cycles_cpu_fast(
    scene: "bpy.types.Scene",
    max_bounces: int = 6,
    diffuse_bounces: int = 2,
    glossy_bounces: int = 3,
    transmission_bounces: int = 4,
    transparent_bounces: int = 8,
    volume_bounces: int = 1,
) -> None:
    """Apply sensible CPU-friendly Cycles bounce and clamping defaults."""
    _require_bpy()
    c = scene.cycles
    c.device = "CPU"
    c.max_bounces = max_bounces
    c.diffuse_bounces = diffuse_bounces
    c.glossy_bounces = glossy_bounces
    c.transmission_bounces = transmission_bounces
    c.transparent_max_bounces = transparent_bounces
    c.volume_bounces = volume_bounces
    c.caustics_reflective = False
    c.caustics_refractive = False
    c.sample_clamp_direct = 10.0
    c.sample_clamp_indirect = 5.0
    c.use_light_tree = True if hasattr(c, "use_light_tree") else False


def configure_render(
    scene: "bpy.types.Scene",
    width: int,
    height: int,
    fps: int,
    samples: int,
    engine: str = "CYCLES",
    use_motion_blur: bool = True,
    shutter: float = 0.5,
    use_denoise: bool = True,
    color_look: str = "AgX - Medium High Contrast",
    exposure: float = 0.0,
    adaptive_sampling: bool = True,
    adaptive_threshold: float = 0.03,
    max_bounces: int = 6,
    diffuse_bounces: int = 2,
    glossy_bounces: int = 3,
    transmission_bounces: int = 4,
    transparent_bounces: int = 8,
    volume_bounces: int = 1,
    threads: Optional[int] = None,
) -> Dict[str, Any]:
    """Configure render engine, resolution, FPS, color management, and denoising.

    Returns a dict reporting the actual resolved engine, view_transform, look,
    and denoiser so callers can log honest runtime configuration.
    """
    _require_bpy()
    render = scene.render

    # Engine with safe Blender 4.0–4.3 EEVEE naming fallback
    engine_upper = engine.upper()
    if engine_upper in ("EEVEE", "BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        resolved_engine = _set_enum_with_fallback(
            render, "engine", ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE")
        )
    elif engine_upper == "WORKBENCH":
        resolved_engine = _set_enum_with_fallback(render, "engine", ("BLENDER_WORKBENCH",))
    else:
        resolved_engine = _set_enum_with_fallback(render, "engine", ("CYCLES",))

    render.resolution_x = int(width)
    render.resolution_y = int(height)
    render.resolution_percentage = 100
    render.pixel_aspect_x = 1.0
    render.pixel_aspect_y = 1.0
    render.fps = int(fps)
    render.fps_base = 1.0
    render.use_motion_blur = bool(use_motion_blur)
    render.motion_blur_shutter = float(shutter)
    render.use_persistent_data = True
    render.use_stamp = False  # Never burn metadata/watermarks into frames

    if threads is not None and threads > 0:
        render.threads_mode = "FIXED"
        render.threads = int(threads)
    else:
        render.threads_mode = "AUTO"

    # Output format defaults (runner may override filepath/format explicitly)
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGB"
    render.image_settings.color_depth = "8"
    render.image_settings.compression = 15

    # Cycles configuration
    resolved_denoiser = None
    if render.engine == "CYCLES":
        c = scene.cycles
        configure_cycles_cpu_fast(
            scene,
            max_bounces=max_bounces,
            diffuse_bounces=diffuse_bounces,
            glossy_bounces=glossy_bounces,
            transmission_bounces=transmission_bounces,
            transparent_bounces=transparent_bounces,
            volume_bounces=volume_bounces,
        )
        c.samples = int(samples)
        c.use_adaptive_sampling = bool(adaptive_sampling)
        c.adaptive_threshold = float(adaptive_threshold)
        c.use_denoising = bool(use_denoise)
        if use_denoise:
            if is_oidn_available():
                resolved_denoiser = _set_enum_with_fallback(
                    c, "denoiser", ("OPENIMAGEDENOISE", "NLM")
                )
                if resolved_denoiser == "OPENIMAGEDENOISE":
                    if hasattr(c, "denoising_input_passes"):
                        _set_enum_with_fallback(
                            c,
                            "denoising_input_passes",
                            ("RGB_ALBEDO_NORMAL", "RGB_ALBEDO", "RGB"),
                        )
                    if hasattr(c, "denoising_prefilter"):
                        _set_enum_with_fallback(
                            c, "denoising_prefilter", ("ACCURATE", "FAST", "NONE")
                        )
            else:
                resolved_denoiser = _set_enum_with_fallback(c, "denoiser", ("NLM",))
                if resolved_denoiser is None:
                    c.use_denoising = False
    elif render.engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        eevee = scene.eevee
        if hasattr(eevee, "taa_render_samples"):
            eevee.taa_render_samples = int(samples)

    # Color management: prefer AgX, fallback cleanly to Filmic -> Standard
    vs = scene.view_settings
    resolved_vt = _set_enum_with_fallback(
        vs, "view_transform", ("AgX", "Filmic", "Standard")
    )
    if resolved_vt == "AgX":
        look_candidates = (
            color_look,
            "AgX - Medium High Contrast",
            "AgX - High Contrast",
            "AgX - Base Contrast",
            "None",
        )
    elif resolved_vt == "Filmic":
        look_candidates = (
            color_look.replace("AgX - ", ""),
            "Medium High Contrast",
            "High Contrast",
            "None",
        )
    else:
        look_candidates = ("None",)
    resolved_look = _set_enum_with_fallback(vs, "look", look_candidates)
    vs.exposure = float(exposure)
    vs.gamma = 1.0

    # Ensure clean scene compositor/sequencer settings (no stale VSE strips)
    render.use_sequencer = False

    return {
        "engine": resolved_engine,
        "width": int(width),
        "height": int(height),
        "fps": int(fps),
        "samples": int(samples),
        "view_transform": resolved_vt,
        "look": resolved_look,
        "denoiser": resolved_denoiser,
        "motion_blur": bool(use_motion_blur),
    }


# Mapping of canonical Principled BSDF socket names across Blender 3.x / 4.0–4.3
_BSDF_SOCKET_ALIASES: Dict[str, Tuple[str, ...]] = {
    "Base Color": ("Base Color",),
    "Metallic": ("Metallic",),
    "Roughness": ("Roughness",),
    "IOR": ("IOR",),
    "Alpha": ("Alpha",),
    "Normal": ("Normal",),
    "Specular": ("Specular IOR Level", "Specular"),
    "Specular IOR Level": ("Specular IOR Level", "Specular"),
    "Specular Tint": ("Specular Tint",),
    "Subsurface": ("Subsurface Weight", "Subsurface"),
    "Subsurface Weight": ("Subsurface Weight", "Subsurface"),
    "Subsurface Scale": ("Subsurface Scale",),
    "Subsurface Radius": ("Subsurface Radius",),
    "Transmission": ("Transmission Weight", "Transmission"),
    "Transmission Weight": ("Transmission Weight", "Transmission"),
    "Coat": ("Coat Weight", "Clearcoat"),
    "Coat Weight": ("Coat Weight", "Clearcoat"),
    "Clearcoat": ("Coat Weight", "Clearcoat"),
    "Coat Roughness": ("Coat Roughness", "Clearcoat Roughness"),
    "Clearcoat Roughness": ("Coat Roughness", "Clearcoat Roughness"),
    "Coat IOR": ("Coat IOR",),
    "Sheen": ("Sheen Weight", "Sheen"),
    "Sheen Weight": ("Sheen Weight", "Sheen"),
    "Sheen Roughness": ("Sheen Roughness",),
    "Emission": ("Emission Color", "Emission"),
    "Emission Color": ("Emission Color", "Emission"),
    "Emission Strength": ("Emission Strength",),
    "Anisotropic": ("Anisotropic",),
    "Anisotropic Rotation": ("Anisotropic Rotation",),
    "Thin Film Thickness": ("Thin Film Thickness",),
    "Thin Film IOR": ("Thin Film IOR",),
}


def set_node_input(
    node: "bpy.types.Node",
    names: Union[str, Sequence[str]],
    value: Any,
) -> Optional["bpy.types.NodeSocket"]:
    """Set a node input socket by trying candidate names safely."""
    candidates = (names,) if isinstance(names, str) else tuple(names)
    for name in candidates:
        sock = node.inputs.get(name)
        if sock is not None:
            # Handle float -> RGBA coercion for Specular Tint in Blender 4.x
            if isinstance(value, (int, float)) and len(getattr(sock, "default_value", ())) == 4:
                sock.default_value = (float(value), float(value), float(value), 1.0)
            else:
                sock.default_value = value
            return sock
    return None


def get_bsdf_input(
    bsdf: "bpy.types.Node",
    name: str,
) -> Optional["bpy.types.NodeSocket"]:
    """Fetch a Principled BSDF socket across Blender 3.x / 4.0–4.3 naming changes."""
    candidates = _BSDF_SOCKET_ALIASES.get(name, (name,))
    for candidate in candidates:
        sock = bsdf.inputs.get(candidate)
        if sock is not None:
            return sock
    return None


def set_bsdf_input(
    bsdf: "bpy.types.Node",
    name: str,
    value: Any,
) -> Optional["bpy.types.NodeSocket"]:
    """Safely set a Principled BSDF input across Blender 3.x / 4.0–4.3.

    Handles Specular IOR Level vs Specular, Subsurface Weight vs Subsurface,
    Emission Color vs Emission, Emission Strength, Transmission Weight vs
    Transmission, Coat Weight vs Clearcoat, and Coat Roughness.
    """
    sock = get_bsdf_input(bsdf, name)
    if sock is None:
        return None
    dv = sock.default_value
    if isinstance(value, (int, float)):
        if hasattr(dv, "__len__") and len(dv) == 4:
            sock.default_value = (float(value), float(value), float(value), 1.0)
        elif hasattr(dv, "__len__") and len(dv) == 3:
            sock.default_value = (float(value), float(value), float(value))
        else:
            sock.default_value = float(value)
    elif hasattr(value, "__len__") and hasattr(dv, "__len__"):
        if len(value) == 3 and len(dv) == 4:
            sock.default_value = (float(value[0]), float(value[1]), float(value[2]), 1.0)
        elif len(value) == 4 and len(dv) == 3:
            sock.default_value = (float(value[0]), float(value[1]), float(value[2]))
        else:
            sock.default_value = tuple(float(v) for v in value)
    else:
        sock.default_value = value
    return sock


def point_at(obj: "bpy.types.Object", target: Sequence[float]) -> None:
    """Orient a camera/light object so its local -Z axis points at target."""
    _require_bpy()
    direction = Vector(target) - obj.location
    if direction.length < 1e-6:
        return
    rot_quat = direction.to_track_quat("-Z", "Y")
    obj.rotation_euler = rot_quat.to_euler()


def create_camera(
    name: str,
    loc: Sequence[float],
    target: Sequence[float],
    lens_mm: float = 35.0,
    fstop: float = 2.8,
    focus_dist: Optional[float] = None,
    sensor_width: float = 36.0,
    clip_start: float = 0.1,
    clip_end: float = 10000.0,
    use_dof: bool = False,
    make_active: bool = True,
) -> "bpy.types.Object":
    """Create a cinematic camera oriented at target."""
    _require_bpy()
    cam_data = bpy.data.cameras.new(name)
    cam_data.lens = float(lens_mm)
    cam_data.sensor_width = float(sensor_width)
    cam_data.clip_start = float(clip_start)
    cam_data.clip_end = float(clip_end)

    cam_data.dof.use_dof = bool(use_dof)
    cam_data.dof.aperture_fstop = float(fstop)
    if focus_dist is not None:
        cam_data.dof.focus_distance = float(focus_dist)
    else:
        cam_data.dof.focus_distance = max(0.5, (Vector(target) - Vector(loc)).length)

    cam_obj = bpy.data.objects.new(name, cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)
    cam_obj.location = Vector(loc)
    point_at(cam_obj, target)

    if make_active:
        bpy.context.scene.camera = cam_obj
    return cam_obj


def add_camera_shake(
    cam_obj: "bpy.types.Object",
    frames: Union[int, Sequence[int], range],
    amp_loc: Union[float, Sequence[float]] = 0.05,
    amp_rot: Union[float, Sequence[float]] = 0.008,
    seed: int = 42,
    freq: float = 0.35,
    envelope: Optional[Mapping[int, float]] = None,
) -> None:
    """Layer smooth deterministic multi-frequency shake onto camera location/rotation.

    Reads the camera's evaluated animation curve (or static transform) at each
    frame and applies a smooth harmonic noise offset keyed via delta_location
    and delta_rotation_euler so existing primary camera path keyframes stay intact.
    """
    _require_bpy()
    rng = random.Random(seed)
    if isinstance(frames, int):
        frame_list = list(range(1, frames + 1))
    else:
        frame_list = list(frames)

    if isinstance(amp_loc, (int, float)):
        al = (float(amp_loc), float(amp_loc), float(amp_loc))
    else:
        al = (float(amp_loc[0]), float(amp_loc[1]), float(amp_loc[2]))

    if isinstance(amp_rot, (int, float)):
        ar = (float(amp_rot), float(amp_rot), float(amp_rot))
    else:
        ar = (float(amp_rot[0]), float(amp_rot[1]), float(amp_rot[2]))

    # Pre-generate harmonic components per axis (smooth, non-jittery handheld feel)
    def _make_octaves() -> list:
        return [
            (rng.uniform(0.0, math.tau), freq * mult, weight)
            for mult, weight in ((1.0, 0.55), (2.17, 0.30), (3.83, 0.15))
        ]

    loc_oct = [_make_octaves() for _ in range(3)]
    rot_oct = [_make_octaves() for _ in range(3)]

    def _eval_oct(octaves: list, t: float) -> float:
        return sum(math.sin(t * f + p) * w for p, f, w in octaves)

    def _eval_env(frame: int) -> float:
        if envelope is None:
            return 1.0
        if frame in envelope:
            return float(envelope[frame])
        keys = sorted(envelope.keys())
        if not keys:
            return 1.0
        if frame <= keys[0]:
            return float(envelope[keys[0]])
        if frame >= keys[-1]:
            return float(envelope[keys[-1]])
        for i in range(len(keys) - 1):
            k0, k1 = keys[i], keys[i + 1]
            if k0 <= frame <= k1:
                u = (frame - k0) / float(k1 - k0)
                return float(envelope[k0]) * (1.0 - u) + float(envelope[k1]) * u
        return 1.0

    for frame in frame_list:
        env = _eval_env(frame)
        t = float(frame)
        cam_obj.delta_location = (
            _eval_oct(loc_oct[0], t) * al[0] * env,
            _eval_oct(loc_oct[1], t) * al[1] * env,
            _eval_oct(loc_oct[2], t) * al[2] * env,
        )
        cam_obj.delta_rotation_euler = (
            _eval_oct(rot_oct[0], t) * ar[0] * env,
            _eval_oct(rot_oct[1], t) * ar[1] * env,
            _eval_oct(rot_oct[2], t) * ar[2] * env,
        )
        cam_obj.keyframe_insert(data_path="delta_location", frame=frame)
        cam_obj.keyframe_insert(data_path="delta_rotation_euler", frame=frame)

    _set_action_interpolation(cam_obj, "BEZIER", "AUTO_CLAMPED", data_path_prefix="delta_")


def _set_action_interpolation(
    id_block: Any,
    interpolation: str = "BEZIER",
    handle_type: str = "AUTO_CLAMPED",
    data_path_prefix: Optional[str] = None,
) -> None:
    """Safely configure f-curve keyframe interpolation across Blender 4.x."""
    anim = getattr(id_block, "animation_data", None)
    if anim is None or anim.action is None:
        return
    fcurves = getattr(anim.action, "fcurves", None)
    if fcurves is None:
        return
    for fc in fcurves:
        if data_path_prefix and not fc.data_path.startswith(data_path_prefix):
            continue
        for kp in fc.keyframe_points:
            kp.interpolation = interpolation
            try:
                kp.handle_left_type = handle_type
                kp.handle_right_type = handle_type
            except Exception:
                pass
        fc.update()


def animate_smooth_path(
    obj: "bpy.types.Object",
    keyframes_dict: Mapping[int, Any],
    interpolation: str = "BEZIER",
    handle_type: str = "AUTO_CLAMPED",
) -> None:
    """Keyframe an object along a smooth path with auto-clamped Bezier curves.

    Each entry in ``keyframes_dict`` maps ``frame -> value`` where ``value`` is:
    - a 3-tuple/Vector for location, OR
    - a dict with any subset of keys:
      ``"location"``, ``"rotation_euler"``, ``"scale"``, ``"target"``, ``"lens"``.
    """
    _require_bpy()
    for frame in sorted(keyframes_dict.keys()):
        val = keyframes_dict[frame]
        if isinstance(val, Mapping):
            if "location" in val:
                obj.location = Vector(val["location"])
                obj.keyframe_insert(data_path="location", frame=frame)
            if "target" in val:
                point_at(obj, val["target"])
                obj.keyframe_insert(data_path="rotation_euler", frame=frame)
            elif "rotation_euler" in val:
                rot = val["rotation_euler"]
                obj.rotation_euler = Euler(rot, "XYZ") if not isinstance(rot, Euler) else rot
                obj.keyframe_insert(data_path="rotation_euler", frame=frame)
            if "scale" in val:
                obj.scale = Vector(val["scale"])
                obj.keyframe_insert(data_path="scale", frame=frame)
            if "lens" in val and hasattr(obj.data, "lens"):
                obj.data.lens = float(val["lens"])
                obj.data.keyframe_insert(data_path="lens", frame=frame)
        else:
            obj.location = Vector(val)
            obj.keyframe_insert(data_path="location", frame=frame)

    _set_action_interpolation(obj, interpolation, handle_type)
    if obj.data is not None:
        _set_action_interpolation(obj.data, interpolation, handle_type)


def setup_cinematic_compositor(
    scene: "bpy.types.Scene",
    glare_threshold: float = 1.5,
    glare_mix: float = -0.65,
    vignette: bool = True,
    saturation: float = 1.05,
    contrast: float = 0.05,
    fade_in_frames: int = 0,
    fade_out_frames: int = 0,
    total_frames: Optional[int] = None,
    vignette_strength: float = 0.42,
    glare_size: int = 7,
    glare_type: str = "FOG_GLOW",
) -> "bpy.types.NodeTree":
    """Build a clean cinematic compositor graph (NO text/watermarks/title cards).

    Includes subtle fog-glow glare, gentle color grading (saturation + contrast),
    optional soft radial vignette, and smooth optional fade-in / fade-out to black.
    """
    _require_bpy()
    scene.use_nodes = True
    tree = scene.node_tree
    nodes = tree.nodes
    links = tree.links
    nodes.clear()

    rl = nodes.new("CompositorNodeRLayers")
    rl.location = (-800, 0)
    current = rl.outputs["Image"]

    # Subtle bloom / atmospheric glare
    glare = nodes.new("CompositorNodeGlare")
    glare.location = (-540, 0)
    glare.glare_type = glare_type
    glare.quality = "MEDIUM"
    glare.threshold = float(glare_threshold)
    glare.mix = float(glare_mix)
    glare.size = int(max(1, min(9, glare_size)))
    links.new(current, glare.inputs["Image"])
    current = glare.outputs["Image"]

    # Gentle saturation adjustment
    if abs(saturation - 1.0) > 1e-4:
        hsv = nodes.new("CompositorNodeHueSat")
        hsv.location = (-300, 0)
        hsv.inputs["Saturation"].default_value = float(saturation)
        links.new(current, hsv.inputs["Image"])
        current = hsv.outputs["Image"]

    # Gentle filmic contrast nudge (Blender Bright/Contrast node expects ~-100..100 or small float)
    if abs(contrast) > 1e-4:
        bc = nodes.new("CompositorNodeBrightContrast")
        bc.location = (-80, 0)
        # Accept normalized contrast (e.g. 0.05 -> 5.0) or direct values if > 1.0
        scaled_contrast = float(contrast * 100.0 if abs(contrast) <= 1.0 else contrast)
        bc.inputs["Contrast"].default_value = scaled_contrast
        bc.inputs["Bright"].default_value = 0.0
        links.new(current, bc.inputs["Image"])
        current = bc.outputs["Image"]

    # Soft elliptical vignette
    if vignette and vignette_strength > 0.0:
        mask = nodes.new("CompositorNodeEllipseMask")
        mask.location = (-320, -320)
        mask.width = 0.92
        mask.height = 0.88

        blur = nodes.new("CompositorNodeBlur")
        blur.location = (-100, -320)
        blur.filter_type = "GAUSS"
        blur.use_relative = True
        blur.factor_x = 28.0
        blur.factor_y = 28.0
        links.new(mask.outputs["Mask"], blur.inputs["Image"])

        # Invert mask so edges darken slightly, center remains pure 1.0
        inv = nodes.new("CompositorNodeMath")
        inv.location = (90, -320)
        inv.operation = "SUBTRACT"
        inv.inputs[0].default_value = 1.0
        links.new(blur.outputs["Image"], inv.inputs[1])

        scale_vig = nodes.new("CompositorNodeMath")
        scale_vig.location = (250, -320)
        scale_vig.operation = "MULTIPLY"
        scale_vig.inputs[1].default_value = float(max(0.0, min(1.0, vignette_strength)))
        links.new(inv.outputs["Value"], scale_vig.inputs[0])

        vig_mix = nodes.new("CompositorNodeMixRGB")
        vig_mix.location = (180, 0)
        vig_mix.blend_type = "MULTIPLY"
        vig_mix.inputs[2].default_value = (0.04, 0.045, 0.055, 1.0)
        links.new(scale_vig.outputs["Value"], vig_mix.inputs["Fac"])
        links.new(current, vig_mix.inputs[1])
        current = vig_mix.outputs["Image"]

    # Optional fade-in / fade-out to pure black via exposure-free MixRGB
    if fade_in_frames > 0 or fade_out_frames > 0:
        n_end = int(total_frames) if total_frames is not None else int(scene.frame_end)
        fade_mix = nodes.new("CompositorNodeMixRGB")
        fade_mix.location = (430, 0)
        fade_mix.blend_type = "MIX"
        fade_mix.inputs[1].default_value = (0.0, 0.0, 0.0, 1.0)
        links.new(current, fade_mix.inputs[2])

        fac_sock = fade_mix.inputs["Fac"]
        if fade_in_frames > 0:
            fac_sock.default_value = 0.0
            fac_sock.keyframe_insert(data_path="default_value", frame=1)
            fac_sock.default_value = 1.0
            fac_sock.keyframe_insert(data_path="default_value", frame=1 + int(fade_in_frames))
        else:
            fac_sock.default_value = 1.0
            fac_sock.keyframe_insert(data_path="default_value", frame=1)

        if fade_out_frames > 0:
            fade_start = max(1, n_end - int(fade_out_frames))
            if fade_in_frames <= 0 or fade_start > 1 + int(fade_in_frames):
                fac_sock.default_value = 1.0
                fac_sock.keyframe_insert(data_path="default_value", frame=fade_start)
            fac_sock.default_value = 0.0
            fac_sock.keyframe_insert(data_path="default_value", frame=n_end)
        else:
            fac_sock.default_value = 1.0
            fac_sock.keyframe_insert(data_path="default_value", frame=n_end)

        _set_action_interpolation(tree, "BEZIER", "AUTO_CLAMPED")
        current = fade_mix.outputs["Image"]

    comp = nodes.new("CompositorNodeComposite")
    comp.location = (680, 0)
    links.new(current, comp.inputs["Image"])

    return tree


def iter_frame_paths(output_dir: Union[str, Path], num_frames: int) -> Iterable[Path]:
    """Yield expected PNG frame paths (`frame_0001.png` .. `frame_NNNN.png`)."""
    out = Path(output_dir)
    for i in range(1, num_frames + 1):
        yield out / f"frame_{i:04d}.png"
