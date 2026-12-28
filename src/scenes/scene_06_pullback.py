"""Scene 06: Solemn Orbital Pullback Into Darkness (55-60s).

Opens on the exact altered Earth orbital pose from the end of Scene 05 and
pulls slowly, solemnly backward into deep cosmic darkness. As the camera
recedes, the distant Sun slips farther behind the planet's horizon limb,
thinning Earth into a fragile bruised-amber and pale-blue crescent while the
sparse ember city lights and starfield gently dim. A smooth, graceful fade
to pure black concludes the final ~1.2 seconds.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

try:
    import bpy
    from mathutils import Euler, Vector
except ImportError:  # pragma: no cover - allows syntax/py_compile outside Blender
    bpy = None  # type: ignore[assignment]
    Euler = None  # type: ignore[assignment]
    Vector = None  # type: ignore[assignment]

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    from src.scenes import scene_01_orbit as _orb
    from src.scenes import scene_05_ascent as _sc5
except ImportError:
    import scene_01_orbit as _orb  # type: ignore[no-redef]
    import scene_05_ascent as _sc5  # type: ignore[no-redef]


def build_scene(
    config: Dict[str, Any],
    num_frames: int,
    fps: int,
    assets_dir: str,
    preview: bool = False,
) -> None:
    """Build Scene 06 (55-60s): Slow solemn pullback with fade to black."""
    if bpy is None:
        raise RuntimeError("scene_06_pullback.build_scene must run inside Blender.")

    scene = bpy.context.scene
    textures_dir = os.path.join(assets_dir, "textures")
    col = _orb.ensure_collection("Scene06_Pullback")

    # Starfield starts crisp and slowly recedes into deep quiet cosmic darkness
    f_dim_start = max(2, int(round(num_frames * 0.25)))
    _orb.build_starfield_world(
        scene,
        brightness=2.40,
        milky_way_strength=0.016,
        background_floor=0.00012,
        anim_brightness_keyframes={
            1: 2.40,
            f_dim_start: 2.10,
            num_frames: 0.16,
        },
    )

    # Start with exact Sun direction & color from end of Scene 05, then slip behind limb
    sun_dir_start = Vector(_sc5.ALTERED_SUN_DIR).normalized()
    # Rotate sun direction ~38° further behind the limb so altered Earth thins to a fragile crescent
    sun_rot = Euler((math.radians(5.0), math.radians(-8.0), math.radians(-38.0)), "XYZ").to_matrix()
    sun_dir_end = (sun_rot @ sun_dir_start).normalized()

    sun_obj = _orb.add_sun_lamp(
        name="Sun_Key_Dying",
        dir_toward_sun=sun_dir_start,
        energy=5.8,
        color=(1.0, 0.88, 0.74),
        angle_deg=0.58,
        collection=col,
    )

    # Animate Sun lamp slipping behind horizon limb & dimming solemnly
    sun_data = sun_obj.data
    sun_obj.rotation_euler = (-sun_dir_start).to_track_quat("-Z", "Y").to_euler()
    sun_obj.keyframe_insert(data_path="rotation_euler", frame=1)
    sun_obj.rotation_euler = (-sun_dir_end).to_track_quat("-Z", "Y").to_euler()
    sun_obj.keyframe_insert(data_path="rotation_euler", frame=num_frames)
    _orb.set_bezier_auto_clamped(sun_obj)

    sun_data.energy = 5.8
    sun_data.keyframe_insert(data_path="energy", frame=1)
    sun_data.energy = 2.4
    sun_data.keyframe_insert(data_path="energy", frame=num_frames)
    _orb.set_bezier_auto_clamped(sun_data)

    # Altered Earth exact match to Scene 05 ending frame
    rig = _orb.build_planet_assembly(
        textures_dir=textures_dir,
        collection=col,
        sun_dir_init=sun_dir_start,
        altered=True,
        preview=preview,
        earth_rot_z_deg=_sc5.ALTERED_EARTH_ROT_END_DEG,
        cloud_rot_z_deg=_sc5.ALTERED_CLOUD_ROT_END_DEG,
        city_lights_strength=_sc5.HANDOFF_CITY_STRENGTH,
    )

    axis_root = bpy.data.objects.new("Planet_TiltRig_Altered", None)
    axis_root.rotation_euler = tuple(math.radians(a) for a in _sc5.ALTERED_AXIS_TILT_DEG)
    col.objects.link(axis_root)
    for key in ("earth", "clouds", "halo_inner", "halo_outer"):
        rig[key].parent = axis_root

    # Earth slows even further — evoking its final dying rotation
    earth = rig["earth"]
    clouds = rig["clouds"]
    earth.rotation_euler = (0.0, 0.0, math.radians(_sc5.ALTERED_EARTH_ROT_END_DEG))
    earth.keyframe_insert(data_path="rotation_euler", frame=1)
    earth.rotation_euler = (0.0, 0.0, math.radians(_sc5.ALTERED_EARTH_ROT_END_DEG + 1.8))
    earth.keyframe_insert(data_path="rotation_euler", frame=num_frames)
    _orb.set_bezier_auto_clamped(earth)

    clouds.rotation_euler = (0.0, 0.0, math.radians(_sc5.ALTERED_CLOUD_ROT_END_DEG))
    clouds.keyframe_insert(data_path="rotation_euler", frame=1)
    clouds.rotation_euler = (0.0, 0.0, math.radians(_sc5.ALTERED_CLOUD_ROT_END_DEG + 3.6))
    clouds.keyframe_insert(data_path="rotation_euler", frame=num_frames)
    _orb.set_bezier_auto_clamped(clouds)

    # Matching hyper-cyclone vortex overlay continuing its slow spiral
    cyc_pivot, cyc_sun_node = _sc5.build_hyper_cyclone_overlay(
        collection=col,
        radius=10.115,
        sub_center_dir=(0.48, -0.78, 0.40),
        scale=0.95,
        sun_dir_init=sun_dir_start,
        rot_start_deg=0.0,
        rot_end_deg=7.5,
        num_frames=num_frames,
    )
    cyc_pivot.parent = axis_root

    # Gently dim dying fragmented city lights as humanity fades into dark
    city_sock = rig["city_strength_socket"]
    if city_sock is not None:
        city_sock.default_value = float(_sc5.HANDOFF_CITY_STRENGTH)
        city_sock.keyframe_insert(data_path="default_value", frame=1)
        city_sock.default_value = 0.40
        city_sock.keyframe_insert(data_path="default_value", frame=num_frames)

    # Sync shader sun-direction vectors on every shader node to match moving Sun lamp
    all_sun_nodes = list(rig["sun_nodes"]) + [cyc_sun_node]
    step = max(1, num_frames // 20)
    sample_frames: List[int] = sorted(set(list(range(1, num_frames + 1, step)) + [num_frames]))
    _orb.keyframe_sun_dir_nodes(sun_obj, all_sun_nodes, sample_frames)

    # Continuous solemn pullback from Scene 05 handoff camera into deep space
    f_mid = max(2, int(round(num_frames * 0.52)))
    cam = _orb.create_camera(
        name="Cam_Pullback",
        loc=_sc5.HANDOFF_CAM_LOC,
        target=_sc5.HANDOFF_CAM_TARGET,
        lens_mm=_sc5.HANDOFF_CAM_LENS_MM,
        clip_start=0.05,
        clip_end=1500.0,
    )
    _orb.link_to_collection(cam, col)

    _orb.animate_camera_with_roll(
        cam,
        waypoints=[
            (1,          _sc5.HANDOFF_CAM_LOC, (0.0, 0.0, 0.0),  _sc5.HANDOFF_CAM_ROLL_DEG),
            (f_mid,      (39.4, -20.4, 10.8),  (0.0, 0.0, 0.0),  0.4),
            (num_frames, (49.5, -25.6, 13.9),  (0.0, 0.0, 0.0), -0.6),
        ],
        lens_keyframes={
            1: _sc5.HANDOFF_CAM_LENS_MM,
            num_frames: 40.0,
        },
    )

    # Smooth gentle fade to black strictly in the final ~1.2s
    fade_out_sec = float(config.get("fade_out_sec", 1.2) or 1.2)
    fade_out_frames = max(1, int(round(fade_out_sec * fps)))

    _orb.setup_compositor(
        scene,
        glare_threshold=1.25,
        glare_mix=-0.60,
        glare_size=7,
        saturation=0.90,
        contrast=0.05,
        vignette=True,
        vignette_strength=0.38,
        fade_in_frames=0,
        fade_out_frames=fade_out_frames,
        total_frames=num_frames,
    )

    if scene.render.engine == "CYCLES":
        scene.cycles.transparent_max_bounces = max(8, scene.cycles.transparent_max_bounces)
