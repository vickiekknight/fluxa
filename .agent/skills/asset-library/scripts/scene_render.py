"""Render a simulated scene to still images, headlessly.

    add_lights()
    camera = make_camera(width, height)                  # before sim.reset()
    sim.reset()
    ...let the scene settle...
    lo, hi = world_bounds(sim.stage, ["/World/Objects", "/World/Robot"])
    shots = {"scene": frame(lo, hi, (0.7, -1.0, 0.6), width, height)}
    paths = capture(sim, camera, shots, out_dir)

The Isaac Lab parts need AppLauncher(headless=True, enable_cameras=True)
first -- cameras render only in that mode -- and are imported inside the
functions that use them, so frame() can be tested without Isaac Sim.
preview_scene.py uses this to show a request's scene before anything trains;
the env builder (the full task scene) and reward-designer (rollout clips for a
VLM) are meant to reuse it.

Needs Isaac Sim 5.1 or later with Fabric on. Camera.set_world_poses_from_view
goes through XformPrimView's Fabric path, whose Warp kernel calls
wp.transform_compose: Isaac Lab v2.3.2 expects it, Isaac Sim 5.0's Warp
(1.7.1) lacked it and failed with WarpCodegenError (2026-11-17); 5.1 ships
Warp 1.8.2, which has it.
"""
import math
from pathlib import Path

CAMERA_PATH = "/World/PreviewCamera"
FOCAL_LENGTH_MM = 24.0
HORIZONTAL_APERTURE_MM = 20.955      # PinholeCameraCfg's default
# How much room to leave around what's framed: 1.0 just touches the edges.
MARGIN = 1.15
# Frames rendered before each capture: the real-time renderer needs a few to
# converge, and textures and materials load over the first frames. Too few
# shows up as grey or untextured objects.
WARMUP_FRAMES = 40


def field_of_view(width, height):
    """(horizontal, vertical) field of view in radians. At 16:9 the vertical
    one is the narrower: about 27 deg against 47."""
    horizontal = 2 * math.atan(HORIZONTAL_APERTURE_MM / (2 * FOCAL_LENGTH_MM))
    vertical = 2 * math.atan(HORIZONTAL_APERTURE_MM * height / width / (2 * FOCAL_LENGTH_MM))
    return horizontal, vertical


def frame(lo, hi, direction, width, height, margin=MARGIN):
    """(eye, target) that keeps the box lo..hi fully in view, looking from
    `direction` (any length) towards its centre.

    The box's bounding sphere has to fit the narrower field of view. Sizing
    the distance from the scene alone, ignoring the field of view, put the
    camera at about 3 radii where 4.2 are needed, and cropped the first
    previews (2026-11-17).
    """
    center = [(a + b) / 2 for a, b in zip(lo, hi)]
    radius = max(0.5 * math.dist(lo, hi), 0.05) * margin
    distance = radius / math.sin(min(field_of_view(width, height)) / 2)
    norm = math.sqrt(sum(d * d for d in direction))
    eye = [c + distance * d / norm for c, d in zip(center, direction)]
    return eye, center


def add_lights():
    """A soft dome for even fill and a sun from above for shape."""
    import isaaclab.sim as sim_utils

    dome = sim_utils.DomeLightCfg(intensity=1500.0, color=(1.0, 1.0, 1.0))
    dome.func("/World/Lights/Dome", dome)
    sun = sim_utils.DistantLightCfg(intensity=2500.0, angle=1.0)
    # A distant light shines along its -Z; tilt it 30 deg so objects get shading.
    sun.func("/World/Lights/Sun", sun, orientation=(0.966, 0.259, 0.0, 0.0))


def make_camera(width=1280, height=720):
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import Camera, CameraCfg

    return Camera(CameraCfg(
        prim_path=CAMERA_PATH, update_period=0, width=width, height=height, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=FOCAL_LENGTH_MM,
                                         horizontal_aperture=HORIZONTAL_APERTURE_MM,
                                         clipping_range=(0.01, 1000.0)),
    ))


def world_bounds(stage, prim_paths):
    """(lo, hi) of everything rendered under the given prims, in metres."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    lo, hi = [math.inf] * 3, [-math.inf] * 3
    for path in prim_paths:
        prim = stage.GetPrimAtPath(path)
        if not prim:
            continue
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if box.IsEmpty():
            continue
        lo = [min(a, b) for a, b in zip(lo, box.GetMin())]
        hi = [max(a, b) for a, b in zip(hi, box.GetMax())]
    return lo, hi


def capture(sim, camera, shots, out_dir, warmup=WARMUP_FRAMES):
    """Save one PNG per shot; shots is {name: (eye, target)}. Returns {name: path}."""
    import torch
    from PIL import Image

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, (eye, target) in shots.items():
        camera.set_world_poses_from_view(torch.tensor([list(eye)], device=camera.device),
                                         torch.tensor([list(target)], device=camera.device))
        for _ in range(warmup):
            sim.step(render=True)
        camera.update(dt=sim.get_physics_dt())
        rgb = camera.data.output["rgb"][0, ..., :3].cpu().numpy()
        path = out_dir / f"{name}.png"
        Image.fromarray(rgb).save(path)
        paths[name] = str(path)
    return paths
