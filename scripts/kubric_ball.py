"""Render the paper's synthetic ball datasets with Kubric (Joseph et al. 2026, App. A.1.2).

Runs inside Kubric's Docker image (Blender 2.93 + PyBullet), not in the physprobe env:

    docker run --rm --user $(id -u):$(id -g) -v "$(pwd):/kubric" kubricdockerhub/kubruntu \
        /usr/bin/python3 scripts/kubric_ball.py --set velocity --out kubric_out/velocity

Stated in the paper and reproduced here:
  - velocity: 8 directions (0, 45, ..., 315 deg) x 7 speeds (1..7 m/s) x 7 start positions = 392
  - acceleration: 8 directions x 5 accelerations (2, 4, ..., 10 m/s^2) x 7 starts = 280, from rest
  - start positions drawn uniformly from [-2, 2]^2 m, separately for each (direction, magnitude)
    pair
  - 16 frames at 24 fps, 256 x 256
  - a sphere of radius 0.3 m and mass 1 kg, a static 8 x 8 m floor, a fixed overhead perspective
    camera at (0, 0, 10) m, one directional light; no friction, no restitution
  - velocity: uniform linear motion; acceleration: constant force F = m a along the direction,
    physics at 240 Hz (10 substeps per frame)

Not stated in the paper; chosen here and written to <out>/kubric_settings.json:
  - camera intrinsics: Kubric's default (focal length 50 mm, sensor width 36 mm), pointing
    straight down with image right = +x and image up = +y
  - ball colour green and floor mid grey (as in the paper's Fig. 2a), Principled BSDF defaults
  - the light's direction and strength, Kubric's ambient illumination
  - render samples and denoising
  - motion: by default positions are set analytically for every frame (x0 + v t, or
    x0 + a t^2 / 2), which is what frictionless PyBullet integration produces; --physics runs
    PyBullet for the velocity set instead (the acceleration set needs a force at every substep,
    which Kubric's simulator wrapper does not expose)

Variants (not in the paper; diagnostics for the tubelet question):
  --variant ordinary   as the paper
  --variant stepped    the ball holds its position for the two frames of each tubelet
                       (frames 2k and 2k+1 show the position at frame 2k)

Output: <out>/videos/<name>/rgba_00000.png ... and <out>/manifest.csv for
`python -m physprobe make-folder` (see scripts/kubric_import.sh).
"""
import argparse
import csv
import json
import math
import os
import time

import numpy as np

FPS = 24
FRAMES = 16
RES = 256
RADIUS = 0.3
CAM_HEIGHT = 10.0
FOCAL_MM, SENSOR_MM = 50.0, 36.0
DIRECTIONS = list(range(0, 360, 45))
SPEEDS = [1, 2, 3, 4, 5, 6, 7]
ACCELS = [2, 4, 6, 8, 10]
N_STARTS = 7
TUBELET = 2


def design(which, seed):
    """One row per video, in a fixed order; starts drawn per (direction, magnitude) pair."""
    rng = np.random.default_rng(seed)
    mags = SPEEDS if which == "velocity" else ACCELS
    rows = []
    for d in DIRECTIONS:
        for m in mags:
            starts = rng.uniform(-2.0, 2.0, size=(N_STARTS, 2))
            for s in range(N_STARTS):
                th = math.radians(d)
                r = {"name": f"{which[:3]}_{len(rows):03d}", "direction_deg": d, "start_id": s,
                     "start_x": float(starts[s, 0]), "start_y": float(starts[s, 1]),
                     "pair_id": f"{d}_{m}"}
                if which == "velocity":
                    r.update(speed=m, vx=m * math.cos(th), vy=m * math.sin(th))
                else:
                    r.update(accel=m, ax=m * math.cos(th), ay=m * math.sin(th))
                rows.append(r)
    return rows


def positions(row, which, variant):
    """Ball centre (x, y) for frames 0..15; time of frame f is f / FPS."""
    f = np.arange(FRAMES)
    if variant == "stepped":
        f = f // TUBELET * TUBELET
    t = f / FPS
    p0 = np.array([row["start_x"], row["start_y"]])
    if which == "velocity":
        v = np.array([row["vx"], row["vy"]])
        return p0 + t[:, None] * v
    a = np.array([row["ax"], row["ay"]])
    return p0 + 0.5 * (t ** 2)[:, None] * a


def pixel_labels(row, which):
    """Motion in pixels per frame at the ball centre's depth (camera 10 m up, ball centre at
    0.3 m): the paper measures ground-truth motion in pixels per frame."""
    fx = FOCAL_MM / SENSOR_MM * RES
    k = fx / (CAM_HEIGHT - RADIUS)  # px per m at that depth
    if which == "velocity":
        return {"vx_pxf": row["vx"] * k / FPS, "vy_pxf": row["vy"] * k / FPS,
                "speed_pxf": row["speed"] * k / FPS}
    return {"ax_pxf2": row["ax"] * k / FPS ** 2, "ay_pxf2": row["ay"] * k / FPS ** 2,
            "accel_pxf2": row["accel"] * k / FPS ** 2}


def render(row, which, variant, out_dir, spp, physics):
    import kubric as kb
    from kubric.renderer.blender import Blender as KubricRenderer

    scene = kb.Scene(resolution=(RES, RES), frame_start=1, frame_end=FRAMES,
                     frame_rate=FPS, step_rate=240)
    renderer = KubricRenderer(scene, samples_per_pixel=spp, use_denoising=True)
    grey = kb.PrincipledBSDFMaterial(color=kb.Color(0.5, 0.5, 0.5))
    green = kb.PrincipledBSDFMaterial(color=kb.Color(0.1, 0.6, 0.2))
    scene += kb.Cube(name="floor", scale=(4.0, 4.0, 0.05), position=(0, 0, -0.05),
                     static=True, friction=0.0, restitution=0.0, material=grey)
    xy = positions(row, which, variant)
    ball = kb.Sphere(name="ball", scale=RADIUS, position=(xy[0, 0], xy[0, 1], RADIUS),
                     mass=1.0, friction=0.0, restitution=0.0, material=green)
    scene += ball
    scene += kb.DirectionalLight(name="sun", position=(-2.0, -1.0, 8.0), look_at=(0, 0, 0),
                                 intensity=1.5)
    # quaternion (1, 0, 0, 0): Blender's camera looks down -z, image up = +y, right = +x
    scene += kb.PerspectiveCamera(name="camera", position=(0, 0, CAM_HEIGHT),
                                  quaternion=(1, 0, 0, 0), focal_length=FOCAL_MM,
                                  sensor_width=SENSOR_MM)
    if physics and which == "velocity" and variant == "ordinary":
        from kubric.simulator.pybullet import PyBullet as KubricSimulator
        ball.velocity = (row["vx"], row["vy"], 0.0)
        KubricSimulator(scene).run()
    else:
        for f in range(FRAMES):
            ball.position = (float(xy[f, 0]), float(xy[f, 1]), RADIUS)
            ball.keyframe_insert("position", f + 1)
    data = renderer.render(return_layers=("rgba",))
    os.makedirs(out_dir, exist_ok=True)
    kb.write_image_dict({"rgba": data["rgba"]}, out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["velocity", "acceleration"], required=True)
    ap.add_argument("--variant", choices=["ordinary", "stepped"], default="ordinary")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0, help="seed for the start positions")
    ap.add_argument("--spp", type=int, default=64, help="render samples per pixel")
    ap.add_argument("--physics", action="store_true",
                    help="velocity set: integrate with PyBullet instead of setting positions")
    ap.add_argument("--start", type=int, default=0, help="first video index (for splitting runs)")
    ap.add_argument("--stop", type=int, default=None, help="one past the last video index")
    ap.add_argument("--design-only", action="store_true", help="write the manifest, render nothing")
    a = ap.parse_args()

    rows = design(a.set, a.seed)
    os.makedirs(a.out, exist_ok=True)
    settings = {"set": a.set, "variant": a.variant, "seed": a.seed, "fps": FPS, "frames": FRAMES,
                "resolution": RES, "radius_m": RADIUS, "mass_kg": 1.0, "floor_m": 8.0,
                "camera_position_m": [0, 0, CAM_HEIGHT], "camera_quaternion": [1, 0, 0, 0],
                "focal_length_mm": FOCAL_MM, "sensor_width_mm": SENSOR_MM,
                "light": {"type": "directional", "position": [-2.0, -1.0, 8.0],
                          "look_at": [0, 0, 0], "intensity": 1.5},
                "ball_rgb": [0.1, 0.6, 0.2], "floor_rgb": [0.5, 0.5, 0.5],
                "samples_per_pixel": a.spp, "denoising": True,
                "motion": "pybullet" if (a.physics and a.set == "velocity" and a.variant == "ordinary")
                else "analytic keyframes",
                "frame_time": "frame f (0-based) at t = f / 24 s"}
    with open(os.path.join(a.out, "kubric_settings.json"), "w") as fh:
        json.dump(settings, fh, indent=2)
    keys = list(rows[0].keys()) + list(pixel_labels(rows[0], a.set).keys()) + ["path"]
    with open(os.path.join(a.out, "manifest.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({**r, **pixel_labels(r, a.set), "path": os.path.join("videos", r["name"])})
    if a.design_only:
        print(f"{len(rows)} videos designed -> {a.out}/manifest.csv")
        return
    todo = rows[a.start:a.stop]
    t0 = time.time()
    for i, r in enumerate(todo):
        d = os.path.join(a.out, "videos", r["name"])
        if os.path.exists(os.path.join(d, f"rgba_{FRAMES - 1:05d}.png")):
            continue  # already rendered: lets an interrupted run resume
        render(r, a.set, a.variant, d, a.spp, a.physics)
        el = time.time() - t0
        print(f"[{i + 1}/{len(todo)}] {r['name']}  {el / (i + 1):.1f} s/video, "
              f"~{el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
