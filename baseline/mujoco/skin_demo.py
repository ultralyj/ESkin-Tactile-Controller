"""Press named taxels with a simulated probe. Report MuJoCo normal contact forces (N)."""
import argparse
import csv
import os
import time
from contextlib import nullcontext
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_TARGETS = ["front_r2_s2_c06", "back_r3_s2_c06", "left_upper_outside_1_s1_c06",
                   "right_lower_outside_1_s1_c06"]
RECORDING_TARGETS = ["body_mid_s1_c06", "left_upper_outside_1_s1_c06", "right_upper_outside_1_s1_c06"]
PER_TARGET = 1.50


def clearance(t):
    # Gap between probe and pad surfaces; negative values command shallow indentation.
    return np.interp(t, [0, .25, .5, .85, 1.10, PER_TARGET], [.025, .025, -.001, -.001, .025, .025])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--scene", default="skin_scene.xml")
    parser.add_argument("--target", action="append", help="repeatable, e.g. front_r2_s2_c06")
    parser.add_argument("--out", type=Path, help="save a CSV summary and a simultaneous all-channel NPZ")
    parser.add_argument("--frames", type=Path, help="optional close-up PPM snapshots, at 10 fps")
    args = parser.parse_args()
    output = args.out.resolve() if args.out else None
    frames = args.frames.resolve() if args.frames else None
    scene = Path(args.scene)
    if not scene.is_absolute():
        scene = ROOT / scene
    os.chdir(scene.parent)
    model = mujoco.MjModel.from_xml_path(scene.name)
    data = mujoco.MjData(model)
    names = [model.sensor(i).name for i in range(model.nsensor)]
    targets = args.target or (DEFAULT_TARGETS if DEFAULT_TARGETS[0] in names else RECORDING_TARGETS)
    if any(n not in names for n in targets):
        parser.error(f"Unknown target in selected scene. Example: {names[0]}")
    addresses = np.array([model.sensor(n).adr[0] for n in names])
    pad_ids = np.array([model.geom("pad_" + n).id for n in names])
    colors = model.geom_rgba[pad_ids].copy()
    probe = int(model.body("skin_probe").mocapid[0])
    target_sites = [model.site(n).id for n in targets]
    target_indices = [names.index(n) for n in targets]
    probe_radius = model.geom("probe_tip").size[0]
    dt = model.opt.timestep
    # Settle the floating base and wheels before measuring the response.
    mujoco.mj_step(model, data, nstep=round(1.5 / dt))
    mujoco.mj_forward(model, data)
    if args.headless:
        view = nullcontext(None)
    else:
        import mujoco.viewer as viewer
        view = viewer.launch_passive(model, data)
    if frames:
        frames.mkdir(parents=True, exist_ok=True)
    render = mujoco.Renderer(model, height=400, width=540) if frames else nullcontext(None)
    capture = max(1, round(.1 / dt))
    timestamps, forces, slots = [], [], []
    with render as renderer, view as window:
        camera = mujoco.MjvCamera()
        if window:
            window.cam.azimuth, window.cam.elevation, window.cam.distance = 86, -10, 2.9
            window.cam.lookat[:] = (0, -.03, 1.05)
        start = time.monotonic()
        viewed_slot = None
        for step in range(round(len(targets) * PER_TARGET / dt)):
            if window and not window.is_running():
                break
            t = step * dt
            slot = min(int(t / PER_TARGET), len(targets) - 1)
            site, channel = target_sites[slot], target_indices[slot]
            mujoco.mj_kinematics(model, data)
            centre = data.site_xpos[site].copy()
            normal = data.site_xmat[site].reshape(3, 3)[:, 2].copy()
            radius = probe_radius + model.geom_size[pad_ids[channel], 0]
            data.mocap_pos[probe] = centre + normal * (radius + clearance(t - slot * PER_TARGET))
            mujoco.mj_step(model, data)
            values = data.sensordata[addresses].copy()
            if not np.isfinite(values).all() or data.warning.number.any():
                raise RuntimeError(f"Simulation warning at {t:.3f} s")
            timestamps.append(t)
            forces.append(values)
            slots.append(slot)
            if step % capture == 0 or (window and step % 8 == 0):
                model.geom_rgba[pad_ids] = colors
                model.geom_rgba[pad_ids[values > 1e-6]] = (1., .14, .07, 1.)
                if window:
                    if viewed_slot != slot:
                        viewed_slot = slot
                        window.cam.lookat[:] = centre
                        window.cam.distance = .82
                        window.cam.azimuth = np.degrees(np.arctan2(-normal[1], -normal[0])) + 28
                        window.cam.elevation = np.clip(-np.degrees(np.arcsin(normal[2])) - 10, -80, 80)
                    if hasattr(window, "set_texts"):
                        window.set_texts((None, None, targets[slot], f"{values[channel]:.3f} N"))
                    window.sync()
                if renderer and step % capture == 0:
                    camera.lookat[:] = centre
                    camera.distance = .30
                    camera.azimuth = np.degrees(np.arctan2(-normal[1], -normal[0])) + 24
                    camera.elevation = np.clip(-np.degrees(np.arcsin(normal[2])) - 10, -80, 80)
                    renderer.update_scene(data, camera=camera)
                    pixels = renderer.render()
                    (frames / f"{step // capture:04d}.ppm").write_bytes(b"P6\n540 400\n255\n" + pixels.tobytes())
            if window:
                time.sleep(max(0, start + (step + 1) * dt - time.monotonic()))
    if not timestamps:
        return
    t = np.asarray(timestamps)
    f = np.asarray(forces)
    slots = np.asarray(slots)
    for slot, (name, index) in enumerate(zip(targets, target_indices)):
        part = slots == slot
        if not part.any():
            continue
        local = t[part] - slot * PER_TARGET
        values = f[part]
        before, after = local < .24, local > 1.12
        print(f"{name}: peak {values[:, index].max():.4f} N")
        if before.any():
            print(f"  all-channel baseline {values[before].max():.4f} N")
        if after.any():
            print(f"  all-channel release {values[after].max():.4f} N")
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output.with_suffix(".npz"), time_s=t, normal_force_N=f,
                            channel_names=np.asarray(names), target_names=np.asarray(targets), target_index=slots)
        with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["time_s", "target", "target_normal_N", "strongest_active_channel", "peak_normal_N"])
            for stamp, slot, row in zip(t, slots, f):
                k = int(np.argmax(row))
                writer.writerow([f"{stamp:.4f}", targets[slot], f"{row[target_indices[slot]]:.7f}",
                                 names[k] if row[k] > 0 else "", f"{row[k]:.7f}"])
        print(f"Saved {output.with_suffix('.csv').name} and {output.with_suffix('.npz').name}")


if __name__ == "__main__":
    main()
