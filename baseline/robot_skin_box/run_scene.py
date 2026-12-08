"""Interactive robot and box scene. Close the viewer to stop the simulation."""
import os
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np


def main():
    os.chdir(Path(__file__).resolve().parent)
    model = mujoco.MjModel.from_xml_path("scene.xml")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    names = [model.sensor(i).name for i in range(model.nsensor)]
    addresses = model.sensor_adr.copy()
    pads = np.array([model.geom("pad_" + name).id for name in names])
    colors = model.geom_rgba[pads].copy()
    steps_per_frame = max(1, round(1 / (60 * model.opt.timestep)))
    interval = steps_per_frame * model.opt.timestep

    with mujoco.viewer.launch_passive(model, data) as view:
        with view.lock():
            view.cam.lookat[:] = (0, -.90, .84)
            view.cam.azimuth, view.cam.elevation, view.cam.distance = 32, -17, 4.5
        while view.is_running():
            start = time.monotonic()
            with view.lock():
                mujoco.mj_step(model, data, nstep=steps_per_frame)
                force = data.sensordata[addresses]
                active = force > 1e-6
                model.geom_rgba[pads] = colors
                model.geom_rgba[pads[active]] = (1, .16, .07, 1)
                if active.any():
                    i = int(force.argmax())
                    status = f"{names[i]}   {force[i]:.3f} N"
                else:
                    status = "No skin contact"
            if hasattr(view, "set_texts"):
                view.set_texts((None, None, "Peak normal force", status))
            view.sync()
            time.sleep(max(0., interval - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
