"""Execute a trained teacher, optionally record aligned student observations."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import time
import mujoco as mj
import mujoco.viewer as viewer
import numpy as np
from evaluate_teacher import parameters
from task import ROOT,LiftTask


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless",action="store_true")
    parser.add_argument("--record",type=Path,help="NPZ: student observations and teacher actions at 12.5 Hz")
    args=parser.parse_args()
    env=LiftTask();env.reset()
    action=parameters()
    joints=[env.m.joint(f"{s}_joint{k}") for s in "lr" for k in range(1,7)]
    touch=[i for i in range(env.m.nsensor) if env.m.sensor_type[i]==mj.mjtSensor.mjSENS_TOUCH]
    addr=env.m.sensor_adr[touch]
    labels=[env.m.sensor(i).name for i in touch]
    samples=[]
    with ExitStack() as stack:
        window=None if args.headless else stack.enter_context(viewer.launch_passive(env.m,env.d))
        if window:
            window.opt.flags[mj.mjtVisFlag.mjVIS_RANGEFINDER] = False
            window.cam.lookat[:]=(0,-1.10,.82)
            window.cam.azimuth,window.cam.elevation,window.cam.distance=28,-13,3.8
        if args.record:
            camera=stack.enter_context(mj.Renderer(env.m,height=120,width=160))
            camera_options = mj.MjvOption()
            camera_options.flags[mj.mjtVisFlag.mjVIS_RANGEFINDER] = False
            picture=mj.MjData(env.m)
            pr=np.array([j.qposadr[0] for j in joints]);vr=np.array([j.dofadr[0] for j in joints])
            def observe(e,speed,turn):
                if round(e.d.time/.04)%2:return
                # Render in a separate data buffer so recording cannot change
                # either the teacher solver's warm start or its sensor history.
                picture.qpos[:]=e.d.qpos
                mj.mj_kinematics(e.m,picture);mj.mj_comPos(e.m,picture)
                mj.mj_camlight(e.m,picture)
                raw=e.d.sensordata[e.prox_ids].copy()
                valid=(raw>=0)&(raw<=.08)
                camera.update_scene(picture,camera="head_rgbd",scene_option=camera_options)
                rgb=camera.render().copy()
                camera.enable_depth_rendering()
                depth=camera.render().copy()
                camera.disable_depth_rendering()
                samples.append((float(e.d.time),rgb,depth,e.d.qpos[pr].copy(),e.d.qvel[vr].copy(),
                                e.d.sensordata[addr].copy(),np.where(valid,raw,.08),valid,
                                np.r_[speed,turn,[e.d.ctrl[e.m.actuator(f"{s}_joint{k}").id]
                                                  for s in "lr" for k in range(1,7)]]))
            env.before_step=observe
        started=time.monotonic()
        def update(e):
            if window:
                if not window.is_running():raise KeyboardInterrupt
                if hasattr(window,"set_texts"):
                    h,bi,_,_,_=e.metrics()
                    skin=[e.d.sensordata[idx].sum() for idx in e.touch_ids]
                    window.set_texts((None,None,"Box clearance / skin L, R",
                                      f"{100*h:.1f} cm   /   {skin[0]:.2f}, {skin[1]:.2f} N"))
                window.sync()
                time.sleep(max(0.,started+e.d.time-time.monotonic()))
        try:
            env.approach(update)
            result=env.grasp(action,hook=update)
            print(result,flush=True)
            if args.record:
                keys=["time_s","head_rgb","head_depth_m","q_rad","qd_rad_s","touch_normal_N",
                      "prox_m","prox_valid","teacher_action_v_w_q"]
                data={k:np.stack(x) for k,x in zip(keys,zip(*samples))}
                np.savez_compressed(args.record,**data,touch_names=labels,
                                    prox_names=[env.m.sensor(i).name for i in range(env.m.nsensor)
                                                if env.m.sensor(i).name.startswith("prox_")])
            while window and window.is_running():
                mj.mj_step(env.m,env.d,nstep=env.substeps);update(env)
        except KeyboardInterrupt:
            pass


if __name__=="__main__":main()
