"""Full physical rollouts and interactive playback for the five-second hold."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

from hold import DT, ROOT, SIZE, experiment, write_csv
from size_check import OUT, TEST_SIZES, checked, save_json, sweep_case


CASES = {
    "fixed": (0., "fixed", 0.),
    "height": (0., "closed", 0.),
    "geometry": (-.05, "closed", 0.),
    "level": (-.05, "level", .3),
}
STARTS = {"nominal":(0.,0.,0.), "offset_a":(.012,.01,.008), "offset_b":(-.012,-.01,-.008)}


def run_case(job):
    method,start=job
    offset,mode,gain=CASES[method]
    result,rows,checks=experiment(offset,mode,fine=True,detail=True,initial=STARTS[start],gain=gain)
    dest=ROOT/"results"
    tag=f"{method}_{start}"
    write_csv(dest/(tag+".csv"),rows)
    write_csv(dest/(tag+"_physics.csv"),checks)
    result.update(method=method,start=start,initial_dx_dy_yaw=STARTS[start],
                  standoff_delta_m=offset,pitch_gain=gain)
    print(tag,json.dumps(result),flush=True)
    return result


class Viewer:
    def attach(self,e):
        import mujoco as mj
        import mujoco.viewer
        self.win=mujoco.viewer.launch_passive(e.m,e.d)
        self.win.cam.lookat[:]=(0,-1.45,.78)
        self.win.cam.azimuth,self.win.cam.elevation,self.win.cam.distance=38,-10,3.6
        self.win.opt.flags[mj.mjtVisFlag.mjVIS_RANGEFINDER]=False
        self.start=time.monotonic()

    def is_running(self):
        return self.win.is_running()

    def __call__(self,e):
        if not self.is_running():
            raise KeyboardInterrupt
        h,_,_,up,force=e.metrics()
        import math
        self.win.set_texts((None,None,"Clearance / tilt / side load",
                            f"{100*h:.1f} cm   {math.degrees(math.acos(max(-1,min(1,up)))):.1f} deg   {max(force):.1f} N"))
        self.win.sync()
        time.sleep(max(0.,self.start+e.d.time-time.monotonic()))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--evaluate",action="store_true",help="Check the standard sizes without pre-grasp pushing")
    mode.add_argument("--legacy-evaluate",action="store_true",help="Reproduce earlier hold-only comparisons")
    mode.add_argument("--check",action="store_true",help="Headless verification for the requested box")
    cli.add_argument("--size",type=float,nargs=3,metavar=("WIDTH","DEPTH","HEIGHT"),help="Metres; default 0.40 0.50 0.70")
    args=cli.parse_args()
    import math
    size=tuple(args.size or SIZE)
    if not all(math.isfinite(v) and v>0 for v in size):
        cli.error("--size requires three positive finite dimensions")
    if args.size and (args.evaluate or args.legacy_evaluate):
        cli.error("For a single size use --check --size W D H")
    if args.evaluate:
        with ProcessPoolExecutor(max_workers=3) as pool:
            data=list(pool.map(sweep_case,TEST_SIZES))
        save_json(OUT/"summary.json",data)
    elif args.legacy_evaluate:
        out=ROOT/"results"
        out.mkdir(exist_ok=True)
        jobs=[(k,"nominal") for k in CASES]+[("level",k) for k in STARTS if k!="nominal"]
        with ProcessPoolExecutor(max_workers=3) as pool:
            data=list(pool.map(run_case,jobs))
        (out/"summary.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
    elif args.check:
        result=checked(size)
        print(json.dumps(result,indent=2),flush=True)
        raise SystemExit(0 if result["passed"] else 1)
    else:
        print("Checking grasp feasibility for box",size,"m ...",flush=True)
        result=checked(size,use_cache=True)
        if not result["passed"]:
            print("No tested grasp met the no-push and five-second hold criteria. See",OUT,flush=True)
            raise SystemExit(1)
        viewer=Viewer()
        try:
            experiment(0,"level",stationary=True,size=size,display=viewer,**result["selected"])
        except KeyboardInterrupt:
            pass
        finally:
            if hasattr(viewer,"win"):
                viewer.win.close()
