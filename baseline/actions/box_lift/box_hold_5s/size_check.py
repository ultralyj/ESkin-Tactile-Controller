"""Screen grasp geometries in separate simulated rollouts before physical replay."""
from hashlib import sha256
import json
import os
from pathlib import Path

import mujoco as mj
from hold import ROOT, SIZE, experiment, write_csv

OUT = ROOT / "results" / "stationary"
TEST_SIZES = ((.36,.46,.66), (.37,.52,.68), SIZE, (.42,.47,.72), (.44,.54,.74),
              (.41,.50,.70), (.40,.48,.70))


def proposals(size):
    # First keep the closure target 17.5 cm behind the near face. Alternatives
    # shift arm contact fore/aft or change stopping clearance, never box pose.
    pairs = [
        dict(front=.27,bias=size[1]/2-.175,gain=1.5),
        dict(front=.27,bias=.075,gain=1.5),
        dict(front=.285,bias=.035,gain=1.5,stop_tolerance=.008),
    ]
    seen=set()
    for item in pairs:
        key=tuple((k,round(v,8)) for k,v in sorted(item.items()))
        if key not in seen:
            seen.add(key)
            yield item


def save_json(path,obj):
    tmp=path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def fingerprint():
    h=sha256(mj.__version__.encode())
    for name in ("scene.xml","policy.json","task.py","kinematics.py","controller.py","hold.py","size_check.py"):
        h.update((ROOT/name).read_bytes())
    for mesh in sorted((ROOT/"meshes").glob("*")):
        if mesh.is_file():
            h.update(mesh.read_bytes())
    return h.hexdigest()


def checked(size, *, use_cache=False):
    size=tuple(size)
    tag="x".join(format(x,".8g") for x in size)
    OUT.mkdir(exist_ok=True,parents=True)
    path=OUT/(tag+".json")
    version=fingerprint()
    if use_cache and path.exists():
        saved=json.loads(path.read_text(encoding="utf-8"))
        if saved["fingerprint"]==version and tuple(saved["size_m"])==size:
            return saved
    report=dict(size_m=size,fingerprint=version,passed=False,attempts=[],selected=None)
    for plan in proposals(size):
        try:
            result,rows,checks=experiment(0,"level",size=size,stationary=True,fine=True,detail=True,**plan)
        except RuntimeError as error:
            report["attempts"].append(dict(plan=plan,error=str(error)))
            continue
        report["attempts"].append(dict(plan=plan,result=result))
        if (result["passed"] and not result["approach_contacts"] and not result["chassis_hit_before_lift"]
                and result["max_approach_shift_mm"]<=1 and result["max_shift_before_lift_mm"]<=5):
            report.update(passed=True,selected=plan)
            write_csv(OUT/(tag+"_control.csv"),rows)
            write_csv(OUT/(tag+"_physics.csv"),checks)
            break
    save_json(path,report)
    return report


def sweep_case(size):
    result=checked(size)
    print(size, "PASS" if result["passed"] else "FAIL",flush=True)
    return result
