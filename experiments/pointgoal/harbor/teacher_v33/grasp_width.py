"""3.3.11-P8. Validate small point-conditioned span perturbations on training poses."""
from pathlib import Path
import sys

import mujoco
import numpy as np
import torch

from harbor.pointgoal import core
from tacdex.feedback import forearm_shell_points
from tacdex.model import ARMS, build_model
from . import phase_profiles as pp, point_phase as phase
from .evidence import read, save
from .learn import load

VERSION = "3.3.11-P8"
MODES = ("park","again","narrow4","narrow8")
WIDTH_M = (0.,0.,.004,.008)
LIMIT_RAD = .03
DURATION = 25
HEIGHT_M = .05
CHECK = "width-calibration.json"


def difference(x, coef, width_m):
    if width_m not in WIDTH_M or x.shape[1:]!=(7,) or coef.shape!=(21,12):
        raise ValueError("Unknown perturbation")
    altered = x.clone()
    altered[:,4] -= width_m
    return ((pp.basis(altered,False)-pp.basis(x,False))@coef).clamp(-LIMIT_RAD,LIMIT_RAD)


def engage(cloud):
    if cloud.shape[1:]!=(2,128,6):
        raise ValueError("Both point clouds are required")
    return (cloud[:,:,:,2].amin(2)+.25>HEIGHT_M).all(1)


def command(t, previous, start, offset, active, home, limits, rates):
    """Keep the starting reference when inactive, never integrate a width offset twice."""
    goal = start + offset*min(1.,(t+1)/DURATION)
    q = phase.toward(goal,previous,home,limits,rates)
    return torch.where(active[:,None],q,previous)


class Pads:
    def __init__(self):
        cfg = core.load(core.PARENT)["config"]["env"]
        self.depth = float(cfg["armor_profile"][0])
        self.model,_ = build_model()
        self.data = mujoco.MjData(self.model)
        self.joints = [self.model.joint(j).qposadr[0] for j in ARMS]
        self.links = [self.model.body(side+"_link4").id for side in ("l","r")]
        self.pad = forearm_shell_points(self.model,torch.tensor([self.depth]))[0].numpy()

    def points(self, q):
        rows = np.empty((len(q),2,3))
        for i, state in enumerate(q):
            self.data.qpos[self.joints] = state
            mujoco.mj_kinematics(self.model,self.data)
            rotation = self.data.xmat[self.links].reshape(2,3,3)
            rows[i] = self.data.xpos[self.links]+(rotation@self.pad[:,:,None])[:,:,0]
        return rows


def assess(before,after,width_m):
    if (not width_m in WIDTH_M[2:] or len(before)==0 or before.shape!=after.shape
            or before.shape[1:]!=(2,3) or not np.isfinite(before).all() or not np.isfinite(after).all()):
        raise ValueError("Bad width diagnostic")
    def span(x):
        return np.linalg.norm(x[:,0]-x[:,1],axis=1)
    reduced = span(before)-span(after)
    dz = np.abs((after[:,:,2]-before[:,:,2]).mean(1))
    narrower = int((reduced>0).sum())
    median = float(np.median(reduced))
    z95 = float(np.quantile(dz,.95))
    passed = narrower>=.95*len(before) and .5*width_m<=median<=1.5*width_m and z95<.003
    return dict(n=len(before),narrower=narrower,median_m=median,vertical_95_m=z95,
                range_m=[float(reduced.min()),float(reduced.max())],passed=bool(passed))


def geometry(root):
    tables,manifest = pp.validate(root)
    measures = read(root/pp.pm.CACHE/"verified.json")
    conf = read(root/phase.JOB/"result.json")["plan"]
    limits = torch.tensor(conf["limits"])
    model = Pads()
    trials = {}
    for job in pp.pm.fm.SOURCES:
        data = load(root/pp.pm.CACHE/(job+".pt"))
        q = data["y"][:,-1]
        if (not torch.isfinite(q).all() or not torch.isfinite(data["x"]).all()
                or len(q)!=measures["jobs"][job]["summary"]["n"]):
            raise ValueError("Invalid calibration data")
        before = model.points(q.numpy())
        tests = {}
        for tag, width_m in zip(MODES[2:],WIDTH_M[2:],strict=True):
            delta = difference(data["x"],tables["grasp"][-1],width_m)
            new = (q+delta).clamp(limits[:,0],limits[:,1])
            after = model.points(new.numpy())
            stats = assess(before,after,width_m)
            tests[tag] = dict(**stats,peak_rad=float((new-q).abs().max()),
                    limited=int(((q+delta)!=new).any(1).sum()))
        trials[job] = tests
    passed = all(t["passed"] for row in trials.values() for t in row.values())
    return dict(version=VERSION,test="sealed",role="training_kinematics",passed=passed,
                depth_m=model.depth,profiles=manifest["profiles"],motion_m=list(WIDTH_M[2:]),
                source=core.sha(Path(__file__)),pools=trials)


def run(root):
    dest = root/CHECK
    if dest.exists():
        raise ValueError("Do not repeat or overwrite a geometry gate")
    result = geometry(root)
    save(dest,result)
    for job,row in result["pools"].items():
        for tag,item in row.items():
            print(job,tag,item["passed"],item["narrower"],item["n"],item["median_m"],
                  item["vertical_95_m"],item["peak_rad"],item["limited"])


if __name__=="__main__":
    torch.set_num_threads(2)
    run(Path(sys.argv[1]))
