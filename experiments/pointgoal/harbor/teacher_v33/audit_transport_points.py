"""Independent, post-run audit of P9 wheel models and transport. Never select a policy here."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from harbor.pointgoal import core,evaluation
from . import transport_trial_points as exp, transport_fit_points as fit
from . import entry_audit, entry_view, student_support as support, transport_credit
from .evidence import read,save
from .learn import load


def calibration(root):
    source = root/fit.JOB
    end = read(root/(fit.JOB+"-end.json"))
    stored = read(source/"result.json")
    if (end["stage"]!="finished" or stored["plan"]!=fit.prepare(root) or stored["test"]!="sealed"
            or end["student_updates"]!=stored["student_updates"]
            or stored["student_updates"]!=fit.STEPS*(8+len(stored["full"]))):
        raise ValueError("Inconsistent transport fit")
    gate = read(root/fit.gate.CHECK)
    shards = {}
    for name,r in stored["manifest"].items():
        path = source/(name+".pt")
        if r["sha"]!=core.sha(path):
            raise ValueError("Motion observation cache changed")
        values = load(path)
        if not all(torch.isfinite(v).all() for v in values.values()):
            raise ValueError("Nonfinite examples")
        source_rows = []
        sample = []
        raw = load(root/name/"examples.pt")
        for row in gate["pools"][name]["entries"]:
            j = row["offset"]+row["stop"]+fit.gate.AGE
            segment = raw[j:row["offset"]+row["n"]]
            if len(segment):
                sample.append(sum(len(z) for z in source_rows))
                source_rows.append(segment)
        data = torch.cat(source_rows)
        if len(data)!=r["frames"] or not torch.equal(values["y"],data[:,-2:].float()):
            raise ValueError("Future, shifted or truncated command labels")
        # Check a full motion frame of every retained episode on a different device.
        x,blank = fit.inputs(data[sample,:1536].reshape(-1,2,128,6),True)
        delta = (x-values["x"][sample]).abs().amax(1)
        shards[name] = dict(samples=len(sample),max_feature_abs=float(delta.max()),
                  over_01=int((delta>.01).sum()),blank_max=float((blank-values["blank"][sample]).abs().max()))
    result = {}
    for key,row in stored["folds"].items():
        item = source/(key+".pt")
        part = load(source/(row["held"]+".pt"))
        obj = load(item)
        if (core.sha(item)!=row["sha"] or obj["held"]!=row["held"]
                or obj["recipe"]!=row["recipe"] or obj["gate"]!=stored["plan"]["gate"]):
            raise ValueError("Fold mismatch")
        model = fit.Policy().eval()
        model.load_state_dict(obj["model"],strict=True)
        stats = fit.compare(model,part)
        if stats["passed"]!=row["validation"]["passed"]:
            raise ValueError("Device-dependent admission")
        for k in ("mae","park","blind"):
            np.testing.assert_allclose(stats[k],row["validation"][k],atol=.001,rtol=.001)
        result[key] = stats
    admitted = [recipe for recipe in fit.RECIPES if all(result[recipe+"-"+k]["passed"] for k in shards)]
    if admitted!=stored["admitted"] or set(admitted)!=set(stored["full"]):
        raise ValueError("Selected despite calibration")
    dest = root/(fit.JOB+"-recheck.json")
    if dest.exists():
        raise ValueError("Duplicate verification")
    save(dest,dict(version=fit.VERSION,test="sealed",audit=core.sha(Path(__file__)),
             fit=core.sha(source/"result.json"),shards=shards,results=result,admitted=admitted))
    print(shards,admitted)


def distance(doc,j,start,stop):
    """Count horizontal progress only within a continuous event-free history."""
    if start<0 or start>stop:
        return dict(peak=None,minimum_horizontal_m=None,half=False,closer=False)
    xy = doc["box_pose_50hz"][start:stop+1,j,:2]
    target = doc["goal"][j,:2]
    goal = target-doc["start"][j,:2]
    progress = (xy-xy[0])@goal/(goal@goal)
    a = doc["armor_impulse_Ns"][start:stop+1,j]
    sides = a[:,:2]+a[:,2:4]
    valid = (sides[:,:,0]>2e-5).all(1)&(sides[:,:,1]>0).all(1)&(doc["height_m"][start:stop+1,j]>.05)
    valid = np.convolve(valid.astype(np.int32),np.ones(25,dtype=np.int32),'full')[:len(xy)]==25
    r = np.linalg.norm(xy-target,axis=1)
    peak = float(progress[valid].max()) if valid.any() else None
    nearest = float(r[valid].min()) if valid.any() else None
    return dict(peak=peak,minimum_horizontal_m=nearest,half=bool(peak is not None and peak>=.5),
               closer=bool(nearest is not None and nearest<=.5*r[0]))

def confirm_episode(folder,key,summary):
    trace = folder/(key+".npz")
    rows = read(folder/(key+".json"))
    facts = summary["timing"][key]
    if (facts["motion"]!=core.sha(trace.with_suffix(".motion.pt")) or facts["trace_sha"]!=core.sha(trace)
            or facts["sensor_sha"]!=core.sha(trace.with_suffix(".sensor.pt"))):
        raise ValueError("Altered motion log")
    motion = load(trace.with_suffix(".motion.pt"))
    measurements = load(trace.with_suffix(".sensor.pt"))
    with np.load(trace) as z:
        data = {k:z[k] for k in z.files}
    if (int(data["seed"])!=fit.DEV or str(data["split"])!="dev"
            or evaluation._score(data,data["task"],"box")!=rows or len(rows)!=96
            or exp.p6.bc.summarize(rows)!=summary["ground"][key]):
        raise ValueError("Ground scores changed")
    continuous = support.measure(data,rows,facts["first"])
    if (continuous!=summary["support"][key] or exp.progress(trace,continuous)!=summary["progress"][key]):
        raise ValueError("Incorrect movement totals")
    t = continuous["ticks"]
    outcomes = []
    starts = np.asarray(facts["first"])
    requests = measurements["requested"].numpy()
    wheel = data["applied_action_50hz"][:,:,12:]
    for j,r in enumerate(rows):
        end = int(data["steps"][j])
        start = int(starts[j])
        a = motion[:end,j].numpy()
        if not np.array_equal(a[1:,6:],wheel[:end-1,j]) or np.any(a[0,6:]):
            raise ValueError("Previous command unknown")
        if start>=0 and start+fit.gate.AGE<end:
            launch = start+fit.gate.AGE
            needed = a[start,1]>exp.HEIGHT
            live = (a[launch:,:2]>exp.HEIGHT).all(1).cumprod().astype(bool)
            enabled = needed & live & (not key.endswith("-park"))
            if not np.array_equal(a[launch:,3].astype(bool),enabled):
                raise ValueError("Unexpected switch")
            prior = a[launch:,6:]
            request = np.where(enabled[:,None],a[launch:,4:6],0.)
            limits = np.asarray(exp.LIMITS)
            expected = prior+np.clip(request-prior,-limits,limits)
            np.testing.assert_allclose(expected,requests[launch:end,j,12:],atol=1e-6)
        if r["task"]=="Air":
            latest = t["bad"][j]-1 if t["bad"][j]>=0 else end-1
            item = distance(data,j,t["support"][j],latest)
            q = data["qpos"][:end,j,:2]
            move = start+fit.gate.AGE
            physical = bool(j in facts["moving"] and start>=0 and latest>=move and
                    np.linalg.norm(q[move:latest+1]-q[move-1],axis=1).max()>.005)
            outcomes.append(dict(case=j,moved=physical,**item))
    return dict(scores=continuous["counts"],air=outcomes,
         half=[r["case"] for r in outcomes if r["moved"] and r["half"]],
         closer=[r["case"] for r in outcomes if r["moved"] and r["closer"]])

def ground(root):
    path = root/exp.JOB
    summary = read(path/"result.json")
    if (read(root/(exp.JOB+"-end.json"))["stage"]!="finished" or summary["test"]!="sealed"
            or summary["plan"]!=read(path/"protocol.json") or summary["plan"]["dev"]!=fit.DEV
            or summary["plan"]["teacher_motion"]!=core.sha(root/fit.JOB/"result.json")):
        raise ValueError("Incomplete or altered study")
    details = {}
    views = {}
    common = None
    for key in summary["ground"]:
        file = path/(key+".npz")
        facts = confirm_episode(path,key,summary)
        details[key] = facts
        data = entry_audit.report(file)
        reference,views[key] = entry_view.pack(file,dict(reports={key:data}),read(file.with_suffix(".json")))
        if common is not None:
            for k in reference:
                np.testing.assert_array_equal(reference[k],common[k])
        common = reference
        if not key.endswith("-park"):
            control = read(path/(key.split("-")[0]+"-park.json"))
            if exp.p6.lift.compare(control,read(file.with_suffix(".json")))!=summary["paired"][key]:
                raise ValueError("Incorrect pairing")
            facts["credit"] = transport_credit.compare(path,summary,key)
            print(key,{k:len(v) for k,v in facts["credit"].items() if k!="cases"})
        print(key,"moving+half",facts["half"],"moving+closer",facts["closer"])
    audit = dict(version=fit.VERSION,role="diagnostic_only",test="sealed",source=core.sha(path/"result.json"),
            checker=core.sha(Path(__file__)),credit_code=core.sha(Path(transport_credit.__file__)),results=details)
    dest = root/(exp.JOB+"-recheck.json")
    if dest.exists():
        raise ValueError("Repeated audit")
    save(dest,audit)
    obj = dict(version=fit.VERSION,job=exp.JOB,role="development",models=views,seed=fit.DEV,
          hop=entry_view.HOP,tasks=common["task"].tolist(),
          sizes=np.rint(common["size"]*1000).astype(int).tolist(),
          goals=np.rint(common["goal"]*1000).astype(int).tolist())
    template = Path(__file__).with_name("entry_view.html").read_text(encoding="utf8")
    text = (template.replace("底盘进场对照","承重后行进对照").replace("POINT_336.md","POINT_3312.md")
            .replace("底盘走到箱子前，方向对了吗？","双臂夹持后，箱子能运到目标吗？")
            .replace("const title={","const title={park:'原地保持',combined:'含受限转向示范',")
            .replace("k.endsWith('-face')","k.endsWith('-combined')")
            .replace("k.endsWith('-velocity')","k.endsWith('-anchors')")
            .replace("同一起点、目标和传感器随机流。","同一起点、目标和表面采样种子。地面目标不尝试抬箱。")
            .replace("__PANEL__",json.dumps(obj,separators=(",",":"),allow_nan=False)))
    with (root/"POINT_BC10.html").open("x",encoding="utf8") as stream:
        stream.write(text)


if __name__=="__main__":
    torch.set_num_threads(2)
    {"calibration":calibration,"ground":ground}[sys.argv[2]](Path(sys.argv[1]))
