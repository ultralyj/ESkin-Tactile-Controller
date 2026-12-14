"""Strict P9 attribution in independently rerun ground simulations, distinct from raw scores."""
import numpy as np

from .evidence import read
from .learn import load
from .transport_gate_points import AGE


TOL = 1e-5
MIN_MOVE = .005
FIELDS = ("qpos","box_pose_50hz","applied_action_50hz","armor_impulse_Ns",
          "height_m","wrist_end_N","chassis_hit_50hz","tipped","dropped")


def readout(folder,key):
    path = folder/(key+".npz")
    with np.load(path) as z:
        data = {k:z[k] for k in (*FIELDS,"goal","start","steps","task")}
    data["sensed"] = load(path.with_suffix(".sensor.pt"))["sensors"].numpy()
    data["height_pts"] = load(path.with_suffix(".motion.pt")).numpy()[:,:,:2]
    return data


def maximum(x):
    return float(np.abs(x).max(initial=0.))


def shared(base,alt,j,t):
    for k in (*FIELDS,"height_pts","sensed"):
        n = t+1 if k in ("sensed","height_pts") else t
        before,after = base[k][:n,j],alt[k][:n,j]
        if np.issubdtype(before.dtype,np.bool_):
            if not np.array_equal(before,after):
                return False
        else:
            if not maximum(before-after)<=TOL:
                return False
    u,v = (a["applied_action_50hz"][t,j,:12] for a in (base,alt))
    return maximum(u-v)<=TOL


def before_event(ticks,j,end):
    first = ticks["bad"][j]
    return min(first,end) if first>=0 else end


def half_at(data,ticks,j,end):
    start = ticks["support"][j]
    if start<0 or end<=start or data["task"][j]!="Air":
        return -1
    vector = data["goal"][j,:2]-data["start"][j,:2]
    xy = data["box_pose_50hz"][start:end,j,:2]
    net = (xy-xy[0])@vector/(vector@vector)
    a = data["armor_impulse_Ns"][start:end,j]
    side = a[:,:2]+a[:,2:4]
    valid = (side[:,:,0]>2e-5).all(1)&(side[:,:,1]>0).all(1)&(data["height_m"][start:end,j]>.05)
    stable = np.convolve(valid.astype(np.int32),np.ones(25,dtype=np.int32),"full")[:len(net)]==25
    found = np.flatnonzero(stable&(net>=.5))
    return int(start+found[0]) if len(found) else -1


def certify(a,b,base,alt,j):
    end = min(int(a["steps"][j]),int(b["steps"][j]))
    difference = np.abs(a["applied_action_50hz"][:end,j,12:]-b["applied_action_50hz"][:end,j,12:])
    indices = np.flatnonzero((difference>TOL).any(1))
    start = alt["trigger"][j]
    item = dict(source=j,switch=start+AGE if start>=0 else -1,delta=-1,common=False,
               separation=-1,half=-1,half_baseline=-1,hit=False,earned=False)
    if not len(indices):
        return item
    t = int(indices[0])
    item["delta"] = t
    if (start<0 or start!=base["trigger"][j] or t<start+AGE
            or maximum(a["applied_action_50hz"][start:t+1,j,12:])>TOL or not shared(a,b,j,t)):
        return item
    item["common"] = True
    stop = min(before_event(alt,j,end),before_event(base,j,end))
    if stop<=t:
        return item
    dist = np.linalg.norm(b["qpos"][t:stop,j,:2]-a["qpos"][t:stop,j,:2],axis=1)
    actual = np.flatnonzero(dist>MIN_MOVE)
    if not len(actual):
        return item
    effect = int(t+actual[0])
    item["separation"] = effect
    # Require the event before either trace diverges owing to termination or an incident.
    item["half"] = half_at(b,alt,j,stop)
    item["half_baseline"] = half_at(a,base,j,before_event(base,j,int(a["steps"][j])))
    item["earned"] = bool(item["half"]>effect and item["half_baseline"]<0)
    return item


def compare(folder,report,key):
    control = key.split("-")[0]+"-park"
    base = readout(folder,control)
    alt = readout(folder,key)
    ref = report["support"][control]["ticks"]
    new = report["support"][key]["ticks"]
    rows = read(folder/(key+".json"))
    differences = report["paired"][key]
    results = []
    for j in range(len(rows)):
        item = certify(base,alt,ref,new,j)
        if item["separation"]>=0 and j in differences["hit_gained"] and rows[j]["success"]:
            reached = int(round(rows[j]["first_s"]*50))-1
            stop = min(before_event(new,j,int(alt["steps"][j])),before_event(ref,j,int(base["steps"][j])))
            item["hit"] = bool(item["separation"]<reached<stop)
        results.append(item)
    def ids(f):
        return [r["source"] for r in results if f(r)]
    return dict(first_difference=ids(lambda r:r["delta"]>=0),matched=ids(lambda r:r["common"]),
                physical=ids(lambda r:r["separation"]>=0),robust_half=ids(lambda r:r["earned"]),
                robust_hit=ids(lambda r:r["hit"]),
                robust_clean=ids(lambda r:r["hit"] and r["source"] in differences["clean_gained"]),cases=results)
