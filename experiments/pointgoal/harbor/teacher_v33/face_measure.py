"""3.3.6-P5. Box-face geometry estimated solely from the current surface cloud."""
import sys
from pathlib import Path

import numpy as np
import torch

from harbor.pointgoal.environment import limit_student_action
from harbor.pointgoal.core import sha
from tacdex import geometry
from . import fast_gate, fast_pool, prefix_audit
from .evidence import read, save
from .learn import load, save as save_weights

VERSION = "3.3.6-P5"
SOURCES = tuple(fast_pool.TRAIN)
CACHE = "face-training"
STRIDE = 4
FLOOR = .035
BASE = 9
WIDTH = 20


def inputs(cloud):
    # Reproduce the stored point precision during training and inference.
    if cloud.ndim != 4 or tuple(cloud.shape[1:]) != (2, 128, 6):
        raise ValueError("Unexpected point dimensions")
    sensor = cloud.half().float()
    _, centers, sizes, axes = geometry.box_features(sensor, poses=True)
    xy = centers[:, 0, :2]
    box = axes[:, 0, :2, :2]
    # Select the side whose outward horizontal normal points most nearly toward the axle.
    direction = torch.nn.functional.normalize(-xy, dim=1)
    weight = (box * direction[:, :, None]).sum(1)
    idx = weight.abs().argmax(1)
    k = torch.arange(len(cloud), device=cloud.device)
    normal = torch.nn.functional.normalize(box[k, :, idx]*weight[k, idx, None].sign(), dim=1)
    tangent = torch.stack((-normal[:, 1], normal[:, 0]), 1)
    across = (xy*tangent).sum(1)
    along = -(xy*normal).sum(1)
    extent = sizes[k, 0, idx]*.5
    extent_other = sizes[k, 0, 1-idx]*.5
    r = xy.norm(dim=1)
    heading = torch.atan2(xy[:, 0], -xy[:, 1])
    surface = torch.atan2(-normal[:, 0], normal[:, 1])
    floor = sensor[:, 0, :, 2].amin(1)+.25
    # All gains are static input scales. Neither method has an action rule.
    x = torch.stack((xy[:, 0], xy[:, 1], r, heading, heading.sin(), heading.cos(),
                     (r-.6)*5, heading*8, floor*10,
                     normal[:, 0], normal[:, 1], surface, across*3, along, extent*5, extent_other*5,
                     along-extent, across*12, (along-extent-.4)*8, surface*8), dim=1)
    if x.shape != (len(cloud), WIDTH):
        raise ValueError("Geometry width changed")
    return x.clamp(-4, 4), floor, xy, surface


def summarize(values):
    return np.quantile(values, [.5, .95, .99, 1.]).tolist()


def error(xy, angle, q, obj):
    # Compare observation t to pose t-1 (or reset), for measurement validation only.
    w, x, y, z = q[:, 3:7].T
    yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    yaw_box = np.arctan2(obj[:, 6], obj[:, 3])
    signed = (angle-yaw_box+yaw+np.pi/4) % (np.pi/2) - np.pi/4
    dx, dy = (obj[:, :2]-q[:, :2]).T
    xy_expected = np.stack((np.cos(yaw)*dx+np.sin(yaw)*dy, -np.sin(yaw)*dx+np.cos(yaw)*dy), 1)
    return np.abs(signed), np.linalg.norm(xy-xy_expected, axis=1)


def identity(root, name):
    stream = root/name
    doc = read(stream/"lift.json")
    info = read(root/prefix_audit.CHECKS/(name+".json"))
    if (name not in SOURCES or doc["role"] != "train" or info["role"] != "train"
            or doc["seed"] != fast_pool.JOBS[name][0] or info["seed"] != doc["seed"]
            or info["test"] != "sealed" or doc["test"] != "sealed"
            or doc["sha"] != info["hashes"]["lift.pt"] or info["episodes"] != len(doc["index"])
            or [r["source"] for r in doc["index"]] != info["sources"]
            or any(sha(stream/k) != h for k,h in info["hashes"].items())
            or sha(Path(prefix_audit.__file__)) != info["checker"]):
        raise ValueError("Unverified training source")
    return doc, info


def extract(root, name):
    doc, info = identity(root, name)
    folder = root/name
    data = load(folder/"lift.pt")
    labels = []
    times = []
    sources = []
    # First three consecutive high observations latch the return to the original policy.
    for item in doc["index"]:
        offset, n = item["offset"], item["length"]
        sample = data[offset:offset+n]
        altitude = sample[:, :768].reshape(n,128,6)[:, :, 2].float().amin(1)+.25
        high = altitude > FLOOR
        hit = torch.where(high[2:] & high[1:-1] & high[:-2])[0]
        end = int(hit[0])+2 if len(hit) else n
        t = np.arange(0, end, STRIDE)
        times.append(t)
        sources.append(np.full_like(t, item["source"]))
        labels.append(t+offset)
    sel = np.concatenate(labels)
    t, src = np.concatenate(times), np.concatenate(sources)
    output, positions, angles, limited = [], [], [], []
    for ids in np.array_split(sel, (len(sel)+255)//256):
        b = data[ids].float()
        cloud = b[:,:1536].reshape(-1, 2, 128, 6)
        x, floor, xy, angle = inputs(cloud)
        target = limit_student_action(b[:,-14:], cloud)
        if (not torch.equal(limit_student_action(target, cloud), target)
                or not torch.equal(b[:,-14:-2], target[:,:12]) or target.abs().max()>1.00001):
            raise ValueError("Incompatible student limiter")
        output.append(torch.cat((x, target[:,-2:]), 1))
        positions.append(xy.numpy())
        angles.append(angle.numpy())
        limited.append((target[:,-2:]-b[:,-2:]).abs().amax(1))
    values = torch.cat(output)
    if len(values) != len(sel) or not torch.isfinite(values).all():
        raise ValueError("Nonfinite point measurement")
    with np.load(folder/"ground.npz") as z:
        q = z["qpos"][t-1,src]
        obj = z["box_pose_50hz"][t-1,src]
        q[t==0] = z["initial_qpos"][src[t==0]]
        obj[t==0] = z["initial_pose"][src[t==0]]
        if not torch.equal(data[sel,-14:], torch.from_numpy(z["applied_action_50hz"][t,src]).half()):
            raise ValueError("Timing error in steering labels")
    a, r = error(np.concatenate(positions), np.concatenate(angles), q, obj)
    eps = torch.cat(limited)
    # State errors are audited over the entire pool. Nothing is filtered by those errors.
    report = dict(seed=doc["seed"], rows=len(values), sources=info["sources"],
                  table=sha(root/prefix_audit.CHECKS/(name+".json")),
                  yaw_rad=summarize(a), center_m=summarize(r), yaw_over_02=int((a>.02).sum()),
                  center_over_005=int((r>.005).sum()), limited_over_001=int((eps>.001).sum()),
                  max_change=float(eps.max()), passed=bool(np.mean(a>.02)<.01 and np.mean(r>.005)<.01))
    return values, report


def code():
    return dict(sensor=sha(Path(__file__)), estimation=sha(Path(geometry.__file__)))


def prepare(root):
    path = root/CACHE
    if path.exists():
        raise ValueError("Existing face geometry table")
    source, gate = fast_gate.authorized(root)
    if any(fast_pool.JOBS[k][0] not in source["info"]["pools"] for k in SOURCES):
        raise ValueError("Sources not registered")
    path.mkdir()
    report = {}
    for job in SOURCES:
        values, info = extract(root, job)
        dest = path/(job+".pt")
        save_weights(dest, values)
        if not torch.equal(load(dest),values):
            raise ValueError("Unrecoverable geometry table")
        info["sha"] = sha(dest)
        report[job] = info
        print(job, {k:v for k,v in info.items() if k not in ("table","sources","sha")}, flush=True)
    save(path/"verified.json",dict(version=VERSION, guard=gate, sources=report, stride=STRIDE,
            floor_m=FLOOR, latch_ticks=3, features=WIDTH, code=code(), test="sealed",
            measured_quantiles=[.5,.95,.99,1.], passed=all(x["passed"] for x in report.values())))


if __name__ == "__main__":
    torch.set_num_threads(2)
    prepare(Path(sys.argv[1]))
