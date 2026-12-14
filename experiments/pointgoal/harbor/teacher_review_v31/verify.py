"""v3.1.2. Independently rescore all ranking runs and check logged interventions."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(path):
    from harbor.pointgoal.evaluation import _score
    from .decision import _read
    root = path.parent
    spec = read(root/"spec.json")
    data = read(root/"restore.json")
    selected = data["selected"][path.stem.split("-")[0]]
    n = len(selected["source"])
    rows, _ = _read(path, n)
    with np.load(path.with_suffix(".npz")) as d:
        keys = "initial_error_m error_m initial_pose box_pose_50hz size rotation goal height_m armor_impulse_Ns start dropped tipped chassis_hit_50hz wrist_end_N steps source branch_frame".split()
        a = {k:d[k] for k in keys}
        assert np.array_equal(a["source"], np.repeat(selected["source"], 16))
        assert np.array_equal(a["branch_frame"], np.repeat(selected["age"], 16))
        recomputed = _score(a, ["Air"]*(16*n), "box")
        assert recomputed == read(path.with_suffix(".json"))
        for k in ("start", "size", "goal", "rotation", "initial_pose"):
            assert np.array_equal(a[k], np.repeat(a[k][::16], 16, axis=0))
        q = d["qpos"]
        before = q[a["branch_frame"]-1, np.arange(16*n)]
        assert np.array_equal(before, np.repeat(before[::16], 16, axis=0))
        valid = np.arange(len(q))[:, None] < a["steps"]
        assert np.isfinite(q[valid]).all()
        del q
        steps = a["steps"]
        audit = d["audit"]
        offset = d["offset"]
        guard = float(audit[..., 17][valid].max())
        # Terminal records clear controller memory after applying the last command.
        nonterminal = np.arange(len(valid))[:, None] < steps-1
        slew = np.abs(np.diff(offset, axis=0))[nonterminal[1:]].max(0)
        assert np.all(slew <= np.array(spec["rates"])+1e-7)
        assert guard <= 1e-6
        counts = {}
        for j, name in enumerate(spec["actions"]):
            group = rows[j::16]
            counts[name] = dict(changed=sum(x["changed"]>0 for x in group),
                                clean=[x["source"] for x in group if x["clean_carry"]],
                                dropped=sum(x["dropped"] for x in group),
                                hit=sum(x["success"] for x in group),
                                median_changed_frames=float(np.median([x["changed"] for x in group])))
        return dict(tag=path.name, rows=len(rows), scored_frames=int(steps.sum()),
                    suffix_frames=int((steps-a["branch_frame"]).sum()),
                    max_guard=guard, max_slew=slew.tolist(), branches=counts)


def main(root, names):
    spec = read(root/"spec.json")
    for k, v in spec["code"].items():
        assert hashlib.sha256((root.parent/"source"/k).read_bytes()).hexdigest() == v
    restore = read(root/"restore.json")
    failed = {(v["source"],v["age"]) for v in restore["rows"] if not v["ok"]}
    passed = {(v["source"],v["age"]) for v in restore["rows"] if v["ok"]}
    for stage, rows in restore["selected"].items():
        assert set(zip(rows["source"], rows["age"])) <= (passed-failed)
    result = []
    for name in names:
        item = verify(root/name)
        print(name, item["rows"], item["max_guard"], flush=True)
        result.append(item)
    (root/("verified-"+names[0]+".json")).write_text(json.dumps(dict(version="3.1.2", runs=result),
                                                 indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
