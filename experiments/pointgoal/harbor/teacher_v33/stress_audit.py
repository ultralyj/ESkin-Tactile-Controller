"""Audit every packed perturbation before granting action or training credit."""
from collections import defaultdict

import numpy as np
from harbor.pointgoal.core import sha
from .evidence import read, physical
from .stress import packs, tally


def stream_ids(root, names, verification):
    reserved = set(verification)
    sampled = {read(root/read(root/job/"design.json")["pool"]/"spec.json")["sample_seed"] for job in names}
    if reserved & sampled:
        raise ValueError("Verification overlaps the baseline stream")
    used = reserved | sampled
    by_name = {}
    for job in names:
        spec = read(root/(job+"_stress")/"spec-stress.json")
        seeds = [spec["seed"]+i for i, _ in enumerate(packs(spec["candidates"], spec["draws"]))]
        if set(seeds) & used:
            raise ValueError("Perturbation streams overlap")
        by_name[job] = seeds
        used.update(seeds)
    return by_name


def audit(root, name, arm_q, check):
    folder = root/(name+"_stress")
    spec = read(folder/"spec-stress.json")
    expected = read(folder/"summary.json")
    if spec["draws"] != 8:
        raise ValueError("Expected eight surface samplings")
    trials = defaultdict(list)
    proof, baseline, shams, tips = [], 0, 0, set()
    for pack, group in enumerate(packs(spec["candidates"], spec["draws"])):
        check()
        prefix = folder/f"sample-{pack}"
        rows = read(prefix.with_suffix(".json"))
        with np.load(prefix.with_suffix(".npz")) as z:
            arrays = [z[k] for k in ("ctrl", "qpos", "branch_frame", "steps", "source")]
            shadow = z["delta"]
        offset = 0
        for options in group:
            for stream in range(8):
                f, control = rows[offset:offset+2]
                baseline += 1
                shams += int(f["clean_carry"] != control["clean_carry"])
                for j, p in enumerate(options):
                    col = offset + 2 + j
                    y = rows[col]
                    if (f["changed"] or control["changed"] or
                            any(r["source"] != p["source"] or r["age"] != p["age"]
                                for r in (f, control, y))):
                        raise ValueError("Unpaired stress output")
                    if y["tipped"] and not f["tipped"] and y["changed"]:
                        tips.add(p["action"])
                    if y["clean_carry"] and not f["success"] and y["changed"]:
                        response = physical(*arrays, offset, col, arm_q, shadow)
                        if not y["arm_changed"] or not response["ok"]:
                            raise ValueError(f"Unverified stress win: {name} {p} {stream}")
                        proof.append(dict(**p, stream=stream, pack=pack, **response))
                    trials[(p["index"], p["action"])].append(dict(F=f, repeat=control, Y=y))
                offset += len(options)+2
        if len(rows) != offset:
            raise ValueError("Unaccounted perturbation lanes")
    recovered = [dict(**p, **tally(trials[p["index"], p["action"]])) for p in spec["candidates"]]
    if (recovered != expected["by_option"] or len(proof) != expected["totals"]["gain"]
            or any(r["n"] != 8 for r in recovered)):
        raise ValueError("Perturbation evidence does not match archived summary")
    return dict(summary_sha=sha(folder/"summary.json"), baseline_pairs=baseline, sham_pairs=shams,
                gains=len(proof), tipped=sorted(tips), physical=proof)
