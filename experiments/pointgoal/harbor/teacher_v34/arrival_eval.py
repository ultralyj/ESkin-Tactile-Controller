"""3.4.2. Fixed arrival experiment metrics and review gate (CPU only)."""
from collections import Counter
import numpy as np


RISKS = ("chassis","wrist","tipped","dropped","landed","regrasp")
MODES = ("stop","hold","both")


def end_metrics(data,i):
    n = int(data["steps"][i])
    s = int(data["first_end"][i])-1
    x = slice(s,n),i
    a = data["armor_impulse_Ns"][x]
    arms = a[:,:2]+a[:,2:4]
    support = ((arms[:,:,0]>2e-5).all(1) & (arms[:,:,1]>0).all(1)
               & (data["height_m"][x]>.05))
    speeds = data["speeds"][x]
    err = data["error_m"][x]
    quiet = (speeds < [.03,.1,.03,.1]).all(1)
    good = quiet & support & (err<.02)
    runs = np.convolve(good.astype(int),np.ones(25,dtype=int),"full")[:len(good)]
    indices = np.flatnonzero(runs==25)
    terminal = slice(-25,None)
    return dict(first_hold_s=float(indices[0])/50 if len(indices) else None,
                peak_m=float(err[terminal].max()), final_m=float(err[-1]),
                max_speeds=speeds[terminal].max(0).tolist(),
                support_ticks=int(support[terminal].sum()),near_ticks=int((err[terminal]<.02).sum()),
                quiet_ticks=int(quiet[terminal].sum()), overlap_ticks=int(good[terminal].sum()),
                arm_excursion_rad=float(np.abs(data["ctrl"][x][:,2:]-data["ctrl"][s,i,2:]).max()),
                wheel_peak_rad_s=float(np.abs(data["ctrl"][x][:,:2]).max()))


def adjudicate(original, variants, mode):
    refs = [original,*variants["F"]]
    trial = variants[mode]
    if len(refs)!=3 or len(trial)!=2:
        raise ValueError("unpaired outcomes")
    base_hit = any(r["settled"] for r in refs)
    all_hit = all(r["settled"] for r in trial)
    changed = all(r["effective_early"] for r in trial)
    risks = [k for k in RISKS if not all(r[k] for r in refs) and any(r[k] for r in trial)]
    return dict(gain=bool(not base_hit and all_hit and changed),
                lost=bool(base_hit and not all_hit),new_risks=risks,
                repeat_disagree=bool(trial[0]["settled"]!=trial[1]["settled"]),
                changed_both=bool(changed))


def aggregate(pools, modes=MODES):
    result = dict(pools=len(pools),floor=sum(p["n"] for p in pools),
                  clean=sum(p["clean"] for p in pools),eligible=sum(p["eligible"] for p in pools),
                  original_settled=sum(p["settled"] for p in pools),
                  skipped=dict(sum((Counter(p["skipped"]) for p in pools),Counter())))
    cases = [row for pool in pools for row in pool["cases"]]
    result["F_settled"] = [sum(r["variants"]["F"][j]["settled"] for r in cases) for j in range(2)]
    result["F_disagree"] = sum(r["variants"]["F"][0]["settled"] !=
                               r["variants"]["F"][1]["settled"] for r in cases)
    result["F_vs_ground_disagree"] = sum(any(v["settled"]!=r["original"]["settled"]
                                            for v in r["variants"]["F"]) for r in cases)
    result["modes"] = {}
    for mode in modes:
        counts = Counter()
        keys = ("gain","lost","repeat_disagree","changed_both")
        gains = []
        losses = []
        incidents = []
        for row in cases:
            key = [row["seed"],row["case"]]
            comparison = adjudicate(row["original"],row["variants"],mode)
            counts.update({k:int(comparison[k]) for k in keys})
            if comparison["gain"]:
                gains.append(key)
            if comparison["lost"]:
                losses.append(key)
            if comparison["new_risks"]:
                incidents.append([*key,comparison["new_risks"]])
        scores = [sum(r["variants"][mode][j]["reward"] for r in cases) for j in range(2)]
        settled = [sum(r["variants"][mode][j]["settled"] for r in cases) for j in range(2)]
        passed = len(gains)>=3 and len({key[0] for key in gains})>=2 and not losses and not incidents
        result["modes"][mode] = dict(**{k:counts[k] for k in keys},scores=scores,settled=settled,
                                     passed=passed,gains=gains,losses=losses,incidents=incidents)
    return result


def choose(summary):
    scores = summary["modes"]
    passed = [k for k,v in scores.items() if v["passed"]]
    if not passed:
        return None
    return max(passed,key=lambda k:(scores[k]["gain"],min(scores[k]["scores"]),
                                    k!="both",k=="stop"))
