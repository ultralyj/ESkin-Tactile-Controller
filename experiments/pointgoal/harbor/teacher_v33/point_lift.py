"""3.3.6-P2. Balanced lift prefixes and limited history perturbation.

No case ID, phase marker, privileged state, or labels are accepted by the
inference model. Previous actions already belong to the 47-D proprioception.
"""
from copy import deepcopy
import gc
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from harbor.pointgoal import core, evaluation
from harbor.pointgoal.student import new_student
from . import fast_gate, fast_pool, prefix_audit
from . import point_probe as bc, point_servo as servo, servo_targets as targets
from .capacity import reserve
from .evidence import HAZARDS, read, save
from .learn import load, save as save_weights
from .night import Run


VERSION = "3.3.6-P2"
DEV = 4361403
PREV = slice(targets.PREVIOUS, targets.PREVIOUS+12)
ARM = slice(-14, -2)
BASE = "bc02"
FITS = ("mixed", "correct")
REVIEWS = ("velocity", "mixed", "bounded", "correct")
FILES = list(dict.fromkeys(targets.FILES + fast_pool.FILES + [
    "point_lift.py", "prefix_audit.py", "fast_gate.py", "turn_resume.py"]))
LIMIT_MARGIN = .005


def envelope(ref, audits):
    """Calibrate only from actually issued post-slew references, including reset."""
    lower = torch.minimum(torch.zeros(12), ref.amin(0))
    upper = torch.maximum(torch.zeros(12), ref.amax(0))
    for audit in audits:
        if audit["role"] != "train":
            raise ValueError("Training bounds must not include a benchmark or validation")
        lower = torch.minimum(lower, torch.tensor(audit["minimum"]))
        upper = torch.maximum(upper, torch.tensor(audit["maximum"]))
    bounds = torch.stack((lower-LIMIT_MARGIN, upper+LIMIT_MARGIN)).clamp(-1, 1)
    if bounds.shape != (2, 12) or not torch.isfinite(bounds).all() or not (bounds[0]<bounds[1]).all():
        raise ValueError("Invalid command envelope")
    return bounds


def prepare(root, check):
    table, gate = fast_gate.authorized(root)
    check()
    groups, prior = targets.reconstruct(root)
    train = groups.pop("train")
    del groups
    old = read(root/BASE/"result.json")
    if (read(root/(BASE+"-end.json")).get("result") != "recorded_servo_diagnostic"
            or prior != read(root/targets.LEDGER/"verified.json") or old["plan"] != prior
            or old["test"] != "sealed" or old["supervised_updates"] != 4*bc.STEPS
            or old["ppo_updates"] or bc.BATCH != 256 or len(fast_pool.TRAIN) != 4):
        raise ValueError("Incompatible prior, data size or seed")
    baseline = {}
    for seed in bc.SEEDS:
        key = f"{seed}-velocity"
        digest = core.sha(root/BASE/(key+".pt"))
        if digest != old["fit"][key]["sha"]:
            raise ValueError("Modified velocity baseline")
        baseline[key] = digest
    home, limits, rates = (torch.tensor(a) for a in (prior["home"], prior["limits"], prior["train"]["rates"]))
    audits, parts = {}, []
    for name in fast_pool.TRAIN:
        check()
        audit, data = prefix_audit.verify(root, name, home, limits, emit=True)
        if (audit != read(root/prefix_audit.CHECKS/(name+".json"))
                or not torch.equal(torch.tensor(audit["rates"]), rates)
                or audit["seed"] not in table["info"]["pools"] or audit["max_servo_error_rad"]>targets.MAX_ERROR
                or not audit["episodes"] or audit["role"] != "train"):
            raise ValueError("Unverified lift history or calibration")
        audits[name] = audit
        parts.append(data)
    sources = [fast_pool.JOBS[k][0] for k in fast_pool.TRAIN]
    occupations = {gate["seed"], fast_pool.JOBS["speed01"][0], targets.DEV, bc.DEV,
                   *evaluation.SEEDS.values()}
    if (len(set(sources)) != 4 or occupations.intersection(sources) or DEV in occupations
            or DEV in table["info"]["pools"]):
        raise ValueError("Overlapping sources or held-out scene")
    full = train["rows"]
    bounds = envelope(full[:, ARM], audits.values())
    full[:, ARM] = train["velocity"]
    plan = dict(version=VERSION, role="diagnostic_only", test="sealed", dev=DEV, seed=list(bc.SEEDS),
                files={k:core.sha(Path(__file__).with_name(k)) for k in FILES if k.endswith(".py")},
                gate=gate, baseline=baseline, audits=audits, full=prior["train"], bounds=bounds.tolist(),
                period_s=targets.PERIOD, home=home.tolist(), limits=limits.tolist(), rates=rates.tolist(),
                train_jobs=list(fast_pool.TRAIN), applied=list(REVIEWS), fits=list(FITS), batch=bc.BATCH,
                counts=[128,32,32,32,32], steps=bc.STEPS, n_prefix=sum(len(p[0]) for p in parts),
                perturb=dict(probability=.5, max_fraction=.5, only_precontact=True),
                input=list(bc.INPUTS), point_model=core.digest())
    return plan, (full, parts, home, limits, rates, bounds)


def correct_history(rows, change, delta, home, limits, rates, bounds):
    """Perturb a prior command by <= half a tick. Restore the same goal if reachable."""
    prev = rows[:, PREV]
    start = targets.radians(prev, home, limits)
    step = rates*targets.PERIOD
    goal = start + rows[:, ARM]*step
    modified = targets.normalize(start + delta*step, home, limits).clamp(bounds[0], bounds[1])
    recovery = ((goal-targets.radians(modified, home, limits))/step).clamp(-1., 1.)
    rows[change, PREV] = modified[change]
    rows[change, ARM] = recovery[change]


def draw(data, rng, noise, correct):
    full, parts, home, limits, rates, bounds = data
    draws = [full.index_select(0, torch.randint(len(full), (128,), generator=rng))]
    masks = []
    for raw, label, eligible in parts:
        ids = torch.randint(len(raw), (32,), generator=rng)
        rows = raw.index_select(0, ids).float()
        rows[:, PREV] = label[ids, :12]
        rows[:, ARM] = label[ids, 12:]
        draws.append(rows)
        masks.append(eligible[ids])
    batch = torch.cat(draws)
    changed = 0
    if correct:
        choose = torch.cat(masks) & (torch.rand(128, generator=noise)<.5)
        delta = torch.rand((128,12), generator=noise)-.5
        correct_history(batch[128:], choose, delta, home, limits, rates, bounds)
        changed = int(choose.sum())
    return batch, changed


class Bounded(servo.Velocity):
    """Preserve the existing independent base and student safety limiters."""
    def __init__(self, actor, rates, bounds):
        super().__init__(actor, rates)
        self.register_buffer("bounds", bounds.clone())

    def forward(self, obs):
        action = super().forward(obs)
        return torch.cat((action[:, :12].clamp(self.bounds[0], self.bounds[1]), action[:, -2:]), 1)


def fit(actor, data, seed, recipe, check, progress, steps=bc.STEPS):
    if recipe not in FITS:
        raise ValueError("Only the mixed and history-corrected models are fitted")
    net = servo.Rates(actor).train()
    device = next(actor.parameters()).device
    rng = torch.Generator().manual_seed(seed)
    noise = torch.Generator().manual_seed(seed+70500)
    opt = torch.optim.AdamW(net.parameters(), lr=6e-4, weight_decay=1e-5)
    losses = []
    changed = 0
    for i in range(steps):
        if i % 32 == 0:
            check()
        batch, n = draw(data, rng, noise, recipe=="correct")
        changed += n
        x, y = bc.split_batch(batch.to(device))
        pred = net(x)
        if pred.shape != (bc.BATCH,14) or pred.shape != y.shape:
            raise ValueError("Unexpected student actions")
        loss = (pred-y).square().mean()
        opt.param_groups[0]["lr"] = 6e-4*(1.-.9*i/steps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        progress(i+1)
        losses.append(loss.detach())
    opt.zero_grad(set_to_none=True)
    net.eval()
    values = torch.stack(losses)
    if (not torch.isfinite(values).all() or any(not torch.isfinite(p).all() for p in net.parameters())
            or bool(changed) != (recipe=="correct")):
        raise ValueError("Nonfinite or unmatched study")
    return dict(batches=steps, batch=bc.BATCH, perturbed=changed,
                start=float(values[:32].mean()), end=float(values[-32:].mean()), mean=float(values.mean()))


def bind(actor, path, seed, recipe, rates, bounds, plan, fitted):
    if recipe not in REVIEWS or seed not in bc.SEEDS:
        raise ValueError("Unexpected comparison")
    name = "mixed" if recipe == "bounded" else recipe
    key = f"{seed}-{name}"
    if path.stem != key:
        raise ValueError("Unmatched checkpoint")
    if name == "velocity":
        if core.sha(path) != plan["baseline"][key]:
            raise ValueError("Prior checkpoint changed")
        return servo.bind(actor, path, rates)
    if core.sha(path) != fitted[key]["sha"]:
        raise ValueError("Checkpoint changed")
    obj = load(path)
    if (obj["version"]!=VERSION or obj["recipe"]!=name or obj["seed"]!=seed
            or not torch.equal(obj["rates"], rates.cpu()) or not torch.equal(obj["bounds"], bounds.cpu())):
        raise ValueError("Changed seed, command calibration or method")
    actor.load_state_dict(obj["actor"], strict=True)
    if recipe == "mixed":
        return servo.Velocity(actor, rates).eval()
    return Bounded(actor, rates, bounds).eval()


def contacts(path, rows):
    """Report contact before the first event and separately for full clean histories."""
    summary = servo.contacts(path)
    with np.load(path) as z:
        arm = z["armor_impulse_Ns"]
        live = np.arange(len(arm))[:,None] < z["steps"]
        dual = ((arm[:,:,:2,0]+arm[:,:,2:4,0])>2e-5).all(2) & live
        events = ((z["wrist_end_N"]>0) | z["chassis_hit_50hz"].astype(bool)
                  | z["dropped"].astype(bool) | z["tipped"].astype(bool)) & live
        clean = dual & ~np.maximum.accumulate(events, axis=0)
        ok = ~events.any(0)
        safe = np.flatnonzero(ok & dual.any(0)).tolist()
        prefix = np.flatnonzero(clean.any(0)).tolist()
        lift = np.flatnonzero(ok & np.array([r["grasp_lifted"] for r in rows])).tolist()
        for j, row in enumerate(rows):
            if bool(ok[j]) == any(row[k] for k in (*HAZARDS,"dropped")):
                raise ValueError("Event history does not match replay")
    return dict(**summary, before_event=prefix, no_event=safe, lift_no_event=lift)


def compare(before, after):
    result = bc.compare(before, after)
    def gains(key, a, b):
        return [v["case"] for u,v in zip(a,b,strict=True) if v[key] and not u[key]]
    result["new_events"]["dropped"] = gains("dropped", before, after)
    result["lift_gain"] = gains("grasp_lifted", before, after)
    result["lift_loss"] = gains("grasp_lifted", after, before)
    safe = [r["case"] for r in after if r["case"] in result["lift_gain"]
            and not any(r[key] for key in (*HAZARDS,"dropped"))]
    result["safe_lift_gain"] = safe
    result["lift_passed"] = bool(len(safe)>len(result["lift_loss"]) and not (result["hit_lost"]
        or result["clean_lost"] or any(result["new_events"].values())))
    result["passed"] = bool(result["passed"] and not result["new_events"]["dropped"])
    return result


def study(run):
    root = run.root
    dest = root/run.name
    dest.mkdir()
    run.archive(FILES)
    run.status(stage="auditing_prefixes")
    plan, data = prepare(root, run.check)
    save(dest/"protocol.json", plan)
    run.check()
    run.status(stage="student_lift_setup")
    with reserve():
        env, alg = core.build("student", 96, bc.SEEDS[0], train=False)
    rates = env.p.rates[0].clone()
    bounds = data[-1].to(rates.device)
    if (not torch.equal(rates.cpu(), data[4]) or not torch.equal(env.ready.cpu(), data[2])
            or not torch.equal(env.p.limits.cpu(), data[3])):
        raise ValueError("Different arm calibration")
    fitted = {}
    completed = 0
    for i, seed in enumerate(bc.SEEDS):
        if i:
            del actor, alg
            gc.collect()
            torch.cuda.empty_cache()
            alg = new_student(env, seed)
        actor = alg.get_policy()
        initial = deepcopy(actor.state_dict())
        for recipe in FITS:
            key = f"{seed}-{recipe}"
            actor.load_state_dict(initial, strict=True)
            torch.manual_seed(seed)
            run.status(stage="student_lift_bc", current=key, completed=completed)
            def progress(done):
                run.state.update(supervised_updates=completed+done, student_updates=completed+done)
            stats = fit(actor, data, seed, recipe, run.check, progress)
            completed += bc.STEPS
            run.status(supervised_updates=completed, student_updates=completed, completed=completed)
            path = dest/(key+".pt")
            save_weights(path,dict(actor=actor.state_dict(),rates=rates,bounds=bounds,version=VERSION,
                                   seed=seed,recipe=recipe))
            obj = load(path)
            if any(not torch.equal(v.cpu(), obj["actor"][k]) for k,v in actor.state_dict().items()):
                raise ValueError("Unrecoverable weights")
            fitted[key] = dict(**stats,sha=core.sha(path),seed=seed,recipe=recipe)
            save(dest/"fitted.json", fitted)
        del initial
    del data
    gc.collect()
    report = dict(plan=plan,fit=fitted,ground={},contact={},paired={},supervised_updates=completed,
                  student_updates=completed,ppo_updates=0,test="sealed",new_tips={})
    reference = None
    for seed in bc.SEEDS:
        for recipe in REVIEWS:
            key = f"{seed}-{recipe}"
            file = f"{seed}-mixed.pt" if recipe == "bounded" else key+".pt"
            path = (root/BASE if recipe=="velocity" else dest)/file
            model = bind(actor, path, seed, recipe, rates, bounds, plan, fitted)
            run.status(stage="student_lift_review", current=key)
            with patch.object(bc,"DEV",DEV):
                rows = bc.ground(run,model,env,dest,key,reference)
            trace = dest/(key+".npz")
            reference = reference or trace
            report["ground"][key] = bc.summarize(rows)
            report["contact"][key] = contacts(trace, rows)
            if recipe == "velocity":
                baseline = rows
            else:
                delta = compare(baseline, rows)
                report["paired"][key] = delta
                if delta["new_events"]["tipped"]:
                    report["new_tips"][key] = delta["new_events"]["tipped"]
            for field in ("ground","contact","paired"):
                save(dest/(field+".json"), report[field])
            if report["new_tips"]:
                save(dest/"result.json", report)
                return "student_new_tip"
    report["lift_pass"] = {k:all(report["paired"][f"{s}-{k}"]["lift_passed"] for s in bc.SEEDS)
                            for k in REVIEWS[1:]}
    report["task_pass"] = {k:all(report["paired"][f"{s}-{k}"]["passed"] for s in bc.SEEDS)
                            for k in REVIEWS[1:]}
    save(dest/"result.json", report)
    return "recorded_lift_diagnostic"


if __name__=="__main__":
    root,job = sys.argv[1:]
    torch.set_num_threads(2)
    Run(root,job,3000).execute(study)
