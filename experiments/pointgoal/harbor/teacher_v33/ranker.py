"""3.3.2. Train a small multilabel head only after a successful independent action gate."""
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from harbor.pointgoal.core import sha
from .evidence import save
from .hold_data import training_tensors, VERSION, FEATURE_NAMES
from .learn import save as save_weights, load
from .night import Run

SEEDS = (3312303, 3312404)
FOLDS = 5
STEPS = 192
MODEL_FILES = ("first.pt", "second.pt")
ARCHIVE = ["hold.py", "hold_data.py", "ranker.py", "motion_gate.py", "panel.py",
           "night.py", "learn.py", "policy.py", "evidence.py", "stress.py", "stress_audit.py",
           "pool.py", "PLAN.md", "approach.py"]


class Ranker(nn.Module):
    """Five verified-gain scores, five damage scores and a preserve-F score."""
    def __init__(self, n=len(FEATURE_NAMES)):
        super().__init__()
        self.register_buffer("center", torch.zeros(n))
        self.register_buffer("spread", torch.ones(n))
        self.register_buffer("allowed", torch.zeros(5, dtype=torch.bool))
        self.register_buffer("cut", torch.tensor(1.1))
        self.body = nn.Sequential(nn.Linear(n, 48), nn.SiLU(), nn.Dropout(.10),
                                  nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 11))

    def forward(self, x):
        return self.body(((x-self.center)/self.spread).clamp(-4, 4))

    def rank(self, x):
        return utility(self(x), self.allowed)

    def select(self, x):
        value, best = self.rank(x).max(-1)
        return torch.where(value >= self.cut, best+1, 0)


def utility(logits, allowed):
    # These are weighted classification scores. They are not calibrated probabilities.
    p = logits.sigmoid()
    score = p[:, :5]*(1.-p[:, 10:11]) - .8*p[:, 5:10]
    return score.masked_fill(~allowed, -2.)


def fit_fold(x, y, allowed, seed, check):
    torch.manual_seed(seed)
    net = Ranker(x.shape[1]).to(x.device)
    net.center.copy_(x.mean(0))
    net.spread.copy_(x.std(0, unbiased=False).clamp_min(1e-4))
    net.allowed.copy_(allowed)
    # Preserve all positives for a scene. Competing successful modes are not negatives.
    cnt = y.sum(0).clamp_min(1.)
    pos = ((len(y)-cnt)/cnt).clamp(1., 15.).sqrt()
    output_weight = y.new_tensor([1.]*5 + [.8]*5 + [2.])
    output_weight[:5] *= allowed.float()
    output_weight[5:10] *= allowed.float()
    opt = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.01)
    trace = []
    for step in range(STEPS):
        if step % 16 == 0:
            check()
        logits = net(x)
        bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos, reduction="none")
        loss = (bce*output_weight).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step in (0, STEPS-1):
            trace.append(float(loss.detach()))
    return net.eval(), trace


def quality(scores, targets, threshold):
    best, action = scores.max(1)
    use = best >= threshold
    labels = targets[:, :5].bool()
    good = labels.gather(1, action[:, None]).squeeze(1)
    adverse = targets[:, 5:10].gather(1, action[:, None]).squeeze(1).bool()
    has = labels.any(1)
    top2 = scores.topk(2, 1).indices
    second = (labels & (scores > -2.)).gather(1, top2).any(1)
    return dict(threshold=float(threshold), chosen=int(use.sum()), good=int((good & use).sum()),
                harm=int((adverse & use).sum()), anchors=int((use & targets[:, 10].bool()).sum()),
                n_positive=int(has.sum()), top1=int(good.sum()), top2=int(second.sum()),
                best_fixed=int(labels.sum(0).max()))


def calibrate(scores, targets):
    """Choose a cutoff exclusively on out-of-fold predictions of training scenes."""
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite validation logits")
    choices = [quality(scores, targets, i/100.) for i in range(5, 100, 5)]
    acceptable = [r for r in choices if r["harm"] == 0 and r["good"] > 0 and
                  2*r["good"] >= r["chosen"] and r["anchors"] <= 1]
    if not acceptable:
        # Insufficient evidence for direct use. The ranking remains diagnostic.
        return 1.1, choices
    winner = max(acceptable, key=lambda r: (r["good"], -r["anchors"], -r["chosen"], r["threshold"]))
    return winner["threshold"], choices


def fit_one(x, y, info, seed, check, fitter=fit_fold):
    allowed = torch.tensor(info["allowed"], device=x.device, dtype=torch.bool)
    if not allowed.any() or not (torch.isfinite(x).all() and torch.isfinite(y).all()):
        raise ValueError("Invalid training data or all actions blocked")
    # Both initializations use the same scene partition. Each source occurs once.
    fold = torch.randperm(len(x), generator=torch.Generator().manual_seed(3230711)).to(x.device) % FOLDS
    oof = x.new_full((len(x), 5), float("nan"))
    splits = []
    for j in range(FOLDS):
        select = fold == j
        keep = ~select
        net, loss = fitter(x[keep], y[keep], allowed, seed+100*(j+1), check)
        with torch.no_grad():
            oof[select] = net.rank(x[select])
        splits.append(dict(fold=j, train=int(keep.sum()), evaluated=int(select.sum()), loss=loss))
    cut, curve = calibrate(oof.cpu(), y.cpu())
    net, loss = fitter(x, y, allowed, seed, check)
    net.cut.fill_(cut)
    with torch.no_grad():
        train = net.rank(x)
        if not torch.isfinite(train).all():
            raise ValueError("Nonfinite training predictions")
    details = dict(seed=seed, folds=splits, train=quality(train.cpu(), y.cpu(), cut), curve=curve,
                   out_of_fold=quality(oof.cpu(), y.cpu(), cut), loss=loss,
                   fit_updates=STEPS, calibration_updates=FOLDS*STEPS,
                   supervised_updates=(FOLDS+1)*STEPS, ppo_updates=0)
    return net.cpu(), details, dict(scores=oof.cpu(), fold=fold.cpu(), targets=y.cpu())


def restore(path, device, version=VERSION):
    from .turn import NAMES
    if version not in (VERSION, "3.3.2-R2"):
        raise ValueError("Unknown observation contract")
    names, file = (FEATURE_NAMES, "hold_data.py") if version == VERSION else (NAMES, "turn.py")
    obj = load(Path(path))
    if (obj["version"] != version or tuple(obj["features"]) != names or
            obj["hold_sha"] != sha(Path(__file__).with_name("hold.py")) or
            obj["feature_sha"] != sha(Path(__file__).with_name(file))):
        raise ValueError("Incompatible controller or feature definition")
    recipe = obj.get("recipe", "dense")
    if recipe == "approach":
        from .approach import Approach, ONLY_PIVOT
        if (version != "3.3.2-R2" or obj["recipe_sha"] != sha(Path(__file__).with_name("approach.py"))
                or obj["model"]["allowed"].tolist() != ONLY_PIVOT):
            raise ValueError("Changed approach model or unverified options")
        net = Approach()
    elif recipe == "dense":
        net = Ranker(len(names))
    else:
        raise ValueError("Unknown model type")
    net.load_state_dict(obj["model"], strict=True)
    if not net.allowed.any() or not 0 <= float(net.cut) <= 1.101:
        raise ValueError("Invalid model mask or decision threshold")
    return net.eval().to(device), int(obj["seed"])


def train(run, gate, turns=None, recipe="dense"):
    run.status(stage="checking_action_evidence", gate=gate)
    if turns:
        from .turn_data import aligned
        x, y, info = aligned(run.root, gate, turns)
        version, file = "3.3.2-R2", "turn.py"
    else:
        x, y, info = training_tensors(run.root, gate)
        version, file = VERSION, "hold_data.py"
    fitter = fit_fold
    source = "ranker.py"
    if recipe == "approach" and turns:
        from . import approach
        fitter = approach.fit_fold
        source = "approach.py"
        info.update(revision=approach.REVISION, region_only=approach.coverage(x, y))
    elif recipe != "dense":
        raise ValueError("Invalid model recipe or missing turn data")
    info["recipe"] = recipe
    dest = run.root/run.name
    dest.mkdir()
    run.archive(ARCHIVE + (["turn.py", "turn_capture.py", "turn_data.py", "capacity.py"] if turns else []))
    save(dest/"training_sources.json", info)
    x, y = x.cuda(), y.cuda()
    run.status(stage="supervised", controller_version=version, gpu=torch.cuda.get_device_name(),
               positive_sources=info["positive"], training_rows=len(x))
    total = 0
    results = {}
    for seed, name in zip(SEEDS, MODEL_FILES, strict=True):
        run.check()
        net, details, proof = fit_one(x, y, info, seed, run.check, fitter)
        save_weights(dest/name, dict(version=version, model=net.state_dict(), seed=seed,
                     recipe=recipe, recipe_sha=sha(Path(__file__).with_name(source)),
                     hold_sha=sha(Path(__file__).with_name("hold.py")), features=info["features"],
                     feature_sha=sha(Path(__file__).with_name(file)),
                     labels_sha=info["labels_sha"], trained_on=info["pools"]))
        save_weights(dest/(name+".folds"), proof)
        recovered, restored_seed = restore(dest/name, "cpu", version)
        with torch.no_grad():
            torch.testing.assert_close(net(x.cpu()), recovered(x.cpu()), rtol=0., atol=0.)
        if restored_seed != seed:
            raise ValueError("Wrong training seed")
        details["sha"] = sha(dest/name)
        results[name] = details
        total += details["supervised_updates"]
        run.status(supervised_updates=total, latest_fit=name, output=details["out_of_fold"])
    save(dest/"fit.json", dict(version=version, info=info, results=results, models=list(MODEL_FILES),
                               supervised_updates=total, ppo_updates=0, gate=gate, test="sealed"))
    return "supervised_ready_for_policy_check"


if __name__ == "__main__":
    root, name, gate, *turns = sys.argv[1:]
    recipe = "approach" if turns and turns[0] == "--approach" else "dense"
    Run(root, name, 900).execute(train, gate, turns[1:] if recipe == "approach" else turns, recipe)
