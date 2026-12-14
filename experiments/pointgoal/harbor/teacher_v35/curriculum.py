"""v3.5.5. Time-boxed local curriculum and checkpoint choice on tuning scenes."""
from .check import ROOT, read, digest

VERSION = "3.5.5"
# Minutes after the original start. The fourth boundary freezes the candidate.
BOUNDARIES = (86, 189, 302, 402)
PERIOD = (4, 5, 4, 3)
HORIZON = (214, 268, 420, 850)


def score(stage, m, branch=0):
    # Counts on the same fixed 512 docked starts. Never use training reward.
    risk = m["drop"] + 1.5*(m["wrist"] + m["chassis"] + m["tip"]) + .3*m["regrasp"]
    held = m["held"]
    skin = (20*m["skin80"] + 6*m.get("paired_tail",0)
            + 1.8*m.get("held_and_pad",0) + 120*m["pooled_skin"])
    if stage<3:
        # Alternate a contact-focused parent, a stable parent and a load parent.
        mode = branch % 3
        if mode==1 and held>=128:
            skin *= 5
        return .7*held + (.12 if mode==2 else .95)*m["static"] + skin - .72*risk
    travel = 550*m["progress"] + 2*m["near"] + .5*held
    if stage==3:
        return travel + 5*m["tail"] + (2 if branch%2 else 1)*skin - risk
    return 35*m["tail"] + travel + skin + .25*m["static"] - risk


def options(stage, branch=0, root=ROOT):
    choices = []
    pool = root/"dock-451102.pt"
    pool_sha = digest(pool) if pool.exists() else None
    for file in sorted(root.glob("*/verify.json")):
        folder = file.parent
        cfg = read(folder/"setup.json")
        if cfg["stage"]!=stage or not (folder/"finished.json").exists():
            continue
        for source,sha in cfg.get("sources",{}).items():
            if source.endswith("dock-451102.pt") and pool_sha!=sha:
                raise ValueError("different validation pool")
        for check in read(file)["checkpoints"]:
            k = check["step"]
            doc = read(folder/f"val{k:04d}.json")
            if doc["seed"]!=452000 or doc["stage"]!=stage or not doc["validation"]:
                raise ValueError("validation provenance")
            m = doc["metrics"]
            if m["n"]!=512:
                continue
            path = f"{folder.name}/step{k:04d}.pt"
            if digest(root/path)!=check["sha"]:
                raise ValueError("weights changed since verification")
            rank = score(stage,m,branch)
            choices.append((rank,cfg.get("parents",[])+[path],m))
    return sorted(choices,key=lambda r:r[0],reverse=True)


def choose(stage, branch=0, root=ROOT):
    options_ = options(stage,branch,root)
    if not options_:
        raise RuntimeError(f"stage {stage} has no verified candidate")
    if branch%3==1:
        # Preserve the best held bilateral candidate, even if static scores fall.
        return max(options_,key=lambda r:skin_rank(r[2]))[1]
    if branch%3==2:
        return max(options_,key=lambda r:motion_rank(stage,r[2]))[1]
    return options_[0][1]


def skin_rank(m):
    return m["skin80"],m.get("paired_tail",0),m.get("held_and_pad",0),m["pooled_skin"]


def motion_rank(stage,m):
    primary = m["static"] if stage<3 else m["progress"] if stage==3 else m["tail"]
    return primary,m["held"],-m["drop"]


def proposal(stage, index, until, root=ROOT):
    letter = "abcd"[stage-1]
    name = f"{letter}{index:02d}"
    j = index-1 if stage>1 else index-4
    parents = choose(stage-1,j%3,root) if stage>1 else []
    cfg = dict(version=VERSION,stage=stage,n=512,banks=[451100,451101],parents=parents,
               horizon=HORIZON[stage-1],seed=452000+stage*1000+index,until=until,
               period=PERIOD[stage-1],steps=(36,40,32,18)[stage-1],
               lr=(.00056,.00064,.00068,.00068)[stage-1],sigma=.5,rest_fraction=.12)
    if stage==1:
        start = [-.022,-.022,-.027,-.22] if j%2==0 else [-.015,-.055,-.031,-.4]
        end = [-.011,.006,-.015,-.23] if j%2==0 else [-.018,-.006,-.019,-.32]
        cfg.update(style="transition" if j%2==0 else "pad_motion",offset=start+end,
                   scale=[.029,.045,.014,.27,.035,.036,.015,.30])
    elif stage==2:
        cfg.update(style=("transition","pad_motion","steady")[j%3],
                   offset=([.001,0,.003],[.007,-.025,-.002],[-.002,.005,.001])[j%3],
                   scale=[.017,.043,.009])
    elif stage==3:
        cfg.update(style="carry" if j%2==0 else "pad_motion",
                   offset=([.78,.79,.002],[.54,.65,.006],[.91,.87,-.002])[j%3],
                   scale=[.35,.33,.028])
    else:
        cfg.update(style="settle" if j%2==0 else "carry",
                   offset=([.09,.52,0,0],[.055,.32,.002,.15],[.126,.65,-.002,.22])[j%3],
                   scale=[.054,.34,.009,.45])
    # Revisit the current best from this stage after comparing initial branches.
    if j>=3 and j%2==1 and options(stage,0,root):
        best = choose(stage,0,root)
        parent = read(root/best[-1].split("/")[0]/"setup.json")
        cfg.update(parents=best[:-1],init=best[-1],scale=parent["scale"],offset=parent["offset"],
                   sigma=.25,lr=.00032,style=parent["style"])
    return name,cfg
