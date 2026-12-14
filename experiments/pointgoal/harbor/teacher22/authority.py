"""Local v2.2.2 nominal base authority comparison. Reuse the v2.2.1 case and seed design."""
import copy
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from harbor.pointgoal import evaluation
from harbor.pointgoal.core import PARENT, HORIZON, load, save, sha, tick, update, write_json
from .authority_model import prepare, MeasureDrive, BOUND, DRIVE_BRANCHES
from .compare import changes, SEEDS, N, UPDATES, CASES, DEV
from .pilot import summarize
from .limiter import describe
from .planner_update import configure, LR_RATIO

MODES = ("A", "B", "C")


def main(root, resume=False):
    root.mkdir(parents=True, exist_ok=resume)
    start = time.perf_counter()
    src = Path(__file__).parent
    spec = dict(version="2.2.2", seeds=SEEDS, modes=MODES, n=N, updates=UPDATES,
                horizon=HORIZON, cases=CASES, dev=DEV, template="C", parent=sha(PARENT),
                device=torch.cuda.get_device_name(), planner_ratio=LR_RATIO, bound=BOUND,
                sources={name:sha(src / name) for name in ("authority.py","authority_model.py",
                         "model.py","signals.py","planner_update.py","compare.py","limiter.py","pilot.py")})
    if resume:
        if json.loads((root/"spec.json").read_text()) != json.loads(json.dumps(spec)):
            raise ValueError("Resume configuration mismatch")
    else:
        write_json(root/"spec.json", spec)
    evaluation.SEEDS["dev"] = DEV
    bench, initial_alg, _ = prepare(CASES, DEV, False)
    parent = initial_alg.get_policy().eval()
    initial = parent.planner.state_dict()
    if not resume:
        save(root/"parent.pt", parent.state_dict())
    summaries = json.loads((root/"summary.json").read_text()) if resume and (root/"summary.json").exists() else {}
    offset = max((s["elapsed_s"] for s in summaries.values()), default=0.)
    with torch.inference_mode():
        obs = bench.get_observations()
        a = parent(obs)
        parent.mode = "B"
        torch.testing.assert_close(parent(obs), a, atol=0, rtol=0)
        parent.mode = "C"
        direct = parent(obs)
        torch.testing.assert_close(direct[:, :12], a[:, :12], atol=0, rtol=0)
        parent.mode = "A"
        print("Initial C vs A action difference", float((direct-a).abs().max()), flush=True)

    def evaluate(name, mode, weights):
        if name in summaries:
            return
        print("Evaluating", name, flush=True)
        t = tick()
        actor = copy.deepcopy(parent).eval()
        actor.load_state_dict(weights, strict=True)
        actor.mode = mode
        monitor = MeasureDrive(bench, actor)
        replay = root / (name+".npz")
        rows = evaluation.evaluate(monitor, actor, "dev", replay)
        write_json(root / (name+".json"), rows)
        result = {k: summarize([r for r in rows if k=="all" or r["task"]==k])
                  for k in ("all","Lift","Air","Ground")}
        trace = torch.stack(monitor.trace).cpu().numpy()
        with np.load(replay) as data, np.load(root/"T0.npz") as ref:
            for k in ("initial_qpos","target_world","scoring_points","scoring_goal",
                      "goal","size","rotation","start","yaw","task","shown_target_world"):
                np.testing.assert_array_equal(data[k], ref[k])
            trace = trace[:len(data["error_m"])]
            valid = np.arange(len(trace))[:,None] < data["steps"][None]
        diff, relative, carry = trace[:,:,:2], trace[:,:,2:4], trace[:,:,4].astype(bool)
        if not np.isfinite(trace[valid]).all() or np.abs(trace[:,:,5:][valid]).max() > 1e-6:
            raise RuntimeError("Live wheel command audit mismatch")
        np.savez_compressed(root/(name+"-effect.npz"), diff=diff, route=relative, carry=carry, valid=valid)
        for prefix, delta in (("wheel",diff),("route",relative)):
            result[prefix] = describe(delta, valid)
            result[prefix+"_carry"] = describe(delta, valid & carry)
        if (mode=="A" or name=="C0") and result["wheel"]["changed_frames"]:
            raise RuntimeError("Unexpected baseline wheel difference")
        if mode=="A" and result["route"]["changed_frames"]:
            raise RuntimeError("Feedback reference drift")
        if mode=="B":
            np.testing.assert_allclose(diff[valid], relative[valid], atol=1e-6, rtol=0)
        result.update(eval_s=tick()-t, elapsed_s=offset+tick()-start)
        summaries[name]=result
        write_json(root/"summary.json",summaries)
        print("Completed", name, result["all"], result["Air"], "wheels",
              result["wheel"]["changed_frames"],result["wheel_carry"]["changed_frames"],flush=True)

    evaluate("T0","A",parent.state_dict())
    evaluate("C0","C",parent.state_dict())
    for seed in SEEDS:
        first = None
        for mode in (MODES if seed == SEEDS[0] else MODES[::-1]):
            name = f"{seed}-{mode}"
            if name in summaries:
                continue
            checkpoint = root/(name+".pt")
            if resume and checkpoint.exists():
                evaluate(name,mode,load(checkpoint))
                continue
            env, alg, cfg = prepare(N,seed,True)
            actor = alg.get_policy()
            actor.mode = mode
            stats = configure(alg,"full")
            alg.train_mode()
            for k,v in actor.state_dict().items():
                torch.testing.assert_close(v,parent.state_dict()[k],atol=0,rtol=0)
            obs = env.get_observations()
            init = torch.cat((env.p.q,env.size,env.target_world.flatten(1),
                              obs["cloud"].flatten(1),env.score_world.flatten(1)),1)
            if first is None:
                first = init.clone()
            torch.testing.assert_close(first,init,atol=0,rtol=0)
            np.save(root/(name+"-start.npy"),init.cpu().numpy())
            write_json(root/(name+"-config.json"),dict(ppo=cfg,planner=stats,authority=mode))
            print("Training",name,flush=True)
            elapsed = 0.
            with (root/(name+".jsonl")).open("x",encoding="utf8") as log:
                for step in range(1,UPDATES+1):
                    row = update(env,alg)
                    elapsed += row["seconds"]
                    row.update(step=step,time_s=elapsed,planner=dict(stats))
                    print(json.dumps(row,allow_nan=False),file=log,flush=True)
                    if step==1 or step%12==0:
                        print(name,step,round(elapsed,2),stats,flush=True)
            delta = changes(actor,initial)
            for k,v in actor.reference.state_dict().items():
                torch.testing.assert_close(v,initial[k],rtol=0,atol=0)
            changed = {branch:sum(v["changed"] for k,v in delta.items() if k.startswith(branch+"."))
                       for branch in DRIVE_BRANCHES}
            if mode=="A" and any(changed.values()):
                raise RuntimeError("Unexpected change to masked branch")
            if stats["steps"]!=UPDATES*9:
                raise RuntimeError("Optimizer count mismatch")
            write_json(root/(name+"-changes.json"),delta)
            print("Planner changes",name,changed,flush=True)
            save(checkpoint,actor.state_dict())
            evaluate(name,mode,load(checkpoint))
            del alg,env,actor
            gc.collect()
    print("Finished",tick()-start,flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),"--resume" in sys.argv[2:])
