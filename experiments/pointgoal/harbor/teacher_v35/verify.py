"""3.5.4. Recompute validated deterministic outputs and match PPO checkpoints on CPU."""
from pathlib import Path
import hashlib
import json
import sys
import torch
from .policy import Head, gesture, ppo
from .check import read, ROOT, digest


def verify(name):
    root = ROOT/name
    setup = read(root/"setup.json")
    stage = setup["stage"]
    net = Head(stage,setup["sigma"],len(setup["scale"]))
    steps = sorted(root.glob("step*.json"))
    signed = []
    prev = None
    for i,file in enumerate(steps, start=1):
        doc = read(file)
        ck = torch.load(file.with_suffix(".pt"),weights_only=True,map_location="cpu")
        net.load_state_dict(ck["weights"])
        sha = ppo.digest(net.state_dict().values())
        assert sha==doc["signature"]==ck["actor_sha"] and sha!=doc["start"] and sha!=prev
        assert i==doc["iteration"]==ck["iteration"]
        assert doc["opt"]["actor_steps"]==i*9==ck["state"]["actor_steps"]
        assert doc["opt"]["replay_error"] <= 1e-4
        prev = sha
        val = root/f"val{i:04d}.json"
        if not val.exists():
            continue
        record = read(val)
        assert record["signature"]==sha
        sample = torch.load(val.with_suffix(".rows.pt"),map_location="cpu",weights_only=True)
        with torch.no_grad():
            estimate = gesture(net(sample["x"]),stage,setup)
        error = float((sample["command"]-estimate).abs().max())
        assert error<=5e-6
        for k,v in sample["scores"].items():
            summary = v.mean() if v.is_floating_point() else v.sum()
            assert abs(float(summary)-record["metrics"][k])<.0001*max(1,abs(float(summary)))
        signed.append(dict(step=i,max_error=error,sha=digest(file.with_suffix(".pt"))))
    print(json.dumps(dict(version="3.5.4",run=name,updates=len(steps),actor_steps=len(steps)*9,
                          checkpoints=signed),indent=1))


if __name__=="__main__":
    torch.set_num_threads(1)
    verify(sys.argv[1])
