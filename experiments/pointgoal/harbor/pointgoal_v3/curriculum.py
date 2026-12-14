"""v3.0.0. Ground-prefix replay from the P1 training split only."""
import numpy as np
import torch

from harbor.pointgoal.core import read
from harbor.teacher22.edge_ppo import Schedule
from tacdex.objects import sample_surface
from .probe import clouds, paired_events


def entry_points(d):
    """Stratify by historical events. Never expose these times to the policy."""
    dual, loaded = paired_events(d)
    pools = [[], [], []]
    for i, length in enumerate(d["steps"]):
        contact = np.flatnonzero(d["early"][:length, i])
        if contact.size:
            pools[0].append((i, int(contact[0])))
        on = np.flatnonzero(loaded[:length, i])
        if not on.size:
            continue
        t = int(on[0]+1)
        if t < length:
            pools[1].append((i, t))
        if not d["dropped"][:length, i].any():
            continue
        lost = ~dual[t:length, i]
        if len(lost) < 5:
            continue
        idx = np.flatnonzero(np.convolve(lost, np.ones(5), "valid") == 5)
        if idx.size and idx[0] >= 25:
            pools[2].append((i, int(t+idx[0]-25)))
    return pools


class PrefixLibrary:
    def __init__(self, path, device):
        spec, outcome = read(path/"spec.json"), read(path/"finished.json")
        assert outcome["status"] == "complete"
        keys = ["size", "start", "yaw", "goal", "rotation", "scoring_points", "target_world"]
        chunks, surfaces = [], []
        pools = [[], [], []]
        n = spec["batch"]
        for b in range(outcome["starts"] // n):
            with np.load(path/f"floor-{b}-0.npz") as data:
                assert (data["task"] == "Air").all()
                case = [torch.as_tensor(data[k], device=device) for k in keys]
                events = {k:data[k] for k in ("armor_impulse_Ns", "height_m", "steps",
                                              "early", "dropped")}
                for j, states in enumerate(entry_points(events)):
                    pools[j].extend((i + b*n, t) for i, t in states)
                chunks.append(case)
                surfaces.append(clouds(case[0], spec["seed"]+100*b+1))
        self.records = [torch.cat(col) for col in zip(*chunks)]
        self.surfaces = torch.cat(surfaces, 1)
        self.pools = [torch.tensor(rows, device=device, dtype=torch.long) for rows in pools]
        if any(len(p) < 4 for p in self.pools):
            raise RuntimeError(f"Insufficient training sources: {list(map(len, self.pools))}")


class PrefixSchedule(Schedule):
    """Charge the entire F prefix to the budget. Use fresh actions at handoff."""
    def __init__(self, env, seed, library):
        self.library = library
        self.source = torch.full_like(env.ids, -1)
        self.start = torch.zeros_like(env.ids)
        self.group = torch.zeros_like(env.ids)
        self.tables = {}
        self.in_reset = False
        self.history = []
        super().__init__(env, seed)

    def create(self, index):
        super().create(index)
        n = self.env.num_envs
        g = torch.Generator(device=self.env.device).manual_seed(self.seed + 310000 + index)
        order = torch.randperm(n, generator=g, device=self.env.device)
        table = self.env.ids.new_zeros((n, 3))
        table[:, 1] = -1
        rates = ((.25, .25, .20), (.20, .20, .15), (.1, .1, .1))
        if index < len(rates):
            offset = 0
            for j, (rate, pool) in enumerate(zip(rates[index], self.library.pools)):
                count = round(n * rate)
                idx = order[offset:offset+count]
                src = torch.randperm(len(pool), generator=g, device=self.env.device)
                take = src[torch.arange(count, device=idx.device) % len(pool)]
                table[idx, 0] = j+1
                table[idx, 1:] = pool[take]
                offset += count
        self.tables[index] = table

    @torch.inference_mode()
    def reset(self, ids):
        self.in_reset = True
        try:
            super().reset(ids)
            for index in self.episode[ids].unique().tolist():
                dest = ids[self.episode[ids] == index]
                group, src, start = self.tables[index][dest].unbind(1)
                self.source[dest], self.start[dest], self.group[dest] = src, start, group
                self.history.append(torch.stack((dest, self.episode[dest], group, src, start), 1))
                sel = src >= 0
                if sel.any():
                    slots = dest[sel]
                    *cases, template, target = [x[src[sel]] for x in self.library.records]
                    saved = self.env.rng.get_state()
                    self.original(slots, cases)
                    self.env.template[slots] = template
                    self.env._set_goal(slots, target, cases[3], cases[4])
                    self.env.rng.set_state(saved)
                    self.task[slots] = 1
        finally:
            self.in_reset = False

    def sensor(self, kind, size, count=128, generator=None):
        fresh = sample_surface(kind, size, count, generator)
        if self.in_reset:
            return fresh
        if len(size) != self.env.num_envs:
            raise ValueError("Unexpected partial observation")
        age = self.env.episode_length_buf
        use = (self.source >= 0) & (age <= self.start)
        stored = self.library.surfaces[age, self.source.clamp_min(0)]
        return torch.where(use[:, None, None], stored, fresh)


class StagedSchedule(Schedule):
    """Install snapshots only after consumption of the previous terminal step."""
    def __init__(self, env, seed, control, folder, stages):
        from harbor.pointgoal.core import load, sha
        from .bank import Bank, Snapshot
        self.state_bank = Bank(env, control)
        self.stages = stages
        self.pending, self.history, self.tables = [], [], {}
        self.group = torch.zeros_like(env.ids)
        self.start = torch.zeros_like(env.ids)
        pools = []
        offsets = [0]
        self.sources = []
        for info in read(folder/"finished.json")["pools"]:
            path = folder/(info["name"]+".pt")
            if sha(path) != info["sha"]:
                raise ValueError("State library mismatch")
            raw = load(path)
            pools.append(Snapshot({k:t.to(env.device) for k, t in raw["data"].items()}))
            offsets.append(offsets[-1]+len(pools[-1]))
            self.sources.append(raw["source"].to(env.device))
        self.snapshot = Snapshot.cat(pools)
        self.offsets = offsets
        self.sources = torch.cat(self.sources)
        super().__init__(env, seed)

    def create(self, index):
        super().create(index)
        n = self.env.num_envs
        g = torch.Generator(device=self.env.device).manual_seed(self.seed + 310000 + index)
        order = torch.randperm(n, generator=g, device=self.env.device)
        table = self.env.ids.new_zeros((n, 2))
        table[:, 1] = -1
        rates = ((.25, .25, .20), (.20, .20, .15), (.1, .1, .1))
        if "loaded" not in self.stages:
            rates = ((.70,), (.55,), (.30,))
        if index < len(rates):
            offset = 0
            for j, rate in enumerate(rates[index]):
                if "loaded" not in self.stages and j != 0:
                    continue
                lo, hi = self.offsets[j:j+2]
                count = round(n * rate)
                idx = order[offset:offset+count]
                src = torch.randperm(hi-lo, generator=g, device=self.env.device)
                take = src[torch.arange(count, device=idx.device) % len(src)]
                table[idx, 0] = j+1
                table[idx, 1] = lo + take
                offset += count
        self.tables[index] = table

    @torch.inference_mode()
    def reset(self, ids):
        super().reset(ids)
        for index in self.episode[ids].unique().tolist():
            dest = ids[self.episode[ids] == index]
            group, src = self.tables[index][dest].unbind(1)
            self.group[dest] = group
            selected = src >= 0
            source = torch.where(selected, self.sources[src.clamp_min(0)], -1)
            self.history.append(torch.stack((dest, self.episode[dest], group, source, src), 1))
            if selected.any():
                self.pending.append((dest[selected], src[selected]))

    @torch.inference_mode()
    def install(self):
        if self.pending:
            dest, src = (torch.cat(x) for x in zip(*self.pending))
            self.task[dest] = 1
            self.state_bank.restore(self.snapshot, dest, src)
            self.pending.clear()
