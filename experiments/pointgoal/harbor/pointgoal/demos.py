"""Point-goal demonstrations v1.0. Sample pre-action inputs and executed labels."""

import math

import torch

from .student import INPUTS


WIDTHS = [math.prod(shape) for shape in INPUTS.values()] + [14]
WIDTH = sum(WIDTHS)
MAX_ROWS = 262144
MAX_FRAMES = 64


def mock_dataset(n=512, seed=42):
    """CPU-only synthetic data for timing BC. Never a fallback for training."""
    rng = torch.Generator().manual_seed(seed)
    return torch.randn(n, WIDTH, generator=rng).clamp_(-1, 1).half()


def _select(tasks, hit, best_error, best_step, stats):
    """Fill each task's shortfall with the closest improving prefixes."""
    keep = []
    for name in sorted(set(tasks)):
        group = [i for i, task in enumerate(tasks) if task == name]
        positive = [i for i in group if hit[i]]
        improving = [i for i in group if not hit[i] and best_step[i] >= 0]
        improving.sort(key=lambda i: best_error[i])
        needed = max(0, math.ceil(len(group) / 4) - len(positive))
        extra = improving[:needed]
        keep.extend(positive + extra)
        counts = stats["tasks"].setdefault(name, dict(attempts=0, successes=0, fallbacks=0))
        counts["attempts"] += len(group)
        counts["successes"] += len(positive)
        counts["fallbacks"] += len(extra)
        stats["successes"] += len(positive)
        stats["fallbacks"] += len(extra)
    return keep


@torch.inference_mode()
def collect(env, actor, attempts, seed, steps=1000):
    """Run deterministic non-resetting worlds. Only sample through first hit or best progress."""
    from .environment import make_cases

    if env.auto_reset or env.role != "teacher" or not 0 < attempts <= MAX_ROWS or steps < 1:
        raise ValueError("Need a non-resetting teacher and a positive collection budget")
    n, device = env.num_envs, env.device
    stats = dict(attempts=attempts, successes=0, valid=0, fallbacks=0, samples=0,
                 tasks={}, simulated=0, steps=0, seed=seed)
    # A single GPU staging buffer. Each stratum stores one time point per world.
    # CPU storage is bounded to 821 MiB of fp16 examples even at maximum budget.
    stride = math.ceil(steps / min(MAX_FRAMES, MAX_ROWS // attempts))
    trace = torch.empty((math.ceil(steps / stride), n, WIDTH), dtype=torch.float16, device=device)
    stats["stride"] = stride
    chunks = []
    actor.eval()
    for batch, offset in enumerate(range(0, attempts, n)):
        count = min(n, attempts - offset)
        cases, tasks = make_cases(n, seed + batch, kind="box", split="train", device=device)
        env.reset(env.ids, cases)
        obs = env.get_observations()
        start = env.p.pos[:, env.p.box].clone()
        direction = torch.nn.functional.normalize(env.goal - start, dim=1)
        initial, _ = env._error(env.ids)
        best = torch.full_like(initial, float("inf"))
        best_step = torch.full((n,), -1, device=device, dtype=torch.long)
        active = env.ids < count
        hit = torch.zeros_like(active)
        stats["simulated"] += n
        for step in range(steps):
            action = actor(obs)
            record = step % stride == 0
            if record:
                frame = trace[step // stride]
                frame[:, :-14].copy_(torch.cat([obs[k].flatten(1) for k in INPUTS], dim=1))
            obs, _, done, extra = env.step(action)
            metrics = extra["metrics"]
            if record:
                frame[:, -14:].copy_(metrics["applied_action"])
            error = metrics["error_m"]
            along = ((env.p.pos[:, env.p.box] - start) * direction).sum(1)
            progress = (initial - error >= 0.02) & (along >= 0.02) & ~env.tipped
            reached = active & metrics["success"]
            better = reached | (active & progress & (error < best))
            best = torch.where(better, error, best)
            best_step = torch.where(better, step, best_step)
            hit |= reached
            active &= ~(done | reached)
            if step % 50 == 49 and not active.any():
                break
        stats["steps"] += (step + 1) * n
        if env.p.history_t.any() or not torch.isfinite(env.p.q).all():
            raise RuntimeError("Invalid teacher rollout or physics buffer overflow")
        keep = _select(tasks[:count], hit.tolist(), best.tolist(), best_step.tolist(), stats)
        if keep:
            ids = torch.tensor(keep, device=device)
            times = torch.arange(trace.shape[0], device=device)[:, None]
            t, j = (times * stride <= best_step[ids]).nonzero(as_tuple=True)
            rows = trace[t, ids[j]]
            if not torch.isfinite(rows).all():
                raise RuntimeError("Nonfinite demonstration")
            chunks.append(rows.cpu())
    stats["valid"] = stats["successes"] + stats["fallbacks"]
    stats["samples"] = sum(len(c) for c in chunks)
    return (torch.cat(chunks) if chunks else None), stats


def imitate(alg, dataset, batches, seed):
    """Behavior cloning of normalized 14-D actions. Leave PPO optimizer state untouched."""
    if dataset is None or dataset.ndim != 2 or dataset.size(1) != WIDTH or not len(dataset) or batches < 1:
        raise ValueError("Need a nonempty demonstration dataset and a positive BC budget")
    actor = alg.get_policy()
    device = next(actor.parameters()).device
    actor.train()
    rng = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=6e-4, weight_decay=1e-5)
    losses = []
    for i in range(batches):
        ids = torch.randint(len(dataset), (256,), generator=rng)
        data = dataset.index_select(0, ids).to(device=device, dtype=torch.float32)
        *features, target = data.split(WIDTHS, dim=1)
        obs = {key: v.reshape(-1, *shape) for (key, shape), v in zip(INPUTS.items(), features)}
        pred = actor(obs)
        loss = (pred - target).square().mean()
        optimizer.param_groups[0]["lr"] = 6e-4 * (1.0 - 0.9 * i / batches)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.)
        optimizer.step()
        losses.append(loss.detach())
    optimizer.zero_grad(set_to_none=True)
    values = torch.stack(losses)
    if not torch.isfinite(values).all() or any(not torch.isfinite(p).all() for p in actor.parameters()):
        raise RuntimeError("Nonfinite BC loss or parameters")
    return dict(batches=batches, batch_size=256, samples=len(dataset), loss=values[-1].item(),
                mean_loss=values.mean().item(), first_loss=values[0].item())
