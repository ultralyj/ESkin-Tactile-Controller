"""PointGoal v2.2 planner ablation. Configure once on a fresh PPO instance."""

import math

from torch import nn


LR_RATIO = 0.1
BRANCHES = ("center", "span", "approach", "drive", "pivot")


def configure(alg, mode):
    """Keep PPO's scheduler and Adam state. Return live, JSON-safe step counters.

    The planner can be trainable while the downstream controller masks some
    of its outputs. Check weight changes by branch separately from these counts.
    """
    if mode not in ("frozen", "heads", "full"):
        raise ValueError(f"Unknown planner mode {mode!r}")
    optimizer = alg.optimizer
    if len(optimizer.param_groups) != 1 or hasattr(optimizer, "_planner22_stats"):
        raise ValueError("Configure once immediately after build()")
    base = optimizer.param_groups[0]
    planner = alg.get_policy().planner
    params = list(planner.parameters())
    if not set(params).issubset(base["params"]):
        raise ValueError("Expected all WristPlanner parameters in PPO's original group")
    heads = [getattr(planner, name)[-1] for name in BRANCHES]
    heads.extend((planner.center_skip, planner.rotation))
    if not all(isinstance(layer, nn.Linear) for layer in heads):
        raise ValueError("Unexpected WristPlanner head architecture")
    planner.requires_grad_(mode == "full")
    if mode == "heads":
        for layer in heads:
            layer.requires_grad_(True)
        planner.open_span.requires_grad_(True)
    selected = [p for p in params if p.requires_grad]
    stats = dict(mode=mode, trainable=sum(p.numel() for p in selected), steps=0,
                 base_lr=float(base["lr"]), planner_lr=0.0, max_ratio_error=0.0)

    if selected:
        selected_set = set(selected)
        base["params"] = [p for p in base["params"] if p not in selected_set]
        stats["planner_lr"] = LR_RATIO * stats["base_lr"]
        optimizer.add_param_group(dict(base, params=selected, lr=stats["planner_lr"]))

        def set_rate(opt, args, kwargs):
            # PPO overwrites every group's rate after each adaptive KL check.
            main, slow = opt.param_groups
            slow["lr"] = LR_RATIO * main["lr"]

        optimizer.register_step_pre_hook(set_rate)

    def audit(opt, args, kwargs):
        main_lr = float(opt.param_groups[0]["lr"])
        if mode != "frozen":
            slow_lr = float(opt.param_groups[1]["lr"])
            error = abs(slow_lr / main_lr - LR_RATIO)
            if not math.isfinite(error) or error > 1e-12:
                raise RuntimeError(f"Planner learning rate mismatch {slow_lr} / {main_lr}")
            stats["planner_lr"] = slow_lr
            stats["max_ratio_error"] = max(stats["max_ratio_error"], error)
        stats["base_lr"] = main_lr
        stats["steps"] += 1

    optimizer.register_step_post_hook(audit)
    optimizer._planner22_stats = stats
    return stats
