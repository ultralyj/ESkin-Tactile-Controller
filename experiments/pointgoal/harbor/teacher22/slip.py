"""PointGoal v2.2.4. Bounded bilateral grip feedback for a frozen teacher."""
import torch
from torch.nn.functional import normalize

# Mean normal force target per arm (N), maximum roll compensation (rad).
PROFILES = {"F": (0., 0.), "repeat": (0., 0.), "light": (30., 0.),
            "medium": (45., 0.), "firm": (70., 0.), "roll": (0., .55),
            "both": (40., .55)}

# The original Cartesian policy multiplies this height offset by the
# lowering phase (0 before docking, linearly ramped before closure).
LOWER_M = {"z04": .04, "z08": .08, "z12": .12, "z16": .16, "z20": .20,
           "z01": .01, "z02": .02, "g1": .02, "g2": .04, "g3": .06,
           "g4": .04, "g5": .06}
# Reduced forward reach during lowering and extra inward shift per side
# while closing. CartesianModel halves the full closure parameter.
RETRACT_M = {"g1": .015, "g2": .030, "g3": .045, "g4": .015, "g5": .030}
CLOSE_M = {"g1": .010, "g2": .015, "g3": .020, "g4": .025, "g5": .030}
PROFILES.update({name: (0., 0.) for name in LOWER_M})
# Joint reference rate (rad/s) and minimum travel remaining (m).
# Use the same grip as F. A zero rate tests holding the transport posture.
CARRY_RATES = {"slow": (.16, 0.), "limit": (.40, 0.), "hold": (0., .10),
               "transit": (.08, .14), "gentle": (.16, .065)}
PROFILES.update({name: (0., 0.) for name in CARRY_RATES})


def rate_step(action, obs, home, limits, rates, engaged):
    """Slow arm target changes under bilateral contact after the lift ramp.

    Anchor each step to the last issued setpoint. Don't alter the drive,
    joint servo or physics. The minimum distance releases near the goal.
    """
    rate, release = rates.unbind(1)
    ctx = obs["context"]
    use = engaged & ctx[:, 4].bool() & (ctx[:, 28] >= release) & (rate >= 0)
    previous = obs["proprio"][:, -14:-2]
    low, high = limits.unbind(1)
    def radians(u):
        return u*torch.where(u >= 0, high-home, home-low)
    last = radians(previous)
    bound = .02*rate.clamp_min(0)[:, None]
    goal = radians(action[:, :12])
    offset = last+(goal-last).clamp(-bound, bound)
    limited = offset/torch.where(offset >= 0, high-home, home-low)
    limited = torch.where((rate == 0)[:, None], previous, limited)
    return torch.cat((torch.where(use[:, None], limited, action[:, :12]), action[:, 12:]), 1)


def lower_reference(armor_profile, offsets_m):
    adjusted = armor_profile.clone()
    adjusted[:, 2] -= offsets_m
    return adjusted


def configure_grasp(feedback, modes, cases):
    """One profile per independent world. Existing stage ramps and feedback are retained."""
    def per_world(values):
        return feedback.profile.new_tensor([values.get(m, 0.) for m in modes]).repeat_interleave(cases)
    feedback.armor_profile = lower_reference(feedback.armor_profile, per_world(LOWER_M))
    feedback.armor_profile[:, 1] -= per_world(RETRACT_M)
    feedback.profile = feedback.profile.clone()
    feedback.profile[:, 2] += 2*per_world(CLOSE_M)


def grip_step(action, obs, home, limits, state, profile, normal_n, roll_sign):
    """Return the corrected action, next [latched, preload_m, roll_rad] and activation.

    The latch starts only at the scored lift. A brief negative vertical load need
    not release the arms; contact loss, landing and resets clear the latch.
    No chassis or wrist-end command is changed.
    """
    kin = obs["kinematics"]
    phys = obs["physical"]
    height = phys[:, 4] - (phys[:, 5:8].abs()*phys[:, :3]/2).sum(1)
    active = (obs["supported"][:, 0].bool() | (state[:, 0] > 0)) & (
        (normal_n.amin(1) > .001) & (height > .025))
    force, roll_max = profile.unbind(1)
    # Symmetric closure, rate-limited in Cartesian space. Do not relax under
    # unilateral unloading. The state is reset by zero first-frame loads.
    error = force - normal_n.mean(1)
    error = torch.where(normal_n.amin(1) < .6*force, error.clamp_min(0), error)
    preload = (state[:, 1]+(.000045*error).clamp(-.0012, .0012)).clamp(-.026, .026)
    preload = torch.where(active & (force > 0), preload, 0.)
    slip = (-obs["teacher"][:, 19:21].mean(1)-.004).clamp(0, .08)
    roll = torch.minimum(state[:, 2]+.02*slip/.075, roll_max)
    roll = torch.where(active, roll, 0.)
    tips = kin[:, :6].reshape(-1, 2, 3)
    toward = normalize(tips[:, 1]-tips[:, 0], dim=1)*preload[:, None]
    move = torch.stack((toward, -toward), 1)
    inverse = kin[:, 42:60].reshape(-1, 2, 3, 3)
    dq = (inverse @ move[..., None]).squeeze(-1).clamp(-.09, .09)
    delta = torch.cat((dq, (roll[:, None]*roll_sign)[:, :, None],
                       torch.zeros_like(dq[:, :, :2])), 2).flatten(1)
    low, high = limits.unbind(1)
    arms = action[:, :12]
    nominal = home + arms*torch.where(arms >= 0, high-home, home-low)
    offset = nominal + delta - home
    cmd = (offset/torch.where(offset >= 0, high-home, home-low)).clamp(-1, 1)
    out = torch.cat((torch.where(delta != 0, cmd, arms), action[:, 12:]), 1)
    return out, torch.stack((active.float(), preload, roll), 1), active
