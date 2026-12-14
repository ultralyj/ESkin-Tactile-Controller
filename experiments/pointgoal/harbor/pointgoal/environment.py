"""PointGoal v2.1. One ground start and one target cloud per episode."""

import math

import torch

from tacdex.cloud import box_rotation
from tacdex.env import BoxEnv
from tacdex.model import DIMENSIONS, action_targets
from tacdex.objects import dimensions, support_height


TASKS = ("Lift", "Air", "Ground")
SPLITS = {"train": 0, "dev": 1, "test": 2, "size": 3, "swap": 4}


def _sample_cases(task, kind, rng, split):
    n, device = len(task), task.device
    u = torch.rand((n, 14), device=device, generator=rng)
    if split == "swap":
        # Adjacent triplets have identical sizes, initial positions and yaw.
        u[:, :6] = u[::3, :6].repeat_interleave(3, dim=0)
    size = dimensions(kind, u[:, :3])
    if split == "size":
        v = u[:, :3]
        scale = torch.where(v < 0.5, 0.8 + 0.2 * v, 1.2 - 0.2 * (v - 0.5))
        size = scale * size.new_tensor(DIMENSIONS[kind])
    radius = 0.98 + 0.62 * u[:, 4]
    phi = 2 * math.pi * u[:, 3]
    pos = torch.stack((radius * phi.cos(), radius * phi.sin(), size[:, 2] / 2 + 1e-4), 1)
    yaw = math.pi * (2 * u[:, 5] - 1)
    heading = 2 * math.pi * u[:, 6]
    distance = torch.where(task == 0, 0.10 * u[:, 7], 0.15 + 0.95 * u[:, 7])
    ground = task == 2
    tilt = (~ground) & (u[:, 8] < 0.5)
    roll = tilt * (2 * u[:, 9] - 1) * 0.15
    pitch = tilt * (2 * u[:, 10] - 1) * 0.15
    rot = box_rotation(roll, pitch, yaw + (2 * u[:, 11] - 1) * (math.pi / 3))
    clearance = (~ground) * (0.10 + 0.20 * u[:, 12])
    goal = pos.clone()
    goal[:, 0] += distance * heading.cos()
    goal[:, 1] += distance * heading.sin()
    goal[:, 2] = support_height(kind, size, rot) + clearance
    return size, pos, yaw, goal, rot


def make_cases(n, seed, kind="box", split="dev", device="cuda:0"):
    """Create a balanced deterministic set. Swap uses eight consecutive triplets."""
    if n < 1 or split not in SPLITS or kind not in ("box", "cylinder"):
        raise ValueError("Invalid number, split or object kind")
    if split == "swap" and n != 24:
        raise ValueError("swap requires 24 cases")
    if split == "size" and kind != "box":
        raise ValueError("size is a box extrapolation test")
    rng = torch.Generator(device=device).manual_seed(int(seed) * 8 + SPLITS[split])
    task = torch.arange(n, device=device) % 3
    return _sample_cases(task, kind, rng, split), [TASKS[i % 3] for i in range(n)]


def skin_features(frame):
    """672 arm taxels in physical board order. The sample age is in seconds."""
    force = frame.force_N.reshape(-1, 42, 16).clamp_min(0).sum(-1)
    return torch.cat((force.log1p(), frame.ready[:, None].float(), frame.age_s[:, None]), 1)


def limit_student_action(action, cloud):
    """Cap motion toward a nearby object using only its current base-frame points."""
    pts = cloud[:, 0, :, :3]
    low, high = pts.amin(1), pts.amax(1)
    xgap = torch.maximum(low[:, 0], -high[:, 0]) - 0.20
    ygap = torch.maximum(low[:, 1], -high[:, 1]) - 0.28
    gap = torch.maximum(xgap, ygap)
    # Base yaw origin is at the axle (nominally 0.25 m above the floor).
    low_object = low[:, 2] + 0.25 < 0.27
    speed, turn = action[:, 12], action[:, 13]
    toward = (low[:, 1] + high[:, 1]) * speed < 0
    cap = ((gap - 0.028) * 32).clamp(0, 1)
    speed = torch.where(low_object & toward & (xgap < 0.04), speed.clamp(-cap, cap), speed)
    turn_cap = ((gap + 0.005) * 35).clamp(0.30, 1)
    turn = torch.where(low_object, turn.clamp(-turn_cap, turn_cap), turn)
    return torch.cat((action[:, :12], speed[:, None], turn[:, None]), 1)


class PointEnv(BoxEnv):
    """A privileged Cartesian teacher or a direct 14-action sensor-only student."""

    def __init__(self, n, seed, config, role="teacher", kind="box", training=True,
                 device="cuda:0"):
        if role not in ("teacher", "student") or kind not in ("box", "cylinder"):
            raise ValueError("Invalid role or object kind")
        self.role = role
        teacher = role == "teacher"
        env = config["env"]
        self.contact_seen = torch.zeros(n, device=device, dtype=torch.bool)
        super().__init__(
            n, seed=seed, auto_reset=training, device=device, kind=kind,
            geometry="cartesian" if teacher else False, alignment_reward=True,
            grasp_profile=env["grasp_profile"] if teacher else None,
            armor_profile=env["armor_profile"] if teacher else None,
            monitor_contacts=True, sensors="touch",
        )
        self.cfg.update(hold_steps=1, role=role, sensors="touch", reward_version="pointgoal-v2")

    @torch.inference_mode()
    def reset(self, ids, cases=None):
        if cases is None:
            # Draw independently even when a single world finishes asynchronously.
            task = torch.randint(3, (len(ids),), generator=self.rng, device=self.device)
            cases = _sample_cases(task, self.kind, self.rng, "train")
        self.contact_seen[ids] = False
        super().reset(ids, cases)

    def get_observations(self):
        if self.cached is None:
            obs = super().get_observations()
            obs["skin"] = skin_features(self.p.skin.read())
            if self.role == "teacher":
                from harbor.phase1.privileged import privileged_features

                obs["teacher"] = privileged_features(self).clamp(-10, 10)
            self.cached = obs
        return self.cached

    def _approach(self, ids):
        # Same auxiliary reward for both roles. Never passed to the student.
        p = self.p
        links = p.pos[ids][:, self.arm_bodies[::2]]
        return (links - p.pos[ids, p.box, None]).norm(dim=-1).mean(1)

    @torch.inference_mode()
    def step(self, actions):
        p = self.p
        obs = self.get_observations()
        action = actions.clamp(-1, 1)
        if self.role == "teacher":
            from tacdex.cartesian import protect_chassis

            action = protect_chassis(action, obs["grasp_adjust"])
        else:
            action = limit_student_action(action, obs["cloud"])
        p.command(*action_targets(action, self.ready, p.limits))
        jump = (action - self.previous).square().mean(1)
        self.previous.copy_(action)
        p.advance()
        self.cached = None
        self.episode_length_buf += 1
        error, log_error = self._error(self.ids)
        success = error < self.cfg["threshold"]
        first_success = success & ~self.reached
        self.reached |= success
        self.held |= success
        height = p.pos[:, p.box, 2] - support_height(self.kind, self.size, p.rot[:, p.box])
        travel = p.pos[:, p.base, :2].norm(dim=1)
        self.max_height = torch.maximum(self.max_height, height)
        self.max_travel = torch.maximum(self.max_travel, travel)
        self.lifted |= height > 0.05
        fall = self.lifted & (height < 0.012) & (p.v[:, -4] < -0.25)
        first_drop = fall & ~self.dropped
        self.dropped |= fall
        self.tipped |= p.rot[:, p.base, 2, 2] < math.cos(math.radians(48))
        hit = p.grasp.hit_t.bool()
        wrist_n = p.armor.tensor[:, 5, 0] / 0.02
        wrist = wrist_n > 0
        first_hit = hit & ~self.chassis_touched
        first_wrist = wrist & ~self.endpoint_touched
        self.chassis_touched |= hit
        self.endpoint_touched |= wrist
        area = p.grasp.coverage(p.armor.arm_roles)
        contact = (area > 0) & ~self.chassis_touched & ~self.endpoint_touched
        self.armor_lifted |= contact & (height > 0.05)
        shift = (p.pos[:, p.box] - self.box_start).norm(dim=1)
        trace = (p.rot[:, p.box] * self.box_start_rot).sum((1, 2))
        self.moved |= (shift > 0.02) | (trace < 1 + 2 * math.cos(math.radians(5)))
        approach = self._approach(self.ids)
        # Reward only new proximity records and the first bilateral contact.
        approach_gain = (self.prev_approach - approach).clamp_min(0)
        first_contact = contact & ~self.contact_seen
        self.contact_seen |= contact
        auxiliary = (~self.moved) * (0.05 * approach_gain + 0.10 * first_contact)
        reward = (
            self.prev_error - log_error - 0.0002 * log_error + 3.0 * first_success
            + auxiliary - 0.01 * jump - 1.0 * first_drop - 2.0 * first_hit
            - 2.0 * first_wrist - 3.0 * self.tipped
        )
        self.prev_error.copy_(log_error)
        self.prev_approach.copy_(torch.minimum(self.prev_approach, approach))
        timeout = self.episode_length_buf >= self.max_episode_length
        done = self.reached | self.tipped | timeout
        metrics = dict(
            error_m=error, log_error=log_error, height_m=height, travel_m=travel,
            chassis_hit=hit.float(), wrist_end_N=wrist_n, armor_area_cm2=area,
            dropped=self.dropped.clone(), tipped=self.tipped.clone(),
            success=first_success, applied_action=action,
        )
        extras = dict(time_outs=timeout & ~self.reached & ~self.tipped, metrics=metrics)
        if self.auto_reset and (ids := done.nonzero().flatten()).numel():
            extras["episodes"] = {
                name: getattr(self, name)[ids].clone() for name in (
                    "reached", "held", "dropped", "tipped", "max_height", "max_travel",
                    "chassis_touched", "endpoint_touched", "armor_lifted",
                )
            }
            if p.history_t[ids].any():
                raise RuntimeError("MuJoCo Warp physics overflow")
            self.reset(ids)
        return self.get_observations(), reward, done, extras
