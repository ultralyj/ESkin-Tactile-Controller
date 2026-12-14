"""3.3.4. Stop requesting travel after loss of support in a committed pivot.

The nominal policy and the normal loaded maneuver are unchanged. The last
chassis clearance guard can still force retreat. Never override this guard.
"""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

from harbor.teacher22.authority_model import wheel_commands
from tacdex.cartesian import protect_chassis
from . import panel
from .hold import Hold
from .turn import NAMES


VERSION = "3.3.4-R1"
SLEW = .05
SPEED, BETA, YAW = (NAMES.index(k) for k in ("forward_command", "abs_arrival_turn_rad",
                                            "abs_heading_rad"))


def permitted(x):
    return ((x[:, SPEED].abs() >= .50) & (x[:, BETA] >= .25)
            & (x[:, BETA] <= 1.) & (x[:, YAW] <= 1.60))


def decelerate(prior):
    return prior-prior.clamp(-SLEW, SLEW)


class Braked(Hold):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.braking = torch.zeros_like(self.used)
        self.enabled = torch.ones_like(self.used)
        self.park = torch.zeros_like(self.hold)

    def act(self, obs, choices=None):
        cmd = super().act(obs, choices)
        begin = self.enabled & self.phase & self.ended & (self.loss >= 5) & ~self.braking
        env = self.env
        ctrl = env.p.ctrl[:, 2:]
        self.park = torch.where(begin[:, None], ctrl, self.park)
        self.braking |= begin
        mask = self.braking[:, None]
        # Do not hand a dropped load back to the reaching controller.
        # Freeze the current servo setpoints, not the nominal actor output.
        offset = self.park-env.ready
        lo, hi = env.p.limits.unbind(1)
        frozen = (offset/torch.where(offset>=0,hi-env.ready,env.ready-lo)).clamp(-1.,1.)
        arms = torch.where(mask, frozen, cmd[:, :12])
        self.arm_gate |= self.braking
        self.arm_request = (arms-self.base[:, :12]).abs().amax(1)
        deviation = ((self.park-ctrl).abs()-env.p.rates*.02).clamp_min(0).amax(1)
        self.rate_error = torch.where(self.braking, deviation, self.rate_error)
        adjust = obs["grasp_adjust"]
        request = decelerate(obs["proprio"][:, -2:])
        self.request = torch.where(mask, request, self.request)
        slow = protect_chassis(torch.cat((arms, request), 1), adjust)
        self.first = torch.where(mask, slow[:, 12:], self.first)
        self.drive_gate |= self.braking
        self.gate = (self.arm_gate | self.drive_gate)[:, None]
        cmd = torch.cat((arms, self.first), 1)
        self.expected = protect_chassis(cmd.clamp(-1, 1), adjust)
        self.wheels = wheel_commands(self.env, cmd, adjust)
        return cmd

    def after(self, actual, done):
        error, response = super().after(actual, done)
        self.braking &= ~done
        return error, response


def braking_frames(a, starts, ends):
    """Verify sustained-loss authority separately from the loaded maneuver."""
    t = np.arange(len(a))[:, None]
    live = (t >= starts) & (t < ends)
    arms = (a[..., 22] > .5) & live
    drive = (a[..., 23] > .5) & live
    committed = np.zeros_like(arms)
    committed[1:] = np.maximum.accumulate(arms[:-1], axis=0)
    trigger = committed & (a[..., 21] >= 5.) & live
    expected = np.maximum.accumulate(trigger, axis=0) & live
    braking = drive & expected
    if (drive & ~arms).any() or (np.maximum.accumulate(braking, axis=0) & live & ~braking).any():
        raise ValueError("Braking without prior active hold and sustained loss, or reactivated")
    request = a[..., 2:4]
    actual = a[..., 6:8]
    prior = np.zeros_like(actual)
    prior[1:] = actual[:-1]
    desired = prior-prior.clip(-SLEW, SLEW)
    if (braking & (np.abs(request-desired).max(2) > panel.TOL)).any():
        raise ValueError("Brake request does not ramp toward zero")
    return live, braking, expected


def audit(trace, starts, ends):
    a = trace["audit"]
    if a.shape[-1] != 25:
        raise ValueError("Unexpected audit contract")
    live, brake, _ = braking_frames(a, starts, ends)
    tol = panel.TOL
    yaw = np.abs(a[..., 7]-a[..., 9]) > tol
    speed = np.abs(a[..., 6]-a[..., 8]) > tol
    wheel = np.abs(a[..., 10:12]-a[..., 12:14]).max(2) > tol
    arm = np.abs(a[..., 14]) > tol
    arm_request = np.abs(a[..., 24]) > tol
    speed_request = np.abs(a[..., 2]-a[..., 0]) > tol
    invalid = ((np.abs(a[..., 15:18]).max(2) > tol)
               | (~brake & (speed | speed_request))
               | ((a[..., 23] < .5) & (yaw | wheel | speed))
               | ((a[..., 22] < .5) & (arm | arm_request))
               | ~np.isfinite(a).all(2))
    if (invalid & live).any():
        raise RuntimeError("Command or guard check failed")
    change = ((np.abs(a[..., 3]-a[..., 1]) > tol) | arm_request | speed_request) & live
    return np.stack([change.sum(0), (yaw & live).sum(0), (wheel & live).sum(0),
                     ((arm | ((yaw | speed) & wheel)) & live).sum(0), (arm & live).sum(0)], 1)


def proof(path, exempt=None):
    """Require braking in every eligible lane, except explicit fault controls."""
    with np.load(path) as z:
        a, ends = z["audit"], z["steps"]
        starts = z["branch_frame"] if "branch_frame" in z else np.zeros_like(ends)
        ctrl = z["ctrl"][:, :, 2:]
    _, braking, expected = braking_frames(a, starts, ends)
    if exempt is not None:
        expected[:, exempt] = False
    if not np.array_equal(braking, expected):
        raise ValueError("Missing, delayed or unexpected braking")
    for j in np.flatnonzero(braking.any(0)):
        first = int(np.argmax(braking[:,j]))
        if first < 1 or np.abs(ctrl[braking[:,j],j]-ctrl[first-1,j]).max() > 1e-5:
            raise ValueError("Arm setpoints changed after the loss latch")
    actual = np.abs(a[..., 6:8]).max(2)
    requested = np.abs(a[..., 2:4]).max(2)
    return [dict(first=int(np.argmax(mask)), frames=int(mask.sum()),
                 stopped_request=int((requested[mask,j] < 1e-6).sum()),
                 stopped_command=int((actual[mask,j] < 1e-6).sum()),
                 guard_changed=int((np.abs(a[mask,j,2:4]-a[mask,j,6:8]).max(1)>1e-6).sum()))
            if mask.any() else None for j,mask in enumerate(braking.T)]


@contextmanager
def controller():
    with patch.object(panel, "Control32", Braked), patch.object(panel, "_audit", audit):
        yield
