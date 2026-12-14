"""3.3.2-R3. Low-capacity, direction-normalized turn selector.

This changes which verified holds are allowed. It does not alter any actuator.
The observation is exactly turn.NAMES, sampled before the first pivot command.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .turn import NAMES


REVISION = "3.3.2-R3"
COLUMNS = tuple(NAMES.index(k) for k in (
    "abs_arrival_turn_rad", "abs_heading_rad", "forward_command",
    "turn_command", "turn_rate_rad_s",
))
ONLY_PIVOT = [False, True, False, False, False]


def design(x):
    """Fixed scale in radians and signed normalized chassis coordinates."""
    beta, yaw, v, turn, omega = x[:, COLUMNS].unbind(1)
    speed = v.abs()
    candidate = (speed >= .5) & (beta >= .45) & ((turn < 0) | (yaw >= .9))
    # The benefit need not be monotone in angle. Allow slopes to change twice.
    z = torch.stack((
        (beta-.6)/.5, (beta-.45).clamp_min(0)/.5, (beta-.9).clamp_min(0)/.5,
        (yaw-.8)/.6, (yaw-1.3).clamp_min(0)/.5, (speed-.5)/.3, turn, omega,
    ), 1).clamp(-2., 2.)
    return z, candidate


class Approach(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("allowed", torch.tensor(ONLY_PIVOT, dtype=torch.bool))
        self.register_buffer("cut", torch.tensor(1.1))
        self.head = nn.Linear(8, 3)

    def forward(self, x):
        return self.head(design(x)[0])

    def rank(self, x):
        z, candidate = design(x)
        rescue, harm, anchor = self.head(z).sigmoid().unbind(1)
        score = (rescue*(1.-anchor) - .8*harm).masked_fill(~candidate, -2.)
        return score[:, None].expand(-1, 5).masked_fill(~self.allowed, -2.)

    def select(self, x):
        return torch.where(self.rank(x)[:, 1] >= self.cut, 2, 0)


def fit_fold(x, y, allowed, seed, check):
    from .ranker import STEPS
    if allowed.tolist() != ONLY_PIVOT:
        raise ValueError("Unverified pivot or extra actions")
    torch.manual_seed(seed)
    net = Approach().to(x.device)
    truth = y[:, [1, 6, 10]]
    z = design(x)[0]
    cnt = truth.sum(0).clamp_min(1.)
    pos = ((len(y)-cnt)/cnt).clamp(1., 15.).sqrt()
    # Independent mild resampling of training scenes. Never drop a rare adverse row.
    weights = .75+.5*torch.rand(len(x), 1, device=x.device)
    weights = weights*truth.new_tensor([1., .8, 2.])
    opt = torch.optim.AdamW(net.parameters(), lr=.035, weight_decay=.02)
    trace = []
    for step in range(STEPS):
        if step % 16 == 0:
            check()
        logits = net.head(z)
        bce = F.binary_cross_entropy_with_logits(logits, truth, pos_weight=pos, reduction="none")
        loss = (bce*weights).mean() + .002*net.head.weight.square().sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step in (0, STEPS-1):
            trace.append(float(loss.detach()))
    return net.eval(), trace


def coverage(x, y):
    """No-learning control on training rows. Not eligible for deployment."""
    _, use = design(x)
    return dict(chosen=int(use.sum()), good=int(y[use, 1].sum()), harm=int(y[use, 6].sum()),
                anchors=int(y[use, 10].sum()))
