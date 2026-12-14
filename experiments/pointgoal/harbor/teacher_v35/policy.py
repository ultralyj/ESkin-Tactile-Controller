"""Teacher v3.5.10. Bounded options trained with the project's masked PPO."""
import torch
from torch import nn
from harbor.teacher22 import edge_ppo as ppo

DIM = 14
WIDTH = (4,3,3,4)


def context(env, obs):
    c = obs["context"]
    a = obs["grasp_adjust"]
    width = c[:,11:14].norm(dim=1)
    return torch.stack((
        (width-.20)*20, (c[:,9]-.60)*12, c[:,12]*80, a[:,10]*40,
        (a[:,7]+.52)*10, (c[:,8]-.5)*6, c[:,28], c[:,31],
        (env.size[:,0]-.4)*10, (env.size[:,1]-.4)*10,
        c[:,20], c[:,21], c[:,22], torch.ones_like(width)),1).clamp(-3,3)


class Head(nn.Module):
    def __init__(self, stage, std, width=None):
        super().__init__()
        out = width or WIDTH[stage-1]
        if out != WIDTH[stage-1] and (stage,out) not in ((1,8),(2,5),(3,5),(3,8),(4,6)):
            raise ValueError("invalid option width")
        self.mean = ppo.network(DIM, out)
        nn.init.zeros_(self.mean[-1].weight)
        nn.init.zeros_(self.mean[-1].bias)
        self.log_std = nn.Parameter(torch.full((out,),float(std)).log())

    def forward(self, x):
        return self.mean(x)


class Trainer(ppo.Learner):
    def __init__(self, device, seed, stage, std, lr, width=None):
        torch.manual_seed(seed)
        self.policy = Head(stage,std,width).to(device)
        self.value = ppo.network(DIM,1).to(device)
        self.actor_opt = torch.optim.Adam(self.policy.parameters(),lr=lr)
        self.value_opt = torch.optim.Adam(self.value.parameters(),lr=.001)
        self.rng = torch.Generator(device=device).manual_seed(seed+1)
        self.actor_steps = self.value_steps = 0

    def learn(self, x, raw, lp, reward):
        # One temporally extended choice per scene. No bootstrap across episodes.
        with torch.no_grad():
            value = self.critic(x)
        flag = torch.ones_like(value,dtype=torch.bool)
        batch = [v.unsqueeze(0) for v in (x,raw,lp,flag,value,reward,flag)]
        stats = self.update(batch,torch.zeros_like(value))
        if not torch.isfinite(self.policy(x)).all() or not torch.isfinite(self.policy.log_std).all():
            raise FloatingPointError("invalid weights")
        return stats


def gesture(raw, stage, setup):
    return raw.tanh()*raw.new_tensor(setup["scale"])+raw.new_tensor(setup["offset"])


def policy(path, device):
    doc = torch.load(path,map_location=device,weights_only=True)
    net = Head(doc["stage"],.5,len(doc["setup"]["scale"])).to(device)
    net.load_state_dict(doc["weights"])
    return doc["stage"],net.eval().requires_grad_(False),doc["setup"]


def run_heads(heads, x):
    return {s:gesture(net(x),s,cfg) for s,net,cfg in heads}


def forces(env):
    return env.p.skin.read().force_N.reshape(env.num_envs,2,21,16)[:,:,14:].sum((2,3))


def pad_response(force):
    # Small one-sided loads must be observable before both pads carry load.
    # Bounded output, with most of the gain reserved for bilateral responses.
    left, right = (force.clamp_min(0)/.12).tanh().unbind(1)
    return .75*torch.minimum(left,right)+.125*(left+right)


def control(actor, obs, age, params, force, stage, err, ablate=False):
    # Apply changes only after entering docking. Forward reach and height are in m.
    base = obs["armor_profile"]
    profile = base.clone()
    f = obs["context"]
    ramp = ((age+1)/30).clamp(0,1)
    if 1 in params:
        z = params[1]
        if z.size(1)==8:
            # Interpolate from the grasp target to a separate loaded pose.
            z = torch.lerp(z[:,:4],z[:,4:],f[:,3:4].clamp(0,1))
        profile[:,1:5] += z*ramp[:,None]
    carry = f[:,4].bool()
    extended = 3 in params and params[3].size(1)>=5
    if extended:
        # Learn a correction across transport, after the grasp is established.
        grip_m, tactile_scale = params[3][:,3:5].unbind(1)
        late = ((age-155)/100).clamp(0,1)*carry
    if 2 in params:
        squeeze, rise, gain = params[2][:,:3].unbind(1)
        lift = f[:,3]*ramp
        balance = pad_response(force)
        if extended:
            balance = balance*(1+late*(tactile_scale.clamp(0,1)-1))
        if ablate:
            balance = torch.zeros_like(balance)
        # Activate feedback as the arms close, before lift, without changing
        # the grasp's nominal width when no pressure is measured.
        profile[:,3] -= lift*squeeze-ramp*f[:,2]*gain*balance
        profile[:,2] += lift*rise
        if params[2].size(1)==5:
            # Only reposition after lift-off, using observed box clearance.
            # Taper the correction when both pads already sense pressure.
            reach_m, roll_rad = params[2][:,3:].unbind(1)
            clearance = ((obs["grasp_adjust"][:,12]-.025)/.075).clamp(0,1)
            blend = lift*clearance*(1-.25*balance)
            profile[:,1] += blend*reach_m
            profile[:,4] += blend*roll_rad
    if 3 in params:
        speed, turn, bounce = params[3][:,:3].unbind(1)
        profile[:,2] += ramp*f[:,3]*bounce*obs["proprio"][:,-2].abs()
        if extended:
            profile[:,3] -= late*grip_m
        if params[3].size(1)==8:
            # Separate the carried pose from the initial lift. Limit correction
            # near the floor and taper it once bilateral pressure returns.
            reach_m, height_m, roll_rad = params[3][:,5:].unbind(1)
            above = ((obs["grasp_adjust"][:,12]-.05)/.08).clamp(0,1)
            sensed = torch.zeros_like(late) if ablate else pad_response(force)
            weight = late*above*(1-.2*tactile_scale.clamp(0,1)*sensed)
            profile[:,1] += weight*reach_m
            profile[:,2] += weight*height_m
            profile[:,4] += weight*roll_rad
    extra = {}
    if 4 in params:
        distance, damping, grip, trim = params[4][:,:4].unbind(1)
        zone = ((distance-err)/.08).clamp(0,1)*ramp*carry
        arm = obs["armor_trim"].clone()
        arm[:,7] += grip*zone
        arm[:,1] *= 1+trim*zone
        if params[4].size(1)==6:
            smooth, rotation = params[4][:,4:].unbind(1)
            arm[:,3] *= 1+rotation.clamp(-.8,.5)*zone
        extra["armor_trim"] = arm
    cmd = actor(dict(obs,armor_profile=profile,**extra))
    if stage < 3:
        cmd[:,12:] = torch.where((carry & (age>=0))[:,None],0.,cmd[:,12:])
    if 3 in params:
        scale = torch.stack((speed,turn),1).clamp(.15,1.)
        cmd[:,12:] *= torch.where((carry & (age>=0))[:,None],scale,1.)
    if 4 in params:
        cmd[:,12:] *= (1-zone*damping.clamp(0,1))[:,None]
        if params[4].size(1)==6:
            # Previous applied arm command, already in actor units. Do not
            # filter wheel safety corrections or affect the approach phase.
            previous = obs["proprio"][:,-14:-2]
            alpha = (smooth.clamp(0,.92)*zone)[:,None]
            cmd[:,:12] = torch.lerp(cmd[:,:12],previous,alpha)
    return cmd
