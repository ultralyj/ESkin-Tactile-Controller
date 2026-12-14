"""PointGoal 3.2.1. Discrete yaw interventions, frozen base and causal history."""
import torch
from torch import nn
from harbor.teacher_review_v31.control import Control31, AUDIT_NAMES
from harbor.teacher22.authority_model import wheel_commands
from tacdex.cartesian import protect_chassis

ACTIONS = ((1.,0),(.75,10),(.5,10),(.75,25),(.5,25),(.5,100))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(320,96), nn.Tanh(), nn.Linear(96,64), nn.Tanh())
        self.actor = nn.Linear(64,6)
        self.critic = nn.Linear(64,1)
        with torch.no_grad():
            self.actor.bias.zero_()
            self.actor.bias[0] = 2.5

    def forward(self, history):
        h = self.encoder(history.flatten(-2))
        return self.actor(h), self.critic(h).squeeze(-1)


class Control32(Control31):
    def __init__(self, env, actor, mode="F", policy=None):
        super().__init__(env, actor, mode, policy)
        self.history = self.state.new_zeros((env.num_envs,20,16))
        self.left = torch.zeros_like(env.ids)
        self.choice = torch.zeros_like(env.ids)
        self.factor = self.state.new_tensor([x for x,_ in ACTIONS])
        self.duration = env.ids.new_tensor([5,10,10,25,25,100])

    def features(self, obs):
        super().features(obs)
        a = obs["grasp_adjust"]
        cloud = obs["cloud"]
        center = (cloud[:,:,:,:3].amax(2)+cloud[:,:,:,:3].amin(2))*.5
        diff = center[:,1]-center[:,0]
        touch = obs["skin"][:,:42].reshape(-1,2,21).amax(2)
        tracking = obs["physical"][:,58:70].reshape(-1,2,6).abs().amax(2)
        x = torch.cat((diff,center[:,0],a[:,18:20],touch,tracking,
                       self.base[:,12:14],obs["skin"][:,42:44]),1)
        self.history = torch.cat((self.history[:,1:],x[:,None]),1)
        self.carry = a[:,20].bool()
        self.air = cloud[:,1,:,2].amin(1)+.25 > .055
        self.loaded = obs["supported"][:,0].bool()
        self.ready_mask = self.carry & self.air & self.loaded & (self.left==0)
        return self.history

    def act(self, obs, choices=None):
        if choices is not None:
            self.choice = torch.where(self.ready_mask, choices, self.choice)
            self.left = torch.where(self.ready_mask, self.duration[self.choice], self.left)
        self.loss = torch.where(self.loaded, 0, self.loss+1)
        self.left = torch.where((self.loss>=5) | ~self.carry,0,self.left)
        self.drive_gate = (self.left>0) & (self.choice!=0)
        self.arm_gate = torch.zeros_like(self.drive_gate)
        self.gate = self.drive_gate[:,None]
        a = obs["grasp_adjust"]
        scale = self.factor[self.choice]
        taper = torch.where(self.choice==5,1.,(self.left.float()/4).clamp(0,1))
        yaw = self.nominal[:,13]*(1-(1-scale)*taper)
        self.request = torch.stack((self.nominal[:,12],torch.where(self.drive_gate,yaw,self.nominal[:,13])),1)
        first = protect_chassis(torch.cat((self.nominal[:,:12],self.request),1),a)
        self.first = torch.where(self.gate,first[:,12:],self.base[:,12:])
        action = torch.cat((self.base[:,:12],self.first),1)
        self.reference = protect_chassis(self.base.clamp(-1,1),a)
        self.expected = protect_chassis(action.clamp(-1,1),a)
        self.wheels = wheel_commands(self.env,action,a)
        self.f_wheels = wheel_commands(self.env,self.base,a)
        self.rate_error = (self.expected[:,12]-self.reference[:,12]).abs()
        self.saturated = (self.first[:,1]-self.request[:,1]).abs()>1e-6
        self.left = (self.left-1).clamp_min(0)
        return action

    def after(self, actual, done):
        result = super().after(actual,done)
        self.history = self.history.masked_fill(done[:,None,None],0.)
        self.choice = self.choice.masked_fill(done,0)
        self.left = self.left.masked_fill(done,0)
        self.loss = self.loss.masked_fill(done,0)
        return result
