"""3.3.1. First-load options for the transition from driving to fine arm alignment.

The nominal 303-F is always evaluated first. A separate forward pass supplies
a neutral travel posture. Neither the simulator nor its observation cache is edited.
"""
import torch

from harbor.teacher22.authority_model import wheel_commands
from harbor.teacher_review_v31.control import arm_command
from tacdex.cartesian import protect_chassis
from .policy import Control32


NAMES = ("F","posture","pivot","preload","settle","early_pivot")


class Carry(Control32):
    """Act only in the approach to the parking pose, using a one-shot option."""
    def __init__(self, env, actor, mode="F", policy=None):
        super().__init__(env,actor,mode,policy)
        self.phase = self.used.clone()
        self.blend = self.state[:, 0].clone()
        self.arm_diff = self.state.new_zeros((env.num_envs,12))

    def _posture(self, obs):
        # Retain the existing measured reach, load-bearing width and vertical servo.
        # Defer lateral alignment while the object still sweeps through a large arc.
        alt = dict(obs.items())
        ctx = alt["context"] = obs["context"].clone()
        trim = alt["armor_trim"] = obs["armor_trim"].clone()
        ctx[:,5:7] = 0
        ctx[:,14:16] = 0
        ctx[:,17:19] = 0
        ctx[:,20:26] = 0
        trim[:,9] = 0
        return self.actor(alt)[:,:12]

    def _target(self, obs, active):
        ctx = obs["context"]
        code = self.choice
        distance, heading = ctx[:,28], ctx[:,31]
        geo = obs["geometry"]
        shift = geo[:,33:35]-geo[:,:2]
        xy = shift.norm(dim=1)
        omega = (obs["proprio"][:,27:30] * obs["proprio"][:,30:33]).sum(1)
        early = code==5
        radius = torch.where(early, .215, .155)
        # Make no change during a normal final approach with small orientation error.
        self.phase |= active & (distance<radius) & (heading.abs()>.29)
        engaged = self.phase & active
        angular = ((heading.abs()-.10)/.20).clamp(0,1)
        translation = ((xy-.095)/.125).clamp(0,1)
        until_settled = torch.maximum(angular,translation)
        # Reduce the contribution of the original terminal corrections smoothly.
        target = torch.where(engaged, until_settled, 0.)
        self.blend += (target-self.blend).clamp(-.08,.12)
        neutral = self._posture(obs)
        # A privileged contact impulse is available to the teacher even where
        # the sparse tactile readout is zero. No future event is used.
        load = obs["teacher"][:,15:17]
        pressure = obs["teacher"][:,17:19]
        v = obs["teacher"][:,19:21]
        risk = ((-v.amin(1)-.006)/.04).clamp(0,1)
        deficit = ((.4-load.amin(1))/.4).clamp(0,1)
        can_close = ((8-pressure.amax(1))/3).clamp(0,1)
        support = (code>=3) & engaged
        close = (.001+.003*torch.maximum(risk,deficit))*can_close
        dz = (.004*risk+.002*deficit)
        anti = (.023*self.tilt+.001*(load[:,1]-load[:,0])).clamp(-.003,.003)
        z = torch.zeros_like(close)
        correction = torch.stack((close,z,dz,z,anti),1)
        correction = torch.where(support[:,None], correction, 0.)
        prior = self.state
        self.state = prior + (correction-prior).clamp(-self.rate,self.rate)
        self.rate_error = ((self.state-prior).abs()-self.rate).clamp_min(0).amax(1)
        desired = torch.lerp(self.base[:,:12], neutral, self.blend[:,None])
        sign = self.env.feedback.forearm_rotation[:,:,2,0].sign()
        arms,sat = arm_command(desired, obs["kinematics"], self.env.ready,
                               self.env.p.limits, sign, self.state)
        base_yaw = self.nominal[:,13]
        dx = (shift[:,0]/(-geo[:,1]).clamp_min(.35)).clamp(-.22,.22)
        correct_xy = (code==4) & (heading.abs()<.30)
        turn = (2.45*heading - .35*omega + torch.where(correct_xy,1.15*dx,0.)).clamp(-1,1)
        drive = engaged & (code>=2)
        return arms, sat, base_yaw, turn, drive

    def act(self, obs, choices=None):
        if choices is not None:
            self.choice = torch.where(self.ready_mask,choices,self.choice)
            self.used |= self.ready_mask & (self.choice!=0)
            self.left = torch.where(self.ready_mask & ~self.used,5,self.left)
        self.left = (self.left-1).clamp_min(0)
        self.loss = torch.where(self.loaded,0,self.loss+1)
        self.streak = torch.where(self.loaded,self.streak+1,0)
        self.ended |= self.used & (self.loss>=5)
        active = self.used & self.air & self.carry & self.loaded & ~self.ended
        arms,sat,base_yaw,turn,drive = self._target(obs,active)
        # Bound the extra arm command in joint space as well as at the physical servo.
        lo,hi = self.env.p.limits.unbind(1)
        home = self.env.ready
        def units(u):
            return u*torch.where(u>=0,hi-home,home-lo)
        nominal = units(self.base[:,:12])
        diff = (units(arms)-nominal).clamp(-.28,.28)
        diff = torch.where(active[:,None],diff,0.)
        prev = self.arm_diff
        self.arm_diff = prev + (diff-prev).clamp(-.018,.018)
        self.rate_error = torch.maximum(self.rate_error,
            ((self.arm_diff-prev).abs()-.018).clamp_min(0).amax(1))
        self.arm_gate = (self.arm_diff!=0).any(1)
        offset = nominal+self.arm_diff
        adjusted = (offset/torch.where(offset>=0,hi-home,home-lo)).clamp(-1,1)
        arms = torch.where(self.arm_diff!=0,adjusted,self.base[:,:12])
        self.arm_request = (arms-self.base[:,:12]).abs().amax(1)
        self.drive_gate = drive
        self.gate = (self.arm_gate|self.drive_gate)[:,None]
        self.saturated = sat | ((diff-prev).abs()>.018).any(1)
        a = obs["grasp_adjust"]
        self.request = torch.stack((self.nominal[:,12],torch.where(drive,turn,base_yaw)),1)
        drive1 = protect_chassis(torch.cat((self.nominal[:,:12],self.request),1),a)
        self.first = torch.where(drive[:,None], drive1[:,12:],self.base[:,12:])
        cmd = torch.cat((arms,self.first),1)
        self.reference = protect_chassis(self.base.clamp(-1,1),a)
        self.expected = protect_chassis(cmd.clamp(-1,1),a)
        self.wheels = wheel_commands(self.env,cmd,a)
        self.f_wheels = wheel_commands(self.env,self.base,a)
        # Physics advances ten 2 ms position-servo substeps. Compute the F target
        # from the very same pre-step ctrl, rather than from an adjacent world.
        servo = self.env.p.ctrl[:,2:]
        travel = self.env.p.rates*.020
        self.shadow = servo + (home+nominal-servo).clamp(-travel,travel)
        return cmd

    def after(self,actual,done):
        result=super().after(actual,done)
        self.phase &= ~done
        self.ended &= ~done
        self.blend = self.blend.masked_fill(done,0.)
        self.arm_diff = self.arm_diff.masked_fill(done[:,None],0.)
        response = (self.env.p.ctrl[:,2:]-self.shadow).abs().amax(1)
        self.servo_response = torch.where(self.arm_gate,response,0.)
        return result[0], self.servo_response
