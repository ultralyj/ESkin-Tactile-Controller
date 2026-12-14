"""3.3.2. Latch the loaded servo reference through a turn, then restore fine alignment."""
import torch

from harbor.teacher22.authority_model import wheel_commands
from tacdex.cartesian import protect_chassis
from .policy import Control32

NAMES=("F","hold","pivot_hold","align","damped_align","load_align")


class Hold(Control32):
    def __init__(self,env,actor,mode="F",policy=None):
        super().__init__(env,actor,mode,policy)
        self.phase = self.used.clone()
        self.hold = self.state.new_zeros((env.num_envs,12))
        self.bias = self.state.new_zeros((env.num_envs,2,3))
        self.mix = self.state[:,0].clone()
        self.ticks = self.left.clone()

    def _align(self,obs,ctrl,load):
        """Limited pose error around the measured joint angle plus stored load bias."""
        kin=obs["kinematics"]
        tip=kin[:,:6].view(-1,2,3)
        inv=kin[:,42:60].reshape(-1,2,3,3)
        q=kin[:,-12:].view(-1,2,6)
        trim=obs["armor_trim"]
        geo=obs["geometry"]
        offset=tip-trim[:,None,28:31]
        rotation=torch.linalg.cross(trim[:,None,22:25].expand_as(offset),offset)
        shift=(geo[:,33:36]-geo[:,:3])[:,None,:]
        motion=(.17*shift+.14*rotation).clamp(-.016,.016)
        truth=obs["teacher"]
        pressure=truth[:,17:19].amin(1)
        slip=(-truth[:,19:21].amin(1)/.04).clamp(0,1)
        close=((5.5-pressure)*.0013+.002*slip).clamp(-.003,.005)
        inward=torch.nn.functional.normalize(tip[:,1]-tip[:,0],dim=1)
        motion+=torch.stack((inward,-inward),1)*(close*load)[:,None,None]
        dq=(inv@motion[...,None]).squeeze(-1).clamp(-.055,.055)
        ref=q[:,:,:3]+self.bias+dq
        hold=self.hold.view(-1,2,6)
        ref=ref.clamp(hold[:,:,:3]-.40,hold[:,:,:3]+.40)
        return torch.cat((ref,hold[:,:,3:]),2).flatten(1)

    def act(self,obs,choices=None):
        if choices is not None:
            self.choice=torch.where(self.ready_mask,choices,self.choice)
            self.used |= self.ready_mask & (self.choice!=0)
            self.left=torch.where(self.ready_mask & ~self.used,5,self.left)
        self.left=(self.left-1).clamp_min(0)
        self.loss=torch.where(self.loaded,0,self.loss+1)
        self.streak=torch.where(self.loaded,self.streak+1,0)
        self.ended |= self.used & (self.loss>=5)
        env=self.env
        ctrl=env.p.ctrl[:,2:]
        ctx=obs["context"]
        d,heading=ctx[:,28],ctx[:,31]
        geo=obs["geometry"]
        xy=geo[:,33:35]-geo[:,:2]
        omega=(obs["proprio"][:,27:30]*obs["proprio"][:,30:33]).sum(1)
        start=self.used & ~self.phase & ~self.ended & self.air & self.carry & self.loaded & (d<.215) & (heading.abs()>.29)
        self.phase |= start
        self.ticks+=self.phase.long()
        q=obs["kinematics"][:,-12:].reshape(-1,2,6)
        self.hold=torch.where(start[:,None],ctrl,self.hold)
        residual=(ctrl.view(-1,2,6)-q)[:,:,:3].clamp(-.10,.10)
        self.bias=torch.where(start[:,None,None],residual,self.bias)
        active=self.phase & ~self.ended & self.carry & self.air
        fine=(heading.abs()<.22)&(omega.abs()<.45)&(xy.norm(dim=1)<.16)
        self.mix=(self.mix+(fine & active & self.loaded)*.055).clamp_max(1.)
        lo,hi=env.p.limits.unbind(1)
        home=env.ready
        nominal=self.base[:,:12]
        target=home+nominal*torch.where(nominal>=0,hi-home,home-lo)
        aligned=self._align(obs,ctrl,self.choice==5)
        finish=torch.where((self.choice>=3)[:,None],aligned,target)
        demand=torch.lerp(self.hold,finish,self.mix[:,None])
        demand=torch.where(self.loaded[:,None],demand,ctrl)
        travel=env.p.rates*.020
        self.shadow=ctrl+(target-ctrl).clamp(-travel,travel)
        safe=(ctrl+(demand-ctrl).clamp(-travel,travel)).clamp(lo,hi)
        offset=safe-home
        cmd=(offset/torch.where(offset>=0,hi-home,home-lo)).clamp(-1,1)
        self.arm_gate=active
        arms=torch.where(active[:,None],cmd,nominal)
        self.arm_request=(arms-nominal).abs().amax(1)
        self.rate_error=((safe-ctrl).abs()-travel).clamp_min(0).amax(1).masked_fill(~active,0.)
        self.saturated=((demand-ctrl).abs()>travel).any(1)&active
        self.drive_gate=active & self.loaded & (self.choice>=2)
        self.gate=(self.arm_gate|self.drive_gate)[:,None]
        dx=(xy[:,0]/(-geo[:,1]).clamp_min(.35)).clamp(-.23,.23)
        micro=torch.where((self.choice>=4)&(heading.abs()<.35),dx,0.)
        w=(2.45*heading-.35*omega+1.25*micro).clamp(-1,1)
        a=obs["grasp_adjust"]
        self.request=torch.stack((self.nominal[:,12],torch.where(self.drive_gate,w,self.nominal[:,13])),1)
        drive=protect_chassis(torch.cat((self.nominal[:,:12],self.request),1),a)[:,12:]
        self.first=torch.where(self.drive_gate[:,None],drive,self.base[:,12:])
        action=torch.cat((arms,self.first),1)
        self.reference=protect_chassis(self.base.clamp(-1,1),a)
        self.expected=protect_chassis(action.clamp(-1,1),a)
        self.wheels=wheel_commands(env,action,a)
        self.f_wheels=wheel_commands(env,self.base,a)
        return action

    def after(self,actual,done):
        error,_=super().after(actual,done)
        response=(self.env.p.ctrl[:,2:]-self.shadow).abs().amax(1)
        self.phase &= ~done
        self.ended &= ~done
        self.mix=self.mix.masked_fill(done,0.)
        self.ticks=self.ticks.masked_fill(done,0)
        return error,torch.where(self.arm_gate,response,0.)
