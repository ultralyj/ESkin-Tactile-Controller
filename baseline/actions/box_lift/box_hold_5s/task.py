"""Privileged approach and parameterized bimanual policy, MuJoCo SI units."""
from pathlib import Path
import mujoco as mj
import numpy as np
from kinematics import ForearmIK

ROOT=Path(__file__).resolve().parent
DT=.04
HOLD_S=1.0
HEIGHT=.08


def ramp(t):
    t=float(np.clip(t,0,1))
    return t*t*(3-2*t)


class LiftTask:
    def __init__(self,model=None):
        self.m = model if model is not None else mj.MjModel.from_xml_path(str(ROOT/"scene.xml"))
        self.d=mj.MjData(self.m)
        self.base=self.m.body("base_link").id
        self.box=self.m.body("floor_box").id
        self.boxgeom=self.m.geom("box_surface").id
        self.floor=self.m.geom("floor").id
        self.boxadr=self.m.joint("floor_box_joint").qposadr[0]
        self.gside=np.zeros(self.m.ngeom,int)
        for i in range(self.m.ngeom):
            body=self.m.geom_bodyid[i]
            while body>0:
                if body in (self.m.body("l_link1").id,self.m.body("r_link1").id):
                    self.gside[i]=1 if body==self.m.body("l_link1").id else -1
                    break
                body=self.m.body_parentid[body]
        self.iks=[ForearmIK(self.m,s,"lower_outside_1_s1") for s in ("left","right")]
        self.arms=np.array([[self.m.actuator(f"{s}_joint{i}").id for i in range(1,5)] for s in "lr"])
        self.wheels=[self.m.actuator(n).id for n in ("jiont_left_wheel","joint_right_wheel")]
        self.touch_ids=[np.array([int(self.m.sensor_adr[j]) for j in range(self.m.nsensor)
                        if self.m.sensor(j).name.startswith(s+"_")]) for s in ("left","right")]
        self.prox_ids=self.m.sensor_adr[[i for i in range(self.m.nsensor)
                                        if self.m.sensor(i).name.startswith("prox_")]]
        self.near_ids=[np.array([self.m.sensor_adr[i] for i in range(self.m.nsensor)
                               if self.m.sensor(i).name.startswith(f"prox_{side}_lower_outside")])
                       for side in ("left","right")]
        self.seeds=[[-.7,-2.5,.38,-2.0],[.7,-2.5,.38,-1.15]]
        self.open=self.pose(.32,-.445,.60,0,self.seeds)
        self.substeps=round(DT/self.m.opt.timestep)

    def reset(self,dx=0.,dy=0.,yaw=0.):
        mj.mj_resetData(self.m,self.d)
        a=self.boxadr
        self.d.qpos[a:a+2]=[dx,-2+dy]
        self.d.qpos[a+3:a+7]=[np.cos(yaw/2),0,0,np.sin(yaw/2)]
        mj.mj_forward(self.m,self.d)

    def pose(self,halfwidth,y,z,x,seeds):
        return np.array([ik.solve(np.array([x+ik.sign*halfwidth,y,z]),s)[0]
                         for ik,s in zip(self.iks,seeds)])

    def relative_box(self):
        d=self.d
        return d.xmat[self.base].reshape(3,3).T@(d.xpos[self.box]-d.xpos[self.base])

    def step(self,q,speed=0.,turn=0.,hook=None):
        self.d.ctrl[self.arms]=q
        self.d.ctrl[self.wheels]=[-(speed-turn*.148)/.0845,(speed+turn*.148)/.0845]
        if getattr(self,"before_step",None):self.before_step(self,speed,turn)
        mj.mj_step(self.m,self.d,nstep=self.substeps)
        if self.d.warning.number.any() or not np.isfinite(self.d.qpos).all():
            raise RuntimeError("MuJoCo numerical warning during rollout")
        if hook:hook(self)

    def approach(self,hook=None):
        for i in range(round(16/DT)):
            b=self.relative_box()
            heading=np.arctan2(b[0],-b[1])
            speed=np.clip(1.65*(-b[1]-.52),0,.25)*max(0.,np.cos(heading))
            self.step(self.open*ramp(i*DT/3.0),speed,np.clip(2.2*heading,-.7,.7),hook)
            if i*DT>4 and abs(b[1]+.52)<.012 and abs(heading)<.04:break
        for _ in range(12):self.step(self.open,hook=hook)

    def metrics(self):
        d=self.d
        rot=d.xmat[self.box].reshape(3,3)
        bottom=float(d.xpos[self.box,2]-abs(rot[2])@self.m.geom_size[self.boxgeom])
        sides=set(); floor=False; forces=np.zeros(2)
        for c in d.contact:
            a,b=c.geom
            if a!=self.boxgeom and b!=self.boxgeom:continue
            other=int(a if b==self.boxgeom else b)
            if c.efc_address>=0 and d.efc_force[c.efc_address]>1e-5:
                sides.add(self.gside[other]); floor|=other==self.floor
                if self.gside[other]:
                    forces[int(self.gside[other]<0)]+=d.efc_force[c.efc_address]
        bilateral=1 in sides and -1 in sides
        return bottom,bilateral,floor,float(rot[2,2]),forces

    def grasp(self,params,hook=None,debug=False):
        # A sampled action sets residual closure, fore/aft lift offset and
        # additional closure during lift. Joint servo outputs come from IK.
        squeeze,shift,extra=np.asarray(params,dtype=float)
        x,y,_=self.relative_box()
        y+=.075
        current=self.open
        closed=self.pose(.20-squeeze,y,.60,x,current)
        lift=[closed]
        for u in (.25,.50,.75,1.):
            lift.append(self.pose(.20-squeeze-u*extra,y+shift*u,.60+.16*u,x,lift[-1]))
        trace=[]; dwell=0.; maxdwell=0.; near_count=touch_count=0
        near_confirmed=False; lift_start=None
        for i in range(round(4.4/DT)):
            t=i*DT
            if not near_confirmed:
                sides=[self.d.sensordata[ids] for ids in self.near_ids]
                near_count=near_count+1 if all(np.any((r>=0)&(r<=.08)) for r in sides) else 0
                near_confirmed=near_count>=2
            firm=all(self.d.sensordata[ids].sum()>.10 for ids in self.touch_ids)
            touch_count=touch_count+1 if near_confirmed and firm else 0
            if lift_start is None and t>=1.2 and touch_count>=3:lift_start=t
            if lift_start is None:
                q=current+(closed-current)*ramp(t/.95)
            else:
                s=ramp((t-lift_start)/1.65)*4
                ind=min(3,int(s))
                q=lift[ind]+(s-ind)*(lift[ind+1]-lift[ind])
            self.step(q,hook=hook)
            h,bi,floor,up,normal=self.metrics()
            skin=[self.d.sensordata[ids].sum() for ids in self.touch_ids]
            good=lift_start is not None and h>=HEIGHT and bi and min(skin)>.10 and not floor and up>np.cos(np.deg2rad(20))
            dwell=dwell+DT if good else 0.
            maxdwell=max(maxdwell,dwell)
            trace.append((h,bi,floor,up,max(normal),min(skin)))
            if debug and i%10==0:
                print(round(t,2),np.round(self.d.xpos[self.box],3),round(h,3),bi,floor,round(up,3),flush=True)
        a=np.array(trace); end=a[-round(HOLD_S/DT):]
        success=dwell>=HOLD_S-1e-8
        score=float(12*np.mean(np.clip(end[:,0],-.1,.22))+1.4*np.mean(end[:,1])
                    +np.mean(a[:,1])-.8*np.mean(1-end[:,3])+min(dwell,1)+2*success
                    +.6*np.mean(end[:,5]>.10)-.012*np.mean(a[:,4])-.001*np.max(a[:,4]))
        return dict(success=bool(success),reward=score,final_bottom_m=float(a[-1,0]),
                    max_bottom_m=float(a[:,0].max()),final_bilateral=bool(a[-1,1]),
                    final_hold_s=round(dwell,3),max_hold_s=round(maxdwell,3),
                    peak_side_force_N=float(a[:,4].max()),hold_mean_side_force_N=float(end[:,4].mean()),
                    bilateral_skin_fraction=float(np.mean(end[:,5]>.10)),
                    proximity_confirmed=bool(near_confirmed),lift_start_s=lift_start)

    def snapshot(self):
        kind=mj.mjtState.mjSTATE_INTEGRATION
        state=np.empty(mj.mj_stateSize(self.m,kind))
        mj.mj_getState(self.m,self.d,state,kind)
        return state

    def restore(self,state):
        mj.mj_setState(self.m,self.d,state,mj.mjtState.mjSTATE_INTEGRATION)
        mj.mj_forward(self.m,self.d)
