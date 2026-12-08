"""Position a patch of forearm skin, using the first four joints of each arm."""
import mujoco as mj
import numpy as np


class ForearmIK:
    def __init__(self, model, side, patch="lower_inside_1_s0"):
        self.m = model
        self.d = mj.MjData(model)
        self.sign = 1 if side == "left" else -1
        self.name = side[0]+"_link4"
        self.body = model.body(self.name).id
        joints=[model.joint(f"{side[0]}_joint{i}") for i in range(1,5)]
        self.qadr=np.array([int(j.qposadr[0]) for j in joints])
        self.dofs=np.array([int(j.dofadr[0]) for j in joints])
        self.limits=np.array([j.range for j in joints])
        mj.mj_forward(model,self.d)
        ids=[model.site(f"{side}_{patch}_c{i:02}").id for i in (6,7,10,11)]
        rot=self.d.body(self.name).xmat.reshape(3,3)
        self.local=rot.T@(self.d.site_xpos[ids].mean(0)-self.d.xpos[self.body])
        normals=self.d.site_xmat[ids].reshape(-1,3,3)[:,:,2].mean(0)
        self.normal=rot.T@(normals/np.linalg.norm(normals))
        self.jp=np.zeros((3,model.nv)); self.jr=self.jp.copy()

    def solve(self,target,seed,steps=50):
        """Targets are in the nominal robot frame with z measured from the floor."""
        m,d=self.m,self.d
        q=np.array(seed,dtype=float)
        goal_normal=np.array([-self.sign,0.,0.])
        for _ in range(steps):
            d.qpos[self.qadr]=q
            mj.mj_kinematics(m,d); mj.mj_comPos(m,d)
            rot=d.xmat[self.body].reshape(3,3)
            p=d.xpos[self.body]+rot@self.local
            n=rot@self.normal
            mj.mj_jac(m,d,self.jp,self.jr,p,self.body)
            jp=self.jp[:,self.dofs]; jn=np.cross(self.jr[:,self.dofs].T,n).T
            J=np.vstack((jp,.07*jn))
            error=np.r_[target-p,.07*(goal_normal-n)]
            delta=np.linalg.solve(J.T@J+.00012*np.eye(4),J.T@error)
            if np.linalg.norm(delta)<.00012:break
            q=np.clip(q+np.clip(delta,-.17,.17),self.limits[:,0]+.04,self.limits[:,1]-.04)
        return q, np.linalg.norm(p-target),n@goal_normal
