"""V8.3 CPU regression tests. Run without launching a simulator."""
import unittest
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch
from plant import pad_distance, objects, transform, box_rotation, site_motion
from teacher import paired_features, score, Teacher, OBS, load_credit, surface_credit, path_loss
from train import gae, update, bootstrap_timeout
from metrics8 import motion, acceptance
from compare import by_start
from sweep import profiles
from explore import correlate,history_terms,conditional


def fixture(kind='sphere'):
    # Ideal three lanes. Fresh pressure once every 50 ms. Object supported.
    size=np.tile([.432,.432,.432],(3,1)).astype('f')
    z=.55 if kind=='sphere' else .216
    start=np.array([[0,-.51,z+.0001]]*3,dtype='f')
    goal=start.copy()
    goal[:,2]=z
    pose=np.zeros((200,3,7),dtype='f')
    pose[:,:,:3]=goal
    pose[:,:,3]=1
    pad=np.ones((200,3,2),dtype='f')
    pad[:5]=0
    taxels=np.zeros((200,3,2,7,16),dtype='f')
    taxels[:,:,:,0,0]=pad
    p=np.zeros((200,3),dtype='f')
    fresh=np.tile(((np.arange(1,201)*2)%5<2)[:,None],(1,3))
    return dict(qobj=pose,initial=pose[0].copy(),size=size,template=np.zeros((3,128,3),'f'),
                start=start,goal=goal,fresh=fresh,pad=pad,force=pad,taxels=taxels,
                clearance=p,ground=p==0,initial_gap=np.ones((3,2),'f')*.01,
                gap=pad*0,shell=pad*0,other=p,hit=p>0,off=p>0,height=pose[:,:,2],
                impulse=np.zeros((200,3,9,2),'f'),move=pose[:,:,:3]-start,
                velocity=np.zeros((200,3,6),'f'),delta=np.zeros((200,3,12),'f'),err=pose[:,:,:3]-goal)


class TeacherTests(unittest.TestCase):
    def test_signed_pad_gap(self):
        size=torch.tensor([[.4,.4,.4]])
        points=torch.tensor([[[.2045,0.,0.],[.206,0.,0.],[.2,0.,0.]]])
        for k in ('box','sphere','cylinder'):
            g=pad_distance(k,points,size)
            torch.testing.assert_close(g,torch.tensor([[0.,.0015,-.0045]]))

    def test_point_encoder(self):
        torch.manual_seed(1)
        a=torch.rand(5,128,3)*.3
        d=torch.rand(5,1,3)*.02
        x=paired_features(a,a+d)
        idx=torch.randperm(128)
        torch.testing.assert_close(paired_features(a[:,idx],(a+d)[:,idx]),x)
        torch.testing.assert_close(x[:,:3],d[:,0]*100)
        self.assertTrue(x[:,3:6].abs().max()<2e-5)
        self.assertFalse(torch.allclose(x,paired_features(a,(a+d)[:,idx])))

    def test_support_and_loss(self):
        d=fixture()
        a=acceptance(d,'sphere')
        self.assertFalse(a['raised'].any())
        self.assertFalse(a['drop'].any())
        self.assertTrue(a['long'].all() and a['success'].all())
        # A roll off the platform is not a loss after a lift.
        d['qobj'][25,0,2]-=.1
        d['clearance'][25,0]=-.1
        d['qobj'][25,1,2]+=.01
        d['clearance'][25,1]=.01
        d['ground'][25,1]=False
        d['hit'][60,2]=True
        a=acceptance(d,'sphere')
        np.testing.assert_array_equal(a['drop'],[False,True,False])
        self.assertFalse(a['stable'].any())

    def test_lift_requires_bottom_clearance(self):
        d=fixture('box')
        d['goal'][:,2]+=.01
        # Level lift, tip until the centre is close, and lose support only at the very end.
        d['qobj'][10:,0,2]+=.01
        d['ground'][10:,0]=False
        a=.036
        d['qobj'][10:,1,2]+=.216*(np.cos(a)+np.sin(a)-1.)
        d['qobj'][10:,1,3:]=[np.cos(a/2),np.sin(a/2),0.,0.]
        d['qobj'][-49:,2,2]+=.01
        d['ground'][-49:,2]=False
        d['clearance']=motion(d,'box')[2]
        out=acceptance(d,'box')
        self.assertTrue(out['within5'][1])
        np.testing.assert_array_equal(out['supported'],[True,False,False])
        np.testing.assert_array_equal(out['success'],[True,False,False])

    def test_matched_profiles(self):
        config=profiles(Path(__file__).with_name('profiles82.json'))
        self.assertEqual(set(config),{'moderate','strong'})
        self.assertEqual(len({v['goal_weight'] for v in config.values()}),1)
        self.assertEqual(len({v['load_weight'] for v in config.values()}),2)
        scores=np.arange(12)
        np.testing.assert_array_equal(by_start(scores,True),[4,5])
        np.testing.assert_array_equal(by_start(scores,False),scores)

    def test_symmetry(self):
        d=fixture('cylinder')
        d['qobj'][3:,:,3:]=[.70710678,0.,0.,.70710678]
        for k in ['cylinder','sphere']:
            ang,err,_=motion(d,k)
            self.assertLess(ang.max(),1e-5)
            self.assertLess(err.max(),1e-5)
        self.assertGreater(motion(d,'box')[0].max(),1.)
        d['qobj'][3:,:,3:]=[.70710678,.70710678,0.,0.]
        self.assertGreater(motion(d,'cylinder')[0].max(),1.)

    def test_weight_credit(self):
        a=SimpleNamespace(offset=torch.tensor([[0.,0.,.01],[0.,0.,.01],[.01,0.,0.]]),
                          mass=torch.tensor([.2,.4,.2]))
        both=torch.ones((4,3),dtype=torch.bool)
        both[3]=False
        up=torch.zeros((4,3,2))
        up[1:]=a.mass[:,None]*9.81/2
        d=dict(pad_up_N=up,pad=torch.ones_like(up)*8.,clearance=torch.zeros((4,3)))
        d['clearance'][2:]=.01
        credit=load_credit(d,a,both)
        torch.testing.assert_close(credit[:,0],credit[:,1])
        torch.testing.assert_close(credit[:,0],torch.tensor([.2,1.75,2.45,0.]))
        self.assertTrue((credit[:,2]==0.).all())
        up[2,:,1]*=-1
        self.assertLess(load_credit(d,a,both)[2,0],credit[2,0])

    def test_path(self):
        goals=torch.tensor([[0.,0.,.01],[0.,0.,0.],[.01,0.,0.]])
        err=torch.stack((-goals,-goals*.5,torch.zeros_like(goals),goals))
        err[-1,1,0]=.01
        penalty=path_loss(err,goals)
        torch.testing.assert_close(penalty[:3],torch.zeros(3,3))
        self.assertTrue((penalty[3]>.7).all())
        err[1,0,1]=.02
        self.assertGreater(float(path_loss(err,goals)[1,0]),.95)
        self.assertEqual(len(profiles(Path(__file__).with_name('profiles83.json'))),2)

    def test_surface_credit(self):
        prev=torch.rand(5,224,3)
        dist=torch.rand(5,2,112)
        torch.testing.assert_close(site_motion(prev,prev,dist),torch.zeros(5,2,3))
        dist[:,:,30]=-.002
        now=prev.clone()
        now[:,[30,142],2]+=.0002
        delta=site_motion(prev,now,dist)
        self.assertTrue((delta[:,:,2]>.00019).all())
        err=torch.zeros(5,1,3)
        err[:,0,2]=-.01
        err[-1]=0
        both=torch.ones(5,1,dtype=torch.bool)
        both[1]=False
        d=dict(pad_delta=delta[:,None],pad=torch.ones(5,1,2),err=err)
        val=surface_credit(d,both)
        self.assertTrue((val[[0,1,2,4]]==0).all())
        self.assertGreater(float(val[3,0]),0.)
        d['pad_delta'][3,0,0,2]*=-1
        self.assertLess(float(surface_credit(d,both)[3,0]),0.)

    def test_terminal(self):
        d=fixture()
        d['hit'][80,0]=True
        d['pad_up_N']=np.ones_like(d['pad'])*.981
        offset=torch.zeros(3,3)
        offset[:,2]=.01
        a=SimpleNamespace(kind='sphere',R0=torch.eye(3).repeat(3,1,1),
                          offset=offset,mass=torch.ones(3)*.2,initial_free=torch.ones(3,dtype=torch.bool),
                          first_gap=torch.tensor(d['initial_gap']))
        r,alive,s=score({k:torch.tensor(x) for k,x in d.items()},a,1.)
        self.assertEqual(s['stable'].tolist(),[False,True,True])
        torch.testing.assert_close(s['z_share'],torch.tensor([0.,1.,1.]))
        self.assertFalse(s['z_success'].any())
        self.assertTrue((r[81:,0]==0).all())
        self.assertEqual(alive[:,0].sum(),81)
        self.assertEqual(r[80,0],-1.5)

    def test_timeout_is_not_failure(self):
        reward=torch.tensor([[2.,3.,4.],[3.,-1.,0.]])
        terminal=torch.tensor([False,True,True])
        value=torch.tensor([10.,30.,40.])
        alive=torch.tensor([[True,True,True],[True,True,False]])
        r=bootstrap_timeout(reward,terminal,value,.9)
        torch.testing.assert_close(r[-1],torch.tensor([12.,-1.,0.]))
        torch.testing.assert_close(reward[-1],torch.tensor([3.,-1.,0.]))
        out=gae(torch.zeros_like(r),r,alive,.9,1.)
        torch.testing.assert_close(out[0],torch.tensor([12.8,2.1,4.]))

    def test_gae_isolated(self):
        alive=torch.tensor([[1,1,1],[1,1,1],[0,1,1]],dtype=torch.bool)
        r=torch.tensor([[1.,0.,0.],[2.,0.,0.],[9.,1.,0.]])
        v=torch.zeros_like(r)
        v[-1,0]=5.
        adv=gae(v,r,alive,1.,1.)
        torch.testing.assert_close(adv,torch.tensor([[3.,1.,0.],[2.,1.,0.],[0.,1.,0.]]))

    def test_conditional_ppo(self):
        # Compare conditional densities with a full correlated Gaussian over time.
        torch.manual_seed(833)
        rho,sigma=.82,.09
        shape=(8,6,3)
        x=torch.randn(*shape,dtype=torch.float64)
        white=torch.randn_like(x)
        u=x+sigma*correlate(white,rho)
        ids=torch.arange(8*6)
        px,pu,a,sd,_=history_terms(x,u,ids,rho,sigma)
        mu=conditional(x.flatten(0,1),px,pu,a)
        innovation=(u.flatten(0,1)-mu)/sd
        torch.testing.assert_close(innovation,white.flatten(0,1))
        torch.testing.assert_close(px[6:],x[:-1].flatten(0,1))
        changed=x*.9
        alt=conditional(changed.flatten(0,1),px*.9,pu,a)
        ratio=(innovation.square()-((u.flatten(0,1)-alt)/sd).square()).sum()/2
        t=torch.arange(len(x),dtype=x.dtype)
        covariance=sigma**2*rho**abs(t[:,None]-t[None])
        mvn=torch.distributions.MultivariateNormal(torch.zeros_like(t),covariance)
        reference=mvn.log_prob((u-changed).movedim(0,-1))-mvn.log_prob((u-x).movedim(0,-1))
        torch.testing.assert_close(ratio,reference.sum())
        torch.testing.assert_close(correlate(white,0.),white)
        with self.assertRaises(ValueError):
            correlate(white,1.)

    def test_one_joint_update(self):
        torch.manual_seed(1)
        net=Teacher()
        hp=dict(length=10,n=12,epochs=1,batch=512,max_kl=.03,lr=.0001,gamma=.97,lam=.95)
        ao=torch.optim.Adam(net.actor.parameters(),lr=hp['lr'])
        vo=torch.optim.Adam(net.critic.parameters(),lr=.001)
        batches={}
        with torch.no_grad():
            for k in ('box','cylinder','sphere'):
                x=torch.randn(10,12,OBS)
                mu,v=net(x)
                batches[k]=(x,mu+.1*torch.randn_like(mu),mu,v,torch.randn_like(v),torch.ones_like(v,dtype=torch.bool))
        info=update(net,ao,vo,batches,.1,hp)
        self.assertEqual(info['sources'],[120]*3)
        self.assertEqual(info['actor_steps'],1)
        hp.update(rho=.75)
        for x,u,mu,v,r,alive in batches.values():
            alive[-4:,0]=False
        info=update(net,ao,vo,batches,.1,hp)
        self.assertEqual(info['sources'],[116]*3)
        self.assertGreaterEqual(info['kl'],0.)
        batches.pop('sphere')
        with self.assertRaises(AssertionError):
            update(net,ao,vo,batches,.1,hp)


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
