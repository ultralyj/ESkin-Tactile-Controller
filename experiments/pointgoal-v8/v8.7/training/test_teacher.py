"""V8.7 CPU regression tests. Run without launching a simulator."""
import unittest
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch
from plant import pad_distance, objects, transform, box_rotation, site_motion,compression_center
from plant import sample_pose_targets
from teacher import paired_features, score, Teacher, OBS, load_credit, surface_credit, path_loss, opposite_touch
from train import gae, update, bootstrap_timeout
from metrics8 import motion, acceptance
from compare import by_start,sustained
from sweep import profiles,quality
from response import gain
from bench import plan,SCENARIOS
from explore import correlate,history_terms,conditional,matched_std
from teacher import EXTENDED, compatible_weights, extra_inputs, traction_credit,coverage,alignment_credit,angular_sq
from export import PointTeacher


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
        np.testing.assert_array_equal(by_start(scores,False,True),np.arange(3,9))
        rows=profiles(Path(__file__).with_name('profiles87.json'))
        self.assertGreater(rows['pose'].pop('rotation_weight'),rows['cloud'].pop('rotation_weight'))
        self.assertEqual(rows['pose'],rows['cloud'])
        self.assertEqual(rows['cloud'],profiles(Path(__file__).with_name('profiles85.json'))['traction'])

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

    def test_turn_sampling(self):
        torch.manual_seed(870)
        n=48
        origin=torch.zeros(n)
        yaw=(torch.rand(n//2)-.5).repeat(2)*.12
        initial=box_rotation(origin,origin,yaw)
        for kind in ('box','cylinder','sphere'):
            size=torch.tensor([[.432,.432,.65 if kind=='cylinder' else .432]]).repeat(n,1)
            u=(torch.rand(n//2,12)*2-1).repeat(2,1)
            u[:,11]=torch.linspace(-1,1,n)
            params=[kind,size,initial,u,torch.arange(n),n]
            shift,rotation,angles=sample_pose_targets(*params,'turn',.01,.048)
            torch.testing.assert_close(angles[:n//2],-angles[n//2:])
            height=objects.support_height(kind,size,rotation)
            torch.testing.assert_close(height,size[:,2]/2+shift[:,2])
            if kind=='sphere':
                torch.testing.assert_close(shift[:,1].abs(),torch.ones(n)*.01)
                self.assertFalse(angles.count_nonzero())
            else:
                self.assertTrue((angles.abs()>.047).all())
                self.assertEqual(float(shift[:,:2].abs().sum()),0.)
            shift,rotation,angles=sample_pose_targets(*params,'diverse',.01,.048)
            self.assertTrue((shift[:,2]>.009).any())
            self.assertTrue((shift.norm(dim=1)==0).any())
            self.assertTrue((shift[:,:2].norm(dim=1)>.01).any())
            self.assertEqual(bool(angles.count_nonzero()),kind!='sphere')
            if kind=='cylinder':
                mask=angles!=0
                torch.testing.assert_close(objects.support_height(kind,size,rotation)[mask],
                                           size[mask,2]/2+shift[mask,2])

    def test_target_pose_is_scored_against_command(self):
        torch.manual_seed(871)
        for kind in ('box','cylinder'):
            d=fixture(kind)
            zero=torch.zeros(3)
            angle=torch.tensor([.048,-.048,.048])
            args=(zero,zero,angle) if kind=='box' else (angle,zero,zero)
            initial=torch.eye(3).repeat(3,1,1)
            rotation=box_rotation(*args)
            size=torch.tensor(d['size'])
            local=torch.randn(3,64,3)*.12
            template=torch.cat((local,-local),1)
            start=torch.tensor(d['goal'])
            goal=start.clone()
            goal[:,2]=objects.support_height(kind,size,rotation)
            d.update(goal=goal.numpy(),turn_target=angle.numpy(),target_rotation=rotation.numpy(),
                     template=template.numpy(),goal_cloud=transform(template,goal,rotation).numpy(),
                     start_cloud=transform(template,start,initial).numpy())
            # Correct rotation, wrong sign, and standstill at the old orientation.
            d['qobj'][5:,:2,3:]=objects.quaternion(*args)[0].numpy()
            d['qobj'][5:,:2,:3]=d['goal'][:2]
            d['clearance']=motion(d,kind)[2]
            got=acceptance(d,kind)
            self.assertEqual(got['active'].tolist(),[True,True,True])
            self.assertEqual(got['success'].tolist(),[True,False,False])
            self.assertEqual(got['turn_strict'].tolist(),[True,False,False])
            self.assertGreater(got['angle_deg'][1],5.)
            self.assertFalse(got['supported'].any())
            info=SimpleNamespace(kind=kind,goal_R=rotation,R0=initial,size=size,template=template,
                                 lift_m=zero,offset=goal-start,mass=zero+.2)
            cost=angular_sq(info,rotation.transpose(1,2)[None])
            self.assertLess(float(cost.max()),1e-7)
            self.assertGreater(float(angular_sq(info,initial[None]).min()),1.e-5)
            sample=dict(pad_up_N=torch.full((2,3,2),1.),pad=torch.ones(2,3,2),clearance=torch.ones(2,3))
            self.assertEqual(float(load_credit(sample,info,torch.ones(2,3,dtype=torch.bool)).sum()),0.)
            info.pose_task=True
            info.turn_target=angle
            info.initial_free=torch.ones(3,dtype=torch.bool)
            info.first_gap=torch.from_numpy(d['initial_gap'])
            d['err']=d['qobj'][:,:,:3]-d['goal'][None]
            d['pad_up_N']=d['pad']*.981
            rows={k:torch.tensor(x) for k,x in d.items()}
            r,_,stats=score(rows,info,1.,load_weight=2.,rotation_weight=1.2)
            self.assertFalse(stats['z_goal'].any())
            self.assertTrue(stats['turn_goal'].all())
            self.assertTrue(torch.isfinite(r).all())
            self.assertGreater(float(r[-1,0]),float(r[-1,2]))
            self.assertEqual(stats['turn_success'].tolist(),[True,False,False])
            d['goal_cloud'][0,2,2]+=.005
            with self.assertRaises(AssertionError):
                acceptance(d,kind)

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

    def test_traction_shaping(self):
        a=SimpleNamespace(offset=torch.tensor([[0.,0.,.01],[.01,0.,0.],[0.,0.,.01]]))
        both=torch.ones(7,3,dtype=torch.bool)
        both[2,2]=False
        d=dict(pad_delta=torch.zeros(7,3,2,3),pad=torch.ones(7,3,2)*8.,
               ground=torch.ones(7,3,dtype=torch.bool),err=torch.zeros(7,3,3),
               clearance=torch.zeros(7,3))
        d['pad_delta'][2:,...,2]=.0002
        d['pad_delta'][3,:,0,2]=-.0002
        d['err'][:4,:,2]=-.01
        d['clearance'][5:]=.009
        d['ground'][6]=False
        r=traction_credit(d,a,both,torch.ones(7,3))
        self.assertTrue((r[0]==0).all() and (r[:,1]==0).all())
        self.assertEqual(float(r[2:4,2].abs().sum()),0.)
        self.assertGreater(r[2,0],r[1,0])
        self.assertEqual(float(r[1,0]),0.)
        self.assertLess(r[3,0],r[1,0])
        self.assertEqual(float(r[4:6].sum()),0.)
        self.assertGreater(r[6,0],r[2,0])
        self.assertTrue(torch.isfinite(r).all())
        opts=profiles(Path(__file__).with_name('profiles85.json'))
        self.assertGreater(opts['traction'].pop('traction_weight'),opts['load'].pop('traction_weight'))
        self.assertEqual(opts['load'],opts['traction'])

    def test_contact_midpoint(self):
        center=torch.tensor([[1.,-1.,.5],[0.,-1.,.5]])
        pads=torch.tensor([[[-.2,.01,.15],[-.2,.05,.25],[.2,.03,.2],[.2,.01,.1]]]).repeat(2,1,1)
        distances=torch.tensor([[[-.003,-.001],[-.001,.001]],[[.001,.0],[-.002,.0001]]])
        location,valid=compression_center(pads+center[:,None],distances,center)
        self.assertEqual(valid.tolist(),[True,False])
        torch.testing.assert_close(location[0],torch.tensor([0.,.025,.1875]))
        move=3.*torch.randn_like(center)
        x,y=compression_center(pads+move[:,None],distances,move)
        torch.testing.assert_close(x,location)
        self.assertEqual(y.tolist(),valid.tolist())

    def test_gravity_alignment(self):
        a=SimpleNamespace(offset=torch.tensor([[0.,0.,.01],[0.,.01,0.],[0.,0.,.01]]),
                          mass=torch.ones(3)*.2)
        d=dict(contact_mid=torch.zeros(7,3,3),contact_defined=torch.ones(7,3,dtype=torch.bool),
               pad=torch.ones(7,3,2)*4.,pad_up_N=torch.ones(7,3,2)*.9)
        d['contact_mid'][0,:,0]=.10
        d['contact_mid'][1,:,1]=-.10
        d['contact_mid'][2,:,2]=.23
        d['contact_defined'][4]=False
        d['pad_up_N'][5]=0.
        both=torch.ones(7,3,dtype=torch.bool)
        both[:,2]=False
        v=alignment_credit(d,a,both)
        self.assertEqual(float(v[:,1:].sum()),0.)
        self.assertEqual(float(v[4].sum()),0.)
        self.assertLess(v[5,0],v[6,0])
        self.assertLess(v[0,0],v[2,0])
        torch.testing.assert_close(v[0],v[1])
        torch.testing.assert_close(v[2],v[3])
        rows=profiles(Path(__file__).with_name('profiles86.json'))
        self.assertGreater(rows['centered'].pop('alignment_weight'),rows['reference'].pop('alignment_weight'))
        self.assertEqual(rows['centered'],rows['reference'])
        self.assertEqual(rows['reference'],profiles(Path(__file__).with_name('profiles85.json'))['traction'])

    def test_exploration_probe(self):
        samples=25
        delta=np.abs(np.arange(samples)[:,None]-np.arange(samples)[None])
        baseline=(.8**delta).sum()*.045**2
        for rho in (0.,.8,.90,.95):
            adjusted=matched_std(.045,.8,rho,samples)
            self.assertAlmostEqual(baseline,(rho**delta).sum()*adjusted**2)
        motion=torch.ones(15,4,2,3)*.0002
        motion[4,1,1,2]=-.0002
        motion[7,2,1,2]=-.0002
        d=dict(pad_delta=motion,pad=torch.ones(15,4,2)*6,pad_up_N=torch.ones(15,4,2))
        d['pad'][9:,1,0]=4.
        valid=torch.ones(15,4,dtype=torch.bool)
        valid[14:,0]=False
        valid[5:,1]=False
        out=coverage(d,valid,torch.tensor([True,True,True,False]),torch.ones(4)*.2)
        self.assertEqual(out['z_motion_run'].tolist(),[14.,4.,7.,0.])
        self.assertEqual(out['z_support_run'].tolist(),[14.,5.,15.,0.])
        self.assertEqual(out['z_work10'].tolist(),[True,False,False,False])
        mask=(motion[...,2]>=.0001).all(-1)&(d['pad']>5.).all(-1)&valid
        np.testing.assert_array_equal(sustained(mask.numpy())[:3],out['z_motion_run'][:3].numpy())

    def test_depth_cost_and_vertical_diagnostics(self):
        d=fixture()
        d['gap'][50,1,0]=-.0045
        d['pad_up_N']=d['pad']*.981
        d['pad_delta']=np.zeros((200,3,2,3),'f')
        offset=torch.zeros(3,3)
        offset[:2,2]=.01
        a=SimpleNamespace(kind='sphere',R0=torch.eye(3).repeat(3,1,1),
                          offset=offset,mass=torch.ones(3)*.2,initial_free=torch.ones(3,dtype=torch.bool),
                          first_gap=torch.tensor(d['initial_gap']))
        rows={k:torch.tensor(x) for k,x in d.items()}
        r,alive,s=score(rows,a,1.,depth_weight=1.)
        base,_,_=score(rows,a,1.)
        self.assertAlmostEqual(float((base-r)[50,1]),1.,places=5)
        self.assertAlmostEqual(float((base-r).sum()),1.,places=5)
        self.assertTrue(alive.all())
        self.assertFalse(s['z_unloaded'].any())
        self.assertFalse(s['z_peak'].any())
        torch.testing.assert_close(s['z_depth_mm'],torch.tensor([0.,4.5,0.]))
        torch.testing.assert_close(s['z_pressure'],torch.tensor([1.,1.,0.]))

    def test_matched_opposite_touch(self):
        ids=torch.arange(30).reshape(30,1)
        paired=opposite_touch(ids)
        torch.testing.assert_close(ids,opposite_touch(paired))
        torch.testing.assert_close(ids%5,paired%5)
        torch.testing.assert_close((ids//5)^1,paired//5)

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

    def test_feature_expansion(self):
        torch.manual_seed(84)
        a=Teacher()
        b=Teacher(EXTENDED)
        b.load_state_dict(compatible_weights(a.state_dict(),EXTENDED))
        x=torch.randn(40,EXTENDED)
        for expected,got in zip(a(x[:,:OBS]),b(x)):
            torch.testing.assert_close(expected,got)
        for p in (b.actor,b.critic):
            self.assertEqual(int(p[0].weight[:,OBS:].count_nonzero()),0)
        profiles84=profiles(Path(__file__).with_name('profiles84.json'))
        self.assertFalse(profiles84['base'].pop('extra'))
        self.assertTrue(profiles84['extended'].pop('extra'))
        self.assertEqual(profiles84['base'],profiles84['extended'])

    def test_privileged_and_portable(self):
        torch.manual_seed(104)
        n=5
        origin=torch.rand(n,128,3)*.3
        goal=origin+.005
        loads=torch.rand(n,2)
        measured=torch.zeros(n,2,2,2)
        measured[:,0,:,1]=loads*.020
        mass=.17+torch.rand(n)*.06
        a=SimpleNamespace(start_cloud=origin,pad_delta=torch.randn(n,2,3)*.0004,
                          midpoint=torch.randn(n,3)*.12,clearance=torch.randn(n)*.001,
                          p=SimpleNamespace(armor=SimpleNamespace(split=measured)),mass=mass)
        cols=extra_inputs(a,goal,'normal')
        torch.testing.assert_close(cols[:,:3],torch.full((n,3),.5))
        torch.testing.assert_close(cols[:,-2:],loads*2/(9.81*mass[:,None]))
        self.assertTrue((extra_inputs(a,goal,'no_load')[:,-2:]==0).all())
        self.assertTrue((extra_inputs(a,goal,'no_geom')[:,3:13]==0).all())
        for width,enabled in [(OBS,False),(EXTENDED,False),(EXTENDED,True)]:
            net=Teacher(width)
            portable=torch.jit.script(PointTeacher(net.state_dict(),np.zeros(12,'f'),.006,enabled))
            arm=torch.zeros(n,12)
            side=torch.zeros(n,2)
            neutral=torch.zeros(n,OBS-12)
            args=[origin,goal,arm,arm,arm,arm,torch.zeros(n,6),side,side,torch.zeros(n,2,7,16),side]
            if enabled:
                args += [origin,a.pad_delta,a.midpoint,a.clearance[:,None],mass[:,None],loads]
            raw=torch.cat((paired_features(origin,goal),neutral),1)
            if width==EXTENDED:
                raw=torch.cat((raw,cols if enabled else 0*cols),1)
            expected=.006*net.actor(raw.clamp(-5,5)).tanh()
            torch.testing.assert_close(portable(*args),expected,atol=1e-8,rtol=1e-5)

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

    def test_selection_uses_physics(self):
        ref=dict(stable=96,success=80,n=96,lost=0,bilateral=1.,gap_mm=0.,
                 err_mm=3.,cloud_mm=3.,peak_N=10.,z_success=0,z_goal=16,
                 z_air=0,z_share=.5,x_success=32,x_goal=32,y_success=32,y_goal=32)
        def q(**opts):
            return quality(dict(box=ref,cylinder=ref,sphere=dict(ref,**opts)))
        self.assertEqual(q(),q(reward=1e9,lifted=16,drop=16,z_peak=16))
        self.assertGreater(q(),q(lost=1,stable=95))
        self.assertLess(q(),q(z_success=1,z_air=1,success=81))
        self.assertLess(q(),q(z_share=.7))
        self.assertLess(q(peak_N=24.),q())

    def test_bench_scenario_isolation(self):
        args=SimpleNamespace(cases=list(SCENARIOS),n=12,out=Path('out'),checkpoint=Path('ck.pt'),
                             seed=900000,save='all',normal_only=False)
        items={q.out.name:q for q in plan(args)}
        self.assertEqual(len(set(s for q in items.values() for s in range(q.seed,q.seed+3))),3*len(items))
        self.assertEqual(items['late'].delay_steps,50)
        self.assertEqual(items['contact1kg'].mass_kg,1.)
        self.assertEqual(items['ring'].distance,.010)
        self.assertEqual(items['farther'].distance,.015)
        args.normal_only=True
        args.cases=['late']
        self.assertEqual(plan(args)[0].seed,items['late'].seed)
        self.assertEqual(plan(args)[0].modes,['normal'])
        args.cases=['axes','axes']
        with self.assertRaises(ValueError):
            plan(args)

    def test_fit_response(self):
        xy=np.array([[10.,0.],[-10.,0.],[0.,10.],[0.,-10.]])
        matrix=np.array([[.9,-.1],[.03,.85]])
        result=gain(xy,xy@matrix.T+np.array([1.,-2.]))
        np.testing.assert_allclose(result['gain_xy'],matrix)
        np.testing.assert_allclose(result['bias_xy_mm'],[1.,-2.])
        self.assertLess(result['residual_rms_mm'],1e-6)
        with self.assertRaises(ValueError):
            gain(xy[:2],xy[:2])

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
