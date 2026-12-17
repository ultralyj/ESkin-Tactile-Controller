"""V8.8 shared PPO plant, independent free rigid bodies and real Warp taxels."""
from contextlib import contextmanager
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
import torch
import warp as wp
from mujoco_warp._src import collision_convex

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'sim'
sys.path.insert(0, str(SOURCE))
import load46
from tacdex import armor, model, physics, objects
from tacdex.cloud import transform, box_rotation
from tacdex.grasp_contact import check_chassis

SPECS = {'box': (.4,.5,.7), 'cylinder': (.432,.432,.650), 'sphere': (.432,)*3}
KINDS = tuple(SPECS)
HOME = (-.586,-2.307,.100,-1.986,0.,0.,.586,-2.307,.100,-1.156,0.,0.)
READY = (-.55,-1.3,-1.,0.,0.,0.,.55,-1.3,-1.,0.,0.,0.)
SPANS=(0.,.05,.125,.25,.5,1.)
TABLE_M = .334
DT = .020


class Loads(load46.SplitLoads):
    """Latch non-pad object collisions, including unloaded penetrations."""
    def __init__(self, p):
        super().__init__(p)
        groups = armor.surface_groups(p.host)
        roles = [0 if g == 8 or (g < 2 and p.host.geom(i).name.startswith('pad_'))
                 else 3 for i,g in enumerate(groups)]
        self.roles = wp.array(roles, dtype=int)
        self.hit = wp.zeros(p.n, dtype=int)
        self.hit_t = wp.to_torch(self.hit)

    def substep(self):
        super().substep()
        p = self.p
        c = p.d.contact
        wp.launch(check_chassis,len(c.dist),[p.d.nacon,c.geom,c.worldid,c.dist,
                                              self.roles,p.geom,self.hit])


class WithPressure(Loads):
    """An optional read-only pressure measurement, never part of the actor input."""
    def __init__(self,p):
        super().__init__(p)
        from support import FloorPressure
        self.floor=FloorPressure(p)

    def substep(self):
        super().substep()
        self.floor.substep()


@contextmanager
def plant_build(kind,pressure=False):
    # Match sim70 contact stiffness, fixed base and round_objects_v1 support.
    def with_support(path):
        tree = ET.parse(path)
        # Preserve the lock43 reference layout without importing an old policy.
        if path.name == 'robot_tactile.xml':
            world = tree.find('worldbody')
            base = world.find("body[@name='base_link']")
            joint = base.find("freejoint[@name='mobile_base']")
            assert joint is not None and not base.findall('joint')
            base.remove(joint)
            frame = ET.Element('body',name='fixed_reference',pos=base.get('pos'),gravcomp='1')
            ET.SubElement(frame,'freejoint',name='reference_layout')
            ET.SubElement(frame,'inertial',pos='0 0 0',mass='1',diaginertia='1 1 1')
            world.insert(0,frame)
        if kind == 'sphere' and path.name == 'scene_tactile.xml':
            ET.SubElement(tree.find('worldbody'), 'geom', name='ball_table_v1',
                                type='box', size='.24 .19 .167', pos='0 -.57 .167')
        return tree
    build = physics.build_model
    def make(*args,**kwargs):
        m,rates = build(*args,**kwargs)
        ids = [i for i in range(m.ngeom)
               if m.geom(i).name.startswith(('pad_left_lower_','pad_right_lower_'))]
        assert len(ids) == 224 and m.opt.timestep == .002
        m.geom_solref[ids] = [.01,1.]
        return m,rates
    allocate = physics.mjw.make_data
    def data(*args,**kwargs):
        kwargs.update(nconmax=128, nccdmax=128, njmax=768)
        return allocate(*args,**kwargs)
    xml = SimpleNamespace(parse=with_support,SubElement=ET.SubElement,tostring=ET.tostring)
    # A zero-touch stress test exhausted the original 24-entry convex collision
    # workspace. Reserve more space during graph capture, keep all error checks.
    with patch.object(model,'ASSETS',SOURCE / 'assets'), \
            patch.object(model,'ET',xml), \
            patch.object(collision_convex,'MJ_MAX_EPAHORIZON',96), \
            patch.object(physics,'build_model',make), patch.object(armor,'ArmorLoads',WithPressure if pressure else Loads), \
            patch.object(physics.mjw,'make_data',data):
        yield


def compression_center(positions,distances,center):
    """Symmetric two-side midpoint using actual simulated compression as weights."""
    depth=(-distances).clamp_min(0)
    total=depth.sum(2)
    relative=positions.view(len(center),2,-1,3)-center[:,None,None]
    pair=(depth[...,None]*relative).sum(2)/total.clamp_min(1e-7)[...,None]
    return pair.mean(1),(total>.00001).all(1)


def near_center(positions,distances,center):
    """A smooth approximation to the two nearest skin regions, even in free space."""
    relative=positions.view(len(center),2,-1,3)-center[:,None,None]
    weights=torch.softmax(-distances/.0015,dim=2)
    return (weights[...,None]*relative).sum(2).mean(1)


def initial_joints(home,fraction):
    """Initial conditions only. No trajectory or waypoint is supplied after reset."""
    ready=home.new_tensor(READY)
    return (1.-fraction[:,None])*home+fraction[:,None]*ready


def pad_distance(kind, local, size):
    """Signed separation in metres from a 4.5 mm pad sphere to the solid."""
    half = size[:,None,:]*.5
    if kind == 'sphere':
        return local.norm(dim=-1)-half[...,0]-.0045
    if kind == 'cylinder':
        d = torch.stack((local[...,:2].norm(dim=-1)-half[...,0],
                         local[...,2].abs()-half[...,2]),-1)
    else:
        d = local.abs()-half
    return d.clamp_min(0).norm(dim=-1)+d.amax(-1).clamp_max(0)-.0045


def sample_pose_targets(kind,size,initial,u,lane,group_n,task,distance,turn_rad):
    """Generate physical target poses. No action or desired robot posture is specified."""
    if task not in ('turn','diverse') or not 0.<turn_rad<.16:
        raise ValueError('Use a small, positive target angle')
    zero=torch.zeros_like(u[:,0])
    move=torch.zeros_like(u[:,:3])
    if task=='turn':
        # The two halves share the identical template, pose, mass and actuator limits.
        sign=1.-2.*(lane>=group_n//2).to(u.dtype)
        angle=sign*turn_rad
        if kind=='sphere':
            # A homogeneous sphere has no visible orientation. Test translation.
            move[:,1]=distance*sign
            angle=zero
    else:
        # A single joint training batch includes holds, lifts, planar steps and turns.
        family=(u[:,11]+1.)*.5
        azimuth=math.pi*u[:,7]
        radius=distance*(1.30+.50*u[:,8])
        move[:,0]=radius*azimuth.cos()
        move[:,1]=radius*azimuth.sin()
        basis=u.new_tensor([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0]])
        move=torch.where((family<.50)[:,None],distance*basis[lane%4],move)
        move=torch.where((family<.36)[:,None],zero[:,None],move)
        move[:,2]=torch.where(family<.26,distance,0.)
        angle=zero
        if kind!='sphere':
            turn=family>=.76
            move=torch.where(turn[:,None],zero[:,None],move)
            angle=torch.where(turn,turn_rad*(1.+.3*u[:,8])*u[:,7].sign(),zero)
    # Rotation is expressed in the fixed world frame. Raise the cylinder centre
    # only by the required change in support height when it rolls onto an edge.
    change=box_rotation(angle if kind=='cylinder' else zero,zero,angle if kind=='box' else zero)
    goal_rotation=change@initial
    if kind=='cylinder':
        dz=objects.support_height(kind,size,goal_rotation)-size[:,2]*.5
        move[:,2]=torch.where(angle!=0,dz,move[:,2])
    return move,goal_rotation,angle


class Plant:
    def __init__(self,kind,n,pressure=False):
        self.kind, self.n = kind,n
        self.table = TABLE_M if kind == 'sphere' else 0.
        with plant_build(kind,pressure=pressure and kind=='cylinder'):
            p = self.p = physics.Physics(n,monitor_contacts=True,kind=kind,sensors='touch')
        self.floor=getattr(p.armor,'floor',None)
        m = p.host
        assert m.body_weldid[p.base] == 0 and m.body_weldid[p.box] != 0
        self.ids = torch.arange(n,device=p.device)
        self.home = p.q.new_tensor(HOME)
        self.zero = torch.zeros(n,device=p.device)
        self.qidx = self.ids.new_tensor(p.arm_q)
        self.vidx = self.ids.new_tensor(p.arm_v)
        sites = p.skin.layout.sites.reshape(2,21,16)[:,14:].flatten()
        assert np.max(np.abs(m.site_pos[sites])) < 1e-7
        self.taxel_body = self.ids.new_tensor(m.site_bodyid[sites])
        self.forces = wp.to_torch(p.skin.force).view(n,2,21,16)[:,:,14:]
        self.ticks = wp.to_torch(p.skin.ticks)
        self.nominal = p.q.new_tensor(SPECS[kind])
        self.last_delta = p.targets.clone()

    def reset(self, seed, *, jitter=1., dr=0., task='contact', distance=.010, repeat=1, mass_kg=.2,
              groups=1, round_jitter=None,turn_rad=.048,reach=0.,shift_y=0.):
        p, kind, n = self.p,self.kind,self.n
        if round_jitter is not None and kind!='box':
            jitter=round_jitter
        if not (mass_kg>0 and 0<=dr<5 and jitter>=0 and distance>=0):
            raise ValueError('Expected positive mass and nonnegative randomization and distance')
        if not (0.<=reach<=1. and -.11<=shift_y<=0.):
            raise ValueError('Invalid starting posture or longitudinal offset')
        assert n%groups==0
        group_n = n//groups
        lane = self.ids%group_n
        paired = task=='pairs'
        if paired or task=='span':
            assert repeat==1 and group_n%6==0
            repeat=6
        if task=='turn':
            assert repeat==1 and group_n%2==0
            repeat=2
        repeat *= groups
        assert n % repeat == 0
        rng = torch.Generator(device=p.device).manual_seed(int(seed))
        # Same geometry randomization for all intervention variants.
        u = (2*torch.rand(n//repeat,12,generator=rng,device=p.device)-1).repeat(repeat,1)
        if kind == 'box':
            x,y = .012*u[:,0]*jitter,-.54154375+.008*u[:,1]*jitter
            shape = u[:,3:6]
        else:
            x,y = .00048*u[:,0]*jitter,-.510+.0005*u[:,1]*jitter
            shape = u[:,[3,3,5 if kind=='cylinder' else 3]]
        self.size = self.nominal*(1+.01*dr*shape)
        self.mass = mass_kg*(1+.20*dr*u[:,6])
        self.start = torch.stack((x,y+shift_y,self.size[:,2]*.5+self.table+.0001),1)
        self.yaw = .018*u[:,2]*jitter
        self.R0 = box_rotation(self.zero,self.zero,self.yaw)
        pos = self.start.clone()
        pos[:,2] -= .0001
        move = u[:,7:10].clone()
        if task in ('turn','diverse'):
            move.zero_()
        elif task in ('contact','span'):
            move.zero_()
        elif task == 'vertical':
            move.zero_()
            move[:,2]=1.
        elif task == 'xyz':
            move[:,2] = move[:,2].abs()
        elif task == 'xy':
            move[:,2] = 0
            move /= move.norm(dim=1,keepdim=True).clamp_min(1e-5)
        elif task == 'ring':
            # Continuous, uniform azimuth, with 80 to 120 percent of nominal radius.
            theta=math.pi*u[:,7]
            move=torch.stack((theta.cos(),theta.sin(),self.zero),1)*(1.+.2*u[:,8:9])
        elif task in ('axes','pairs','mix','loadmix','liftmix'):
            vectors = pos.new_tensor([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,0]])
            if task in ('mix','loadmix','liftmix'):
                # Task sampler only. No label or task-specific action enters the policy.
                move[:,2] = move[:,2].abs()
                move = move/move.norm(dim=1,keepdim=True).clamp_min(1e-6)
                move = torch.where((u[:,11]<.50)[:,None],vectors[lane%6],move)
                if task in ('loadmix','liftmix'):
                    # More examples of the under-represented vertical objective, not a policy input.
                    cut=-.40 if task=='loadmix' else 0.
                    move = torch.where((u[:,11]<cut)[:,None],vectors[4],move)
                    if task=='liftmix':
                        # Keep planar and hold targets in the same batch.
                        move = torch.where(((u[:,11]>=cut)&(u[:,11]<.80))[:,None],vectors[lane%6],move)
            else:
                move = vectors[lane//(group_n//6) if paired else (lane % (n//repeat)) % len(vectors)]
        else:
            raise ValueError(task)
        self.offset = distance*move
        self.goal_R=self.R0
        self.turn_target=self.zero
        self.pose_task=task in ('turn','diverse')
        if self.pose_task:
            self.offset,self.goal_R,self.turn_target=sample_pose_targets(
                kind,self.size,self.R0,u,lane,group_n,task,distance,turn_rad)
        self.goal = pos+self.offset
        self.lift_m=torch.where(self.turn_target!=0,self.zero,self.offset[:,2])
        self.permuted = (self.offset.reshape(groups,3,2,group_n//6,3).flip(2).reshape(n,3)
                         if paired else self.offset.view(groups,group_n,3).roll(1,1).reshape(n,3))
        if task=='ring':
            self.permuted=-self.offset
        # Antipodal surface points give an unbiased centroid even for one frame.
        sample = objects.sample_surface(kind,self.size[:n//repeat],64,rng)
        self.template = torch.cat((sample,-sample),1).repeat(repeat,1,1)
        self.goal_cloud = transform(self.template,self.goal,self.goal_R)
        self.start_cloud = transform(self.template,pos,self.R0)
        if task=='turn':
            self.counter_cloud=self.goal_cloud.reshape(groups,2,group_n//2,128,3).flip(1).reshape(n,128,3)
        elif task=='diverse':
            # Invert rotations on the same template and reverse planar steps.
            # A lift is paired with a hold, which never puts a target below ground.
            inverse=self.R0@self.goal_R.transpose(1,2)@self.R0
            opposite=-self.offset
            opposite[:,2]=torch.where(self.turn_target!=0,self.offset[:,2],
                torch.where(self.offset.norm(dim=1)<1e-6,distance,0.))
            self.counter_cloud=transform(self.template,pos+opposite,inverse)
        else:
            self.counter_cloud=self.goal_cloud+(self.permuted-self.offset)[:,None]
        self.stay_cloud=self.start_cloud if self.pose_task else self.goal_cloud-self.offset[:,None]
        p.reset(self.ids)
        p.armor.hit_t.zero_()
        p.armor.impulses.zero_()
        scale = self.mass*math.prod(objects.DIMENSIONS[kind])/self.size.prod(1)
        p.resize(self.ids,self.size,scale,slew=1+dr*.1*u[:,10:11])
        if task=='span':
            self.start_fraction=self.zero.new_tensor(SPANS)[lane//(group_n//6)]
        else:
            self.start_fraction=self.zero+reach
        start_joints=initial_joints(self.home,self.start_fraction)
        p.q[:,p.arm_q] = start_joints
        p.q[:,-7:-4] = self.start
        p.q[:,-4:] = objects.quaternion(self.zero,self.zero,self.yaw)
        p.ctrl[:,2:] = start_joints
        p.targets[:] = start_joints
        self.last_delta.zero_()
        p.refresh()
        self.base = p.pos[:,p.base].clone()
        self.base_rot = p.rot[:,p.base].clone()
        self.q0 = p.q.clone()
        torch.testing.assert_close(p.fields['body_mass'][:,p.box],self.mass)
        torch.testing.assert_close(p.fields['body_inertia'][:,p.box],objects.inertia(kind,self.size,self.mass))
        self.pad_xyz = None
        self.first_gap = self.gaps()
        self.first_midpoint = self.midpoint
        self.first_near = self.near
        self.pad_delta = torch.zeros((n,2,3),device=p.device)
        self.clearance = self.start[:,2]-objects.support_height(self.kind,self.size,self.R0)-self.table
        self.first_clearance = self.clearance
        self.prev_gap = self.first_gap.clone()
        self.current_gap = self.first_gap
        self.previous_force = self.zero[:,None].expand(-1,2).clone()
        self.action_diff = self.zero.clone()
        self.servo_diff = self.zero.clone()
        self.bad = self.zero.bool()
        self.initial_free = (self.first_gap > 0).all(1)
        self.start_min_gap = self.first_gap.amin(1)
        self.steps = 0

    def gaps(self):
        p = self.p
        xyz = p.pos.index_select(1,self.taxel_body)
        local = (xyz-p.pos[:,p.box,None]) @ p.rot[:,p.box]
        distances=pad_distance(self.kind,local,self.size).view(self.n,2,112)
        nearest=distances.argmin(2)[...,None,None].expand(-1,-1,1,3)
        self.midpoint=xyz.view(self.n,2,112,3).gather(2,nearest).squeeze(2).mean(1)-p.pos[:,p.box]
        # Diagnostic and reward only. Do not use a desired grasp point as an action.
        self.contact_mid,self.contact_defined=compression_center(xyz,distances,p.pos[:,p.box])
        self.near=near_center(xyz,distances,p.pos[:,p.box])
        # Measure motion of the SAME pad in both frames. No jump from switching sites.
        if self.pad_xyz is not None:
            self.pad_delta=site_motion(self.pad_xyz,xyz,distances,nearest)
        self.pad_xyz=xyz
        return distances.amin(2)

    def step(self,raw,max_delta):
        p = self.p
        self.steps += 1
        # Identical, stateless scale on every output. Target integration and joint limits only.
        delta = max_delta*raw.tanh()
        target = (p.targets+delta).clamp(p.limits[:,0],p.limits[:,1])
        self.last_delta.copy_(delta)
        old_ctrl = p.ctrl[:,2:].clone()
        p.command(target,self.zero,self.zero)
        self.action_diff = torch.maximum(self.action_diff,(target-p.targets).abs().amax(1))
        if self.floor is not None:
            self.floor.buffer.zero_()
        p.advance()
        if self.floor is not None:
            self.bad |= (self.floor.tensor[:,0]-p.armor.tensor[:,8,0]).abs()>1.e-5
        expected = old_ctrl+(target-old_ctrl).clamp(-DT*p.rates,DT*p.rates)
        self.servo_diff = torch.maximum(self.servo_diff,(expected-p.ctrl[:,2:]).abs().amax(1))
        self.prev_gap,self.current_gap = self.current_gap,self.gaps()
        self.clearance = p.pos[:,p.box,2]-objects.support_height(self.kind,self.size,p.rot[:,p.box])-self.table
        self.bad |= ((p.pos[:,p.base]!=self.base).any(1)|(p.rot[:,p.base]!=self.base_rot).any((1,2))
                     | (p.ctrl[:,:2]!=0).any(1)|p.history_t.bool()|~torch.isfinite(p.q).all(1))

    def check(self):
        p = self.p
        if self.bad.any() or self.action_diff.max()>1e-6 or self.servo_diff.max()>4e-6:
            raise RuntimeError(f'physics integrity {self.kind}, invalid={self.bad.sum()}, '
                               f'flags={p.history_t.unique()}, target={self.action_diff.max()}, '
                               f'servo={self.servo_diff.max()}')
        if not (self.ticks == self.steps*10).all():
            raise RuntimeError('sensor clock mismatch')


def site_motion(previous,current,distance,index=None):
    n=previous.shape[0]
    change=(current-previous).reshape(n,2,112,3)
    if index is None:
        index=distance.argmin(2)[...,None,None].expand(-1,-1,1,3)
    return change.gather(2,index).squeeze(2)


def create_plants(n,pressure=False):
    torch.set_num_threads(3)
    plants = [Plant(k,n,pressure=pressure) for k in KINDS]
    # Physics creates a stream per model. All steps, Torch reads and updates use
    # the last shared stream after the initial construction barrier.
    wp.synchronize()
    return plants
