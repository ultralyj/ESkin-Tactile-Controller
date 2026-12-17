"""V8.4 shared PPO plant, independent free rigid bodies and real Warp taxels."""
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


@contextmanager
def plant_build(kind):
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
            patch.object(physics,'build_model',make), patch.object(armor,'ArmorLoads',Loads), \
            patch.object(physics.mjw,'make_data',data):
        yield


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


class Plant:
    def __init__(self,kind,n):
        self.kind, self.n = kind,n
        self.table = TABLE_M if kind == 'sphere' else 0.
        with plant_build(kind):
            p = self.p = physics.Physics(n,monitor_contacts=True,kind=kind,sensors='touch')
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
              groups=1, round_jitter=None):
        p, kind, n = self.p,self.kind,self.n
        if round_jitter is not None and kind!='box':
            jitter=round_jitter
        if not (mass_kg>0 and 0<=dr<5 and jitter>=0 and distance>=0):
            raise ValueError('Expected positive mass and nonnegative randomization and distance')
        assert n%groups==0
        group_n = n//groups
        lane = self.ids%group_n
        paired = task=='pairs'
        if paired:
            assert repeat==1 and group_n%6==0
            repeat=6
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
        self.start = torch.stack((x,y,self.size[:,2]*.5+self.table+.0001),1)
        self.yaw = .018*u[:,2]*jitter
        self.R0 = box_rotation(self.zero,self.zero,self.yaw)
        pos = self.start.clone()
        pos[:,2] -= .0001
        move = u[:,7:10].clone()
        if task == 'contact':
            move.zero_()
        elif task == 'xyz':
            move[:,2] = move[:,2].abs()
        elif task == 'xy':
            move[:,2] = 0
            move /= move.norm(dim=1,keepdim=True).clamp_min(1e-5)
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
        self.goal = pos+distance*move
        self.offset = distance*move
        self.permuted = (self.offset.reshape(groups,3,2,group_n//6,3).flip(2).reshape(n,3)
                         if paired else self.offset.view(groups,group_n,3).roll(1,1).reshape(n,3))
        # Antipodal surface points give an unbiased centroid even for one frame.
        sample = objects.sample_surface(kind,self.size[:n//repeat],64,rng)
        self.template = torch.cat((sample,-sample),1).repeat(repeat,1,1)
        self.goal_cloud = transform(self.template,self.goal,self.R0)
        self.start_cloud = transform(self.template,pos,self.R0)
        p.reset(self.ids)
        p.armor.hit_t.zero_()
        p.armor.impulses.zero_()
        scale = self.mass*math.prod(objects.DIMENSIONS[kind])/self.size.prod(1)
        p.resize(self.ids,self.size,scale,slew=1+dr*.1*u[:,10:11])
        p.q[:,p.arm_q] = self.home
        p.q[:,-7:-4] = self.start
        p.q[:,-4:] = objects.quaternion(self.zero,self.zero,self.yaw)
        p.ctrl[:,2:] = self.home
        p.targets[:] = self.home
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
        p.advance()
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


def create_plants(n):
    torch.set_num_threads(3)
    plants = [Plant(k,n) for k in KINDS]
    # Physics creates a stream per model. All steps, Torch reads and updates use
    # the last shared stream after the initial construction barrier.
    wp.synchronize()
    return plants
