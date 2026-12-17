"""V8.8 Fully learned common actor, analytic geometric observations, no grasp planner."""
import torch
from torch import nn
from plant import DT, transform, objects


def paired_features(now, goal):
    # Mean displacement, angular moment of point displacements and cloud dimensions.
    center = now.mean(1)
    local = now-center[:,None]
    diff = goal-now
    rot = torch.linalg.cross(local,diff).mean(1)
    extent = local.square().mean(1).sqrt()
    return torch.cat((diff.mean(1)*100, rot*300, extent*5,
                      center*center.new_tensor([50.,2.,2.])),1)


def opposite_touch(sense):
    # Evaluation only. Exchange +X/-X, +Y/-Y and +Z/hold within the same start.
    assert len(sense)%6==0
    return sense.reshape(3,2,len(sense)//6,-1).flip(1).reshape_as(sense)


def extra_inputs(a,goal,mode):
    # Privileged feedback from the last completed interval only. No future data.
    anchor=(goal-a.start_cloud).mean(1)*100
    surface=torch.cat((a.pad_delta.flatten(1)*2000,a.midpoint*6,a.clearance[:,None]*200),1)
    if mode=='no_geom':
        surface=surface*0
    mass=a.mass[:,None]
    load=a.p.armor.split[:,0,:,1]/(DT*9.81*mass)*2
    if mode in ('zero_all','no_load'):
        load=load*0
    return torch.cat((anchor,surface,(mass/.2-1)*5,load),1)


def observe(a,mode='normal',hold_goal=False,extra_mask=None):
    p = a.p
    xyz = p.pos[:,p.box]
    rot = p.rot[:,p.box]
    now = transform(a.template,xyz,rot)
    goal = a.goal_cloud
    if mode == 'wrong':
        goal = a.counter_cloud
    if mode == 'stay':
        goal = a.stay_cloud
    if hold_goal:
        goal = a.start_cloud
    point = paired_features(now,goal)
    q = p.q.index_select(1,a.qidx)
    v = p.v.index_select(1,a.vidx)
    gap = a.current_gap
    body = torch.cat(((q-a.home)*25, v*4, (p.targets-q)*60,
                      a.last_delta*200, p.v[:,-6:-3]*15,p.v[:,-3:]*3),1)
    geom = torch.cat((gap*140, (gap-a.prev_gap)*800),1)
    if mode == 'no_geom':
        geom = geom*0
    force = a.forces.clamp_min(0).sum(-1)
    total = force.sum(-1)
    sense = torch.cat(((force.flatten(1)*3).log1p(),(total*8).log1p(),
                       ((total-a.previous_force)*2).tanh()),1)
    a.previous_force = total
    if mode in ('zero','zero_all'):
        sense = sense*0
    if mode == 'shuffle':
        sense = sense.roll(1,0)
    if mode == 'opposite_touch':
        sense = opposite_touch(sense)
    blocks=[point,body,geom,sense]
    if extra_mask is not None:
        features=extra_inputs(a,goal,mode)
        blocks.append(features*extra_mask if mode!='no_extra' else features*0)
    return torch.cat(blocks,1).clamp(-5,5)


OBS = 12+54+4+18
EXTENDED = OBS+16


def network(dim,out,final):
    net = nn.Sequential(nn.Linear(dim,128),nn.Tanh(),nn.Linear(128,96),nn.Tanh(),
                        nn.Linear(96,out))
    for layer in (net[0],net[2],net[4]):
        nn.init.orthogonal_(layer.weight, final if layer is net[4] else 1.414)
        nn.init.zeros_(layer.bias)
    return net


class Teacher(nn.Module):
    def __init__(self,dim=OBS):
        super().__init__()
        assert dim in (OBS,EXTENDED)
        self.dim=dim
        self.actor = network(dim,12,.01)
        self.critic = network(dim,1,1.)

    def forward(self,x):
        return self.actor(x), self.critic(x).squeeze(-1)


def compatible_weights(weights,dim):
    # The new columns have zero impact before the first PPO update.
    old=weights['actor.0.weight'].size(1)
    if old==dim:
        return weights
    assert old==OBS and dim==EXTENDED
    expanded=dict(weights)
    for key in ('actor.0.weight','critic.0.weight'):
        expanded[key]=torch.nn.functional.pad(weights[key],(0,dim-old))
    return expanded


def record(a):
    p = a.p
    pos, rot = p.pos[:,p.box],p.rot[:,p.box]
    clearance = a.clearance
    pad,shell = p.armor.split[:,:,:,0].unbind(1)
    other = p.armor.tensor[:,2:8,0].sum(1)
    fresh = (a.ticks % p.skin.layout.period)<10
    off = (pos[:,0].abs()>.24) | ((pos[:,1]+.57).abs()>.19) if a.table else a.zero.bool()
    return dict(gap=a.current_gap, force=a.forces.sum((-2,-1)), pad=pad/DT,
                pad_delta=a.pad_delta,
                contact_mid=a.contact_mid,contact_defined=a.contact_defined,near=a.near,
                pad_up_N=p.armor.split[:,0,:,1]/DT,
                shell=shell/DT, other=other/DT, hit=p.armor.hit_t.bool(), fresh=fresh,
                ground=p.armor.tensor[:,8,0]>0, clearance=clearance, off=off,
                err=pos-a.goal, move=pos-a.start, height=pos[:,2].clone(), velocity=p.v[:,-6:].clone(),
                delta=a.last_delta.clone(), qobj=p.q[:,-7:].clone())


def lift_distance(a):
    # A change of orientation can require a change of support height with no
    # lift off the ground. Keep that task distinct from commanded free flight.
    return getattr(a,'lift_m',a.offset[:,2])


def load_credit(d,a,both):
    """True vertical pad traction, normalized by each world's weight. Reward only."""
    demand = (lift_distance(a)/.010).clamp(0,1)
    weight = (a.mass*9.81).clamp_min(.01)
    share = d['pad_up_N']/weight[None,:,None]
    support = share.sum(-1).clamp(-.4,1)
    # Avoid a single high upward impulse or a large opposing downward load.
    cooperative = (2*share.amin(2)).clamp(-.3,1)
    clearance = (d['clearance']/lift_distance(a).clamp_min(.005)).clamp(0,1)
    friction = (d['pad'].amin(2)/weight[None]).clamp_max(1)
    return demand*both*(1.3*support+.25*cooperative+.7*clearance+.2*friction)


def surface_credit(d,both):
    """Bounded shaping for coordinated tangential motion, not an action command."""
    # Project displacement at two real contacts onto the remaining translation.
    residual=-d['err']
    distance=residual.norm(dim=2)
    direction=residual/distance.clamp_min(.004)[...,None]
    speed=(d['pad_delta']*direction[:,:,None]).sum(-1)/DT
    moving_together=(speed/.014).tanh().amin(-1)
    loaded=1-(-d['pad'].amin(-1)/.75).exp()
    established=both & torch.cat((torch.zeros_like(both[:1]),both[:-1]),0)
    return established*loaded*moving_together*(distance/.006).clamp_max(1.)


def path_loss(err,offset):
    """Distance cost to the segment from settled origin to goal, in object space."""
    along=((err*offset).sum(-1)/offset.square().sum(-1).clamp_min(1e-10)).clamp(-1.,0.)
    side=err-along[...,None]*offset
    return 1.-(-.5*side.square().sum(-1)/(.006**2)).exp()


def traction_credit(d,a,both,track):
    """Credit coordinated, loaded pad motion only until the requested lift is reached."""
    demand=(lift_distance(a)/.010).clamp(0,1)
    established=both & torch.cat((torch.zeros_like(both[:1]),both[:-1]),0)
    # Normal pressure alone earns no movement score. Use velocity of the
    # same site on each side, not that of successive closest points.
    load=1.-(-d['pad'].amin(-1)/7.).exp()
    motion=(d['pad_delta'][...,2].amin(-1)/(DT*.007)).tanh()
    remaining=(-d['err'][...,2]/.007).clamp(0,1)
    work=load*motion*remaining
    # A separate term replaces the movement incentive at height. Require
    # actual separation underneath so rocking about a bottom edge cannot score.
    air=(~d['ground'])*(d['clearance']/.005).clamp(0,1)
    return demand*established*(work+1.3*air*track)


def alignment_credit(d,a,both):
    """Encourage support close to the vertical through the centre of mass."""
    height=(lift_distance(a)/.010).clamp(0,1)
    lever_sq=d['contact_mid'][...,:2].square().sum(-1)
    align=(-.5*lever_sq/.065**2).exp()
    share=(d['pad_up_N'].sum(-1)/(9.81*a.mass)).clamp(0,1)
    loaded=1.-(-d['pad'].amin(-1)/.75).exp()
    defined=d['contact_defined']&both
    return height*defined*loaded*align*(.45+.55*share)


def setup_credit(d,a):
    """Reduce horizontal moment arm and free-space gap together, before loading.

    No target link, grasp pose, joint trajectory, force command or action
    appears here. A good location in free space alone cannot earn lift credit.
    """
    demand=(lift_distance(a)/.010).clamp(0.,1.)
    xy=torch.cat((a.first_near[None],d['near']),0)[...,:2]
    gap=torch.cat((a.first_gap[None],d['gap']),0).clamp_min(0).amax(2)
    lever_sq=xy.square().sum(-1)
    distance=(lever_sq+3.*gap.square()+.006**2).sqrt()
    progress=(distance[:-1]-distance[1:]).clamp(-.006,.006)
    # Maintain a slope even far from the centre. Soft alignment prevents
    # large rewards for tipping on a bottom edge and loading one side.
    proximity=(1.-distance[1:]/.16).clamp(0.,1.)
    alignment=1./(1.+lever_sq[1:]/.040**2)
    centered=1.-demand*(1.-alignment)*.94
    # Do not take away credit for genuine clearance with a valid hold.
    air=(~d['ground'])*(d['clearance']/.005).clamp(0.,1.)
    return demand*(1.8*proximity+300.*progress),centered+(1.-centered)*air


def pivot_credit(d,a,both):
    """Projection of measured floor centre of pressure toward a requested tilt.

    Horizontal projection of the requested cylinder axis points to the lower
    edge on the bottom face. On a translation this vector is zero. Never
    used to calculate a joint command or to determine task success.
    """
    axis=a.goal_R[:,:2,2]
    norm=axis.norm(dim=1,keepdim=True).clamp_min(1.e-6)
    ray=axis/norm
    impulse=d['floor'][...,0]
    projection=(d['floor'][...,1:]*ray).sum(2)
    radius=.5*a.size[:,0]
    # Taper to zero if barely supported. The signal is signed, so tipping
    # the wrong way is not credited even if the centre of mass rises.
    support=torch.maximum(impulse,.08*a.mass*9.81*DT)
    edge=(projection/(radius*support).clamp_min(1.e-8)).clamp(-1.,1.)
    return edge*both*(a.turn_target.abs()>1.e-6)


def coverage(d,release,vertical,mass):
    """Diagnostics only. These thresholds never enter observations or rewards."""
    valid=release & vertical[None]
    pressure=(d['pad']>5.).all(-1)
    motion=(d['pad_delta'][...,2]>=.005*DT).all(-1)
    active=pressure & motion & valid
    carrying=(d['pad_up_N'].sum(-1)>.8*9.81*mass) & valid
    # Count consecutive samples in each world, resetting on every failed step.
    def longest(mask):
        ticks=torch.arange(1,len(mask)+1,device=mask.device)[:,None]
        since=ticks-torch.where(mask,0,ticks).cummax(0).values
        return since.amax(0)
    duration=longest(active)
    support=longest(carrying)
    return dict(z_loaded=(pressure&valid).any(0),z_work=duration>=1,
                z_work5=duration>=5,z_work10=duration>=10,
                z_support5=support>=5,z_support10=support>=10,
                z_motion_fraction=active.float().mean(0),
                z_motion_run=duration.float(),z_support_run=support.float())


def angular_sq(a,actual):
    """Squared RMS distance due to rotation. actual is [time,world,axis,xyz]."""
    axis=getattr(a,'goal_R',a.R0).transpose(-1,-2)[None]
    if a.kind=='sphere':
        return torch.zeros_like(actual[...,0,0])
    if a.kind=='cylinder':
        cosine=(axis[:,:,2]*actual[:,:,2]).sum(-1).abs().clamp(0,1)
        return (1-cosine)*2*((a.size[:,2]**2)/9+(a.size[:,0]**2)/9)
    diff=actual-axis
    cov=a.template.transpose(1,2)@a.template/a.template.shape[1]
    return (diff*(cov@diff)).sum((-1,-2)).clamp_min(0)


def score(d,a,goal_weight,load_weight=0.,surface_weight=0.,pressure_limit=0.,path_weight=0.,
          traction_weight=0.,depth_weight=0.,alignment_weight=0.,rotation_weight=0.,setup_fraction=0.,
          pivot_weight=0.):
    g = d['gap'].clamp_min(0)
    hit = d['hit'] | (d['shell']>.001).any(2) | (d['other']>.001)
    lift = (d['clearance']>.005)&~d['ground']
    held = lift.cummax(0).values
    drop = held & (d['ground'] | (d['clearance']<.001))
    bad = (hit | d['off'] | drop | (d['clearance']<-.010) | (d['move'].norm(dim=2)>.080))
    bad = bad.cummax(0).values
    alive = torch.cat((torch.ones_like(bad[:1]),~bad[:-1]),0)
    release = ~bad
    pad = d['pad']
    sensor = d['force']
    both = (pad>.001).all(2)
    sensed = (sensor>.015).all(2)
    good = both & d['fresh'] & sensed & ~hit
    # Bounded continuous progress from free space, plus pressure-balanced contact.
    dist = .55*g.mean(2)+.45*g.amax(2)
    dist0 = .55*a.first_gap.mean(1)+.45*a.first_gap.amax(1)
    approach = (torch.cat((dist0[None],dist[:-1]),0)-dist).clamp(-.004,.004)*140
    close = (-dist/.009).exp()
    limit = pressure_limit or (1.8 if load_weight==0 else 4.)
    strength = (1-(-pad/.18).exp())*(-(pad-limit).clamp_min(0)/2.).exp()
    balance = strength.amin(2)
    cont = .14*both.float()+.20*good+.12*balance+.05*strength.mean(2)
    excess = ((pad.amax(2)-limit-1.2).clamp_min(0)/4.).clamp_max(1)
    err = d['err'].norm(dim=2)
    # Mean paired-point error in the final independent metric. During training
    # use a low-cost RMS estimate from rotations, quotienting out shape symmetry.
    rot = d['qobj'][...,3:]
    xyz = rot[...,1:]
    w = rot[...,:1]
    axes = torch.eye(3,device=w.device).expand(*rot.shape[:2],3,3)
    cross = 2*torch.linalg.cross(xyz[:,:,None],axes)
    actual = axes+w[:,:,None]*cross+torch.linalg.cross(xyz[:,:,None],cross)
    rot_sq=angular_sq(a,actual)
    cloud = (err.square()+rot_sq).sqrt()
    task_err = (err.square()+.65*rot_sq+1e-6).sqrt()
    pose=getattr(a,'pose_task',False)
    initial_rot=angular_sq(a,a.R0.transpose(1,2)[None])[0] if pose else torch.zeros_like(err[0])
    initial = (a.offset.square().sum(1)+.65*initial_rot+1e-6).sqrt()
    progress = (torch.cat((initial[None],task_err[:-1]),0)-task_err).clamp(-.004,.004)
    track = .65*(-.5*(task_err/.005).square()).exp()+.35*(-task_err/.014).exp()
    vel = (d['velocity'][:,:,:3].norm(dim=2)/.09).clamp_max(1)
    reward = (approach+.13*close+cont-.26*excess-.06*vel
              -.08*(err/.025).clamp_max(2)-.015*(d['delta']/.002).square().mean(2)
              +goal_weight*(both*track+progress*200))
    if path_weight:
        drift=path_loss(d['err'],a.offset)
        reward -= path_weight*drift
    emphasis=1.
    if setup_fraction:
        assert 0.<=setup_fraction<=1.
        setup,centered=setup_credit(d,a)
        emphasis=1.-setup_fraction*(1.-centered)
        reward += setup_fraction*setup
    if load_weight:
        lift_reward=load_credit(d,a,both)
        if path_weight:
            lift_reward=lift_reward-.85*drift*lift_reward.clamp_min(0.)
        if setup_fraction:
            lift_reward=lift_reward-(1.-emphasis)*lift_reward.clamp_min(0.)
        reward += load_weight*lift_reward
        reward -= .04*(pad.amax(2)-limit-4).clamp(0,20)
    if surface_weight:
        reward += surface_weight*surface_credit(d,both)
    if traction_weight:
        credit=traction_credit(d,a,both,track)
        if path_weight:
            credit=credit-.5*drift*credit.clamp_min(0)
        if setup_fraction:
            credit=credit-(1.-emphasis)*credit.clamp_min(0.)
        reward += traction_weight*credit
    if depth_weight:
        # A pad has a 4.5 mm radius. Discourage making the solver carry a
        # load by putting the sensor's centre inside the rigid body.
        reward -= depth_weight*((-d['gap'].amin(-1)-.0035)/.001).clamp(0,3)
    if alignment_weight:
        alignment=alignment_credit(d,a,both)
        if path_weight:
            alignment=alignment*(1.-.65*drift)
        reward += alignment_weight*alignment
    if rotation_weight and a.kind!='sphere':
        # Use the target cloud's orientation also on translation examples.
        # Unmarked spheres have no observable orientation error.
        angular=(rot_sq+1.e-6).sqrt()
        prev_angle=torch.cat(((initial_rot[None]+1.e-6).sqrt(),angular[:-1]),0)
        improve=(prev_angle-angular).clamp(-.004,.004)
        align=(-.5*rot_sq/.005**2).exp()
        near_goal=(-.5*(err/.012).square()).exp()
        reward += rotation_weight*(both*align*near_goal+180*improve)
    if pivot_weight and pose and a.kind=='cylinder':
        reward += pivot_weight*pivot_credit(d,a,both)
    reward = torch.where(bad,-1.5*alive.float(),reward)
    tail = slice(-50,None)
    stable = (a.initial_free & release[-1] & ~(pad[0]>.001).any(1) &
              both[tail].all(0) & (good[tail].sum(0)>=12))
    above = lift[tail].all(0)
    vertical = (lift_distance(a)>.009)&(a.offset[:,:2].norm(dim=1)<1e-5)
    arrived = (err[tail].amax(0)<.005)&(cloud[tail].amax(0)<.005)&(~vertical|above)
    stats = dict(free=a.initial_free,touch=(both&release).any(0),fresh=(good&release).any(0),stable=stable,
                 rigid=hit.any(0),off=d['off'].any(0),lost=bad[-1],
                 lifted=lift.any(0),drop=drop.any(0),air=above,
                 bilateral=(both&release)[tail].float().mean(0), gap_mm=g[tail].mean((0,2))*1000,
                 err_mm=err[tail].mean(0)*1000, start_mm=a.offset.norm(dim=1)*1000,
                 cloud_mm=cloud[tail].mean(0)*1000,
                 moved_mm=d['move'][tail].mean(0).norm(dim=1)*1000,
                 force_N=sensor[tail].mean((0,2)), peak_N=sensor.amax((0,2)),
                 success=stable&arrived, reward=reward.sum(0))
    if pose:
        requested=a.turn_target.abs()>1.e-6
        stats.update(turn_goal=requested,turn_success=requested&stable&arrived,
                     turn_pos_goal=a.turn_target>1.e-6,turn_neg_goal=a.turn_target< -1.e-6,
                     turn_positive=(a.turn_target>1.e-6)&stable&arrived,
                     turn_negative=(a.turn_target< -1.e-6)&stable&arrived,
                     turn_error_mm=rot_sq[tail].sqrt().mean(0)*requested*1000)
        if 'floor' in d and a.kind=='cylinder':
            center=pivot_credit(d,a,both&release)[tail].mean(0)
            stats.update(pivot_pos=center*(a.turn_target>1.e-6),pivot_neg=center*(a.turn_target< -1.e-6))
    if 'pad_up_N' in d:
        z = d['pad_up_N'][tail].sum(2).mean(0)/(9.81*a.mass)
        valid_z = vertical & stable
        if 'pad_delta' in d:
            stats.update(coverage(d,release,vertical,a.mass))
        if 'contact_mid' in d:
            defined=(vertical & d['contact_defined'][tail] & both[tail] & release[tail])
            radius=d['contact_mid'][tail,:,:2].norm(dim=2)*1000
            stats.update(z_lever_sum=(defined*radius).sum(0),z_lever_count=defined.float().sum(0))
        if 'near' in d:
            radius=d['near'][...,:2].norm(dim=2)*1000.
            center=(radius<40.)&both&vertical&release
            stats.update(z_first_mm=radius[:50].mean(0)*vertical,z_last_mm=radius[tail].mean(0)*vertical,
                         z_centered=center.any(0),z_center_load=(center&(d['pad'].amin(-1)>5.)).any(0))
        stats.update(z_goal=vertical,z_success=valid_z&arrived,
                     z_peak=vertical&(lift&release).any(0),z_unloaded=vertical&(~d['ground']&release).any(0),
                     z_pressure=pad[tail].mean((0,2))*vertical,
                     z_side_mm=d['err'][tail,:,:2].norm(dim=2).mean(0)*vertical*1000,
                     z_velocity_mm_s=d['pad_delta'][tail,...,2].amin(-1).mean(0)*vertical*(1000/DT)
                        if 'pad_delta' in d else torch.zeros_like(z),
                     z_depth_mm=(-d['gap'].amin((0,2))).clamp_min(0)*vertical*1000,
                     z_air=valid_z&above,z_share=z.clamp(-1,1)*valid_z,
                     z_clear_mm=d['clearance'][tail].mean(0)*1000*valid_z)
    return reward, alive, stats
