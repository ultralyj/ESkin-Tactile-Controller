"""V8.7 Offline, controller-independent acceptance on recorded states (SI)."""
import numpy as np


def rotation(q):
    w,x,y,z = np.moveaxis(q/np.linalg.norm(q,axis=-1,keepdims=True),-1,0)
    return np.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
                     2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
                     2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),-1).reshape(q.shape[:-1]+(3,3))


def motion(d,kind):
    q = d['qobj']
    pos = q[...,:3]
    R = rotation(q[...,3:])
    R0 = d['target_rotation'] if 'target_rotation' in d else rotation(d['initial'][:,-4:])
    width = d['size']
    end = slice(-50,None)
    error = pos-d['goal']
    if kind=='sphere':
        ang = np.zeros(pos.shape[:2])
        point = np.linalg.norm(error[end],axis=-1)
        clear = pos[...,2]-width[None,:,0]*.5-.334
    else:
        if kind=='cylinder':
            r = R[...,2]
            other = R0[None,:,:,2]
            other = np.where((r*other).sum(-1,keepdims=True)<0,-other,other)
            cos = np.clip((r*other).sum(-1),-1,1)
            cross = np.cross(r,other)
            ang = np.arctan2(np.linalg.norm(cross,axis=-1),cos)
            # Closest axial orientation, disregarding spin and axial reversal.
            x,y,z = np.moveaxis(cross[end],-1,0)
            o = np.zeros_like(x)
            K = np.stack((o,-z,y,z,o,-x,-y,x,o),axis=-1).reshape(*x.shape,3,3)
            target = (np.eye(3,dtype=q.dtype)+K+K@K/(1+cos[end,...,None,None]))@R[end]
            clear = pos[...,2]-.5*(width[None,:,0]*np.linalg.norm(r[...,:2],axis=-1)
                                   +width[None,:,2]*np.abs(r[...,2]))
        elif kind=='box':
            target = R0[None]
            # In translation-only archives the target orientation is the starting frame.
            rel = np.swapaxes(R0,-1,-2)[None]@R
            ang = np.arccos(np.clip((np.trace(rel,axis1=-2,axis2=-1)-1)/2,-1,1))
            clear = pos[...,2]-.5*(np.abs(R[...,2,:])*width[None]).sum(-1)
        else:
            raise ValueError(kind)
        offsets = d['template'][None]@np.swapaxes(R[end]-target,-1,-2)
        point = np.linalg.norm(offsets+error[end,...,None,:],axis=-1).mean(-1)
    return ang,point,clear


def turn_metrics(d,kind,ang):
    # Rebuild the requested transforms and support heights without importing the
    # sampler or policy. A tilt must not be reported as a lift off the floor.
    angle=d['turn_target']
    initial=rotation(d['initial'][:,-4:])
    delta=np.broadcast_to(np.eye(3),initial.shape).copy()
    i,j=(1,2) if kind=='cylinder' else (0,1)
    delta[:,i,i]=delta[:,j,j]=np.cos(angle)
    delta[:,i,j]=-np.sin(angle)
    delta[:,j,i]=np.sin(angle)
    expected=delta@initial
    np.testing.assert_allclose(d['target_rotation'],expected,atol=2e-6)
    expected_cloud=d['template']@np.swapaxes(expected,-1,-2)+d['goal'][:,None]
    np.testing.assert_allclose(d['goal_cloud'],expected_cloud,atol=2e-6)
    turning=np.abs(angle)>1e-6
    support=d['size'][:,2]*.5
    if kind=='cylinder':
        support=support*np.abs(np.cos(angle))+.5*d['size'][:,0]*np.abs(np.sin(angle))
    if kind=='sphere':
        assert not turning.any()
    np.testing.assert_allclose(d['goal'][turning,2],support[turning],atol=2e-6)
    np.testing.assert_allclose(d['goal'][turning,:2],d['start'][turning,:2],atol=2e-6)
    actual=rotation(d['qobj'][-50:,:,3:])
    if kind=='box':
        rel=actual@np.swapaxes(initial,-1,-2)
        signed=np.arctan2(rel[...,1,0],rel[...,0,0])
    elif kind=='cylinder':
        signed=np.arctan2(-actual[...,1,2],actual[...,2,2])
    else:
        signed=np.zeros_like(ang[-50:])
    initial_mm=1000*np.linalg.norm(d['goal_cloud']-d['start_cloud'],axis=-1).mean(-1)
    return dict(turning=turning,requested_deg=np.rad2deg(angle),actual_deg=np.rad2deg(signed.mean(0)),
                angle_max_deg=np.rad2deg(ang[-50:].max(0)),initial_cloud_mm=initial_mm)


def acceptance(d,kind):
    # No dependency on training rewards, logits, environment termination or reported metrics.
    q = d['qobj']
    t,n = q.shape[:2]
    assert t>=50 and t%5==0
    end = slice(-50,None)
    ang,point,clear = motion(d,kind)
    np.testing.assert_allclose(clear,d['clearance'],atol=2e-6)
    np.testing.assert_allclose(q[...,2],d['height'],atol=1e-6)
    now = q[...,:3]
    error = np.linalg.norm(now-d['goal'],axis=2)
    moved = now-d['start'][None]
    offset = d['goal']-d['start']
    offset[:,2] += .0001
    distance = np.linalg.norm(offset,axis=1)
    axis = offset/np.maximum(1e-6,distance[:,None])
    axis[distance<1e-5] = 0
    displacement = moved[end].mean(0)
    along = (axis*displacement).sum(1)
    pad = d['pad']>.001
    force = d['taxels'].sum((-2,-1))
    np.testing.assert_allclose(force,d['force'],atol=3e-5,rtol=2e-5)
    fresh = ((np.arange(1,t+1)*2)%5<2)[:,None]
    assert (d['fresh']==fresh).all()
    shell = (d['shell']>.001).any(2)
    hard = shell | (d['other']>.001) | d['hit']
    both = pad.all(2)
    positive = (force>.015).all(2)
    good = both & positive & fresh & ~hard
    assert (d['fresh'][end].sum(0)==20).all()
    off = (np.abs(now[...,0])>.24)|(np.abs(now[...,1]+.57)>.19) if kind=='sphere' else np.zeros_like(both)
    raised = (clear>.005)&~d['ground']
    dropped = np.maximum.accumulate(raised,axis=0)&(d['ground']|(clear<.001))
    free = (d['initial_gap']>0).all(1) & ~pad[0].any(1)
    valid = free & ~(hard|off|dropped|(clear<-.010)|(np.linalg.norm(moved,axis=2)>.080)).any(0)
    stable = valid & both[end].all(0) & (good[end].sum(0)>=12)
    supported = ~d['ground'][end].any(0)&(clear[end]>.005).all(0)
    long = np.zeros(n,dtype=bool)
    if t>=150:
        long = valid & both[-150:].all(0) & (good[-150:].reshape(3,50,n).sum(1)>=12).all(0)
    close = error[end].max(0)<.005
    cloud_close = point.max(0)<.005
    success = stable & close & cloud_close
    # A 10 mm vertical command also requires genuine clearance over the support.
    vertical = (offset[:,2]>.009)&(np.linalg.norm(offset[:,:2],axis=1)<1e-5)
    additional={}
    active=distance>1e-5
    improved=error[end].mean(0)<distance
    if 'target_rotation' in d:
        additional=turn_metrics(d,kind,ang)
        turning=additional['turning']
        active|=turning
        vertical&=~turning
        improved=np.where(turning,point.mean(0)*1000<additional['initial_cloud_mm'],improved)
        additional['turn_strict']=turning&success&(additional['angle_max_deg']<1.)
    success &= (~vertical|supported)
    return dict(free=free,dual=both.any(0),valid=valid,stable=stable,long=long,
                hard=hard.any(0),off=off.any(0),drop=dropped.any(0),raised=raised.any(0),
                supported=supported,within5=close,cloud5=cloud_close,success=success,
                active=active,improve=improved,
                fresh_count=good[end].sum(0),fraction=both[end].mean(0),
                initial_mm=distance*1000,mm=error[end].mean(0)*1000,cloud_mm=point.mean(0)*1000,
                mm_max=error[end].max(0)*1000,cloud_max=point.max(0)*1000,
                angle_deg=np.rad2deg(ang[end].mean(0)),gap_mm=d['gap'][end].clip(min=0).mean((0,2))*1e3,
                target_mm=offset*1e3,actual_mm=displacement*1e3,along_mm=along*1e3,
                pressure=force[end].mean((0,2)),peak=force.max((0,2)),
                support_N=d['impulse'][end,:,8,1].mean(0)/.02,**additional)


def summarize(stats, mask=None):
    out = {}
    if mask is None:
        mask = np.ones(len(stats['free']),dtype=bool)
    out['n'] = int(mask.sum())
    if not out['n']:
        return out
    for k, v in stats.items():
        if v.dtype==bool:
            out[k] = int(v[mask].sum())
        elif v.ndim==2:
            out[k] = v[mask].mean(0).tolist()
        else:
            out[k] = float(v[mask].mean())
    out['p95_mm'] = float(np.percentile(stats['mm'][mask],95))
    out['p95_peak_N'] = float(np.percentile(stats['peak'][mask],95))
    return out


def check_chain(d,step):
    q0 = d['initial']
    q = d['q']
    assert np.isfinite(q).all()
    np.testing.assert_allclose(q[:,:,-7:],d['qobj'],atol=1e-6)
    np.testing.assert_array_equal(d['raw'],d['mean'])
    cmd = np.tanh(d['raw'])*step
    np.testing.assert_allclose(cmd,d['delta'],atol=2e-7)
    prev = np.concatenate((q0[None,:,-19:-7],d['target'][:-1]),0)
    desired = (prev+cmd).clip(d['limits'][:,0],d['limits'][:,1])
    np.testing.assert_allclose(d['target'],desired,atol=4e-7,rtol=0)
    np.testing.assert_array_equal(d['servo'][:,:,:2],0.)
    last = np.concatenate((q0[None,:,-19:-7],d['servo'][:-1,:,2:]),0)
    slew = d['rate']*.02
    expected = last+(desired-last).clip(-slew,slew)
    np.testing.assert_allclose(expected,d['servo'][:,:,2:],atol=4e-6,rtol=0)
    return dict(target_error_rad=float(abs(desired-d['target']).max()),
                servo_error_rad=float(abs(expected-d['servo'][:,:,2:]).max()),
                actual_tracking_rms_rad=float(np.mean((q[:,:,-19:-7]-d['servo'][:,:,2:])**2)**.5),
                limited=int((np.abs(desired-last)>slew+1e-6).any(2).sum()))
