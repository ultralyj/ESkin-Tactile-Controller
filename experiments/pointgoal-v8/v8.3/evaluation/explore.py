"""V8.3. Optional AR(1) Gaussian PPO exploration. Inference remains the mean action."""
import math
import torch


def correlate(white,rho):
    if not 0.<=rho<1.:
        raise ValueError('Expected 0 <= rho < 1')
    if rho==0.:
        return white
    scale=math.sqrt(1-rho*rho)
    noise=white.clone()
    for t in range(1,len(noise)):
        noise[t].mul_(scale).add_(noise[t-1],alpha=rho)
    return noise


def history_terms(x,u,ids,rho,sigma):
    # Before flattening, keep the previous sample in the SAME physical world.
    # A missing predecessor is the first step, which has marginal std sigma.
    if not 0.<rho<1. or sigma<=0:
        raise ValueError('Invalid noise model')
    worlds=x.shape[1]
    prev=(ids-worlds).clamp_min(0)
    a=(ids>=worlds).to(dtype=x.dtype)[:,None]*rho
    sd=sigma*(1-a.square()).sqrt()
    px=x.flatten(0,1)[prev]
    pu=u.flatten(0,1)[prev]
    return px,pu,a,sd,prev


def conditional(mean,previous_mean,previous_raw,rho):
    # The anchor is the observed previous action, fixed under both policies.
    return mean+rho*(previous_raw-previous_mean)
