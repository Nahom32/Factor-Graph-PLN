"""Fixed-law moments from the original pairwise factors, without BP or CPT copies."""
from collections import Counter
from itertools import product
from statistics import mean, stdev

from .parameters import from_stv

SCRAMBLES = 8
POWER = 11
SEED = 1977


def component(source,target,edges):
    """Condition the source, sum single-parent leaves and cancel disconnected mass."""
    incoming = Counter(b for _,_,a,b,c in edges)
    keep = {target}
    while True:
        more = keep | {a for _,_,a,b,c in edges if b in keep and a!=source}
        more |= {b for _,_,a,b,c in edges if a in keep and incoming[b]>1}
        if more==keep:
            return [r for r in edges if r[3] in keep]
        keep = more


def conditional(source,target,edges,p):
    """Enumerate remaining binary assignments for each row of link probabilities."""
    import numpy as np
    nodes = sorted({b for _,_,a,b,c in edges})
    if len(nodes)>10:
        raise ValueError('enumeration budget exceeded')
    mass = np.zeros((2,len(p)))
    for bits in product((0,1),repeat=len(nodes)):
        state = dict(zip(nodes,bits))
        state[source] = 1
        w = np.ones(len(p))
        for j,(_,_,a,b,_) in enumerate(edges):
            prob = p[:,j] if state[a] else .02
            w *= prob if state[b] else 1-prob
        mass[state[target]] += w
    z = mass.sum(axis=0)
    if not np.all(z>0):
        raise ValueError('undefined fixed-law conditional')
    return mass[1]/z


def reference(source,target,edges):
    edges = component(source,target,edges)
    laws = [from_stv(1,e[4]) for e in edges]
    if len(edges)==2:
        # Predictive path with no competing likelihoods after elimination.
        p,q = (law.moments for law in laws)
        m = .02*(1-p.mean)+p.mean*q.mean
        second = ((p.mean**2+p.variance)*(q.mean**2+q.variance)
                  + 2*.02*q.mean*(p.mean*(1-p.mean)-p.variance)
                  + .02**2*((1-p.mean)**2+p.variance))
        return dict(method='analytic',mean=m,variance=max(0.,second-m*m),mean_se=0.,variance_se=0.)

    from scipy.special import betaincinv
    from scipy.stats import qmc
    samples = []
    for seed in range(SEED,SEED+SCRAMBLES):
        points = qmc.Sobol(len(edges),scramble=True,seed=seed).random_base2(POWER)
        for j,law in enumerate(laws):
            points[:,j] = (law.point if law.shapes is None else
                           betaincinv(*law.shapes,points[:,j]))
        samples.append(conditional(source,target,edges,points))
    m = mean(float(s.mean()) for s in samples)
    variances = [float(((s-m)**2).mean()) for s in samples]
    return dict(method='sobol',mean=m,variance=mean(variances),
                mean_se=stdev(float(s.mean()) for s in samples)/SCRAMBLES**.5,
                variance_se=stdev(variances)/SCRAMBLES**.5)
