import numpy as np
from dist_types import DistType
from util import get_rng, vprint

from .distributions import sample_bino_vec, sample_discrete_gaussian


def ilwe_sample(n, m, dist_a, dist_e, dist_s, tau, s, rng, quiet=False):
    rng = get_rng(rng)
    vprint(quiet, "Sampling key..")
    if s is None:
        s = ilwe_keygen(n, dist_s, rng=rng)
    else:
        s = np.array(s)
    vprint(quiet, f"Sampling a ({tau=}, {dist_a[1]=})..")
    a = np.reshape(np.zeros(n * m, dtype=np.int64), shape=(m, n))
    for i in range(m):
        idx = rng.choice(n, size=tau, replace=False)
        if dist_a[0] is DistType.BINOMIAL:
            a[i][idx] = np.array(sample_bino_vec(dist_a[1], tau, rng))
        elif dist_a[0] is DistType.UNIFORM:
            a[i][idx] = rng.integers(-dist_a[1], dist_a[1] + 1, size=tau)
        elif dist_a[0] is DistType.DGAUSSIAN:
            a[i][idx] = sample_discrete_gaussian(dist_a[1], tau, rng)
        else:
            raise ValueError
    vprint(quiet, "Sampling error..")
    if dist_e[0] is DistType.BINOMIAL:
        e = np.array(sample_bino_vec(dist_e[1], m, rng))
    elif dist_e[0] is DistType.UNIFORM:
        e = rng.integers(low=-dist_e[1], high=dist_e[1] + 1, size=m)
    elif dist_e[0] is DistType.DGAUSSIAN:
        e = sample_discrete_gaussian(dist_e[1], size=m, rng=rng)
    else:
        raise ValueError
    vprint(quiet, "Done sampling.")
    z = (a @ s + e).tolist()
    return a.tolist(), z, s.tolist(), e.tolist()


def ilwe_keygen(length, dist, rng=None):
    rng = get_rng(rng)
    if dist[0] is DistType.BINOMIAL:
        key = np.array(sample_bino_vec(dist[1], length, rng))
    elif dist[0] is DistType.UNIFORM:
        key = rng.integers(low=-dist[1], high=dist[1] + 1, size=length)
    elif dist[0] is DistType.DGAUSSIAN:
        key = sample_discrete_gaussian(dist[1], size=length, rng=rng)
    else:
        raise ValueError
    return key
