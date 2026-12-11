import numpy as np

from util import get_rng


def norm_pdf(mu, sigma):
    return (
        lambda x: 1
        / sigma
        * 0.3989422804014327
        * np.exp(-((x - mu) ** 2) / (2 * sigma**2))
    )


def sample_bino_vec(eta, size, rng):
    bits = rng.integers(low=0, high=2, size=2*eta*size)
    k = 2*eta
    return [sum(bits[k*i:k*i+eta]) - sum(bits[k*i+eta:k*i+2*eta]) for i in range(size)]


def sample_discrete_gaussian(sigma, size=1, rng=None):
    rng = get_rng(rng)
    dist, _ = get_discrete_gaussian(sigma)
    v, p = zip(*dist.items())
    return rng.choice(v, p=p, size=size)


discrete_gaussian_cache = {}
def get_discrete_gaussian(sigma):
    if discrete_gaussian_cache.get(sigma) is not None:
        return discrete_gaussian_cache[sigma]
    si = np.ceil(sigma)
    dist = {}
    for x in range(-5 * si, 5 * si + 1):
        p = norm_pdf(0, sigma)(x)
        dist[x] = p
    s = sum(dist[x] for x in dist)
    dist = {x: dist[x] / s for x in dist}
    max_error = max(dist.keys())
    assert max_error == 5 * si, f"{max_error=}, {5*si=}"
    discrete_gaussian_cache[sigma] = (dist, max_error)
    return dist, max_error


def bootle_table3_secret(n, rng):
    assert n == 256
    weight = int(np.ceil(0.15 * n))
    secret = np.zeros(n, dtype=int)
    idx = rng.choice(n, size=2 * weight, replace=False)
    secret[idx[:weight]] = rng.choice([-1, 1], size=weight)
    secret[idx[weight:]] = rng.choice([-2, 2], size=weight)
    return secret.tolist()


def bootle_table3_prior(n):
    assert n == 256
    weight = int(np.ceil(0.15 * n))
    return {
        -2: weight / (2 * n),
        -1: weight / (2 * n),
        0: (n - 2 * weight) / n,
        1: weight / (2 * n),
        2: weight / (2 * n),
    }
