import numpy as np

from util import fft_convolve_many


def compute_prior_as(a, s_dist):
    a = np.array([ai for ai in a if ai != 0], dtype=int)
    s_vals = np.array(list(s_dist.keys()), dtype=int)
    s_probs = np.array(list(s_dist.values()), dtype=float)

    max_a = max(a)
    max_s = max(abs(v) for v in s_dist.keys())
    length = int(2 ** np.ceil(np.log2(2 * max_a * len(a) * max_s + 1)))

    dists_a = np.zeros((len(a), length), dtype=float)

    for sj, pj in zip(s_vals, s_probs):
        prod_vals = a * sj
        idx = prod_vals % length
        np.add.at(dists_a, (np.arange(len(a)), idx), pj)

    post_array = fft_convolve_many(dists_a, length)
    post_array /= post_array.sum()

    signed_idx = np.arange(length)
    signed_vals = np.where(signed_idx <= length // 2, signed_idx, signed_idx - length)
    prior = {int(v): float(p) for v, p in zip(signed_vals, post_array) if p > 0.0000001}
    return prior


def info_gain(dist_as, dist):
    """KL(posterior || prior) of <a, s> after observing one hint with likelihood `dist`."""
    z_n = sum(dist_as.get(x, 0.0) * px for x, px in dist.items())
    if z_n <= 0.0:
        return -np.inf
    expected_log_lik = (
        sum(
            dist_as.get(x, 0.0) * px * np.log2(px)
            for x, px in dist.items() 
            if px > 0.0
        ) 
        / z_n
        )
    return expected_log_lik - np.log2(z_n)


def filter_dists(a_s, dists, dist_s, to_keep):
    scores = [info_gain(compute_prior_as(a, dist_s), dict(dist)) for a, dist in zip(a_s, dists)]
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    a_s_filtered = [a_s[i] for i in order[:to_keep]]
    dists_filtered = [dists[i] for i in order[:to_keep]]
    return a_s_filtered, dists_filtered


class InequalityInfoGain:
    """Rank inequality hints by their information gain about <a, s>."""

    def __init__(self, key_prior, tau, p_corrects):
        # Cache scores for each possible bound and distinct correctness probability.
        dist_as = compute_prior_as([1] * tau, key_prior)
        max_as = max(abs(k) for k in key_prior) * tau
        self._scores = {}
        for p in set(p_corrects): # Simulations in filter_attack use only one value of q, i.e., len(p_correct) = 1
            for bound in range(-max_as, max_as + 1):
                likelihood = {
                    x: p if x <= bound else 1 - p
                    for x in range(-max_as, max_as + 1)
                }
                self._scores[bound, p] = info_gain(dist_as, likelihood)

    def score(self, bound, p):
        return self._scores[bound, p]

    def filter(self, data, to_keep):
        # Return indices of the most informative relations with highest score first.
        scores = [self.score(bound, p) for _, bound, p in data]
        order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:to_keep]
        return order
