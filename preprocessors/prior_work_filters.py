# Implements entropy-based filtering described in https://eprint.iacr.org/2025/276.
import numpy as np


class InequalityEntropyFilter:
    def __init__(self, key_prior, tau, p_corrects, filter_type):
        # Cache scores for each possible bound and distinct correctness probability.
        max_as = max(abs(v) for v in key_prior) * tau
        values = np.arange(-max_as, max_as + 1)
        self._scores = {}
        for p in set(p_corrects):
            for bound in values:
                weights = np.where(values <= bound, p, 1 - p).astype(float)
                weights /= weights.sum()
                weights = weights[weights > np.finfo(float).eps]
                self._scores[bound, p] = float(-np.sum(weights * np.log2(weights)))

    def filter(self, data, to_keep):
        entropies = [self._scores[bound, p] for _, bound, p in data]
        return sorted(range(len(data)), key=entropies.__getitem__)[:to_keep]
