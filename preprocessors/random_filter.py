# Implemented by GPT-6 Sol

from hashlib import sha256

import numpy as np


class InequalityRandomFilter:
    def hash_data(self, data):
        digest = sha256()
        for coefficients, bound, p in data:
            digest.update(np.asarray(coefficients, dtype="<i8").tobytes())
            digest.update(np.asarray([bound, p], dtype="<f8").tobytes())
        return int.from_bytes(digest.digest(), "little")
    
    def filter(self, data, to_keep):
        seed = self.hash_data(data)
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(data), min(to_keep, len(data)), replace=False)
        return sorted(indices.tolist())
