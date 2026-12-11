import enum
import numpy as np

from util import vprint
from .solver import Solver
from samplers import PARAM
from noise_type import NoiseType


class ScaleMode(enum.Enum):
    DISABLED = 0
    UNKNOWN = 1
    KNOWN = 2


class LinRegSolver(Solver):
    def __init__(self, key, scale_mode, noise_dist, quiet=False):
        self.key = key
        self.scale_mode = scale_mode
        self.noise_dist = noise_dist
        super().__init__("LinReg", key, quiet)
        self.z = None

    def add_relations(self, a, z):
        a = np.asarray(a)
        z = np.asarray(z)
        if len(a) != len(z):
            raise ValueError("a and z must contain the same number of relations")
        if self.z is None:
            self.data, self.z = a, z
        else:
            self.data = np.concatenate((self.data, a))
            self.z = np.concatenate((self.z, z))
        vprint(self.quiet, f"Adding {len(a)} relations for {self.name} solver")

    def construct(self):
        a, z = self.data, self.z

        def solver(_k):
            return solve_ilwe_linreg(a, z, self.scale_mode, self.noise_dist)

        vprint(self.quiet, f"Solver constructed with scale mode {self.scale_mode}")
        super().construct(solver)


def solve_ilwe_linreg(a, z, scale_mode, noise_dist):
    s_estimate, _, _, _ = np.linalg.lstsq(a, z, rcond=None)
    scale = get_linreg_scale(s_estimate, scale_mode, noise_dist)
    s_estimate = s_estimate / scale
    s_estimate_rounded = np.round(s_estimate)
    return s_estimate_rounded


def get_linreg_scale(s_estimate, scale_mode, noise_dist):
    """For prob noise, noise_param is the bit-correctness probability:
    noise_param = 1 - bit_error_rate and
    scale = 2*noise_param - 1.
    """
    if scale_mode is ScaleMode.DISABLED:
        return 1.0
    if scale_mode == ScaleMode.KNOWN:
        noise_type, noise_param = noise_dist[0], noise_dist[1]
        if noise_type is NoiseType.PROB:
            scale = 2 * noise_param - 1
        else:
            raise ValueError("known linear scaling is only defined for prob noise")
        if scale <= 0:
            raise ValueError(f"known linear scale must be positive, got {scale}")
        return scale
    if scale_mode == ScaleMode.UNKNOWN:
        expected_norm = np.sqrt(PARAM.ETA * (PARAM.ETA + 1) * PARAM.N / 3)
        scale = np.linalg.norm(s_estimate) / expected_norm
        if scale <= 0:
            raise ValueError(f"estimated scale must be positive, got {scale}")
        return scale
    raise ValueError(f"Unknown linear-regression scale mode: {scale_mode}")
