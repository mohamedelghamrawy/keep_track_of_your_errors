from enum import Enum
from pathlib import Path
import resource
import sys
import numpy as np
import click


def vprint(disable, *args, **kwargs):
    if not disable:
        print(*args, **kwargs)


def peak_ram_gb():
    if sys.platform == "linux":
        # Fix suggested by GPT-6 Sol
        # VmHWM avoids inheriting the parent's peak across fork/exec.
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024 / 1e9
        raise RuntimeError("VmHWM is missing from /proc/self/status")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak * (1 if sys.platform == "darwin" else 1024) / 1e9


def compare_guess(guess, key):
    distance = float(np.linalg.norm(guess - key))
    correct = sum(1 if g == k else 0 for g, k in zip(guess, key))
    return distance, correct


def actual_residuals(relations, key):
    coefficients, observations = zip(*relations)
    coefficients = np.asarray(coefficients, dtype=np.int64)
    observations = np.asarray(observations, dtype=np.int64)
    key = np.asarray(key, dtype=np.int64)
    return observations - coefficients @ key


def effective_concealment_rate(relations, key):
    residuals = actual_residuals(relations, key)
    concealed = np.count_nonzero(residuals)
    return concealed / residuals.size, concealed


def from_compl(v, sz_msg):
    if v > sz_msg/2:
        return v - sz_msg
    else:
        return v


def to_compl(v, sz):
    return v if v >= 0 else v + sz


def get_rng(rng):
    if rng is None:
        rng = np.random.default_rng()
    return rng


def fft_convolve_many(dists, length):
    prod = None
    for arr in dists:
        arr_hat = np.fft.rfft(arr)
        if prod is None:
            prod = arr_hat
        else:
            prod *= arr_hat

    out = np.fft.irfft(prod, n=length)
    out[out < 0] = 0.0
    return out


class EnumChoice(click.ParamType):
    """
    Click parameter type that converts CLI strings into Enum members.
    """
    name = "enum"

    def __init__(self, enum: type[Enum]):
        self.enum = enum
        self.choices = [e.value for e in enum]

    def convert(self, value, param, ctx):
        try:
            return self.enum(value)
        except ValueError:
            self.fail(
                f"invalid choice: {value}. "
                f"(choose from {', '.join(self.choices)})",
                param,
                ctx,
            )

