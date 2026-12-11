"""Based on https://github.com/fgsect/concealed_ilwe/blob/main/regression/sampler.py
with two bug fixes:

1. In cilwe_generate_e: `error_size = 2*tau*eta` instead of `error_size = 4*tau` (See Footnote 5)

2. In cilwe_generate_e: `e[i] = rng.integers(low=-error_size, high=error_size + 1, size=1)` instead
of e_i = np.random.uniform(-4*tau, 4*tau)
"""
import numpy as np

from util import effective_concealment_rate, vprint, get_rng


def cilwe_keygen(length=256, eta=2, rng=None):
    """generates a key for n dimensions. n should be fixed to 1 for our experiments

    length: how many coefficients has the key?
    eta: draws coefficients between -eta and +eta

    returns the key"""
    rng = get_rng(rng)
    beta = rng.integers(low=-eta, high=eta+1, size=length)
    return beta


def cilwe_generate_A(n, p, tau, rng):
    """generates the data matrix:
    n: number of samples (Dilithium: m)
    p: dimensions (Dilithum: n)
    tau: the number of non-zeros in Data matrix (Dilithum tau)

    return the Data matrix (Dilithium: C)"""
    rng = get_rng(rng)
    A = np.zeros((n, p), dtype=int)
    for i in range(n):
        non_zero_indices = rng.choice(p, tau, replace=False)
        A[i, non_zero_indices] = rng.choice([-1, 1], tau)
    return A


def cilwe_generate_e(n, tau, eta, q, beta, A, rng):
    rng = get_rng(rng)

    error_size = 2*tau*eta
    filterthresh = tau

    e = np.zeros(n, dtype=int)
    for i in range(n):
        if rng.random() < q:
            # rejection sampling
            while True:
                e[i] = rng.integers(low=-error_size, high=error_size + 1, size=1)[0]
                b_i = A[i] @ beta + e[i]
                if np.abs(b_i) <= filterthresh:
                    break
    return e


def cilwe_sample(n, q, tau, beta, dim, eta, rng):
    rng = get_rng(rng)
    if beta is None:
        beta = cilwe_keygen(length=dim, eta=eta, rng=rng)

    A = cilwe_generate_A(n, dim, tau, rng)
    e = cilwe_generate_e(n, tau, eta, q, beta, A, rng)
    b = A @ beta + e

    filterthresh = tau

    #reject if b > filterthresh, keep promised length
    flag = True
    while flag:
        mask = np.abs(b) <= filterthresh
        if np.all(mask):
            break
        #filter
        b = b[mask]
        A = A[mask]
        e = e[mask]
        #generate missing equations without error
        A_prime = cilwe_generate_A(n-len(b), dim, tau, rng)
        b_prime = A_prime@beta
        #concat with next loop check if valid equations
        A = np.vstack([A,A_prime])
        b = np.concatenate([b, b_prime])
        e = np.concatenate([e, np.zeros_like(b_prime)])
    assert (A @ beta + e == b).all()

    # Sanity check: compute concealment rate
    quiet=True
    concealment_rate, concealed = effective_concealment_rate(list(zip(A, b)), beta)
    vprint(quiet, f"Effective concealment rate after CILWE sampling: {concealment_rate:.6f} ({concealed}/{n})")

    return A.tolist(), b.tolist(), beta
