import scipy
import numpy as np
from collections import deque
from tqdm import tqdm
from util import compare_guess


def solve_bp(bp, max_iter, key, abort_n=5, abort_eps=0.001, quiet=False):
    distance = None
    correct = None
    guess = None
    pbar = tqdm(range(max_iter), dynamic_ncols=True) if not quiet else range(max_iter)
    hist = deque(maxlen=abort_n)
    correct_hist = deque(maxlen=abort_n)
    for _ in pbar:
        bp.propagate()
        dists = bp.get_results()
        guess, avg_ent, correct, distance = get_stats(dists, key)
        if not quiet:
            pbar.set_description(
                f"Entropy: {avg_ent:.4f}; Correct: {correct}; Distance: {distance}"
            )
        hist.append(avg_ent)
        correct_hist.append(correct)
        converged = (
            len(hist) == abort_n
            and max(hist) - min(hist) < abort_eps
            and correct <= min(correct_hist)
        )
        converged = converged or avg_ent <= 0 or correct == len(key) or distance == 0
        if converged:
            break
    if not quiet:
        pbar.close()
    return guess


def get_stats(dists, key):
    dists = np.asarray(dists)
    avg_ent = np.mean(scipy.stats.entropy(dists, axis=1))
    guess = np.argmax(dists, axis=1)
    guess = np.where(guess > dists.shape[1] / 2, guess - dists.shape[1], guess)
    distance, correct = compare_guess(guess, key)
    return guess, avg_ent, correct, distance


def prior_to_ls(prior):
    max_key = max(abs(k) for k in prior)
    prior_ls = [0 for _ in range(2 * max_key + 1)]
    for v in prior:
        idx = v % (2 * max_key + 1)
        prior_ls[idx] = prior[v]
    return prior_ls
