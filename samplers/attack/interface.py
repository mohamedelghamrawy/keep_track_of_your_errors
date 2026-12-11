import numpy as np
import ctypes
import scipy
import os

from util import get_rng, vprint
from .param import P_MLDSA44 as PARAM


local = os.path.dirname(os.path.abspath(__file__))

clib = (
    ctypes.CDLL(
        os.path.join(local, "PQClean/crypto_sign/ml-dsa-44/clean/libml-dsa-44_clean.so")
    )
    if PARAM.PQCLEAN_CLEAN_CRYPTO_ALGNAME == "ML-DSA-44"
    else ctypes.CDLL(
        os.path.join(local, "PQClean/crypto_sign/ml-dsa-65/clean/libml-dsa-65_clean.so")
    )
)
clib_leak = (
    ctypes.CDLL(os.path.join(local, "leak_mldsa-44.so"))
    if PARAM.PQCLEAN_CLEAN_CRYPTO_ALGNAME == "ML-DSA-44"
    else ctypes.CDLL(os.path.join(local, "leak_mldsa-65.so"))
)


def get_prior():
    range_secret = 2*PARAM.ETA + 1
    range_cs2 = 2*PARAM.BETA + 1
    pad = range_cs2 - range_cs2
    dists = np.array([1/range_secret for _ in range(PARAM.ETA+1)] +
                     [0 for _ in range(pad)] + [1/range_secret for _ in range(PARAM.ETA)])
    cs2dist = np.array([1] + [0 for _ in range(range_cs2 - 1)])
    for _ in range(PARAM.TAU):
        cs2dist = scipy.signal.fftconvolve(cs2dist, dists)
    dist = {i: 1 for i in range(-PARAM.GAMMA2//2 -
                                PARAM.BETA, PARAM.GAMMA2//2 + PARAM.BETA)}
    cdf = 0
    for x in range(2*PARAM.BETA):
        cdf += cs2dist[range_cs2 - x]
        dist[-PARAM.GAMMA2//2 - PARAM.BETA + x] = cdf
    cdf = 0
    for x in range(1, 2*PARAM.BETA + 1):
        cdf += cs2dist[range_cs2 - x]
        dist[PARAM.GAMMA2//2 + PARAM.BETA - x] = cdf
    sumd = sum(dist.values())
    dist = {i: dist[i]/sumd for i in dist}
    in_left = sum(dist[x] for x in range(
        -PARAM.GAMMA2//2 - PARAM.BETA, -PARAM.GAMMA2//2 + PARAM.BETA))
    # print(f"Probability of obtaining a relation: {in_left}")
    return dist, in_left


_, prior = get_prior()


def attack_key_gen(rng):
    rng = get_rng(rng)
    pk, sk, s1, s2 = keygen_rng(rng)
    return (pk, sk), s1, s2, rng


def attack_sample(m, q, leak_all, packed_key=None, rng=None, print_steps=5000, quiet=False, threads=1):
    assert q <= 1 and q >= 0, "q must be 0 < q <= 1"
    assert print_steps > 0, "print_steps must be greater than 0"
    if not 1 <= threads <= min(m, 255):
        raise ValueError("threads must be between 1 and min(m, 255)")
    p = q
    k = PARAM.K
    n = PARAM.N
    rng = get_rng(rng)
    if packed_key is None:
        packed_key, s1, s2, rng = attack_key_gen(rng)
        secret = s2
    else:
        secret = None
    pk, sk = packed_key[0], packed_key[1]
    rng = get_rng(rng)
    msg_py = rng.integers(low=0, high=256, size=32)
    rnd_py = rng.integers(low=0, high=256, size=32)
    msg_c = (ctypes.c_uint8 * 32)(*msg_py)
    rnd_c = (ctypes.c_uint8 * 32)(*rnd_py)
    ilwe_a = (ctypes.c_int32 * (n * m * k))()
    ineq_a = (ctypes.c_int32 * (n * m * k))()
    ilwe_b = (ctypes.c_int32 * (m * k))()
    ineq_b = (ctypes.c_int32 * (m * k))()
    signature_count = ctypes.c_size_t()
    clib_leak.leaky_sign.restype = ctypes.c_int
    clib_leak.leaky_sign.argtypes = [
        ctypes.POINTER(ctypes.c_int32),  # a_ilwe
        ctypes.POINTER(ctypes.c_int32),  # b_ilwe
        ctypes.POINTER(ctypes.c_int32),  # a_ineq
        ctypes.POINTER(ctypes.c_int32),  # b_ineq
        ctypes.c_int,  # m
        ctypes.POINTER(ctypes.c_uint8),  # msg
        ctypes.c_size_t,  # mlen
        ctypes.POINTER(ctypes.c_uint8),  # rnd
        ctypes.c_bool,  # leak_all
        ctypes.POINTER(ctypes.c_uint8),  # pk
        ctypes.POINTER(ctypes.c_uint8),  # sk
        ctypes.c_float,  # p
        ctypes.c_int,  # print_steps
        ctypes.c_int,  # thread_count
        ctypes.POINTER(ctypes.c_size_t),  # signature_count
    ]
    result = clib_leak.leaky_sign(
        ilwe_a,
        ilwe_b,
        ineq_a,
        ineq_b,
        m,
        msg_c,
        32,
        rnd_c,
        leak_all,
        pk,
        sk,
        q,
        print_steps,
        threads,
        ctypes.byref(signature_count),
    )
    if result != 0:
        raise RuntimeError("leaky_sign failed")
    vprint(quiet, "")
    a_ilwe = np.frombuffer(ilwe_a, dtype=np.int32).reshape(PARAM.K, m, PARAM.N)
    a_ineq = np.frombuffer(ineq_a, dtype=np.int32).reshape(PARAM.K, m, PARAM.N)
    b_ilwe = np.frombuffer(ilwe_b, dtype=np.int32).reshape(PARAM.K, m)
    b_ineq = np.frombuffer(ineq_b, dtype=np.int32).reshape(PARAM.K, m)
    vprint(quiet, f"Probability of obtaining a correct relation at accuracy {q}: {p}")
    return (a_ilwe, b_ilwe), (a_ineq, b_ineq), packed_key, secret, p, signature_count.value


def keygen():
    pk_bytes = (ctypes.c_uint8 * PARAM.PQCLEAN_CLEAN_CRYPTO_PUBLICKEYBYTES)()
    sk_bytes = (ctypes.c_uint8 * PARAM.PQCLEAN_CLEAN_CRYPTO_SECRETKEYBYTES)()
    clib.PQCLEAN_MLDSA44_CLEAN_crypto_sign_keypair(pk_bytes, sk_bytes)
    return pk_bytes, sk_bytes


def keygen_rng(rng):
    # Allocate buffers
    seedbuf = bytearray(2 * PARAM.SEEDBYTES + PARAM.CRHBYTES)
    tr = (ctypes.c_uint8 * PARAM.TRBYTES)()
    pk = (ctypes.c_uint8 * PARAM.PQCLEAN_CLEAN_CRYPTO_PUBLICKEYBYTES)()
    sk = (ctypes.c_uint8 * PARAM.PQCLEAN_CLEAN_CRYPTO_SECRETKEYBYTES)()
    mat = (polyvecl * PARAM.K)()
    s1 = polyvecl()
    s1hat = polyvecl()
    s2 = polyveck()
    t1 = polyveck()
    t0 = polyveck()

    # -------------------------------------------------------------------------
    # Get randomness for rho, rhoprime and key
    # -------------------------------------------------------------------------
    seedbuf[: PARAM.SEEDBYTES] = rng.integers(
        0, 256, size=PARAM.SEEDBYTES, dtype=np.uint8
    ).tolist()

    seedbuf[PARAM.SEEDBYTES + 0] = PARAM.K
    seedbuf[PARAM.SEEDBYTES + 1] = PARAM.L

    buf_ptr = (ctypes.c_uint8 * len(seedbuf)).from_buffer(seedbuf)

    clib.shake256(
        buf_ptr,
        ctypes.c_size_t(2 * PARAM.SEEDBYTES + PARAM.CRHBYTES),
        buf_ptr,
        ctypes.c_size_t(PARAM.SEEDBYTES + 2),
    )

    rho = (ctypes.c_uint8 * PARAM.SEEDBYTES).from_buffer(seedbuf, 0)
    rhoprime = (ctypes.c_uint8 * PARAM.CRHBYTES).from_buffer(seedbuf, PARAM.SEEDBYTES)
    key = (ctypes.c_uint8 * PARAM.SEEDBYTES).from_buffer(
        seedbuf, PARAM.SEEDBYTES + PARAM.CRHBYTES
    )

    # -------------------------------------------------------------------------
    # Expand matrix
    # -------------------------------------------------------------------------
    clib.PQCLEAN_MLDSA44_CLEAN_polyvec_matrix_expand(mat, rho)

    # -------------------------------------------------------------------------
    # Sample short vectors s1 and s2
    # -------------------------------------------------------------------------
    clib.PQCLEAN_MLDSA44_CLEAN_polyvecl_uniform_eta(ctypes.byref(s1), rhoprime, 0)
    clib.PQCLEAN_MLDSA44_CLEAN_polyveck_uniform_eta(ctypes.byref(s2), rhoprime, PARAM.L)

    # -------------------------------------------------------------------------
    # Matrix-vector multiplication
    # -------------------------------------------------------------------------
    ctypes.memmove(ctypes.addressof(s1hat), ctypes.addressof(s1), ctypes.sizeof(s1))
    clib.PQCLEAN_MLDSA44_CLEAN_polyvecl_ntt(ctypes.byref(s1hat))

    clib.PQCLEAN_MLDSA44_CLEAN_polyvec_matrix_pointwise_montgomery(
        ctypes.byref(t1), mat, ctypes.byref(s1hat)
    )

    clib.PQCLEAN_MLDSA44_CLEAN_polyveck_reduce(ctypes.byref(t1))
    clib.PQCLEAN_MLDSA44_CLEAN_polyveck_invntt_tomont(ctypes.byref(t1))

    # -------------------------------------------------------------------------
    # Add error vector s2
    # -------------------------------------------------------------------------
    clib.PQCLEAN_MLDSA44_CLEAN_polyveck_add(
        ctypes.byref(t1), ctypes.byref(t1), ctypes.byref(s2)
    )

    # -------------------------------------------------------------------------
    # Extract t1 and write public key
    # -------------------------------------------------------------------------
    clib.PQCLEAN_MLDSA44_CLEAN_polyveck_caddq(ctypes.byref(t1))
    clib.PQCLEAN_MLDSA44_CLEAN_polyveck_power2round(
        ctypes.byref(t1), ctypes.byref(t0), ctypes.byref(t1)
    )

    clib.PQCLEAN_MLDSA44_CLEAN_pack_pk(pk, rho, ctypes.byref(t1))

    # -------------------------------------------------------------------------
    # Compute H(rho, t1) and write secret key
    # -------------------------------------------------------------------------
    clib.shake256(tr, PARAM.TRBYTES, pk, PARAM.PQCLEAN_CLEAN_CRYPTO_PUBLICKEYBYTES)

    clib.PQCLEAN_MLDSA44_CLEAN_pack_sk(
        sk, rho, tr, key, ctypes.byref(t0), ctypes.byref(s1), ctypes.byref(s2)
    )

    return pk, sk, polyvec_to_list(s1), polyvec_to_list(s2)


def polyvec_to_list(p):
    return [pi.coeffs[:] for pi in p.vec[:]]


class poly(ctypes.Structure):
    _fields_ = [("coeffs", ctypes.c_int32 * PARAM.N)]


class polyvecl(ctypes.Structure):
    _fields_ = [("vec", poly * PARAM.L)]


class polyveck(ctypes.Structure):
    _fields_ = [("vec", poly * PARAM.K)]
