#include "fips202.h"
#include "packing.h"
#include "params.h"
#include "poly.h"
#include "polyvec.h"
#include "sign.h"
#include "symmetric.h"
#include <assert.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

typedef struct {
  int32_t *a_ilwe;
  int32_t *b_ilwe;
  int32_t *a_ineq;
  int32_t *b_ineq;
  unsigned int m;
  size_t mlen;
  int print_steps;
  bool leak_all;
  const uint8_t *pk;
  const uint8_t *sk;
  float q;
} samplers_context;

typedef struct {
  samplers_context *context;
  unsigned int start;
  unsigned int target;
  size_t signatures;
  uint8_t msg[32];
  uint8_t rnd[RNDBYTES];
} worker_args;

int PQCLEAN_MLDSA44_CLEAN_crypto_sign_ctx_leak(
    uint8_t *sm, size_t *smlen, const uint8_t *m, size_t mlen,
    const uint8_t *ctx, size_t ctxlen, const uint8_t *sk, uint8_t *leak,
    polyveck *leakage_target, polyveck *r_tilda_copy, poly *cp_copy,
    uint8_t *rnd);

int32_t PQCLEAN_MLDSA44_CLEAN_decompose_leak(int32_t *a0, int32_t a,
                                             uint8_t *leak);

void PQCLEAN_MLDSA44_CLEAN_poly_decompose_leak(poly *a1, poly *a0,
                                               const poly *a, uint8_t *leak);

void PQCLEAN_MLDSA44_CLEAN_polyveck_decompose_leak(polyveck *v1, polyveck *v0,
                                                   const polyveck *v,
                                                   uint8_t *leak);

uint8_t apply_noise(uint8_t bit, float probability_correct, uint32_t random) {
  // Flips bit if random >= (p * (UINT32_MAX + 1.0))
  double threshold = (double)(probability_correct * ((double)UINT32_MAX + 1.0));
  if ((double)random >= threshold) {
    return bit ^ 1;
  }
  return bit;
}

int32_t mod_centered(int32_t x) {
  x %= Q;
  if (x < 0) {
    x += Q;
  }
  if (x > Q / 2) {
    x -= Q;
  }
  return x;
}

void challenge_row(int32_t a[N], const poly *c, unsigned int j) {
  for (unsigned int i = 0; i < N; i++) {
    if (i <= j) {
      a[i] = c->coeffs[j - i];
    } else {
      a[i] = -c->coeffs[N + j - i];
    }
  }
}

bool extract_ilwe(int32_t c[N], int32_t *b, uint8_t bit) {
  if ((bit == 0 && *b >= BETA) || (bit == 1 && *b < -BETA)) {
    return false; // Discard non-informative samples
  }

  if (bit == 0) {
    *b -= BETA;
  } else {
    *b += BETA;
  }

  for (unsigned int i = 0; i < N; i++) {
    c[i] = -c[i]; // Negate challenge vector
  }

  return true;
}

bool extract_ineq(int32_t c[N], int32_t *b, uint8_t bit) {
  int32_t threshold = mod_centered(*b);

  if (bit == 0) {
    for (unsigned int i = 0; i < N; i++) {
      c[i] = -c[i]; // Negate challenge vector
    }
    threshold = -threshold;
  } else {
    threshold -= 1;
  }

  if (threshold < BETA) {
    *b = threshold;
    return true;
  }

  return false; // Discard non-informative samples
}

bool all_counts_reached_target(const unsigned int counts[K],
                               unsigned int target) {
  for (unsigned int k = 0; k < K; k++) {
    if (counts[k] != target) {
      return false;
    }
  }
  return true;
}

void unpack_t0(polyveck *t0, const uint8_t *sk) {
  uint8_t rho[SEEDBYTES], tr[TRBYTES], key[SEEDBYTES];
  polyvecl s1;
  polyveck s2;

  PQCLEAN_MLDSA44_CLEAN_unpack_sk(rho, tr, key, t0, &s1, &s2, sk);
}

void recompute_r_tilda(polyveck *r_tilda, const polyvecl *z,
                              const polyveck *h, const uint8_t c[CTILDEBYTES],
                              const uint8_t *pk, const uint8_t *sk) {
  // Recompute \tilde r = Az - c(2^d * t1) - ct0 - 2*GAMMA2*w1
  uint8_t rho[SEEDBYTES];
  poly cp;
  polyvecl mat[K], z_hat;
  polyveck t0, t1, ct0, w1;

  PQCLEAN_MLDSA44_CLEAN_unpack_pk(rho, &t1, pk);
  unpack_t0(&t0, sk);

  PQCLEAN_MLDSA44_CLEAN_poly_challenge(&cp, c);
  PQCLEAN_MLDSA44_CLEAN_polyvec_matrix_expand(mat, rho);

  z_hat = *z;
  PQCLEAN_MLDSA44_CLEAN_polyvecl_ntt(&z_hat);
  PQCLEAN_MLDSA44_CLEAN_polyvec_matrix_pointwise_montgomery(&w1, mat, &z_hat);

  PQCLEAN_MLDSA44_CLEAN_poly_ntt(&cp);
  PQCLEAN_MLDSA44_CLEAN_polyveck_shiftl(&t1);
  PQCLEAN_MLDSA44_CLEAN_polyveck_ntt(&t1);
  PQCLEAN_MLDSA44_CLEAN_polyveck_pointwise_poly_montgomery(&t1, &cp, &t1);
  PQCLEAN_MLDSA44_CLEAN_polyveck_sub(&w1, &w1, &t1);
  PQCLEAN_MLDSA44_CLEAN_polyveck_reduce(&w1);
  PQCLEAN_MLDSA44_CLEAN_polyveck_invntt_tomont(&w1);
  
  PQCLEAN_MLDSA44_CLEAN_polyveck_ntt(&t0);
  PQCLEAN_MLDSA44_CLEAN_polyveck_pointwise_poly_montgomery(&ct0, &cp, &t0);
  PQCLEAN_MLDSA44_CLEAN_polyveck_invntt_tomont(&ct0);
  PQCLEAN_MLDSA44_CLEAN_polyveck_sub(r_tilda, &w1, &ct0);
  PQCLEAN_MLDSA44_CLEAN_polyveck_caddq(&w1);
  PQCLEAN_MLDSA44_CLEAN_polyveck_use_hint(&w1, &w1, h);
  for (unsigned int i = 0; i < K; i++) {
    for (unsigned int j = 0; j < N; j++) {
      r_tilda->vec[i].coeffs[j] -= 2 * GAMMA2 * w1.vec[i].coeffs[j];
    }
  }
  PQCLEAN_MLDSA44_CLEAN_polyveck_reduce(r_tilda);
}

void *generate_relations(void *arg) {
  worker_args *work = arg;
  samplers_context *context = work->context;
  poly cp_copy;     // Copy of leaked challenge
  polyveck leakage_target; // Coefficients whose signs leak when leak_all is set (y or w0)
  polyveck r_tilda; // Copy of r_tilda (avoids recomputation from pk)
  polyveck recomputed_r_tilda; // For unpack_sig
  polyvecl z; // For unpack_sig
  polyveck h; // For unpack_sig
  uint8_t c[CTILDEBYTES]; // For unpack_sig
  uint8_t sig[PQCLEAN_MLDSA44_CLEAN_CRYPTO_BYTES + context->mlen]; // Serialized signature
  size_t smlen;                                       // Signature length
  uint8_t leak[K * N]; // Leakage at each coefficient index
  uint8_t
      signature_rnd[RNDBYTES];  // Per signature randomness, generated from rnd
  uint32_t noise[K * N];        // Bitstream for apply_noise
  unsigned int counts[K] = {0}; // Number of generated relations per polynomial

  shake256(signature_rnd, sizeof(signature_rnd), work->rnd, RNDBYTES);
  shake256(work->msg, context->mlen, work->msg, context->mlen);

  while (!all_counts_reached_target(counts, work->target)) {
    // Generate signature
    shake256((uint8_t *)noise, sizeof(noise), signature_rnd,
             sizeof(signature_rnd));
    PQCLEAN_MLDSA44_CLEAN_crypto_sign_ctx_leak(sig, &smlen, work->msg, context->mlen, NULL, 0,
                                               context->sk, leak, &leakage_target, &r_tilda,
                                               &cp_copy, signature_rnd);

    if (PQCLEAN_MLDSA44_CLEAN_unpack_sig(c, &z, &h, sig)) {
      return NULL;
    }
    // recompute_r_tilda(&recomputed_r_tilda, &z, &h, c, context->pk, context->sk);
    // assert(memcmp(r_tilda.vec, recomputed_r_tilda.vec,sizeof(r_tilda.vec)) == 0);

    // Loop over polynomials
    for (unsigned int k = 0; k < K; k++) {
      // Loop over coefficients
      for (unsigned int j = 0; j < N && counts[k] < work->target; j++) {
        uint8_t bit;
        if (context->leak_all) {
          bit = leakage_target.vec[k].coeffs[j] < 0; // Leak sign bit
        } else {
          bit = leak[k * N + j]; // Leak sign bit of w0 when w1=0 (only for all_bits=False)
        }

        if (bit > 1) {
          continue; // No leakage, continue to next coefficient (only for all_bits=False)
        }

        int32_t relation_value = r_tilda.vec[k].coeffs[j];

        if (relation_value < -BETA || relation_value >= BETA) {
          continue; // Non-informative relation
        }

        bit = apply_noise(bit, context->q, noise[k * N + j]);

        size_t relation_idx = (size_t)k * context->m + work->start + counts[k];
        int32_t *row_ilwe = context->a_ilwe + relation_idx * N;
        int32_t *row_ineq = context->a_ineq + relation_idx * N;

        context->b_ilwe[relation_idx] = relation_value;
        context->b_ineq[relation_idx] = -context->b_ilwe[relation_idx];

        challenge_row(row_ilwe, &cp_copy, j);
        memcpy(row_ineq, row_ilwe, N * sizeof(*row_ineq));

        bool keep_ilwe = extract_ilwe(row_ilwe, &context->b_ilwe[relation_idx], bit);
        bool keep_ineq = extract_ineq(row_ineq, &context->b_ineq[relation_idx], bit);
        if (keep_ilwe != keep_ineq) {
          fprintf(stderr,
                  "extract mismatch: k=%u j=%u bit=%u b=%d ilwe=%d ineq=%d\n",
                  k, j, bit, relation_value, keep_ilwe, keep_ineq);
        }
        if (!keep_ilwe) {
          continue;
        }
        counts[k]++;
      }
    }

    if (work->start == 0) {
      static int last_printed = -1;
      int progress = counts[0] * context->m / work->target;
      if (progress / context->print_steps != last_printed / context->print_steps) {
        last_printed = progress;
        printf("\r%i/%u\033[K", progress, context->m);
        fflush(stdout);
      }
    }

    // Prepare for next signature
    shake256(signature_rnd, sizeof(signature_rnd), signature_rnd,
             sizeof(signature_rnd));
    shake256(work->msg, context->mlen, work->msg, context->mlen);
    work->signatures++;
  }

  return arg;
}

/*************************************************
 * Name:        crypto_sign_signature
 *
 * Description: Computes signature.
 *
 * Arguments:   - uint8_t *sig:   pointer to output signature (of length
 * PQCLEAN_MLDSA44_CLEAN_CRYPTO_BYTES)
 *              - size_t *siglen: pointer to output length of signature
 *              - uint8_t *m:     pointer to message to be signed
 *              - size_t mlen:    length of message
 *              - uint8_t *ctx:   pointer to context string
 *              - size_t ctxlen:  length of context string
 *              - uint8_t *sk:    pointer to bit-packed secret key
 *
 * Returns 0 (success) or -1 (context string too long)
 **************************************************/
int PQCLEAN_MLDSA44_CLEAN_crypto_sign_signature_ctx_leak(
    uint8_t *sig, size_t *siglen, const uint8_t *m, size_t mlen,
    const uint8_t *ctx, size_t ctxlen, const uint8_t *sk, uint8_t *leak,
    polyveck *leakage_target, polyveck *r_tilda_copy, poly *cp_copy,
    const uint8_t *external_rnd) {
  unsigned int n;
  uint8_t seedbuf[2 * SEEDBYTES + TRBYTES + RNDBYTES + 2 * CRHBYTES];
  uint8_t *rho, *tr, *key, *rnd, *mu, *rhoprime;
  uint16_t nonce = 0;
  polyvecl mat[K], s1, y, z;
  polyveck t0, s2, w1, w0, h;
  poly cp;
  shake256incctx state;

  if (ctxlen > 255) {
    return -1;
  }

  rho = seedbuf;
  tr = rho + SEEDBYTES;
  key = tr + TRBYTES;
  rnd = key + SEEDBYTES;
  mu = rnd + RNDBYTES;
  rhoprime = mu + CRHBYTES;
  PQCLEAN_MLDSA44_CLEAN_unpack_sk(rho, tr, key, &t0, &s1, &s2, sk);

  /* Compute mu = CRH(tr, 0, ctxlen, ctx, msg) */
  mu[0] = 0;
  mu[1] = (uint8_t)ctxlen;
  shake256_inc_init(&state);
  shake256_inc_absorb(&state, tr, TRBYTES);
  shake256_inc_absorb(&state, mu, 2);
  shake256_inc_absorb(&state, ctx, ctxlen);
  shake256_inc_absorb(&state, m, mlen);
  shake256_inc_finalize(&state);
  shake256_inc_squeeze(mu, CRHBYTES, &state);
  shake256_inc_ctx_release(&state);

  memcpy(rnd, external_rnd, RNDBYTES);
  shake256(rhoprime, CRHBYTES, key, SEEDBYTES + RNDBYTES + CRHBYTES);

  /* Expand matrix and transform vectors */
  PQCLEAN_MLDSA44_CLEAN_polyvec_matrix_expand(mat, rho);
  PQCLEAN_MLDSA44_CLEAN_polyvecl_ntt(&s1);
  PQCLEAN_MLDSA44_CLEAN_polyveck_ntt(&s2);
  PQCLEAN_MLDSA44_CLEAN_polyveck_ntt(&t0);

rej:
  /* Sample intermediate vector y */
  PQCLEAN_MLDSA44_CLEAN_polyvecl_uniform_gamma1(&y, rhoprime, nonce++);

  /* Matrix-vector multiplication */
  z = y;
  PQCLEAN_MLDSA44_CLEAN_polyvecl_ntt(&z);
  PQCLEAN_MLDSA44_CLEAN_polyvec_matrix_pointwise_montgomery(&w1, mat, &z);
  PQCLEAN_MLDSA44_CLEAN_polyveck_reduce(&w1);
  PQCLEAN_MLDSA44_CLEAN_polyveck_invntt_tomont(&w1);

  /* Decompose w and call the random oracle */
  PQCLEAN_MLDSA44_CLEAN_polyveck_caddq(&w1);
  PQCLEAN_MLDSA44_CLEAN_polyveck_decompose_leak(&w1, &w0, &w1, leak);
  PQCLEAN_MLDSA44_CLEAN_polyveck_pack_w1(sig, &w1);

  shake256_inc_init(&state);
  shake256_inc_absorb(&state, mu, CRHBYTES);
  shake256_inc_absorb(&state, sig, K * POLYW1_PACKEDBYTES);
  shake256_inc_finalize(&state);
  shake256_inc_squeeze(sig, CTILDEBYTES, &state);
  shake256_inc_ctx_release(&state);
  PQCLEAN_MLDSA44_CLEAN_poly_challenge(&cp, sig);
  *cp_copy = cp;
  PQCLEAN_MLDSA44_CLEAN_poly_ntt(&cp);

  /* Compute z, reject if it reveals secret */
  PQCLEAN_MLDSA44_CLEAN_polyvecl_pointwise_poly_montgomery(&z, &cp, &s1);
  PQCLEAN_MLDSA44_CLEAN_polyvecl_invntt_tomont(&z);
  PQCLEAN_MLDSA44_CLEAN_polyvecl_add(&z, &z, &y);
  PQCLEAN_MLDSA44_CLEAN_polyvecl_reduce(&z);
  if (PQCLEAN_MLDSA44_CLEAN_polyvecl_chknorm(&z, GAMMA1 - BETA)) {
    goto rej;
  }

  /* Check that subtracting cs2 does not change high bits of w and low bits
   * do not reveal secret information */
  PQCLEAN_MLDSA44_CLEAN_polyveck_pointwise_poly_montgomery(&h, &cp, &s2);
  PQCLEAN_MLDSA44_CLEAN_polyveck_invntt_tomont(&h);
  memcpy(leakage_target->vec, w0.vec, sizeof(leakage_target->vec)); // Leak w0, used only in all_bits
  PQCLEAN_MLDSA44_CLEAN_polyveck_sub(&w0, &w0, &h);
  PQCLEAN_MLDSA44_CLEAN_polyveck_reduce(&w0);
  memcpy(r_tilda_copy->vec, w0.vec, sizeof(r_tilda_copy->vec)); // Return r_tilda to save recomputation time of \tilde r = Az-ct-\alpha w_1 
  if (PQCLEAN_MLDSA44_CLEAN_polyveck_chknorm(&w0, GAMMA2 - BETA)) {
    goto rej;
  }

  /* Compute hints for w1 */
  PQCLEAN_MLDSA44_CLEAN_polyveck_pointwise_poly_montgomery(&h, &cp, &t0);
  PQCLEAN_MLDSA44_CLEAN_polyveck_invntt_tomont(&h);
  PQCLEAN_MLDSA44_CLEAN_polyveck_reduce(&h);
  if (PQCLEAN_MLDSA44_CLEAN_polyveck_chknorm(&h, GAMMA2)) {
    goto rej;
  }

  PQCLEAN_MLDSA44_CLEAN_polyveck_add(&w0, &w0, &h);
  n = PQCLEAN_MLDSA44_CLEAN_polyveck_make_hint(&h, &w0, &w1);
  if (n > OMEGA) {
    goto rej;
  }

  /* Write signature */
  PQCLEAN_MLDSA44_CLEAN_pack_sig(sig, sig, &z, &h);
  *siglen = PQCLEAN_MLDSA44_CLEAN_CRYPTO_BYTES;
  return 0;
}

/*************************************************
 * Name:        crypto_sign
 *
 * Description: Compute signed message.
 *
 * Arguments:   - uint8_t *sm: pointer to output signed message (allocated
 *                             array with PQCLEAN_MLDSA44_CLEAN_CRYPTO_BYTES +
 * mlen bytes), can be equal to m
 *              - size_t *smlen: pointer to output length of signed
 *                               message
 *              - const uint8_t *m: pointer to message to be signed
 *              - size_t mlen: length of message
 *              - const uint8_t *ctx: pointer to context string
 *              - size_t ctxlen: length of context string
 *              - const uint8_t *sk: pointer to bit-packed secret key
 *
 * Returns 0 (success) or -1 (context string too long)
 **************************************************/
int PQCLEAN_MLDSA44_CLEAN_crypto_sign_ctx_leak(
    uint8_t *sm, size_t *smlen, const uint8_t *m, size_t mlen,
    const uint8_t *ctx, size_t ctxlen, const uint8_t *sk, uint8_t *leak,
    polyveck *leakage_target, polyveck *r_tilda_copy, poly *cp_copy,
    uint8_t *rnd) {
  int ret;
  size_t i;

  for (i = 0; i < mlen; ++i) {
    sm[PQCLEAN_MLDSA44_CLEAN_CRYPTO_BYTES + mlen - 1 - i] = m[mlen - 1 - i];
  }
  ret = PQCLEAN_MLDSA44_CLEAN_crypto_sign_signature_ctx_leak(
      sm, smlen, sm + PQCLEAN_MLDSA44_CLEAN_CRYPTO_BYTES, mlen, ctx, ctxlen, sk,
      leak, leakage_target, r_tilda_copy, cp_copy, rnd);
  *smlen += mlen;
  return ret;
}

/*************************************************
 * Name:        PQCLEAN_MLDSA44_CLEAN_polyveck_decompose
 *
 * Description: For all coefficients a of polynomials in vector of length K,
 *              compute high and low bits a0, a1 such a mod^+ Q = a1*ALPHA + a0
 *              with -ALPHA/2 < a0 <= ALPHA/2 except a1 = (Q-1)/ALPHA where we
 *              set a1 = 0 and -ALPHA/2 <= a0 = a mod Q - Q < 0.
 *              Assumes coefficients to be standard representatives.
 *
 * Arguments:   - polyveck *v1: pointer to output vector of polynomials with
 *                              coefficients a1
 *              - polyveck *v0: pointer to output vector of polynomials with
 *                              coefficients a0
 *              - const polyveck *v: pointer to input vector
 **************************************************/
void PQCLEAN_MLDSA44_CLEAN_polyveck_decompose_leak(polyveck *v1, polyveck *v0,
                                                   const polyveck *v,
                                                   uint8_t *leak) {
  /*
  leak values:
  - 0: w0 is positive
  - 1: w0 is negative
  - 0xFF: no leak
  */

  unsigned int i;

  memset(leak, 0xFF, K * N);
  for (i = 0; i < K; ++i) {
    PQCLEAN_MLDSA44_CLEAN_poly_decompose_leak(&v1->vec[i], &v0->vec[i],
                                              &v->vec[i], leak + i * N);
  }
}

/*************************************************
 * Name:        PQCLEAN_MLDSA44_CLEAN_poly_decompose
 *
 * Description: For all coefficients c of the input polynomial,
 *              compute high and low bits c0, c1 such c mod Q = c1*ALPHA + c0
 *              with -ALPHA/2 < c0 <= ALPHA/2 except c1 = (Q-1)/ALPHA where we
 *              set c1 = 0 and -ALPHA/2 <= c0 = c mod Q - Q < 0.
 *              Assumes coefficients to be standard representatives.
 *
 * Arguments:   - poly *a1: pointer to output polynomial with coefficients c1
 *              - poly *a0: pointer to output polynomial with coefficients c0
 *              - const poly *a: pointer to input polynomial
 **************************************************/
void PQCLEAN_MLDSA44_CLEAN_poly_decompose_leak(poly *a1, poly *a0,
                                               const poly *a, uint8_t *leak) {
  unsigned int i;
  for (i = 0; i < N; ++i) {
    a1->coeffs[i] = PQCLEAN_MLDSA44_CLEAN_decompose_leak(
        &a0->coeffs[i], a->coeffs[i], &leak[i]);
  }
}

/*************************************************
 * Name:        PQCLEAN_MLDSA44_CLEAN_decompose
 *
 * Description: For finite field element a, compute high and low bits a0, a1
 * such that a mod^+ Q = a1*ALPHA + a0 with -ALPHA/2 < a0 <= ALPHA/2 except if
 * a1 = (Q-1)/ALPHA where we set a1 = 0 and -ALPHA/2 <= a0 = a mod^+ Q - Q < 0.
 * Assumes a to be standard representative.
 *
 * Arguments:   - int32_t a: input element
 *              - int32_t *a0: pointer to output element a0
 *
 * Returns a1.
 **************************************************/
int32_t PQCLEAN_MLDSA44_CLEAN_decompose_leak(int32_t *a0, int32_t a,
                                             uint8_t *leak) {
  int32_t a1;
  bool branch = false;

  a1 = (a + 127) >> 7;
  a1 = (a1 * 11275 + (1 << 23)) >> 24;
  if (a1 == 44) {
    branch = true;
  }
  a1 ^= ((43 - a1) >> 31) & a1;

  *a0 = a - a1 * 2 * GAMMA2;
  *a0 -= (((Q - 1) / 2 - *a0) >> 31) & Q;
  if (a1 == 0 && branch) {
    *leak = 1;
  } else if (a1 == 0 && !branch) {
    *leak = 0;
  }
  return a1;
}

int leaky_sign(int32_t *a_ilwe, int32_t *b_ilwe, int32_t *a_ineq,
               int32_t *b_ineq, int m, const uint8_t *msg, size_t mlen,
               uint8_t *rnd, bool leak_all, const uint8_t *pk, const uint8_t *sk, 
               float q, int print_steps, int thread_count, size_t *signature_count) {
  int result = 0;
  *signature_count = 0;

  samplers_context context = {
      .a_ilwe = a_ilwe,
      .b_ilwe = b_ilwe,
      .a_ineq = a_ineq,
      .b_ineq = b_ineq,
      .m = (unsigned int)m,
      .mlen = mlen,
      .print_steps = print_steps,
      .leak_all = leak_all,
      .pk = pk,
      .sk = sk,
      .q = q,
  };

  pthread_t *threads = malloc((size_t)thread_count * sizeof(*threads));
  worker_args *workers = calloc((size_t)thread_count, sizeof(*workers));
  if (threads == NULL || workers == NULL) {
    free(threads);
    free(workers);
    result = -1;
    return result;
  }

  unsigned int start = 0;
  uint8_t thread_rnd[RNDBYTES + 1];
  memcpy(thread_rnd, rnd, RNDBYTES);
  for (int thread_idx = 0; thread_idx < thread_count; thread_idx++) {
    // Distribute target for each thread
    unsigned int target = (unsigned int)m / (unsigned int)thread_count;
    if ((unsigned int)thread_idx < (unsigned int)m % (unsigned int)thread_count) {
      target++; // Distribute j remaining rows to first j threads.
    }

    workers[thread_idx] = (worker_args){
        .context = &context,
        .start = start,
        .target = target,
    };
    memcpy(workers[thread_idx].msg, msg, context.mlen);
    thread_rnd[RNDBYTES] = (uint8_t)thread_idx; // Append thread counter to rnd for unique state 
    shake256(workers[thread_idx].rnd, sizeof(workers[thread_idx].rnd), thread_rnd, sizeof(thread_rnd));
    start += workers[thread_idx].target; // Update start index for next thread
  }

  int created_threads;
  for (created_threads = 0; created_threads < thread_count; created_threads++) {
    if (pthread_create(&threads[created_threads], NULL, generate_relations, &workers[created_threads]) != 0) {
      result = -1;
      break;
    }
  }

  for (int i = 0; i < created_threads; i++) {
    void *thread_result = NULL;
    if (pthread_join(threads[i], &thread_result) != 0 || thread_result == NULL) {
      result = -1;
    } 
    else {
      *signature_count += workers[i].signatures;
    }
  }
  free(workers);
  free(threads);
  return result;
}
