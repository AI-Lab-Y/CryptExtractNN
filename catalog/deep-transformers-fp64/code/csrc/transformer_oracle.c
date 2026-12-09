/*
 * Fast multi-precision Transformer forward & oracle evaluation engine.
 *
 * Supports three precision modes:
 *   0: IEEE 754 binary64 (double)
 *   1: Double-double (~106-bit significand, ~32 decimal digits) using hardware FMA
 *   2: Exact IEEE 754 binary128 via GNU MPFR (113-bit significand, ~34 decimal digits)
 *
 * Implements Algorithm 1 of Lin et al. (2026) plus extensions:
 *   - Pre-RMSNorm (with optional learned gains gamma_attn, gamma_ffn)
 *   - Causal multi-head softmax attention with RoPE (supporting MHA and GQA)
 *   - SwiGLU FFN (SiLU activation)
 *   - Optional additive biases (Q, K, V, O, gate, up, down)
 *   - Optional Final RMSNorm (+ gain) and Unembedding projection (Logits output)
 *   - Batched evaluation of G0, G1 via scale extrapolation inside high precision
 *   - Batched evaluation of spherical cubic/quartic finite-difference probes inside high precision
 *   - Multi-threaded via POSIX threads (pthreads) with bounded per-thread scratch memory (no OOM)
 */

#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#ifdef USE_MKL
#include <mkl_cblas.h>
#include <mkl_vml.h>
static inline void vvexp(double *y, const double *x, const int *n) {
    vdExp(*n, x, y);
}
#else
#include <cblas.h>
static inline void vvexp(double *y, const double *x, const int *n) {
    int N = *n;
    for (int i = 0; i < N; ++i) y[i] = exp(x[i]);
}
#endif
#endif
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpfr.h>

/* =========================================================================
 * Double-double arithmetic (106-bit, ~32 decimal digits)
 * Compiled with -fno-fast-math -ffp-contract=off so error-free transforms
 * (Knuth TwoSum and FMA TwoProd) are exact.
 * ========================================================================= */

typedef struct {
    double hi;
    double lo;
} dd;

static inline dd dd_from_d(double a) {
    dd r = {a, 0.0};
    return r;
}

static inline dd dd_quick_two_sum(double a, double b) {
    double s = a + b;
    double e = b - (s - a);
    dd r = {s, e};
    return r;
}

static inline dd dd_two_sum(double a, double b) {
    double s = a + b;
    double v = s - a;
    double e = (a - (s - v)) + (b - v);
    dd r = {s, e};
    return r;
}

static inline dd dd_two_prod(double a, double b) {
    double p = a * b;
    double e = fma(a, b, -p);
    dd r = {p, e};
    return r;
}

static inline dd dd_add(dd a, dd b) {
    dd s = dd_two_sum(a.hi, b.hi);
    dd t = dd_two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = dd_quick_two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return dd_quick_two_sum(s.hi, s.lo);
}

static inline dd dd_sub(dd a, dd b) {
    dd nb = {-b.hi, -b.lo};
    return dd_add(a, nb);
}

static inline dd dd_neg(dd a) {
    dd r = {-a.hi, -a.lo};
    return r;
}

static inline dd dd_mul(dd a, dd b) {
    dd p = dd_two_prod(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return dd_quick_two_sum(p.hi, p.lo);
}

static inline dd dd_mul_d(dd a, double b) {
    dd p = dd_two_prod(a.hi, b);
    p.lo += a.lo * b;
    return dd_quick_two_sum(p.hi, p.lo);
}

static inline dd dd_div(dd a, dd b) {
    double q1 = a.hi / b.hi;
    dd r = dd_sub(a, dd_mul_d(b, q1));
    double q2 = r.hi / b.hi;
    r = dd_sub(r, dd_mul_d(b, q2));
    double q3 = r.hi / b.hi;
    dd s = dd_quick_two_sum(q1, q2);
    return dd_add(s, dd_from_d(q3));
}

static inline dd dd_sqrt(dd a) {
    if (a.hi <= 0.0) return dd_from_d(0.0);
    double x = 1.0 / sqrt(a.hi);
    dd ax = dd_from_d(a.hi * x);
    /* One Newton step in dd: s = ax + 0.5 * (a - ax^2) * x */
    dd diff = dd_sub(a, dd_mul(ax, ax));
    dd step = dd_mul_d(diff, 0.5 * x);
    dd s = dd_add(ax, step);
    /* Second tiny correction for guaranteed full 106-bit accuracy */
    diff = dd_sub(a, dd_mul(s, s));
    step = dd_mul_d(diff, 0.5 * x);
    return dd_add(s, step);
}

static const dd DD_LN2 = {6.93147180559945286227e-01, 2.31904681384629955842e-17};
static const double INV_LN2 = 1.44269504088896340736;

static inline dd dd_exp(dd a) {
    /* IEEE-754 double subnormals extend down to exp(-745.13); ldexp handles k down to -1074 cleanly! */
    if (a.hi < -745.5) return dd_from_d(0.0);
    if (a.hi > 709.78) return dd_from_d(INFINITY);
    double k_d = nearbyint(a.hi * INV_LN2);
    int k = (int)k_d;
    dd r = dd_sub(a, dd_mul_d(DD_LN2, k_d));
    /* Taylor series for exp(r) with |r| <= 0.35; 22 terms -> < 1e-32 */
    dd sum = dd_add(dd_from_d(1.0), r);
    dd term = r;
    for (int i = 2; i <= 22; ++i) {
        term = dd_div(dd_mul(term, r), dd_from_d((double)i));
        sum = dd_add(sum, term);
        if (fabs(term.hi) < 1e-33) break;
    }
    dd out = {ldexp(sum.hi, k), ldexp(sum.lo, k)};
    return out;
}

static inline dd dd_silu(dd a) {
    /* a / (1 + exp(-a)), numerically stable for both signs */
    if (a.hi >= 0.0) {
        dd e = dd_exp(dd_neg(a));
        return dd_div(a, dd_add(dd_from_d(1.0), e));
    } else {
        dd e = dd_exp(a);
        return dd_div(dd_mul(a, e), dd_add(dd_from_d(1.0), e));
    }
}

static inline dd dd_gelu(dd a) {
    /* Exact tail-stable 128-bit GELU: 0.5 * a * erfc(-a / sqrt(2)) via MPFR -> double-double */
    mpfr_t z, t, sq2;
    mpfr_init2(z, 128);
    mpfr_init2(t, 128);
    mpfr_init2(sq2, 128);
    mpfr_set_d(z, a.hi, MPFR_RNDN);
    mpfr_add_d(z, z, a.lo, MPFR_RNDN);
    mpfr_set_ui(sq2, 2, MPFR_RNDN);
    mpfr_sqrt(sq2, sq2, MPFR_RNDN);
    mpfr_div(t, z, sq2, MPFR_RNDN);
    mpfr_neg(t, t, MPFR_RNDN);
    mpfr_erfc(t, t, MPFR_RNDN);
    mpfr_mul(t, t, z, MPFR_RNDN);
    mpfr_mul_d(t, t, 0.5, MPFR_RNDN);
    double hi = mpfr_get_d(t, MPFR_RNDN);
    mpfr_sub_d(t, t, hi, MPFR_RNDN);
    double lo = mpfr_get_d(t, MPFR_RNDN);
    mpfr_clear(z); mpfr_clear(t); mpfr_clear(sq2);
    dd out = {hi, lo};
    return out;
}

static inline double f64_act(double ag, int act_mode) {
    if (act_mode == 1) {
        /* Tail-stable GELU: avoids catastrophic cancellation in 1 + erf(x) for x << 0 */
        return 0.5 * ag * erfc(-ag * 0.70710678118654752440);
    }
    return (ag >= 0.0) ? (ag / (1.0 + exp(-ag))) : (ag * exp(ag) / (1.0 + exp(ag)));
}

/* =========================================================================
 * Model Parameter Struct
 * ========================================================================= */

typedef struct {
    int L;
    int d;
    int d_head;
    int *H;          /* [L] number of query heads per layer */
    int *H_kv;       /* [L] number of KV heads per layer (== H[l] for MHA, divides H[l] for GQA) */
    int *d_ffn;      /* [L] FFN width per layer */
    double eps_norm;
    double eps_final;

    /* RoPE angles theta[d_head/2] */
    double *rope_theta;

    /* Per-layer arrays of pointers (row-major flat double arrays) */
    double **WQ;     /* [l]: H[l]*d_head x d */
    double **WK;     /* [l]: H_kv[l]*d_head x d */
    double **WV;     /* [l]: H_kv[l]*d_head x d */
    double **WO;     /* [l]: d x (H[l]*d_head) */
    double **Wgate;  /* [l]: d_ffn[l] x d */
    double **Wup;    /* [l]: d_ffn[l] x d */
    double **Wdown;  /* [l]: d x d_ffn[l] */

    /* Optional learned RMSNorm gains (NULL if unit gain) */
    double **gamma_attn; /* [l]: d */
    double **gamma_ffn;  /* [l]: d */

    /* Optional additive biases (NULL if bias-free) */
    double **bQ;     /* [l]: H[l]*d_head */
    double **bK;     /* [l]: H_kv[l]*d_head */
    double **bV;     /* [l]: H_kv[l]*d_head */
    double **bO;     /* [l]: d */
    double **bgate;  /* [l]: d_ffn[l] */
    double **bup;    /* [l]: d_ffn[l] */
    double **bdown;  /* [l]: d */

    /* Optional final RMSNorm + unembedding (Logits mode) */
    int has_final_norm;
    double *gamma_final; /* [d] or NULL */
    int vocab_size;      /* 0 if raw residual / norm-only output */
    double *W_unemb;     /* [vocab_size x d] or NULL */
    int activation;      /* 0 = SiLU (SwiGLU), 1 = GELU (GeGLU) */

    /* Precomputed double-double copies of RoPE cos/sin up to max_seq (mutex-protected) */
    pthread_mutex_t rope_mtx;
    int max_pos_cache;
    dd *rope_cos_dd;  /* [(max_pos_cache+1) * (d_head/2)] */
    dd *rope_sin_dd;
    double *rope_cos_d;
    double *rope_sin_d;
    void **retired_ptrs;
    int n_retired;
} TransformerModel;

static void retire_ptr(TransformerModel *m, void *p) {
    if (!p) return;
    void **next = (void **)realloc(m->retired_ptrs, (size_t)(m->n_retired + 1) * sizeof(void *));
    if (next) {
        m->retired_ptrs = next;
        m->retired_ptrs[m->n_retired++] = p;
    }
}

static void run_pthreads_safe(void *(*fn)(void *), void *jobs_base, size_t job_stride, int nth) {
    if (nth <= 0) return;
    if (nth == 1) {
        fn(jobs_base);
        return;
    }
    pthread_t *th = (pthread_t *)malloc((size_t)nth * sizeof(pthread_t));
    int *started = (int *)calloc((size_t)nth, sizeof(int));
    if (!th || !started) {
        free(th);
        free(started);
        for (int t = 0; t < nth; ++t) fn((char *)jobs_base + (size_t)t * job_stride);
        return;
    }
    for (int t = 0; t < nth; ++t) {
        void *arg = (char *)jobs_base + (size_t)t * job_stride;
        if (pthread_create(&th[t], NULL, fn, arg) == 0) {
            started[t] = 1;
        } else {
            fn(arg);
        }
    }
    for (int t = 0; t < nth; ++t) {
        if (started[t]) pthread_join(th[t], NULL);
    }
    free(th);
    free(started);
}

static void ensure_rope_cache(TransformerModel *m, int max_n) {
    pthread_mutex_lock(&m->rope_mtx);
    if (max_n <= m->max_pos_cache) {
        pthread_mutex_unlock(&m->rope_mtx);
        return;
    }
    int half = m->d_head / 2;
    size_t sz = (size_t)(max_n + 1) * (size_t)half;
    dd *new_cos_dd = (dd *)malloc(sz * sizeof(dd));
    dd *new_sin_dd = (dd *)malloc(sz * sizeof(dd));
    double *new_cos_d = (double *)malloc(sz * sizeof(double));
    double *new_sin_d = (double *)malloc(sz * sizeof(double));
    if (!new_cos_dd || !new_sin_dd || !new_cos_d || !new_sin_d) {
        free(new_cos_dd); free(new_sin_dd); free(new_cos_d); free(new_sin_d);
        pthread_mutex_unlock(&m->rope_mtx);
        fprintf(stderr, "FATAL: ensure_rope_cache allocation failed for max_n=%d\n", max_n);
        abort();
    }

    mpfr_t ang, c, s, rem;
    mpfr_init2(ang, 128);
    mpfr_init2(c, 128);
    mpfr_init2(s, 128);
    mpfr_init2(rem, 128);
    for (int u = 0; u <= max_n; ++u) {
        for (int r = 0; r < half; ++r) {
            mpfr_set_d(ang, m->rope_theta[r], MPFR_RNDN);
            mpfr_mul_si(ang, ang, u, MPFR_RNDN);
            mpfr_sin_cos(s, c, ang, MPFR_RNDN);
            double chi = mpfr_get_d(c, MPFR_RNDN);
            mpfr_sub_d(rem, c, chi, MPFR_RNDN);
            double clo = mpfr_get_d(rem, MPFR_RNDN);
            double shi = mpfr_get_d(s, MPFR_RNDN);
            mpfr_sub_d(rem, s, shi, MPFR_RNDN);
            double slo = mpfr_get_d(rem, MPFR_RNDN);
            size_t idx = (size_t)u * half + r;
            new_cos_dd[idx].hi = chi;
            new_cos_dd[idx].lo = clo;
            new_sin_dd[idx].hi = shi;
            new_sin_dd[idx].lo = slo;
            new_cos_d[idx] = chi;
            new_sin_d[idx] = shi;
        }
    }
    mpfr_clear(ang);
    mpfr_clear(c);
    mpfr_clear(s);
    mpfr_clear(rem);

    /* Retire previous buffers rather than freeing while concurrent readers might access them */
    retire_ptr(m, m->rope_cos_dd);
    retire_ptr(m, m->rope_sin_dd);
    retire_ptr(m, m->rope_cos_d);
    retire_ptr(m, m->rope_sin_d);
    m->rope_cos_dd = new_cos_dd;
    m->rope_sin_dd = new_sin_dd;
    m->rope_cos_d = new_cos_d;
    m->rope_sin_d = new_sin_d;
    m->max_pos_cache = max_n;
    pthread_mutex_unlock(&m->rope_mtx);
}

TransformerModel *model_create(
    int L, int d, int d_head,
    const int *H, const int *H_kv, const int *d_ffn,
    double eps_norm, double eps_final,
    const double *rope_theta,
    int has_final_norm, const double *gamma_final,
    int vocab_size, const double *W_unemb
) {
    TransformerModel *m = (TransformerModel *)calloc(1, sizeof(TransformerModel));
    m->L = L;
    m->d = d;
    m->d_head = d_head;
    m->eps_norm = eps_norm;
    m->eps_final = eps_final;
    m->has_final_norm = has_final_norm;
    m->vocab_size = vocab_size;

    m->H = (int *)malloc(L * sizeof(int));
    m->H_kv = (int *)malloc(L * sizeof(int));
    m->d_ffn = (int *)malloc(L * sizeof(int));
    memcpy(m->H, H, L * sizeof(int));
    memcpy(m->H_kv, H_kv, L * sizeof(int));
    memcpy(m->d_ffn, d_ffn, L * sizeof(int));

    m->rope_theta = (double *)malloc((d_head / 2) * sizeof(double));
    memcpy(m->rope_theta, rope_theta, (d_head / 2) * sizeof(double));

    m->WQ = (double **)calloc(L, sizeof(double *));
    m->WK = (double **)calloc(L, sizeof(double *));
    m->WV = (double **)calloc(L, sizeof(double *));
    m->WO = (double **)calloc(L, sizeof(double *));
    m->Wgate = (double **)calloc(L, sizeof(double *));
    m->Wup = (double **)calloc(L, sizeof(double *));
    m->Wdown = (double **)calloc(L, sizeof(double *));
    m->gamma_attn = (double **)calloc(L, sizeof(double *));
    m->gamma_ffn = (double **)calloc(L, sizeof(double *));
    m->bQ = (double **)calloc(L, sizeof(double *));
    m->bK = (double **)calloc(L, sizeof(double *));
    m->bV = (double **)calloc(L, sizeof(double *));
    m->bO = (double **)calloc(L, sizeof(double *));
    m->bgate = (double **)calloc(L, sizeof(double *));
    m->bup = (double **)calloc(L, sizeof(double *));
    m->bdown = (double **)calloc(L, sizeof(double *));

    if (gamma_final != NULL) {
        m->gamma_final = (double *)malloc(d * sizeof(double));
        memcpy(m->gamma_final, gamma_final, d * sizeof(double));
    }
    if (vocab_size > 0 && W_unemb != NULL) {
        m->W_unemb = (double *)malloc((size_t)vocab_size * d * sizeof(double));
        memcpy(m->W_unemb, W_unemb, (size_t)vocab_size * d * sizeof(double));
    }

    pthread_mutex_init(&m->rope_mtx, NULL);
    ensure_rope_cache(m, 256);
    return m;
}

static double *copy_arr(const double *src, size_t n) {
    if (!src) return NULL;
    double *dst = (double *)malloc(n * sizeof(double));
    memcpy(dst, src, n * sizeof(double));
    return dst;
}

void model_set_activation(TransformerModel *m, int act_mode) {
    if (m) m->activation = act_mode;
}

void model_set_layer(
    TransformerModel *m, int l,
    const double *WQ, const double *WK, const double *WV, const double *WO,
    const double *Wgate, const double *Wup, const double *Wdown,
    const double *gamma_attn, const double *gamma_ffn,
    const double *bQ, const double *bK, const double *bV, const double *bO,
    const double *bgate, const double *bup, const double *bdown
) {
    int d = m->d, dh = m->d_head, hl = m->H[l], hkvl = m->H_kv[l], df = m->d_ffn[l];
    free(m->WQ[l]); m->WQ[l] = copy_arr(WQ, (size_t)hl * dh * d);
    free(m->WK[l]); m->WK[l] = copy_arr(WK, (size_t)hkvl * dh * d);
    free(m->WV[l]); m->WV[l] = copy_arr(WV, (size_t)hkvl * dh * d);
    free(m->WO[l]); m->WO[l] = copy_arr(WO, (size_t)d * hl * dh);
    free(m->Wgate[l]); m->Wgate[l] = copy_arr(Wgate, (size_t)df * d);
    free(m->Wup[l]); m->Wup[l] = copy_arr(Wup, (size_t)df * d);
    free(m->Wdown[l]); m->Wdown[l] = copy_arr(Wdown, (size_t)d * df);

    free(m->gamma_attn[l]); m->gamma_attn[l] = copy_arr(gamma_attn, d);
    free(m->gamma_ffn[l]); m->gamma_ffn[l] = copy_arr(gamma_ffn, d);
    free(m->bQ[l]); m->bQ[l] = copy_arr(bQ, (size_t)hl * dh);
    free(m->bK[l]); m->bK[l] = copy_arr(bK, (size_t)hkvl * dh);
    free(m->bV[l]); m->bV[l] = copy_arr(bV, (size_t)hkvl * dh);
    free(m->bO[l]); m->bO[l] = copy_arr(bO, d);
    free(m->bgate[l]); m->bgate[l] = copy_arr(bgate, df);
    free(m->bup[l]); m->bup[l] = copy_arr(bup, df);
    free(m->bdown[l]); m->bdown[l] = copy_arr(bdown, d);
}

void model_free(TransformerModel *m) {
    if (!m) return;
    for (int l = 0; l < m->L; ++l) {
        free(m->WQ[l]); free(m->WK[l]); free(m->WV[l]); free(m->WO[l]);
        free(m->Wgate[l]); free(m->Wup[l]); free(m->Wdown[l]);
        free(m->gamma_attn[l]); free(m->gamma_ffn[l]);
        free(m->bQ[l]); free(m->bK[l]); free(m->bV[l]); free(m->bO[l]);
        free(m->bgate[l]); free(m->bup[l]); free(m->bdown[l]);
    }
    free(m->WQ); free(m->WK); free(m->WV); free(m->WO);
    free(m->Wgate); free(m->Wup); free(m->Wdown);
    free(m->gamma_attn); free(m->gamma_ffn);
    free(m->bQ); free(m->bK); free(m->bV); free(m->bO);
    free(m->bgate); free(m->bup); free(m->bdown);
    free(m->H); free(m->H_kv); free(m->d_ffn);
    free(m->rope_theta);
    free(m->gamma_final);
    free(m->W_unemb);
    free(m->rope_cos_dd); free(m->rope_sin_dd);
    free(m->rope_cos_d); free(m->rope_sin_d);
    for (int i = 0; i < m->n_retired; ++i) free(m->retired_ptrs[i]);
    free(m->retired_ptrs);
    pthread_mutex_destroy(&m->rope_mtx);
    free(m);
}

/* =========================================================================
 * Forward pass in binary64 (double)
 * X_in: [n x d] (token-major: token u is X_in[u*d .. u*d+d-1])
 * Y_out: [n x out_dim] where out_dim = vocab_size > 0 ? vocab_size : d
 * ========================================================================= */

static void forward_f64_single(
    const TransformerModel *m, int n, const double *X_in, double scale, double *Y_out
) {
    const int d = m->d;
    const int dh = m->d_head;
    const int half = dh / 2;
    const double inv_d = 1.0 / (double)d;
    const double inv_sqrt_dh = 1.0 / sqrt((double)dh);

    int max_H = 0, max_Hkv = 0, max_df = 0;
    for (int l = 0; l < m->L; ++l) {
        if (m->H[l] > max_H) max_H = m->H[l];
        if (m->H_kv[l] > max_Hkv) max_Hkv = m->H_kv[l];
        if (m->d_ffn[l] > max_df) max_df = m->d_ffn[l];
    }

    double *X = (double *)malloc((size_t)n * d * sizeof(double));
    double *Xn = (double *)malloc((size_t)n * d * sizeof(double));
    double *Q = (double *)malloc((size_t)n * max_H * dh * sizeof(double));
    double *K = (double *)malloc((size_t)n * max_Hkv * dh * sizeof(double));
    double *V = (double *)malloc((size_t)n * max_Hkv * dh * sizeof(double));
    double *O_ctx = (double *)malloc((size_t)max_H * dh * sizeof(double));
    double *scores = (double *)malloc((size_t)n * sizeof(double));
    double *ffn_hid = (double *)malloc((size_t)max_df * sizeof(double));

    for (int i = 0; i < n * d; ++i) X[i] = X_in[i] * scale;

    for (int l = 0; l < m->L; ++l) {
        int hl = m->H[l], hkvl = m->H_kv[l], df = m->d_ffn[l];
        int group_size = hl / hkvl;

        /* Pre-RMSNorm (Attention) */
        for (int u = 0; u < n; ++u) {
            const double *xu = X + u * d;
            double *xnu = Xn + u * d;
            double ss = 0.0;
            for (int i = 0; i < d; ++i) ss += xu[i] * xu[i];
            double inv_rms = 1.0 / sqrt(ss * inv_d + m->eps_norm);
            if (m->gamma_attn[l]) {
                for (int i = 0; i < d; ++i) xnu[i] = xu[i] * inv_rms * m->gamma_attn[l][i];
            } else {
                for (int i = 0; i < d; ++i) xnu[i] = xu[i] * inv_rms;
            }
        }

        /* Q, K, V projections + RoPE (1-indexed position u+1) */
        for (int u = 0; u < n; ++u) {
            const double *xnu = Xn + u * d;
            const double *rc = m->rope_cos_d + (size_t)(u + 1) * half;
            const double *rs = m->rope_sin_d + (size_t)(u + 1) * half;

            /* Q */
            double *qu = Q + (size_t)u * hl * dh;
            for (int r = 0; r < hl * dh; ++r) {
                const double *row = m->WQ[l] + (size_t)r * d;
                double acc = m->bQ[l] ? m->bQ[l][r] : 0.0;
                for (int i = 0; i < d; ++i) acc += row[i] * xnu[i];
                qu[r] = acc;
            }
            for (int h = 0; h < hl; ++h) {
                double *qh = qu + h * dh;
                for (int r = 0; r < half; ++r) {
                    double a = qh[2 * r], b = qh[2 * r + 1];
                    qh[2 * r] = rc[r] * a - rs[r] * b;
                    qh[2 * r + 1] = rs[r] * a + rc[r] * b;
                }
            }

            /* K, V */
            double *ku = K + (size_t)u * hkvl * dh;
            double *vu = V + (size_t)u * hkvl * dh;
            for (int r = 0; r < hkvl * dh; ++r) {
                const double *rk = m->WK[l] + (size_t)r * d;
                const double *rv = m->WV[l] + (size_t)r * d;
                double ak = m->bK[l] ? m->bK[l][r] : 0.0;
                double av = m->bV[l] ? m->bV[l][r] : 0.0;
                for (int i = 0; i < d; ++i) {
                    ak += rk[i] * xnu[i];
                    av += rv[i] * xnu[i];
                }
                ku[r] = ak;
                vu[r] = av;
            }
            for (int h = 0; h < hkvl; ++h) {
                double *kh = ku + h * dh;
                for (int r = 0; r < half; ++r) {
                    double a = kh[2 * r], b = kh[2 * r + 1];
                    kh[2 * r] = rc[r] * a - rs[r] * b;
                    kh[2 * r + 1] = rs[r] * a + rc[r] * b;
                }
            }
        }

        /* Causal Attention + O projection + residual */
        for (int u = 0; u < n; ++u) {
            const double *qu = Q + (size_t)u * hl * dh;
            for (int h = 0; h < hl; ++h) {
                int kv_h = h / group_size;
                const double *qh = qu + h * dh;
                double max_s = -INFINITY;
                for (int s = 0; s <= u; ++s) {
                    const double *kh = K + ((size_t)s * hkvl + kv_h) * dh;
                    double dot = 0.0;
                    for (int i = 0; i < dh; ++i) dot += qh[i] * kh[i];
                    scores[s] = dot * inv_sqrt_dh;
                    if (scores[s] > max_s) max_s = scores[s];
                }
                double sum_e = 0.0;
                for (int s = 0; s <= u; ++s) {
                    scores[s] = exp(scores[s] - max_s);
                    sum_e += scores[s];
                }
                double inv_se = 1.0 / sum_e;
                double *ch = O_ctx + h * dh;
                for (int i = 0; i < dh; ++i) ch[i] = 0.0;
                for (int s = 0; s <= u; ++s) {
                    double p = scores[s] * inv_se;
                    const double *vh = V + ((size_t)s * hkvl + kv_h) * dh;
                    for (int i = 0; i < dh; ++i) ch[i] += p * vh[i];
                }
            }
            double *xu = X + u * d;
            int tot_hd = hl * dh;
            for (int i = 0; i < d; ++i) {
                const double *ro = m->WO[l] + (size_t)i * tot_hd;
                double acc = m->bO[l] ? m->bO[l][i] : 0.0;
                for (int j = 0; j < tot_hd; ++j) acc += ro[j] * O_ctx[j];
                xu[i] += acc;
            }
        }

        /* Pre-RMSNorm (FFN) + SwiGLU + residual */
        for (int u = 0; u < n; ++u) {
            double *xu = X + u * d;
            double *xnu = Xn + u * d;
            double ss = 0.0;
            for (int i = 0; i < d; ++i) ss += xu[i] * xu[i];
            double inv_rms = 1.0 / sqrt(ss * inv_d + m->eps_norm);
            if (m->gamma_ffn[l]) {
                for (int i = 0; i < d; ++i) xnu[i] = xu[i] * inv_rms * m->gamma_ffn[l][i];
            } else {
                for (int i = 0; i < d; ++i) xnu[i] = xu[i] * inv_rms;
            }

            for (int j = 0; j < df; ++j) {
                const double *rg = m->Wgate[l] + (size_t)j * d;
                const double *ru = m->Wup[l] + (size_t)j * d;
                double ag = m->bgate[l] ? m->bgate[l][j] : 0.0;
                double au = m->bup[l] ? m->bup[l][j] : 0.0;
                for (int i = 0; i < d; ++i) {
                    ag += rg[i] * xnu[i];
                    au += ru[i] * xnu[i];
                }
                double act = f64_act(ag, m->activation);
                ffn_hid[j] = act * au;
            }

            for (int i = 0; i < d; ++i) {
                const double *rd = m->Wdown[l] + (size_t)i * df;
                double acc = m->bdown[l] ? m->bdown[l][i] : 0.0;
                for (int j = 0; j < df; ++j) acc += rd[j] * ffn_hid[j];
                xu[i] += acc;
            }
        }
    }

    /* Optional Final RMSNorm (+ gain) and Unembedding */
    if (m->has_final_norm) {
        for (int u = 0; u < n; ++u) {
            double *xu = X + u * d;
            double ss = 0.0;
            for (int i = 0; i < d; ++i) ss += xu[i] * xu[i];
            double inv_rms = 1.0 / sqrt(ss * inv_d + m->eps_final);
            if (m->gamma_final) {
                for (int i = 0; i < d; ++i) xu[i] = xu[i] * inv_rms * m->gamma_final[i];
            } else {
                for (int i = 0; i < d; ++i) xu[i] = xu[i] * inv_rms;
            }
        }
    }

    if (m->vocab_size > 0 && m->W_unemb) {
        int Vsz = m->vocab_size;
        for (int u = 0; u < n; ++u) {
            const double *xu = X + u * d;
            double *yu = Y_out + (size_t)u * Vsz;
            for (int v = 0; v < Vsz; ++v) {
                const double *rw = m->W_unemb + (size_t)v * d;
                double acc = 0.0;
                for (int i = 0; i < d; ++i) acc += rw[i] * xu[i];
                yu[v] = acc;
            }
        }
    } else {
        memcpy(Y_out, X, (size_t)n * d * sizeof(double));
    }

    free(X); free(Xn); free(Q); free(K); free(V);
    free(O_ctx); free(scores); free(ffn_hid);
}

/* Multi-threaded RoPE + Causal Softmax helper for batched f64 forward pass */
typedef struct {
    const TransformerModel *m;
    int B, n, hl, hkvl, dh, half, group_size, qdim, kvdim;
    double inv_sqrt_dh;
    double *Q, *K, *V, *O_ctx;
    int b_start, b_end;
} F64AttnJob;

static void *f64_attn_worker(void *arg) {
    F64AttnJob *job = (F64AttnJob *)arg;
    const TransformerModel *m = job->m;
    int n = job->n, hl = job->hl, hkvl = job->hkvl, dh = job->dh, half = job->half;
    int gsize = job->group_size, qdim = job->qdim, kvdim = job->kvdim;
    double inv_sqrt_dh = job->inv_sqrt_dh;
    double *scores = (double *)malloc((size_t)n * sizeof(double));

    for (int b = job->b_start; b < job->b_end; ++b) {
        for (int u = 0; u < n; ++u) {
            const double *rc = m->rope_cos_d + (size_t)(u + 1) * half;
            const double *rs = m->rope_sin_d + (size_t)(u + 1) * half;
            double *qu = job->Q + ((size_t)b * n + u) * qdim;
            for (int h = 0; h < hl; ++h) {
                double *qh = qu + h * dh;
                for (int r = 0; r < half; ++r) {
                    double a = qh[2 * r], c = qh[2 * r + 1];
                    qh[2 * r] = rc[r] * a - rs[r] * c;
                    qh[2 * r + 1] = rs[r] * a + rc[r] * c;
                }
            }
            double *ku = job->K + ((size_t)b * n + u) * kvdim;
            for (int h = 0; h < hkvl; ++h) {
                double *kh = ku + h * dh;
                for (int r = 0; r < half; ++r) {
                    double a = kh[2 * r], c = kh[2 * r + 1];
                    kh[2 * r] = rc[r] * a - rs[r] * c;
                    kh[2 * r + 1] = rs[r] * a + rc[r] * c;
                }
            }
        }
        for (int u = 0; u < n; ++u) {
            const double *qu = job->Q + ((size_t)b * n + u) * qdim;
            double *ou = job->O_ctx + ((size_t)b * n + u) * qdim;
            for (int h = 0; h < hl; ++h) {
                int kvh = h / gsize;
                const double *qh = qu + h * dh;
                double max_s = -INFINITY;
                for (int s = 0; s <= u; ++s) {
                    const double *kh = job->K + (((size_t)b * n + s) * hkvl + kvh) * dh;
                    double dot = 0.0;
                    for (int i = 0; i < dh; ++i) dot += qh[i] * kh[i];
                    scores[s] = dot * inv_sqrt_dh;
                    if (scores[s] > max_s) max_s = scores[s];
                }
                double sum_e = 0.0;
                for (int s = 0; s <= u; ++s) {
                    scores[s] = exp(scores[s] - max_s);
                    sum_e += scores[s];
                }
                double inv_se = 1.0 / sum_e;
                double *ch = ou + h * dh;
                memset(ch, 0, (size_t)dh * sizeof(double));
                for (int s = 0; s <= u; ++s) {
                    double p = scores[s] * inv_se;
                    const double *vh = job->V + (((size_t)b * n + s) * hkvl + kvh) * dh;
                    for (int i = 0; i < dh; ++i) ch[i] += p * vh[i];
                }
            }
        }
    }
    free(scores);
    return NULL;
}

typedef struct {
    double *X;
    double *Xn;
    double *Q;
    double *K;
    double *V;
    double *O_ctx;
    double *G_buf;
    double *U_buf;
    double *Act_tmp;
    int cap_NT;
    int max_H;
    int max_Hkv;
    int max_df;
} F64BatchScratch;

static void f64_batch_scratch_init(F64BatchScratch *ws, const TransformerModel *m, int max_NT) {
    ws->cap_NT = max_NT;
    ws->max_H = 0; ws->max_Hkv = 0; ws->max_df = 0;
    for (int l = 0; l < m->L; ++l) {
        if (m->H[l] > ws->max_H) ws->max_H = m->H[l];
        if (m->H_kv[l] > ws->max_Hkv) ws->max_Hkv = m->H_kv[l];
        if (m->d_ffn[l] > ws->max_df) ws->max_df = m->d_ffn[l];
    }
    int d = m->d, dh = m->d_head;
    ws->X = (double *)malloc((size_t)max_NT * d * sizeof(double));
    ws->Xn = (double *)malloc((size_t)max_NT * d * sizeof(double));
    ws->Q = (double *)malloc((size_t)max_NT * ws->max_H * dh * sizeof(double));
    ws->K = (double *)malloc((size_t)max_NT * ws->max_Hkv * dh * sizeof(double));
    ws->V = (double *)malloc((size_t)max_NT * ws->max_Hkv * dh * sizeof(double));
    ws->O_ctx = (double *)malloc((size_t)max_NT * ws->max_H * dh * sizeof(double));
    ws->G_buf = (double *)malloc((size_t)max_NT * ws->max_df * sizeof(double));
    ws->U_buf = (double *)malloc((size_t)max_NT * ws->max_df * sizeof(double));
    ws->Act_tmp = (double *)malloc((size_t)max_NT * ws->max_df * sizeof(double));
}

static void f64_batch_scratch_free(F64BatchScratch *ws) {
    free(ws->X); free(ws->Xn); free(ws->Q); free(ws->K); free(ws->V);
    free(ws->O_ctx); free(ws->G_buf); free(ws->U_buf); free(ws->Act_tmp);
}

static void forward_f64_batch_ws(
    const TransformerModel *m, int B, int n, const double *X_in, double scale,
    double *Y_out, int num_threads, F64BatchScratch *ws
) {
    if (B <= 0) return;
    int d = m->d, dh = m->d_head, half = dh / 2;
    int NT = B * n;
    double *X = ws->X;
    double *Xn = ws->Xn;
    double *Q = ws->Q;
    double *K = ws->K;
    double *V = ws->V;
    double *O_ctx = ws->O_ctx;
    double *G_buf = ws->G_buf;
    double *U_buf = ws->U_buf;
    double *Act_tmp = ws->Act_tmp;

    for (size_t i = 0; i < (size_t)NT * d; ++i) X[i] = X_in[i] * scale;

    double inv_d = 1.0 / (double)d;
    double inv_sqrt_dh = 1.0 / sqrt((double)dh);

    for (int l = 0; l < m->L; ++l) {
        int hl = m->H[l], hkvl = m->H_kv[l], df = m->d_ffn[l];
        int qdim = hl * dh, kvdim = hkvl * dh, gsize = hl / hkvl;

        for (int t = 0; t < NT; ++t) {
            const double *xt = X + (size_t)t * d;
            double *xnt = Xn + (size_t)t * d;
            double ss = 0.0;
            for (int i = 0; i < d; ++i) ss += xt[i] * xt[i];
            double ir = 1.0 / sqrt(ss * inv_d + m->eps_norm);
            if (m->gamma_attn[l]) {
                for (int i = 0; i < d; ++i) xnt[i] = xt[i] * ir * m->gamma_attn[l][i];
            } else {
                for (int i = 0; i < d; ++i) xnt[i] = xt[i] * ir;
            }
        }

        if (n == 1) {
            /* Single-token causal softmax is identically 1.0: Q and K are unused! */
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, NT, kvdim, d,
                        1.0, Xn, d, m->WV[l], d, 0.0, V, kvdim);
            if (m->bV[l]) {
                for (int t = 0; t < NT; ++t)
                    for (int j = 0; j < kvdim; ++j) V[(size_t)t * kvdim + j] += m->bV[l][j];
            }
            if (gsize == 1) {
                memcpy(O_ctx, V, (size_t)NT * qdim * sizeof(double));
            } else {
                for (int t = 0; t < NT; ++t) {
                    const double *vt = V + (size_t)t * kvdim;
                    double *ot = O_ctx + (size_t)t * qdim;
                    for (int h = 0; h < hl; ++h)
                        memcpy(ot + h * dh, vt + (h / gsize) * dh, (size_t)dh * sizeof(double));
                }
            }
        } else {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, NT, qdim, d,
                        1.0, Xn, d, m->WQ[l], d, 0.0, Q, qdim);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, NT, kvdim, d,
                        1.0, Xn, d, m->WK[l], d, 0.0, K, kvdim);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, NT, kvdim, d,
                        1.0, Xn, d, m->WV[l], d, 0.0, V, kvdim);

            if (m->bQ[l]) {
                for (int t = 0; t < NT; ++t)
                    for (int j = 0; j < qdim; ++j) Q[(size_t)t * qdim + j] += m->bQ[l][j];
            }
            if (m->bK[l]) {
                for (int t = 0; t < NT; ++t)
                    for (int j = 0; j < kvdim; ++j) K[(size_t)t * kvdim + j] += m->bK[l][j];
            }
            if (m->bV[l]) {
                for (int t = 0; t < NT; ++t)
                    for (int j = 0; j < kvdim; ++j) V[(size_t)t * kvdim + j] += m->bV[l][j];
            }

            int nth = num_threads;
            if (nth < 1) nth = 1;
            if (nth > B) nth = B;
            if (nth <= 1 || (size_t)B * n * n * hl < 4096) {
                F64AttnJob job = {m, B, n, hl, hkvl, dh, half, gsize, qdim, kvdim, inv_sqrt_dh, Q, K, V, O_ctx, 0, B};
                f64_attn_worker(&job);
            } else {
                F64AttnJob *jobs = (F64AttnJob *)malloc((size_t)nth * sizeof(F64AttnJob));
                for (int t = 0; t < nth; ++t) {
                    int bs = (B * t) / nth, be = (B * (t + 1)) / nth;
                    jobs[t] = (F64AttnJob){m, B, n, hl, hkvl, dh, half, gsize, qdim, kvdim, inv_sqrt_dh, Q, K, V, O_ctx, bs, be};
                }
                run_pthreads_safe(f64_attn_worker, jobs, sizeof(F64AttnJob), nth);
                free(jobs);
            }
        }

        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, NT, d, qdim,
                    1.0, O_ctx, qdim, m->WO[l], qdim, 1.0, X, d);
        if (m->bO[l]) {
            for (int t = 0; t < NT; ++t)
                for (int i = 0; i < d; ++i) X[(size_t)t * d + i] += m->bO[l][i];
        }

        for (int t = 0; t < NT; ++t) {
            const double *xt = X + (size_t)t * d;
            double *xnt = Xn + (size_t)t * d;
            double ss = 0.0;
            for (int i = 0; i < d; ++i) ss += xt[i] * xt[i];
            double ir = 1.0 / sqrt(ss * inv_d + m->eps_norm);
            if (m->gamma_ffn[l]) {
                for (int i = 0; i < d; ++i) xnt[i] = xt[i] * ir * m->gamma_ffn[l][i];
            } else {
                for (int i = 0; i < d; ++i) xnt[i] = xt[i] * ir;
            }
        }

        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, NT, df, d,
                    1.0, Xn, d, m->Wgate[l], d, 0.0, G_buf, df);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, NT, df, d,
                    1.0, Xn, d, m->Wup[l], d, 0.0, U_buf, df);

        const double *bg = m->bgate[l];
        const double *bu = m->bup[l];
        if (bg) {
            for (int t = 0; t < NT; ++t) {
                double *gt = G_buf + (size_t)t * df;
                for (int j = 0; j < df; ++j) gt[j] += bg[j];
            }
        }
        if (bu) {
            for (int t = 0; t < NT; ++t) {
                double *ut = U_buf + (size_t)t * df;
                for (int j = 0; j < df; ++j) ut[j] += bu[j];
            }
        }
        int total_df = NT * df;
        if (m->activation == 0) {
            for (int k = 0; k < total_df; ++k) Act_tmp[k] = -fabs(G_buf[k]);
            vvexp(Act_tmp, Act_tmp, &total_df);
            for (int k = 0; k < total_df; ++k) {
                double ag = G_buf[k];
                double e = Act_tmp[k];
                double sig = (ag >= 0.0) ? (1.0 / (1.0 + e)) : (e / (1.0 + e));
                G_buf[k] = (ag * sig) * U_buf[k];
            }
        } else {
            const double inv_s2 = 0.70710678118654752440;
            for (int k = 0; k < total_df; ++k) {
                double ag = G_buf[k];
                G_buf[k] = (0.5 * ag * erfc(-ag * inv_s2)) * U_buf[k];
            }
        }

        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, NT, d, df,
                    1.0, G_buf, df, m->Wdown[l], df, 1.0, X, d);
        if (m->bdown[l]) {
            for (int t = 0; t < NT; ++t)
                for (int i = 0; i < d; ++i) X[(size_t)t * d + i] += m->bdown[l][i];
        }
    }

    if (m->has_final_norm) {
        for (int t = 0; t < NT; ++t) {
            double *xt = X + (size_t)t * d;
            double ss = 0.0;
            for (int i = 0; i < d; ++i) ss += xt[i] * xt[i];
            double ir = 1.0 / sqrt(ss * inv_d + m->eps_final);
            if (m->gamma_final) {
                for (int i = 0; i < d; ++i) xt[i] = xt[i] * ir * m->gamma_final[i];
            } else {
                for (int i = 0; i < d; ++i) xt[i] = xt[i] * ir;
            }
        }
    }

    if (m->vocab_size > 0 && m->W_unemb) {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, NT, m->vocab_size, d,
                    1.0, X, d, m->W_unemb, d, 0.0, Y_out, m->vocab_size);
    } else {
        memcpy(Y_out, X, (size_t)NT * d * sizeof(double));
    }
}

static void forward_f64_batch(
    const TransformerModel *m, int B, int n, const double *X_in, double scale,
    double *Y_out, int num_threads
) {
    if (B <= 0) return;
    F64BatchScratch ws;
    f64_batch_scratch_init(&ws, m, B * n);
    forward_f64_batch_ws(m, B, n, X_in, scale, Y_out, num_threads, &ws);
    f64_batch_scratch_free(&ws);
}

/* =========================================================================
 * Forward pass in Double-Double (~106-bit)
 * ========================================================================= */

typedef struct {
    dd *X;
    dd *Xn;
    dd *Q;
    dd *K;
    dd *V;
    dd *O_ctx;
    dd *scores;
    dd *ffn_hid;
    int cap_n;
    int max_H;
    int max_Hkv;
    int max_df;
    int d;
    int dh;
} DDScratch;

static void dd_scratch_init(DDScratch *sc, const TransformerModel *m, int max_n) {
    sc->d = m->d;
    sc->dh = m->d_head;
    sc->cap_n = max_n;
    sc->max_H = 0; sc->max_Hkv = 0; sc->max_df = 0;
    for (int l = 0; l < m->L; ++l) {
        if (m->H[l] > sc->max_H) sc->max_H = m->H[l];
        if (m->H_kv[l] > sc->max_Hkv) sc->max_Hkv = m->H_kv[l];
        if (m->d_ffn[l] > sc->max_df) sc->max_df = m->d_ffn[l];
    }
    sc->X = (dd *)malloc((size_t)max_n * sc->d * sizeof(dd));
    sc->Xn = (dd *)malloc((size_t)max_n * sc->d * sizeof(dd));
    sc->Q = (dd *)malloc((size_t)max_n * sc->max_H * sc->dh * sizeof(dd));
    sc->K = (dd *)malloc((size_t)max_n * sc->max_Hkv * sc->dh * sizeof(dd));
    sc->V = (dd *)malloc((size_t)max_n * sc->max_Hkv * sc->dh * sizeof(dd));
    sc->O_ctx = (dd *)malloc((size_t)sc->max_H * sc->dh * sizeof(dd));
    sc->scores = (dd *)malloc((size_t)max_n * sizeof(dd));
    sc->ffn_hid = (dd *)malloc((size_t)sc->max_df * sizeof(dd));
}

static void dd_scratch_free(DDScratch *sc) {
    free(sc->X); free(sc->Xn); free(sc->Q); free(sc->K); free(sc->V);
    free(sc->O_ctx); free(sc->scores); free(sc->ffn_hid);
}

static void forward_dd_single(
    const TransformerModel *m, int n, const dd *X_in, dd scale, dd *Y_out, DDScratch *sc
) {
    const int d = m->d;
    const int dh = m->d_head;
    const int half = dh / 2;
    const dd d_dd = dd_from_d((double)d);
    const dd eps_dd = dd_from_d(m->eps_norm);
    const dd sqrt_dh = dd_sqrt(dd_from_d((double)dh));

    dd *X = sc->X;
    dd *Xn = sc->Xn;
    dd *Q = sc->Q;
    dd *K = sc->K;
    dd *V = sc->V;
    dd *O_ctx = sc->O_ctx;
    dd *scores = sc->scores;
    dd *ffn_hid = sc->ffn_hid;

    for (int i = 0; i < n * d; ++i) X[i] = dd_mul(X_in[i], scale);

    for (int l = 0; l < m->L; ++l) {
        int hl = m->H[l], hkvl = m->H_kv[l], df = m->d_ffn[l];
        int group_size = hl / hkvl;

        /* Pre-RMSNorm (Attention) */
        for (int u = 0; u < n; ++u) {
            const dd *xu = X + u * d;
            dd *xnu = Xn + u * d;
            dd ss = dd_from_d(0.0);
            for (int i = 0; i < d; ++i) ss = dd_add(ss, dd_mul(xu[i], xu[i]));
            dd rms = dd_sqrt(dd_add(dd_div(ss, d_dd), eps_dd));
            dd inv_rms = dd_div(dd_from_d(1.0), rms);
            if (m->gamma_attn[l]) {
                for (int i = 0; i < d; ++i)
                    xnu[i] = dd_mul_d(dd_mul(xu[i], inv_rms), m->gamma_attn[l][i]);
            } else {
                for (int i = 0; i < d; ++i)
                    xnu[i] = dd_mul(xu[i], inv_rms);
            }
        }

        /* Q, K, V + RoPE */
        for (int u = 0; u < n; ++u) {
            const dd *xnu = Xn + u * d;
            const dd *rc = m->rope_cos_dd + (size_t)(u + 1) * half;
            const dd *rs = m->rope_sin_dd + (size_t)(u + 1) * half;

            dd *qu = Q + (size_t)u * hl * dh;
            for (int r = 0; r < hl * dh; ++r) {
                const double *row = m->WQ[l] + (size_t)r * d;
                dd acc = m->bQ[l] ? dd_from_d(m->bQ[l][r]) : dd_from_d(0.0);
                for (int i = 0; i < d; ++i) acc = dd_add(acc, dd_mul_d(xnu[i], row[i]));
                qu[r] = acc;
            }
            for (int h = 0; h < hl; ++h) {
                dd *qh = qu + h * dh;
                for (int r = 0; r < half; ++r) {
                    dd a = qh[2 * r], b = qh[2 * r + 1];
                    qh[2 * r] = dd_sub(dd_mul(rc[r], a), dd_mul(rs[r], b));
                    qh[2 * r + 1] = dd_add(dd_mul(rs[r], a), dd_mul(rc[r], b));
                }
            }

            dd *ku = K + (size_t)u * hkvl * dh;
            dd *vu = V + (size_t)u * hkvl * dh;
            for (int r = 0; r < hkvl * dh; ++r) {
                const double *rk = m->WK[l] + (size_t)r * d;
                const double *rv = m->WV[l] + (size_t)r * d;
                dd ak = m->bK[l] ? dd_from_d(m->bK[l][r]) : dd_from_d(0.0);
                dd av = m->bV[l] ? dd_from_d(m->bV[l][r]) : dd_from_d(0.0);
                for (int i = 0; i < d; ++i) {
                    ak = dd_add(ak, dd_mul_d(xnu[i], rk[i]));
                    av = dd_add(av, dd_mul_d(xnu[i], rv[i]));
                }
                ku[r] = ak;
                vu[r] = av;
            }
            for (int h = 0; h < hkvl; ++h) {
                dd *kh = ku + h * dh;
                for (int r = 0; r < half; ++r) {
                    dd a = kh[2 * r], b = kh[2 * r + 1];
                    kh[2 * r] = dd_sub(dd_mul(rc[r], a), dd_mul(rs[r], b));
                    kh[2 * r + 1] = dd_add(dd_mul(rs[r], a), dd_mul(rc[r], b));
                }
            }
        }

        /* Causal Attention + O + residual */
        for (int u = 0; u < n; ++u) {
            const dd *qu = Q + (size_t)u * hl * dh;
            for (int h = 0; h < hl; ++h) {
                int kv_h = h / group_size;
                const dd *qh = qu + h * dh;
                double max_s = -INFINITY;
                for (int s = 0; s <= u; ++s) {
                    const dd *kh = K + ((size_t)s * hkvl + kv_h) * dh;
                    dd dot = dd_from_d(0.0);
                    for (int i = 0; i < dh; ++i) dot = dd_add(dot, dd_mul(qh[i], kh[i]));
                    scores[s] = dd_div(dot, sqrt_dh);
                    if (scores[s].hi > max_s) max_s = scores[s].hi;
                }
                dd shift = dd_from_d(max_s);
                dd sum_e = dd_from_d(0.0);
                for (int s = 0; s <= u; ++s) {
                    scores[s] = dd_exp(dd_sub(scores[s], shift));
                    sum_e = dd_add(sum_e, scores[s]);
                }
                dd inv_se = dd_div(dd_from_d(1.0), sum_e);
                dd *ch = O_ctx + h * dh;
                for (int i = 0; i < dh; ++i) ch[i] = dd_from_d(0.0);
                for (int s = 0; s <= u; ++s) {
                    dd p = dd_mul(scores[s], inv_se);
                    const dd *vh = V + ((size_t)s * hkvl + kv_h) * dh;
                    for (int i = 0; i < dh; ++i) ch[i] = dd_add(ch[i], dd_mul(p, vh[i]));
                }
            }
            dd *xu = X + u * d;
            int tot_hd = hl * dh;
            for (int i = 0; i < d; ++i) {
                const double *ro = m->WO[l] + (size_t)i * tot_hd;
                dd acc = m->bO[l] ? dd_from_d(m->bO[l][i]) : dd_from_d(0.0);
                for (int j = 0; j < tot_hd; ++j) acc = dd_add(acc, dd_mul_d(O_ctx[j], ro[j]));
                xu[i] = dd_add(xu[i], acc);
            }
        }

        /* Pre-RMSNorm (FFN) + SwiGLU + residual */
        for (int u = 0; u < n; ++u) {
            dd *xu = X + u * d;
            dd *xnu = Xn + u * d;
            dd ss = dd_from_d(0.0);
            for (int i = 0; i < d; ++i) ss = dd_add(ss, dd_mul(xu[i], xu[i]));
            dd rms = dd_sqrt(dd_add(dd_div(ss, d_dd), eps_dd));
            dd inv_rms = dd_div(dd_from_d(1.0), rms);
            if (m->gamma_ffn[l]) {
                for (int i = 0; i < d; ++i)
                    xnu[i] = dd_mul_d(dd_mul(xu[i], inv_rms), m->gamma_ffn[l][i]);
            } else {
                for (int i = 0; i < d; ++i)
                    xnu[i] = dd_mul(xu[i], inv_rms);
            }

            for (int j = 0; j < df; ++j) {
                const double *rg = m->Wgate[l] + (size_t)j * d;
                const double *ru = m->Wup[l] + (size_t)j * d;
                dd ag = m->bgate[l] ? dd_from_d(m->bgate[l][j]) : dd_from_d(0.0);
                dd au = m->bup[l] ? dd_from_d(m->bup[l][j]) : dd_from_d(0.0);
                for (int i = 0; i < d; ++i) {
                    ag = dd_add(ag, dd_mul_d(xnu[i], rg[i]));
                    au = dd_add(au, dd_mul_d(xnu[i], ru[i]));
                }
                dd act_v = (m->activation == 1) ? dd_gelu(ag) : dd_silu(ag);
                ffn_hid[j] = dd_mul(act_v, au);
            }

            for (int i = 0; i < d; ++i) {
                const double *rd = m->Wdown[l] + (size_t)i * df;
                dd acc = m->bdown[l] ? dd_from_d(m->bdown[l][i]) : dd_from_d(0.0);
                for (int j = 0; j < df; ++j) acc = dd_add(acc, dd_mul_d(ffn_hid[j], rd[j]));
                xu[i] = dd_add(xu[i], acc);
            }
        }
    }

    /* Optional Final RMSNorm + Unembedding */
    if (m->has_final_norm) {
        dd eps_f = dd_from_d(m->eps_final);
        for (int u = 0; u < n; ++u) {
            dd *xu = X + u * d;
            dd ss = dd_from_d(0.0);
            for (int i = 0; i < d; ++i) ss = dd_add(ss, dd_mul(xu[i], xu[i]));
            dd inv_rms = dd_div(dd_from_d(1.0), dd_sqrt(dd_add(dd_div(ss, d_dd), eps_f)));
            if (m->gamma_final) {
                for (int i = 0; i < d; ++i)
                    xu[i] = dd_mul_d(dd_mul(xu[i], inv_rms), m->gamma_final[i]);
            } else {
                for (int i = 0; i < d; ++i)
                    xu[i] = dd_mul(xu[i], inv_rms);
            }
        }
    }

    if (m->vocab_size > 0 && m->W_unemb) {
        int Vsz = m->vocab_size;
        for (int u = 0; u < n; ++u) {
            const dd *xu = X + u * d;
            dd *yu = Y_out + (size_t)u * Vsz;
            for (int v = 0; v < Vsz; ++v) {
                const double *rw = m->W_unemb + (size_t)v * d;
                dd acc = dd_from_d(0.0);
                for (int i = 0; i < d; ++i) acc = dd_add(acc, dd_mul_d(xu[i], rw[i]));
                yu[v] = acc;
            }
        }
    } else {
        memcpy(Y_out, X, (size_t)n * d * sizeof(dd));
    }
}

/* =========================================================================
 * Exact IEEE 754 binary128 (MPFR 113-bit) single forward pass
 * ========================================================================= */

/* Exact IEEE 754 binary128 (MPFR 113-bit) single forward pass from mpfr_t inputs */
static void forward_mpfr113_single_mpfr(
    const TransformerModel *m, int n, const mpfr_t *X_in, double scale, mpfr_t *Y_out
) {
    const mpfr_prec_t P = 113;
    const int d = m->d, dh = m->d_head, half = dh / 2;

    int max_H = 0, max_Hkv = 0, max_df = 0;
    for (int l = 0; l < m->L; ++l) {
        if (m->H[l] > max_H) max_H = m->H[l];
        if (m->H_kv[l] > max_Hkv) max_Hkv = m->H_kv[l];
        if (m->d_ffn[l] > max_df) max_df = m->d_ffn[l];
    }

    size_t nX = (size_t)n * d;
    size_t nQ = (size_t)n * max_H * dh;
    size_t nKV = (size_t)n * max_Hkv * dh;
    size_t nO = (size_t)max_H * dh;
    mpfr_t *X = (mpfr_t *)malloc(nX * sizeof(mpfr_t));
    mpfr_t *Xn = (mpfr_t *)malloc(nX * sizeof(mpfr_t));
    mpfr_t *Q = (mpfr_t *)malloc(nQ * sizeof(mpfr_t));
    mpfr_t *K = (mpfr_t *)malloc(nKV * sizeof(mpfr_t));
    mpfr_t *V = (mpfr_t *)malloc(nKV * sizeof(mpfr_t));
    mpfr_t *O_ctx = (mpfr_t *)malloc(nO * sizeof(mpfr_t));
    mpfr_t *scores = (mpfr_t *)malloc((size_t)n * sizeof(mpfr_t));
    mpfr_t *ffn_hid = (mpfr_t *)malloc((size_t)max_df * sizeof(mpfr_t));

    for (size_t i = 0; i < nX; ++i) { mpfr_init2(X[i], P); mpfr_init2(Xn[i], P); }
    for (size_t i = 0; i < nQ; ++i) mpfr_init2(Q[i], P);
    for (size_t i = 0; i < nKV; ++i) { mpfr_init2(K[i], P); mpfr_init2(V[i], P); }
    for (size_t i = 0; i < nO; ++i) mpfr_init2(O_ctx[i], P);
    for (int i = 0; i < n; ++i) mpfr_init2(scores[i], P);
    for (int i = 0; i < max_df; ++i) mpfr_init2(ffn_hid[i], P);

    mpfr_t t1, t2, t3, t4, ss, inv_rms, sqrt_dh, c_ang, s_ang, ang;
    mpfr_init2(t1, P); mpfr_init2(t2, P); mpfr_init2(t3, P); mpfr_init2(t4, P);
    mpfr_init2(ss, P); mpfr_init2(inv_rms, P); mpfr_init2(sqrt_dh, P);
    mpfr_init2(c_ang, P); mpfr_init2(s_ang, P); mpfr_init2(ang, P);
    mpfr_set_si(sqrt_dh, dh, MPFR_RNDN);
    mpfr_sqrt(sqrt_dh, sqrt_dh, MPFR_RNDN);

    for (size_t i = 0; i < nX; ++i) {
        mpfr_mul_d(X[i], X_in[i], scale, MPFR_RNDN);
    }

    for (int l = 0; l < m->L; ++l) {
        int hl = m->H[l], hkvl = m->H_kv[l], df = m->d_ffn[l];
        int group_size = hl / hkvl;

        for (int u = 0; u < n; ++u) {
            mpfr_set_zero(ss, 1);
            for (int i = 0; i < d; ++i) {
                mpfr_mul(t1, X[u * d + i], X[u * d + i], MPFR_RNDN);
                mpfr_add(ss, ss, t1, MPFR_RNDN);
            }
            mpfr_div_si(ss, ss, d, MPFR_RNDN);
            mpfr_add_d(ss, ss, m->eps_norm, MPFR_RNDN);
            mpfr_sqrt(ss, ss, MPFR_RNDN);
            mpfr_ui_div(inv_rms, 1, ss, MPFR_RNDN);
            for (int i = 0; i < d; ++i) {
                mpfr_mul(Xn[u * d + i], X[u * d + i], inv_rms, MPFR_RNDN);
                if (m->gamma_attn[l])
                    mpfr_mul_d(Xn[u * d + i], Xn[u * d + i], m->gamma_attn[l][i], MPFR_RNDN);
            }
        }

        for (int u = 0; u < n; ++u) {
            for (int r = 0; r < hl * dh; ++r) {
                const double *row = m->WQ[l] + (size_t)r * d;
                mpfr_set_d(t2, m->bQ[l] ? m->bQ[l][r] : 0.0, MPFR_RNDN);
                for (int i = 0; i < d; ++i) {
                    mpfr_mul_d(t1, Xn[u * d + i], row[i], MPFR_RNDN);
                    mpfr_add(t2, t2, t1, MPFR_RNDN);
                }
                mpfr_set(Q[(size_t)u * hl * dh + r], t2, MPFR_RNDN);
            }
            for (int r = 0; r < hkvl * dh; ++r) {
                const double *rk = m->WK[l] + (size_t)r * d;
                const double *rv = m->WV[l] + (size_t)r * d;
                mpfr_set_d(t2, m->bK[l] ? m->bK[l][r] : 0.0, MPFR_RNDN);
                mpfr_set_d(t3, m->bV[l] ? m->bV[l][r] : 0.0, MPFR_RNDN);
                for (int i = 0; i < d; ++i) {
                    mpfr_mul_d(t1, Xn[u * d + i], rk[i], MPFR_RNDN);
                    mpfr_add(t2, t2, t1, MPFR_RNDN);
                    mpfr_mul_d(t1, Xn[u * d + i], rv[i], MPFR_RNDN);
                    mpfr_add(t3, t3, t1, MPFR_RNDN);
                }
                mpfr_set(K[(size_t)u * hkvl * dh + r], t2, MPFR_RNDN);
                mpfr_set(V[(size_t)u * hkvl * dh + r], t3, MPFR_RNDN);
            }
            for (int r = 0; r < half; ++r) {
                mpfr_set_d(ang, m->rope_theta[r], MPFR_RNDN);
                mpfr_mul_si(ang, ang, u + 1, MPFR_RNDN);
                mpfr_sin_cos(s_ang, c_ang, ang, MPFR_RNDN);
                for (int h = 0; h < hl; ++h) {
                    size_t idx = ((size_t)u * hl + h) * dh + 2 * r;
                    mpfr_mul(t1, c_ang, Q[idx], MPFR_RNDN);
                    mpfr_mul(t2, s_ang, Q[idx + 1], MPFR_RNDN);
                    mpfr_sub(t3, t1, t2, MPFR_RNDN);
                    mpfr_mul(t1, s_ang, Q[idx], MPFR_RNDN);
                    mpfr_mul(t2, c_ang, Q[idx + 1], MPFR_RNDN);
                    mpfr_add(Q[idx + 1], t1, t2, MPFR_RNDN);
                    mpfr_set(Q[idx], t3, MPFR_RNDN);
                }
                for (int h = 0; h < hkvl; ++h) {
                    size_t idx = ((size_t)u * hkvl + h) * dh + 2 * r;
                    mpfr_mul(t1, c_ang, K[idx], MPFR_RNDN);
                    mpfr_mul(t2, s_ang, K[idx + 1], MPFR_RNDN);
                    mpfr_sub(t3, t1, t2, MPFR_RNDN);
                    mpfr_mul(t1, s_ang, K[idx], MPFR_RNDN);
                    mpfr_mul(t2, c_ang, K[idx + 1], MPFR_RNDN);
                    mpfr_add(K[idx + 1], t1, t2, MPFR_RNDN);
                    mpfr_set(K[idx], t3, MPFR_RNDN);
                }
            }
        }

        for (int u = 0; u < n; ++u) {
            for (int h = 0; h < hl; ++h) {
                int kv_h = h / group_size;
                for (int s = 0; s <= u; ++s) {
                    mpfr_set_zero(t2, 1);
                    for (int i = 0; i < dh; ++i) {
                        mpfr_mul(t1, Q[((size_t)u * hl + h) * dh + i],
                                     K[((size_t)s * hkvl + kv_h) * dh + i], MPFR_RNDN);
                        mpfr_add(t2, t2, t1, MPFR_RNDN);
                    }
                    mpfr_div(scores[s], t2, sqrt_dh, MPFR_RNDN);
                    if (s == 0 || mpfr_cmp(scores[s], t4) > 0) mpfr_set(t4, scores[s], MPFR_RNDN);
                }
                mpfr_set_zero(t3, 1);
                for (int s = 0; s <= u; ++s) {
                    mpfr_sub(t1, scores[s], t4, MPFR_RNDN);
                    mpfr_exp(scores[s], t1, MPFR_RNDN);
                    mpfr_add(t3, t3, scores[s], MPFR_RNDN);
                }
                for (int i = 0; i < dh; ++i) mpfr_set_zero(O_ctx[h * dh + i], 1);
                for (int s = 0; s <= u; ++s) {
                    mpfr_div(t2, scores[s], t3, MPFR_RNDN);
                    for (int i = 0; i < dh; ++i) {
                        mpfr_mul(t1, t2, V[((size_t)s * hkvl + kv_h) * dh + i], MPFR_RNDN);
                        mpfr_add(O_ctx[h * dh + i], O_ctx[h * dh + i], t1, MPFR_RNDN);
                    }
                }
            }
            int tot_hd = hl * dh;
            for (int i = 0; i < d; ++i) {
                const double *ro = m->WO[l] + (size_t)i * tot_hd;
                mpfr_set_d(t2, m->bO[l] ? m->bO[l][i] : 0.0, MPFR_RNDN);
                for (int j = 0; j < tot_hd; ++j) {
                    mpfr_mul_d(t1, O_ctx[j], ro[j], MPFR_RNDN);
                    mpfr_add(t2, t2, t1, MPFR_RNDN);
                }
                mpfr_add(X[u * d + i], X[u * d + i], t2, MPFR_RNDN);
            }
        }

        for (int u = 0; u < n; ++u) {
            mpfr_set_zero(ss, 1);
            for (int i = 0; i < d; ++i) {
                mpfr_mul(t1, X[u * d + i], X[u * d + i], MPFR_RNDN);
                mpfr_add(ss, ss, t1, MPFR_RNDN);
            }
            mpfr_div_si(ss, ss, d, MPFR_RNDN);
            mpfr_add_d(ss, ss, m->eps_norm, MPFR_RNDN);
            mpfr_sqrt(ss, ss, MPFR_RNDN);
            mpfr_ui_div(inv_rms, 1, ss, MPFR_RNDN);
            for (int i = 0; i < d; ++i) {
                mpfr_mul(Xn[u * d + i], X[u * d + i], inv_rms, MPFR_RNDN);
                if (m->gamma_ffn[l])
                    mpfr_mul_d(Xn[u * d + i], Xn[u * d + i], m->gamma_ffn[l][i], MPFR_RNDN);
            }
            for (int j = 0; j < df; ++j) {
                const double *rg = m->Wgate[l] + (size_t)j * d;
                const double *ru = m->Wup[l] + (size_t)j * d;
                mpfr_set_d(t2, m->bgate[l] ? m->bgate[l][j] : 0.0, MPFR_RNDN);
                mpfr_set_d(t3, m->bup[l] ? m->bup[l][j] : 0.0, MPFR_RNDN);
                for (int i = 0; i < d; ++i) {
                    mpfr_mul_d(t1, Xn[u * d + i], rg[i], MPFR_RNDN);
                    mpfr_add(t2, t2, t1, MPFR_RNDN);
                    mpfr_mul_d(t1, Xn[u * d + i], ru[i], MPFR_RNDN);
                    mpfr_add(t3, t3, t1, MPFR_RNDN);
                }
                if (m->activation == 1) {
                    mpfr_set_ui(t4, 2, MPFR_RNDN);
                    mpfr_sqrt(t4, t4, MPFR_RNDN);
                    mpfr_div(t1, t2, t4, MPFR_RNDN);
                    mpfr_neg(t1, t1, MPFR_RNDN);
                    mpfr_erfc(t1, t1, MPFR_RNDN);
                    mpfr_mul(t4, t2, t1, MPFR_RNDN);
                    mpfr_mul_d(t4, t4, 0.5, MPFR_RNDN);
                } else {
                    mpfr_neg(t1, t2, MPFR_RNDN);
                    mpfr_exp(t1, t1, MPFR_RNDN);
                    mpfr_add_ui(t1, t1, 1, MPFR_RNDN);
                    mpfr_div(t4, t2, t1, MPFR_RNDN);
                }
                mpfr_mul(ffn_hid[j], t4, t3, MPFR_RNDN);
            }
            for (int i = 0; i < d; ++i) {
                const double *rd = m->Wdown[l] + (size_t)i * df;
                mpfr_set_d(t2, m->bdown[l] ? m->bdown[l][i] : 0.0, MPFR_RNDN);
                for (int j = 0; j < df; ++j) {
                    mpfr_mul_d(t1, ffn_hid[j], rd[j], MPFR_RNDN);
                    mpfr_add(t2, t2, t1, MPFR_RNDN);
                }
                mpfr_add(X[u * d + i], X[u * d + i], t2, MPFR_RNDN);
            }
        }
    }

    if (m->has_final_norm) {
        for (int u = 0; u < n; ++u) {
            mpfr_set_zero(ss, 1);
            for (int i = 0; i < d; ++i) {
                mpfr_mul(t1, X[u * d + i], X[u * d + i], MPFR_RNDN);
                mpfr_add(ss, ss, t1, MPFR_RNDN);
            }
            mpfr_div_si(ss, ss, d, MPFR_RNDN);
            mpfr_add_d(ss, ss, m->eps_final, MPFR_RNDN);
            mpfr_sqrt(ss, ss, MPFR_RNDN);
            mpfr_ui_div(inv_rms, 1, ss, MPFR_RNDN);
            for (int i = 0; i < d; ++i) {
                mpfr_mul(X[u * d + i], X[u * d + i], inv_rms, MPFR_RNDN);
                if (m->gamma_final)
                    mpfr_mul_d(X[u * d + i], X[u * d + i], m->gamma_final[i], MPFR_RNDN);
            }
        }
    }

    if (m->vocab_size > 0 && m->W_unemb) {
        int Vsz = m->vocab_size;
        for (int u = 0; u < n; ++u) {
            for (int v = 0; v < Vsz; ++v) {
                const double *rw = m->W_unemb + (size_t)v * d;
                mpfr_set_zero(t2, 1);
                for (int i = 0; i < d; ++i) {
                    mpfr_mul_d(t1, X[u * d + i], rw[i], MPFR_RNDN);
                    mpfr_add(t2, t2, t1, MPFR_RNDN);
                }
                mpfr_set(Y_out[(size_t)u * Vsz + v], t2, MPFR_RNDN);
            }
        }
    } else {
        for (size_t i = 0; i < nX; ++i) mpfr_set(Y_out[i], X[i], MPFR_RNDN);
    }

    for (size_t i = 0; i < nX; ++i) { mpfr_clear(X[i]); mpfr_clear(Xn[i]); }
    for (size_t i = 0; i < nQ; ++i) mpfr_clear(Q[i]);
    for (size_t i = 0; i < nKV; ++i) { mpfr_clear(K[i]); mpfr_clear(V[i]); }
    for (size_t i = 0; i < nO; ++i) mpfr_clear(O_ctx[i]);
    for (int i = 0; i < n; ++i) mpfr_clear(scores[i]);
    for (int i = 0; i < max_df; ++i) mpfr_clear(ffn_hid[i]);
    free(X); free(Xn); free(Q); free(K); free(V);
    free(O_ctx); free(scores); free(ffn_hid);
    mpfr_clear(t1); mpfr_clear(t2); mpfr_clear(t3); mpfr_clear(t4);
    mpfr_clear(ss); mpfr_clear(inv_rms); mpfr_clear(sqrt_dh);
    mpfr_clear(c_ang); mpfr_clear(s_ang); mpfr_clear(ang);
}

static void forward_mpfr113_single(
    const TransformerModel *m, int n, const double *X_in, double scale, mpfr_t *Y_out
) {
    size_t nX = (size_t)n * m->d;
    mpfr_t *Xm = (mpfr_t *)malloc(nX * sizeof(mpfr_t));
    for (size_t i = 0; i < nX; ++i) {
        mpfr_init2(Xm[i], 113);
        mpfr_set_d(Xm[i], X_in[i], MPFR_RNDN);
    }
    forward_mpfr113_single_mpfr(m, n, Xm, scale, Y_out);
    for (size_t i = 0; i < nX; ++i) mpfr_clear(Xm[i]);
    free(Xm);
}

/* Compute exact Taylor-coefficient weights at x=0 for nodes t_nodes[0..q-1]
 * for requested orders orders[0..num_orders-1] (coefficient of x^ord in interpolating poly).
 * Computed in MPFR 160-bit and stored in dd array wt_dd[num_orders * q]. */
static void compute_taylor_weights_dd(
    int q, const double *t_nodes, int num_orders, const int *orders, dd *wt_dd
) {
    mpfr_t *u = (mpfr_t *)malloc(q * sizeof(mpfr_t));
    mpfr_t *poly = (mpfr_t *)malloc((q + 1) * sizeof(mpfr_t));
    mpfr_t denom, tmp, rem;
    mpfr_init2(denom, 160);
    mpfr_init2(tmp, 160);
    mpfr_init2(rem, 160);
    for (int i = 0; i < q; ++i) {
        mpfr_init2(u[i], 160);
        mpfr_set_d(u[i], t_nodes[i], MPFR_RNDN);
    }
    for (int i = 0; i <= q; ++i) mpfr_init2(poly[i], 160);

    for (int j = 0; j < q; ++j) {
        mpfr_set_ui(denom, 1, MPFR_RNDN);
        mpfr_set_ui(poly[0], 1, MPFR_RNDN);
        int deg = 0;
        for (int i = 0; i < q; ++i) {
            if (i == j) continue;
            mpfr_sub(tmp, u[j], u[i], MPFR_RNDN);
            mpfr_mul(denom, denom, tmp, MPFR_RNDN);
            mpfr_set_zero(poly[deg + 1], 1);
            for (int k = deg; k >= 0; --k) {
                mpfr_add(poly[k + 1], poly[k + 1], poly[k], MPFR_RNDN);
                mpfr_mul(tmp, poly[k], u[i], MPFR_RNDN);
                mpfr_neg(poly[k], tmp, MPFR_RNDN);
            }
            deg++;
        }
        for (int o = 0; o < num_orders; ++o) {
            int ord = orders[o];
            if (ord < 0 || ord > deg) {
                wt_dd[o * q + j] = dd_from_d(0.0);
                continue;
            }
            mpfr_div(tmp, poly[ord], denom, MPFR_RNDN);
            double hi = mpfr_get_d(tmp, MPFR_RNDN);
            mpfr_sub_d(rem, tmp, hi, MPFR_RNDN);
            double lo = mpfr_get_d(rem, MPFR_RNDN);
            wt_dd[o * q + j].hi = hi;
            wt_dd[o * q + j].lo = lo;
        }
    }
    for (int i = 0; i < q; ++i) mpfr_clear(u[i]);
    for (int i = 0; i <= q; ++i) mpfr_clear(poly[i]);
    free(u); free(poly);
    mpfr_clear(denom); mpfr_clear(tmp); mpfr_clear(rem);
}

/* =========================================================================
 * Helper: compute Lagrange weights for polynomial extrapolation in u = 1/eta
 * Returns w0[q] (value at u=0), w1[q] (1st deriv at u=0), w2[q] (2nd deriv/2 at u=0)
 * computed in MPFR 128-bit and returned as double-double.
 * ========================================================================= */

static void compute_extrap_weights_dd(
    int q, const double *etas, dd *w0, dd *w1, dd *w2
) {
    mpfr_t *u = (mpfr_t *)malloc(q * sizeof(mpfr_t));
    mpfr_t *poly = (mpfr_t *)malloc((q + 1) * sizeof(mpfr_t));
    mpfr_t denom, tmp, rem;
    mpfr_init2(denom, 160);
    mpfr_init2(tmp, 160);
    mpfr_init2(rem, 160);
    for (int i = 0; i < q; ++i) {
        mpfr_init2(u[i], 160);
        mpfr_set_d(tmp, etas[i], MPFR_RNDN);
        mpfr_ui_div(u[i], 1, tmp, MPFR_RNDN);
    }
    for (int i = 0; i <= q; ++i) mpfr_init2(poly[i], 160);

    for (int j = 0; j < q; ++j) {
        /* Build prod_{i != j} (x - u_i) / (u_j - u_i) */
        mpfr_set_ui(denom, 1, MPFR_RNDN);
        mpfr_set_ui(poly[0], 1, MPFR_RNDN);
        int deg = 0;
        for (int i = 0; i < q; ++i) {
            if (i == j) continue;
            mpfr_sub(tmp, u[j], u[i], MPFR_RNDN);
            mpfr_mul(denom, denom, tmp, MPFR_RNDN);
            mpfr_set_zero(poly[deg + 1], 1);
            for (int k = deg; k >= 0; --k) {
                mpfr_add(poly[k + 1], poly[k + 1], poly[k], MPFR_RNDN);
                mpfr_mul(tmp, poly[k], u[i], MPFR_RNDN);
                mpfr_neg(poly[k], tmp, MPFR_RNDN);
            }
            deg++;
        }
        /* c0 = poly[0]/denom, c1 = poly[1]/denom, c2 = poly[2]/denom */
        dd *targets[3] = {w0, w1, w2};
        for (int ord = 0; ord < 3; ++ord) {
            if (!targets[ord]) continue;
            if (ord > deg) {
                targets[ord][j] = dd_from_d(0.0);
                continue;
            }
            mpfr_div(tmp, poly[ord], denom, MPFR_RNDN);
            double hi = mpfr_get_d(tmp, MPFR_RNDN);
            mpfr_sub_d(rem, tmp, hi, MPFR_RNDN);
            double lo = mpfr_get_d(rem, MPFR_RNDN);
            targets[ord][j].hi = hi;
            targets[ord][j].lo = lo;
        }
    }

    for (int i = 0; i < q; ++i) mpfr_clear(u[i]);
    for (int i = 0; i <= q; ++i) mpfr_clear(poly[i]);
    free(u); free(poly);
    mpfr_clear(denom); mpfr_clear(tmp); mpfr_clear(rem);
}

/* =========================================================================
 * Public Exported APIs (callable from Python ctypes)
 * ========================================================================= */

/* 1. Raw batched forward evaluation: X_batch [B, n, d] -> Y_batch [B, n, out_dim] */
typedef struct {
    const TransformerModel *m;
    int B, n, out_dim, prec_mode;
    const double *X_batch;
    double *Y_batch;
    int t_start, t_end;
} RawBatchJob;

static void *raw_batch_worker(void *arg) {
    RawBatchJob *job = (RawBatchJob *)arg;
    const TransformerModel *m = job->m;
    int n = job->n, d = m->d, out_dim = job->out_dim;
    if (job->prec_mode == 0) {
        for (int b = job->t_start; b < job->t_end; ++b) {
            forward_f64_single(m, n, job->X_batch + (size_t)b * n * d, 1.0,
                               job->Y_batch + (size_t)b * n * out_dim);
        }
    } else if (job->prec_mode == 1) {
        DDScratch sc;
        dd_scratch_init(&sc, m, n);
        dd *xin = (dd *)malloc((size_t)n * d * sizeof(dd));
        dd *yout = (dd *)malloc((size_t)n * out_dim * sizeof(dd));
        for (int b = job->t_start; b < job->t_end; ++b) {
            const double *src = job->X_batch + (size_t)b * n * d;
            for (int i = 0; i < n * d; ++i) xin[i] = dd_from_d(src[i]);
            forward_dd_single(m, n, xin, dd_from_d(1.0), yout, &sc);
            double *dst = job->Y_batch + (size_t)b * n * out_dim;
            for (int i = 0; i < n * out_dim; ++i) dst[i] = yout[i].hi + yout[i].lo;
        }
        free(xin); free(yout);
        dd_scratch_free(&sc);
    } else {
        mpfr_t *yout = (mpfr_t *)malloc((size_t)n * out_dim * sizeof(mpfr_t));
        for (int i = 0; i < n * out_dim; ++i) mpfr_init2(yout[i], 113);
        for (int b = job->t_start; b < job->t_end; ++b) {
            forward_mpfr113_single(m, n, job->X_batch + (size_t)b * n * d, 1.0, yout);
            double *dst = job->Y_batch + (size_t)b * n * out_dim;
            for (int i = 0; i < n * out_dim; ++i) dst[i] = mpfr_get_d(yout[i], MPFR_RNDN);
        }
        for (int i = 0; i < n * out_dim; ++i) mpfr_clear(yout[i]);
        free(yout);
    }
    return NULL;
}

void eval_raw_batch(
    TransformerModel *m, int B, int n, const double *X_batch, double *Y_batch,
    int prec_mode, int num_threads
) {
    ensure_rope_cache(m, n);
    int out_dim = (m->vocab_size > 0 && m->W_unemb) ? m->vocab_size : m->d;
    if (prec_mode == 0 && (m->d >= 32 || (B >= 8 && m->d >= 20))) {
        int b_blk = 2048 / (n > 0 ? n : 1);
        if (b_blk < 1) b_blk = 1;
        if (b_blk > B) b_blk = B;
        for (int b0 = 0; b0 < B; b0 += b_blk) {
            int bc = (b0 + b_blk <= B) ? b_blk : (B - b0);
            forward_f64_batch(m, bc, n,
                              X_batch + (size_t)b0 * n * m->d, 1.0,
                              Y_batch + (size_t)b0 * n * out_dim, num_threads);
        }
        return;
    }
    if (num_threads < 1) num_threads = 1;
    if (num_threads > B) num_threads = B;
    RawBatchJob *jobs = (RawBatchJob *)malloc((size_t)num_threads * sizeof(RawBatchJob));
    for (int t = 0; t < num_threads; ++t) {
        int s = (B * t) / num_threads;
        int e = (B * (t + 1)) / num_threads;
        jobs[t] = (RawBatchJob){m, B, n, out_dim, prec_mode, X_batch, Y_batch, s, e};
    }
    run_pthreads_safe(raw_batch_worker, jobs, sizeof(RawBatchJob), num_threads);
    free(jobs);
}

/*
 * 2. Batched G0/G1 (and optionally G2 for Final-RMSNorm) scale-extrapolation oracle!
 *    If subtract_residual == 1 (standard raw residual interface):
 *      Computes R(eta) = F_n(eta X) - eta X, then extrapolates constant (G0) and 1/eta (G1).
 *    If subtract_residual == 0 (Final-RMSNorm / Logits interface):
 *      Computes R(eta) = F_n(eta X), then extrapolates eta^0 (c0), eta^{-1} (c1), eta^{-2} (c2).
 */
typedef struct {
    const TransformerModel *m;
    int B, n, out_dim, q_scale, prec_mode, subtract_residual;
    const double *etas;
    const dd *w0, *w1, *w2;
    const double *X_batch;
    double *G0_out, *G1_out, *G2_out;
    int t_start, t_end;
} ScaleJob;

static void *scale_batch_worker(void *arg) {
    ScaleJob *job = (ScaleJob *)arg;
    const TransformerModel *m = job->m;
    int n = job->n, d = m->d, out_dim = job->out_dim, q = job->q_scale;
    int sub_res = job->subtract_residual;

    if (job->prec_mode == 0) {
        double *yout = (double *)malloc((size_t)n * out_dim * sizeof(double));
        double *g0 = (double *)malloc((size_t)n * out_dim * sizeof(double));
        double *g1 = job->G1_out ? (double *)malloc((size_t)n * out_dim * sizeof(double)) : NULL;
        double *g2 = job->G2_out ? (double *)malloc((size_t)n * out_dim * sizeof(double)) : NULL;

        for (int b = job->t_start; b < job->t_end; ++b) {
            const double *xb = job->X_batch + (size_t)b * n * d;
            memset(g0, 0, (size_t)n * out_dim * sizeof(double));
            if (g1) memset(g1, 0, (size_t)n * out_dim * sizeof(double));
            if (g2) memset(g2, 0, (size_t)n * out_dim * sizeof(double));

            for (int s = 0; s < q; ++s) {
                double eta = job->etas[s];
                forward_f64_single(m, n, xb, eta, yout);
                double w0s = job->w0[s].hi;
                double w1s = g1 ? job->w1[s].hi : 0.0;
                double w2s = g2 ? job->w2[s].hi : 0.0;
                for (int i = 0; i < n * out_dim; ++i) {
                    double r = sub_res ? (yout[i] - eta * xb[i]) : yout[i];
                    g0[i] += w0s * r;
                    if (g1) g1[i] += w1s * r;
                    if (g2) g2[i] += w2s * r;
                }
            }
            if (job->G0_out) memcpy(job->G0_out + (size_t)b * n * out_dim, g0, (size_t)n * out_dim * sizeof(double));
            if (job->G1_out) memcpy(job->G1_out + (size_t)b * n * out_dim, g1, (size_t)n * out_dim * sizeof(double));
            if (job->G2_out) memcpy(job->G2_out + (size_t)b * n * out_dim, g2, (size_t)n * out_dim * sizeof(double));
        }
        free(yout); free(g0); free(g1); free(g2);
    } else if (job->prec_mode == 1) {
        DDScratch sc;
        dd_scratch_init(&sc, m, n);
        dd *xin = (dd *)malloc((size_t)n * d * sizeof(dd));
        dd *yout = (dd *)malloc((size_t)n * out_dim * sizeof(dd));
        dd *g0 = (dd *)malloc((size_t)n * out_dim * sizeof(dd));
        dd *g1 = job->G1_out ? (dd *)malloc((size_t)n * out_dim * sizeof(dd)) : NULL;
        dd *g2 = job->G2_out ? (dd *)malloc((size_t)n * out_dim * sizeof(dd)) : NULL;

        for (int b = job->t_start; b < job->t_end; ++b) {
            const double *xb = job->X_batch + (size_t)b * n * d;
            for (int i = 0; i < n * d; ++i) xin[i] = dd_from_d(xb[i]);
            for (int i = 0; i < n * out_dim; ++i) {
                g0[i] = dd_from_d(0.0);
                if (g1) g1[i] = dd_from_d(0.0);
                if (g2) g2[i] = dd_from_d(0.0);
            }
            for (int s = 0; s < q; ++s) {
                dd eta = dd_from_d(job->etas[s]);
                forward_dd_single(m, n, xin, eta, yout, &sc);
                for (int i = 0; i < n * out_dim; ++i) {
                    dd r = sub_res ? dd_sub(yout[i], dd_mul(eta, xin[i])) : yout[i];
                    g0[i] = dd_add(g0[i], dd_mul(job->w0[s], r));
                    if (g1) g1[i] = dd_add(g1[i], dd_mul(job->w1[s], r));
                    if (g2) g2[i] = dd_add(g2[i], dd_mul(job->w2[s], r));
                }
            }
            if (job->G0_out) {
                double *dst = job->G0_out + (size_t)b * n * out_dim;
                for (int i = 0; i < n * out_dim; ++i) dst[i] = g0[i].hi + g0[i].lo;
            }
            if (job->G1_out) {
                double *dst = job->G1_out + (size_t)b * n * out_dim;
                for (int i = 0; i < n * out_dim; ++i) dst[i] = g1[i].hi + g1[i].lo;
            }
            if (job->G2_out) {
                double *dst = job->G2_out + (size_t)b * n * out_dim;
                for (int i = 0; i < n * out_dim; ++i) dst[i] = g2[i].hi + g2[i].lo;
            }
        }
        free(xin); free(yout); free(g0); free(g1); free(g2);
        dd_scratch_free(&sc);
    } else {
        /* Exact MPFR 113-bit (binary128) */
        const mpfr_prec_t P = 113;
        size_t sz = (size_t)n * out_dim;
        mpfr_t *yout = (mpfr_t *)malloc(sz * sizeof(mpfr_t));
        mpfr_t *g0 = (mpfr_t *)malloc(sz * sizeof(mpfr_t));
        mpfr_t *g1 = job->G1_out ? (mpfr_t *)malloc(sz * sizeof(mpfr_t)) : NULL;
        mpfr_t *g2 = job->G2_out ? (mpfr_t *)malloc(sz * sizeof(mpfr_t)) : NULL;
        mpfr_t r, tmp, w;
        mpfr_init2(r, P); mpfr_init2(tmp, P); mpfr_init2(w, P);
        for (size_t i = 0; i < sz; ++i) {
            mpfr_init2(yout[i], P); mpfr_init2(g0[i], P);
            if (g1) mpfr_init2(g1[i], P);
            if (g2) mpfr_init2(g2[i], P);
        }
        for (int b = job->t_start; b < job->t_end; ++b) {
            const double *xb = job->X_batch + (size_t)b * n * d;
            for (size_t i = 0; i < sz; ++i) {
                mpfr_set_zero(g0[i], 1);
                if (g1) mpfr_set_zero(g1[i], 1);
                if (g2) mpfr_set_zero(g2[i], 1);
            }
            for (int s = 0; s < q; ++s) {
                double eta = job->etas[s];
                forward_mpfr113_single(m, n, xb, eta, yout);
                for (size_t i = 0; i < sz; ++i) {
                    if (sub_res) {
                        mpfr_set_d(tmp, xb[i], MPFR_RNDN);
                        mpfr_mul_d(tmp, tmp, eta, MPFR_RNDN);
                        mpfr_sub(r, yout[i], tmp, MPFR_RNDN);
                    } else {
                        mpfr_set(r, yout[i], MPFR_RNDN);
                    }
                    mpfr_set_d(w, job->w0[s].hi, MPFR_RNDN);
                    mpfr_add_d(w, w, job->w0[s].lo, MPFR_RNDN);
                    mpfr_mul(tmp, w, r, MPFR_RNDN);
                    mpfr_add(g0[i], g0[i], tmp, MPFR_RNDN);
                    if (g1) {
                        mpfr_set_d(w, job->w1[s].hi, MPFR_RNDN);
                        mpfr_add_d(w, w, job->w1[s].lo, MPFR_RNDN);
                        mpfr_mul(tmp, w, r, MPFR_RNDN);
                        mpfr_add(g1[i], g1[i], tmp, MPFR_RNDN);
                    }
                    if (g2) {
                        mpfr_set_d(w, job->w2[s].hi, MPFR_RNDN);
                        mpfr_add_d(w, w, job->w2[s].lo, MPFR_RNDN);
                        mpfr_mul(tmp, w, r, MPFR_RNDN);
                        mpfr_add(g2[i], g2[i], tmp, MPFR_RNDN);
                    }
                }
            }
            if (job->G0_out) {
                double *dst = job->G0_out + (size_t)b * sz;
                for (size_t i = 0; i < sz; ++i) dst[i] = mpfr_get_d(g0[i], MPFR_RNDN);
            }
            if (job->G1_out) {
                double *dst = job->G1_out + (size_t)b * sz;
                for (size_t i = 0; i < sz; ++i) dst[i] = mpfr_get_d(g1[i], MPFR_RNDN);
            }
            if (job->G2_out) {
                double *dst = job->G2_out + (size_t)b * sz;
                for (size_t i = 0; i < sz; ++i) dst[i] = mpfr_get_d(g2[i], MPFR_RNDN);
            }
        }
        for (size_t i = 0; i < sz; ++i) {
            mpfr_clear(yout[i]); mpfr_clear(g0[i]);
            if (g1) mpfr_clear(g1[i]);
            if (g2) mpfr_clear(g2[i]);
        }
        free(yout); free(g0); free(g1); free(g2);
        mpfr_clear(r); mpfr_clear(tmp); mpfr_clear(w);
    }
    return NULL;
}

typedef struct {
    const TransformerModel *m;
    int B, n, out_dim, q_scale, subtract_residual;
    const double *etas;
    const dd *w0, *w1, *w2;
    const double *X_batch;
    double *G0_out, *G1_out, *G2_out;
    int b_start, b_end;
} F64ScaleBatchJob;

static void *f64_scale_batch_worker(void *arg) {
    F64ScaleBatchJob *job = (F64ScaleBatchJob *)arg;
    const TransformerModel *m = job->m;
    int d = m->d, n = job->n, out_dim = job->out_dim;
    int qs = job->q_scale, sub_res = job->subtract_residual;
    int cnt = job->b_end - job->b_start;
    if (cnt <= 0) return NULL;
    int b_blk = 256 / (n > 0 ? n : 1);
    if (b_blk < 1) b_blk = 1;
    if (b_blk > cnt) b_blk = cnt;
    F64BatchScratch ws;
    f64_batch_scratch_init(&ws, m, b_blk * n);
    double *yout = (double *)malloc((size_t)b_blk * n * out_dim * sizeof(double));
    for (int b0 = job->b_start; b0 < job->b_end; b0 += b_blk) {
        int bc = (b0 + b_blk <= job->b_end) ? b_blk : (job->b_end - b0);
        size_t ne = (size_t)bc * n * out_dim;
        const double *xb = job->X_batch + (size_t)b0 * n * d;
        double *g0 = job->G0_out ? (job->G0_out + (size_t)b0 * n * out_dim) : NULL;
        double *g1 = job->G1_out ? (job->G1_out + (size_t)b0 * n * out_dim) : NULL;
        double *g2 = job->G2_out ? (job->G2_out + (size_t)b0 * n * out_dim) : NULL;
        if (g0) memset(g0, 0, ne * sizeof(double));
        if (g1) memset(g1, 0, ne * sizeof(double));
        if (g2) memset(g2, 0, ne * sizeof(double));
        for (int s = 0; s < qs; ++s) {
            double eta = job->etas[s];
            forward_f64_batch_ws(m, bc, n, xb, eta, yout, 1, &ws);
            double w0s = job->w0[s].hi;
            double w1s = g1 ? job->w1[s].hi : 0.0;
            double w2s = g2 ? job->w2[s].hi : 0.0;
            for (size_t i = 0; i < ne; ++i) {
                double r = sub_res ? (yout[i] - eta * xb[i]) : yout[i];
                if (g0) g0[i] += w0s * r;
                if (g1) g1[i] += w1s * r;
                if (g2) g2[i] += w2s * r;
            }
        }
    }
    free(yout);
    f64_batch_scratch_free(&ws);
    return NULL;
}

void eval_scale_extrap_batch(
    TransformerModel *m, int B, int n, const double *X_batch,
    int q_scale, const double *etas, int subtract_residual,
    double *G0_out, double *G1_out, double *G2_out,
    int prec_mode, int num_threads
) {
    ensure_rope_cache(m, n);
    int out_dim = (m->vocab_size > 0 && m->W_unemb) ? m->vocab_size : m->d;
    if (subtract_residual && out_dim != m->d) subtract_residual = 0;
    dd *w0 = (dd *)malloc(q_scale * sizeof(dd));
    dd *w1 = (dd *)malloc(q_scale * sizeof(dd));
    dd *w2 = (dd *)malloc(q_scale * sizeof(dd));
    compute_extrap_weights_dd(q_scale, etas, w0, w1, w2);

    if (prec_mode == 0 && (m->d >= 32 || (B >= 8 && m->d >= 20))) {
        int nth = (num_threads < 1) ? 1 : num_threads;
        int min_per_th = (n <= 1) ? 64 : 16;
        int max_th = (B + min_per_th - 1) / min_per_th;
        if (nth > max_th) nth = max_th;
        F64ScaleBatchJob *jobs = (F64ScaleBatchJob *)malloc((size_t)nth * sizeof(F64ScaleBatchJob));
        for (int t = 0; t < nth; ++t) {
            int s = (B * t) / nth, e = (B * (t + 1)) / nth;
            jobs[t] = (F64ScaleBatchJob){m, B, n, out_dim, q_scale, subtract_residual,
                                         etas, w0, w1, w2, X_batch, G0_out, G1_out, G2_out, s, e};
        }
        run_pthreads_safe(f64_scale_batch_worker, jobs, sizeof(F64ScaleBatchJob), nth);
        free(jobs);
        free(w0); free(w1); free(w2);
        return;
    }

    if (num_threads < 1) num_threads = 1;
    if (num_threads > B) num_threads = B;
    ScaleJob *jobs = (ScaleJob *)malloc((size_t)num_threads * sizeof(ScaleJob));
    for (int t = 0; t < num_threads; ++t) {
        int s = (B * t) / num_threads;
        int e = (B * (t + 1)) / num_threads;
        jobs[t] = (ScaleJob){m, B, n, out_dim, q_scale, prec_mode, subtract_residual,
                             etas, w0, w1, w2, X_batch, G0_out, G1_out, G2_out, s, e};
    }
    run_pthreads_safe(scale_batch_worker, jobs, sizeof(ScaleJob), num_threads);
    free(jobs);
    free(w0); free(w1); free(w2);
}

/*
 * 3. Fused Spherical Taylor-Coefficient Probe in High Precision!
 *    For each pair (anchor_a, dir_m) in [n_anc x n_dir], evaluates the 1-token spherical arc
 *       x(t) = sqrt(1 - t^2 / d) * x_a + t * z_m
 *    at q_t nodes t_0, ..., t_{q_t-1}, extrapolates G0(x(t)) in high precision, and takes
 *    weighted linear combinations over t with weights wt_out[num_orders x q_t] to directly
 *    return Taylor coefficients (e.g., t^3, t^4, t^5) with ZERO intermediate float64 rounding!
 *
 *    If subtract_residual == 0 (Final-RMSNorm / Logits mode), extrapolates c1 (order 1/eta)
 *    instead of c0, i.e., W_eff * Pi_{x(t)^perp} G0(x(t))!
 */
typedef struct {
    const TransformerModel *m;
    int n_anc, n_dir, out_dim, q_scale, q_t, num_orders, prec_mode, subtract_residual;
    const double *anchors;   /* [n_anc x d] */
    const double *dirs;      /* [n_dir x d] */
    const double *etas;
    const dd *w_extrap;      /* w0 if sub_res==1 else w1 */
    const double *t_nodes;   /* [q_t] */
    const dd *wt_dd;         /* [num_orders x q_t] exact 106-bit Lagrange weights */
    double *out;             /* [num_orders x n_anc x n_dir x out_dim] */
    int job_start, job_end;  /* flattened index over n_anc * n_dir */
} SphericalTaylorJob;

static void *spherical_taylor_worker(void *arg) {
    SphericalTaylorJob *job = (SphericalTaylorJob *)arg;
    const TransformerModel *m = job->m;
    int d = m->d, out_dim = job->out_dim;
    int qs = job->q_scale, qt = job->q_t, n_ord = job->num_orders;
    int sub_res = job->subtract_residual;
    int total_pairs = job->n_anc * job->n_dir;

    if (job->prec_mode == 0) {
        double *x_pt = (double *)malloc(d * sizeof(double));
        double *yout = (double *)malloc(out_dim * sizeof(double));
        double *g0 = (double *)malloc(out_dim * sizeof(double));
        double *acc = (double *)malloc((size_t)n_ord * out_dim * sizeof(double));

        for (int idx = job->job_start; idx < job->job_end; ++idx) {
            int a = idx / job->n_dir;
            int dm = idx % job->n_dir;
            const double *xa = job->anchors + (size_t)a * d;
            const double *zm = job->dirs + (size_t)dm * d;
            memset(acc, 0, (size_t)n_ord * out_dim * sizeof(double));

            for (int ti = 0; ti < qt; ++ti) {
                double t = job->t_nodes[ti];
                double rad = sqrt(1.0 - (t * t) / (double)d);
                for (int i = 0; i < d; ++i) x_pt[i] = rad * xa[i] + t * zm[i];
                memset(g0, 0, out_dim * sizeof(double));
                for (int s = 0; s < qs; ++s) {
                    double eta = job->etas[s];
                    forward_f64_single(m, 1, x_pt, eta, yout);
                    double ws = job->w_extrap[s].hi;
                    for (int i = 0; i < out_dim; ++i) {
                        double r = sub_res ? (yout[i] - eta * x_pt[i]) : yout[i];
                        g0[i] += ws * r;
                    }
                }
                for (int o = 0; o < n_ord; ++o) {
                    double wt = job->wt_dd[o * qt + ti].hi;
                    if (wt == 0.0) continue;
                    double *ao = acc + (size_t)o * out_dim;
                    for (int i = 0; i < out_dim; ++i) ao[i] += wt * g0[i];
                }
            }
            for (int o = 0; o < n_ord; ++o) {
                double *dst = job->out + ((size_t)o * total_pairs + idx) * out_dim;
                memcpy(dst, acc + (size_t)o * out_dim, out_dim * sizeof(double));
            }
        }
        free(x_pt); free(yout); free(g0); free(acc);
    } else if (job->prec_mode == 1) {
        DDScratch sc;
        dd_scratch_init(&sc, m, 1);
        dd *x_pt = (dd *)malloc(d * sizeof(dd));
        dd *yout = (dd *)malloc(out_dim * sizeof(dd));
        dd *g0 = (dd *)malloc(out_dim * sizeof(dd));
        dd *acc = (dd *)malloc((size_t)n_ord * out_dim * sizeof(dd));
        dd d_dd = dd_from_d((double)d);

        for (int idx = job->job_start; idx < job->job_end; ++idx) {
            int a = idx / job->n_dir;
            int dm = idx % job->n_dir;
            const double *xa = job->anchors + (size_t)a * d;
            const double *zm = job->dirs + (size_t)dm * d;
            for (int i = 0; i < n_ord * out_dim; ++i) acc[i] = dd_from_d(0.0);

            for (int ti = 0; ti < qt; ++ti) {
                dd t = dd_from_d(job->t_nodes[ti]);
                dd rad = dd_sqrt(dd_sub(dd_from_d(1.0), dd_div(dd_mul(t, t), d_dd)));
                for (int i = 0; i < d; ++i)
                    x_pt[i] = dd_add(dd_mul_d(rad, xa[i]), dd_mul_d(t, zm[i]));
                for (int i = 0; i < out_dim; ++i) g0[i] = dd_from_d(0.0);
                for (int s = 0; s < qs; ++s) {
                    dd eta = dd_from_d(job->etas[s]);
                    forward_dd_single(m, 1, x_pt, eta, yout, &sc);
                    for (int i = 0; i < out_dim; ++i) {
                        dd r = sub_res ? dd_sub(yout[i], dd_mul(eta, x_pt[i])) : yout[i];
                        g0[i] = dd_add(g0[i], dd_mul(job->w_extrap[s], r));
                    }
                }
                for (int o = 0; o < n_ord; ++o) {
                    dd wt = job->wt_dd[o * qt + ti];
                    if (wt.hi == 0.0 && wt.lo == 0.0) continue;
                    dd *ao = acc + (size_t)o * out_dim;
                    for (int i = 0; i < out_dim; ++i) ao[i] = dd_add(ao[i], dd_mul(g0[i], wt));
                }
            }
            for (int o = 0; o < n_ord; ++o) {
                double *dst = job->out + ((size_t)o * total_pairs + idx) * out_dim;
                dd *ao = acc + (size_t)o * out_dim;
                for (int i = 0; i < out_dim; ++i) dst[i] = ao[i].hi + ao[i].lo;
            }
        }
        free(x_pt); free(yout); free(g0); free(acc);
        dd_scratch_free(&sc);
    } else {
        /* Exact MPFR 113-bit (binary128) */
        const mpfr_prec_t P = 113;
        mpfr_t *x_pt = (mpfr_t *)malloc(d * sizeof(mpfr_t));
        mpfr_t *yout = (mpfr_t *)malloc(out_dim * sizeof(mpfr_t));
        mpfr_t *g0 = (mpfr_t *)malloc(out_dim * sizeof(mpfr_t));
        mpfr_t *acc = (mpfr_t *)malloc((size_t)n_ord * out_dim * sizeof(mpfr_t));
        mpfr_t r, tmp, w, tm, rad, one;
        mpfr_init2(r, P); mpfr_init2(tmp, P); mpfr_init2(w, P);
        mpfr_init2(tm, P); mpfr_init2(rad, P); mpfr_init2(one, P);
        mpfr_set_ui(one, 1, MPFR_RNDN);
        for (int i = 0; i < d; ++i) mpfr_init2(x_pt[i], P);
        for (int i = 0; i < out_dim; ++i) { mpfr_init2(yout[i], P); mpfr_init2(g0[i], P); }
        for (int i = 0; i < n_ord * out_dim; ++i) mpfr_init2(acc[i], P);

        for (int idx = job->job_start; idx < job->job_end; ++idx) {
            int a = idx / job->n_dir;
            int dm = idx % job->n_dir;
            const double *xa = job->anchors + (size_t)a * d;
            const double *zm = job->dirs + (size_t)dm * d;
            for (int i = 0; i < n_ord * out_dim; ++i) mpfr_set_zero(acc[i], 1);

            for (int ti = 0; ti < qt; ++ti) {
                mpfr_set_d(tm, job->t_nodes[ti], MPFR_RNDN);
                mpfr_mul(tmp, tm, tm, MPFR_RNDN);
                mpfr_div_si(tmp, tmp, d, MPFR_RNDN);
                mpfr_sub(rad, one, tmp, MPFR_RNDN);
                mpfr_sqrt(rad, rad, MPFR_RNDN);
                for (int i = 0; i < d; ++i) {
                    mpfr_mul_d(tmp, rad, xa[i], MPFR_RNDN);
                    mpfr_mul_d(r, tm, zm[i], MPFR_RNDN);
                    mpfr_add(x_pt[i], tmp, r, MPFR_RNDN);
                }
                for (int i = 0; i < out_dim; ++i) mpfr_set_zero(g0[i], 1);
                for (int s = 0; s < qs; ++s) {
                    double eta = job->etas[s];
                    forward_mpfr113_single_mpfr(m, 1, x_pt, eta, yout);
                    mpfr_set_d(w, job->w_extrap[s].hi, MPFR_RNDN);
                    mpfr_add_d(w, w, job->w_extrap[s].lo, MPFR_RNDN);
                    for (int i = 0; i < out_dim; ++i) {
                        if (sub_res) {
                            mpfr_mul_d(tmp, x_pt[i], eta, MPFR_RNDN);
                            mpfr_sub(r, yout[i], tmp, MPFR_RNDN);
                        } else {
                            mpfr_set(r, yout[i], MPFR_RNDN);
                        }
                        mpfr_mul(tmp, w, r, MPFR_RNDN);
                        mpfr_add(g0[i], g0[i], tmp, MPFR_RNDN);
                    }
                }
                for (int o = 0; o < n_ord; ++o) {
                    dd wt = job->wt_dd[o * qt + ti];
                    if (wt.hi == 0.0 && wt.lo == 0.0) continue;
                    mpfr_set_d(w, wt.hi, MPFR_RNDN);
                    mpfr_add_d(w, w, wt.lo, MPFR_RNDN);
                    mpfr_t *ao = acc + (size_t)o * out_dim;
                    for (int i = 0; i < out_dim; ++i) {
                        mpfr_mul(tmp, g0[i], w, MPFR_RNDN);
                        mpfr_add(ao[i], ao[i], tmp, MPFR_RNDN);
                    }
                }
            }
            for (int o = 0; o < n_ord; ++o) {
                double *dst = job->out + ((size_t)o * total_pairs + idx) * out_dim;
                mpfr_t *ao = acc + (size_t)o * out_dim;
                for (int i = 0; i < out_dim; ++i) dst[i] = mpfr_get_d(ao[i], MPFR_RNDN);
            }
        }
        for (int i = 0; i < d; ++i) mpfr_clear(x_pt[i]);
        for (int i = 0; i < out_dim; ++i) { mpfr_clear(yout[i]); mpfr_clear(g0[i]); }
        for (int i = 0; i < n_ord * out_dim; ++i) mpfr_clear(acc[i]);
        free(x_pt); free(yout); free(g0); free(acc);
        mpfr_clear(r); mpfr_clear(tmp); mpfr_clear(w);
        mpfr_clear(tm); mpfr_clear(rad); mpfr_clear(one);
    }
    return NULL;
}

static void *f64_spherical_taylor_batch_worker(void *arg) {
    SphericalTaylorJob *job = (SphericalTaylorJob *)arg;
    const TransformerModel *m = job->m;
    int d = m->d, out_dim = job->out_dim;
    int n_dir = job->n_dir, total = job->n_anc * n_dir;
    int qs = job->q_scale, qt = job->q_t, n_ord = job->num_orders;
    int sub_res = job->subtract_residual;
    int cnt = job->job_end - job->job_start;
    if (cnt <= 0) return NULL;
    int b_blk = (cnt < 256) ? cnt : 256;
    F64BatchScratch ws;
    f64_batch_scratch_init(&ws, m, b_blk);
    double *x_blk = (double *)malloc((size_t)b_blk * d * sizeof(double));
    double *y_blk = (double *)malloc((size_t)b_blk * out_dim * sizeof(double));
    double *g0_blk = (double *)malloc((size_t)b_blk * out_dim * sizeof(double));

    for (int p0 = job->job_start; p0 < job->job_end; p0 += b_blk) {
        int bc = (p0 + b_blk <= job->job_end) ? b_blk : (job->job_end - p0);
        size_t ne = (size_t)bc * out_dim;
        for (int ti = 0; ti < qt; ++ti) {
            int any_wt = 0;
            for (int o = 0; o < n_ord; ++o) {
                if (job->wt_dd[o * qt + ti].hi != 0.0) { any_wt = 1; break; }
            }
            if (!any_wt) continue;
            double t = job->t_nodes[ti];
            double rad = sqrt(1.0 - (t * t) / (double)d);
            for (int k = 0; k < bc; ++k) {
                int idx = p0 + k;
                int a = idx / n_dir;
                int dm = idx % n_dir;
                const double *xa = job->anchors + (size_t)a * d;
                const double *zm = job->dirs + (size_t)dm * d;
                double *xk = x_blk + (size_t)k * d;
                for (int i = 0; i < d; ++i) xk[i] = rad * xa[i] + t * zm[i];
            }
            memset(g0_blk, 0, ne * sizeof(double));
            for (int s = 0; s < qs; ++s) {
                double eta = job->etas[s];
                forward_f64_batch_ws(m, bc, 1, x_blk, eta, y_blk, 1, &ws);
                double ws_val = job->w_extrap[s].hi;
                for (size_t i = 0; i < ne; ++i) {
                    double r = sub_res ? (y_blk[i] - eta * x_blk[i]) : y_blk[i];
                    g0_blk[i] += ws_val * r;
                }
            }
            for (int o = 0; o < n_ord; ++o) {
                double wt = job->wt_dd[o * qt + ti].hi;
                if (wt == 0.0) continue;
                double *dst = job->out + ((size_t)o * total + p0) * out_dim;
                for (size_t i = 0; i < ne; ++i) dst[i] += wt * g0_blk[i];
            }
        }
    }
    free(x_blk); free(y_blk); free(g0_blk);
    f64_batch_scratch_free(&ws);
    return NULL;
}

void eval_spherical_taylor_batch(
    TransformerModel *m, int n_anc, int n_dir,
    const double *anchors, const double *dirs,
    int q_scale, const double *etas, int subtract_residual,
    int q_t, const double *t_nodes, int num_orders, const int *orders,
    double *out, int prec_mode, int num_threads
) {
    ensure_rope_cache(m, 1);
    int out_dim = (m->vocab_size > 0 && m->W_unemb) ? m->vocab_size : m->d;
    if (subtract_residual && out_dim != m->d) subtract_residual = 0;
    dd *w0 = (dd *)malloc(q_scale * sizeof(dd));
    dd *w1 = (dd *)malloc(q_scale * sizeof(dd));
    compute_extrap_weights_dd(q_scale, etas, w0, w1, NULL);
    const dd *w_use = subtract_residual ? w0 : w1;

    dd *wt_dd = (dd *)malloc((size_t)num_orders * q_t * sizeof(dd));
    compute_taylor_weights_dd(q_t, t_nodes, num_orders, orders, wt_dd);

    int total = n_anc * n_dir;
    if (prec_mode == 0 && (m->d >= 32 || (total >= 32 && m->d >= 20))) {
        memset(out, 0, (size_t)num_orders * total * out_dim * sizeof(double));
        int nth = (num_threads < 1) ? 1 : num_threads;
        int max_th = (total + 63) / 64;
        if (nth > max_th) nth = max_th;
        SphericalTaylorJob *jobs = (SphericalTaylorJob *)malloc((size_t)nth * sizeof(SphericalTaylorJob));
        for (int t = 0; t < nth; ++t) {
            int s = (total * t) / nth, e = (total * (t + 1)) / nth;
            jobs[t] = (SphericalTaylorJob){m, n_anc, n_dir, out_dim, q_scale, q_t, num_orders,
                                           prec_mode, subtract_residual, anchors, dirs, etas,
                                           w_use, t_nodes, wt_dd, out, s, e};
        }
        run_pthreads_safe(f64_spherical_taylor_batch_worker, jobs, sizeof(SphericalTaylorJob), nth);
        free(jobs);
        free(w0); free(w1); free(wt_dd);
        return;
    }
    if (num_threads < 1) num_threads = 1;
    if (num_threads > total) num_threads = total;
    SphericalTaylorJob *jobs = (SphericalTaylorJob *)malloc((size_t)num_threads * sizeof(SphericalTaylorJob));
    for (int t = 0; t < num_threads; ++t) {
        int s = (total * t) / num_threads;
        int e = (total * (t + 1)) / num_threads;
        jobs[t] = (SphericalTaylorJob){m, n_anc, n_dir, out_dim, q_scale, q_t, num_orders,
                                       prec_mode, subtract_residual, anchors, dirs, etas,
                                       w_use, t_nodes, wt_dd, out, s, e};
    }
    run_pthreads_safe(spherical_taylor_worker, jobs, sizeof(SphericalTaylorJob), num_threads);
    free(jobs);
    free(w0); free(w1); free(wt_dd);
}

/*
 * 4. Fused Attention Spherical Perturbation Jacobian in High Precision!
 */
typedef struct {
    const TransformerModel *m;
    int n, n_pos, n_dir, out_dim, q_scale, q_t, num_orders, prec_mode, subtract_residual;
    const double *y_base;    /* [d] */
    const int *pos_list;     /* [n_pos], 0-indexed token positions to perturb */
    const double *dirs;      /* [n_dir x d] */
    const double *etas;
    const dd *w_extrap;
    const double *t_nodes;   /* [q_t] */
    const dd *wt_dd;         /* [num_orders x q_t] */
    double *out;             /* [num_orders x n_pos x n_dir x n x out_dim] */
    int job_start, job_end;  /* over n_pos * n_dir */
} AttnPerturbJob;

static void *attn_perturb_worker(void *arg) {
    AttnPerturbJob *job = (AttnPerturbJob *)arg;
    const TransformerModel *m = job->m;
    int n = job->n, d = m->d, out_dim = job->out_dim;
    int qs = job->q_scale, qt = job->q_t, n_ord = job->num_orders;
    int sub_res = job->subtract_residual;
    int total = job->n_pos * job->n_dir;
    size_t seq_out = (size_t)n * out_dim;

    if (job->prec_mode == 0) {
        double *X_seq = (double *)malloc((size_t)n * d * sizeof(double));
        double *yout = (double *)malloc(seq_out * sizeof(double));
        double *g0 = (double *)malloc(seq_out * sizeof(double));
        double *acc = (double *)malloc((size_t)n_ord * seq_out * sizeof(double));

        for (int idx = job->job_start; idx < job->job_end; ++idx) {
            int pi = idx / job->n_dir;
            int di = idx % job->n_dir;
            int pos = job->pos_list[pi];
            const double *zv = job->dirs + (size_t)di * d;
            for (int u = 0; u < n; ++u) memcpy(X_seq + u * d, job->y_base, d * sizeof(double));
            memset(acc, 0, (size_t)n_ord * seq_out * sizeof(double));

            for (int ti = 0; ti < qt; ++ti) {
                double t = job->t_nodes[ti];
                double rad = sqrt(1.0 - (t * t) / (double)d);
                for (int i = 0; i < d; ++i)
                    X_seq[pos * d + i] = rad * job->y_base[i] + t * zv[i];
                memset(g0, 0, seq_out * sizeof(double));
                for (int s = 0; s < qs; ++s) {
                    double eta = job->etas[s];
                    forward_f64_single(m, n, X_seq, eta, yout);
                    double ws = job->w_extrap[s].hi;
                    for (size_t i = 0; i < seq_out; ++i) {
                        double r = sub_res ? (yout[i] - eta * X_seq[i]) : yout[i];
                        g0[i] += ws * r;
                    }
                }
                for (int o = 0; o < n_ord; ++o) {
                    double wt = job->wt_dd[o * qt + ti].hi;
                    if (wt == 0.0) continue;
                    double *ao = acc + (size_t)o * seq_out;
                    for (size_t i = 0; i < seq_out; ++i) ao[i] += wt * g0[i];
                }
            }
            for (int o = 0; o < n_ord; ++o) {
                double *dst = job->out + ((size_t)o * total + idx) * seq_out;
                memcpy(dst, acc + (size_t)o * seq_out, seq_out * sizeof(double));
            }
        }
        free(X_seq); free(yout); free(g0); free(acc);
    } else if (job->prec_mode == 1) {
        DDScratch sc;
        dd_scratch_init(&sc, m, n);
        dd *X_seq = (dd *)malloc((size_t)n * d * sizeof(dd));
        dd *yout = (dd *)malloc(seq_out * sizeof(dd));
        dd *g0 = (dd *)malloc(seq_out * sizeof(dd));
        dd *acc = (dd *)malloc((size_t)n_ord * seq_out * sizeof(dd));
        dd d_dd = dd_from_d((double)d);

        for (int idx = job->job_start; idx < job->job_end; ++idx) {
            int pi = idx / job->n_dir;
            int di = idx % job->n_dir;
            int pos = job->pos_list[pi];
            const double *zv = job->dirs + (size_t)di * d;
            for (int u = 0; u < n; ++u)
                for (int i = 0; i < d; ++i) X_seq[u * d + i] = dd_from_d(job->y_base[i]);
            for (size_t i = 0; i < (size_t)n_ord * seq_out; ++i) acc[i] = dd_from_d(0.0);

            for (int ti = 0; ti < qt; ++ti) {
                dd t = dd_from_d(job->t_nodes[ti]);
                dd rad = dd_sqrt(dd_sub(dd_from_d(1.0), dd_div(dd_mul(t, t), d_dd)));
                for (int i = 0; i < d; ++i)
                    X_seq[pos * d + i] = dd_add(dd_mul_d(rad, job->y_base[i]), dd_mul_d(t, zv[i]));
                for (size_t i = 0; i < seq_out; ++i) g0[i] = dd_from_d(0.0);
                for (int s = 0; s < qs; ++s) {
                    dd eta = dd_from_d(job->etas[s]);
                    forward_dd_single(m, n, X_seq, eta, yout, &sc);
                    for (size_t i = 0; i < seq_out; ++i) {
                        dd r = sub_res ? dd_sub(yout[i], dd_mul(eta, X_seq[i])) : yout[i];
                        g0[i] = dd_add(g0[i], dd_mul(job->w_extrap[s], r));
                    }
                }
                for (int o = 0; o < n_ord; ++o) {
                    dd wt = job->wt_dd[o * qt + ti];
                    if (wt.hi == 0.0 && wt.lo == 0.0) continue;
                    dd *ao = acc + (size_t)o * seq_out;
                    for (size_t i = 0; i < seq_out; ++i) ao[i] = dd_add(ao[i], dd_mul(g0[i], wt));
                }
            }
            for (int o = 0; o < n_ord; ++o) {
                double *dst = job->out + ((size_t)o * total + idx) * seq_out;
                dd *ao = acc + (size_t)o * seq_out;
                for (size_t i = 0; i < seq_out; ++i) dst[i] = ao[i].hi + ao[i].lo;
            }
        }
        free(X_seq); free(yout); free(g0); free(acc);
        dd_scratch_free(&sc);
    } else {
        /* Exact MPFR 113-bit */
        const mpfr_prec_t P = 113;
        size_t nX = (size_t)n * d;
        mpfr_t *X_seq = (mpfr_t *)malloc(nX * sizeof(mpfr_t));
        mpfr_t *yout = (mpfr_t *)malloc(seq_out * sizeof(mpfr_t));
        mpfr_t *g0 = (mpfr_t *)malloc(seq_out * sizeof(mpfr_t));
        mpfr_t *acc = (mpfr_t *)malloc((size_t)n_ord * seq_out * sizeof(mpfr_t));
        mpfr_t r, tmp, w, tm, rad, one;
        mpfr_init2(r, P); mpfr_init2(tmp, P); mpfr_init2(w, P);
        mpfr_init2(tm, P); mpfr_init2(rad, P); mpfr_init2(one, P);
        mpfr_set_ui(one, 1, MPFR_RNDN);
        for (size_t i = 0; i < nX; ++i) mpfr_init2(X_seq[i], P);
        for (size_t i = 0; i < seq_out; ++i) { mpfr_init2(yout[i], P); mpfr_init2(g0[i], P); }
        for (size_t i = 0; i < (size_t)n_ord * seq_out; ++i) mpfr_init2(acc[i], P);

        for (int idx = job->job_start; idx < job->job_end; ++idx) {
            int pi = idx / job->n_dir;
            int di = idx % job->n_dir;
            int pos = job->pos_list[pi];
            const double *zv = job->dirs + (size_t)di * d;
            for (int u = 0; u < n; ++u)
                for (int i = 0; i < d; ++i) mpfr_set_d(X_seq[u * d + i], job->y_base[i], MPFR_RNDN);
            for (size_t i = 0; i < (size_t)n_ord * seq_out; ++i) mpfr_set_zero(acc[i], 1);

            for (int ti = 0; ti < qt; ++ti) {
                mpfr_set_d(tm, job->t_nodes[ti], MPFR_RNDN);
                mpfr_mul(tmp, tm, tm, MPFR_RNDN);
                mpfr_div_si(tmp, tmp, d, MPFR_RNDN);
                mpfr_sub(rad, one, tmp, MPFR_RNDN);
                mpfr_sqrt(rad, rad, MPFR_RNDN);
                for (int i = 0; i < d; ++i) {
                    mpfr_mul_d(tmp, rad, job->y_base[i], MPFR_RNDN);
                    mpfr_mul_d(r, tm, zv[i], MPFR_RNDN);
                    mpfr_add(X_seq[pos * d + i], tmp, r, MPFR_RNDN);
                }
                for (size_t i = 0; i < seq_out; ++i) mpfr_set_zero(g0[i], 1);
                for (int s = 0; s < qs; ++s) {
                    double eta = job->etas[s];
                    forward_mpfr113_single_mpfr(m, n, X_seq, eta, yout);
                    mpfr_set_d(w, job->w_extrap[s].hi, MPFR_RNDN);
                    mpfr_add_d(w, w, job->w_extrap[s].lo, MPFR_RNDN);
                    for (size_t i = 0; i < seq_out; ++i) {
                        if (sub_res) {
                            mpfr_mul_d(tmp, X_seq[i], eta, MPFR_RNDN);
                            mpfr_sub(r, yout[i], tmp, MPFR_RNDN);
                        } else {
                            mpfr_set(r, yout[i], MPFR_RNDN);
                        }
                        mpfr_mul(tmp, w, r, MPFR_RNDN);
                        mpfr_add(g0[i], g0[i], tmp, MPFR_RNDN);
                    }
                }
                for (int o = 0; o < n_ord; ++o) {
                    dd wt = job->wt_dd[o * qt + ti];
                    if (wt.hi == 0.0 && wt.lo == 0.0) continue;
                    mpfr_set_d(w, wt.hi, MPFR_RNDN);
                    mpfr_add_d(w, w, wt.lo, MPFR_RNDN);
                    mpfr_t *ao = acc + (size_t)o * seq_out;
                    for (size_t i = 0; i < seq_out; ++i) {
                        mpfr_mul(tmp, g0[i], w, MPFR_RNDN);
                        mpfr_add(ao[i], ao[i], tmp, MPFR_RNDN);
                    }
                }
            }
            for (int o = 0; o < n_ord; ++o) {
                double *dst = job->out + ((size_t)o * total + idx) * seq_out;
                mpfr_t *ao = acc + (size_t)o * seq_out;
                for (size_t i = 0; i < seq_out; ++i) dst[i] = mpfr_get_d(ao[i], MPFR_RNDN);
            }
        }
        for (size_t i = 0; i < nX; ++i) mpfr_clear(X_seq[i]);
        for (size_t i = 0; i < seq_out; ++i) { mpfr_clear(yout[i]); mpfr_clear(g0[i]); }
        for (size_t i = 0; i < (size_t)n_ord * seq_out; ++i) mpfr_clear(acc[i]);
        free(X_seq); free(yout); free(g0); free(acc);
        mpfr_clear(r); mpfr_clear(tmp); mpfr_clear(w);
        mpfr_clear(tm); mpfr_clear(rad); mpfr_clear(one);
    }
    return NULL;
}

void eval_attn_perturb_batch(
    TransformerModel *m, int n, const double *y_base,
    int n_pos, const int *pos_list, int n_dir, const double *dirs,
    int q_scale, const double *etas, int subtract_residual,
    int q_t, const double *t_nodes, int num_orders, const int *orders,
    double *out, int prec_mode, int num_threads
) {
    ensure_rope_cache(m, n);
    int out_dim = (m->vocab_size > 0 && m->W_unemb) ? m->vocab_size : m->d;
    if (subtract_residual && out_dim != m->d) subtract_residual = 0;
    dd *w0 = (dd *)malloc(q_scale * sizeof(dd));
    dd *w1 = (dd *)malloc(q_scale * sizeof(dd));
    compute_extrap_weights_dd(q_scale, etas, w0, w1, NULL);
    const dd *w_use = subtract_residual ? w0 : w1;

    dd *wt_dd = (dd *)malloc((size_t)num_orders * q_t * sizeof(dd));
    compute_taylor_weights_dd(q_t, t_nodes, num_orders, orders, wt_dd);

    int total = n_pos * n_dir;
    if (prec_mode == 0 && (m->d >= 32 || (total >= 16 && m->d >= 20))) {
        int d = m->d;
        size_t seq_out = (size_t)n * out_dim;
        int b_blk = 1024 / (n > 0 ? n : 1);
        if (b_blk < 1) b_blk = 1;
        if (b_blk > total) b_blk = total;
        double *x_blk = (double *)malloc((size_t)b_blk * n * d * sizeof(double));
        double *y_blk = (double *)malloc((size_t)b_blk * seq_out * sizeof(double));
        double *g0_blk = (double *)malloc((size_t)b_blk * seq_out * sizeof(double));
        memset(out, 0, (size_t)num_orders * total * seq_out * sizeof(double));
        for (int p0 = 0; p0 < total; p0 += b_blk) {
            int bc = (p0 + b_blk <= total) ? b_blk : (total - p0);
            size_t ne = (size_t)bc * seq_out;
            for (int ti = 0; ti < q_t; ++ti) {
                int any_wt = 0;
                for (int o = 0; o < num_orders; ++o) {
                    if (wt_dd[o * q_t + ti].hi != 0.0) { any_wt = 1; break; }
                }
                if (!any_wt) continue;
                double t = t_nodes[ti];
                double rad = sqrt(1.0 - (t * t) / (double)d);
                for (int k = 0; k < bc; ++k) {
                    int idx = p0 + k;
                    int pi = idx / n_dir;
                    int di = idx % n_dir;
                    int pos = pos_list[pi];
                    const double *zv = dirs + (size_t)di * d;
                    double *xk = x_blk + (size_t)k * n * d;
                    for (int u = 0; u < n; ++u) memcpy(xk + (size_t)u * d, y_base, (size_t)d * sizeof(double));
                    for (int i = 0; i < d; ++i) xk[(size_t)pos * d + i] = rad * y_base[i] + t * zv[i];
                }
                memset(g0_blk, 0, ne * sizeof(double));
                for (int s = 0; s < q_scale; ++s) {
                    double eta = etas[s];
                    forward_f64_batch(m, bc, n, x_blk, eta, y_blk, num_threads);
                    double ws = w_use[s].hi;
                    for (size_t i = 0; i < ne; ++i) {
                        double r = subtract_residual ? (y_blk[i] - eta * x_blk[i]) : y_blk[i];
                        g0_blk[i] += ws * r;
                    }
                }
                for (int o = 0; o < num_orders; ++o) {
                    double wt = wt_dd[o * q_t + ti].hi;
                    if (wt == 0.0) continue;
                    double *dst = out + ((size_t)o * total + p0) * seq_out;
                    for (size_t i = 0; i < ne; ++i) dst[i] += wt * g0_blk[i];
                }
            }
        }
        free(x_blk); free(y_blk); free(g0_blk);
        free(w0); free(w1); free(wt_dd);
        return;
    }
    if (num_threads < 1) num_threads = 1;
    if (num_threads > total) num_threads = total;
    AttnPerturbJob *jobs = (AttnPerturbJob *)malloc((size_t)num_threads * sizeof(AttnPerturbJob));
    for (int t = 0; t < num_threads; ++t) {
        int s = (total * t) / num_threads;
        int e = (total * (t + 1)) / num_threads;
        jobs[t] = (AttnPerturbJob){m, n, n_pos, n_dir, out_dim, q_scale, q_t, num_orders,
                                   prec_mode, subtract_residual, y_base, pos_list, dirs,
                                   etas, w_use, t_nodes, wt_dd, out, s, e};
    }
    run_pthreads_safe(attn_perturb_worker, jobs, sizeof(AttnPerturbJob), num_threads);
    free(jobs);
    free(w0); free(w1); free(wt_dd);
}
