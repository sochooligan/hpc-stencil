#include "stencil.h"

#if defined(VARIANT_REFERENCE) || defined(VARIANT_UPPER)
#include <immintrin.h>
#endif

static inline void stencil_one(const float* cur, float* nxt, const float* power,
                        int n, float alpha, int i, int j) {
    const float c = cur[i * n + j];
    const float lap = cur[(i - 1) * n + j] + cur[(i + 1) * n + j] +
                      cur[i * n + j - 1] + cur[i * n + j + 1] - 4.0f * c;
    nxt[i * n + j] = c + alpha * lap + power[i * n + j];
}

#if defined(VARIANT_BASELINE)

// Naive scalar interior kernel: no tiling, no explicit SIMD, no alignment
// specialization, no temporal fusion, no manual unrolling.
void stencil_step(const float* cur, float* nxt, const float* power,
                  int n, float alpha) {
    for (int i = 1; i < n - 1; ++i) {
        for (int j = 1; j < n - 1; ++j) {
            stencil_one(cur, nxt, power, n, alpha, i, j);
        }
    }
}

#elif defined(VARIANT_REFERENCE)

// Reference kernel: 8-wide AVX2 on the interior. Unaligned loads are used so
// that the same code is correct for any n and any row start.
__attribute__((target("avx2"), optimize("O3")))
void stencil_step(const float* cur, float* nxt, const float* power,
                  int n, float alpha) {
    const __m256 va = _mm256_set1_ps(alpha);
    const __m256 v4 = _mm256_set1_ps(4.0f);
    for (int i = 1; i < n - 1; ++i) {
        int j = 1;
        for (; j + 8 <= n - 1; j += 8) {
            const __m256 c  = _mm256_loadu_ps(cur + i * n + j);
            const __m256 l  = _mm256_loadu_ps(cur + i * n + j - 1);
            const __m256 r  = _mm256_loadu_ps(cur + i * n + j + 1);
            const __m256 u  = _mm256_loadu_ps(cur + (i - 1) * n + j);
            const __m256 d  = _mm256_loadu_ps(cur + (i + 1) * n + j);
            const __m256 p  = _mm256_loadu_ps(power + i * n + j);
            const __m256 s  = _mm256_add_ps(_mm256_add_ps(u, d),
                                            _mm256_add_ps(l, r));
            const __m256 lap = _mm256_sub_ps(s, _mm256_mul_ps(v4, c));
            const __m256 val = _mm256_add_ps(
                _mm256_add_ps(c, _mm256_mul_ps(va, lap)), p);
            _mm256_storeu_ps(nxt + i * n + j, val);
        }
#ifndef BUG_TAIL
        for (; j < n - 1; ++j) {
            stencil_one(cur, nxt, power, n, alpha, i, j);
        }
#endif
    }
#ifdef BUG_OVERLAP
    // Deliberately wrong: a second, overlapping pass reads some neighbours
    // from the already-updated output buffer.
    for (int i = 2; i < n - 2; i += 8) {
        for (int j = 1; j < n - 1; ++j) {
            const float c = cur[i * n + j];
            nxt[i * n + j] = c + alpha * (nxt[(i - 1) * n + j] +
                                          cur[(i + 1) * n + j] +
                                          nxt[i * n + j - 1] +
                                          cur[i * n + j + 1] - 4.0f * c) +
                             power[i * n + j];
        }
    }
#endif
}

#elif defined(VARIANT_UPPER)

// Upper kernel: one-row AVX2 with a 16-wide (two-vector) unroll. The two
// independent 8-lane chains expose more instruction-level parallelism than the
// one-vector reference kernel while keeping the register working set small.
__attribute__((target("avx2,fma"), optimize("O3")))
void stencil_step(const float* cur, float* nxt, const float* power,
                  int n, float alpha) {
    const __m256 va = _mm256_set1_ps(alpha);
    const __m256 v4 = _mm256_set1_ps(4.0f);

    for (int i = 1; i < n - 1; ++i) {
        int j = 1;
        for (; j + 16 <= n - 1; j += 16) {
            const __m256 c0 = _mm256_loadu_ps(cur + i * n + j);
            const __m256 c1 = _mm256_loadu_ps(cur + i * n + j + 8);
            const __m256 l0 = _mm256_loadu_ps(cur + i * n + j - 1);
            const __m256 l1 = _mm256_loadu_ps(cur + i * n + j + 7);
            const __m256 r0 = _mm256_loadu_ps(cur + i * n + j + 1);
            const __m256 r1 = _mm256_loadu_ps(cur + i * n + j + 9);
            const __m256 u0 = _mm256_loadu_ps(cur + (i - 1) * n + j);
            const __m256 u1 = _mm256_loadu_ps(cur + (i - 1) * n + j + 8);
            const __m256 d0 = _mm256_loadu_ps(cur + (i + 1) * n + j);
            const __m256 d1 = _mm256_loadu_ps(cur + (i + 1) * n + j + 8);
            const __m256 p0 = _mm256_loadu_ps(power + i * n + j);
            const __m256 p1 = _mm256_loadu_ps(power + i * n + j + 8);

            const __m256 s0 = _mm256_add_ps(_mm256_add_ps(u0, d0),
                                            _mm256_add_ps(l0, r0));
            const __m256 s1 = _mm256_add_ps(_mm256_add_ps(u1, d1),
                                            _mm256_add_ps(l1, r1));
            const __m256 lap0 = _mm256_sub_ps(s0, _mm256_mul_ps(v4, c0));
            const __m256 lap1 = _mm256_sub_ps(s1, _mm256_mul_ps(v4, c1));
            const __m256 o0 = _mm256_add_ps(_mm256_fmadd_ps(va, lap0, c0), p0);
            const __m256 o1 = _mm256_add_ps(_mm256_fmadd_ps(va, lap1, c1), p1);

            _mm256_storeu_ps(nxt + i * n + j, o0);
            _mm256_storeu_ps(nxt + i * n + j + 8, o1);
        }
        for (; j + 8 <= n - 1; j += 8) {
            const __m256 c = _mm256_loadu_ps(cur + i * n + j);
            const __m256 l = _mm256_loadu_ps(cur + i * n + j - 1);
            const __m256 r = _mm256_loadu_ps(cur + i * n + j + 1);
            const __m256 u = _mm256_loadu_ps(cur + (i - 1) * n + j);
            const __m256 d = _mm256_loadu_ps(cur + (i + 1) * n + j);
            const __m256 p = _mm256_loadu_ps(power + i * n + j);
            const __m256 s = _mm256_add_ps(_mm256_add_ps(u, d),
                                           _mm256_add_ps(l, r));
            const __m256 lap = _mm256_sub_ps(s, _mm256_mul_ps(v4, c));
            const __m256 o = _mm256_add_ps(_mm256_fmadd_ps(va, lap, c), p);
            _mm256_storeu_ps(nxt + i * n + j, o);
        }
#ifndef BUG_TAIL
        for (; j < n - 1; ++j) {
            stencil_one(cur, nxt, power, n, alpha, i, j);
        }
#endif
    }

#ifdef BUG_OVERLAP
    for (int r = 2; r < n - 2; r += 8) {
        for (int j = 1; j < n - 1; ++j) {
            const float c = cur[r * n + j];
            nxt[r * n + j] = c + alpha * (nxt[(r - 1) * n + j] +
                                          cur[(r + 1) * n + j] +
                                          nxt[r * n + j - 1] +
                                          cur[r * n + j + 1] - 4.0f * c) +
                             power[r * n + j];
        }
    }
#endif
}

#else
#error "define one of VARIANT_BASELINE, VARIANT_REFERENCE, VARIANT_UPPER"
#endif

