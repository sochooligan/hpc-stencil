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

// Upper kernel: 8-wide AVX2/FMA. It keeps the reference kernel's simple
// one-row access pattern but uses FMA and a function-level O3 schedule, which
// makes it a strict superset of the reference implementation.
__attribute__((target("avx2,fma"), optimize("O3")))
void stencil_step(const float* cur, float* nxt, const float* power,
                  int n, float alpha) {
    const __m256 va = _mm256_set1_ps(alpha);
    const __m256 v4 = _mm256_set1_ps(4.0f);
    for (int i = 1; i < n - 1; ++i) {
        int j = 1;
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

