#include "stencil.h"

static inline int wrap(int x, int n) {
    int r = x % n;
    return r < 0 ? r + n : r;
}

static inline void periodic_one(const float* cur, float* nxt,
                                const float* power, int n, float alpha,
                                int i, int j) {
    const int iu = wrap(i - 1, n);
    const int id = wrap(i + 1, n);
    const int jl = wrap(j - 1, n);
    const int jr = wrap(j + 1, n);
    const float c = cur[i * n + j];
    const float lap = cur[iu * n + j] + cur[id * n + j] +
                      cur[i * n + jl] + cur[i * n + jr] - 4.0f * c;
    nxt[i * n + j] = c + alpha * lap + power[i * n + j];
}

// Dirichlet: edges keep their current (initial) value.
// Neumann: edges copy the adjacent updated interior value.
void apply_boundary(float* nxt, const float* cur, int n, int bc) {
    if (bc == 0) {
        for (int j = 0; j < n; ++j) {
            nxt[j] = cur[j];
            nxt[(n - 1) * n + j] = cur[(n - 1) * n + j];
        }
        for (int i = 1; i < n - 1; ++i) {
            nxt[i * n] = cur[i * n];
            nxt[i * n + n - 1] = cur[i * n + n - 1];
        }
        return;
    }
    if (bc == 1) {
        for (int j = 1; j < n - 1; ++j) {
            nxt[j] = nxt[n + j];
            nxt[(n - 1) * n + j] = nxt[(n - 2) * n + j];
        }
        for (int i = 1; i < n - 1; ++i) {
            nxt[i * n] = nxt[i * n + 1];
            nxt[i * n + n - 1] = nxt[i * n + n - 2];
        }
        nxt[0] = nxt[n + 1];
        nxt[n - 1] = nxt[n + n - 2];
        nxt[(n - 1) * n] = nxt[(n - 2) * n + 1];
        nxt[(n - 1) * n + n - 1] = nxt[(n - 2) * n + n - 2];
        return;
    }
    // bc == 2: handled by apply_periodic_edges after the interior kernel.
}

void apply_periodic_edges(float* nxt, const float* cur, const float* power,
                          int n, float alpha) {
    for (int j = 0; j < n; ++j) {
        periodic_one(cur, nxt, power, n, alpha, 0, j);
        periodic_one(cur, nxt, power, n, alpha, n - 1, j);
    }
    for (int i = 1; i < n - 1; ++i) {
        periodic_one(cur, nxt, power, n, alpha, i, 0);
        periodic_one(cur, nxt, power, n, alpha, i, n - 1);
    }
}
