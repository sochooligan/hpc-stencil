#include "stencil.h"

#include <algorithm>

void run_temporal(Grid& grid, const Instance& inst) {
    const int n = grid.n;
    const int T = inst.t();
    const int bc = inst.bc();
    const float alpha = inst.alpha();

    for (int step = 0; step < T; ++step) {
        stencil_step(grid.cur, grid.nxt, inst.power.data(), n, alpha);
        if (bc == 2) {
            apply_periodic_edges(grid.nxt, grid.cur, inst.power.data(), n,
                                 alpha);
        } else {
            apply_boundary(grid.nxt, grid.cur, n, bc);
        }
        std::swap(grid.cur, grid.nxt);
    }

#ifdef BUG_BUFFER
    // Deliberately wrong: report the previous buffer (one step behind)
    // instead of the final result.
    grid.cur = grid.nxt;
#endif
}
