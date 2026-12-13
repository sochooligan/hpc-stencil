#include "stencil.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

// Stage 1: allocate 32-byte aligned buffers and copy the instance into the
// internal row-major layout. The optimized variants intentionally keep the
// same logical layout; their gains come from the kernel, not from changing
// the input semantics.
void layout_convert(const Instance& inst, Grid& grid) {
    const int n = inst.n();
    const size_t bytes = static_cast<size_t>(n) * n * sizeof(float);

    void* pa = nullptr;
    void* pb = nullptr;
    if (posix_memalign(&pa, 32, bytes) != 0 ||
        posix_memalign(&pb, 32, bytes) != 0) {
        std::fprintf(stderr, "allocation failed for n=%d\n", n);
        std::exit(5);
    }

    grid.n = n;
    grid.a = static_cast<float*>(pa);
    grid.b = static_cast<float*>(pb);
    std::memcpy(grid.a, inst.init.data(), bytes);
    std::memcpy(grid.b, inst.init.data(), bytes);
    grid.cur = grid.a;
    grid.nxt = grid.b;
}
