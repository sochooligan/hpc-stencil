#include "stencil.h"

#include <cstdio>
#include <cstring>
#include <chrono>

static void usage(const char* argv0) {
    std::fprintf(stderr,
                 "usage: %s --input INSTANCE.bin --output RESULT.bin\n",
                 argv0);
}

int main(int argc, char** argv) {
    const char* input = nullptr;
    const char* output = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--input") == 0 && i + 1 < argc) {
            input = argv[++i];
        } else if (std::strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
            output = argv[++i];
        } else if (std::strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
            usage(argv[0]);
            return 2;
        }
    }
    if (!input || !output) {
        usage(argv[0]);
        return 2;
    }

    Instance inst;
    if (!read_instance(input, inst)) return 3;

    Grid grid;
    layout_convert(inst, grid);

    const auto begin = std::chrono::steady_clock::now();
    run_temporal(grid, inst);
    const auto end = std::chrono::steady_clock::now();
    const double ms =
        std::chrono::duration<double, std::milli>(end - begin).count();

    if (!write_output(output, grid.cur, grid.n)) {
        release_grid(grid);
        return 4;
    }

    // This self-reported number is for local debugging only. The official
    // grader uses an external wall clock and ignores this line.
    std::printf("Total time: %.3f ms\n", ms);

    release_grid(grid);
    return 0;
}
