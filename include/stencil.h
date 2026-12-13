#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <chrono>
#include <algorithm>

// ---------------------------------------------------------------------------
// Instance format (little endian, 40-byte header):
//   char     magic[8]      = "HSTENCIL"
//   uint32_t version       = 1
//   uint32_t n             grid is n x n
//   uint32_t t             number of time steps
//   uint32_t bc            0=dirichlet, 1=neumann, 2=periodic
//   uint32_t power_type    0=uniform, 1=center, 2=multi, 3=gaussian
//   float    alpha         diffusion coefficient
//   uint32_t reserved[2]   must be zero
// followed by n*n float32 initial temperature and n*n float32 power.
// Program output is raw n*n float32 final temperature.
// ---------------------------------------------------------------------------

struct InstanceHeader {
    char     magic[8];
    uint32_t version;
    uint32_t n;
    uint32_t t;
    uint32_t bc;
    uint32_t power_type;
    float    alpha;
    uint32_t reserved[2];
};

struct Instance {
    InstanceHeader h;
    std::vector<float> init;
    std::vector<float> power;
    int n() const { return static_cast<int>(h.n); }
    int t() const { return static_cast<int>(h.t); }
    int bc() const { return static_cast<int>(h.bc); }
    int power_type() const { return static_cast<int>(h.power_type); }
    float alpha() const { return h.alpha; }
};

struct Grid {
    int n = 0;
    float* a = nullptr;
    float* b = nullptr;
    float* cur = nullptr;
    float* nxt = nullptr;
};

inline void release_grid(Grid& g) {
    std::free(g.a);
    std::free(g.b);
    g = Grid{};
}

inline bool read_instance(const char* path, Instance& inst) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) {
        std::fprintf(stderr, "cannot open input: %s\n", path);
        return false;
    }
    if (std::fread(&inst.h, sizeof(inst.h), 1, f) != 1) {
        std::fprintf(stderr, "short header: %s\n", path);
        std::fclose(f);
        return false;
    }
    static const char kMagic[8] = {'H','S','T','E','N','C','I','L'};
    if (std::memcmp(inst.h.magic, kMagic, 8) != 0 || inst.h.version != 1 ||
        inst.h.n < 8 || inst.h.n > 8192 || inst.h.t < 1 || inst.h.t > 100000 ||
        inst.h.bc > 2 || inst.h.power_type > 3 ||
        !(inst.h.alpha > 0.0f && inst.h.alpha <= 0.25f)) {
        std::fprintf(stderr, "invalid instance header: %s\n", path);
        std::fclose(f);
        return false;
    }
    const size_t cells = static_cast<size_t>(inst.h.n) * inst.h.n;
    inst.init.resize(cells);
    inst.power.resize(cells);
    if (std::fread(inst.init.data(), sizeof(float), cells, f) != cells ||
        std::fread(inst.power.data(), sizeof(float), cells, f) != cells) {
        std::fprintf(stderr, "short payload: %s\n", path);
        std::fclose(f);
        return false;
    }
    // Reject trailing garbage unless it is empty.
    int c = std::fgetc(f);
    std::fclose(f);
    if (c != EOF) {
        std::fprintf(stderr, "trailing bytes in input: %s\n", path);
        return false;
    }
    return true;
}

inline bool write_output(const char* path, const float* data, int n) {
    std::FILE* f = std::fopen(path, "wb");
    if (!f) {
        std::fprintf(stderr, "cannot open output: %s\n", path);
        return false;
    }
    const size_t cells = static_cast<size_t>(n) * n;
    bool ok = std::fwrite(data, sizeof(float), cells, f) == cells;
    if (std::fclose(f) != 0) ok = false;
    return ok;
}

// stage 1: layout conversion / allocation (w2_layout.cpp)
void layout_convert(const Instance& inst, Grid& grid);

// stage 2: stencil kernel (w3_stencil.cpp); variant-specific
void stencil_step(const float* cur, float* nxt, const float* power,
                  int n, float alpha);

// stage 3: boundary + power handling (w4_boundary.cpp)
void apply_boundary(float* nxt, const float* cur, int n, int bc);
void apply_periodic_edges(float* nxt, const float* cur, const float* power,
                          int n, float alpha);

// stage 4: time stepping / buffer management (w5_temporal.cpp)
void run_temporal(Grid& grid, const Instance& inst);
