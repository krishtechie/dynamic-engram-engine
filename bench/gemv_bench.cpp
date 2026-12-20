// gemv_bench.cpp - ile wyciaga SAM kernel A2-8L, bez warstw, bez barier, bez attention?
//
// W dekoderze `dense` robi 14,5 GB/s, `hc` 15,1, `moe` 11,4 - a sonda gather_roof
// pokazala, ze ta maszyna czyta 21,6 GB/s (i 20 GB/s JEDNYM rdzeniem). Ten program
// puszcza sam gemv_a2_8l_tile256_raw na jednej duzej macierzy (> L3), bez zadnego
// narzutu z qwen4_moe_runtime.hpp:
//
//   kernel ~21 GB/s  -> kernel jest OK, trace czas w orkiestracji (bariery, krotkie macierze)
//   kernel ~14 GB/s  -> to jest limit samej petli wewnetrznej i tam trzeba ciac
//
// Kompilacja: g++ -O2 -march=native -fopenmp -I src bench/gemv_bench.cpp -o gemv_bench
// Uzycie:     ./gemv_bench [MB macierzy] [watki]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <ctime>
#include <cmath>
#include <vector>
#include "../src/kernel_a2_4l_tile256.hpp"
using namespace n100;

static double now_s() {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    const std::size_t mb  = (argc > 1) ? std::atoi(argv[1]) : 64;
    const int         nth = (argc > 2) ? std::atoi(argv[2]) : 4;
    const int K = 4096;
    const std::size_t tile = A28LTile256Matrix::TILE_BYTES;
    const std::size_t rb_bytes = (std::size_t)(K / 256) * tile;      // bajty na 16 wierszy
    std::size_t n_rb = (mb * 1024ULL * 1024ULL) / rb_bytes;
    n_rb = (n_rb + 63) & ~(std::size_t)63;                            // wielokrotnosc 64
    const std::size_t bytes = n_rb * rb_bytes;
    const int M = (int)n_rb * 16;

    AlignedBuffer<std::uint8_t> W(bytes, true);   // 32B-aligned: kernel robi load_si256
    // pseudolosowe wagi, ale skalery f16 = 1.0 (0x3C00), zeby nie robic NaN/inf w ALU
    std::uint32_t s = 12345;
    for (std::size_t i = 0; i < bytes; ++i) { s = s * 1664525u + 1013904223u; W.data()[i] = (std::uint8_t)(s >> 24); }
    for (std::size_t t = 0; t < bytes / tile; ++t) {
        std::uint8_t *t0 = W.data() + t * tile;
        for (int r = 0; r < 16; ++r) { t0[2 * r] = 0x00; t0[2 * r + 1] = 0x3C; }
    }

    A24LTile256Activation act;
    std::vector<float> x(K);
    for (int k = 0; k < K; ++k) x[k] = std::sin((float)k * 0.01f);
    prepare_a2_4l_tile256_act(x.data(), K, true, 7, act);

    std::vector<float> y(M);
    double best = 1e30;
    for (int it = 0; it < 6; ++it) {
        const double t0 = now_s();
        gemv_a2_8l_tile256_raw(W.data(), M, K, act, y.data(), nth);
        const double dt = now_s() - t0;
        if (dt < best) best = dt;
    }
    volatile float sink = y[0]; (void)sink;

    std::printf("macierz %zu MiB (M=%d, K=%d), watki=%d : %.2f ms, %.2f GB/s\n",
                bytes >> 20, M, K, nth, best * 1e3, (double)bytes / best / 1e9);
    return 0;
}
