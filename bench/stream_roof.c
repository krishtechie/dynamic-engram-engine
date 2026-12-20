// stream_roof.c - realny sufit pasma DRAM (wzorzec triad/copy, jak STREAM).
// gcc -O2 -march=native -fopenmp bench/stream_roof.c -o /tmp/stream_roof
// /tmp/stream_roof 1 && /tmp/stream_roof 4
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    const int nth = (argc > 1) ? atoi(argv[1]) : 1;
    const size_t n = (size_t)128 * 1024 * 1024 / sizeof(double);  /* 128 MB / tablice, > L3 */
    double *a = malloc(n * sizeof(double));
    double *b = malloc(n * sizeof(double));
    double *c = malloc(n * sizeof(double));
    if (!a || !b || !c) { fprintf(stderr, "alloc failed\n"); return 1; }
    #pragma omp parallel for schedule(static) num_threads(nth)
    for (size_t i = 0; i < n; ++i) { a[i] = 0.0; b[i] = 1.0; c[i] = 2.0; }

    omp_set_num_threads(nth);
    double best_copy = 0, best_triad = 0;
    for (int r = 0; r < 5; ++r) {
        double t0 = now_s();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) a[i] = b[i];                /* 1R + 1W */
        double s = now_s() - t0;
        if (r >= 2 && 2.0 * n * sizeof(double) / 1e9 / s > best_copy)
            best_copy = 2.0 * n * sizeof(double) / 1e9 / s;

        t0 = now_s();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) a[i] = b[i] + 3.0 * c[i];   /* 2R + 1W */
        s = now_s() - t0;
        if (r >= 2 && 3.0 * n * sizeof(double) / 1e9 / s > best_triad)
            best_triad = 3.0 * n * sizeof(double) / 1e9 / s;
    }
    printf("watki=%d  copy %.2f GB/s   triad %.2f GB/s\n", nth, best_copy, best_triad);
    printf("  (uzyj wyzszego z dwoch jako sufitu dla --roof)\n");
    free(a); free(b); free(c);
    return 0;
}
