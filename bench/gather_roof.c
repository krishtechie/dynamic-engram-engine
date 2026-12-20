// gather_roof.c - czy etap `moe` (11,4 GB/s) jest na granicy WZORCA, czy na granicy KERNELA?
//
// `moe` czyta 320 przypadkowych rekordow po 1 204 224 B (8 ekspertow x 40 warstw) z puli
// ~5,5 GiB i osiaga 11,4 GB/s, podczas gdy strumieniowe `hc` robi 15,1 GB/s na tym samym
// sprzecie. Ten program odtwarza sam wzorzec bez modelu i bez routera:
//
//   A) mmap ANONIMOWY      -> strony 2 MiB (THP), malo brakow TLB
//   B) mmap PLIKU cache    -> strony 4 KiB (tak jak w dekoderze), duzo brakow TLB
//   C) odczyt SEKWENCYJNY  -> odniesienie "ile ta maszyna wyciaga z tej pamieci"
//
// Jesli A i B daja ~11,4 GB/s, to `moe` jest na granicy wzorca i kernel nic nie pomoze
// (trzeba ciac BAJTY, np. A2-4L). Jesli A jest znacznie szybsze od B, to sprawa stron/TLB.
//
// Kompilacja: gcc -O2 -march=native -fopenmp gather_roof.c -o gather_roof
// Uzycie:     ./gather_roof <sciezka do .n100cache | anon> [MB] [watki]
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <omp.h>

#define REC (1204224ULL)          /* rozmiar rekordu gorącego eksperta (A2-8L) */
#define NTRIALS 8

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* sumuje kazde 64. bajt rekordu - dotyka wszystkich stron, nie pozwala zoptymalizowac odczytu */
static inline uint64_t scan(const uint8_t *p, size_t bytes) {
    uint64_t s = 0;
    for (size_t i = 0; i < bytes; i += 64) s += p[i];
    return s;
}

int main(int argc, char **argv) {
    const char *path = (argc > 1) ? argv[1] : "anon";
    const size_t mb   = (argc > 2) ? (size_t)atoi(argv[2]) : 4096;
    const int    nth  = (argc > 3) ? atoi(argv[3]) : 4;
    size_t buf  = mb * 1024ULL * 1024ULL;
    size_t nrec = buf / REC;
    size_t per_token = 320;                      /* 8 ekspertow x 40 warstw */
    size_t touched;

    if (nrec < per_token * 2) per_token = nrec / 2;   /* maly bufor testowy */
    if (per_token < 8) { fprintf(stderr, "bufor za maly\n"); return 1; }
    touched = per_token * REC;

    uint8_t *base = NULL;
    if (strcmp(path, "anon") == 0) {
        base = mmap(NULL, buf, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED) { perror("mmap anon"); return 1; }
        memset(base, 1, buf);                    /* zamieszkaj strony, potem THP je zwinie */
    } else {
        int fd = open(path, O_RDONLY);
        if (fd < 0) { perror("open"); return 1; }
        struct stat st;
        memset(&st, 0, sizeof(st));
        fstat(fd, &st);
        size_t sz = (size_t)st.st_size < buf ? (size_t)st.st_size : buf;
        base = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) { perror("mmap file"); return 1; }
        buf = sz; nrec = sz / REC;
    }
    fprintf(stderr, "bufor %zu MiB, %zu rekordow, %zu rekordow na 'token', watki=%d\n",
            buf >> 20, nrec, per_token, nth);

    /* rozgrzewka: sciagnij to z dysku do page cache i ustaw THP */
    volatile uint64_t sink = scan(base, buf);
    (void)sink;

    size_t *pick = malloc(per_token * sizeof(size_t));
    if (!pick) return 1;
    double best_g = 1e30, best_s = 1e30;

    for (int t = 0; t < NTRIALS; ++t) {
        /* losowy wybor rekordow - inny w kazdej probie, jak router */
        for (size_t i = 0; i < per_token; ++i) pick[i] = (size_t)rand() % nrec;

        /* A) wzorzec "gather" */
        double t0 = now_s();
        uint64_t acc = 0;
        #pragma omp parallel for num_threads(nth) schedule(static) reduction(+:acc)
        for (long i = 0; i < (long)per_token; ++i) acc += scan(base + pick[i] * REC, REC);
        double dt_g = now_s() - t0;
        if (dt_g < best_g) best_g = dt_g;

        /* B) ten sam wolumen, ale sekwencyjnie od poczatku bufora */
        t0 = now_s();
        uint64_t acc2 = 0;
        #pragma omp parallel for num_threads(nth) schedule(static) reduction(+:acc2)
        for (long i = 0; i < (long)per_token; ++i)
            acc2 += scan(base + (size_t)i * REC, REC);
        double dt_s = now_s() - t0;
        if (dt_s < best_s) best_s = dt_s;

        if (acc == 0xdeadbeefULL || acc2 == 0xdeadbeefULL) puts("");  /* keep alive */
    }

    double gbs_g = (double)touched / best_g / 1e9;
    double gbs_s = (double)touched / best_s / 1e9;
    printf("%-28s gather %.2f GB/s   sekwencyjnie %.2f GB/s   gather/sekw = %.3f\n",
           strcmp(path, "anon") == 0 ? "anonimowy (THP 2M)" : "plik (strony 4K)", gbs_g, gbs_s, gbs_g / gbs_s);
    return 0;
}
