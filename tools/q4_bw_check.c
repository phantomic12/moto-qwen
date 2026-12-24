#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <pthread.h>
#include <time.h>
static uint64_t now_ns(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (uint64_t)ts.tv_sec * 1000000000ULL + ts.tv_nsec; }
typedef struct { const uint8_t *src; uint8_t *dst; size_t n; } Job;
static void *run(void *arg) {
    Job *j = (Job *)arg;
    memcpy(j->dst, j->src, j->n);
    return NULL;
}
int main(int argc, char **argv) {
    int nt = argc > 1 ? atoi(argv[1]) : 8;
    size_t total = (size_t)1536 * 1024 * 1024;
    uint8_t *src = malloc(total);
    uint8_t *dst = malloc(total);
    if (!src || !dst) return 1;
    memset(src, 1, total);
    pthread_t th[32];
    Job jobs[32];
    uint64_t t0 = now_ns();
    for (int i = 0; i < nt; ++i) {
        size_t a = total * (size_t)i / (size_t)nt;
        size_t b = total * (size_t)(i + 1) / (size_t)nt;
        jobs[i] = (Job){src + a, dst + a, b - a};
        if (i) pthread_create(&th[i], NULL, run, &jobs[i]);
        else run(&jobs[0]);
    }
    for (int i = 1; i < nt; ++i) pthread_join(th[i], NULL);
    uint64_t t1 = now_ns();
    double sec = (double)(t1 - t0) / 1e9;
    printf("memcpy threads=%d bytes=%llu sec=%.3f gb_per_s=%.2f\n", nt, (unsigned long long)total, sec, (double)total / 1e9 / sec);
    return 0;
}
