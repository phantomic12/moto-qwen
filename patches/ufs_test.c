#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <errno.h>
#include <stdint.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

static uint64_t rng_state = 0x123456789abcdefULL;
static uint64_t xrand(void) {
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    rng_state = x;
    return x;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <file> <sequential|random> <bs_bytes> <count> [direct=1]\n", argv[0]);
        return 2;
    }
    const char *path = argv[1];
    int random = strcmp(argv[2], "random") == 0;
    size_t bs = (size_t) strtoull(argv[3], NULL, 10);
    long count = atol(argv[4]);
    int direct = argc > 5 ? atoi(argv[5]) : 1;

    int flags = O_RDONLY;
#ifdef O_DIRECT
    if (direct) flags |= O_DIRECT;
#endif
    int fd = open(path, flags);
    if (fd < 0) { perror("open"); return 1; }
    off_t fsize = lseek(fd, 0, SEEK_END);
    if (fsize <= 0) { perror("lseek"); return 1; }

    size_t alloc = bs;
    void *buf = NULL;
    if (posix_memalign(&buf, 4096, alloc) != 0) { perror("memalign"); return 1; }
    memset(buf, 0, alloc);

    // warm the first block (skip page-cache effect for direct)
    off_t off = 0;
    uint64_t max_blk = (uint64_t) (fsize / bs);
    if (!random) count = (long) ((uint64_t) count < max_blk ? (uint64_t) count : max_blk);

    double t0 = now_s();
    long ok = 0;
    for (long i = 0; i < count; ++i) {
        if (random) {
            off = (off_t) ((xrand() % max_blk) * bs);
        } else {
            off = (off_t) ((uint64_t) i * bs);
        }
        ssize_t r = pread(fd, buf, bs, off);
        if (r != (ssize_t) bs) {
            fprintf(stderr, "pread %ld off %lld -> %zd errno %d\n", i, (long long) off, r, errno);
            break;
        }
        ok++;
    }
    double t1 = now_s();
    double dt = t1 - t0;
    double bytes = (double) ok * (double) bs;
    printf("mode=%s bs=%zu count=%ld direct=%d bytes=%.0f time=%.3fs throughput=%.1f MB/s iops=%.0f\n",
           random ? "random" : "sequential", bs, ok, direct, bytes, dt,
           bytes / dt / 1e6, ok / dt);
    close(fd);
    free(buf);
    return 0;
}
