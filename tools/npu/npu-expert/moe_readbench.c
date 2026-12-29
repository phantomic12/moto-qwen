/* Routed MoE read-path benchmark for the phone UFS.
 *
 * Simulates one 1,024-token chunk: read 8,106 payloads of 3,203,840 bytes
 * (25.97 GB) across the 40 per-block dense files, block by block, using a
 * pool of Q reader threads.  Supports buffered reads, O_DIRECT, larger
 * contiguous chunks, and reports wall ms + GB/s for each pass.
 *
 * usage: moe_readbench <datadir> <Q> <chunk_bytes> <odirect 0|1> <passes>
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <time.h>
#include <errno.h>

#define PAYLOAD 3203840ULL
#define DENSE_HDR 4096ULL
#define NBLK 40
/* Exact payload count for the 1024-token chunk is 8,106 routed experts. */
static const int nexp_blk[NBLK] = {
    203,203,203,203,203,203,203,203,203,203,203,203,203,203,203,203,203,203,203,203,203,203,203,203,203,203,
    202,202,202,202,202,202,202,202,202,202,202,202,202,202
};

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

typedef struct {
    int fd;
    uint64_t chunk;
    uint64_t total;
    uint64_t next;
    int nthreads;
    pthread_mutex_t mu;
    uint64_t bytes;
    int errors;
} Bench;

typedef struct { Bench *b; int odirect; } Targ;

static void *worker(void *arg) {
    Targ *ta = (Targ *)arg;
    Bench *b = ta->b;
    void *buf = NULL;
    size_t alen = (size_t)((b->chunk + 4095ULL) & ~4095ULL);
    if (posix_memalign(&buf, 4096, alen) != 0) { fprintf(stderr, "memalign failed\n"); exit(1); }
    for (;;) {
        pthread_mutex_lock(&b->mu);
        uint64_t idx = b->next++;
        pthread_mutex_unlock(&b->mu);
        uint64_t off = DENSE_HDR + idx * b->chunk;
        if (idx * b->chunk >= b->total) break;
        uint64_t want = b->total - idx * b->chunk;
        if (want > b->chunk) want = b->chunk;
        uint64_t rdlen = want;
        if (ta->odirect) rdlen = (rdlen + 4095ULL) & ~4095ULL;
        ssize_t got = pread(b->fd, buf, (size_t)rdlen, (off_t)off);
        if (got <= 0 || (uint64_t)got < want) {
            pthread_mutex_lock(&b->mu);
            b->errors++;
            pthread_mutex_unlock(&b->mu);
        } else {
            pthread_mutex_lock(&b->mu);
            b->bytes += want;
            pthread_mutex_unlock(&b->mu);
        }
    }
    free(buf);
    return NULL;
}

static int run_block(const char *datadir, int blk, int Q, uint64_t chunk,
                     int odirect, uint64_t *bytes_out) {
    char path[640];
    snprintf(path, sizeof(path), "%s/l11_blk%d_dense.bin", datadir, blk);
    int flags = O_RDONLY;
    if (odirect) flags |= O_DIRECT;
    int fd = open(path, flags);
    if (fd < 0) { fprintf(stderr, "open %s: %s\n", path, strerror(errno)); return -1; }
    Bench b;
    memset(&b, 0, sizeof(b));
    b.fd = fd;
    b.chunk = chunk;
    b.total = (uint64_t)nexp_blk[blk] * PAYLOAD;
    b.nthreads = Q;
    pthread_mutex_init(&b.mu, NULL);
    pthread_t th[64];
    Targ ta = { &b, odirect };
    if (Q > 64) Q = 64;
    for (int i = 0; i < Q; ++i) pthread_create(&th[i], NULL, worker, &ta);
    for (int i = 0; i < Q; ++i) pthread_join(th[i], NULL);
    pthread_mutex_destroy(&b.mu);
    close(fd);
    *bytes_out += b.bytes;
    return b.errors ? -1 : 0;
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s <datadir> <Q> <chunk_bytes> <odirect 0|1> <passes>\n", argv[0]);
        return 2;
    }
    const char *datadir = argv[1];
    int Q = atoi(argv[2]);
    uint64_t chunk = strtoull(argv[3], NULL, 10);
    int odirect = atoi(argv[4]);
    int passes = atoi(argv[5]);
    if (Q < 1 || Q > 64 || chunk == 0) return 2;
    if (odirect && (chunk % 4096ULL)) {
        fprintf(stderr, "O_DIRECT chunk must be 4096-byte aligned\n");
        return 2;
    }
    printf("readbench datadir=%s Q=%d chunk=%llu odirect=%d passes=%d\n",
           datadir, Q, (unsigned long long)chunk, odirect, passes);
    fflush(stdout);
    for (int p = 0; p < passes; ++p) {
        /* Drop page cache for all dense files before each pass. */
        for (int blk = 0; blk < NBLK; ++blk) {
            char path[640];
            snprintf(path, sizeof(path), "%s/l11_blk%d_dense.bin", datadir, blk);
            int fd = open(path, O_RDONLY);
            if (fd >= 0) { posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); close(fd); }
        }
        double t0 = now_ms();
        uint64_t bytes = 0;
        int err = 0;
        for (int blk = 0; blk < NBLK; ++blk) {
            if (run_block(datadir, blk, Q, chunk, odirect, &bytes) != 0) err = 1;
        }
        double ms = now_ms() - t0;
        printf("pass %d bytes=%llu ms=%.1f GB_s=%.3f errors=%d\n", p, (unsigned long long)bytes, ms,
               (double)bytes / (ms * 1e6), err);
        fflush(stdout);
    }
    return 0;
}
