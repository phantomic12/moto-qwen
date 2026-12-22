/*
 * ufs_rand.c - queue-depth random-read benchmark for the Rtwo-Node project.
 *
 * The design rests on one unmeasured number: how fast this phone delivers
 * ~1.6 MB *scattered* reads (one routed expert). Sequential dd says nothing
 * about it and fio is not in Android's toybox, so measure it directly: qd
 * threads issuing O_DIRECT pread() at random block offsets, every op timed,
 * percentiles reported.
 *
 * O_DIRECT keeps the page cache out of the result, so the target file does not
 * have to be larger than RAM for the number to be about flash. If the platform
 * or filesystem refuses it, the run continues buffered and reports direct=0:
 * a buffered figure is a memory measurement and must never be compared with a
 * number derived from flash.
 *
 * The file is opened O_RDONLY and never written; the only writes in the whole
 * bench kit are the optional scratch file ufs_rand.sh can create.
 *
 * Build with bench/build_ufs_rand.sh. Usage:
 *   ufs_rand <file> [--bs BYTES] [--qd N] [--seconds S] [--no-direct]
 *
 * Output: one RESULT line (machine readable) and one human line per run.
 */

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/stat.h>

#ifdef O_DIRECT
#define HAVE_O_DIRECT 1
#else
#define HAVE_O_DIRECT 0
#endif

#define ALIGN 4096

struct worker {
    uint64_t seed;
    uint64_t bytes;
    uint64_t ops;
    uint64_t errors;
    uint64_t short_reads;
    uint64_t *lat;      /* nanoseconds per completed op */
    size_t n;
    size_t cap;
};

static int      g_fd = -1;
static size_t   g_bs = 1638400;
static uint64_t g_blocks;
static uint64_t g_deadline_ns;
static int      g_direct;
static int      g_sparse;
static atomic_int g_go;
static atomic_int g_stop;

static uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static int lat_push(struct worker *w, uint64_t v)
{
    if (w->n == w->cap) {
        size_t cap = w->cap ? w->cap * 2 : 65536;
        uint64_t *p = realloc(w->lat, cap * sizeof(*p));
        if (!p)
            return -1;
        w->lat = p;
        w->cap = cap;
    }
    w->lat[w->n++] = v;
    return 0;
}

static void *worker_main(void *arg)
{
    struct worker *w = arg;
    char *buf = NULL;
    uint64_t s = w->seed | 1;
    uint64_t start;

    if (posix_memalign((void **)&buf, ALIGN, g_bs) != 0) {
        fprintf(stderr, "ufs_rand: posix_memalign failed\n");
        atomic_store(&g_stop, 1);
        return NULL;
    }

    /* Hold every thread until they all exist, so a short run is not dominated
     * by the first thread being alone on the device. An atomic gate rather than
     * a barrier: if pthread_create fails mid-way the release still happens. */
    while (!atomic_load(&g_go))
        sched_yield();
    start = now_ns();

    while (!atomic_load(&g_stop)) {
        off_t idx;
        ssize_t r;
        uint64_t t0, t1;

        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        idx = (off_t)(s % g_blocks);

        t0 = now_ns();
        r = pread(g_fd, buf, g_bs, idx * (off_t)g_bs);
        t1 = now_ns();

        if (r != (ssize_t)g_bs) {
            if (r < 0)
                w->errors++;
            else
                w->short_reads++;
        } else {
            w->bytes += (uint64_t)r;
            w->ops++;
            (void)lat_push(w, t1 - t0);
        }

        if (t1 - start >= g_deadline_ns)
            break;
    }

    free(buf);
    return NULL;
}

static int cmp_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static double pct(const uint64_t *v, size_t n, double p)
{
    size_t i;
    if (n == 0)
        return 0.0;
    i = (size_t)(p * (double)(n - 1) + 0.5);
    if (i >= n)
        i = n - 1;
    return (double)v[i] / 1000.0; /* us */
}

static void usage(const char *argv0)
{
    fprintf(stderr,
            "usage: %s <file> [--bs BYTES] [--qd N] [--seconds S] [--no-direct]\n",
            argv0);
}

int main(int argc, char **argv)
{
    const char *path = NULL;
    int qd = 1, seconds = 20, no_direct = 0, i;
    int created = 0;
    struct stat st;
    int flags;
    pthread_t *th;
    struct worker *w;
    uint64_t total_bytes = 0, total_ops = 0, total_err = 0, total_short = 0;
    uint64_t *all = NULL;
    size_t all_n = 0;
    uint64_t t_start, t_end;

    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--bs") && i + 1 < argc)
            g_bs = (size_t)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--qd") && i + 1 < argc)
            qd = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seconds") && i + 1 < argc)
            seconds = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--no-direct"))
            no_direct = 1;
        else if (argv[i][0] == '-') {
            usage(argv[0]);
            return 2;
        } else if (!path) {
            path = argv[i];
        } else {
            usage(argv[0]);
            return 2;
        }
    }

    if (!path) {
        usage(argv[0]);
        return 2;
    }
    if (qd < 1 || qd > 256 || g_bs < ALIGN || (g_bs % ALIGN) != 0 || seconds < 1) {
        fprintf(stderr, "ufs_rand: need 1<=qd<=256, bs a multiple of %d, seconds>=1\n", ALIGN);
        return 2;
    }

    if (stat(path, &st) != 0) {
        fprintf(stderr, "ufs_rand: stat %s: %s\n", path, strerror(errno));
        return 1;
    }
    if (!S_ISREG(st.st_mode)) {
        fprintf(stderr, "ufs_rand: %s is not a regular file\n", path);
        return 1;
    }
    g_blocks = (uint64_t)st.st_size / (uint64_t)g_bs;
    if (g_blocks < 2) {
        fprintf(stderr, "ufs_rand: %s is smaller than two %zu-byte blocks\n", path, g_bs);
        return 1;
    }

    /* A sparse file (truncate, fallocate -l on some filesystems) has no blocks
     * behind its holes, so every read is served from RAM at memory speed. This
     * is the single easiest way to publish a fantasy number. */
    g_sparse = ((uint64_t)st.st_blocks * 512) < ((uint64_t)st.st_size * 9 / 10);
    if (g_sparse)
        fprintf(stderr, "ufs_rand: %s is sparse (%llu of %llu bytes allocated): "
                        "hole reads never reach storage\n",
                path, (unsigned long long)((uint64_t)st.st_blocks * 512),
                (unsigned long long)st.st_size);

    g_direct = HAVE_O_DIRECT && !no_direct;
    flags = O_RDONLY;
#if HAVE_O_DIRECT
    if (g_direct)
        flags |= O_DIRECT;
#endif
    g_fd = open(path, flags);
#if HAVE_O_DIRECT
    if (g_fd < 0 && g_direct && (errno == EINVAL || errno == ENOTSUP)) {
        fprintf(stderr, "ufs_rand: O_DIRECT refused (%s); falling back to buffered reads\n",
                strerror(errno));
        g_direct = 0;
        g_fd = open(path, O_RDONLY);
    }
#endif
    if (g_fd < 0) {
        fprintf(stderr, "ufs_rand: open %s: %s\n", path, strerror(errno));
        return 1;
    }
#if !HAVE_O_DIRECT
    fprintf(stderr, "ufs_rand: built without O_DIRECT; every number will be buffered\n");
#endif

    /* Push any dirty pages out so a buffered fallback is not timing writeback. */
    sync();

    th = calloc((size_t)qd, sizeof(*th));
    w  = calloc((size_t)qd, sizeof(*w));
    if (!th || !w) {
        fprintf(stderr, "ufs_rand: out of memory\n");
        return 1;
    }

    g_deadline_ns = (uint64_t)seconds * 1000000000ull;

    for (i = 0; i < qd; i++) {
        w[i].seed = 0x9e3779b97f4a7c15ull ^ ((uint64_t)(i + 1) * 0x2545f4914f6cdd1dull);
        if (pthread_create(&th[i], NULL, worker_main, &w[i]) != 0) {
            fprintf(stderr, "ufs_rand: pthread_create failed at %d\n", i);
            break;
        }
        created++;
    }

    t_start = now_ns();
    atomic_store(&g_go, 1);
    if (created < qd)
        atomic_store(&g_stop, 1);   /* a partial sweep is still a number; let them exit */
    for (i = 0; i < created; i++)
        pthread_join(th[i], NULL);
    t_end = now_ns();

    if (created == 0) {
        fprintf(stderr, "ufs_rand: no worker thread started\n");
        return 1;
    }

    for (i = 0; i < created; i++) {
        total_bytes += w[i].bytes;
        total_ops   += w[i].ops;
        total_err   += w[i].errors;
        total_short += w[i].short_reads;
    }

    if (total_ops) {
        all = malloc((size_t)total_ops * sizeof(*all));
        if (all) {
            for (i = 0; i < created; i++) {
                if (w[i].n) {
                    memcpy(all + all_n, w[i].lat, w[i].n * sizeof(*all));
                    all_n += w[i].n;
                }
            }
            qsort(all, all_n, sizeof(*all), cmp_u64);
        }
    }

    {
        double secs = (double)(t_end - t_start) / 1e9;
        double mbps = secs > 0 ? (double)total_bytes / 1e6 / secs : 0.0;
        double iops = secs > 0 ? (double)total_ops / secs : 0.0;

        printf("RESULT qd=%d bs=%zu mbps=%.1f iops=%.0f ops=%llu bytes=%llu "
               "secs=%.2f p50_us=%.0f p95_us=%.0f p99_us=%.0f direct=%d "
               "errors=%llu short=%llu sparse=%d\n",
               qd, g_bs, mbps, iops, (unsigned long long)total_ops,
               (unsigned long long)total_bytes, secs,
               pct(all, all_n, 0.50), pct(all, all_n, 0.95), pct(all, all_n, 0.99),
               g_direct, (unsigned long long)total_err, (unsigned long long)total_short,
               g_sparse);
        printf("# %g MB per block, %llu blocks, qd=%d, O_DIRECT=%s%s\n",
               (double)g_bs / 1e6, (unsigned long long)g_blocks, qd,
               g_direct ? "yes" : "NO (buffered - this is a RAM measurement)",
               g_sparse ? ", target has holes (not a flash measurement)" : "");
        if (total_err || total_short)
            printf("# WARNING: %llu errors, %llu short reads\n",
                   (unsigned long long)total_err, (unsigned long long)total_short);
    }

    free(all);
    for (i = 0; i < created; i++)
        free(w[i].lat);
    free(th);
    free(w);
    close(g_fd);
    return (created == qd) ? 0 : 1;
}
