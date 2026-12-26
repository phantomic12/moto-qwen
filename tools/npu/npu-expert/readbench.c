/* Sequential cold-read benchmark for the phone UFS.
 * usage: readbench <file> [iters] [chunk_mib]
 * Evicts the file from the page cache with posix_fadvise(POSIX_FADV_DONTNEED)
 * before each pass (no root needed), then reads with 8 MiB buffer and prints
 * GB/s (1e9 bytes/s) and ms per pass.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <sys/stat.h>

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s file [iters] [chunk_mib]\n", argv[0]); return 2; }
    const char *path = argv[1];
    int iters = argc > 2 ? atoi(argv[2]) : 3;
    size_t chunk = (size_t)(argc > 3 ? atoi(argv[3]) : 8) * 1024u * 1024u;
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return 1; }
    struct stat st;
    fstat(fd, &st);
    char *buf = malloc(chunk);
    if (!buf) { fprintf(stderr, "malloc failed\n"); return 1; }
    printf("file %s size_bytes=%lld size_MiB=%.1f chunk_MiB=%.0f iters=%d\n",
           path, (long long)st.st_size, (double)st.st_size / 1048576.0,
           (double)chunk / 1048576.0, iters);
    for (int it = 0; it < iters; ++it) {
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        lseek(fd, 0, SEEK_SET);
        double t0 = now_ms();
        long long total = 0;
        for (;;) {
            ssize_t r = read(fd, buf, chunk);
            if (r <= 0) break;
            total += r;
        }
        double t1 = now_ms();
        double ms = t1 - t0;
        printf("pass %d bytes=%lld ms=%.1f GB_s=%.3f\n", it, total, ms,
               (double)total / (ms * 1e6));
    }
    close(fd);
    free(buf);
    return 0;
}
