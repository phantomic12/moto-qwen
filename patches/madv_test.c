#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <errno.h>
#include <time.h>
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif

int main(int argc, char **argv) {
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }
    size_t len = 200 * 1024;
    void *p = mmap(NULL, len, PROT_READ, MAP_SHARED, fd, 10 * 1024 * 1024 * 1024ULL);
    if (p == MAP_FAILED) { perror("mmap"); return 1; }
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    int r = madvise(p, len, MADV_POPULATE_READ);
    clock_gettime(CLOCK_MONOTONIC, &b);
    double dt = (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) / 1e9;
    printf("madvise(MADV_POPULATE_READ, 200KB) = %d errno=%d (%s) time=%.4fs\n", r, errno, strerror(errno), dt);
    volatile char c = ((char *) p)[0] + ((char *) p)[len - 1];
    (void)c;
    return 0;
}
