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

static const char *path;
static int nthreads = 8;
static int nops = 64;
static int direct = 1;
static long slice = 270336;
static double now_ms(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec*1000.0+ts.tv_nsec/1e6; }

static void *worker(void *arg){
    int id = (int)(intptr_t)arg;
    int flags = O_RDONLY | (direct ? O_DIRECT : 0);
    int fd = open(path, flags);
    void *buf = NULL;
    if (posix_memalign(&buf, 4096, slice + 4096) != 0) return NULL;
    struct timespec r; clock_gettime(CLOCK_MONOTONIC,&r);
    unsigned seed = (unsigned)(r.tv_nsec) ^ (unsigned)(id*2654435761u) ^ 12345u;
    double t0 = now_ms();
    for (int i=0;i<nops;i++){
        seed = seed*1664525u + 1013904223u;
        off_t off = (off_t)((seed % 200000u)) * 4096ULL; // spread over ~800MB region
        off &= ~4095LL;
        ssize_t n = pread(fd, buf, slice, off);
        if (n < 0) { fprintf(stderr,"pread err %d %s\n", errno, strerror(errno)); break; }
    }
    double t1 = now_ms();
    fprintf(stderr,"thread %d: %.1f ms\n", id, t1-t0);
    free(buf); close(fd);
    return NULL;
}

int main(int argc, char **argv){
    path = argv[1];
    if (argc>2) nthreads = atoi(argv[2]);
    if (argc>3) nops = atoi(argv[3]);
    if (argc>4) direct = atoi(argv[4]);
    if (argc>5) slice = atol(argv[5]);
    pthread_t th[64];
    double t0 = now_ms();
    for (int i=0;i<nthreads;i++) pthread_create(&th[i], NULL, worker, (void*)(intptr_t)i);
    for (int i=0;i<nthreads;i++) pthread_join(th[i], NULL);
    double t1 = now_ms();
    double mb = (double)nthreads*nops*slice/1e6;
    printf("threads=%d ops=%d direct=%d slice=%ld total=%.1fMB wall=%.1fms rate=%.1fMB/s avg_ms_per_op=%.2f\n",
        nthreads,nops,direct,slice,mb,t1-t0,mb/((t1-t0)/1000.0),(t1-t0)/(nthreads*nops));
    return 0;
}
