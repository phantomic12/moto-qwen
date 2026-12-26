/* Measure real RSS of the full KV cache allocation for one Q4_KV + MAXSEQ.
 * Call q4_kv_cache_init, touch every page so the calloc pages become resident,
 * then read VmRSS from /proc/self/status. ARM-only test helper. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "q4_kv.c"

void q4_prof_add(uint64_t slot, uint64_t ns) { (void)slot; (void)ns; }
void q4_parallel_rows_force(void (*fn)(void *, uint64_t), void *ctx, uint64_t rows) {
    for (uint64_t r = 0; r < rows; r++) fn(ctx, r);
}
void q4_parallel_rows_force_dyn(void (*fn)(void *, uint64_t), void *ctx, uint64_t rows) {
    for (uint64_t r = 0; r < rows; r++) fn(ctx, r);
}

static long vm_rss_kib(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long v = -1;
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) { sscanf(line + 6, "%ld", &v); break; }
    }
    fclose(f);
    return v;
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: %s KV MAXSEQ\n", argv[0]); return 2; }
    setenv("Q4_KV", argv[1], 1);
    uint64_t seq = strtoull(argv[2], NULL, 10);
    long before = vm_rss_kib();
    q4_kv_cache_init(10, seq);
    /* Touch one byte per 4 KiB page in all K/V slot buffers to commit them. */
    for (uint64_t slot = 0; slot < 10; slot++) {
        uint64_t kb = q4kv_vec_bytes(g_kfmt[slot], 256u);
        uint64_t vb = q4kv_vec_bytes(g_vfmt[slot], 256u);
        size_t ksz = (size_t)(2u * seq * kb), vsz = (size_t)(2u * seq * vb);
        for (size_t off = 0; off < ksz; off += 4096) g_kq[slot][off] = 1;
        for (size_t off = 0; off < vsz; off += 4096) g_vq[slot][off] = 1;
    }
    long after = vm_rss_kib();
    printf("kv_rss kv=%s maxseq=%llu before_kib=%ld after_kib=%ld delta_kib=%ld\n",
           argv[1], (unsigned long long)seq, before, after, after - before);
    return 0;
}
