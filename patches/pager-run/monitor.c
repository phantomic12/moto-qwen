#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>
#include <errno.h>

static long long read_num(const char * path, const char * key) {
    FILE * f = fopen(path, "r");
    if (!f) return -1;
    char line[512];
    long long val = -1;
    const size_t klen = strlen(key);
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, key, klen) == 0) {
            const char * p = line + klen;
            while (*p == ' ' || *p == '\t') p++;
            val = atoll(p);
            break;
        }
    }
    fclose(f);
    return val;
}

static long long read_io_field(const char * path, const char * key) {
    return read_num(path, key);
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: monitor <pid> <csv>\n");
        return 1;
    }
    const int pid = atoi(argv[1]);
    FILE * out = fopen(argv[2], "w");
    if (!out) {
        fprintf(stderr, "open %s: %s\n", argv[2], strerror(errno));
        return 1;
    }
    {
        struct timespec tsm;
        clock_gettime(CLOCK_MONOTONIC, &tsm);
        fprintf(out, "# t0_mono_ms=%lld\n", (long long) (tsm.tv_sec * 1000LL + tsm.tv_nsec / 1000000LL));
    }
    fprintf(out, "t_ms read_bytes rchar majflt minflt rss_kb hwm_kb memavail_kb peak_rss_kb min_memavail_kb cpu_ticks\n");
    char p_io[128], p_stat[128], p_status[128], p_mem[64];
    snprintf(p_io, sizeof(p_io), "/proc/%d/io", pid);
    snprintf(p_stat, sizeof(p_stat), "/proc/%d/stat", pid);
    snprintf(p_status, sizeof(p_status), "/proc/%d/status", pid);
    snprintf(p_mem, sizeof(p_mem), "/proc/meminfo");
    struct timespec t0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    long long peak_rss = 0;
    long long min_ma = -1;
    int alive_ticks = 0;
    for (;;) {
        if (access(p_io, R_OK) != 0) {
            if (++alive_ticks > 3) break;
            usleep(100000);
            continue;
        }
        alive_ticks = 0;
        struct timespec tn;
        clock_gettime(CLOCK_MONOTONIC, &tn);
        long long t_ms = (tn.tv_sec - t0.tv_sec) * 1000LL + (tn.tv_nsec - t0.tv_nsec) / 1000000LL;

        long long read_bytes = read_io_field(p_io, "read_bytes:");
        long long rchar = read_io_field(p_io, "rchar:");
        long long majflt = 0;
        long long minflt = 0;
        long long cpu_ticks = 0;
        {
            FILE * f = fopen(p_stat, "r");
            if (f) {
                char buf[4096];
                if (fgets(buf, sizeof(buf), f)) {
                    // field 10 minflt, field 12 majflt, 14 utime, 15 stime
                    char * rp = strrchr(buf, ')');
                    if (rp) {
                        int idx = 2;
                        char * tok = strtok(rp + 2, " ");
                        long long vals[32];
                        while (tok && idx < 32) {
                            vals[idx++] = atoll(tok);
                            tok = strtok(NULL, " ");
                        }
                        if (idx > 14) {
                            minflt = vals[9];
                            majflt = vals[11];
                            cpu_ticks = vals[13] + vals[14];
                        }
                    }
                }
                fclose(f);
            }
        }
        long long rss = read_num(p_status, "VmRSS:");
        long long hwm = read_num(p_status, "VmHWM:");
        long long ma = read_num(p_mem, "MemAvailable:");
        if (rss > peak_rss) peak_rss = rss;
        if (hwm > peak_rss) peak_rss = hwm;
        if (ma >= 0 && (min_ma < 0 || ma < min_ma)) min_ma = ma;
        fprintf(out, "%lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld\n",
                t_ms, read_bytes, rchar, majflt, minflt, rss, hwm, ma, peak_rss, min_ma, cpu_ticks);
        fflush(out);
        usleep(100000);
    }
    fclose(out);
    return 0;
}
