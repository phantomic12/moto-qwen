// Host unit test for automatic persistent KV cache selection and LRU cap.
// Build with: gcc -O2 -w blood/src/q4_kv.c bench/s42_cache_auto_test.c -lm -o /tmp/s42_cache_auto_test
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <dirent.h>
#include <unistd.h>

extern void q4_kv_cache_init(uint64_t nslots, uint64_t maxseq);
extern uint64_t q4_kv_auto_save(uint64_t n_tokens, uint64_t model_hash,
                                const uint64_t *ids, size_t ids_len,
                                const float *logits, size_t logits_len,
                                const float *states, size_t states_len,
                                const float *conv, size_t conv_len,
                                const float *ple, size_t ple_len);
extern uint64_t q4_kv_auto_load(uint64_t model_hash,
                                const uint64_t *prompt_ids, size_t prompt_len,
                                uint64_t *ids, size_t ids_len,
                                float *logits, size_t logits_len,
                                float *states, size_t states_len,
                                float *conv, size_t conv_len,
                                float *ple, size_t ple_len,
                                uint64_t min_tokens);
extern uint64_t q4_kv_state_load(uint64_t model_hash,
                                 uint64_t *ids, size_t ids_len,
                                 float *logits, size_t logits_len,
                                 float *states, size_t states_len,
                                 float *conv, size_t conv_len,
                                 float *ple, size_t ple_len);

void q4_prof_add(uint64_t slot, uint64_t ns) { (void)slot; (void)ns; }
void q4_parallel_rows_force(void (*fn)(void *, uint64_t), void *ctx, uint64_t rows) { (void)fn; (void)ctx; (void)rows; }
void q4_parallel_rows_force_dyn(void (*fn)(void *, uint64_t), void *ctx, uint64_t rows) { (void)fn; (void)ctx; (void)rows; }

static uint64_t count_kv(const char *dir) {
    DIR *dp = opendir(dir);
    if (!dp) return 0;
    uint64_t n = 0;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        size_t l = strlen(de->d_name);
        if (l > 3 && strcmp(de->d_name + l - 3, ".kv") == 0) n++;
    }
    closedir(dp);
    return n;
}

static int fail(const char *msg) { printf("FAIL: %s\n", msg); return 1; }

int main(void) {
    const char *dir = "/tmp/q4kv_s42_test";
    char cmd[256];
    snprintf(cmd, sizeof(cmd), "rm -rf %s && mkdir -p %s", dir, dir);
    if (system(cmd) != 0) return 2;
    setenv("Q4_KV", "q8_0", 1);
    setenv("Q4_KV_DIR", dir, 1);
    unsetenv("Q4_KV_LOAD");
    unsetenv("Q4_KV_SAVE");
    q4_kv_cache_init(10, 64);

    const uint64_t MODEL = 0x1122334455667788ULL;
    const size_t NV = 32, NS = 16, NC = 8, NP = 4;
    uint64_t ids[64];
    float logits[32], states[16], conv[8], ple[4];
    for (size_t i = 0; i < 64; i++) ids[i] = 1000 + i;
    for (size_t i = 0; i < NV; i++) logits[i] = (float)i * 0.25f - 3.0f;
    for (size_t i = 0; i < NS; i++) states[i] = 1.5f + (float)i;
    for (size_t i = 0; i < NC; i++) conv[i] = -2.0f + (float)i * 0.5f;
    for (size_t i = 0; i < NP; i++) ple[i] = 7.0f - (float)i;

    // Save 6 different prefixes; cap must hold at 4 and evict the oldest.
    char first_path[512] = "";
    for (int k = 0; k < 6; k++) {
        char cbuf[32];
        snprintf(cbuf, sizeof(cbuf), "%02d", k);
        uint64_t sav[8];
        for (int i = 0; i < 8; i++) sav[i] = 5000 + k * 100 + i;
        uint64_t r = q4_kv_auto_save(8, MODEL, sav, 8, logits, NV, states, NS, conv, NC, ple, NP);
        if (!r) return fail("auto_save returned 0");
        if (k == 0) {
            DIR *dp = opendir(dir);
            struct dirent *de;
            while ((de = readdir(dp)) != NULL && !first_path[0]) {
                size_t l = strlen(de->d_name);
                if (l > 3 && strcmp(de->d_name + l - 3, ".kv") == 0) snprintf(first_path, sizeof(first_path), "%s/%s", dir, de->d_name);
            }
            closedir(dp);
        }
        usleep(2000);
    }
    if (count_kv(dir) != 4) return fail("cache dir not capped at 4");
    FILE *f = fopen(first_path, "rb");
    if (f) { fclose(f); return fail("oldest cache was not evicted"); }

    // Save two caches sharing a prefix; auto_load must pick the longest one.
    uint64_t pre[24];
    for (int i = 0; i < 24; i++) pre[i] = 9000 + i;
    for (int i = 0; i < 12; i++) states[i] = 10.0f + (float)i;
    if (!q4_kv_auto_save(10, MODEL, pre, 10, logits, NV, states, NS, conv, NC, ple, NP)) return fail("save prefix10");
    usleep(2000);
    for (int i = 0; i < 16; i++) states[i] = 20.0f + (float)i;
    if (!q4_kv_auto_save(20, MODEL, pre, 20, logits, NV, states, NS, conv, NC, ple, NP)) return fail("save prefix20");
    usleep(2000);
    if (count_kv(dir) != 4) return fail("cache dir not capped at 4 after more saves");

    uint64_t got_ids[64];
    float got_logits[32], got_states[16], got_conv[8], got_ple[4];
    memset(got_ids, 0, sizeof(got_ids));
    uint64_t n = q4_kv_auto_load(MODEL, pre, 24, got_ids, 64, got_logits, NV, got_states, NS, got_conv, NC, got_ple, NP, 0);
    if (n != 20) return fail("auto_load did not pick longest prefix");
    for (int i = 0; i < 20; i++) if (got_ids[i] != pre[i]) return fail("ids mismatch after auto_load");
    for (size_t i = 0; i < NS; i++) if (got_states[i] != 20.0f + (float)i) return fail("states mismatch after auto_load");
    for (size_t i = 0; i < NV; i++) if (got_logits[i] != logits[i]) return fail("logits mismatch after auto_load");

    // min_tokens >= cached length means no reload.
    memset(got_ids, 0, sizeof(got_ids));
    n = q4_kv_auto_load(MODEL, pre, 24, got_ids, 64, got_logits, NV, got_states, NS, got_conv, NC, got_ple, NP, 20);
    if (n != 0) return fail("auto_load reloaded when min_tokens matched");

    // Wrong model or KV setting skips the cache and returns 0.
    n = q4_kv_auto_load(MODEL ^ 1ULL, pre, 24, got_ids, 64, got_logits, NV, got_states, NS, got_conv, NC, got_ple, NP, 0);
    if (n != 0) return fail("auto_load accepted wrong model hash");
    setenv("Q4_KV", "turbo4", 1);
    n = q4_kv_auto_load(MODEL, pre, 24, got_ids, 64, got_logits, NV, got_states, NS, got_conv, NC, got_ple, NP, 0);
    if (n != 0) return fail("auto_load accepted wrong KV settings");
    setenv("Q4_KV", "q8_0", 1);

    // Q4_KV_LOAD=0 disables explicit load.
    setenv("Q4_KV_LOAD", dir, 1);
    setenv("Q4_KV_LOAD", "0", 1);
    n = q4_kv_state_load(MODEL, got_ids, 64, got_logits, NV, got_states, NS, got_conv, NC, got_ple, NP);
    if (n != 0) return fail("Q4_KV_LOAD=0 did not disable load");
    unsetenv("Q4_KV_LOAD");

    printf("PASS: auto save/load longest prefix, 4-file LRU cap, refusal skip, disable override\n");
    return 0;
}
