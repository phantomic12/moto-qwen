// Standalone kernel parity harness: compile once with -DQ4_SIMD_AVX2 and once
// with -DQ4_FORCE_SCALAR, run both, compare the text outputs.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include "qwen4_simd.c"

static uint64_t rng_state = 0x123456789abcdef0ULL;
static uint64_t rnd64(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}

static void fill_random(uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; ++i) p[i] = (uint8_t)(rnd64() >> 24);
}

static void print_vec(FILE *f, const char *name, const float *y, int rows) {
    for (int r = 0; r < rows; ++r) fprintf(f, "%s %d %.9g\n", name, r, (double)y[r]);
}

static uint16_t bf16_from_f32(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return (uint16_t)(u >> 16);
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    FILE *f = fopen(argv[1], "w");
    if (!f) return 1;
    const uint64_t cols = 2048;
    const uint64_t blocks = cols / 256;
    const int rows = 8;

    // f32
    {
        size_t n = (size_t)rows * cols;
        uint8_t *w = malloc(n * 4);
        for (size_t i = 0; i < n; ++i) {
            float v = ((int)(rnd64() % 2001) - 1000) / 1000.0f;
            memcpy(w + 4 * i, &v, 4);
        }
        float x[2048];
        for (size_t i = 0; i < cols; ++i) x[i] = ((int)(rnd64() % 2001) - 1000) / 1000.0f;
        float y[8];
        q4_matvec_f32(w, n * 4, 0, rows, cols, x, cols, y, rows);
        print_vec(f, "f32", y, rows);
        free(w);
    }
    // bf16
    {
        size_t n = (size_t)rows * cols;
        uint8_t *w = malloc(n * 2);
        for (size_t i = 0; i < n; ++i) {
            float v = ((int)(rnd64() % 2001) - 1000) / 1000.0f;
            uint16_t h = bf16_from_f32(v);
            memcpy(w + 2 * i, &h, 2);
        }
        uint16_t x[2048];
        for (size_t i = 0; i < cols; ++i) {
            float v = ((int)(rnd64() % 2001) - 1000) / 1000.0f;
            x[i] = bf16_from_f32(v);
        }
        float y[8];
        q4_matvec_bf16(w, n * 2, 0, rows, cols, x, cols, y, rows);
        print_vec(f, "bf16", y, rows);
        free(w);
    }
    int8_t q8[2048];
    for (size_t i = 0; i < cols; ++i) q8[i] = (int8_t)((int)(rnd64() % 255) - 127);
    float qd[64];
    for (size_t i = 0; i < 64; ++i) qd[i] = 0.01f + (float)(rnd64() % 1000) / 100000.0f;
    int16_t bs[8 * 16];
    for (size_t i = 0; i < 8 * 16; ++i) bs[i] = (int16_t)((int)(rnd64() % 4001) - 2000);

    // q8_0
    {
        uint64_t b = cols / 32;
        size_t rb = (size_t)b * 34;
        uint8_t *w = malloc((size_t)rows * rb);
        fill_random(w, (size_t)rows * rb);
        for (int r = 0; r < rows; ++r)
            for (uint64_t bi = 0; bi < b; ++bi) {
                uint16_t h = 0x2000;
                memcpy(w + (size_t)r * rb + bi * 34, &h, 2);
            }
        float y[8];
        q4_matvec_q8_0_q8(w, (size_t)rows * rb, 0, rows, cols, q8, cols, qd, b, y, rows);
        print_vec(f, "q8_0", y, rows);
        free(w);
    }
    // q4k
    {
        size_t rb = (size_t)blocks * 144;
        uint8_t *w = malloc((size_t)rows * rb);
        fill_random(w, (size_t)rows * rb);
        for (int r = 0; r < rows; ++r)
            for (uint64_t bi = 0; bi < blocks; ++bi) {
                uint16_t h = 0x2000, h2 = 0x2400;
                memcpy(w + (size_t)r * rb + bi * 144, &h, 2);
                memcpy(w + (size_t)r * rb + bi * 144 + 2, &h2, 2);
            }
        float y[8];
        q4_matvec_q4k_q8(w, (size_t)rows * rb, 0, rows, cols, q8, cols, qd, blocks, bs, blocks * 16, y, rows);
        print_vec(f, "q4k", y, rows);
        free(w);
    }
    // q5k
    {
        size_t rb = (size_t)blocks * 176;
        uint8_t *w = malloc((size_t)rows * rb);
        fill_random(w, (size_t)rows * rb);
        for (int r = 0; r < rows; ++r)
            for (uint64_t bi = 0; bi < blocks; ++bi) {
                uint16_t h = 0x2000, h2 = 0x2400;
                memcpy(w + (size_t)r * rb + bi * 176, &h, 2);
                memcpy(w + (size_t)r * rb + bi * 176 + 2, &h2, 2);
            }
        float y[8];
        q4_matvec_q5k_q8(w, (size_t)rows * rb, 0, rows, cols, q8, cols, qd, blocks, bs, blocks * 16, y, rows);
        print_vec(f, "q5k", y, rows);
        free(w);
    }
    // iq1s
    {
        size_t rb = (size_t)blocks * 50;
        uint8_t *w = malloc((size_t)rows * rb);
        fill_random(w, (size_t)rows * rb);
        for (int r = 0; r < rows; ++r)
            for (uint64_t bi = 0; bi < blocks; ++bi) {
                uint16_t h = 0x2000;
                memcpy(w + (size_t)r * rb + bi * 50, &h, 2);
            }
        float y[8];
        q4_matvec_iq1s_q8(w, (size_t)rows * rb, 0, rows, cols, q8, cols, qd, blocks, bs, blocks * 16, y, rows);
        print_vec(f, "iq1s", y, rows);
        free(w);
    }
    // iq1m
    {
        size_t rb = (size_t)blocks * 56;
        uint8_t *w = malloc((size_t)rows * rb);
        fill_random(w, (size_t)rows * rb);
        for (int r = 0; r < rows; ++r)
            for (uint64_t bi = 0; bi < blocks; ++bi) {
                uint8_t *blk = w + (size_t)r * rb + bi * 56;
                memset(blk + 48, 0, 8);
                blk[55] = 0x20; // scale_bits = 0x2000
            }
        float y[8];
        q4_matvec_iq1m_q8(w, (size_t)rows * rb, 0, rows, cols, q8, cols, qd, blocks, bs, blocks * 16, y, rows);
        print_vec(f, "iq1m", y, rows);
        free(w);
    }
    // iq2xxs
    {
        size_t rb = (size_t)blocks * 66;
        uint8_t *w = malloc((size_t)rows * rb);
        fill_random(w, (size_t)rows * rb);
        for (int r = 0; r < rows; ++r)
            for (uint64_t bi = 0; bi < blocks; ++bi) {
                uint16_t h = 0x2000;
                memcpy(w + (size_t)r * rb + bi * 66, &h, 2);
            }
        float y[8];
        q4_matvec_iq2xxs_q8(w, (size_t)rows * rb, 0, rows, cols, q8, cols, qd, blocks, bs, blocks * 16, y, rows);
        print_vec(f, "iq2xxs", y, rows);
        free(w);
    }
    // iq2xs
    {
        size_t rb = (size_t)blocks * 74;
        uint8_t *w = malloc((size_t)rows * rb);
        fill_random(w, (size_t)rows * rb);
        for (int r = 0; r < rows; ++r)
            for (uint64_t bi = 0; bi < blocks; ++bi) {
                uint16_t h = 0x2000;
                memcpy(w + (size_t)r * rb + bi * 74, &h, 2);
            }
        float y[8];
        q4_matvec_iq2xs_q8(w, (size_t)rows * rb, 0, rows, cols, q8, cols, qd, blocks, bs, blocks * 16, y, rows);
        print_vec(f, "iq2xs", y, rows);
        free(w);
    }
    fclose(f);
    return 0;
}
