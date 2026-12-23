// Quantizer reference dumper for the Blood vs llama.cpp byte harness.
// Usage: qwen4_quant_ref MODE INPUT_F32_BIN OUTPUT_BIN
// MODE: q80_ref | q80_x86 | q8k_ref | q8k_x86
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct block_q8_0 { uint16_t d; int8_t qs[32]; };
struct block_q8_K { float d; int8_t qs[256]; int16_t bsums[16]; };

extern "C" void quantize_row_q8_0_ref(const float * x, block_q8_0 * y, int64_t k);
extern "C" void quantize_row_q8_0(const float * x, void * y, int64_t k);
extern "C" void quantize_row_q8_K_ref(const float * x, block_q8_K * y, int64_t k);
extern "C" void quantize_row_q8_K(const float * x, void * y, int64_t k);

int main(int argc, char ** argv) {
    if (argc != 4) { fprintf(stderr, "usage: %s MODE IN OUT\n", argv[0]); return 2; }
    const char * mode = argv[1];
    FILE * fi = fopen(argv[2], "rb");
    if (!fi) { perror("input"); return 1; }
    fseek(fi, 0, SEEK_END);
    long nbytes = ftell(fi);
    fseek(fi, 0, SEEK_SET);
    if (nbytes <= 0 || nbytes % 4) { fprintf(stderr, "bad input size\n"); return 1; }
    std::vector<float> x((size_t)nbytes / 4);
    if (fread(x.data(), 1, (size_t)nbytes, fi) != (size_t)nbytes) { perror("read"); return 1; }
    fclose(fi);

    std::vector<uint8_t> out;
    if (strcmp(mode, "q80_ref") == 0 || strcmp(mode, "q80_x86") == 0) {
        if (x.size() % 32) { fprintf(stderr, "q80 needs multiple of 32\n"); return 1; }
        size_t nb = x.size() / 32;
        std::vector<block_q8_0> y(nb);
        if (strcmp(mode, "q80_ref") == 0) quantize_row_q8_0_ref(x.data(), y.data(), (int64_t)x.size());
        else quantize_row_q8_0(x.data(), y.data(), (int64_t)x.size());
        out.resize(nb * sizeof(block_q8_0));
        memcpy(out.data(), y.data(), out.size());
    } else if (strcmp(mode, "q8k_ref") == 0 || strcmp(mode, "q8k_x86") == 0) {
        if (x.size() % 256) { fprintf(stderr, "q8k needs multiple of 256\n"); return 1; }
        size_t nb = x.size() / 256;
        std::vector<block_q8_K> y(nb);
        if (strcmp(mode, "q8k_ref") == 0) quantize_row_q8_K_ref(x.data(), y.data(), (int64_t)x.size());
        else quantize_row_q8_K(x.data(), y.data(), (int64_t)x.size());
        out.resize(nb * sizeof(block_q8_K));
        memcpy(out.data(), y.data(), out.size());
    } else {
        fprintf(stderr, "unknown mode\n");
        return 2;
    }
    FILE * fo = fopen(argv[3], "wb");
    if (!fo) { perror("output"); return 1; }
    if (fwrite(out.data(), 1, out.size(), fo) != out.size()) { perror("write"); return 1; }
    fclose(fo);
    return 0;
}
