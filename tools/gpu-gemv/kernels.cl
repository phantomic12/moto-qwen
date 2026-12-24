/* Qwen4 dense matvec / batched matmul kernels for Adreno OpenCL.
 * Input formats match blood/src/qwen4_simd.c exactly:
 *   Q4_K x q8_K : 144-byte blocks, q8_K qd (f32/block), q8 (256 int8/block),
 *                 bsum16 (16 int16/block, per-16-value sums)
 *   Q5_K x q8_K : 176-byte blocks, same activation layout
 *   Q8_0 x q8_0 : 34-byte blocks (f16 d + 32 int8), q8_0 qd (f32/block), q8 (32 int8/block)
 *   BF16 x BF16 : uint16 weights, uint16 activation
 *
 * One work-item computes one (token, output row):
 *   global dim 0 = token (0..B-1), dim 1 = output row (0..rows-1).
 * A wave of consecutive work-items covers up to 64 tokens of the same row, so
 * the weight words are broadcast and every work-item uses only scalar state.
 *
 * Packed dot: cl_khr_integer_dot_product dot_4x8packed_us_int()/ss_int().
 */
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable

/* Adreno reports cl_khr_integer_dot_product but does not define the OpenCL C
 * feature macro; the packed builtins compile and run (verified by probe.c), so
 * call them directly. Define USE_SCALAR_DOT to force the fallback. */
#if !defined(USE_SCALAR_DOT)
#define HAVE_DOT4 1
static inline int dot4_us(uint w, uint a)
{
    return dot_4x8packed_us_int(w, a); /* 4 unsigned bytes x 4 signed bytes */
}
static inline int dot4_ss(uint w, uint a)
{
    return dot_4x8packed_ss_int(w, a); /* 4 signed bytes x 4 signed bytes */
}
#else
#define HAVE_DOT4 0
static inline int dot4_us(uint w, uint a)
{
    int s = 0;
    for (int k = 0; k < 4; ++k) {
        int b = (int)((w >> (8 * k)) & 255u);
        int c = (int)(a >> (8 * k)) & 255;
        if (c >= 128) c -= 256;
        s += b * c;
    }
    return s;
}
static inline int dot4_ss(uint w, uint a)
{
    int s = 0;
    for (int k = 0; k < 4; ++k) {
        int b = (int)((w >> (8 * k)) & 255u);
        int c = (int)((a >> (8 * k)) & 255u);
        if (b >= 128) b -= 256;
        if (c >= 128) c -= 256;
        s += b * c;
    }
    return s;
}
#endif

static inline float h2f(const __global uchar *p)
{
    ushort u = (ushort)p[0] | ((ushort)p[1] << 8);
    return (float)as_half(u);
}

static inline float bf2f(ushort u)
{
    return as_float((uint)u << 16);
}

/* 4-byte-aligned load (Q4_K/Q5_K blocks and q8_K activations are 4-aligned). */
static inline uint ld_u32a(const __global uchar *p)
{
    return *(__global const uint *)p;
}

/* Unaligned byte-wise load (Q8_0 blocks are 34 bytes). */
static inline uint ld_u32(const __global uchar *p)
{
    return (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) | ((uint)p[3] << 24);
}

/* Same get_scale_min_k4 as the CPU kernel. */
static inline void q4_scale_min(const __global uchar *blk, int j, int *sc, int *mn)
{
    if (j < 4) {
        *sc = (int)(blk[4 + j] & 63);
        *mn = (int)(blk[8 + j] & 63);
    } else {
        int s8 = (int)blk[4 + j + 4];
        int s4 = (int)blk[4 + j - 4];
        int sj = (int)blk[4 + j];
        *sc = (s8 & 15) | ((s4 >> 6) << 4);
        *mn = (s8 >> 4) | ((sj >> 6) << 4);
    }
}

__kernel void noop(__global float *y)
{
    if (get_global_id(0) == 0) y[0] = (float)HAVE_DOT4;
}

/* Q4_K x q8_K, y[t * rows + row] = dot(W[row], X[t]). */
__kernel void gemm_q4k(__global const uchar *w,
                       __global const char *aq,
                       __global const float *qd,
                       __global const short *bs,
                       __global float *y,
                       const int rows, const int cols, const int B)
{
    const int t = (int)get_global_id(0);
    const int row = (int)get_global_id(1);
    if (row >= rows || t >= B) return;
    const int blocks = cols >> 8;
    __global const uchar *rp = w + (long)row * blocks * 144;
    __global const uchar *ap = (__global const uchar *)aq + (long)t * cols;
    float acc = 0.0f;

    for (int bi = 0; bi < blocks; ++bi) {
        __global const uchar *blk = rp + bi * 144;
        float dw = h2f(blk);
        float dmw = h2f(blk + 2);
        float qdt = qd[(long)t * blocks + bi];
        float d = qdt * dw;
        float dmin = -qdt * dmw;
        __global const short *bsp = bs + ((long)t * blocks + bi) * 16;
        for (int j = 0; j < 4; ++j) {
            int sc0, mn0, sc1, mn1;
            q4_scale_min(blk, 2 * j, &sc0, &mn0);
            q4_scale_min(blk, 2 * j + 1, &sc1, &mn1);
            __global const uchar *qs = blk + 16 + 32 * j;
            __global const uchar *a0 = ap + bi * 256 + 64 * j;
            int slo = 0, shi = 0;
            for (int g = 0; g < 8; ++g) {
                const int o = 4 * g;
                uint q = ld_u32a(qs + o);
                uint lo = q & 0x0F0F0F0Fu;
                uint hi = (q >> 4) & 0x0F0F0F0Fu;
                slo += dot4_us(lo, ld_u32a(a0 + o));
                shi += dot4_us(hi, ld_u32a(a0 + 32 + o));
            }
            int b0 = (int)bsp[4 * j] + (int)bsp[4 * j + 1];
            int b1 = (int)bsp[4 * j + 2] + (int)bsp[4 * j + 3];
            acc += d * (float)(sc0 * slo + sc1 * shi)
                 + dmin * (float)(mn0 * b0 + mn1 * b1);
        }
    }
    y[(long)t * rows + row] = acc;
}

/* Q5_K x q8_K. */
__kernel void gemm_q5k(__global const uchar *w,
                       __global const char *aq,
                       __global const float *qd,
                       __global const short *bs,
                       __global float *y,
                       const int rows, const int cols, const int B)
{
    const int t = (int)get_global_id(0);
    const int row = (int)get_global_id(1);
    if (row >= rows || t >= B) return;
    const int blocks = cols >> 8;
    __global const uchar *rp = w + (long)row * blocks * 176;
    __global const uchar *ap = (__global const uchar *)aq + (long)t * cols;
    float acc = 0.0f;

    for (int bi = 0; bi < blocks; ++bi) {
        __global const uchar *blk = rp + bi * 176;
        float dw = h2f(blk);
        float dmw = h2f(blk + 2);
        float qdt = qd[(long)t * blocks + bi];
        float d = qdt * dw;
        float dmin = -qdt * dmw;
        __global const uchar *qh = blk + 16;
        __global const short *bsp = bs + ((long)t * blocks + bi) * 16;
        for (int j = 0; j < 4; ++j) {
            int sc0, mn0, sc1, mn1;
            q4_scale_min(blk, 2 * j, &sc0, &mn0);
            q4_scale_min(blk, 2 * j + 1, &sc1, &mn1);
            __global const uchar *qs = blk + 48 + 32 * j;
            __global const uchar *a0 = ap + bi * 256 + 64 * j;
            const int sh0 = 2 * j;
            const int sh1 = 2 * j + 1;
            int slo = 0, shi = 0;
            for (int g = 0; g < 8; ++g) {
                const int o = 4 * g;
                uint q = ld_u32a(qs + o);
                uint h = ld_u32a(qh + o);
                uint lo = (q & 0x0F0F0F0Fu) | (((h >> sh0) & 0x01010101u) << 4);
                uint hi = ((q >> 4) & 0x0F0F0F0Fu) | (((h >> sh1) & 0x01010101u) << 4);
                slo += dot4_us(lo, ld_u32a(a0 + o));
                shi += dot4_us(hi, ld_u32a(a0 + 32 + o));
            }
            int b0 = (int)bsp[4 * j] + (int)bsp[4 * j + 1];
            int b1 = (int)bsp[4 * j + 2] + (int)bsp[4 * j + 3];
            acc += d * (float)(sc0 * slo + sc1 * shi)
                 + dmin * (float)(mn0 * b0 + mn1 * b1);
        }
    }
    y[(long)t * rows + row] = acc;
}

/* Q8_0 x q8_0. */
__kernel void gemm_q80(__global const uchar *w,
                       __global const char *aq,
                       __global const float *qd,
                       __global float *y,
                       const int rows, const int cols, const int B)
{
    const int t = (int)get_global_id(0);
    const int row = (int)get_global_id(1);
    if (row >= rows || t >= B) return;
    const int blocks = cols >> 5;
    __global const uchar *rp = w + (long)row * blocks * 34;
    __global const uchar *apt = (__global const uchar *)aq + (long)t * cols;
    float acc = 0.0f;

    for (int bi = 0; bi < blocks; ++bi) {
        __global const uchar *blk = rp + bi * 34;
        float dw = h2f(blk);
        __global const uchar *wq = blk + 2;
        __global const uchar *a = apt + bi * 32;
        int sumi = 0;
        for (int g = 0; g < 8; ++g) {
            const int o = 4 * g;
            sumi += dot4_ss(ld_u32(wq + o), ld_u32(a + o));
        }
        acc += qd[(long)t * blocks + bi] * dw * (float)sumi;
    }
    y[(long)t * rows + row] = acc;
}

/* BF16 x BF16. */
__kernel void gemm_bf16(__global const ushort *w,
                        __global const ushort *x,
                        __global float *y,
                        const int rows, const int cols, const int B)
{
    const int t = (int)get_global_id(0);
    const int row = (int)get_global_id(1);
    if (row >= rows || t >= B) return;
    __global const ushort *wp = w + (long)row * cols;
    __global const ushort *xp = x + (long)t * cols;
    float acc = 0.0f;
    for (int i = 0; i < cols; i += 4) {
        ushort4 w4 = vload4(0, wp + i);
        ushort4 x4 = vload4(0, xp + i);
        float4 wf = (float4)(bf2f(w4.x), bf2f(w4.y), bf2f(w4.z), bf2f(w4.w));
        float4 xf = (float4)(bf2f(x4.x), bf2f(x4.y), bf2f(x4.z), bf2f(x4.w));
        float4 p = wf * xf;
        acc += (p.x + p.y) + (p.z + p.w);
    }
    y[(long)t * rows + row] = acc;
}
