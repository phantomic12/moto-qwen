/* GPU routed-expert kernels for Qwen4 IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS.
 * One NDRange covers all 8 selected experts: dim 1 is the expert slot.
 * Grid codebooks are passed as read-only byte buffers.
 */
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

static inline float hbits(ushort u)
{
    return (float)as_half(u);
}
static inline float h2f(const __global uchar *p)
{
    ushort u = (ushort)p[0] | ((ushort)p[1] << 8);
    return hbits(u);
}
static inline uint ld16(const __global uchar *p)
{
    return (uint)p[0] | ((uint)p[1] << 8);
}
static inline uint ld32(const __global uchar *p)
{
    return (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) | ((uint)p[3] << 24);
}
static inline int dot8_i8(const __global char *g, const __global char *a)
{
    int s = 0;
    for (int k = 0; k < 8; ++k) s += ((int)g[k]) * ((int)a[k]);
    return s;
}
static inline int dot8_i8_l(const __local char *g, const __global char *a)
{
    int s = 0;
    for (int k = 0; k < 8; ++k) s += ((int)g[k]) * ((int)a[k]);
    return s;
}
static inline int dot8_sign(const __global char *g, const __global char *a, const __global char *s)
{
    int sum = 0;
    for (int k = 0; k < 8; ++k) sum += ((int)g[k]) * ((int)s[k]) * ((int)a[k]);
    return sum;
}

static inline float dot_iq1s_row(__global const uchar *base, int blocks,
                                 __global const char *aq,
                                 __global const float *qd,
                                 __global const short *bs,
                                 const __local uchar *grid)
{
    float sumf = 0.0f;
    for (int bi = 0; bi < blocks; ++bi) {
        __global const uchar *blk = base + (long)bi * 50;
        __global const char *ab = aq + bi * 256;
        __global const short *bb = bs + bi * 16;
        float d = h2f(blk);
        int sumi = 0, sumi1 = 0;
        for (int ib = 0; ib < 8; ++ib) {
            uint qh = ld16(blk + 34 + 2 * ib);
            int ls = (int)(2u * ((qh >> 12) & 7u) + 1u);
            int delta = (qh & 0x8000u) ? -1 : 1;
            uint q4 = ld32(blk + 2 + 4 * ib);
            int lsum = 0;
            for (int l = 0; l < 4; ++l) {
                uint idx = (((q4 >> (8 * l)) & 255u) | (((qh >> (3 * l)) & 7u) << 8));
                __local const char *gg = (__local const char *)(grid + (long)idx * 8);
                lsum += dot8_i8_l(gg, ab + ib * 32 + l * 8);
            }
            sumi += ls * lsum;
            int bsv = (int)bb[2 * ib] + (int)bb[2 * ib + 1];
            sumi1 += ls * delta * bsv;
        }
        float bracket = (float)sumi + 0.125f * (float)sumi1;
        sumf += d * qd[bi] * bracket;
    }
    return sumf;
}

static inline float dot_iq1m_row(__global const uchar *base, int blocks,
                                 __global const char *aq,
                                 __global const float *qd,
                                 __global const short *bs,
                                 const __local uchar *grid)
{
    float sumf = 0.0f;
    for (int bi = 0; bi < blocks; ++bi) {
        __global const uchar *blk = base + (long)bi * 56;
        __global const char *ab = aq + bi * 256;
        __global const short *bb = bs + bi * 16;
        uint s0 = (uint)blk[48] | ((uint)blk[49] << 8);
        uint s1 = (uint)blk[50] | ((uint)blk[51] << 8);
        uint s2 = (uint)blk[52] | ((uint)blk[53] << 8);
        uint s3 = (uint)blk[54] | ((uint)blk[55] << 8);
        uint scale_bits = (s0 >> 12) | ((s1 >> 8) & 0x00f0u) | ((s2 >> 4) & 0x0f00u) | (s3 & 0xf000u);
        float d = hbits((ushort)scale_bits);
        uint sc[4] = {s0, s1, s2, s3};
        float bsum = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            uint s16 = sc[ib / 2];
            uint sh = 6u * (uint)(ib % 2);
            float dl1 = d * (float)(int)(2u * ((s16 >> sh) & 7u) + 1u);
            float dl2 = d * (float)(int)(2u * ((s16 >> (sh + 3u)) & 7u) + 1u);
            int qob = 4 * ib;
            int qhb = 2 * ib;
            uint qh0 = blk[32 + qhb];
            uint qh1 = blk[32 + qhb + 1];
            uint idx0 = (uint)blk[qob] | ((qh0 << 8) & 0x700u);
            uint idx1 = (uint)blk[qob + 1] | ((qh0 << 4) & 0x700u);
            uint idx2 = (uint)blk[qob + 2] | ((qh1 << 8) & 0x700u);
            uint idx3 = (uint)blk[qob + 3] | ((qh1 << 4) & 0x700u);
            float dl[4] = {dl1, dl1, dl2, dl2};
            int delta[4] = {
                (qh0 & 8u) ? -1 : 1, (qh0 & 0x80u) ? -1 : 1,
                (qh1 & 8u) ? -1 : 1, (qh1 & 0x80u) ? -1 : 1
            };
            uint idxs[4] = {idx0, idx1, idx2, idx3};
            int bsv = (int)bb[2 * ib] + (int)bb[2 * ib + 1];
            for (int l = 0; l < 4; ++l) {
                __local const char *gg = (__local const char *)(grid + (long)idxs[l] * 8);
                int lsum = dot8_i8_l(gg, ab + ib * 32 + l * 8);
                bsum += dl[l] * ((float)lsum + (float)delta[l] * 0.125f * (float)bsv);
            }
        }
        sumf += bsum * qd[bi];
    }
    return sumf;
}

static inline float dot_iq2xxs_row(__global const uchar *base, int blocks,
                                   __global const char *aq,
                                   __global const float *qd,
                                   __global const uchar *grid,
                                   __global const char *sign8)
{
    float sumf = 0.0f;
    for (int bi = 0; bi < blocks; ++bi) {
        __global const uchar *blk = base + (long)bi * 66;
        __global const char *ab = aq + bi * 256;
        float d = h2f(blk);
        int bsum = 0;
        for (int ib = 0; ib < 8; ++ib) {
            int qo = 2 + 8 * ib;
            uint a0 = ld32(blk + qo);
            uint a1 = ld32(blk + qo + 4);
            int ls = (int)(2u * (a1 >> 28) + 1u);
            int sumi = 0;
            for (int l = 0; l < 4; ++l) {
                uint idx = (a0 >> (8 * l)) & 255u;
                uint sidx = (a1 >> (7 * l)) & 127u;
                __global const char *gg = (__global const char *)(grid + (long)idx * 8);
                sumi += dot8_sign(gg, ab + ib * 32 + l * 8, sign8 + (long)sidx * 8);
            }
            bsum += sumi * ls;
        }
        sumf += d * qd[bi] * (float)bsum;
    }
    return 0.125f * sumf;
}

static inline float dot_iq2xs_row(__global const uchar *base, int blocks,
                                  __global const char *aq,
                                  __global const float *qd,
                                  __global const uchar *grid,
                                  __global const char *sign8)
{
    float sumf = 0.0f;
    for (int bi = 0; bi < blocks; ++bi) {
        __global const uchar *blk = base + (long)bi * 74;
        __global const char *ab = aq + bi * 256;
        float d = h2f(blk);
        float bsum = 0.0f;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint sc = blk[66 + ib32];
            float db0 = d * (0.5f + (float)(sc & 0x0fu)) * 0.25f;
            float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                int qo = 2 + 2 * (4 * ib32 + l);
                uint qv = (uint)blk[qo] | ((uint)blk[qo + 1] << 8);
                uint idx = qv & 511u;
                uint sidx = qv >> 9;
                __global const char *gg = (__global const char *)(grid + (long)idx * 8);
                int lsum = dot8_sign(gg, ab + ib32 * 32 + l * 8, sign8 + (long)sidx * 8);
                bsum += (l < 2 ? db0 : db1) * (float)lsum;
            }
        }
        sumf += bsum * qd[bi];
    }
    return sumf;
}

#define PICK8(p0,p1,p2,p3,p4,p5,p6,p7,e) \
    ((e) == 0 ? (p0) : (e) == 1 ? (p1) : (e) == 2 ? (p2) : (e) == 3 ? (p3) : \
     (e) == 4 ? (p4) : (e) == 5 ? (p5) : (e) == 6 ? (p6) : (p7))

__kernel void expert_gate_up_iq1s(
    __global const uchar *g0, __global const uchar *g1, __global const uchar *g2, __global const uchar *g3,
    __global const uchar *g4, __global const uchar *g5, __global const uchar *g6, __global const uchar *g7,
    __global const uchar *u0, __global const uchar *u1, __global const uchar *u2, __global const uchar *u3,
    __global const uchar *u4, __global const uchar *u5, __global const uchar *u6, __global const uchar *u7,
    __global const char *aq, __global const float *qd, __global const short *bs,
    __global float *gy, __global float *uy, __global const uchar *grid,
    const int rows, const int cols)
{
    int row = (int)get_global_id(0);
    int e = (int)get_global_id(1);
    if (row >= rows || e >= 8) return;
    int blocks = cols >> 8;
    __local uchar lgrid[16384];
    int lt = (int)get_local_id(0);
    int ls = (int)get_local_size(0);
    for (int i = lt; i < 16384; i += ls) lgrid[i] = grid[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    __global const uchar *wg = PICK8(g0,g1,g2,g3,g4,g5,g6,g7,e);
    __global const uchar *wu = PICK8(u0,u1,u2,u3,u4,u5,u6,u7,e);
    gy[(long)e * rows + row] = dot_iq1s_row(wg + (long)row * blocks * 50, blocks, aq, qd, bs, lgrid);
    uy[(long)e * rows + row] = dot_iq1s_row(wu + (long)row * blocks * 50, blocks, aq, qd, bs, lgrid);
}

__kernel void expert_gate_up_iq1m(
    __global const uchar *g0, __global const uchar *g1, __global const uchar *g2, __global const uchar *g3,
    __global const uchar *g4, __global const uchar *g5, __global const uchar *g6, __global const uchar *g7,
    __global const uchar *u0, __global const uchar *u1, __global const uchar *u2, __global const uchar *u3,
    __global const uchar *u4, __global const uchar *u5, __global const uchar *u6, __global const uchar *u7,
    __global const char *aq, __global const float *qd, __global const short *bs,
    __global float *gy, __global float *uy, __global const uchar *grid,
    const int rows, const int cols)
{
    int row = (int)get_global_id(0);
    int e = (int)get_global_id(1);
    if (row >= rows || e >= 8) return;
    int blocks = cols >> 8;
    __local uchar lgrid[16384];
    int lt = (int)get_local_id(0);
    int ls = (int)get_local_size(0);
    for (int i = lt; i < 16384; i += ls) lgrid[i] = grid[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    __global const uchar *wg = PICK8(g0,g1,g2,g3,g4,g5,g6,g7,e);
    __global const uchar *wu = PICK8(u0,u1,u2,u3,u4,u5,u6,u7,e);
    gy[(long)e * rows + row] = dot_iq1m_row(wg + (long)row * blocks * 56, blocks, aq, qd, bs, lgrid);
    uy[(long)e * rows + row] = dot_iq1m_row(wu + (long)row * blocks * 56, blocks, aq, qd, bs, lgrid);
}

__kernel void expert_gate_up_iq2xxs(
    __global const uchar *g0, __global const uchar *g1, __global const uchar *g2, __global const uchar *g3,
    __global const uchar *g4, __global const uchar *g5, __global const uchar *g6, __global const uchar *g7,
    __global const uchar *u0, __global const uchar *u1, __global const uchar *u2, __global const uchar *u3,
    __global const uchar *u4, __global const uchar *u5, __global const uchar *u6, __global const uchar *u7,
    __global const char *aq, __global const float *qd, __global const short *bs,
    __global float *gy, __global float *uy, __global const uchar *grid,
    __global const char *sign8, const int rows, const int cols)
{
    int row = (int)get_global_id(0);
    int e = (int)get_global_id(1);
    if (row >= rows || e >= 8) return;
    int blocks = cols >> 8;
    __global const uchar *wg = PICK8(g0,g1,g2,g3,g4,g5,g6,g7,e);
    __global const uchar *wu = PICK8(u0,u1,u2,u3,u4,u5,u6,u7,e);
    gy[(long)e * rows + row] = dot_iq2xxs_row(wg + (long)row * blocks * 66, blocks, aq, qd, grid, sign8);
    uy[(long)e * rows + row] = dot_iq2xxs_row(wu + (long)row * blocks * 66, blocks, aq, qd, grid, sign8);
}

__kernel void expert_down_iq2xxs(
    __global const uchar *w0, __global const uchar *w1, __global const uchar *w2, __global const uchar *w3,
    __global const uchar *w4, __global const uchar *w5, __global const uchar *w6, __global const uchar *w7,
    __global const char *aq_all, __global const float *qd_all, __global const short *bs_all,
    __global float *y, __global const uchar *grid, __global const char *sign8,
    const int rows, const int cols)
{
    int row = (int)get_global_id(0);
    int e = (int)get_global_id(1);
    if (row >= rows || e >= 8) return;
    int blocks = cols >> 8;
    __global const uchar *w = PICK8(w0,w1,w2,w3,w4,w5,w6,w7,e);
    __global const char *aq = aq_all + (long)e * cols;
    __global const float *qd = qd_all + (long)e * blocks;
    y[(long)e * rows + row] = dot_iq2xxs_row(w + (long)row * blocks * 66, blocks, aq, qd, grid, sign8);
}

__kernel void expert_down_iq2xs(
    __global const uchar *w0, __global const uchar *w1, __global const uchar *w2, __global const uchar *w3,
    __global const uchar *w4, __global const uchar *w5, __global const uchar *w6, __global const uchar *w7,
    __global const char *aq_all, __global const float *qd_all, __global const short *bs_all,
    __global float *y, __global const uchar *grid, __global const char *sign8,
    const int rows, const int cols)
{
    int row = (int)get_global_id(0);
    int e = (int)get_global_id(1);
    if (row >= rows || e >= 8) return;
    int blocks = cols >> 8;
    __global const uchar *w = PICK8(w0,w1,w2,w3,w4,w5,w6,w7,e);
    __global const char *aq = aq_all + (long)e * cols;
    __global const float *qd = qd_all + (long)e * blocks;
    y[(long)e * rows + row] = dot_iq2xs_row(w + (long)row * blocks * 74, blocks, aq, qd, grid, sign8);
}

/* SwiGLU + q8_K quant for 8 experts, hidden 512 (2 blocks each).
 * Grid dim 0 = 256 (one workgroup per expert), dim 1 = 8. */
__kernel void expert_swiglu_q8k(
    __global const float *g, __global const float *u,
    __global char *qh, __global float *qdh, __global short *bsh)
{
    int tid = (int)get_global_id(0);
    int e = (int)get_global_id(1);
    if (tid >= 256 || e >= 8) return;
    __local float maxr[256];
    __local float maxvr[256];
    __local int qr[256];
    for (int b = 0; b < 2; ++b) {
        long i = (long)e * 512 + b * 256 + tid;
        float gv = g[i];
        float uv = u[i];
        float x = gv / (1.0f + exp(-gv)) * uv;
        float av = fabs(x);
        maxr[tid] = av;
        maxvr[tid] = x;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride && maxr[tid + stride] > maxr[tid]) {
                maxr[tid] = maxr[tid + stride];
                maxvr[tid] = maxvr[tid + stride];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float amax = maxr[0];
        float maxv = maxvr[0];
        int q = 0;
        float qd = 0.0f;
        if (amax != 0.0f) {
            float iscale = -127.0f / maxv;
            float fval = iscale * x;
            float val = fval + 12582912.0f;
            uint bits = as_uint(val);
            int v = (int)(bits & 0x007fffffu) - 0x00400000;
            if (v > 127) v = 127;
            q = v;
            qd = 1.0f / iscale;
        }
        qr[tid] = q;
        qh[(long)e * 512 + b * 256 + tid] = (char)q;
        if (tid == 0) qdh[(long)e * 2 + b] = qd;
        barrier(CLK_LOCAL_MEM_FENCE);
        if ((tid & 15) == 0) {
            int s = 0;
            for (int k = 0; k < 16; ++k) s += qr[tid + k];
            bsh[((long)e * 2 + b) * 16 + (tid >> 4)] = (short)s;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
