/* Persistent whole-tensor expert kernels for Qwen4 on Adreno OpenCL.
 * One buffer per layer tensor (gate, up, down); selected experts are byte
 * offsets into that buffer. Grid dim 1 is the expert slot, dim 0 the row.
 */
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable

static inline float hbits(ushort u) { return (float)as_half(u); }
static inline float h2f(const __global uchar *p)
{
    return hbits((ushort)p[0] | ((ushort)p[1] << 8));
}
static inline uint ld16(const __global uchar *p)
{
    return (uint)p[0] | ((uint)p[1] << 8);
}
static inline uint ld32(const __global uchar *p)
{
    return (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) | ((uint)p[3] << 24);
}
static inline uint ld32a(const __global uchar *p) { return *(__global const uint *)p; }
static inline int dot4_ss(uint w, uint a) { return dot_4x8packed_ss_int(w, a); }
static inline int dot8_ss_l(const __local char *g, const __global char *a)
{
    uint g0 = *(__local const uint *)g;
    uint g1 = *(__local const uint *)(g + 4);
    return dot4_ss(g0, ld32a(a)) + dot4_ss(g1, ld32a(a + 4));
}
static inline int dot8_s(const __global char *g, const __global char *a)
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
                                 __global const char *aq, __global const float *qd,
                                 __global const short *bs, const __local uchar *grid)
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
                uint idx = ((q4 >> (8 * l)) & 255u) | (((qh >> (3 * l)) & 7u) << 8);
                __local const char *gg = (__local const char *)(grid + (long)idx * 8);
                lsum += dot8_ss_l(gg, ab + ib * 32 + l * 8);
            }
            sumi += ls * lsum;
            sumi1 += ls * delta * ((int)bb[2 * ib] + (int)bb[2 * ib + 1]);
        }
        sumf += d * qd[bi] * ((float)sumi + 0.125f * (float)sumi1);
    }
    return sumf;
}

static inline float dot_iq1m_row(__global const uchar *base, int blocks,
                                 __global const char *aq, __global const float *qd,
                                 __global const short *bs, const __local uchar *grid)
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
            int qob = 4 * ib, qhb = 2 * ib;
            uint qh0 = blk[32 + qhb], qh1 = blk[32 + qhb + 1];
            uint idxs[4] = {
                (uint)blk[qob] | ((qh0 << 8) & 0x700u),
                (uint)blk[qob + 1] | ((qh0 << 4) & 0x700u),
                (uint)blk[qob + 2] | ((qh1 << 8) & 0x700u),
                (uint)blk[qob + 3] | ((qh1 << 4) & 0x700u)
            };
            float dl[4] = {dl1, dl1, dl2, dl2};
            int delta[4] = {
                (qh0 & 8u) ? -1 : 1, (qh0 & 0x80u) ? -1 : 1,
                (qh1 & 8u) ? -1 : 1, (qh1 & 0x80u) ? -1 : 1
            };
            int bsv = (int)bb[2 * ib] + (int)bb[2 * ib + 1];
            for (int l = 0; l < 4; ++l) {
                __local const char *gg = (__local const char *)(grid + (long)idxs[l] * 8);
                int lsum = dot8_ss_l(gg, ab + ib * 32 + l * 8);
                bsum += dl[l] * ((float)lsum + (float)delta[l] * 0.125f * (float)bsv);
            }
        }
        sumf += bsum * qd[bi];
    }
    return sumf;
}

static inline float dot_iq2xxs_row(__global const uchar *base, int blocks,
                                   __global const char *aq, __global const float *qd,
                                   __global const uchar *grid, __global const char *sign8)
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
                                  __global const char *aq, __global const float *qd,
                                  __global const uchar *grid, __global const char *sign8)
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
                uint idx = qv & 511u, sidx = qv >> 9;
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

#define GU_ARGS \
    __global const uchar *wg_base, __global const uchar *wu_base, \
    const uint go0, const uint go1, const uint go2, const uint go3, \
    const uint go4, const uint go5, const uint go6, const uint go7, \
    const uint uo0, const uint uo1, const uint uo2, const uint uo3, \
    const uint uo4, const uint uo5, const uint uo6, const uint uo7, \
    __global const char *aq, __global const float *qd, __global const short *bs, \
    __global float *gy, __global float *uy, __global const uchar *grid

__kernel void expert_gate_up_iq1s(GU_ARGS, const int rows, const int cols)
{
    int row = (int)get_global_id(0), e = (int)get_global_id(1);
    if (row >= rows || e >= 8) return;
    int blocks = cols >> 8;
    __local uchar lgrid[16384];
    int lt = (int)get_local_id(0), ls = (int)get_local_size(0);
    for (int i = lt; i < 16384; i += ls) lgrid[i] = grid[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    uint go = PICK8(go0,go1,go2,go3,go4,go5,go6,go7,e);
    uint uo = PICK8(uo0,uo1,uo2,uo3,uo4,uo5,uo6,uo7,e);
    gy[(long)e * rows + row] = dot_iq1s_row(wg_base + (long)go + (long)row * blocks * 50, blocks, aq, qd, bs, lgrid);
    uy[(long)e * rows + row] = dot_iq1s_row(wu_base + (long)uo + (long)row * blocks * 50, blocks, aq, qd, bs, lgrid);
}

__kernel void expert_gate_up_iq1m(GU_ARGS, const int rows, const int cols)
{
    int row = (int)get_global_id(0), e = (int)get_global_id(1);
    if (row >= rows || e >= 8) return;
    int blocks = cols >> 8;
    __local uchar lgrid[16384];
    int lt = (int)get_local_id(0), ls = (int)get_local_size(0);
    for (int i = lt; i < 16384; i += ls) lgrid[i] = grid[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    uint go = PICK8(go0,go1,go2,go3,go4,go5,go6,go7,e);
    uint uo = PICK8(uo0,uo1,uo2,uo3,uo4,uo5,uo6,uo7,e);
    gy[(long)e * rows + row] = dot_iq1m_row(wg_base + (long)go + (long)row * blocks * 56, blocks, aq, qd, bs, lgrid);
    uy[(long)e * rows + row] = dot_iq1m_row(wu_base + (long)uo + (long)row * blocks * 56, blocks, aq, qd, bs, lgrid);
}

__kernel void expert_gate_up_iq2xxs(GU_ARGS, __global const char *sign8,
                                    const int rows, const int cols)
{
    int row = (int)get_global_id(0), e = (int)get_global_id(1);
    if (row >= rows || e >= 8) return;
    int blocks = cols >> 8;
    uint go = PICK8(go0,go1,go2,go3,go4,go5,go6,go7,e);
    uint uo = PICK8(uo0,uo1,uo2,uo3,uo4,uo5,uo6,uo7,e);
    gy[(long)e * rows + row] = dot_iq2xxs_row(wg_base + (long)go + (long)row * blocks * 66, blocks, aq, qd, grid, sign8);
    uy[(long)e * rows + row] = dot_iq2xxs_row(wu_base + (long)uo + (long)row * blocks * 66, blocks, aq, qd, grid, sign8);
}

__kernel void expert_down_iq2xxs(
    __global const uchar *wd_base,
    const uint do0, const uint do1, const uint do2, const uint do3,
    const uint do4, const uint do5, const uint do6, const uint do7,
    __global const char *aq_all, __global const float *qd_all, __global const short *bs_all,
    __global float *y, __global const uchar *grid, __global const char *sign8,
    const int rows, const int cols)
{
    int row = (int)get_global_id(0), e = (int)get_global_id(1);
    if (row >= rows || e >= 8) return;
    int blocks = cols >> 8;
    uint dofs = PICK8(do0,do1,do2,do3,do4,do5,do6,do7,e);
    y[(long)e * rows + row] = dot_iq2xxs_row(wd_base + (long)dofs + (long)row * blocks * 66,
                                             blocks, aq_all + (long)e * cols, qd_all + (long)e * blocks, grid, sign8);
}

__kernel void expert_down_iq2xs(
    __global const uchar *wd_base,
    const uint do0, const uint do1, const uint do2, const uint do3,
    const uint do4, const uint do5, const uint do6, const uint do7,
    __global const char *aq_all, __global const float *qd_all, __global const short *bs_all,
    __global float *y, __global const uchar *grid, __global const char *sign8,
    const int rows, const int cols)
{
    int row = (int)get_global_id(0), e = (int)get_global_id(1);
    if (row >= rows || e >= 8) return;
    int blocks = cols >> 8;
    uint dofs = PICK8(do0,do1,do2,do3,do4,do5,do6,do7,e);
    y[(long)e * rows + row] = dot_iq2xs_row(wd_base + (long)dofs + (long)row * blocks * 74,
                                            blocks, aq_all + (long)e * cols, qd_all + (long)e * blocks, grid, sign8);
}

__kernel void expert_swiglu_q8k(
    __global const float *g, __global const float *u,
    __global char *qh, __global float *qdh, __global short *bsh)
{
    int tid = (int)get_global_id(0), e = (int)get_global_id(1);
    if (tid >= 256 || e >= 8) return;
    __local float maxr[256], maxvr[256];
    __local int qr[256];
    for (int b = 0; b < 2; ++b) {
        long i = (long)e * 512 + b * 256 + tid;
        float gv = g[i], uv = u[i];
        float x = gv / (1.0f + exp(-gv)) * uv;
        maxr[tid] = fabs(x); maxvr[tid] = x;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride && maxr[tid + stride] > maxr[tid]) {
                maxr[tid] = maxr[tid + stride]; maxvr[tid] = maxvr[tid + stride];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float amax = maxr[0], maxv = maxvr[0];
        int q = 0; float qd = 0.0f;
        if (amax != 0.0f) {
            float iscale = -127.0f / maxv;
            float fval = iscale * x;
            uint bits = as_uint(fval + 12582912.0f);
            int v = (int)(bits & 0x007fffffu) - 0x00400000;
            if (v > 127) v = 127;
            q = v; qd = 1.0f / iscale;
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
/* ---- Grouped-token expert kernels for prefill ----------------------------
 * One launch handles all selected expert groups whose token count is at least
 * the threshold. Grid z selects the group, y the token inside the group.
 */
#define GRP_GU_HEAD \
    __global const uchar *wg_base, __global const uchar *wu_base, \
    __global const uint *goff, __global const uint *uoff, \
    __global const uint *gstart, __global const uint *gcnt, \
    __global const ushort *tokmap, \
    __global const char *aq_all, __global const float *qd_all, __global const short *bs_all, \
    __global float *gy, __global float *uy, __global const uchar *grid

__kernel void expert_group_gate_up_iq1s(GRP_GU_HEAD, const int maxcnt)
{
    int row = (int)get_global_id(0), ti = (int)get_global_id(1), g = (int)get_global_id(2);
    int cnt = (int)gcnt[g];
    if (row >= 512 || ti >= maxcnt || ti >= cnt) return;
    __local uchar lgrid[16384];
    int lt = (int)get_local_id(0), ls = (int)get_local_size(0);
    for (int i = lt; i < 16384; i += ls) lgrid[i] = grid[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    uint p = gstart[g] + (uint)ti;
    uint tok = (uint)tokmap[p];
    int blocks = 8;
    __global const char *ab = aq_all + (long)tok * 2048;
    __global const float *db = qd_all + (long)tok * 8;
    __global const short *bb = bs_all + (long)tok * 128;
    gy[(long)p * 512 + row] = dot_iq1s_row(wg_base + (long)goff[g] + (long)row * 8 * 50, blocks, ab, db, bb, lgrid);
    uy[(long)p * 512 + row] = dot_iq1s_row(wu_base + (long)uoff[g] + (long)row * 8 * 50, blocks, ab, db, bb, lgrid);
}

__kernel void expert_group_gate_up_iq1m(GRP_GU_HEAD, const int maxcnt)
{
    int row = (int)get_global_id(0), ti = (int)get_global_id(1), g = (int)get_global_id(2);
    int cnt = (int)gcnt[g];
    if (row >= 512 || ti >= maxcnt || ti >= cnt) return;
    __local uchar lgrid[16384];
    int lt = (int)get_local_id(0), ls = (int)get_local_size(0);
    for (int i = lt; i < 16384; i += ls) lgrid[i] = grid[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    uint p = gstart[g] + (uint)ti;
    uint tok = (uint)tokmap[p];
    int blocks = 8;
    __global const char *ab = aq_all + (long)tok * 2048;
    __global const float *db = qd_all + (long)tok * 8;
    __global const short *bb = bs_all + (long)tok * 128;
    gy[(long)p * 512 + row] = dot_iq1m_row(wg_base + (long)goff[g] + (long)row * 8 * 56, blocks, ab, db, bb, lgrid);
    uy[(long)p * 512 + row] = dot_iq1m_row(wu_base + (long)uoff[g] + (long)row * 8 * 56, blocks, ab, db, bb, lgrid);
}

__kernel void expert_group_gate_up_iq2xxs(GRP_GU_HEAD, __global const char *sign8, const int maxcnt)
{
    int row = (int)get_global_id(0), ti = (int)get_global_id(1), g = (int)get_global_id(2);
    int cnt = (int)gcnt[g];
    if (row >= 512 || ti >= maxcnt || ti >= cnt) return;
    uint p = gstart[g] + (uint)ti;
    uint tok = (uint)tokmap[p];
    int blocks = 8;
    __global const char *ab = aq_all + (long)tok * 2048;
    __global const float *db = qd_all + (long)tok * 8;
    __global const short *bb = bs_all + (long)tok * 128;
    gy[(long)p * 512 + row] = dot_iq2xxs_row(wg_base + (long)goff[g] + (long)row * 8 * 66, blocks, ab, db, grid, sign8);
    uy[(long)p * 512 + row] = dot_iq2xxs_row(wu_base + (long)uoff[g] + (long)row * 8 * 66, blocks, ab, db, grid, sign8);
}

__kernel void expert_group_swiglu_q8k(
    __global const float *g, __global const float *u,
    __global char *qh, __global float *qdh, __global short *bsh,
    const int ntoks)
{
    int tid = (int)get_global_id(0), p = (int)get_global_id(1);
    if (tid >= 256 || p >= ntoks) return;
    __local float maxr[256], maxvr[256];
    __local int qr[256];
    for (int b = 0; b < 2; ++b) {
        long i = (long)p * 512 + b * 256 + tid;
        float gv = g[i], uv = u[i];
        float x = gv / (1.0f + exp(-gv)) * uv;
        maxr[tid] = fabs(x); maxvr[tid] = x;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride && maxr[tid + stride] > maxr[tid]) {
                maxr[tid] = maxr[tid + stride]; maxvr[tid] = maxvr[tid + stride];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float amax = maxr[0], maxv = maxvr[0];
        int q = 0; float qd = 0.0f;
        if (amax != 0.0f) {
            float iscale = -127.0f / maxv;
            float fval = iscale * x;
            uint bits = as_uint(fval + 12582912.0f);
            int v = (int)(bits & 0x007fffffu) - 0x00400000;
            if (v > 127) v = 127;
            q = v; qd = 1.0f / iscale;
        }
        qr[tid] = q;
        qh[(long)p * 512 + b * 256 + tid] = (char)q;
        if (tid == 0) qdh[(long)p * 2 + b] = qd;
        barrier(CLK_LOCAL_MEM_FENCE);
        if ((tid & 15) == 0) {
            int s = 0;
            for (int k = 0; k < 16; ++k) s += qr[tid + k];
            bsh[((long)p * 2 + b) * 16 + (tid >> 4)] = (short)s;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel void expert_group_down_iq2xxs(
    __global const uchar *wd_base, __global const uint *doff,
    __global const uint *gstart, __global const uint *gcnt,
    __global const char *hq8, __global const float *hqd, __global const short *hbs,
    __global float *y, __global const uchar *grid, __global const char *sign8,
    const int maxcnt)
{
    int row = (int)get_global_id(0), ti = (int)get_global_id(1), g = (int)get_global_id(2);
    int cnt = (int)gcnt[g];
    if (row >= 2048 || ti >= maxcnt || ti >= cnt) return;
    uint p = gstart[g] + (uint)ti;
    int blocks = 2;
    y[(long)p * 2048 + row] = dot_iq2xxs_row(wd_base + (long)doff[g] + (long)row * 2 * 66,
                                             blocks, hq8 + (long)p * 512, hqd + (long)p * 2,
                                             grid, sign8);
}

__kernel void expert_group_down_iq2xs(
    __global const uchar *wd_base, __global const uint *doff,
    __global const uint *gstart, __global const uint *gcnt,
    __global const char *hq8, __global const float *hqd, __global const short *hbs,
    __global float *y, __global const uchar *grid, __global const char *sign8,
    const int maxcnt)
{
    int row = (int)get_global_id(0), ti = (int)get_global_id(1), g = (int)get_global_id(2);
    int cnt = (int)gcnt[g];
    if (row >= 2048 || ti >= maxcnt || ti >= cnt) return;
    uint p = gstart[g] + (uint)ti;
    int blocks = 2;
    y[(long)p * 2048 + row] = dot_iq2xs_row(wd_base + (long)doff[g] + (long)row * 2 * 74,
                                            blocks, hq8 + (long)p * 512, hqd + (long)p * 2,
                                            grid, sign8);
}
/* Row4 kernels: reuse each weight block across 4 group tokens. */
static inline float dot_iq1s_row4(__global const uchar *base, int blocks,
                                  __global const char *aq_all, __global const float *qd_all,
                                  __global const short *bs_all,
                                  int t0, int t1, int t2, int t3,
                                  int aqs, int qds, int bss,
                                  __local const uchar *grid, float out[4])
{
    float sumf[4] = {0,0,0,0};
    int ts[4] = {t0,t1,t2,t3};
    for (int bi = 0; bi < blocks; ++bi) {
        __global const uchar *blk = base + (long)bi * 50;
        float d = h2f(blk);
        int sumi[4] = {0,0,0,0}, sumi1[4] = {0,0,0,0};
        for (int ib = 0; ib < 8; ++ib) {
            uint qh = ld16(blk + 34 + 2 * ib);
            int ls = (int)(2u * ((qh >> 12) & 7u) + 1u);
            int delta = (qh & 0x8000u) ? -1 : 1;
            uint q4 = ld32(blk + 2 + 4 * ib);
            int lsum[4] = {0,0,0,0};
            int bsv[4];
            for (int t = 0; t < 4; ++t) {
                __global const short *bb = bs_all + (long)ts[t] * bss + bi * 16;
                bsv[t] = (int)bb[2 * ib] + (int)bb[2 * ib + 1];
            }
            for (int l = 0; l < 4; ++l) {
                uint idx = ((q4 >> (8 * l)) & 255u) | (((qh >> (3 * l)) & 7u) << 8);
                __local const char *gg = (__local const char *)(grid + (long)idx * 8);
                for (int t = 0; t < 4; ++t) {
                    __global const char *ab = aq_all + (long)ts[t] * aqs + bi * 256;
                    lsum[t] += dot8_ss_l(gg, ab + ib * 32 + l * 8);
                }
            }
            for (int t = 0; t < 4; ++t) {
                sumi[t] += ls * lsum[t];
                sumi1[t] += ls * delta * bsv[t];
            }
        }
        for (int t = 0; t < 4; ++t) {
            __global const float *db = qd_all + (long)ts[t] * qds + bi;
            sumf[t] += d * *db * ((float)sumi[t] + 0.125f * (float)sumi1[t]);
        }
    }
    for (int t = 0; t < 4; ++t) out[t] = sumf[t];
}

static inline float dot_iq2xxs_row4(__global const uchar *base, int blocks,
                                    __global const char *aq_all, __global const float *qd_all,
                                    int t0, int t1, int t2, int t3,
                                    int aqs, int qds,
                                    __global const uchar *grid, __global const char *sign8,
                                    float out[4])
{
    float sumf[4] = {0,0,0,0};
    int ts[4] = {t0,t1,t2,t3};
    for (int bi = 0; bi < blocks; ++bi) {
        __global const uchar *blk = base + (long)bi * 66;
        float d = h2f(blk);
        int bsum[4] = {0,0,0,0};
        for (int ib = 0; ib < 8; ++ib) {
            int qo = 2 + 8 * ib;
            uint a0 = ld32(blk + qo);
            uint a1 = ld32(blk + qo + 4);
            int ls = (int)(2u * (a1 >> 28) + 1u);
            int sumi[4] = {0,0,0,0};
            for (int l = 0; l < 4; ++l) {
                uint idx = (a0 >> (8 * l)) & 255u;
                uint sidx = (a1 >> (7 * l)) & 127u;
                __global const char *gg = (__global const char *)(grid + (long)idx * 8);
                __global const char *sg = sign8 + (long)sidx * 8;
                for (int t = 0; t < 4; ++t) {
                    __global const char *ab = aq_all + (long)ts[t] * aqs + bi * 256;
                    sumi[t] += dot8_sign(gg, ab + ib * 32 + l * 8, sg);
                }
            }
            for (int t = 0; t < 4; ++t) bsum[t] += sumi[t] * ls;
        }
        for (int t = 0; t < 4; ++t) {
            __global const float *db = qd_all + (long)ts[t] * qds + bi;
            sumf[t] += d * *db * (float)bsum[t];
        }
    }
    for (int t = 0; t < 4; ++t) out[t] = 0.125f * sumf[t];
}

static inline float dot_iq2xs_row4(__global const uchar *base, int blocks,
                                   __global const char *aq_all, __global const float *qd_all,
                                   int t0, int t1, int t2, int t3,
                                   int aqs, int qds,
                                   __global const uchar *grid, __global const char *sign8,
                                   float out[4])
{
    float sumf[4] = {0,0,0,0};
    int ts[4] = {t0,t1,t2,t3};
    for (int bi = 0; bi < blocks; ++bi) {
        __global const uchar *blk = base + (long)bi * 74;
        float d = h2f(blk);
        float bsum[4] = {0,0,0,0};
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint sc = blk[66 + ib32];
            float db0 = d * (0.5f + (float)(sc & 0x0fu)) * 0.25f;
            float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                int qo = 2 + 2 * (4 * ib32 + l);
                uint qv = (uint)blk[qo] | ((uint)blk[qo + 1] << 8);
                uint idx = qv & 511u, sidx = qv >> 9;
                __global const char *gg = (__global const char *)(grid + (long)idx * 8);
                __global const char *sg = sign8 + (long)sidx * 8;
                for (int t = 0; t < 4; ++t) {
                    __global const char *ab = aq_all + (long)ts[t] * aqs + bi * 256;
                    int lsum = dot8_sign(gg, ab + ib32 * 32 + l * 8, sg);
                    bsum[t] += (l < 2 ? db0 : db1) * (float)lsum;
                }
            }
        }
        for (int t = 0; t < 4; ++t) {
            __global const float *db = qd_all + (long)ts[t] * qds + bi;
            sumf[t] += bsum[t] * *db;
        }
    }
    for (int t = 0; t < 4; ++t) out[t] = sumf[t];
}

#define G4_ARGS \
    __global const uchar *wg_base, __global const uchar *wu_base, \
    __global const uint *goff, __global const uint *uoff, \
    __global const uint *gstart, __global const uint *gcnt, \
    __global const ushort *tokmap, \
    __global const char *aq_all, __global const float *qd_all, __global const short *bs_all, \
    __global float *gy, __global float *uy, __global const uchar *grid

__kernel void expert_group4_gate_up_iq1s(G4_ARGS, const int maxchunks)
{
    int row = (int)get_global_id(0), ch = (int)get_global_id(1), g = (int)get_global_id(2);
    int cnt = (int)gcnt[g];
    if (row >= 512 || ch >= maxchunks || ch * 4 >= cnt) return;
    __local uchar lgrid[16384];
    int lt = (int)get_local_id(0), ls = (int)get_local_size(0);
    for (int i = lt; i < 16384; i += ls) lgrid[i] = grid[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    uint p0 = gstart[g] + (uint)ch * 4u;
    int n = cnt - ch * 4; if (n > 4) n = 4;
    int ts[4];
    for (int t = 0; t < 4; ++t) ts[t] = (int)tokmap[p0 + (t < n ? t : n - 1)];
    float go[4], uo[4];
    dot_iq1s_row4(wg_base + (long)goff[g] + (long)row * 8 * 50, 8, aq_all, qd_all, bs_all,
                  ts[0], ts[1], ts[2], ts[3], 2048, 8, 128, lgrid, go);
    dot_iq1s_row4(wu_base + (long)uoff[g] + (long)row * 8 * 50, 8, aq_all, qd_all, bs_all,
                  ts[0], ts[1], ts[2], ts[3], 2048, 8, 128, lgrid, uo);
    for (int t = 0; t < n; ++t) {
        gy[(long)(p0 + (uint)t) * 512 + row] = go[t];
        uy[(long)(p0 + (uint)t) * 512 + row] = uo[t];
    }
}

__kernel void expert_group4_gate_up_iq1m(GRP_GU_HEAD, const int maxchunks)
{
    int row = (int)get_global_id(0), ti = (int)get_global_id(1), g = (int)get_global_id(2);
    int cnt = (int)gcnt[g];
    if (row >= 512 || ti >= cnt) return;
    __local uchar lgrid[16384];
    int lt = (int)get_local_id(0), ls = (int)get_local_size(0);
    for (int i = lt; i < 16384; i += ls) lgrid[i] = grid[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    uint p = gstart[g] + (uint)ti;
    uint tok = (uint)tokmap[p];
    int blocks = 8;
    __global const char *ab = aq_all + (long)tok * 2048;
    __global const float *db = qd_all + (long)tok * 8;
    __global const short *bb = bs_all + (long)tok * 128;
    gy[(long)p * 512 + row] = dot_iq1m_row(wg_base + (long)goff[g] + (long)row * 8 * 56, blocks, ab, db, bb, lgrid);
    uy[(long)p * 512 + row] = dot_iq1m_row(wu_base + (long)uoff[g] + (long)row * 8 * 56, blocks, ab, db, bb, lgrid);
}

__kernel void expert_group4_gate_up_iq2xxs(G4_ARGS, __global const char *sign8, const int maxchunks)
{
    int row = (int)get_global_id(0), ch = (int)get_global_id(1), g = (int)get_global_id(2);
    int cnt = (int)gcnt[g];
    if (row >= 512 || ch >= maxchunks || ch * 4 >= cnt) return;
    uint p0 = gstart[g] + (uint)ch * 4u;
    int n = cnt - ch * 4; if (n > 4) n = 4;
    int ts[4];
    for (int t = 0; t < 4; ++t) ts[t] = (int)tokmap[p0 + (t < n ? t : n - 1)];
    float go[4], uo[4];
    dot_iq2xxs_row4(wg_base + (long)goff[g] + (long)row * 8 * 66, 8, aq_all, qd_all,
                    ts[0], ts[1], ts[2], ts[3], 2048, 8, grid, sign8, go);
    dot_iq2xxs_row4(wu_base + (long)uoff[g] + (long)row * 8 * 66, 8, aq_all, qd_all,
                    ts[0], ts[1], ts[2], ts[3], 2048, 8, grid, sign8, uo);
    for (int t = 0; t < n; ++t) {
        gy[(long)(p0 + (uint)t) * 512 + row] = go[t];
        uy[(long)(p0 + (uint)t) * 512 + row] = uo[t];
    }
}

#define GD4_ARGS \
    __global const uchar *wd_base, __global const uint *doff, \
    __global const uint *gstart, __global const uint *gcnt, \
    __global const char *hq8, __global const float *hqd, __global const short *hbs, \
    __global float *y, __global const uchar *grid, __global const char *sign8

__kernel void expert_group4_down_iq2xxs(GD4_ARGS, const int maxchunks)
{
    int row = (int)get_global_id(0), ch = (int)get_global_id(1), g = (int)get_global_id(2);
    int cnt = (int)gcnt[g];
    if (row >= 2048 || ch >= maxchunks || ch * 4 >= cnt) return;
    uint p0 = gstart[g] + (uint)ch * 4u;
    int n = cnt - ch * 4; if (n > 4) n = 4;
    int ts[4];
    for (int t = 0; t < 4; ++t) ts[t] = (int)(p0 + (uint)(t < n ? t : n - 1));
    float vo[4];
    dot_iq2xxs_row4(wd_base + (long)doff[g] + (long)row * 2 * 66, 2, hq8, hqd,
                    ts[0], ts[1], ts[2], ts[3], 512, 2, grid, sign8, vo);
    for (int t = 0; t < n; ++t) y[(long)(p0 + (uint)t) * 2048 + row] = vo[t];
}

__kernel void expert_group4_down_iq2xs(GD4_ARGS, const int maxchunks)
{
    int row = (int)get_global_id(0), ch = (int)get_global_id(1), g = (int)get_global_id(2);
    int cnt = (int)gcnt[g];
    if (row >= 2048 || ch >= maxchunks || ch * 4 >= cnt) return;
    uint p0 = gstart[g] + (uint)ch * 4u;
    int n = cnt - ch * 4; if (n > 4) n = 4;
    int ts[4];
    for (int t = 0; t < 4; ++t) ts[t] = (int)(p0 + (uint)(t < n ? t : n - 1));
    float vo[4];
    dot_iq2xs_row4(wd_base + (long)doff[g] + (long)row * 2 * 74, 2, hq8, hqd,
                   ts[0], ts[1], ts[2], ts[3], 512, 2, grid, sign8, vo);
    for (int t = 0; t < n; ++t) y[(long)(p0 + (uint)t) * 2048 + row] = vo[t];
}
/* Flattened chunk kernels: no per-group max padding. */
static inline float dot_iq1m_row4(__global const uchar *base, int blocks,
                                  __global const char *aq_all, __global const float *qd_all,
                                  __global const short *bs_all,
                                  int t0, int t1, int t2, int t3,
                                  int aqs, int qds, int bss,
                                  __local const uchar *grid, float out[4])
{
    float sumf[4] = {0,0,0,0};
    int ts[4] = {t0,t1,t2,t3};
    for (int bi = 0; bi < blocks; ++bi) {
        __global const uchar *blk = base + (long)bi * 56;
        uint s0 = (uint)blk[48] | ((uint)blk[49] << 8);
        uint s1 = (uint)blk[50] | ((uint)blk[51] << 8);
        uint s2 = (uint)blk[52] | ((uint)blk[53] << 8);
        uint s3 = (uint)blk[54] | ((uint)blk[55] << 8);
        uint scale_bits = (s0 >> 12) | ((s1 >> 8) & 0x00f0u) | ((s2 >> 4) & 0x0f00u) | (s3 & 0xf000u);
        float d = hbits((ushort)scale_bits);
        uint sc[4] = {s0, s1, s2, s3};
        float bsum[4] = {0,0,0,0};
        for (int ib = 0; ib < 8; ++ib) {
            uint s16 = sc[ib / 2];
            uint sh = 6u * (uint)(ib % 2);
            float dl1 = d * (float)(int)(2u * ((s16 >> sh) & 7u) + 1u);
            float dl2 = d * (float)(int)(2u * ((s16 >> (sh + 3u)) & 7u) + 1u);
            int qob = 4 * ib, qhb = 2 * ib;
            uint qh0 = blk[32 + qhb], qh1 = blk[32 + qhb + 1];
            uint idxs[4] = {
                (uint)blk[qob] | ((qh0 << 8) & 0x700u),
                (uint)blk[qob + 1] | ((qh0 << 4) & 0x700u),
                (uint)blk[qob + 2] | ((qh1 << 8) & 0x700u),
                (uint)blk[qob + 3] | ((qh1 << 4) & 0x700u)
            };
            float dl[4] = {dl1, dl1, dl2, dl2};
            int delta[4] = {
                (qh0 & 8u) ? -1 : 1, (qh0 & 0x80u) ? -1 : 1,
                (qh1 & 8u) ? -1 : 1, (qh1 & 0x80u) ? -1 : 1
            };
            int bsv[4];
            for (int t = 0; t < 4; ++t) {
                __global const short *bb = bs_all + (long)ts[t] * bss + bi * 16;
                bsv[t] = (int)bb[2 * ib] + (int)bb[2 * ib + 1];
            }
            for (int l = 0; l < 4; ++l) {
                __local const char *gg = (__local const char *)(grid + (long)idxs[l] * 8);
                for (int t = 0; t < 4; ++t) {
                    __global const char *ab = aq_all + (long)ts[t] * aqs + bi * 256;
                    int lsum = dot8_ss_l(gg, ab + ib * 32 + l * 8);
                    bsum[t] += dl[l] * ((float)lsum + (float)delta[l] * 0.125f * (float)bsv[t]);
                }
            }
        }
        for (int t = 0; t < 4; ++t) {
            __global const float *db = qd_all + (long)ts[t] * qds + bi;
            sumf[t] += bsum[t] * *db;
        }
    }
    for (int t = 0; t < 4; ++t) out[t] = sumf[t];
}

#define G42_ARGS \
    __global const uchar *wg_base, __global const uchar *wu_base, \
    __global const uint *goff, __global const uint *uoff, \
    __global const uint *ctok, __global const uint *cn, __global const uint *cpos, \
    __global const char *aq_all, __global const float *qd_all, __global const short *bs_all, \
    __global float *gy, __global float *uy, __global const uchar *grid

__kernel void expert_g4v2_gate_up_iq1s(G42_ARGS)
{
    int row = (int)get_global_id(0), ch = (int)get_global_id(1);
    __local uchar lgrid[16384];
    int lt = (int)get_local_id(0), ls = (int)get_local_size(0);
    for (int i = lt; i < 16384; i += ls) lgrid[i] = grid[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    __global const uint *ct = ctok + (long)ch * 4;
    uint p0 = cpos[ch];
    int n = (int)cn[ch];
    float go[4], uo[4];
    dot_iq1s_row4(wg_base + (long)goff[ch] + (long)row * 8 * 50, 8, aq_all, qd_all, bs_all,
                  (int)ct[0], (int)ct[1], (int)ct[2], (int)ct[3], 2048, 8, 128, lgrid, go);
    dot_iq1s_row4(wu_base + (long)uoff[ch] + (long)row * 8 * 50, 8, aq_all, qd_all, bs_all,
                  (int)ct[0], (int)ct[1], (int)ct[2], (int)ct[3], 2048, 8, 128, lgrid, uo);
    for (int t = 0; t < n; ++t) {
        gy[(long)(p0 + (uint)t) * 512 + row] = go[t];
        uy[(long)(p0 + (uint)t) * 512 + row] = uo[t];
    }
}

__kernel void expert_g4v2_gate_up_iq1m(G42_ARGS)
{
    int row = (int)get_global_id(0), ch = (int)get_global_id(1);
    __local uchar lgrid[16384];
    int lt = (int)get_local_id(0), ls = (int)get_local_size(0);
    for (int i = lt; i < 16384; i += ls) lgrid[i] = grid[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    __global const uint *ct = ctok + (long)ch * 4;
    uint p0 = cpos[ch];
    int n = (int)cn[ch];
    float go[4], uo[4];
    dot_iq1m_row4(wg_base + (long)goff[ch] + (long)row * 8 * 56, 8, aq_all, qd_all, bs_all,
                  (int)ct[0], (int)ct[1], (int)ct[2], (int)ct[3], 2048, 8, 128, lgrid, go);
    dot_iq1m_row4(wu_base + (long)uoff[ch] + (long)row * 8 * 56, 8, aq_all, qd_all, bs_all,
                  (int)ct[0], (int)ct[1], (int)ct[2], (int)ct[3], 2048, 8, 128, lgrid, uo);
    for (int t = 0; t < n; ++t) {
        gy[(long)(p0 + (uint)t) * 512 + row] = go[t];
        uy[(long)(p0 + (uint)t) * 512 + row] = uo[t];
    }
}

__kernel void expert_g4v2_gate_up_iq2xxs(G42_ARGS, __global const char *sign8)
{
    int row = (int)get_global_id(0), ch = (int)get_global_id(1);
    __global const uint *ct = ctok + (long)ch * 4;
    uint p0 = cpos[ch];
    int n = (int)cn[ch];
    float go[4], uo[4];
    dot_iq2xxs_row4(wg_base + (long)goff[ch] + (long)row * 8 * 66, 8, aq_all, qd_all,
                    (int)ct[0], (int)ct[1], (int)ct[2], (int)ct[3], 2048, 8, grid, sign8, go);
    dot_iq2xxs_row4(wu_base + (long)uoff[ch] + (long)row * 8 * 66, 8, aq_all, qd_all,
                    (int)ct[0], (int)ct[1], (int)ct[2], (int)ct[3], 2048, 8, grid, sign8, uo);
    for (int t = 0; t < n; ++t) {
        gy[(long)(p0 + (uint)t) * 512 + row] = go[t];
        uy[(long)(p0 + (uint)t) * 512 + row] = uo[t];
    }
}

#define GD42_ARGS \
    __global const uchar *wd_base, __global const uint *doff, \
    __global const uint *cn, __global const uint *cpos, \
    __global const char *hq8, __global const float *hqd, __global const short *hbs, \
    __global float *y, __global const uchar *grid, __global const char *sign8

__kernel void expert_g4v2_down_iq2xxs(GD42_ARGS)
{
    int row = (int)get_global_id(0), ch = (int)get_global_id(1);
    uint p0 = cpos[ch];
    int n = (int)cn[ch];
    float vo[4];
    dot_iq2xxs_row4(wd_base + (long)doff[ch] + (long)row * 2 * 66, 2, hq8, hqd,
                    (int)p0, (int)(p0 + (n > 1 ? 1u : 0u)),
                    (int)(p0 + (n > 2 ? 2u : (n > 1 ? 1u : 0u))),
                    (int)(p0 + (n > 3 ? 3u : (n > 1 ? n - 1u : 0u))),
                    512, 2, grid, sign8, vo);
    for (int t = 0; t < n; ++t) y[(long)(p0 + (uint)t) * 2048 + row] = vo[t];
}

__kernel void expert_g4v2_down_iq2xs(GD42_ARGS)
{
    int row = (int)get_global_id(0), ch = (int)get_global_id(1);
    uint p0 = cpos[ch];
    int n = (int)cn[ch];
    float vo[4];
    dot_iq2xs_row4(wd_base + (long)doff[ch] + (long)row * 2 * 74, 2, hq8, hqd,
                   (int)p0, (int)(p0 + (n > 1 ? 1u : 0u)),
                   (int)(p0 + (n > 2 ? 2u : (n > 1 ? 1u : 0u))),
                   (int)(p0 + (n > 3 ? 3u : (n > 1 ? n - 1u : 0u))),
                   512, 2, grid, sign8, vo);
    for (int t = 0; t < n; ++t) y[(long)(p0 + (uint)t) * 2048 + row] = vo[t];
}
