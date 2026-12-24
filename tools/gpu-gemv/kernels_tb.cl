/* Token-blocked dense matmul kernels for Qwen4 on Adreno OpenCL.
 * One work-item owns one output row and a block of TB tokens.  Each weight
 * block is loaded once and dotted against all TB token activations, so the
 * weight stream is reused across the batch instead of re-read per token.
 * Compile with -DTB=1,4 or 8 (source prefix); TB defaults to 4.
 * Grid: dim 0 = output row, dim 1 = token block.
 */
#ifndef TB
#define TB 4
#endif
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable

#if !defined(USE_SCALAR_DOT)
#define HAVE_DOT4 1
static inline int dot4_us(uint w, uint a)
{
    return dot_4x8packed_us_int(w, a);
}
static inline int dot4_ss(uint w, uint a)
{
    return dot_4x8packed_ss_int(w, a);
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
        int c = (int)(a >> (8 * k)) & 255u;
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
static inline uint ld_u32a(const __global uchar *p)
{
    return *(__global const uint *)p;
}
static inline uint ld_u32(const __global uchar *p)
{
    return (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) | ((uint)p[3] << 24);
}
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

/* Q4_K x q8_K. */
__kernel void gemm_q4k(__global const uchar *w,
                       __global const char *aq,
                       __global const float *qd,
                       __global const short *bs,
                       __global float *y,
                       const int rows, const int cols, const int B)
{
    const int row = (int)get_global_id(0);
    const int tb = (int)get_global_id(1);
    const int t0 = tb * TB;
    if (row >= rows || t0 >= B) return;
    const int nt = B - t0 < TB ? B - t0 : TB;
    const int blocks = cols >> 8;
    __global const uchar *rp = w + (long)row * blocks * 144;
    float acc[TB];
    #pragma unroll
    for (int u = 0; u < TB; ++u) acc[u] = 0.0f;

    if (nt == TB) {
        for (int bi = 0; bi < blocks; ++bi) {
            __global const uchar *blk = rp + bi * 144;
            float dw = h2f(blk);
            float dmw = h2f(blk + 2);
            float d[TB], dmin[TB];
            #pragma unroll
            for (int u = 0; u < TB; ++u) {
                float qdt = qd[(long)(t0 + u) * blocks + bi];
                d[u] = qdt * dw;
                dmin[u] = -qdt * dmw;
            }
            __global const short *bbase = bs + ((long)t0 * blocks + bi) * 16;
            for (int j = 0; j < 4; ++j) {
                int sc0, mn0, sc1, mn1;
                q4_scale_min(blk, 2 * j, &sc0, &mn0);
                q4_scale_min(blk, 2 * j + 1, &sc1, &mn1);
                __global const uchar *qs = blk + 16 + 32 * j;
                int slo[TB], shi[TB];
                #pragma unroll
                for (int u = 0; u < TB; ++u) { slo[u] = 0; shi[u] = 0; }
                for (int g = 0; g < 8; ++g) {
                    const int o = 4 * g;
                    uint q = ld_u32a(qs + o);
                    uint lo = q & 0x0F0F0F0Fu;
                    uint hi = (q >> 4) & 0x0F0F0F0Fu;
                    #pragma unroll
                    for (int u = 0; u < TB; ++u) {
                        __global const uchar *a0 = (__global const uchar *)aq
                            + (long)(t0 + u) * cols + bi * 256 + 64 * j;
                        slo[u] += dot4_us(lo, ld_u32a(a0 + o));
                        shi[u] += dot4_us(hi, ld_u32a(a0 + 32 + o));
                    }
                }
                #pragma unroll
                for (int u = 0; u < TB; ++u) {
                    __global const short *bsp = bbase + (long)u * blocks * 16;
                    int b0 = (int)bsp[4 * j] + (int)bsp[4 * j + 1];
                    int b1 = (int)bsp[4 * j + 2] + (int)bsp[4 * j + 3];
                    acc[u] += d[u] * (float)(sc0 * slo[u] + sc1 * shi[u])
                            + dmin[u] * (float)(mn0 * b0 + mn1 * b1);
                }
            }
        }
    } else {
        for (int bi = 0; bi < blocks; ++bi) {
            __global const uchar *blk = rp + bi * 144;
            float dw = h2f(blk);
            float dmw = h2f(blk + 2);
            float d[TB], dmin[TB];
            #pragma unroll
            for (int u = 0; u < TB; ++u) {
                if (u < nt) {
                    float qdt = qd[(long)(t0 + u) * blocks + bi];
                    d[u] = qdt * dw;
                    dmin[u] = -qdt * dmw;
                } else { d[u] = 0.0f; dmin[u] = 0.0f; }
            }
            for (int j = 0; j < 4; ++j) {
                int sc0, mn0, sc1, mn1;
                q4_scale_min(blk, 2 * j, &sc0, &mn0);
                q4_scale_min(blk, 2 * j + 1, &sc1, &mn1);
                __global const uchar *qs = blk + 16 + 32 * j;
                int slo[TB], shi[TB];
                #pragma unroll
                for (int u = 0; u < TB; ++u) { slo[u] = 0; shi[u] = 0; }
                for (int g = 0; g < 8; ++g) {
                    const int o = 4 * g;
                    uint q = ld_u32a(qs + o);
                    uint lo = q & 0x0F0F0F0Fu;
                    uint hi = (q >> 4) & 0x0F0F0F0Fu;
                    #pragma unroll
                    for (int u = 0; u < TB; ++u) {
                        if (u < nt) {
                            __global const uchar *a0 = (__global const uchar *)aq
                                + (long)(t0 + u) * cols + bi * 256 + 64 * j;
                            slo[u] += dot4_us(lo, ld_u32a(a0 + o));
                            shi[u] += dot4_us(hi, ld_u32a(a0 + 32 + o));
                        }
                    }
                }
                #pragma unroll
                for (int u = 0; u < TB; ++u) {
                    if (u < nt) {
                        __global const short *bsp = bs + ((long)(t0 + u) * blocks + bi) * 16;
                        int b0 = (int)bsp[4 * j] + (int)bsp[4 * j + 1];
                        int b1 = (int)bsp[4 * j + 2] + (int)bsp[4 * j + 3];
                        acc[u] += d[u] * (float)(sc0 * slo[u] + sc1 * shi[u])
                                + dmin[u] * (float)(mn0 * b0 + mn1 * b1);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int u = 0; u < TB; ++u) {
        if (u < nt) y[(long)(t0 + u) * rows + row] = acc[u];
    }
}

/* Q5_K x q8_K. */
__kernel void gemm_q5k(__global const uchar *w,
                       __global const char *aq,
                       __global const float *qd,
                       __global const short *bs,
                       __global float *y,
                       const int rows, const int cols, const int B)
{
    const int row = (int)get_global_id(0);
    const int tb = (int)get_global_id(1);
    const int t0 = tb * TB;
    if (row >= rows || t0 >= B) return;
    const int nt = B - t0 < TB ? B - t0 : TB;
    const int blocks = cols >> 8;
    __global const uchar *rp = w + (long)row * blocks * 176;
    float acc[TB];
    #pragma unroll
    for (int u = 0; u < TB; ++u) acc[u] = 0.0f;

    if (nt == TB) {
        for (int bi = 0; bi < blocks; ++bi) {
            __global const uchar *blk = rp + bi * 176;
            float dw = h2f(blk);
            float dmw = h2f(blk + 2);
            __global const uchar *qh = blk + 16;
            float d[TB], dmin[TB];
            #pragma unroll
            for (int u = 0; u < TB; ++u) {
                float qdt = qd[(long)(t0 + u) * blocks + bi];
                d[u] = qdt * dw;
                dmin[u] = -qdt * dmw;
            }
            __global const short *bbase = bs + ((long)t0 * blocks + bi) * 16;
            for (int j = 0; j < 4; ++j) {
                int sc0, mn0, sc1, mn1;
                q4_scale_min(blk, 2 * j, &sc0, &mn0);
                q4_scale_min(blk, 2 * j + 1, &sc1, &mn1);
                __global const uchar *qs = blk + 48 + 32 * j;
                const int sh0 = 2 * j;
                const int sh1 = 2 * j + 1;
                int slo[TB], shi[TB];
                #pragma unroll
                for (int u = 0; u < TB; ++u) { slo[u] = 0; shi[u] = 0; }
                for (int g = 0; g < 8; ++g) {
                    const int o = 4 * g;
                    uint q = ld_u32a(qs + o);
                    uint h = ld_u32a(qh + o);
                    uint lo = (q & 0x0F0F0F0Fu) | (((h >> sh0) & 0x01010101u) << 4);
                    uint hi = ((q >> 4) & 0x0F0F0F0Fu) | (((h >> sh1) & 0x01010101u) << 4);
                    #pragma unroll
                    for (int u = 0; u < TB; ++u) {
                        __global const uchar *a0 = (__global const uchar *)aq
                            + (long)(t0 + u) * cols + bi * 256 + 64 * j;
                        slo[u] += dot4_us(lo, ld_u32a(a0 + o));
                        shi[u] += dot4_us(hi, ld_u32a(a0 + 32 + o));
                    }
                }
                #pragma unroll
                for (int u = 0; u < TB; ++u) {
                    __global const short *bsp = bbase + (long)u * blocks * 16;
                    int b0 = (int)bsp[4 * j] + (int)bsp[4 * j + 1];
                    int b1 = (int)bsp[4 * j + 2] + (int)bsp[4 * j + 3];
                    acc[u] += d[u] * (float)(sc0 * slo[u] + sc1 * shi[u])
                            + dmin[u] * (float)(mn0 * b0 + mn1 * b1);
                }
            }
        }
    } else {
        for (int bi = 0; bi < blocks; ++bi) {
            __global const uchar *blk = rp + bi * 176;
            float dw = h2f(blk);
            float dmw = h2f(blk + 2);
            __global const uchar *qh = blk + 16;
            float d[TB], dmin[TB];
            #pragma unroll
            for (int u = 0; u < TB; ++u) {
                if (u < nt) {
                    float qdt = qd[(long)(t0 + u) * blocks + bi];
                    d[u] = qdt * dw;
                    dmin[u] = -qdt * dmw;
                } else { d[u] = 0.0f; dmin[u] = 0.0f; }
            }
            for (int j = 0; j < 4; ++j) {
                int sc0, mn0, sc1, mn1;
                q4_scale_min(blk, 2 * j, &sc0, &mn0);
                q4_scale_min(blk, 2 * j + 1, &sc1, &mn1);
                __global const uchar *qs = blk + 48 + 32 * j;
                const int sh0 = 2 * j;
                const int sh1 = 2 * j + 1;
                int slo[TB], shi[TB];
                #pragma unroll
                for (int u = 0; u < TB; ++u) { slo[u] = 0; shi[u] = 0; }
                for (int g = 0; g < 8; ++g) {
                    const int o = 4 * g;
                    uint q = ld_u32a(qs + o);
                    uint h = ld_u32a(qh + o);
                    uint lo = (q & 0x0F0F0F0Fu) | (((h >> sh0) & 0x01010101u) << 4);
                    uint hi = ((q >> 4) & 0x0F0F0F0Fu) | (((h >> sh1) & 0x01010101u) << 4);
                    #pragma unroll
                    for (int u = 0; u < TB; ++u) {
                        if (u < nt) {
                            __global const uchar *a0 = (__global const uchar *)aq
                                + (long)(t0 + u) * cols + bi * 256 + 64 * j;
                            slo[u] += dot4_us(lo, ld_u32a(a0 + o));
                            shi[u] += dot4_us(hi, ld_u32a(a0 + 32 + o));
                        }
                    }
                }
                #pragma unroll
                for (int u = 0; u < TB; ++u) {
                    if (u < nt) {
                        __global const short *bsp = bs + ((long)(t0 + u) * blocks + bi) * 16;
                        int b0 = (int)bsp[4 * j] + (int)bsp[4 * j + 1];
                        int b1 = (int)bsp[4 * j + 2] + (int)bsp[4 * j + 3];
                        acc[u] += d[u] * (float)(sc0 * slo[u] + sc1 * shi[u])
                                + dmin[u] * (float)(mn0 * b0 + mn1 * b1);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int u = 0; u < TB; ++u) {
        if (u < nt) y[(long)(t0 + u) * rows + row] = acc[u];
    }
}

/* Q8_0 x q8_0. */
__kernel void gemm_q80(__global const uchar *w,
                       __global const char *aq,
                       __global const float *qd,
                       __global float *y,
                       const int rows, const int cols, const int B)
{
    const int row = (int)get_global_id(0);
    const int tb = (int)get_global_id(1);
    const int t0 = tb * TB;
    if (row >= rows || t0 >= B) return;
    const int nt = B - t0 < TB ? B - t0 : TB;
    const int blocks = cols >> 5;
    __global const uchar *rp = w + (long)row * blocks * 34;
    float acc[TB];
    #pragma unroll
    for (int u = 0; u < TB; ++u) acc[u] = 0.0f;

    if (nt == TB) {
        for (int bi = 0; bi < blocks; ++bi) {
            __global const uchar *blk = rp + bi * 34;
            float dw = h2f(blk);
            __global const uchar *wq = blk + 2;
            float qdt[TB];
            int sumi[TB];
            #pragma unroll
            for (int u = 0; u < TB; ++u) {
                qdt[u] = qd[(long)(t0 + u) * blocks + bi];
                sumi[u] = 0;
            }
            for (int g = 0; g < 8; ++g) {
                const int o = 4 * g;
                uint wv = ld_u32(wq + o);
                #pragma unroll
                for (int u = 0; u < TB; ++u) {
                    __global const uchar *a = (__global const uchar *)aq
                        + (long)(t0 + u) * cols + bi * 32 + o;
                    sumi[u] += dot4_ss(wv, ld_u32(a));
                }
            }
            #pragma unroll
            for (int u = 0; u < TB; ++u) acc[u] += qdt[u] * dw * (float)sumi[u];
        }
    } else {
        for (int bi = 0; bi < blocks; ++bi) {
            __global const uchar *blk = rp + bi * 34;
            float dw = h2f(blk);
            __global const uchar *wq = blk + 2;
            float qdt[TB];
            int sumi[TB];
            #pragma unroll
            for (int u = 0; u < TB; ++u) {
                qdt[u] = u < nt ? qd[(long)(t0 + u) * blocks + bi] : 0.0f;
                sumi[u] = 0;
            }
            for (int g = 0; g < 8; ++g) {
                const int o = 4 * g;
                uint wv = ld_u32(wq + o);
                #pragma unroll
                for (int u = 0; u < TB; ++u) {
                    if (u < nt) {
                        __global const uchar *a = (__global const uchar *)aq
                            + (long)(t0 + u) * cols + bi * 32 + o;
                        sumi[u] += dot4_ss(wv, ld_u32(a));
                    }
                }
            }
            #pragma unroll
            for (int u = 0; u < TB; ++u) {
                if (u < nt) acc[u] += qdt[u] * dw * (float)sumi[u];
            }
        }
    }
    #pragma unroll
    for (int u = 0; u < TB; ++u) {
        if (u < nt) y[(long)(t0 + u) * rows + row] = acc[u];
    }
}

/* BF16 x BF16. */
__kernel void gemm_bf16(__global const ushort *w,
                        __global const ushort *x,
                        __global float *y,
                        const int rows, const int cols, const int B)
{
    const int row = (int)get_global_id(0);
    const int tb = (int)get_global_id(1);
    const int t0 = tb * TB;
    if (row >= rows || t0 >= B) return;
    const int nt = B - t0 < TB ? B - t0 : TB;
    __global const ushort *wp = w + (long)row * cols;
    float acc[TB];
    #pragma unroll
    for (int u = 0; u < TB; ++u) acc[u] = 0.0f;
    if (nt == TB) {
        for (int i = 0; i < cols; i += 4) {
            ushort4 w4 = vload4(0, wp + i);
            float4 wf = (float4)(bf2f(w4.x), bf2f(w4.y), bf2f(w4.z), bf2f(w4.w));
            #pragma unroll
            for (int u = 0; u < TB; ++u) {
                ushort4 x4 = vload4(0, x + (long)(t0 + u) * cols + i);
                float4 xf = (float4)(bf2f(x4.x), bf2f(x4.y), bf2f(x4.z), bf2f(x4.w));
                float4 p = wf * xf;
                acc[u] += (p.x + p.y) + (p.z + p.w);
            }
        }
    } else {
        for (int i = 0; i < cols; i += 4) {
            ushort4 w4 = vload4(0, wp + i);
            float4 wf = (float4)(bf2f(w4.x), bf2f(w4.y), bf2f(w4.z), bf2f(w4.w));
            #pragma unroll
            for (int u = 0; u < TB; ++u) {
                if (u < nt) {
                    ushort4 x4 = vload4(0, x + (long)(t0 + u) * cols + i);
                    float4 xf = (float4)(bf2f(x4.x), bf2f(x4.y), bf2f(x4.z), bf2f(x4.w));
                    float4 p = wf * xf;
                    acc[u] += (p.x + p.y) + (p.z + p.w);
                }
            }
        }
    }
    #pragma unroll
    for (int u = 0; u < TB; ++u) {
        if (u < nt) y[(long)(t0 + u) * rows + row] = acc[u];
    }
}
