/* Probe which 8-bit dot builtins compile and what they compute on Adreno. */
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>
#include "cl_min.h"

static cl_api c;
static cl_context ctx;
static cl_command_queue q;
static cl_device_id dev;

static int run_src(const char *name, const char *src, cl_kernel *out, cl_program *outp) {
    cl_int err = 0;
    const char *s = src;
    size_t sl = strlen(src);
    cl_program p = c.CreateProgramWithSource(ctx, 1, &s, &sl, &err);
    if (err) { printf("[%s] CreateProgram err=%d\n", name, (int)err); return -1; }
    err = c.BuildProgram(p, 1, &dev, "", NULL, NULL);
    if (err != CL_SUCCESS) {
        char log[8192]; size_t lsz = 0;
        c.GetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, &lsz);
        log[sizeof(log) - 1] = 0;
        printf("[%s] BUILD FAIL err=%d log: %s\n", name, (int)err, log);
        return -1;
    }
    *out = c.CreateKernel(p, "k", &err);
    if (err) { printf("[%s] CreateKernel err=%d\n", name, (int)err); return -1; }
    *outp = p;
    return 0;
}

static void test_dot(const char *name, const char *src, const int exp[4]) {
    cl_kernel k = NULL; cl_program p = NULL;
    if (run_src(name, src, &k, &p) != 0) return;
    uint32_t ha[4] = {0x04030201u, 0x04030201u, 0x0F0E0D0Cu, 0x1F1E1D1Cu};
    uint32_t hb[4] = {0x04FD02FFu, 0x04030201u, 0xFFFFFFFFu, 0xFFFFFFFFu};
    cl_int err;
    cl_mem ab = c.CreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(ha), ha, &err);
    cl_mem bb = c.CreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(hb), hb, &err);
    cl_mem ob = c.CreateBuffer(ctx, CL_MEM_READ_WRITE, 4 * sizeof(int), NULL, &err);
    c.SetKernelArg(k, 0, sizeof(cl_mem), &ab);
    c.SetKernelArg(k, 1, sizeof(cl_mem), &bb);
    c.SetKernelArg(k, 2, sizeof(cl_mem), &ob);
    size_t g = 4;
    err = c.EnqueueNDRangeKernel(q, k, 1, NULL, &g, NULL, 0, NULL, NULL);
    c.Finish(q);
    int out[4] = {0};
    c.EnqueueReadBuffer(q, ob, CL_TRUE, 0, sizeof(out), out, 0, NULL, NULL);
    printf("[%s] kerr=%d results=%d %d %d %d expected=%d %d %d %d\n", name, (int)err,
           out[0], out[1], out[2], out[3], exp[0], exp[1], exp[2], exp[3]);
    c.ReleaseMemObject(ab); c.ReleaseMemObject(bb); c.ReleaseMemObject(ob);
    c.ReleaseKernel(k); c.ReleaseProgram(p);
}

int main(void) {
    if (cl_load(&c) != 0) return 1;
    cl_platform_id plat; cl_int err = c.GetPlatformIDs(1, &plat, NULL);
    err = c.GetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL);
    if (err) err = c.GetDeviceIDs(plat, CL_DEVICE_TYPE_ALL, 1, &dev, NULL);
    ctx = c.CreateContext(NULL, 1, &dev, NULL, NULL, &err);
    q = c.CreateCommandQueue(ctx, dev, 0, &err);

    const char *k_khr =
        "#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable\n"
        "__kernel void k(__global const uint *a, __global const uint *b, __global int *o) {\n"
        "  int i = get_global_id(0);\n"
        "  o[i] = dot_4x8packed_us_int(a[i], b[i]);\n"
        "}\n";
    const char *k_khr_ss =
        "#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable\n"
        "__kernel void k(__global const uint *a, __global const uint *b, __global int *o) {\n"
        "  int i = get_global_id(0);\n"
        "  o[i] = dot_4x8packed_ss_int(a[i], b[i]);\n"
        "}\n";
    const char *k_qcom =
        "#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable\n"
        "__kernel void k(__global const uint *a, __global const uint *b, __global int *o) {\n"
        "  int i = get_global_id(0);\n"
        "  o[i] = qcom_dot8_acc(a[i], b[i], 0);\n"
        "}\n";
    const char *k_qcom_u =
        "#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable\n"
        "__kernel void k(__global const uint *a, __global const uint *b, __global int *o) {\n"
        "  int i = get_global_id(0);\n"
        "  o[i] = (int)qcom_udot8_acc(a[i], b[i], 0);\n"
        "}\n";
    int exp_signed[4] = {10, 30, -54, -118};
    int exp_unsigned[4] = {1034, 30, 54, 118 * 255};
    test_dot("khr_packed_us", k_khr, exp_unsigned);
    test_dot("khr_packed_ss", k_khr_ss, exp_signed);
    test_dot("qcom_dot8", k_qcom, exp_signed);
    test_dot("qcom_udot8", k_qcom_u, exp_unsigned);
    return 0;
}
