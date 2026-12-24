/* Minimal OpenCL 1.2/3.0 loader via dlopen; no CL headers needed on Android. */
#ifndef CL_MIN_H
#define CL_MIN_H
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <dlfcn.h>

typedef int32_t  cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef uint64_t cl_bitfield;
typedef intptr_t cl_context_properties;
typedef void *cl_platform_id, *cl_device_id, *cl_context, *cl_command_queue,
            *cl_mem, *cl_program, *cl_kernel;
typedef void (*cl_callback)(cl_int, void *);

typedef struct {
    void *h;
    cl_int (*GetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
    cl_int (*GetDeviceIDs)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id *, cl_uint *);
    cl_int (*GetDeviceInfo)(cl_device_id, cl_uint, size_t, void *, size_t *);
    cl_context (*CreateContext)(const cl_context_properties *, cl_uint, const cl_device_id *,
                                void (*)(const char *, const void *, size_t, void *), void *, cl_int *);
    cl_command_queue (*CreateCommandQueue)(cl_context, cl_device_id, cl_bitfield, cl_int *);
    cl_program (*CreateProgramWithSource)(cl_context, cl_uint, const char **, const size_t *, cl_int *);
    cl_int (*BuildProgram)(cl_program, cl_uint, const cl_device_id *, const char *, cl_callback, void *);
    cl_int (*GetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void *, size_t *);
    cl_kernel (*CreateKernel)(cl_program, const char *, cl_int *);
    cl_int (*SetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
    cl_mem (*CreateBuffer)(cl_context, cl_bitfield, size_t, void *, cl_int *);
    cl_int (*EnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void *, cl_uint, void *, void *);
    cl_int (*EnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void *, cl_uint, void *, void *);
    cl_int (*EnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *,
                                   const size_t *, cl_uint, void *, void *);
    cl_int (*Finish)(cl_command_queue);
    cl_int (*ReleaseMemObject)(cl_mem);
    cl_int (*ReleaseKernel)(cl_kernel);
    cl_int (*ReleaseProgram)(cl_program);
    cl_int (*ReleaseCommandQueue)(cl_command_queue);
    cl_int (*ReleaseContext)(cl_context);
    void *(*SVMAlloc)(cl_context, cl_bitfield, size_t, cl_uint);
    void (*SVMFree)(cl_context, void *);
    cl_int (*EnqueueSVMMemcpy)(cl_command_queue, cl_uint, void *, const void *, size_t, cl_uint, void *, void *);
    cl_int (*SetKernelArgSVMPointer)(cl_kernel, cl_uint, const void *);
} cl_api;

#define CL_SUCCESS 0
#define CL_DEVICE_TYPE_GPU 0x00000004u
#define CL_DEVICE_TYPE_ALL 0xFFFFFFFFu
#define CL_DEVICE_NAME 0x102B
#define CL_DEVICE_VENDOR 0x102C
#define CL_DRIVER_VERSION 0x102D
#define CL_DEVICE_VERSION 0x102F
#define CL_DEVICE_OPENCL_C_VERSION 0x103D
#define CL_DEVICE_EXTENSIONS 0x1030
#define CL_DEVICE_SVM_CAPABILITIES 0x1053
#define CL_DEVICE_HOST_UNIFIED_MEMORY 0x1035
#define CL_DEVICE_GLOBAL_MEM_SIZE 0x101F
#define CL_DEVICE_MAX_MEM_ALLOC_SIZE 0x1010
#define CL_DEVICE_MAX_WORK_GROUP_SIZE 0x1004
#define CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS 0x1003
#define CL_DEVICE_MAX_WORK_ITEM_SIZES 0x1005
#define CL_DEVICE_LOCAL_MEM_SIZE 0x101E
#define CL_MEM_READ_WRITE 1u
#define CL_MEM_READ_ONLY (1u << 2)
#define CL_MEM_USE_HOST_PTR (1u << 3)
#define CL_MEM_COPY_HOST_PTR (1u << 5)
#define CL_PROGRAM_BUILD_LOG 0x1183
#define CL_TRUE 1
#define CL_FALSE 0

static int cl_load(cl_api *c) {
    const char *libs[] = {"libOpenCL.so", "/vendor/lib64/libOpenCL.so", "/system/lib64/libOpenCL.so", NULL};
    c->h = NULL;
    for (int i = 0; libs[i]; ++i) { c->h = dlopen(libs[i], RTLD_NOW); if (c->h) break; }
    if (!c->h) { fprintf(stderr, "[error] dlopen libOpenCL failed: %s\n", dlerror()); return -1; }
#define LOAD(name, sym) do { *(void **)(&c->name) = dlsym(c->h, sym); } while (0)
    LOAD(GetPlatformIDs, "clGetPlatformIDs");
    LOAD(GetDeviceIDs, "clGetDeviceIDs");
    LOAD(GetDeviceInfo, "clGetDeviceInfo");
    LOAD(CreateContext, "clCreateContext");
    LOAD(CreateCommandQueue, "clCreateCommandQueue");
    LOAD(CreateProgramWithSource, "clCreateProgramWithSource");
    LOAD(BuildProgram, "clBuildProgram");
    LOAD(GetProgramBuildInfo, "clGetProgramBuildInfo");
    LOAD(CreateKernel, "clCreateKernel");
    LOAD(SetKernelArg, "clSetKernelArg");
    LOAD(CreateBuffer, "clCreateBuffer");
    LOAD(EnqueueWriteBuffer, "clEnqueueWriteBuffer");
    LOAD(EnqueueReadBuffer, "clEnqueueReadBuffer");
    LOAD(EnqueueNDRangeKernel, "clEnqueueNDRangeKernel");
    LOAD(Finish, "clFinish");
    LOAD(ReleaseMemObject, "clReleaseMemObject");
    LOAD(ReleaseKernel, "clReleaseKernel");
    LOAD(ReleaseProgram, "clReleaseProgram");
    LOAD(ReleaseCommandQueue, "clReleaseCommandQueue");
    LOAD(ReleaseContext, "clReleaseContext");
    LOAD(SVMAlloc, "clSVMAlloc");
    LOAD(SVMFree, "clSVMFree");
    LOAD(EnqueueSVMMemcpy, "clEnqueueSVMMemcpy");
    LOAD(SetKernelArgSVMPointer, "clSetKernelArgSVMPointer");
#undef LOAD
    if (!c->GetPlatformIDs || !c->GetDeviceIDs || !c->CreateContext || !c->CreateBuffer) {
        fprintf(stderr, "[error] core OpenCL symbols missing\n"); return -1;
    }
    return 0;
}
#endif
