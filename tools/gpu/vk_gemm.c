/* Adreno 740 Vulkan compute probe for dense prefill shapes.
 * Usage: vk_gemm [gguf_shard_path] [ufs_offset_mb]
 * If a model shard is given, the probe reads real bytes from it for the
 * weight buffers and measures sequential UFS streaming bandwidth.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <sys/stat.h>
#include <vulkan/vulkan.h>
#include "spv_probe.h"

#define NROWS 3
#define NTOK 3
static const uint32_t ROWS[NROWS] = {4096, 8192, 14336};
static const uint32_t TOKS[NTOK] = {8, 32, 1024};
static const uint32_t COLS = 4096;
static const uint32_t MAX_ROWS = 14336;
static const uint32_t MAX_TOK = 1024;

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median_d(double *v, int n) {
    qsort(v, n, sizeof(double), cmp_double);
    return v[n / 2];
}
static uint32_t rng_state = 0x12345678u;
static uint32_t rng_next(void) {
    uint32_t x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng_state = x;
    return x;
}
static uint16_t f32_to_f16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xffu) - 127 + 15;
    uint32_t frac = u & 0x7fffffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (frac >> 13));
}

#define VK_CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
    fprintf(stderr, "Vulkan error %d at %s:%d\n", (int)r_, __FILE__, __LINE__); \
    exit(1); } } while (0)

typedef struct {
    VkInstance inst;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    uint32_t qfam;
    VkPhysicalDeviceMemoryProperties mp;
    VkCommandPool cpool;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkDescriptorPool dpool;
    VkShaderModule mod_i8, mod_f16;
    VkPipeline pipe_i8, pipe_f16;
    VkBuffer wbuf[2], xbuf, ybuf;
    VkDeviceMemory wmem[2], xmem, ymem;
    VkDescriptorSet ds[2];
    uint64_t wbytes[2];
    void *wmap[2], *xmap, *ymap;
} Vk;

static uint32_t mem_type(Vk *v, uint32_t bits, VkMemoryPropertyFlags need) {
    for (uint32_t i = 0; i < v->mp.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (v->mp.memoryTypes[i].propertyFlags & need) == need)
            return i;
    fprintf(stderr, "no memory type for flags 0x%x\n", need);
    exit(1);
}
static void make_buf(Vk *v, VkBuffer *buf, VkDeviceMemory *mem, uint64_t bytes,
                     VkBufferUsageFlags usage, void **mapped) {
    VkBufferCreateInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = bytes;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(v->dev, &bi, NULL, buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(v->dev, *buf, &mr);
    VkMemoryAllocateInfo ma = {0};
    ma.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ma.allocationSize = mr.size;
    ma.memoryTypeIndex = mem_type(v, mr.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VK_CHECK(vkAllocateMemory(v->dev, &ma, NULL, mem));
    VK_CHECK(vkBindBufferMemory(v->dev, *buf, *mem, 0));
    if (mapped) VK_CHECK(vkMapMemory(v->dev, *mem, 0, bytes, 0, mapped));
}
static VkPipeline make_pipe(Vk *v, const uint32_t *spv, size_t nwords, VkShaderModule *modp) {
    VkShaderModuleCreateInfo ci = {0};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = nwords * 4;
    ci.pCode = spv;
    VK_CHECK(vkCreateShaderModule(v->dev, &ci, NULL, modp));
    VkPushConstantRange pcr = {0};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 12;
    VkPipelineShaderStageCreateInfo st = {0};
    st.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    st.module = *modp;
    st.pName = "main";
    VkComputePipelineCreateInfo pi = {0};
    pi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pi.stage = st;
    pi.layout = v->pl;
    VkPipeline p;
    VK_CHECK(vkCreateComputePipelines(v->dev, VK_NULL_HANDLE, 1, &pi, NULL, &p));
    return p;
}
static void vk_init(Vk *v) {
    memset(v, 0, sizeof *v);
    VkApplicationInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    ai.pApplicationName = "qwen4-vk-gemm-probe";
    ai.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ii = {0};
    ii.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ii.pApplicationInfo = &ai;
    VK_CHECK(vkCreateInstance(&ii, NULL, &v->inst));
    uint32_t np = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(v->inst, &np, NULL));
    if (np == 0) { fprintf(stderr, "no Vulkan device\n"); exit(1); }
    VkPhysicalDevice pd[8];
    if (np > 8) np = 8;
    VK_CHECK(vkEnumeratePhysicalDevices(v->inst, &np, pd));
    v->phys = pd[0];
    VkPhysicalDeviceProperties pr;
    vkGetPhysicalDeviceProperties(v->phys, &pr);
    VkPhysicalDeviceMemoryProperties *mp = &v->mp;
    vkGetPhysicalDeviceMemoryProperties(v->phys, mp);
    printf("[vk] device=%s api=%u.%u.%u driver=0x%x type=%d\n",
           pr.deviceName, VK_VERSION_MAJOR(pr.apiVersion), VK_VERSION_MINOR(pr.apiVersion),
           VK_VERSION_PATCH(pr.apiVersion), pr.driverVersion, pr.deviceType);
    printf("[vk] limits: maxComputeWorkGroupInvocations=%u maxComputeSharedMemorySize=%u maxComputeWorkGroupCount=(%u,%u,%u) maxStorageBufferRange=%u\n",
           pr.limits.maxComputeWorkGroupInvocations, pr.limits.maxComputeSharedMemorySize,
           pr.limits.maxComputeWorkGroupCount[0], pr.limits.maxComputeWorkGroupCount[1],
           pr.limits.maxComputeWorkGroupCount[2], pr.limits.maxStorageBufferRange);
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++)
        printf("[vk] memtype %u flags=0x%x heap=%u\n", i,
               mp->memoryTypes[i].propertyFlags, mp->memoryTypes[i].heapIndex);
    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(v->phys, &nq, NULL);
    VkQueueFamilyProperties qp[16];
    if (nq > 16) nq = 16;
    vkGetPhysicalDeviceQueueFamilyProperties(v->phys, &nq, qp);
    v->qfam = 0xffffffffu;
    for (uint32_t i = 0; i < nq; i++)
        if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { v->qfam = i; break; }
    if (v->qfam == 0xffffffffu) { fprintf(stderr, "no compute queue\n"); exit(1); }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qi = {0};
    qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qi.queueFamilyIndex = v->qfam;
    qi.queueCount = 1;
    qi.pQueuePriorities = &prio;
    VkDeviceCreateInfo di = {0};
    di.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    di.queueCreateInfoCount = 1;
    di.pQueueCreateInfos = &qi;
    VK_CHECK(vkCreateDevice(v->phys, &di, NULL, &v->dev));
    vkGetDeviceQueue(v->dev, v->qfam, 0, &v->queue);

    VkDescriptorSetLayoutBinding b[3];
    for (int i = 0; i < 3; i++) {
        memset(&b[i], 0, sizeof b[i]);
        b[i].binding = (uint32_t)i;
        b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dli = {0};
    dli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dli.bindingCount = 3;
    dli.pBindings = b;
    VK_CHECK(vkCreateDescriptorSetLayout(v->dev, &dli, NULL, &v->dsl));
    VkPushConstantRange pcr = {0};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 12;
    VkPipelineLayoutCreateInfo pli = {0};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &v->dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VK_CHECK(vkCreatePipelineLayout(v->dev, &pli, NULL, &v->pl));
    VkDescriptorPoolSize psz = {0};
    psz.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    psz.descriptorCount = 6;
    VkDescriptorPoolCreateInfo dpi = {0};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 2;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &psz;
    VK_CHECK(vkCreateDescriptorPool(v->dev, &dpi, NULL, &v->dpool));
    VkDescriptorSetLayout layouts[2] = {v->dsl, v->dsl};
    VkDescriptorSetAllocateInfo dai = {0};
    dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dai.descriptorPool = v->dpool;
    dai.descriptorSetCount = 2;
    dai.pSetLayouts = layouts;
    VK_CHECK(vkAllocateDescriptorSets(v->dev, &dai, v->ds));

    v->pipe_i8 = make_pipe(v, gemm_i8_spv, sizeof(gemm_i8_spv) / 4, &v->mod_i8);
    v->pipe_f16 = make_pipe(v, gemm_f16_spv, sizeof(gemm_f16_spv) / 4, &v->mod_f16);
    VkCommandPoolCreateInfo ci = {0};
    ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    ci.queueFamilyIndex = v->qfam;
    VK_CHECK(vkCreateCommandPool(v->dev, &ci, NULL, &v->cpool));

    v->wbytes[0] = (uint64_t)MAX_ROWS * COLS;
    v->wbytes[1] = (uint64_t)MAX_ROWS * COLS * 2;
    for (int f = 0; f < 2; f++)
        make_buf(v, &v->wbuf[f], &v->wmem[f], v->wbytes[f],
                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &v->wmap[f]);
    make_buf(v, &v->xbuf, &v->xmem, (uint64_t)MAX_TOK * COLS * 2,
             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &v->xmap);
    make_buf(v, &v->ybuf, &v->ymem, (uint64_t)MAX_TOK * MAX_ROWS * 4,
             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &v->ymap);
    for (int f = 0; f < 2; f++) {
        VkDescriptorBufferInfo bi[3] = {
            {v->wbuf[f], 0, v->wbytes[f]},
            {v->xbuf, 0, VK_WHOLE_SIZE},
            {v->ybuf, 0, VK_WHOLE_SIZE},
        };
        VkWriteDescriptorSet wd[3];
        for (int i = 0; i < 3; i++) {
            memset(&wd[i], 0, sizeof wd[i]);
            wd[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wd[i].dstSet = v->ds[f];
            wd[i].dstBinding = (uint32_t)i;
            wd[i].descriptorCount = 1;
            wd[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wd[i].pBufferInfo = &bi[i];
        }
        vkUpdateDescriptorSets(v->dev, 3, wd, 0, NULL);
    }
}

static int read_model_bytes(const char *path, uint64_t off, uint8_t *dst, size_t len) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    size_t got = 0;
    while (got < len) {
        ssize_t n = pread(fd, dst + got, len - got, (off_t)(off + got));
        if (n <= 0) { close(fd); return -1; }
        got += (size_t)n;
    }
    close(fd);
    return 0;
}

static void fill_weights(Vk *v, const char *model, uint64_t off) {
    uint8_t *tmp = malloc((size_t)MAX_ROWS * COLS);
    if (!tmp) { fprintf(stderr, "oom\n"); exit(1); }
    if (model && read_model_bytes(model, off, tmp, (size_t)MAX_ROWS * COLS) == 0) {
        printf("[vk] weight bytes: %zu bytes from %s at offset %llu\n",
               (size_t)MAX_ROWS * COLS, model, (unsigned long long)off);
    } else {
        printf("[vk] weight bytes: deterministic pseudo-random (model not readable)\n");
        for (size_t i = 0; i < (size_t)MAX_ROWS * COLS; i++) tmp[i] = (uint8_t)rng_next();
    }
    int8_t *w8 = (int8_t *)v->wmap[0];
    uint16_t *w16 = (uint16_t *)v->wmap[1];
    for (size_t i = 0; i < (size_t)MAX_ROWS * COLS; i++) {
        int8_t b = (int8_t)tmp[i];
        w8[i] = b;
        w16[i] = f32_to_f16((float)b / 128.0f);
    }
    free(tmp);
    uint8_t *x8 = (uint8_t *)v->xmap;
    for (size_t i = 0; i < (size_t)MAX_TOK * COLS; i++) x8[i] = (uint8_t)(rng_next() & 0x7fu);
    uint16_t *x16 = (uint16_t *)v->xmap;
    for (size_t i = 0; i < (size_t)MAX_TOK * COLS; i++) {
        int val = (int)(rng_next() % 17u) - 8;
        x16[i] = f32_to_f16((float)val / 8.0f);
    }
}

static double run_gemm(Vk *v, int fmt, uint32_t rows, uint32_t B, int reps) {
    VkPipeline pipe = fmt == 0 ? v->pipe_i8 : v->pipe_f16;
    uint32_t tb = fmt == 0 ? 8u : 4u;
    VkCommandBufferAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = v->cpool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    VK_CHECK(vkAllocateCommandBuffers(v->dev, &ai, &cmd));
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl, 0, 1, &v->ds[fmt], 0, NULL);
    uint32_t pc[3] = {rows, COLS, B};
    vkCmdPushConstants(cmd, v->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, pc);
    vkCmdDispatch(cmd, rows, (B + tb - 1u) / tb, 1);
    VK_CHECK(vkEndCommandBuffer(cmd));
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    double t0 = now_s();
    VK_CHECK(vkQueueSubmit(v->queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(v->queue));
    (void)t0;
    double times[9];
    for (int r = 0; r < reps; r++) {
        double s0 = now_s();
        VK_CHECK(vkQueueSubmit(v->queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(v->queue));
        times[r] = now_s() - s0;
    }
    vkFreeCommandBuffers(v->dev, v->cpool, 1, &cmd);
    return median_d(times, reps);
}

static void ufs_stream(const char *path, uint64_t off, size_t len) {
    if (!path) return;
    int fd = open(path, O_RDONLY);
    if (fd < 0) { printf("[ufs] cannot open %s: %s\n", path, strerror(errno)); return; }
    size_t chunk = 4u * 1024u * 1024u;
    uint8_t *buf = malloc(chunk);
    if (!buf) { close(fd); return; }
    double times[3];
    for (int t = 0; t < 3; t++) {
        (void)posix_fadvise(fd, (off_t)off, (off_t)len, POSIX_FADV_DONTNEED);
        double s0 = now_s();
        size_t done = 0;
        while (done < len) {
            size_t n = len - done < chunk ? len - done : chunk;
            ssize_t r = pread(fd, buf, n, (off_t)(off + done));
            if (r <= 0) { fprintf(stderr, "[ufs] pread failed: %s\n", strerror(errno)); break; }
            done += (size_t)r;
        }
        times[t] = now_s() - s0;
        printf("[ufs] trial=%d bytes=%zu ms=%.3f GB/s=%.3f\n", t, done,
               times[t] * 1e3, (double)done / times[t] / 1e9);
    }
    printf("[ufs] median GB/s=%.3f\n", (double)len / median_d(times, 3) / 1e9);
    free(buf);
    close(fd);
}

int main(int argc, char **argv) {
    const char *model = argc > 1 ? argv[1] : NULL;
    uint64_t ufs_off_mb = argc > 2 ? strtoull(argv[2], NULL, 10) : 64ULL;
    Vk v;
    vk_init(&v);
    fill_weights(&v, model, ufs_off_mb * 1024ULL * 1024ULL);
    for (int w = 0; w < 3; w++) (void)run_gemm(&v, 0, 4096, 1024, 1);
    for (int fmt = 0; fmt < 2; fmt++) {
        const char *fname = fmt == 0 ? "int8" : "fp16";
        uint32_t ebytes = fmt == 0 ? 1u : 2u;
        for (int ri = 0; ri < NROWS; ri++) {
            uint32_t rows = ROWS[ri];
            for (int ti = 0; ti < NTOK; ti++) {
                uint32_t B = TOKS[ti];
                int reps = B == 1024 ? 3 : 5;
                double sec = run_gemm(&v, fmt, rows, B, reps);
                double mac = (double)rows * COLS * B;
                printf("RESULT fmt=%s rows=%u cols=%u tokens=%u reps=%d ms=%.3f gmac_s=%.2f weight_gbs=%.2f\n",
                       fname, rows, COLS, B, reps, sec * 1e3,
                       mac / sec / 1e9, mac * ebytes / sec / 1e9);
                fflush(stdout);
            }
        }
    }
    ufs_stream(model, ufs_off_mb * 1024ULL * 1024ULL,
               (size_t)MAX_ROWS * COLS * 2u);
    return 0;
}
