/* Probe QNN HTP context weights buffer size from a context binary on host.
 * usage: qnn_wbuf_probe <ctx.bin>
 * Tries defer graph init and contextGetProperty without DSP if backend allows.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <dlfcn.h>

#include "QnnInterface.h"
#include "QnnTypes.h"
#include "QnnContext.h"
#include "QnnBackend.h"
#include "QnnDevice.h"
#include "HTP/QnnHtpContext.h"

typedef Qnn_ErrorHandle_t (*get_providers_fn)(const QnnInterface_t***, uint32_t*);

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s <ctx.bin>\n", argv[0]); return 2; }
    void *lib = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) { printf("[error] dlopen: %s\n", dlerror()); return 1; }
    get_providers_fn gp = (get_providers_fn)dlsym(lib, "QnnInterface_getProviders");
    const QnnInterface_t **provs = NULL; uint32_t np = 0;
    if (!gp || gp(&provs, &np) != QNN_SUCCESS || !provs || !np) {
        printf("[error] getProviders rc=%d np=%u\n", gp ? 0 : -1, np); return 1;
    }
    QNN_INTERFACE_VER_TYPE qnn = provs[0]->QNN_INTERFACE_VER_NAME;
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    void *bin = malloc((size_t)n);
    if (!bin || fread(bin, 1, (size_t)n, f) != (size_t)n) { perror("ctx"); return 1; }
    fclose(f);

    Qnn_BackendHandle_t backend = NULL;
    Qnn_ErrorHandle_t rc = qnn.backendCreate(NULL, NULL, &backend);
    printf("backendCreate rc=0x%lx\n", (unsigned long)rc);
    if (rc != QNN_SUCCESS) return 1;
    Qnn_DeviceHandle_t device = NULL;
    rc = qnn.deviceCreate(NULL, NULL, &device);
    printf("deviceCreate rc=0x%lx\n", (unsigned long)rc);
    Qnn_ContextHandle_t ctx = NULL;
    QnnContext_Config_t cfg = QNN_CONTEXT_CONFIG_INIT;
    cfg.option = QNN_CONTEXT_CONFIG_OPTION_DEFER_GRAPH_INIT;
    cfg.isGraphInitDeferred = 1;
    const QnnContext_Config_t *cfgs[] = { &cfg, NULL };
    rc = qnn.contextCreateFromBinary(backend, device, cfgs, bin, (size_t)n, &ctx, NULL);
    printf("contextCreateFromBinary(defer) rc=0x%lx ctx=%p\n", (unsigned long)rc, (void*)ctx);
    if (rc != QNN_SUCCESS) {
        rc = qnn.contextCreateFromBinary(backend, device, NULL, bin, (size_t)n, &ctx, NULL);
        printf("contextCreateFromBinary(no defer) rc=0x%lx ctx=%p\n", (unsigned long)rc, (void*)ctx);
    }
    if (ctx) {
        QnnContext_Property_t cprop = QNN_CONTEXT_PROPERTY_INIT;
        cprop.option = QNN_CONTEXT_PROPERTY_OPTION_CUSTOM;
        QnnContext_Property_t *cprops[] = { &cprop, NULL };
        QnnHtpContext_CustomProperty_t wprop = QNN_HTP_CONTEXT_CUSTOM_PROPERTY_INIT;
        wprop.option = QNN_HTP_CONTEXT_GET_PROP_WEIGHTS_BUFFER_SIZE;
        cprop.customProperty = &wprop;
        rc = qnn.contextGetProperty(ctx, cprops);
        printf("contextGetProperty rc=0x%lx weightsBufferSize=%llu\n",
               (unsigned long)rc, (unsigned long long)wprop.weightsBufferSize);
    }
    return 0;
}
