#include <stdio.h>
#include <stddef.h>
#include "QnnInterface.h"
#include "QnnTypes.h"
#include "System/QnnSystemInterface.h"
#include "System/QnnSystemContext.h"
int main(void) {
    printf("#define Q4_QNN_INTERFACE_SIZE %zu\n", sizeof(QnnInterface_t));
    printf("#define Q4_QNN_IFACE_OFF_FUNCS %zu\n", offsetof(QnnInterface_t, QNN_INTERFACE_VER_NAME));
#define IFOFF(f) printf("#define Q4_QNN_IFACE_OFF_%s %zu\n", #f, offsetof(QnnInterface_t, QNN_INTERFACE_VER_NAME) + offsetof(QNN_INTERFACE_VER_TYPE, f))
    IFOFF(backendCreate);
    IFOFF(deviceCreate);
    IFOFF(contextCreateFromBinary);
    IFOFF(graphRetrieve);
    IFOFF(graphExecute);
    IFOFF(backendFree);
    IFOFF(deviceFree);
    IFOFF(contextFree);
    printf("#define Q4_QNN_SYSIFACE_SIZE %zu\n", sizeof(QnnSystemInterface_t));
    printf("#define Q4_QNN_SYSIFACE_OFF_FUNCS %zu\n", offsetof(QnnSystemInterface_t, QNN_SYSTEM_INTERFACE_VER_NAME));
#define SOFF(f) printf("#define Q4_QNN_SYSIFACE_OFF_%s %zu\n", #f, offsetof(QnnSystemInterface_t, QNN_SYSTEM_INTERFACE_VER_NAME) + offsetof(QNN_SYSTEM_INTERFACE_VER_TYPE, f))
    SOFF(systemContextCreate);
    SOFF(systemContextGetBinaryInfo);
    SOFF(systemContextFree);
    printf("#define Q4_QNN_TENSOR_SIZE %zu\n", sizeof(Qnn_Tensor_t));
    printf("#define Q4_QNN_TENSOR_OFF_VERSION %zu\n", offsetof(Qnn_Tensor_t, version));
    printf("#define Q4_QNN_TENSOR_OFF_V2 %zu\n", offsetof(Qnn_Tensor_t, v2));
    printf("#define Q4_QNN_TENSOR_V2_SIZE %zu\n", sizeof(Qnn_TensorV2_t));
#define TOFF(f) printf("#define Q4_QNN_TV2_OFF_%s %zu\n", #f, offsetof(Qnn_Tensor_t, v2) + offsetof(Qnn_TensorV2_t, f))
    TOFF(type);
    TOFF(dataType);
    TOFF(quantizeParams);
    TOFF(rank);
    TOFF(dimensions);
    TOFF(memType);
    TOFF(clientBuf);
    printf("#define Q4_QNN_TV2_OFF_QUANT_ENC %zu\n", offsetof(Qnn_Tensor_t, v2) + offsetof(Qnn_TensorV2_t, quantizeParams) + offsetof(Qnn_QuantizeParams_t, quantizationEncoding));
    printf("#define Q4_QNN_TV2_OFF_QUANT_SCALE %zu\n", offsetof(Qnn_Tensor_t, v2) + offsetof(Qnn_TensorV2_t, quantizeParams) + offsetof(Qnn_QuantizeParams_t, scaleOffsetEncoding) + offsetof(Qnn_ScaleOffset_t, scale));
    printf("#define Q4_QNN_TV2_OFF_QUANT_OFFSET %zu\n", offsetof(Qnn_Tensor_t, v2) + offsetof(Qnn_TensorV2_t, quantizeParams) + offsetof(Qnn_QuantizeParams_t, scaleOffsetEncoding) + offsetof(Qnn_ScaleOffset_t, offset));
    printf("#define Q4_QNN_TV2_OFF_BUF_DATA %zu\n", offsetof(Qnn_Tensor_t, v2) + offsetof(Qnn_TensorV2_t, clientBuf) + offsetof(Qnn_ClientBuffer_t, data));
    printf("#define Q4_QNN_TV2_OFF_BUF_SIZE %zu\n", offsetof(Qnn_Tensor_t, v2) + offsetof(Qnn_TensorV2_t, clientBuf) + offsetof(Qnn_ClientBuffer_t, dataSize));
    printf("#define Q4_QNN_BININFO_SIZE %zu\n", sizeof(QnnSystemContext_BinaryInfo_t));
    printf("#define Q4_QNN_BININFO_OFF_VERSION %zu\n", offsetof(QnnSystemContext_BinaryInfo_t, version));
    printf("#define Q4_QNN_BININFO_OFF_V1 %zu\n", offsetof(QnnSystemContext_BinaryInfo_t, contextBinaryInfoV1));
    printf("#define Q4_QNN_BININFO_OFF_V2 %zu\n", offsetof(QnnSystemContext_BinaryInfo_t, contextBinaryInfoV2));
    printf("#define Q4_QNN_BININFO_OFF_V3 %zu\n", offsetof(QnnSystemContext_BinaryInfo_t, contextBinaryInfoV3));
#define BOFF(v, f) printf("#define Q4_QNN_BININFO_%s_OFF_%s %zu\n", #v, #f, offsetof(QnnSystemContext_BinaryInfo_t, contextBinaryInfo##v) + offsetof(QnnSystemContext_BinaryInfo##v##_t, f))
    BOFF(V1, numGraphs); BOFF(V1, graphs);
    BOFF(V2, numGraphs); BOFF(V2, graphs);
    BOFF(V3, numGraphs); BOFF(V3, graphs);
    printf("#define Q4_QNN_GRAPHINFO_SIZE %zu\n", sizeof(QnnSystemContext_GraphInfo_t));
    printf("#define Q4_QNN_GRAPHINFO_OFF_VERSION %zu\n", offsetof(QnnSystemContext_GraphInfo_t, version));
    printf("#define Q4_QNN_GRAPHINFO_OFF_V1 %zu\n", offsetof(QnnSystemContext_GraphInfo_t, graphInfoV1));
    printf("#define Q4_QNN_GRAPHINFO_V1_OFF_NAME %zu\n", offsetof(QnnSystemContext_GraphInfo_t, graphInfoV1) + offsetof(QnnSystemContext_GraphInfoV1_t, graphName));
    printf("#define Q4_QNN_GRAPHINFO_V1_OFF_NUM_IN %zu\n", offsetof(QnnSystemContext_GraphInfo_t, graphInfoV1) + offsetof(QnnSystemContext_GraphInfoV1_t, numGraphInputs));
    printf("#define Q4_QNN_GRAPHINFO_V1_OFF_INPUTS %zu\n", offsetof(QnnSystemContext_GraphInfo_t, graphInfoV1) + offsetof(QnnSystemContext_GraphInfoV1_t, graphInputs));
    printf("#define Q4_QNN_GRAPHINFO_V1_OFF_NUM_OUT %zu\n", offsetof(QnnSystemContext_GraphInfo_t, graphInfoV1) + offsetof(QnnSystemContext_GraphInfoV1_t, numGraphOutputs));
    printf("#define Q4_QNN_GRAPHINFO_V1_OFF_OUTPUTS %zu\n", offsetof(QnnSystemContext_GraphInfo_t, graphInfoV1) + offsetof(QnnSystemContext_GraphInfoV1_t, graphOutputs));
    return 0;
}
