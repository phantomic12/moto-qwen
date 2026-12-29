#!/usr/bin/env python3
"""Patch a single-MatMul converter cpp for the W8MatMulBlock32 custom op."""
import argparse
import re

ap = argparse.ArgumentParser()
ap.add_argument("cpp_in")
ap.add_argument("cpp_out")
ap.add_argument("--n", type=int, required=True)
ap.add_argument("--k", type=int, required=True)
a = ap.parse_args()
s = open(a.cpp_in).read()

# Converter emits inputs {"x", "W"}; add S and change package/type.
s = s.replace('"x",\n    "W"\n', '"x",\n    "W",\n    "S"\n', 1)
s = s.replace("2, // Num Input Tensor Names", "3, // Num Input Tensor Names", 1)
s = s.replace('"qti.aisw", // Package Name', '"blood.OpPackage", // Package Name')
s = s.replace('"FullyConnected", // Qnn Node Type', '"W8MatMulBlock32", // Qnn Node Type')
# Weight is consumed raw as int8 + separate block scales; use scalar quant.
s = re.sub(
    r'\.quantizeParams= \{ QNN_DEFINITION_DEFINED,\s*QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET,\s*\{\.axisScaleOffsetEncoding= \{[^}]*\}\}\}',
    '.quantizeParams= { QNN_DEFINITION_DEFINED, QNN_QUANTIZATION_ENCODING_SCALE_OFFSET, {.scaleOffsetEncoding= {.scale= 0.0005f, .offset= 0}}}',
    s, count=1)

# Insert addTensor_S before the first addNode function.
idx = s.index("static ModelError_t addNode_")
s_func = f"""static ModelError_t addTensor_S(QnnModel& model){{
  ModelError_t err = MODEL_NO_ERROR;
  uint32_t dimensions_S[] = {{{a.n}, {a.k // 32}}};
  VALIDATE(model.addTensor("S", // Tensor Name
                           (Qnn_Tensor_t) {{
                               .version= QNN_TENSOR_VERSION_2,
                               {{.v2= {{
                                 .id=0,
                                 .name= "S",
                                 .type= QNN_TENSOR_TYPE_STATIC,
                                 .dataFormat= QNN_TENSOR_DATA_FORMAT_DENSE,
                                 .dataType= QNN_DATATYPE_FLOAT_32,
                                 .quantizeParams= {{ QNN_DEFINITION_UNDEFINED,
                                                    QNN_QUANTIZATION_ENCODING_UNDEFINED,
                                                    {{.scaleOffsetEncoding= {{.scale= 0.0f, .offset= 0}}}}}},
                                 .rank= 2,
                                 .dimensions=dimensions_S,
                                 .memType= QNN_TENSORMEMTYPE_RAW,
                                 {{.clientBuf= {{ .data=BINVARSTART(S),
                                                .dataSize=BINLEN(S)}}}},
                                 .isDynamicDimensions= nullptr,
                                 .sparseParams= {{ QNN_SPARSE_LAYOUT_UNDEFINED,
                                                  .hybridCoo= {{.numSpecifiedElements= 0, .numSparseDimensions= 0}}}},
                                 .isProduced= 0}}}}}}
  ), err);
  return err;
}}

"""
s = s[:idx] + s_func + s[idx:]

# Call addTensor_S right after the addTensor_W call in composeGraphs.
key = "VALIDATE(addTensor_W("
p = s.index(key)
line_end = s.index("\n", p)
line = s[p:line_end]
var = line[len(key):line.index(")")]
s = s[:line_end + 1] + f"  VALIDATE(addTensor_S({var}), err);\n" + s[line_end + 1:]
open(a.cpp_out, "w").write(s)
print("patched", a.cpp_out)
