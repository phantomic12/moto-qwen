// Custom HTP op: y[B,N] = x[B,K] @ (W[N,K] * block_scale[N,K/32]).
// W is one int8 static tensor in [N,K] raw layout; S is float32 [N,K/32].
// This is a scalar reference implementation to test the OpPackage path and
// single-FC graph. It is not an optimized HVX kernel.
#include <cmath>
#include <cstdint>

#include "HTP/core/constraints.h"
#include "HTP/core/op_package_feature_support.h"
#include "HTP/core/op_register_ext.h"
#include "HTP/core/optimize.h"
#include "HTP/core/simple_reg.h"

BEGIN_PKG_OP_DEFINITION(PKG_W8MatMulBlock32);

struct MatShape { int present[4]; int n; };
static inline int two_dims(const Tensor &t, int out[2]) {
  auto d = t.dims();
  int n = 0;
  for (int i = 0; i < 4; ++i) if (d[i] > 1) { if (n < 2) out[n] = (int)d[i]; ++n; }
  return n;
}

int w8matmulImpl(Tensor &out, const Tensor &x, const Tensor &w, const Tensor &sc) {
  auto xd = x.dims();
  auto od = out.dims();
  int xdims[2] = {1, 1}, odims[2] = {1, 1};
  two_dims(x, xdims);
  two_dims(out, odims);
  int B = xdims[0], K = xdims[1];
  int N = odims[1];
  if (B <= 0 || K <= 0 || N <= 0 || (K % 32) != 0) return 1;
  int kb_n = K / 32;
  const int8_t *wp = (const int8_t *)w.raw_data_const();
  const float *sp = (const float *)sc.raw_data_const();

  // Positions of the two non-1 dims in the 4D HTP core tensor.
  int xpos[2] = {0, 1}, opos[2] = {0, 1}, xn = 0, on = 0;
  for (int i = 0; i < 4; ++i) {
    if (xd[i] > 1) { if (xn < 2) xpos[xn] = i; ++xn; }
    if (od[i] > 1) { if (on < 2) opos[on] = i; ++on; }
  }
  float xrow[2048];
  for (int b = 0; b < B; ++b) {
    int xc[4] = {0, 0, 0, 0};
    if (xn >= 2) { xc[xpos[0]] = b; }
    for (int k = 0; k < K; ++k) {
      if (xn >= 2) xc[xpos[1]] = k;
      xrow[k] = (float)x(xc[0], xc[1], xc[2], xc[3]);
    }
    for (int n = 0; n < N; ++n) {
      float sum = 0.0f;
      const int8_t *wn = wp + (size_t)n * (size_t)K;
      const float *sn = sp + (size_t)n * (size_t)kb_n;
      for (int kb = 0; kb < kb_n; ++kb) {
        float d = 0.0f;
        const int8_t *wq = wn + kb * 32;
        const float *xq = xrow + kb * 32;
        for (int j = 0; j < 32; ++j) d += xq[j] * (float)wq[j];
        sum += d * sn[kb];
      }
      int oc[4] = {0, 0, 0, 0};
      if (on >= 2) { oc[opos[0]] = b; oc[opos[1]] = n; }
      out(oc[0], oc[1], oc[2], oc[3]) = sum;
    }
  }
  return 0;
}

DEF_PACKAGE_OP(w8matmulImpl, "W8MatMulBlock32")
DEF_TENSOR_PROPERTIES(Op("W8MatMulBlock32", "x", "w", "sc"),
                      Flat("x", "w", "sc", "*"),
                      MainMemory("x", "w", "sc", "*"))
END_PKG_OP_DEFINITION(PKG_W8MatMulBlock32);
