# Qwen4-35B-A3B scalar forward: layer 0 and layer 1 reference notes

Model: `Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf` + shard 2
`per_layer_token_embd.weight`. Reference dumps: llama.cpp `qwen4exp` graph,
tokens `9419` then `11`, float32 intermediates in
`/home/yoav/blood/qwen4-dump/out` (stable aliases under `ref/t0`, `ref/t1`).

## Results

Scalar Blood code in `blood/src/qwen4_forward.blood` and
`blood/src/qwen4_kern.blood` (no vectorisation). Every layer-0 stage for both
prompt tokens is within `1e-4` max absolute error against the dumped
llama.cpp tensors:

- Layer 0, token `9419`: max stage error `2.0980835e-5` (`ffn_hc_gate`).
- Layer 0, token `11`: max stage error `2.2888184e-5` (`ffn_hc_gate`).
- Stages compared: HC input norm, HC norm/gate/mixed/inject for attention,
  qkvz, beta/alpha/softplus/gate, conv raw/SiLU, q/k L2 norm, v, delta-net
  state before/after, attention output, gated norm, final ssm input, ssm_out,
  HC combine, FFN HC mix, MoE logits/probs/top-8/weights/gate/up/out, shared
  expert gate/up/down/gate-sigmoid/gated, FFN out, final HC combine/residual.
- Scalar kernels checked against llama.cpp dequant+f32 dot: Q5_K max error
  `0.0`, IQ2_XXS max error `0.0` on 4 rows x 2048/512 cols.

Layer 1 PLE and attention also run (tokens `9419`, `11`):

- PLE n-gram embedding: max error `0.0`.
- PLE gate: `1.0058284e-7`; gated value: `3.7252903e-7`; dilated conv out:
  `4.097819e-7`.
- PLE-added HC input norm: `2.193451e-5` (token 0), `1.449585e-4`
  (token 1; tiny residual amplified by RMS norm).
- Layer-1 attention stages match closely: token 0 max `2.193451e-5` (input
  norm), token 1 max `1.449585e-4` (input norm), all SSM/conv/delta/gated
  stages <= `9.06e-5`.
- Layer-1 FFN token 0 max `3.385544e-4` (`ffn_hc_gate`), token 1 max
  `9.33752e-2` (`ffn_hc_gate`): exact half-integer Q8_0/Q8_K activation ties
  in the reference flip when the upstream hidden differs by `1e-5..1e-4`.
  This is a quantisation-boundary sensitivity, not a layout error.
- Without the PLE table (`role nople`, PLE contribution forced to zero):
  layer-1 input norm error becomes `14.7741` (token 0) and `41.3841`
  (token 1); layer-1 qkvz error `1.756 / 3.018`; layer-1 final residual error
  `0.2579 / 1.5070`. The n-gram PLE contribution is required for layer 1 to
  match. (The PLE table is shard 2, tensor
  `per_layer_token_embd.weight`, dims `[128, 160003584]`, IQ4_NL, 72 bytes per
  row; 16 heads gathered from n-gram hashes: 8 heads for n=2 and 8 for n=3.)

## Exact llama.cpp delta-net state layout

- Tensor: F32, GGML shape `[128, 128, 32]` (ne0=128 key index `i`, ne1=128
  value index `j`, ne2=32 heads), 2,097,152 bytes per recurrent layer.
- Flat index in memory: `idx = (h * 128 + j) * 128 + i`, i.e. head-major,
  then value-row `j`, then key-column `i` contiguous.
- In Blood: one persistent `Vec<f32>` of length 524288 per recurrent layer
  (`state` for layer 0, `state1` for layer 1), kept plain f32.
- Head `h` uses `q`/`k` head `hk = h % 16` (16 key heads, 32 value heads),
  gate `gate[h]`, beta `beta[h]`. For each head:
  - decay: `S[j,i] *= exp(gate[h])` for all `128x128`;
  - write: `delta[j] = (v[h,j] - sum_i S[j,i]*k[hk,i]) * beta[h]`;
    `S[j,i] += delta[j] * k[hk,i]`;
  - read: `out[h,j] = (sum_i S[j,i]*q[hk,i]) / sqrt(128)`.

## Exact llama.cpp hyper-connection stream layout

- Residual streams `res_hc`: GGML shape `[2048, 4]` (ne0=embedding 2048,
  ne1=stream 4), F32, 32768 bytes; flat memory is stream-major:
  `res_hc[s * 2048 + e]`.
- `hc_attn_norm.weight`, `hc_ffn_norm.weight`, `hc_attn_up`/`hc_ffn_up`
  outputs and `hc_*_gate` are the same flat stream-major `[2048, 4]` order
  (`w[s * 2048 + e]`, `gate[s * 2048 + e]`).
- Input norm: per stream s, RMS norm over its 2048 elements with epsilon
  `1e-6`, then multiply by `hc_norm.weight` at `s*2048+e`.
- `hc_*_down_inject.weight` has 260 rows x 8192 cols: first 256 rows are the
  low-rank `lo` projection, rows 256..259 are the 4 stream inject scalars.
  Both are scaled by `1/4` (`lo = silu(0.25*lo_inject)`,
  `inject[s] = 0.25*lo_inject[256+s]`).
- Mix: `hc_mixed[e] = 0.25 * sum_{s=0..3} hc_norm[s,e] * sigmoid(hc_gate[s,e])`.
- Combine: `out[s,e] = residual[s,e] + block_out[e] * 2 * sigmoid(inject[s])`,
  with the injected block output broadcast across the 4 streams.
- Layer-1 PLE is added before the HC mix:
  `res_hc = hidden + (ple_gated_value + ple_conv_out)`, all in the same
  stream-major `[2048,4]` order. PLE head embeddings are head-major
  (`ple_emb[h*128+j]`).

## Recurrent conv history layout

- SSM causal conv state per recurrent layer: GGML shape `[3, 8192]` (ne0=3
  previous time steps oldest..newest, ne1=8192 channels), F32; flat memory
  `state[c*3 + t]` channel-major. The current qkvz value is the 4th sample:
  `out[c] = sum_{k=0..3} w[c*4+k] * value[k]`, where values are
  `[hist0,hist1,hist2,current]`; history advances by one token.
- PLE depthwise dilated conv state: GGML shape `[9, 8192]` (ne0=9 history
  timesteps, ne1=8192 channels), dilation 3, kernel 4; taps at lags
  9,6,3,0 in the `[oldest..newest, current]` stream.
