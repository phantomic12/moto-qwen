# Qwen4 forward pass: stage 1 status (stopped at layer 0 state-space)

Date: 2026-12-23. Scope: read-only mapped GGUF; no forward pass beyond the token
embedding lookup. This stage stopped at the first piece that needs a decision:
the layer 0 state-space (delta-net) layer.

## 1. Piece done: token embedding lookup

File: `blood/src/qwen4_forward.blood`, namespace `bl.qwen4forward`.

Usage:
`qwen4_forward SHARD1 SHARD2 embed TOKEN_ID`

- Maps shard 1 read-only with `mmap_ro_os`; shard 2 is not mapped (the 11.5 GB
  PLE n-gram table is excluded).
- Parses the model with `bl.model.parse_model`, finds `token_embd.weight`
  (IQ4_NL, `2048 x 248320`, row `1152` bytes), and dequantizes exactly one row
  into a 2048-float buffer with the llama.cpp IQ4_NL table.
- Other roles, including `layer0`, print
  `stopped before layer0: state-space delta-net step needs a design decision`
  and exit 3. No layer output is guessed.

Run on token `9419` (`Hello`):

```
role: embed
tensor: token_embd.weight type: IQ4_NL rows: 248320 cols: 2048
token_id: 9419 row_bytes: 1152 file_offset: 9476862432
first8: 0.011367202 -0.0043720007 0.018187523 0.006120801 -0.0092686415 -0.0092686415 0.011367202 -0.0155643225
sum: -0.5604087 sumsq: 0.33279768
shard2: not mapped (PLE n-gram table excluded from stage1)
next_role: layer0_ssm not implemented; next piece is layer0 state-space step
```

Independent Python IQ4_NL decode of the same row gives
`first8: 0.011367202 -0.0043720007 0.018187523 0.006120801 -0.0092686415 -0.0092686415 0.011367202 -0.015564322`
and `sum: -0.5604087114`, `sumsq: 0.3327977016`.

Memory check with `/usr/bin/time -v`: exit 0, maximum resident set size
`25760 kB` (25 MiB), wall time `0.02 s`. The 9.7 GB shard is mapped, not read
into RAM.

## 2. Stopped at layer 0: it is a state-space layer

Layer 0 is a recurrent gated delta-net layer, not plain attention. Its weights
in shard 1:

| tensor | type | shape | bytes |
|---|---|---|---:|
| `blk.0.attn_qkv_gate.weight` | Q4_K | 2048x12288 | 14155776 |
| `blk.0.ssm_conv1d.weight` | F32 | 4x8192 | 131072 |
| `blk.0.ssm_beta_alpha.weight` | Q8_0 | 2048x64 | 139264 |
| `blk.0.ssm_dt.bias` | F32 | 32 | 128 |
| `blk.0.ssm_a` | F32 | 32 | 128 |
| `blk.0.ssm_norm.weight` | F32 | 128 | 512 |
| `blk.0.ssm_out.weight` | Q4_K | 4096x2048 | 4718592 |
| `blk.0.hc_attn_norm.weight` | F32 | 8192 | 32768 |
| `blk.0.hc_attn_up.weight` | Q4_K | 256x8192 | 1179648 |
| `blk.0.hc_attn_down_inject.weight` | Q8_0 | 8192x260 | 2263040 |
| `blk.0.hc_ffn_norm.weight` | F32 | 8192 | 32768 |
| `blk.0.hc_ffn_up.weight` | Q4_K | 256x8192 | 1179648 |
| `blk.0.hc_ffn_down_inject.weight` | Q8_0 | 8192x260 | 2263040 |
| `blk.0.ffn_gate_inp.weight` | F32 | 2048x256 | 2097152 |
| `blk.0.ffn_gate_inp_shexp.weight` | F32 | 2048 | 8192 |
| `blk.0.ffn_gate_exps.weight` | IQ1_S | 2048x512x256 | 52428800 |
| `blk.0.ffn_up_exps.weight` | IQ1_S | 2048x512x256 | 52428800 |
| `blk.0.ffn_down_exps.weight` | IQ2_XXS | 512x2048x256 | 69206016 |
| `blk.0.ffn_gate_shexp.weight` | Q5_K | 2048x512 | 720896 |
| `blk.0.ffn_up_shexp.weight` | Q5_K | 2048x512 | 720896 |
| `blk.0.ffn_down_shexp.weight` | Q5_K | 512x2048 | 720896 |

Metadata: `ssm.conv_kernel=4`, `ssm.state_size=128`, `ssm.group_count=16`,
`ssm.time_step_rank=32`, `ssm.inner_size=4096`, hyper-connection count 4
(8192-wide streams), low rank 256.

### How llama.cpp computes one layer 0 step

From `llama.cpp/src/models/qwen4exp.cpp` and `delta-net-base.cpp`:

1. **Hyper-connection mix before the token mixer.** The residual is 4 streams
   of 2048 (`hc=4`, `hc_dim=8192`). Grouped RMSNorm with `hc_attn_norm`, then
   `hc_attn_down_inject` (8192x260) gives low-rank rows and 4 inject rows,
   scaled by `1/4`; SiLU, `hc_attn_up` (256x8192), sigmoid gate; the 4 streams
   are mean-collapsed into the 2048-wide layer input.
2. **QKVZ projection.** `attn_qkv_gate` (2048x12288) produces Q 2048
   (16 heads x 128), K 2048, V 4096 (32 heads x 128), and Z 4096 gate.
3. **Short causal convolution.** Concatenate Q|K|V (8192 channels), prepend the
   3 previous state cells, convolve with `ssm_conv1d` (kernel 4), apply SiLU.
4. **Beta and alpha.** `ssm_beta_alpha` (2048x64) gives 32 beta rows and 32
   alpha rows. `beta = sigmoid(beta)`; `gate = ssm_a * softplus(alpha + ssm_dt.bias)`.
5. **L2 norms and delta-net recurrence.** L2-normalize each head of Q and K.
   The gated delta-net keeps a state per value head (`32` heads, each a
   `128x128` matrix, total 524,288 floats). One step uses the decay
   `exp(gate)`, `beta`, and the rank-1 key/value update; this is implemented in
   llama.cpp by `ggml_gated_delta_net_ext`.
6. **Gated norm and output.** RMSNorm the 32 head outputs with `ssm_norm`
   (128), multiply by `sigmoid(Z)` (sigmoid, not SiLU, for Qwen4), then
   `ssm_out` (4096x2048) projects back to the stream width.
7. **Combine and FFN.** `hc_attn` combine adds the block output to the 4
   streams with `2*sigmoid(inject)` weights. Then the second hyper-connection
   mix (`hc_ffn_*`) feeds the MoE: shared expert Q5_K gate/up/down plus
   top-8 of 256 routed experts (IQ1_S gate/up, IQ2_XXS down), with the
   `ffn_gate_inp` router; `ffn_gate_inp_shexp` gates the shared expert.

This is the first decision point. Blood has no Q5_K or IQ2_XXS matvec kernel
yet, no delta-net/conv-state implementation, and no hyper-connection stream
layout. Those choices (state layout, concurrency, and which quant kernels to
write first) should be made before adding the layer 0 code.

## 3. Layer pieces done

- Token embedding lookup: done and checked (see section 1).
- Layer 0 state-space layer: stopped before coding; weights and llama.cpp
  one-step math recorded above.
- Attention layer, expert mix, output head: not started in this stage.

## 4. Top-5 logits versus llama.cpp

Not reached. No logits were produced because layer 0 is the first blocked
piece. No comparison is reported.

## 5. Missing n-gram table

Not run in stage 1. `per_layer_token_embd.weight` (shard 2, 11.5 GB) is not
mapped. The PLE layer list is `[1]`, so layer 0 does not read the n-gram table;
it would first change the layer 1 input. Its effect on final top-5 logits is
therefore also not measured yet; that comparison needs the forward pass to get
past layer 0 and layer 1.

## 6. Next unknown

The next unknown is the layer 0 gated delta-net step in Blood: exact state and
conv layout, plus the kernels needed to read Q4_K/Q8_0/Q5_K/IQ1_S/IQ2_XXS
weights without loading the model into RAM. Stop here for the design decision.
