# Qwen4 block 1 and block 2 stage comparison

Date: 2026-12-23. Tools: `tools/qwen4_dump_block_stages.cpp` (llama.cpp
callback dump of every graph tensor for blocks 1 and 2, tokens 9419 then 11,
flash off, F32 KV, 4 threads), `blood/src/qwen4_stack.blood` with
`Q4_STAGE_DIR` set (Blood stage dump, same tokens and layers, no math change),
and `tools/qwen4_stage_compare.py` (per-stage max abs error, relative error,
and ratio to the block input error).

## Commands

```
qwen4_dump_block_stages SHARD1 qwen4-dump/blocks12 9419 11
Q4_STAGE_DIR=qwen4-dump/blood_blocks12 qwen4_stack_stage SHARD1 SHARD2 LAYERS qwen4-dump/layers_noflash /tmp/unused 0
python3 qwen4_stage_compare.py qwen4-dump/blocks12 qwen4-dump/blood_blocks12
```

Block input error is the previous block's final hidden error for the same
token: block 1 uses layer 0 final hidden error (token 0 `5.662441e-7`,
token 1 `8.34465e-7`); block 2 uses layer 1 final hidden error (token 0
`5.72614372e-5`, token 1 `7.14335591e-4`).

## Result

- Strict 10x rule (`stage_err > 10 * block_input_err`): first crossing is
  `attn_hc_in_norm` in both blocks. Block 1: `2.19e-5` token 0 and `1.45e-4`
  token 1 (38.7x and 173.7x input; relative error `4.72e-6`). Block 2:
  `1.03e-3` token 0 and `4.31e-2` token 1 (18.0x and 60.3x input; relative
  error `1.54e-3`). This stage is the RMS norm at the hyper-connection input,
  so the tiny residual error is divided by the small stream RMS. It is
  amplification, not a layout error.
- Block 1 attention stays at the block-input scale: `qkvz` error `2.38e-6`,
  `conv_raw` `3.58e-7`, `state_pre` `0`/`5.96e-8`, `new_state` `5.96e-8`/
  `1.94e-7`, `final_output` `4.77e-7`/`7.15e-7`, `hc_combine` `5.36e-7`/
  `8.34e-7`.
- The first persistent large jump is `ffn_hc_gate` in block 1: token 0
  `3.38554e-4` (598x input, relative `2.218e-5`) and token 1 `9.33752e-2`
  (111,900x input, relative `6.117e-3`). This matches the earlier layer-1
  note: half-integer Q8_K/Q4_K activation ties flip when the input differs by
  ~`1e-5`, and the Q4_K gate projection error jumps to `0.093` for token 1.
  The FFN router and expert sum then carry that error to layer 1 hidden error
  `5.73e-5` (token 0) / `7.14e-4` (token 1).
- Block 2 starts with that layer 1 error; all its attention and FFN stages are
  amplified but stay at relative error ~`0.001` to `0.014`; final layer 2
  hidden error is `3.31e-3` / `3.23e-3` (relative `1.65e-3`).

### MoE top-8 routing

Top-8 ids match exactly for every checked token and block:

- block 1 token 0: `240 245 57 118 242 238 234 84`
- block 1 token 1: `245 57 228 153 118 84 240 185`
- block 2 token 0: `224 211 229 41 177 0 87 220`
- block 2 token 1: `224 206 177 0 211 30 41 3`

Routing is not involved in the drift at blocks 1 and 2. The expert sum error
comes from the upstream hidden error, not from different selected experts.

### Delta-net ordering check

llama.cpp `qwen4exp.cpp` and the CPU `GGML_OP_GATED_DELTA_NET` op use:

1. `beta = sigmoid(beta projection)` (no tanh).
2. `alpha_softplus = softplus(alpha projection + ssm_dt.bias)`.
3. `gate = alpha_softplus * ssm_a` (no tanh).
4. Per head, `decay = exp(gate[h])`; scale the state by `decay` before the
   state read.
5. `sum = dot(decayed_state_row, k)`; `delta = (v - sum) * beta`.
6. `state += delta * k`; `attn_out = dot(state_new_row, q) / sqrt(128)`.

Blood implements the same order: `beta_sigmoid = sigmoid(beta_raw)`,
`a_softplus = softplus(alpha_raw + dt_bias)`, `gate = a_softplus * ssm_a`,
then scales `states` by `exp(gate[h])` before the `k` dot, computes
`delta[j] = (v_conv - sum) * beta_sigmoid`, updates state, and reads with
`q_norm` and scale `1/sqrt(128)`. Beta is applied after the state read in both
engines; the state is not scaled by beta before the read. This ordering is
not the source of the drift.

## Full stage table

```text

=== BLOCK 1  input_err token0=5.662441e-07 token1=8.34465e-07 ===
stage                       err_t0       err_t1       max_err      ref_maxabs   rel_err     ratio_t0    ratio_t1
ple_gate                    2.98023e-08  1.00583e-07  1.00583e-07     0.143411   7.014e-07     0.05263      0.1205
ple_gated_value             5.96046e-08  3.72529e-07  3.72529e-07     0.243448    1.53e-06      0.1053      0.4464
ple_conv_out                3.12924e-07  4.09782e-07  4.09782e-07     0.278354   1.472e-06      0.5526      0.4911
-- (no PLE in block 2) --
attn_hc_in_norm             2.19345e-05  0.000144958  0.000144958      30.7164   4.719e-06       38.74       173.7
attn_hc_norm                1.38283e-05  9.05991e-05  9.05991e-05      36.0857   2.511e-06       24.42       108.6
attn_hc_gate                1.52588e-05  7.62939e-06  1.52588e-05      18.3459   8.317e-07       26.95       9.143
attn_hc_inject              9.53674e-07  1.90735e-06  1.90735e-06      15.5657   1.225e-07       1.684       2.286
attn_hc_mixed               3.18885e-06  1.51992e-06  3.18885e-06      4.40656   7.237e-07       5.632       1.821
qkvz                        2.38419e-06  1.19209e-06  2.38419e-06       9.2098   2.589e-07       4.211       1.429
beta_alpha                  4.76837e-07  2.38419e-07  4.76837e-07      5.72646   8.327e-08      0.8421      0.2857
beta_raw                     3.8743e-07  2.38419e-07   3.8743e-07      3.85381   1.005e-07      0.6842      0.2857
alpha_raw                   4.76837e-07  2.38419e-07  4.76837e-07      5.72646   8.327e-08      0.8421      0.2857
beta_sigmoid                1.19209e-07  1.19209e-07  1.19209e-07     0.979241   1.217e-07      0.2105      0.1429
a_softplus                  1.19209e-07  1.19209e-07  1.19209e-07       1.9074    6.25e-08      0.2105      0.1429
gate                        1.14441e-05   3.8147e-06  1.14441e-05      69.8669   1.638e-07       20.21       4.571
conv_raw                    3.57628e-07  3.57628e-07  3.57628e-07      2.93472   1.219e-07      0.6316      0.4286
conv_silu                   1.04308e-07  1.19209e-07  1.19209e-07     0.579121   2.058e-07      0.1842      0.1429
q_conv                      5.96046e-08   8.9407e-08   8.9407e-08     0.323505   2.764e-07      0.1053      0.1071
k_conv                      7.45058e-08  1.19209e-07  1.19209e-07     0.354574   3.362e-07      0.1316      0.1429
v_conv                      1.04308e-07  1.19209e-07  1.19209e-07     0.579121   2.058e-07      0.1842      0.1429
q_conv_predelta             1.78814e-07  1.78814e-07  1.78814e-07     0.732963    2.44e-07      0.3158      0.2143
k_conv_predelta             1.49012e-07  2.68221e-07  2.68221e-07     0.975736   2.749e-07      0.2632      0.3214
state_pre                             0  5.96046e-08  5.96046e-08     0.282124   2.113e-07           0     0.07143
new_state                   5.96046e-08  1.93715e-07  1.93715e-07     0.421255   4.599e-07      0.1053      0.2321
attn_output                 1.86265e-09  5.58794e-09  5.58794e-09    0.0146761   3.808e-07    0.003289    0.006696
gated_norm_plain            1.90735e-06  2.38419e-06  2.38419e-06      7.96045   2.995e-07       3.368       2.857
z                           1.19209e-06  9.53674e-07  1.19209e-06      4.57436   2.606e-07       2.105       1.143
final_output                4.76837e-07  7.15256e-07  7.15256e-07      7.91865   9.033e-08      0.8421      0.8571
linear_attn_out             8.34465e-07  4.17233e-07  8.34465e-07      2.53869   3.287e-07       1.474         0.5
hc_combine_attn             5.36442e-07  8.34465e-07  8.34465e-07      1.47877   5.643e-07      0.9474           1
ffn_hc_in_norm              9.17912e-06  6.96182e-05  6.96182e-05      30.7188   2.266e-06       16.21       83.43
ffn_hc_norm                 5.72205e-06  4.17233e-05  4.17233e-05      28.8664   1.445e-06       10.11          50
ffn_hc_gate                 0.000338554    0.0933752    0.0933752       15.265    0.006117       597.9   1.119e+05
ffn_hc_inject               0.000133991  0.000853539  0.000853539      13.0674   6.532e-05       236.6        1023
ffn_hc_mixed                 2.5034e-05   0.00426859   0.00426859      2.28377    0.001869       44.21        5115
moe_logits                  2.86102e-05   0.00240517   0.00240517      8.51092   0.0002826       50.53        2882
moe_probs                   8.89413e-08  2.01594e-05  2.01594e-05     0.031076   0.0006487      0.1571       24.16
moe_weights                 8.89413e-08  2.01594e-05  2.01594e-05     0.031076   0.0006487      0.1571       24.16
moe_weights_sum             1.49012e-07  4.45694e-05  4.45694e-05     0.109667   0.0004064      0.2632       53.41
moe_weights_sum_clamped     1.49012e-07  4.45694e-05  4.45694e-05     0.109667   0.0004064      0.2632       53.41
moe_weights_norm            9.98378e-07    0.0001138    0.0001138     0.283366   0.0004016       1.763       136.4
moe_gate                    1.29044e-05     0.009552     0.009552      1.99421     0.00479       22.79   1.145e+04
moe_up                      1.23084e-05   0.00893163   0.00893163      1.90551    0.004687       21.74    1.07e+04
moe_hid                     1.37091e-05    0.0220299    0.0220299      3.34471    0.006586       24.21    2.64e+04
moe_down                    0.000692956   0.00769625   0.00769625     0.613669     0.01254        1224        9223
moe_weighted                6.81712e-05   0.00150739   0.00150739     0.106031     0.01422       120.4        1806
moe_out                     6.79158e-05   0.00214974   0.00214974      0.19108     0.01125       119.9        2576
shared_ffn_gate             1.46516e-05   0.00590238   0.00590238      2.56794    0.002298       25.88        7073
shared_ffn_up                1.0699e-05    0.0077267    0.0077267      2.49945    0.003091       18.89        9259
shared_ffn_swiglu           2.19345e-05   0.00560856   0.00560856      5.96123   0.0009408       38.74        6721
ffn_shexp                   6.19888e-06   0.00753365   0.00753365      1.70812    0.004411       10.95        9028
shared_expert_gate          4.64916e-06  0.000222445  0.000222445      1.65027   0.0001348       8.211       266.6
shared_expert_gate_sigmoid  6.55651e-07  3.00705e-05  3.00705e-05     0.168312   0.0001787       1.158       36.04
ffn_shexp_gated               1.546e-07   0.00121055   0.00121055     0.287497    0.004211       0.273        1451
ffn_out                     6.79027e-05   0.00224075   0.00224075     0.413272    0.005422       119.9        2685
l_last                      5.72614e-05  0.000714336  0.000714336      1.47182   0.0004853       101.1         856
top8 token0 Blood=[240, 245, 57, 118, 242, 238, 234, 84] Ref=[240, 245, 57, 118, 242, 238, 234, 84] match=True
top8 token1 Blood=[245, 57, 228, 153, 118, 84, 240, 185] Ref=[245, 57, 228, 153, 118, 84, 240, 185] match=True
first_past_10x: ('attn_hc_in_norm', 38.73684384056938, 173.71429130490793)

=== BLOCK 2  input_err token0=5.72614372e-05 token1=0.000714335591 ===
stage                       err_t0       err_t1       max_err      ref_maxabs   rel_err     ratio_t0    ratio_t1
-- (no PLE in block 2) --
attn_hc_in_norm              0.00103229    0.0430502    0.0430502       27.998    0.001538       18.03       60.27
attn_hc_norm                 0.00183475    0.0697917    0.0697917      27.2107    0.002565       32.04        97.7
attn_hc_gate                   0.113518     0.183601     0.183601      22.4108    0.008193        1982         257
attn_hc_inject              0.000936508    0.0144091    0.0144091      13.0529    0.001104       16.35       20.17
attn_hc_mixed                 0.0108029    0.0208654    0.0208654      8.57088    0.002434       188.7       29.21
qkvz                          0.0470688    0.0499785    0.0499785      12.5529    0.003981         822       69.97
beta_alpha                   0.00687218    0.0406606    0.0406606      8.14262    0.004994         120       56.92
beta_raw                     0.00353527    0.0225053    0.0225053      4.93625    0.004559       61.74       31.51
alpha_raw                    0.00687218    0.0406606    0.0406606      8.14262    0.004994         120       56.92
beta_sigmoid                0.000580758   0.00309277   0.00309277      0.99287    0.003115       10.14        4.33
a_softplus                   0.00585532    0.0107825    0.0107825      4.08257    0.002641       102.3       15.09
gate                          0.0157351    0.0400372    0.0400372      19.7999    0.002022       274.8       56.05
conv_raw                     0.00782013    0.0125004    0.0125004      4.54379    0.002751       136.6        17.5
conv_silu                     0.0023924   0.00450599   0.00450599     0.954604     0.00472       41.78       6.308
q_conv                        0.0023924   0.00450599   0.00450599     0.720514    0.006254       41.78       6.308
k_conv                       0.00180368   0.00277247   0.00277247      0.63458    0.004369        31.5       3.881
v_conv                       0.00155839   0.00250618   0.00250618     0.954604    0.002625       27.22       3.508
q_conv_predelta               0.0028743   0.00477487   0.00477487     0.794437     0.00601        50.2       6.684
k_conv_predelta              0.00624135   0.00365955   0.00624135     0.855834    0.007293         109       5.123
state_pre                             0   0.00197871   0.00197871     0.216067    0.009158           0        2.77
new_state                    0.00197871    0.0014951   0.00197871     0.249352    0.007935       34.56       2.093
attn_output                 3.88054e-05  4.56423e-05  4.56423e-05    0.0142932    0.003193      0.6777     0.06389
gated_norm_plain              0.0293992    0.0354736    0.0354736      7.97881    0.004446       513.4       49.66
z                               0.02729    0.0403323    0.0403323      4.90528    0.008222       476.6       56.46
final_output                  0.0115681    0.0113187    0.0115681      7.39703    0.001564         202       15.85
linear_attn_out               0.0116372    0.0127861    0.0127861      5.10671    0.002504       203.2        17.9
hc_combine_attn              0.00220531   0.00116437   0.00220531      1.47371    0.001496       38.51        1.63
ffn_hc_in_norm                0.0214498    0.0309024    0.0309024      27.9222    0.001107       374.6       43.26
ffn_hc_norm                   0.0284737    0.0463535    0.0463535      25.9044    0.001789       497.3       64.89
ffn_hc_gate                    0.113984     0.126411     0.126411      12.5094     0.01011        1991         177
ffn_hc_inject                 0.0100293    0.0192146    0.0192146      8.00402    0.002401       175.1        26.9
ffn_hc_mixed                  0.0132687    0.0250173    0.0250173      1.67478     0.01494       231.7       35.02
moe_logits                   0.00664186    0.0197415    0.0197415      7.10605    0.002778         116       27.64
moe_probs                   3.73423e-05  6.33067e-05  6.33067e-05    0.0199659    0.003171      0.6521     0.08862
moe_weights                 3.73423e-05  6.33067e-05  6.33067e-05    0.0199659    0.003171      0.6521     0.08862
moe_weights_sum             7.23228e-05  0.000168584  0.000168584    0.0991047    0.001701       1.263       0.236
moe_weights_sum_clamped     7.23228e-05  0.000168584  0.000168584    0.0991047    0.001701       1.263       0.236
moe_weights_norm            0.000412807  0.000628442  0.000628442     0.230534    0.002726       7.209      0.8798
moe_gate                      0.0217303    0.0259726    0.0259726      2.32246     0.01118       379.5       36.36
moe_up                        0.0175131    0.0202445    0.0202445      2.12058    0.009547       305.8       28.34
moe_hid                       0.0206618    0.0213206    0.0213206      4.07872    0.005227       360.8       29.85
moe_down                      0.0123172    0.0107402    0.0123172      2.75041    0.004478       215.1       15.04
moe_weighted                 0.00295769   0.00212844   0.00295769     0.634062    0.004665       51.65        2.98
moe_out                      0.00297834   0.00305973   0.00305973     0.701398    0.004362       52.01       4.283
shared_ffn_gate                0.022269    0.0185772     0.022269       1.6863     0.01321       388.9       26.01
shared_ffn_up                 0.0140851    0.0299393    0.0299393      2.06755     0.01448         246       41.91
shared_ffn_swiglu             0.0112579    0.0163569    0.0163569      1.13044     0.01447       196.6        22.9
ffn_shexp                    0.00933769    0.0104642    0.0104642     0.722324     0.01449       163.1       14.65
shared_expert_gate          0.000486374   0.00339651   0.00339651      2.08112    0.001632       8.494       4.755
shared_expert_gate_sigmoid  6.89328e-05  0.000334576  0.000334576     0.170868    0.001958       1.204      0.4684
ffn_shexp_gated              0.00159513   0.00118797   0.00159513     0.123422     0.01292       27.86       1.663
ffn_out                       0.0032348   0.00401582   0.00401582     0.716993    0.005601       56.49       5.622
l_last                       0.00331113   0.00323275   0.00331113      2.00515    0.001651       57.82       4.526
top8 token0 Blood=[224, 211, 229, 41, 177, 0, 87, 220] Ref=[224, 211, 229, 41, 177, 0, 87, 220] match=True
top8 token1 Blood=[224, 206, 177, 0, 211, 30, 41, 3] Ref=[224, 206, 177, 0, 211, 30, 41, 3] match=True
first_past_10x: ('attn_hc_in_norm', 18.02771452735671, 60.26607145650915)
```
