# Qwen4 support in Blood: step one, read-only loader

Date: 2026-12-23. Scope: read-only inspection of the real 2-shard Qwen4-35B-A3B
UD-IQ1_S GGUF that the phone serves. No forward pass, no tensors dequantized,
no change to the phone node or its files.

## 1. Model opened

- Phone path: `/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf`
  and `...-00002-of-00002.gguf`. The phone's `llama-server-pager` (PID 6824) serves
  these with the embedded model chat template, `--reasoning off`,
  `--no-reasoning-preserve`, `-c 12288`, `-ctk q4_0 -ctv q4_0`, and
  `-ot per_layer_token_embd=CPU`.
- Host files already present at `/home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/`;
  no adb pull was needed. Byte sizes match the phone:
  - shard 1: `9752076384` bytes, sha256 `4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee`
  - shard 2: `11520258240` bytes, sha256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808db4b4`
- Loader: `blood/src/qwen4_read.blood` using the new `bl.model` support for
  `qwen4exp` (`ARCH_QWEN4EXP`), metadata keys, token types, chat-template span,
  and all Qwen4 tensor quant types (including IQ4_NL, IQ4_XS, IQ2_XXS, IQ2_XS,
  IQ1_M, BF16). Build:
  `BLOOD_STD_STORE=/home/yoav/blood/dev-std-store /home/yoav/blood/blood-stage1 build bl.qwen4read.main --release -o bin/qwen4_read`

## 2. Architecture as read

| field | value |
|---|---|
| `general.architecture` | `qwen4exp` |
| blocks / layers | `41` (recurrent layers 30, full-attention layers 11; layer 40 is the MTP/nextn block) |
| hidden size | `2048` |
| expert FFN width | `512` (shared expert width `512`) |
| attention heads / KV heads | `16` / `2` |
| key length / value length | `256` / `256` |
| rope dimension count / theta | `64` / `10000000.0` |
| RMS epsilon | `1e-6` |
| experts / top-k | `256` / `8` |
| context length | `1048576` |
| full-attention interval | `4` (full attention at layers 3,7,...,39,40) |
| hyper-connections | `4` streams, low rank `256` |
| PLE | n-gram `3`, `8` heads per n-gram, per-layer input width `128` |
| tokenizer | `gpt2` BPE, pre `qwen4`; `248320` tokens, `247587` merges |
| embeddings / output head | `token_embd.weight` IQ4_NL `248320x2048` = `286064640` B; `output.weight` Q4_K `248320x2048` = `286064640` B |
| extra shard 2 tensor | `per_layer_token_embd.weight` IQ4_NL `160003584x128` = `11520258048` B (PLE n-gram table) |

## 3. Tensor roles result

- **912 tensors total** (911 in shard 1, 1 in shard 2). Every tensor maps to a
  forward-pass role; **unmapped tensors: 0**.
- **Expert tensors:** `7,851,737,088` bytes (`7.31 GiB`), from 41 layers each
  with gate/up/down arrays of 256 experts. **All other weights:**
  `13,409,590,784` bytes (`12.49 GiB`), including the `11,520,258,048`-byte PLE
  n-gram table in shard 2. Dense weights excluding that PLE table:
  `1,889,332,736` bytes (`1.76 GiB`).
- Role summary (full per-tensor table is in the printed loader report below):

| role | count | bytes |
|---|---:|---:|
| token embeddings | 1 | 286064640 |
| output head | 1 | 286064640 |
| output hyper-connection | 3 | 4489216 |
| per-layer token embedding (PLE n-gram table) | 1 | 11520258048 |
| PLE key/value/conv/norm | 6 | 42106880 |
| MoE router (gate + shared gate input) | 82 | 86319104 |
| expert gate | 41 | 2432696320 |
| expert up | 41 | 2432696320 |
| expert down | 41 | 2986344448 |
| shared expert gate/up/down | 123 | 88276992 |
| full-attention q/k/v/o | 44 | 202768384 |
| full-attention q/k norm | 22 | 22528 |
| QSA indexer q/k/norm | 44 | 28847104 |
| recurrent qkv+gate projection | 30 | 424673280 |
| recurrent SSM conv/dt/a/beta_alpha/norm/out | 180 | 149690880 |
| hyper-connection attn/ffn norm/up/down_inject | 246 | 282857472 |
| MTP nextn mixer/proj | 6 | 7151616 |

Quant bytes in shard 1 + shard 2: F32 `93199872`, F16 `65536`, Q8_0 `189677568`,
Q4_K `1428590592`, Q5_K `273940480`, IQ2_XXS `3321888768`, IQ2_XS `620756992`,
IQ1_S `2516582400`, IQ4_NL `11806322688`, IQ1_M `939524096`, BF16 `70778880`.
Total tensor bytes: `21,261,327,872` (`19.80 GiB`).

## 4. Tokenizer result

Loaded from the same GGUF (`tokenizer.ggml.tokens`, `merges`, `token_type`, pre
`qwen4`) and implemented in Blood with the Qwen4 pre-tokenizer rules
(byte-level GPT-2 mapping, contractions, letters/marks, single-number split,
optional-space punctuation runs, whitespace/newline runs), `ignore_merges`
whole-word lookup, BPE merges, special control-token parsing, and decode.

Compared with llama.cpp using the same model file (vocab-only load,
`llama_tokenize(add_special=false, parse_special=true)` and
`llama_detokenize(remove_special=false, unparse_special=true)`) on 10 strings
plus the phone node's rendered chat prompt: **11/11 exact encode matches and
11/11 exact byte-for-byte decode round-trips. First mismatch: none.**

The phone chat template is the model's embedded `tokenizer.chat_template`
(`11373` bytes); `--reasoning off` and `--no-reasoning-preserve` render a prompt
with `reasoning_effort=off`, `preserve_thinking=false`,
`add_generation_prompt=true`:

```
<|im_start|>system
Reasoning effort is set to off.<|im_end|>
<|im_start|>user
What is 2+2?<|im_end|>
<|im_start|>assistant
<think></think>
```

The 11 case token IDs and round-trip results are in the loader report below
(`CASE 0`..`CASE 10`); the llama.cpp reference produced identical `CASE` lines.

## 5. Memory table

Phone budget reference: total RAM `7,479,660 kB` (~`7.13 GiB`). Weights are
`21,261,327,872` B (`19.80 GiB`) so the PLE table and experts cannot all stay
resident.

| item | bytes | MiB |
|---|---:|---:|
| all weights | 21,261,327,872 | 20,276 |
| expert weights (41 layers x 256 experts) | 7,851,737,088 | 7,488 |
| non-expert weights (incl. PLE table) | 13,409,590,784 | 12,788 |
| q8 KV at 12,288 context | 155,713,536 | 148.5 |
| stream top-8 experts per token (average) | 245,366,784 | 234 |

Math:

- **q8 KV at 12k**: 11 full-attention layers x 2 KV heads x (256 key + 256
  value) = `11,264` values/token. Blood q8_0 stores 1 byte/value + f32 scale
  per 32 values = `12,672` bytes/token. At `12,288` tokens:
  `12,672 * 12,288 = 155,713,536` bytes (`148.5 MiB`). Recurrent SSM state is
  fixed-size per layer and is not in this KV line; QSA indexer keys are a small
  extra cache.
- **Flash stream per token**: top-8 of 256 experts = `1/32` of expert weight
  bytes on average: `7,851,737,088 / 32 = 245,366,784` bytes (`234 MiB`) per
  token. Per-layer quant mix varies (layer ranges 0-23 IQ1_S/IQ2_XXS, 24-31
  IQ1_M/IQ2_XXS, 32-39 IQ2_XXS/IQ2_XS, layer 40 Q4_K MTP), so actual bytes vary
  with the selected experts' layers.
- Non-expert dense weights excluding the lazily row-read PLE n-gram table are
  `1,889,332,736` bytes (`1.76 GiB`), leaving room on the phone alongside the
  expert cache and KV.

## 6. Printed loader report

Full stdout of:

```sh
qwen4_read /home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf            /home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf
```

```text
Qwen4 read-only loader report
arch_id: 3
architecture: qwen4exp
layer_count: 41
hidden_size: 2048
expert_ffn_size: 512
shared_expert_ffn_size: 512
head_count: 16
head_count_kv: 2
key_length: 256
value_length: 256
rope_dimension_count: 64
rope_theta: 10000000.0
rms_epsilon: 1e-6
expert_count: 256
expert_used_count: 8
context_length: 1048576
full_attention_interval: 4
nextn_predict_layers: 1
hyper_connection_count: 4
ple_ngram_size: 3
ple_embedding_length: 128
token_count: 248320
merge_count: 247587
token_type_count: 248320
chat_template_bytes: 11373
pre_tokenizer_bytes: 5
shard1_tensors: 911
shard2_tensors: 1

TENSOR ROLE SUMMARY
role | count | bytes
token embeddings | 1 | 286064640
output head | 1 | 286064640
output hyper-connection | 3 | 4489216
per-layer token embedding (PLE n-gram table) | 1 | 11520258048
PLE key/value/conv/norm | 6 | 42106880
MoE router | 82 | 86319104
expert gate | 41 | 2432696320
expert up | 41 | 2432696320
expert down | 41 | 2986344448
shared expert gate/up/down | 123 | 88276992
full-attention q/k/v/o | 44 | 202768384
full-attention q/k norm | 22 | 22528
QSA indexer q/k/norm | 44 | 28847104
recurrent qkv+gate projection | 30 | 424673280
recurrent SSM conv/dt/a/beta_alpha/norm/out | 180 | 149690880
hyper-connection attn/ffn norm/up/down_inject | 246 | 282857472
MTP nextn mixer/proj | 6 | 7151616
total_tensors: 912
total_bytes: 21261327872
shard1_bytes: 9741069824
shard2_bytes: 11520258048
expert_bytes: 7851737088
rest_bytes: 13409590784
unmapped_tensors: 0
type_bytes: F32=93199872 F16=65536 Q8_0=189677568 Q4_K=1428590592 Q5_K=273940480 IQ2_XXS=3321888768 IQ2_XS=620756992 IQ1_S=2516582400 IQ4_NL=11806322688 IQ1_M=939524096 BF16=70778880

MEMORY TABLE
item | bytes | MiB
all weights | 21261327872 | 20276
expert weights | 7851737088 | 7488
non-expert weights | 13409590784 | 12788
q8 KV at 12288 ctx | 155713536 | 148
stream top-8 experts per token | 245366784 | 234
attention layers: 11 of 41
experts: 256 top-k: 8
kv_values_per_token: 11264 q8_bytes_per_token: 12672

TENSOR TABLE (all tensors, shard1 then shard2)
idx | name | type | shape | bytes | role
s1:0 | blk.0.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:1 | blk.0.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:2 | blk.0.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:3 | blk.0.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:4 | blk.0.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:5 | blk.0.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:6 | blk.0.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:7 | blk.0.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:8 | blk.0.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:9 | blk.0.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:10 | blk.0.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:11 | blk.1.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:12 | blk.1.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:13 | blk.1.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:14 | blk.1.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:15 | blk.1.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:16 | blk.1.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:17 | blk.1.ple_conv1d.weight | F16 | 4x8192 | 65536 | PLE key/value/conv/norm
s1:18 | blk.1.ple_key.weight | BF16 | 2048x8192 | 33554432 | PLE key/value/conv/norm
s1:19 | blk.1.ple_norm_conv.weight | F32 | 8192 | 32768 | PLE key/value/conv/norm
s1:20 | blk.1.ple_norm_key.weight | F32 | 8192 | 32768 | PLE key/value/conv/norm
s1:21 | blk.1.ple_norm_query.weight | F32 | 8192 | 32768 | PLE key/value/conv/norm
s1:22 | blk.1.ple_value.weight | BF16 | 2048x2048 | 8388608 | PLE key/value/conv/norm
s1:23 | blk.1.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:24 | blk.1.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:25 | blk.1.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:26 | blk.1.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:27 | blk.1.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:28 | blk.10.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:29 | blk.10.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:30 | blk.10.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:31 | blk.10.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:32 | blk.10.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:33 | blk.10.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:34 | blk.10.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:35 | blk.10.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:36 | blk.10.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:37 | blk.10.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:38 | blk.10.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:39 | blk.11.attn_k_norm.weight | F32 | 256 | 1024 | full-attention q/k norm
s1:40 | blk.11.attn_q_norm.weight | F32 | 256 | 1024 | full-attention q/k norm
s1:41 | blk.11.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:42 | blk.11.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:43 | blk.11.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:44 | blk.11.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:45 | blk.11.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:46 | blk.11.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:47 | blk.11.indexer.k_norm.weight | F32 | 128 | 512 | QSA indexer q/k/norm
s1:48 | blk.11.indexer.k_proj.weight | BF16 | 2048x128 | 524288 | QSA indexer q/k/norm
s1:49 | blk.11.indexer.q_norm.weight | F32 | 128 | 512 | QSA indexer q/k/norm
s1:50 | blk.11.indexer.q_proj.weight | BF16 | 2048x512 | 2097152 | QSA indexer q/k/norm
s1:51 | blk.12.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:52 | blk.12.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:53 | blk.12.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:54 | blk.12.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:55 | blk.12.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:56 | blk.12.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:57 | blk.12.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:58 | blk.12.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:59 | blk.12.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:60 | blk.12.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:61 | blk.12.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:62 | blk.13.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:63 | blk.13.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:64 | blk.13.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:65 | blk.13.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:66 | blk.13.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:67 | blk.13.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:68 | blk.13.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:69 | blk.13.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:70 | blk.13.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:71 | blk.13.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:72 | blk.13.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:73 | blk.14.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:74 | blk.14.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:75 | blk.14.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:76 | blk.14.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:77 | blk.14.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:78 | blk.14.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:79 | blk.14.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:80 | blk.14.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:81 | blk.14.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:82 | blk.14.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:83 | blk.14.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:84 | blk.15.attn_k_norm.weight | F32 | 256 | 1024 | full-attention q/k norm
s1:85 | blk.15.attn_q_norm.weight | F32 | 256 | 1024 | full-attention q/k norm
s1:86 | blk.15.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:87 | blk.15.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:88 | blk.15.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:89 | blk.15.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:90 | blk.15.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:91 | blk.15.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:92 | blk.15.indexer.k_norm.weight | F32 | 128 | 512 | QSA indexer q/k/norm
s1:93 | blk.15.indexer.k_proj.weight | BF16 | 2048x128 | 524288 | QSA indexer q/k/norm
s1:94 | blk.15.indexer.q_norm.weight | F32 | 128 | 512 | QSA indexer q/k/norm
s1:95 | blk.15.indexer.q_proj.weight | BF16 | 2048x512 | 2097152 | QSA indexer q/k/norm
s1:96 | blk.16.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:97 | blk.16.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:98 | blk.16.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:99 | blk.16.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:100 | blk.16.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:101 | blk.16.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:102 | blk.16.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:103 | blk.16.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:104 | blk.16.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:105 | blk.16.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:106 | blk.16.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:107 | blk.17.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:108 | blk.17.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:109 | blk.17.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:110 | blk.17.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:111 | blk.17.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:112 | blk.17.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:113 | blk.17.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:114 | blk.17.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:115 | blk.17.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:116 | blk.17.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:117 | blk.17.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:118 | blk.18.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:119 | blk.18.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:120 | blk.18.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:121 | blk.18.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:122 | blk.18.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:123 | blk.18.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:124 | blk.18.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:125 | blk.18.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:126 | blk.18.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:127 | blk.18.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:128 | blk.18.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:129 | blk.19.attn_k_norm.weight | F32 | 256 | 1024 | full-attention q/k norm
s1:130 | blk.19.attn_q_norm.weight | F32 | 256 | 1024 | full-attention q/k norm
s1:131 | blk.19.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:132 | blk.19.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:133 | blk.19.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:134 | blk.19.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:135 | blk.19.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:136 | blk.19.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:137 | blk.19.indexer.k_norm.weight | F32 | 128 | 512 | QSA indexer q/k/norm
s1:138 | blk.19.indexer.k_proj.weight | BF16 | 2048x128 | 524288 | QSA indexer q/k/norm
s1:139 | blk.19.indexer.q_norm.weight | F32 | 128 | 512 | QSA indexer q/k/norm
s1:140 | blk.19.indexer.q_proj.weight | BF16 | 2048x512 | 2097152 | QSA indexer q/k/norm
s1:141 | blk.2.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:142 | blk.2.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:143 | blk.2.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:144 | blk.2.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:145 | blk.2.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:146 | blk.2.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:147 | blk.2.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:148 | blk.2.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:149 | blk.2.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:150 | blk.2.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:151 | blk.2.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:152 | blk.20.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:153 | blk.20.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:154 | blk.20.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:155 | blk.20.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:156 | blk.20.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:157 | blk.20.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:158 | blk.20.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:159 | blk.20.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:160 | blk.20.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:161 | blk.20.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:162 | blk.20.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:163 | blk.21.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:164 | blk.21.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:165 | blk.21.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:166 | blk.21.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:167 | blk.21.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:168 | blk.21.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:169 | blk.21.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:170 | blk.21.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:171 | blk.21.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:172 | blk.21.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:173 | blk.21.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:174 | blk.22.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:175 | blk.22.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:176 | blk.22.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:177 | blk.22.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:178 | blk.22.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:179 | blk.22.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:180 | blk.22.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:181 | blk.22.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:182 | blk.22.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:183 | blk.22.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:184 | blk.22.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:185 | blk.23.attn_k_norm.weight | F32 | 256 | 1024 | full-attention q/k norm
s1:186 | blk.23.attn_q_norm.weight | F32 | 256 | 1024 | full-attention q/k norm
s1:187 | blk.23.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:188 | blk.23.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:189 | blk.23.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:190 | blk.23.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:191 | blk.23.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:192 | blk.23.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:193 | blk.23.indexer.k_norm.weight | F32 | 128 | 512 | QSA indexer q/k/norm
s1:194 | blk.23.indexer.k_proj.weight | BF16 | 2048x128 | 524288 | QSA indexer q/k/norm
s1:195 | blk.23.indexer.q_norm.weight | F32 | 128 | 512 | QSA indexer q/k/norm
s1:196 | blk.23.indexer.q_proj.weight | BF16 | 2048x512 | 2097152 | QSA indexer q/k/norm
s1:197 | blk.24.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:198 | blk.24.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:199 | blk.24.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:200 | blk.24.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:201 | blk.24.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:202 | blk.24.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:203 | blk.24.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:204 | blk.24.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:205 | blk.24.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:206 | blk.24.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:207 | blk.24.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:208 | blk.25.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:209 | blk.25.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:210 | blk.25.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:211 | blk.25.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:212 | blk.25.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:213 | blk.25.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:214 | blk.25.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:215 | blk.25.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:216 | blk.25.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:217 | blk.25.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:218 | blk.25.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:219 | blk.26.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:220 | blk.26.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:221 | blk.26.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:222 | blk.26.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:223 | blk.26.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:224 | blk.26.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:225 | blk.26.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:226 | blk.26.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:227 | blk.26.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:228 | blk.26.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:229 | blk.26.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:230 | blk.27.attn_k_norm.weight | F32 | 256 | 1024 | full-attention q/k norm
s1:231 | blk.27.attn_q_norm.weight | F32 | 256 | 1024 | full-attention q/k norm
s1:232 | blk.27.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:233 | blk.27.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:234 | blk.27.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:235 | blk.27.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:236 | blk.27.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:237 | blk.27.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:238 | blk.27.indexer.k_norm.weight | F32 | 128 | 512 | QSA indexer q/k/norm
s1:239 | blk.27.indexer.k_proj.weight | BF16 | 2048x128 | 524288 | QSA indexer q/k/norm
s1:240 | blk.27.indexer.q_norm.weight | F32 | 128 | 512 | QSA indexer q/k/norm
s1:241 | blk.27.indexer.q_proj.weight | BF16 | 2048x512 | 2097152 | QSA indexer q/k/norm
s1:242 | blk.28.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:243 | blk.28.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:244 | blk.28.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:245 | blk.28.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:246 | blk.28.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:247 | blk.28.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:248 | blk.28.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:249 | blk.28.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:250 | blk.28.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:251 | blk.28.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:252 | blk.28.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:253 | blk.29.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:254 | blk.29.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:255 | blk.29.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:256 | blk.29.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:257 | blk.29.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:258 | blk.29.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:259 | blk.29.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:260 | blk.29.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:261 | blk.29.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:262 | blk.29.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:263 | blk.29.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:264 | blk.3.attn_k_norm.weight | F32 | 256 | 1024 | full-attention q/k norm
s1:265 | blk.3.attn_q_norm.weight | F32 | 256 | 1024 | full-attention q/k norm
s1:266 | blk.3.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:267 | blk.3.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:268 | blk.3.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:269 | blk.3.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:270 | blk.3.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:271 | blk.3.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:272 | blk.3.indexer.k_norm.weight | F32 | 128 | 512 | QSA indexer q/k/norm
s1:273 | blk.3.indexer.k_proj.weight | BF16 | 2048x128 | 524288 | QSA indexer q/k/norm
s1:274 | blk.3.indexer.q_norm.weight | F32 | 128 | 512 | QSA indexer q/k/norm
s1:275 | blk.3.indexer.q_proj.weight | BF16 | 2048x512 | 2097152 | QSA indexer q/k/norm
s1:276 | blk.30.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:277 | blk.30.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:278 | blk.30.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:279 | blk.30.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:280 | blk.30.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:281 | blk.30.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:282 | blk.30.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:283 | blk.30.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:284 | blk.30.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:285 | blk.30.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:286 | blk.30.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:287 | blk.31.attn_k_norm.weight | F32 | 256 | 1024 | full-attention q/k norm
s1:288 | blk.31.attn_q_norm.weight | F32 | 256 | 1024 | full-attention q/k norm
s1:289 | blk.31.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:290 | blk.31.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:291 | blk.31.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:292 | blk.31.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:293 | blk.31.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:294 | blk.31.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:295 | blk.31.indexer.k_norm.weight | F32 | 128 | 512 | QSA indexer q/k/norm
s1:296 | blk.31.indexer.k_proj.weight | BF16 | 2048x128 | 524288 | QSA indexer q/k/norm
s1:297 | blk.31.indexer.q_norm.weight | F32 | 128 | 512 | QSA indexer q/k/norm
s1:298 | blk.31.indexer.q_proj.weight | BF16 | 2048x512 | 2097152 | QSA indexer q/k/norm
s1:299 | blk.32.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:300 | blk.32.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:301 | blk.32.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:302 | blk.32.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:303 | blk.32.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:304 | blk.32.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:305 | blk.32.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:306 | blk.32.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:307 | blk.32.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:308 | blk.32.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:309 | blk.32.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:310 | blk.33.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:311 | blk.33.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:312 | blk.33.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:313 | blk.33.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:314 | blk.33.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:315 | blk.33.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:316 | blk.33.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:317 | blk.33.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:318 | blk.33.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:319 | blk.33.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:320 | blk.33.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:321 | blk.34.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:322 | blk.34.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:323 | blk.34.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:324 | blk.34.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:325 | blk.34.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:326 | blk.34.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:327 | blk.34.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:328 | blk.34.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:329 | blk.34.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:330 | blk.34.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:331 | blk.34.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:332 | blk.35.attn_k_norm.weight | F32 | 256 | 1024 | full-attention q/k norm
s1:333 | blk.35.attn_q_norm.weight | F32 | 256 | 1024 | full-attention q/k norm
s1:334 | blk.35.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:335 | blk.35.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:336 | blk.35.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:337 | blk.35.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:338 | blk.35.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:339 | blk.35.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:340 | blk.35.indexer.k_norm.weight | F32 | 128 | 512 | QSA indexer q/k/norm
s1:341 | blk.35.indexer.k_proj.weight | BF16 | 2048x128 | 524288 | QSA indexer q/k/norm
s1:342 | blk.35.indexer.q_norm.weight | F32 | 128 | 512 | QSA indexer q/k/norm
s1:343 | blk.35.indexer.q_proj.weight | BF16 | 2048x512 | 2097152 | QSA indexer q/k/norm
s1:344 | blk.36.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:345 | blk.36.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:346 | blk.36.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:347 | blk.36.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:348 | blk.36.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:349 | blk.36.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:350 | blk.36.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:351 | blk.36.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:352 | blk.36.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:353 | blk.36.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:354 | blk.36.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:355 | blk.37.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:356 | blk.37.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:357 | blk.37.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:358 | blk.37.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:359 | blk.37.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:360 | blk.37.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:361 | blk.37.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:362 | blk.37.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:363 | blk.37.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:364 | blk.37.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:365 | blk.37.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:366 | blk.38.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:367 | blk.38.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:368 | blk.38.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:369 | blk.38.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:370 | blk.38.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:371 | blk.38.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:372 | blk.38.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:373 | blk.38.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:374 | blk.38.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:375 | blk.38.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:376 | blk.38.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:377 | blk.39.attn_k_norm.weight | F32 | 256 | 1024 | full-attention q/k norm
s1:378 | blk.39.attn_q_norm.weight | F32 | 256 | 1024 | full-attention q/k norm
s1:379 | blk.39.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:380 | blk.39.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:381 | blk.39.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:382 | blk.39.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:383 | blk.39.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:384 | blk.39.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:385 | blk.39.indexer.k_norm.weight | F32 | 128 | 512 | QSA indexer q/k/norm
s1:386 | blk.39.indexer.k_proj.weight | BF16 | 2048x128 | 524288 | QSA indexer q/k/norm
s1:387 | blk.39.indexer.q_norm.weight | F32 | 128 | 512 | QSA indexer q/k/norm
s1:388 | blk.39.indexer.q_proj.weight | BF16 | 2048x512 | 2097152 | QSA indexer q/k/norm
s1:389 | blk.4.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:390 | blk.4.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:391 | blk.4.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:392 | blk.4.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:393 | blk.4.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:394 | blk.4.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:395 | blk.4.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:396 | blk.4.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:397 | blk.4.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:398 | blk.4.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:399 | blk.4.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:400 | blk.5.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:401 | blk.5.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:402 | blk.5.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:403 | blk.5.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:404 | blk.5.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:405 | blk.5.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:406 | blk.5.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:407 | blk.5.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:408 | blk.5.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:409 | blk.5.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:410 | blk.5.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:411 | blk.6.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:412 | blk.6.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:413 | blk.6.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:414 | blk.6.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:415 | blk.6.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:416 | blk.6.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:417 | blk.6.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:418 | blk.6.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:419 | blk.6.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:420 | blk.6.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:421 | blk.6.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:422 | blk.7.attn_k_norm.weight | F32 | 256 | 1024 | full-attention q/k norm
s1:423 | blk.7.attn_q_norm.weight | F32 | 256 | 1024 | full-attention q/k norm
s1:424 | blk.7.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:425 | blk.7.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:426 | blk.7.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:427 | blk.7.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:428 | blk.7.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:429 | blk.7.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:430 | blk.7.indexer.k_norm.weight | F32 | 128 | 512 | QSA indexer q/k/norm
s1:431 | blk.7.indexer.k_proj.weight | BF16 | 2048x128 | 524288 | QSA indexer q/k/norm
s1:432 | blk.7.indexer.q_norm.weight | F32 | 128 | 512 | QSA indexer q/k/norm
s1:433 | blk.7.indexer.q_proj.weight | BF16 | 2048x512 | 2097152 | QSA indexer q/k/norm
s1:434 | blk.8.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:435 | blk.8.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:436 | blk.8.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:437 | blk.8.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:438 | blk.8.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:439 | blk.8.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:440 | blk.8.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:441 | blk.8.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:442 | blk.8.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:443 | blk.8.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:444 | blk.8.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:445 | blk.9.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:446 | blk.9.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:447 | blk.9.hc_attn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:448 | blk.9.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:449 | blk.9.hc_ffn_down_inject.weight | Q8_0 | 8192x260 | 2263040 | hyper-connection attn/ffn norm/up/down_inject
s1:450 | blk.9.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:451 | blk.9.ssm_a | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:452 | blk.9.ssm_beta_alpha.weight | Q8_0 | 2048x64 | 139264 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:453 | blk.9.ssm_conv1d.weight | F32 | 4x8192 | 131072 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:454 | blk.9.ssm_dt.bias | F32 | 32 | 128 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:455 | blk.9.ssm_norm.weight | F32 | 128 | 512 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:456 | output_hc_down.weight | Q8_0 | 8192x256 | 2228224 | output hyper-connection
s1:457 | output_hc_norm.weight | F32 | 8192 | 32768 | output hyper-connection
s1:458 | output_hc_up.weight | Q8_0 | 256x8192 | 2228224 | output hyper-connection
s1:459 | blk.0.ffn_gate_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert gate
s1:460 | blk.0.ffn_up_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert up
s1:461 | blk.1.ffn_gate_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert gate
s1:462 | blk.1.ffn_up_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert up
s1:463 | blk.2.ffn_gate_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert gate
s1:464 | blk.2.ffn_up_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert up
s1:465 | blk.3.ffn_gate_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert gate
s1:466 | blk.3.ffn_up_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert up
s1:467 | blk.4.ffn_gate_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert gate
s1:468 | blk.4.ffn_up_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert up
s1:469 | blk.5.ffn_gate_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert gate
s1:470 | blk.5.ffn_up_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert up
s1:471 | blk.6.ffn_gate_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert gate
s1:472 | blk.6.ffn_up_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert up
s1:473 | blk.7.ffn_gate_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert gate
s1:474 | blk.7.ffn_up_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert up
s1:475 | blk.10.ffn_gate_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert gate
s1:476 | blk.10.ffn_up_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert up
s1:477 | blk.11.ffn_gate_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert gate
s1:478 | blk.11.ffn_up_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert up
s1:479 | blk.12.ffn_gate_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert gate
s1:480 | blk.12.ffn_up_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert up
s1:481 | blk.13.ffn_gate_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert gate
s1:482 | blk.13.ffn_up_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert up
s1:483 | blk.14.ffn_gate_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert gate
s1:484 | blk.14.ffn_up_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert up
s1:485 | blk.15.ffn_gate_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert gate
s1:486 | blk.15.ffn_up_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert up
s1:487 | blk.8.ffn_gate_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert gate
s1:488 | blk.8.ffn_up_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert up
s1:489 | blk.9.ffn_gate_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert gate
s1:490 | blk.9.ffn_up_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert up
s1:491 | blk.16.ffn_gate_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert gate
s1:492 | blk.16.ffn_up_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert up
s1:493 | blk.17.ffn_gate_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert gate
s1:494 | blk.17.ffn_up_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert up
s1:495 | blk.18.ffn_gate_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert gate
s1:496 | blk.18.ffn_up_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert up
s1:497 | blk.19.ffn_gate_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert gate
s1:498 | blk.19.ffn_up_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert up
s1:499 | blk.20.ffn_gate_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert gate
s1:500 | blk.20.ffn_up_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert up
s1:501 | blk.21.ffn_gate_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert gate
s1:502 | blk.21.ffn_up_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert up
s1:503 | blk.22.ffn_gate_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert gate
s1:504 | blk.22.ffn_up_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert up
s1:505 | blk.23.ffn_gate_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert gate
s1:506 | blk.23.ffn_up_exps.weight | IQ1_S | 2048x512x256 | 52428800 | expert up
s1:507 | blk.24.ffn_gate_exps.weight | IQ1_M | 2048x512x256 | 58720256 | expert gate
s1:508 | blk.24.ffn_up_exps.weight | IQ1_M | 2048x512x256 | 58720256 | expert up
s1:509 | blk.25.ffn_gate_exps.weight | IQ1_M | 2048x512x256 | 58720256 | expert gate
s1:510 | blk.25.ffn_up_exps.weight | IQ1_M | 2048x512x256 | 58720256 | expert up
s1:511 | blk.26.ffn_gate_exps.weight | IQ1_M | 2048x512x256 | 58720256 | expert gate
s1:512 | blk.26.ffn_up_exps.weight | IQ1_M | 2048x512x256 | 58720256 | expert up
s1:513 | blk.27.ffn_gate_exps.weight | IQ1_M | 2048x512x256 | 58720256 | expert gate
s1:514 | blk.27.ffn_up_exps.weight | IQ1_M | 2048x512x256 | 58720256 | expert up
s1:515 | blk.28.ffn_gate_exps.weight | IQ1_M | 2048x512x256 | 58720256 | expert gate
s1:516 | blk.28.ffn_up_exps.weight | IQ1_M | 2048x512x256 | 58720256 | expert up
s1:517 | blk.29.ffn_gate_exps.weight | IQ1_M | 2048x512x256 | 58720256 | expert gate
s1:518 | blk.29.ffn_up_exps.weight | IQ1_M | 2048x512x256 | 58720256 | expert up
s1:519 | blk.30.ffn_gate_exps.weight | IQ1_M | 2048x512x256 | 58720256 | expert gate
s1:520 | blk.30.ffn_up_exps.weight | IQ1_M | 2048x512x256 | 58720256 | expert up
s1:521 | blk.31.ffn_gate_exps.weight | IQ1_M | 2048x512x256 | 58720256 | expert gate
s1:522 | blk.31.ffn_up_exps.weight | IQ1_M | 2048x512x256 | 58720256 | expert up
s1:523 | blk.32.ffn_gate_exps.weight | IQ2_XXS | 2048x512x256 | 69206016 | expert gate
s1:524 | blk.32.ffn_up_exps.weight | IQ2_XXS | 2048x512x256 | 69206016 | expert up
s1:525 | blk.33.ffn_gate_exps.weight | IQ2_XXS | 2048x512x256 | 69206016 | expert gate
s1:526 | blk.33.ffn_up_exps.weight | IQ2_XXS | 2048x512x256 | 69206016 | expert up
s1:527 | blk.34.ffn_gate_exps.weight | IQ2_XXS | 2048x512x256 | 69206016 | expert gate
s1:528 | blk.34.ffn_up_exps.weight | IQ2_XXS | 2048x512x256 | 69206016 | expert up
s1:529 | blk.35.ffn_gate_exps.weight | IQ2_XXS | 2048x512x256 | 69206016 | expert gate
s1:530 | blk.35.ffn_up_exps.weight | IQ2_XXS | 2048x512x256 | 69206016 | expert up
s1:531 | blk.36.ffn_gate_exps.weight | IQ2_XXS | 2048x512x256 | 69206016 | expert gate
s1:532 | blk.36.ffn_up_exps.weight | IQ2_XXS | 2048x512x256 | 69206016 | expert up
s1:533 | blk.37.ffn_gate_exps.weight | IQ2_XXS | 2048x512x256 | 69206016 | expert gate
s1:534 | blk.37.ffn_up_exps.weight | IQ2_XXS | 2048x512x256 | 69206016 | expert up
s1:535 | blk.38.ffn_gate_exps.weight | IQ2_XXS | 2048x512x256 | 69206016 | expert gate
s1:536 | blk.38.ffn_up_exps.weight | IQ2_XXS | 2048x512x256 | 69206016 | expert up
s1:537 | blk.39.ffn_gate_exps.weight | IQ2_XXS | 2048x512x256 | 69206016 | expert gate
s1:538 | blk.39.ffn_up_exps.weight | IQ2_XXS | 2048x512x256 | 69206016 | expert up
s1:539 | blk.0.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:540 | blk.1.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:541 | blk.2.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:542 | blk.3.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:543 | blk.4.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:544 | blk.5.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:545 | blk.6.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:546 | blk.7.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:547 | blk.10.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:548 | blk.11.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:549 | blk.12.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:550 | blk.13.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:551 | blk.14.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:552 | blk.15.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:553 | blk.8.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:554 | blk.9.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:555 | blk.16.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:556 | blk.17.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:557 | blk.18.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:558 | blk.19.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:559 | blk.20.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:560 | blk.21.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:561 | blk.22.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:562 | blk.23.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:563 | blk.24.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:564 | blk.25.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:565 | blk.26.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:566 | blk.27.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:567 | blk.28.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:568 | blk.29.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:569 | blk.30.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:570 | blk.31.ffn_down_exps.weight | IQ2_XXS | 512x2048x256 | 69206016 | expert down
s1:571 | blk.32.ffn_down_exps.weight | IQ2_XS | 512x2048x256 | 77594624 | expert down
s1:572 | blk.33.ffn_down_exps.weight | IQ2_XS | 512x2048x256 | 77594624 | expert down
s1:573 | blk.34.ffn_down_exps.weight | IQ2_XS | 512x2048x256 | 77594624 | expert down
s1:574 | blk.35.ffn_down_exps.weight | IQ2_XS | 512x2048x256 | 77594624 | expert down
s1:575 | blk.36.ffn_down_exps.weight | IQ2_XS | 512x2048x256 | 77594624 | expert down
s1:576 | blk.37.ffn_down_exps.weight | IQ2_XS | 512x2048x256 | 77594624 | expert down
s1:577 | blk.38.ffn_down_exps.weight | IQ2_XS | 512x2048x256 | 77594624 | expert down
s1:578 | blk.39.ffn_down_exps.weight | IQ2_XS | 512x2048x256 | 77594624 | expert down
s1:579 | blk.0.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:580 | blk.0.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:581 | blk.0.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:582 | blk.1.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:583 | blk.1.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:584 | blk.1.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:585 | blk.10.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:586 | blk.10.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:587 | blk.10.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:588 | blk.11.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:589 | blk.11.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:590 | blk.11.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:591 | blk.12.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:592 | blk.12.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:593 | blk.12.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:594 | blk.13.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:595 | blk.13.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:596 | blk.13.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:597 | blk.14.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:598 | blk.14.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:599 | blk.14.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:600 | blk.15.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:601 | blk.15.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:602 | blk.15.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:603 | blk.16.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:604 | blk.16.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:605 | blk.16.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:606 | blk.17.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:607 | blk.17.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:608 | blk.17.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:609 | blk.18.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:610 | blk.18.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:611 | blk.18.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:612 | blk.19.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:613 | blk.19.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:614 | blk.19.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:615 | blk.2.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:616 | blk.2.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:617 | blk.2.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:618 | blk.20.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:619 | blk.20.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:620 | blk.20.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:621 | blk.21.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:622 | blk.21.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:623 | blk.21.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:624 | blk.22.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:625 | blk.22.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:626 | blk.22.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:627 | blk.23.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:628 | blk.23.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:629 | blk.23.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:630 | blk.24.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:631 | blk.24.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:632 | blk.24.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:633 | blk.25.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:634 | blk.25.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:635 | blk.25.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:636 | blk.26.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:637 | blk.26.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:638 | blk.26.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:639 | blk.27.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:640 | blk.27.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:641 | blk.27.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:642 | blk.28.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:643 | blk.28.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:644 | blk.28.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:645 | blk.29.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:646 | blk.29.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:647 | blk.29.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:648 | blk.3.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:649 | blk.3.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:650 | blk.3.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:651 | blk.30.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:652 | blk.30.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:653 | blk.30.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:654 | blk.31.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:655 | blk.31.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:656 | blk.31.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:657 | blk.32.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:658 | blk.32.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:659 | blk.32.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:660 | blk.33.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:661 | blk.33.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:662 | blk.33.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:663 | blk.34.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:664 | blk.34.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:665 | blk.34.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:666 | blk.35.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:667 | blk.35.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:668 | blk.35.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:669 | blk.36.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:670 | blk.36.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:671 | blk.36.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:672 | blk.37.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:673 | blk.37.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:674 | blk.37.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:675 | blk.38.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:676 | blk.38.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:677 | blk.38.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:678 | blk.39.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:679 | blk.39.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:680 | blk.39.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:681 | blk.4.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:682 | blk.4.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:683 | blk.4.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:684 | blk.5.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:685 | blk.5.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:686 | blk.5.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:687 | blk.6.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:688 | blk.6.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:689 | blk.6.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:690 | blk.7.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:691 | blk.7.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:692 | blk.7.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:693 | blk.8.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:694 | blk.8.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:695 | blk.8.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:696 | blk.9.ffn_down_shexp.weight | Q5_K | 512x2048 | 720896 | shared expert gate/up/down
s1:697 | blk.9.ffn_gate_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:698 | blk.9.ffn_up_shexp.weight | Q5_K | 2048x512 | 720896 | shared expert gate/up/down
s1:699 | blk.0.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:700 | blk.1.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:701 | blk.10.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:702 | blk.12.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:703 | blk.13.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:704 | blk.14.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:705 | blk.16.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:706 | blk.17.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:707 | blk.18.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:708 | blk.2.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:709 | blk.20.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:710 | blk.21.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:711 | blk.22.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:712 | blk.24.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:713 | blk.25.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:714 | blk.26.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:715 | blk.28.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:716 | blk.29.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:717 | blk.30.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:718 | blk.32.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:719 | blk.33.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:720 | blk.34.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:721 | blk.36.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:722 | blk.37.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:723 | blk.38.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:724 | blk.4.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:725 | blk.5.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:726 | blk.6.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:727 | blk.8.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:728 | blk.9.attn_qkv_gate.weight | Q4_K | 2048x12288 | 14155776 | recurrent qkv+gate projection
s1:729 | blk.0.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:730 | blk.1.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:731 | blk.10.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:732 | blk.12.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:733 | blk.13.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:734 | blk.14.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:735 | blk.16.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:736 | blk.17.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:737 | blk.18.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:738 | blk.2.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:739 | blk.20.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:740 | blk.21.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:741 | blk.22.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:742 | blk.24.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:743 | blk.25.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:744 | blk.26.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:745 | blk.28.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:746 | blk.29.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:747 | blk.30.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:748 | blk.32.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:749 | blk.33.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:750 | blk.34.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:751 | blk.36.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:752 | blk.37.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:753 | blk.38.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:754 | blk.4.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:755 | blk.5.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:756 | blk.6.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:757 | blk.8.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:758 | blk.9.ssm_out.weight | Q4_K | 4096x2048 | 4718592 | recurrent SSM conv/dt/a/beta_alpha/norm/out
s1:759 | blk.11.attn_k.weight | Q5_K | 2048x512 | 720896 | full-attention q/k/v/o
s1:760 | blk.11.attn_output.weight | Q5_K | 4096x2048 | 5767168 | full-attention q/k/v/o
s1:761 | blk.11.attn_q.weight | Q5_K | 2048x8192 | 11534336 | full-attention q/k/v/o
s1:762 | blk.11.attn_v.weight | Q5_K | 2048x512 | 720896 | full-attention q/k/v/o
s1:763 | blk.15.attn_k.weight | Q5_K | 2048x512 | 720896 | full-attention q/k/v/o
s1:764 | blk.15.attn_output.weight | Q5_K | 4096x2048 | 5767168 | full-attention q/k/v/o
s1:765 | blk.15.attn_q.weight | Q5_K | 2048x8192 | 11534336 | full-attention q/k/v/o
s1:766 | blk.15.attn_v.weight | Q5_K | 2048x512 | 720896 | full-attention q/k/v/o
s1:767 | blk.19.attn_k.weight | Q5_K | 2048x512 | 720896 | full-attention q/k/v/o
s1:768 | blk.19.attn_output.weight | Q5_K | 4096x2048 | 5767168 | full-attention q/k/v/o
s1:769 | blk.19.attn_q.weight | Q5_K | 2048x8192 | 11534336 | full-attention q/k/v/o
s1:770 | blk.19.attn_v.weight | Q5_K | 2048x512 | 720896 | full-attention q/k/v/o
s1:771 | blk.23.attn_k.weight | Q5_K | 2048x512 | 720896 | full-attention q/k/v/o
s1:772 | blk.23.attn_output.weight | Q5_K | 4096x2048 | 5767168 | full-attention q/k/v/o
s1:773 | blk.23.attn_q.weight | Q5_K | 2048x8192 | 11534336 | full-attention q/k/v/o
s1:774 | blk.23.attn_v.weight | Q5_K | 2048x512 | 720896 | full-attention q/k/v/o
s1:775 | blk.27.attn_k.weight | Q5_K | 2048x512 | 720896 | full-attention q/k/v/o
s1:776 | blk.27.attn_output.weight | Q5_K | 4096x2048 | 5767168 | full-attention q/k/v/o
s1:777 | blk.27.attn_q.weight | Q5_K | 2048x8192 | 11534336 | full-attention q/k/v/o
s1:778 | blk.27.attn_v.weight | Q5_K | 2048x512 | 720896 | full-attention q/k/v/o
s1:779 | blk.3.attn_k.weight | Q5_K | 2048x512 | 720896 | full-attention q/k/v/o
s1:780 | blk.3.attn_output.weight | Q5_K | 4096x2048 | 5767168 | full-attention q/k/v/o
s1:781 | blk.3.attn_q.weight | Q5_K | 2048x8192 | 11534336 | full-attention q/k/v/o
s1:782 | blk.3.attn_v.weight | Q5_K | 2048x512 | 720896 | full-attention q/k/v/o
s1:783 | blk.31.attn_k.weight | Q5_K | 2048x512 | 720896 | full-attention q/k/v/o
s1:784 | blk.31.attn_output.weight | Q5_K | 4096x2048 | 5767168 | full-attention q/k/v/o
s1:785 | blk.31.attn_q.weight | Q5_K | 2048x8192 | 11534336 | full-attention q/k/v/o
s1:786 | blk.31.attn_v.weight | Q5_K | 2048x512 | 720896 | full-attention q/k/v/o
s1:787 | blk.35.attn_k.weight | Q5_K | 2048x512 | 720896 | full-attention q/k/v/o
s1:788 | blk.35.attn_output.weight | Q5_K | 4096x2048 | 5767168 | full-attention q/k/v/o
s1:789 | blk.35.attn_q.weight | Q5_K | 2048x8192 | 11534336 | full-attention q/k/v/o
s1:790 | blk.35.attn_v.weight | Q5_K | 2048x512 | 720896 | full-attention q/k/v/o
s1:791 | blk.39.attn_k.weight | Q5_K | 2048x512 | 720896 | full-attention q/k/v/o
s1:792 | blk.39.attn_output.weight | Q5_K | 4096x2048 | 5767168 | full-attention q/k/v/o
s1:793 | blk.39.attn_q.weight | Q5_K | 2048x8192 | 11534336 | full-attention q/k/v/o
s1:794 | blk.39.attn_v.weight | Q5_K | 2048x512 | 720896 | full-attention q/k/v/o
s1:795 | blk.7.attn_k.weight | Q5_K | 2048x512 | 720896 | full-attention q/k/v/o
s1:796 | blk.7.attn_output.weight | Q5_K | 4096x2048 | 5767168 | full-attention q/k/v/o
s1:797 | blk.7.attn_q.weight | Q5_K | 2048x8192 | 11534336 | full-attention q/k/v/o
s1:798 | blk.7.attn_v.weight | Q5_K | 2048x512 | 720896 | full-attention q/k/v/o
s1:799 | blk.0.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:800 | blk.0.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:801 | blk.1.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:802 | blk.1.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:803 | blk.10.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:804 | blk.10.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:805 | blk.11.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:806 | blk.11.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:807 | blk.12.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:808 | blk.12.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:809 | blk.13.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:810 | blk.13.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:811 | blk.14.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:812 | blk.14.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:813 | blk.15.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:814 | blk.15.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:815 | blk.16.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:816 | blk.16.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:817 | blk.17.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:818 | blk.17.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:819 | blk.18.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:820 | blk.18.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:821 | blk.19.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:822 | blk.19.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:823 | blk.2.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:824 | blk.2.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:825 | blk.20.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:826 | blk.20.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:827 | blk.21.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:828 | blk.21.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:829 | blk.22.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:830 | blk.22.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:831 | blk.23.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:832 | blk.23.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:833 | blk.24.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:834 | blk.24.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:835 | blk.25.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:836 | blk.25.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:837 | blk.26.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:838 | blk.26.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:839 | blk.27.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:840 | blk.27.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:841 | blk.28.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:842 | blk.28.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:843 | blk.29.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:844 | blk.29.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:845 | blk.3.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:846 | blk.3.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:847 | blk.30.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:848 | blk.30.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:849 | blk.31.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:850 | blk.31.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:851 | blk.32.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:852 | blk.32.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:853 | blk.33.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:854 | blk.33.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:855 | blk.34.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:856 | blk.34.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:857 | blk.35.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:858 | blk.35.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:859 | blk.36.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:860 | blk.36.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:861 | blk.37.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:862 | blk.37.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:863 | blk.38.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:864 | blk.38.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:865 | blk.39.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:866 | blk.39.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:867 | blk.4.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:868 | blk.4.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:869 | blk.5.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:870 | blk.5.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:871 | blk.6.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:872 | blk.6.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:873 | blk.7.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:874 | blk.7.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:875 | blk.8.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:876 | blk.8.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:877 | blk.9.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:878 | blk.9.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:879 | blk.40.attn_k.weight | Q4_K | 2048x512 | 589824 | full-attention q/k/v/o
s1:880 | blk.40.attn_k_norm.weight | F32 | 256 | 1024 | full-attention q/k norm
s1:881 | blk.40.attn_output.weight | Q4_K | 4096x2048 | 4718592 | full-attention q/k/v/o
s1:882 | blk.40.attn_q.weight | Q4_K | 2048x8192 | 9437184 | full-attention q/k/v/o
s1:883 | blk.40.attn_q_norm.weight | F32 | 256 | 1024 | full-attention q/k norm
s1:884 | blk.40.attn_v.weight | Q4_K | 2048x512 | 589824 | full-attention q/k/v/o
s1:885 | blk.40.ffn_down_exps.weight | Q4_K | 512x2048x256 | 150994944 | expert down
s1:886 | blk.40.ffn_down_shexp.weight | Q4_K | 512x2048 | 589824 | shared expert gate/up/down
s1:887 | blk.40.ffn_gate_exps.weight | Q4_K | 2048x512x256 | 150994944 | expert gate
s1:888 | blk.40.ffn_gate_inp.weight | F32 | 2048x256 | 2097152 | MoE router
s1:889 | blk.40.ffn_gate_inp_shexp.weight | F32 | 2048 | 8192 | MoE router
s1:890 | blk.40.ffn_gate_shexp.weight | Q4_K | 2048x512 | 589824 | shared expert gate/up/down
s1:891 | blk.40.ffn_up_exps.weight | Q4_K | 2048x512x256 | 150994944 | expert up
s1:892 | blk.40.ffn_up_shexp.weight | Q4_K | 2048x512 | 589824 | shared expert gate/up/down
s1:893 | blk.40.hc_attn_down_inject.weight | Q4_K | 8192x260 | 1198080 | hyper-connection attn/ffn norm/up/down_inject
s1:894 | blk.40.hc_attn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:895 | blk.40.hc_attn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:896 | blk.40.hc_ffn_down_inject.weight | Q4_K | 8192x260 | 1198080 | hyper-connection attn/ffn norm/up/down_inject
s1:897 | blk.40.hc_ffn_norm.weight | F32 | 8192 | 32768 | hyper-connection attn/ffn norm/up/down_inject
s1:898 | blk.40.hc_ffn_up.weight | Q4_K | 256x8192 | 1179648 | hyper-connection attn/ffn norm/up/down_inject
s1:899 | blk.40.indexer.k_norm.weight | F32 | 128 | 512 | QSA indexer q/k/norm
s1:900 | blk.40.indexer.k_proj.weight | BF16 | 2048x128 | 524288 | QSA indexer q/k/norm
s1:901 | blk.40.indexer.q_norm.weight | F32 | 128 | 512 | QSA indexer q/k/norm
s1:902 | blk.40.indexer.q_proj.weight | BF16 | 2048x512 | 2097152 | QSA indexer q/k/norm
s1:903 | blk.40.nextn.eh_proj.weight | Q4_K | 4096x2048 | 4718592 | MTP nextn mixer/proj
s1:904 | blk.40.nextn.enorm.weight | F32 | 2048 | 8192 | MTP nextn mixer/proj
s1:905 | blk.40.nextn.hc_head_down.weight | Q4_K | 8192x256 | 1179648 | MTP nextn mixer/proj
s1:906 | blk.40.nextn.hc_head_norm.weight | F32 | 8192 | 32768 | MTP nextn mixer/proj
s1:907 | blk.40.nextn.hc_head_up.weight | Q4_K | 256x8192 | 1179648 | MTP nextn mixer/proj
s1:908 | blk.40.nextn.hnorm.weight | F32 | 8192 | 32768 | MTP nextn mixer/proj
s1:909 | output.weight | Q4_K | 2048x248320 | 286064640 | output head
s1:910 | token_embd.weight | IQ4_NL | 2048x248320 | 286064640 | token embeddings
s2:0 | per_layer_token_embd.weight | IQ4_NL | 128x160003584 | 11520258048 | per-layer token embedding (PLE n-gram table)

TOKENIZER PARITY CASES (llama.cpp reference compared separately)
CASE 0 N=4 IDS=9419,11,1814,0 ROUNDTRIP=1
CASE 1 N=10 IDS=760,3841,13477,37550,33075,888,279,15217,5388,13 ROUNDTRIP=1
CASE 2 N=29 IDS=49752,15574,15339,1167,16451,19,12,18,20,33,6481,18,33,75862,20819,48,16,1063,506,220,16,13,20,21,17,20,25833,86,13 ROUNDTRIP=1
CASE 3 N=26 IDS=727,15336,1393,1590,198,262,460,307,413,307,361,220,17,745,15336,1393,12,16,8,478,15336,1393,12,17,8,198 ROUNDTRIP=1
CASE 4 N=33 IDS=26359,25,220,15,220,22,220,19,17,220,16,15,17,19,220,18,13,16,19,16,20,24,11,59429,25,1659,1249,6061,20475,55468,26,4727,1 ROUNDTRIP=1
CASE 5 N=23 IDS=40066,3885,25,424,579,1459,914,567,2224,353,2908,353,2688,781,3172,551,4035,26,35169,25,4326,220,2725 ROUNDTRIP=1
CASE 6 N=15 IDS=32798,25,50203,91603,571,220,247359,184545,190925,1892,40958,87209,9008,248,222 ROUNDTRIP=1
CASE 7 N=19 IDS=2164,283,5046,767,763,498,16,11,220,17,11,220,18,1089,328,547,763,804,92 ROUNDTRIP=1
CASE 8 N=10 IDS=48,16451,19,6040,3175,10885,220,248045,846,248046 ROUNDTRIP=1
CASE 9 N=7 IDS=220,6187,12258,321,26849,12258,262 ROUNDTRIP=1
CASE 10 N=30 IDS=248045,8678,198,24342,286,4879,369,716,310,974,13,248046,198,248045,846,198,3710,369,220,17,10,17,30,248046,198,248045,74455,198,248068,248069 ROUNDTRIP=1

```
