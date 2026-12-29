# NPU dense pooled-NLL gate results (2026-12-29)

Corpus: 24 independent passages of 400-585 tokens (8 prose, 8 code, 8 technical).
Reference is the BF16 llama.cpp forward using the original HF BF16 dense weights
(QKV, attention output, shared FFN, HC, norms, indexer, PLE small, lm_head) and the
unchanged IQ1_S experts; CPU is the default qkv25 path; NPU is the qkv19 dense path
(`Q4_QKV_NPU=1 Q4_ATTN_NPU=1 Q4_FFN_NPU=1`, `Q4_MOE_NPU` off) with the rebuilt
block-64 QKV contexts for layers 0-1 (layers 2-29 stay block-32).

| Set | Kind | B | BF16 ref | CPU | NPU dense | CPU dist | NPU dist | Winner (info) | NPU vs CPU NLL |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| passage01 | prose | 399 | 904.610628 | 827.072155 | 827.760494 | 77.538473 | 76.850134 | NPU | +0.083% |
| passage02 | prose | 424 | 865.453751 | 784.941511 | 786.129922 | 80.512240 | 79.323829 | NPU | +0.151% |
| passage03 | prose | 443 | 903.814859 | 805.583084 | 803.386292 | 98.231775 | 100.428568 | CPU | -0.273% |
| passage04 | prose | 421 | 914.823456 | 832.196905 | 836.343889 | 82.626551 | 78.479567 | NPU | +0.498% |
| passage05 | code | 526 | 227.957095 | 210.760997 | 207.240269 | 17.196099 | 20.716827 | CPU | -1.670% |
| passage06 | code | 479 | 94.302630 | 95.341352 | 94.611549 | 1.038722 | 0.308919 | NPU | -0.765% |
| passage07 | code | 434 | 283.727931 | 255.260547 | 256.190120 | 28.467384 | 27.537811 | NPU | +0.364% |
| passage08 | code | 441 | 235.396560 | 217.452018 | 220.951419 | 17.944542 | 14.445140 | NPU | +1.609% |
| passage09 | technical | 456 | 970.451899 | 918.408805 | 922.977292 | 52.043094 | 47.474607 | NPU | +0.497% |
| passage10 | technical | 427 | 747.042047 | 697.331743 | 691.914951 | 49.710304 | 55.127096 | CPU | -0.777% |
| passage11 | technical | 441 | 772.204651 | 732.815177 | 734.984383 | 39.389474 | 37.220268 | NPU | +0.296% |
| passage12 | technical | 423 | 923.134453 | 834.792997 | 840.189760 | 88.341455 | 82.944693 | NPU | +0.646% |
| passage13 | prose | 502 | 1017.992077 | 934.007721 | 942.264045 | 83.984356 | 75.728032 | NPU | +0.884% |
| passage14 | prose | 517 | 1091.894972 | 992.718015 | 992.236538 | 99.176957 | 99.658433 | CPU | -0.049% |
| passage15 | prose | 515 | 1074.996704 | 973.951294 | 975.989242 | 101.045409 | 99.007461 | NPU | +0.209% |
| passage16 | prose | 471 | 877.731413 | 831.145934 | 832.313068 | 46.585479 | 45.418344 | NPU | +0.140% |
| passage17 | code | 537 | 228.620865 | 215.337027 | 218.410602 | 13.283838 | 10.210263 | NPU | +1.427% |
| passage18 | code | 437 | 214.004183 | 193.382940 | 192.765435 | 20.621243 | 21.238748 | CPU | -0.319% |
| passage19 | code | 584 | 178.757047 | 167.734074 | 170.886764 | 11.022974 | 7.870283 | NPU | +1.880% |
| passage20 | code | 449 | 276.631519 | 240.887380 | 244.444661 | 35.744138 | 32.186857 | NPU | +1.477% |
| passage21 | technical | 513 | 918.368846 | 866.074132 | 872.030622 | 52.294714 | 46.338224 | NPU | +0.688% |
| passage22 | technical | 475 | 859.130830 | 805.399936 | 802.958611 | 53.730894 | 56.172220 | CPU | -0.303% |
| passage23 | technical | 482 | 887.420374 | 774.475159 | 778.569437 | 112.945215 | 108.850937 | NPU | +0.529% |
| passage24 | technical | 482 | 850.458392 | 802.893165 | 801.099202 | 47.565227 | 49.359190 | CPU | -0.223% |

## Pooled primary result (24 passages, 11278 scored tokens)

| Path | Pooled sum_nll | Pooled distance to reference |
|---|---:|---:|
| HF-dense BF16 reference | 16318.927182 | - |
| CPU default (qkv25) | 15009.964067 | 1308.963114 |
| NPU dense (qkv19) | 15046.648568 | 1272.278614 |

- Pooled gap (NPU distance minus CPU distance): **-36.684500** (NPU closer).
- Original block-32 QKV layer 0-1 contexts pooled: NPU sum 15046.228623, distance 1272.698558, gap -36.264556.
- Win count (information only): NPU **17**, CPU **7**, ties **0** of 24.
- Max NPU NLL worse than CPU: **passage19 +1.880%**; no set >2% worse: **PASS**.
- Pooled clause (NPU pooled distance <= CPU pooled distance): **PASS**.
- Sets where CPU is closer to the reference: passage03, passage05, passage10, passage14, passage18, passage22, passage24.
- Overall deploy bar: **PASS**.

## Legacy step29 sets (block-32 NPU scores; not part of the 24-passage pooled bar)

| Set | Kind | B | BF16 ref | CPU | NPU dense | CPU dist | NPU dist | Winner (info) | NPU vs CPU NLL |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| step29_B31 | existing | 31 | 153.850686 | 148.503303 | 147.524418 | 5.347383 | 6.326268 | CPU | -0.659% |
| step29_B255 | existing | 255 | 761.167486 | 708.232010 | 706.789888 | 52.935476 | 54.377598 | CPU | -0.204% |
| step29_B1024 | existing | 1024 | 2425.843407 | 2276.764712 | 2275.083760 | 149.078695 | 150.759646 | CPU | -0.074% |

Legacy step29 sets stay on their earlier block-32 scores and are not mixed into the 24-passage pooled number.
Distance is absolute difference in `sum_nll` against the HF-dense BF16 reference.
