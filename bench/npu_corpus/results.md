# NPU dense reference-bar gate results (2026-12-29)

Corpus: 12 independent passages of 400-527 tokens (4 prose, 4 code, 4 technical)
plus the three existing step29 token sets (B=31, 255, 1024). Reference is the BF16
llama.cpp forward using the original HF BF16 dense weights (QKV, attention output,
shared FFN, HC, norms, indexer, PLE small, lm_head) and the unchanged IQ1_S experts;
CPU is the default qkv25 path; NPU is the qkv19 dense path
(`Q4_QKV_NPU=1 Q4_ATTN_NPU=1 Q4_FFN_NPU=1`, `Q4_MOE_NPU` off).

| Set | Kind | B | BF16 ref | CPU | NPU dense | CPU dist | NPU dist | Winner | NPU vs CPU NLL |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| passage01 | prose | 399 | 904.610628 | 827.072155 | 828.574337 | 77.538473 | 76.036292 | NPU | +0.182% |
| passage02 | prose | 424 | 865.453751 | 784.941511 | 786.164382 | 80.512240 | 79.289369 | NPU | +0.156% |
| passage03 | prose | 443 | 903.814859 | 805.583084 | 809.584173 | 98.231775 | 94.230686 | NPU | +0.497% |
| passage04 | prose | 421 | 914.823456 | 832.196905 | 829.154975 | 82.626551 | 85.668481 | CPU | -0.366% |
| passage05 | code | 526 | 227.957095 | 210.760997 | 210.165290 | 17.196099 | 17.791805 | CPU | -0.283% |
| passage06 | code | 479 | 94.302630 | 95.341352 | 95.038126 | 1.038722 | 0.735497 | NPU | -0.318% |
| passage07 | code | 434 | 283.727931 | 255.260547 | 255.823021 | 28.467384 | 27.904910 | NPU | +0.220% |
| passage08 | code | 441 | 235.396560 | 217.452018 | 221.315828 | 17.944542 | 14.080732 | NPU | +1.777% |
| passage09 | technical | 456 | 970.451899 | 918.408805 | 926.092367 | 52.043094 | 44.359532 | NPU | +0.837% |
| passage10 | technical | 427 | 747.042047 | 697.331743 | 689.047065 | 49.710304 | 57.994982 | CPU | -1.188% |
| passage11 | technical | 441 | 772.204651 | 732.815177 | 733.196541 | 39.389474 | 39.008109 | NPU | +0.052% |
| passage12 | technical | 423 | 923.134453 | 834.792997 | 844.587362 | 88.341455 | 78.547090 | NPU | +1.173% |
| step29_B31 | existing | 31 | 153.850686 | 148.503303 | 147.524418 | 5.347383 | 6.326268 | CPU | -0.659% |
| step29_B255 | existing | 255 | 761.167486 | 708.232010 | 706.789888 | 52.935476 | 54.377598 | CPU | -0.204% |
| step29_B1024 | existing | 1024 | 2425.843407 | 2276.764712 | 2275.083760 | 149.078695 | 150.759646 | CPU | -0.074% |

Summary:

- NPU wins: **9**; ties: **0**; CPU wins: **6** of 15.
- Win-count bar (at least 2/3 = 10 of 15): **FAIL**.
- Mean per-set distance: CPU **56.026778**, NPU **55.140733**; NPU mean no worse: **PASS**.
- Max NPU NLL worse than CPU: **passage08 +1.777%**; no set >2% worse (NLL basis): **PASS**.
- Sets where CPU is closer to the reference: passage04, passage05, passage10, step29_B31, step29_B255, step29_B1024.
- Overall deploy bar: **FAIL; no deploy**.

Distance is absolute difference in `sum_nll` against the HF-dense BF16 reference.
