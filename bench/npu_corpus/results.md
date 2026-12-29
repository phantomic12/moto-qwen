# NPU dense reference-bar gate results (2026-12-29)

Corpus: 12 independent passages of 400-527 tokens (4 prose, 4 code, 4 technical)
plus the three existing step29 token sets (B=31, 255, 1024). Reference is the BF16
llama.cpp forward of the IQ1_S weights; CPU is the default qkv25 path; NPU is the
qkv19 dense path (`Q4_QKV_NPU=1 Q4_ATTN_NPU=1 Q4_FFN_NPU=1`, `Q4_MOE_NPU` off).

| Set | Kind | B | BF16 ref | CPU | NPU dense | CPU dist | NPU dist | Winner | NPU vs CPU NLL |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| passage01 | prose | 399 | 828.692051 | 827.072155 | 828.574337 | 1.619896 | 0.117714 | NPU | +0.182% |
| passage02 | prose | 424 | 783.508030 | 784.941511 | 786.164382 | 1.433481 | 2.656352 | CPU | +0.156% |
| passage03 | prose | 443 | 800.130499 | 805.583084 | 809.584173 | 5.452585 | 9.453674 | CPU | +0.497% |
| passage04 | prose | 421 | 833.358494 | 832.196905 | 829.154975 | 1.161589 | 4.203519 | CPU | -0.366% |
| passage05 | code | 526 | 209.179556 | 210.760997 | 210.165290 | 1.581440 | 0.985734 | NPU | -0.283% |
| passage06 | code | 479 | 92.944753 | 95.341352 | 95.038126 | 2.396598 | 2.093373 | NPU | -0.318% |
| passage07 | code | 434 | 253.461984 | 255.260547 | 255.823021 | 1.798563 | 2.361036 | CPU | +0.220% |
| passage08 | code | 441 | 218.461958 | 217.452018 | 221.315828 | 1.009940 | 2.853870 | CPU | +1.777% |
| passage09 | technical | 456 | 925.953982 | 918.408805 | 926.092367 | 7.545177 | 0.138385 | NPU | +0.837% |
| passage10 | technical | 427 | 696.625608 | 697.331743 | 689.047065 | 0.706135 | 7.578542 | CPU | -1.188% |
| passage11 | technical | 441 | 721.141296 | 732.815177 | 733.196541 | 11.673880 | 12.055245 | CPU | +0.052% |
| passage12 | technical | 423 | 837.900476 | 834.792997 | 844.587362 | 3.107479 | 6.686886 | CPU | +1.173% |
| step29_B31 | existing | 31 | 147.968161 | 148.503303 | 147.524418 | 0.535142 | 0.443744 | NPU | -0.659% |
| step29_B255 | existing | 255 | 705.125329 | 708.232010 | 706.789888 | 3.106682 | 1.664560 | NPU | -0.204% |
| step29_B1024 | existing | 1024 | 2276.917235 | 2276.764712 | 2275.083760 | 0.152524 | 1.833475 | CPU | -0.074% |

Summary:

- NPU wins: **6**; ties: **0**; CPU wins: **9** of 15.
- Win-count bar (at least 2/3 = 10 of 15): **FAIL**.
- Mean per-set distance: CPU **2.885407**, NPU **3.675074**; NPU mean no worse: **FAIL**.
- Max NPU NLL worse than CPU: **passage08 +1.777%**; no set >2% worse (NLL basis): **PASS**.
- Sets where CPU is closer to the reference: passage02, passage03, passage04, passage07, passage08, passage10, passage11, passage12, step29_B1024.
- Overall deploy bar: **FAIL; no deploy**.

Distance is absolute difference in `sum_nll` against the BF16 reference.
