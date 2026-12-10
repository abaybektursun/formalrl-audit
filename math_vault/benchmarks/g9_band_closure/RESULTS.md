# G9 band closure: measured results (K = 3 family, `_scenario` of the THM-G1 test, E_max = frac x all-Q error)

Run: `OMP_NUM_THREADS=2 python benchmarks/g9_band_closure/run.py 1024 2048` (shared 2-core Xeon, numba 2 threads).
Raw rows: `results.jsonl`. **Scaled down**: only N = 1024 (all 21 budgets) and N = 2048 (first budgets) were run in the time
available; N = 4096..32768 were NOT run. `band-capped` = kept cells exceeded CELL_CAP = 1.2e9, so G6's certified `gap` answer is returned.

| N | frac | G6 status | G6 cost / bound | G9 status | G9 cost | method | band states / states | cells | s | maxRSS MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 0.00 | optimal | 2451.0 / 2451 | optimal | 2451.0 | lagrangian | - | - | 0.626 | 209 |
| 1024 | 0.05 | gap | 2326.0 / 2323.5 | optimal | 2324.5 | band-full-3d | 4,376,307 / 7,507,896 (58.3%) | 210,259,916 | 2.349 | 459 |
| 1024 | 0.10 | optimal | 2196.0 / 2196 | optimal | 2196.0 | lagrangian | - | - | 0.284 | 459 |
| 1024 | 0.15 | gap | 2071.0 / 2067.25 | optimal | 2069.5 | band-full-3d | 4,398,291 / 7,507,896 (58.6%) | 825,610,936 | 8.367 | 1053 |
| 1024 | 0.20 | gap | 1941.0 / 1939.75 | optimal | 1941.0 | band | 2,180,406 / 7,507,896 (29.0%) | 652,497,814 | 6.192 | 1053 |
| 1024 | 0.25 | optimal | 1811.0 / 1811 | optimal | 1811.0 | lagrangian | - | - | 0.271 | 1053 |
| 1024 | 0.30 | gap | 1686.0 / 1683.5 | gap | 1686.0 | band-capped | 4,308,509 (partial) | 1,199,701,698 | 10.291 | 1425 |
| 1024 | 0.35 | optimal | 1556.0 / 1556 | optimal | 1556.0 | lagrangian | - | - | 0.233 | 1425 |
| 1024 | 0.40 | gap | 1431.0 / 1427.25 | gap | 1431.0 | band-capped | 3,616,127 (partial) | 1,199,949,195 | 8.304 | 1670 |
| 1024 | 0.45 | gap | 1301.0 / 1299.75 | optimal | 1301.0 | band | 2,180,406 / 7,507,896 (29.0%) | 900,592,194 | 6.447 | 1670 |
| 1024 | 0.50 | optimal | 1172.0 / 1172 | optimal | 1172.0 | lagrangian | - | - | 0.22 | 1670 |
| 1024 | 0.55 | gap | 1072.0 / 1070 | optimal | 1071.5 | band | 813,262 / 7,507,896 (10.8%) | 49,444,242 | 0.688 | 1670 |
| 1024 | 0.60 | optimal | 968.0 / 968 | optimal | 968.0 | lagrangian | - | - | 0.23 | 1670 |
| 1024 | 0.65 | gap | 868.0 / 865 | optimal | 866.75 | band | 958,573 / 7,507,896 (12.8%) | 108,713,254 | 1.02 | 1670 |
| 1024 | 0.70 | gap | 799.0 / 798.417 | optimal | 799.0 | band | 766,760 / 7,507,896 (10.2%) | 62,425,058 | 0.709 | 1670 |
| 1024 | 0.75 | gap | 740.75 / 740.5 | optimal | 740.75 | band | 218,881 / 7,507,896 (2.9%) | 27,369,263 | 0.531 | 1670 |
| 1024 | 0.80 | gap | 715.25 / 715 | optimal | 715.25 | band | 218,881 / 7,507,896 (2.9%) | 28,234,733 | 0.541 | 1670 |
| 1024 | 0.85 | gap | 689.75 / 689.5 | optimal | 689.75 | band | 218,881 / 7,507,896 (2.9%) | 28,546,711 | 0.533 | 1670 |
| 1024 | 0.90 | optimal | 666.25 / 666.25 | optimal | 666.25 | lagrangian | - | - | 0.107 | 1670 |
| 1024 | 0.95 | optimal | 666.25 / 666.25 | optimal | 666.25 | lagrangian | - | - | 0.109 | 1670 |
| 1024 | 1.00 | optimal | 666.25 / 666.25 | optimal | 666.25 | lagrangian | - | - | 0.117 | 1670 |
| 2048 | 0.00 | optimal | 4883.0 / 4883 | optimal | 4883.0 | lagrangian | - | - | 0.909 | 1670 |
| 2048 | 0.05 | optimal | 4628.0 / 4628 | optimal | 4628.0 | lagrangian | - | - | 0.89 | 1670 |
| 2048 | 0.10 | gap | 4373.0 / 4371.75 | gap | 4373.0 | band-capped | 4,012,442 (partial) | 1,196,276,789 | 11.175 | 2054 |
| 2048 | 0.15 | gap | 4118.0 / 4115.5 | gap | 4118.0 | band-capped | 4,920,893 (partial) | 1,197,845,043 | 10.391 | 2054 |
| 2048 | 0.20 | gap | 3863.0 / 3859.25 | gap | 3863.0 | band-capped | 4,014,263 (partial) | 1,195,443,111 | 10.139 | 2054 |
| 2048 | 0.25 | optimal | 3603.0 / 3603 | optimal | 3603.0 | lagrangian | - | - | 0.914 | 2054 |
| 2048 | 0.30 | optimal | 3348.0 / 3348 | optimal | 3348.0 | lagrangian | - | - | 0.897 | 2054 |
| 2048 | 0.35 | gap | 3093.0 / 3091.75 | gap | 3093.0 | band-capped | 3,201,144 (partial) | 1,196,599,989 | 11.227 | 2149 |
| 2048 | 0.40 | gap | 2838.0 / 2835.5 | gap | 2838.0 | band-capped | 4,033,637 (partial) | 1,198,784,412 | 10.258 | 2149 |

**N = 1024:** 19 of 21 budgets run are exact (`optimal`); G6 alone certified 9.

**N = 2048:** 4 of 9 budgets run are exact (`optimal`); G6 alone certified 4.

A G9 `optimal` is the exact optimum by Theorem 2; the test checks this against the 3-D table DP at N <= 320.

**Band size.** The band is not O(N) on this family. At N = 1024 it covers 3-58% of the (i, P) states and keeps 2.7e7 to 8.3e8 (i, P, E) cells.
It grows with the Lagrangian slack q(UB0 - L). A slack of 0.25 (frac 0.75-0.85) gives 2.9% of states and about 2.8e7 cells. A slack of 2.5-3.75
(frac 0.05-0.3) gives 29-58% of states and 2e8 to more than 1.2e9 cells. At N = 2048 the large-slack budgets exceed the cap. No predictive
band-width model was fitted (see notes section 5); the planner measures the band from f and h and reports it.
