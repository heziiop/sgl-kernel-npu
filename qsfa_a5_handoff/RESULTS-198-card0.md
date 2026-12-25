# A5 QSFA 干净环境性能结果（141.61.49.198 / card0）

- 分支 handoff/qsfa-a5 @ 27ff9dd4；base c80ddd5a04ecabf4fc46a15b8dc841dd6f4c58d3；port 2b7f7b4f1b0e7eb7155c4164402195d4c027c802
- 容器 sglang-hzy-1130（cann9.2.0-950-B050）；torch 2.13.0+cpu / torch_npu 2.13.0；soc 260 → arch 3510
- 设备 0 独占：跑前连续三次 `npu-smi info -t usages -i 0` Aicore/Aivector 均为 0，`npu-smi` 无运行进程
- 原始计时与记录在仓外：`/home/h00848570/qsfa-a5-work/{198-old,198-new,a5-198.csv,d198.out,198-old.log,198-new.log}`

## 结论

- 精度：另见全量报告，62/62 OK，max_abs_out 0.00326
- 性能门禁（p50 ≤ +3% 且 p95 ≤ +5%）：PASS 31 / FAIL 21 / NO_BASELINE 52（按 case×kind 行）
- 可复现的 p50 回退：`dcpSkew-fp8-r64-m0-s1` graph +21.3%，`dcpSplit-fp8-r128-m0-s1` graph +22.4%
- 主要 p95 尾部回退：`tp8` graph、`dcp1` graph、`dcpSplit` graph、`decode128-fp8-r64` eager/graph（中位数基本不变）
- eager 小形状 spread 达 45%~165%，其数值不作为定论；graph 的 p50 spread 多数 <1%

## 明细

| case | kind | old p50 | new p50 | d p50 | old p95 | new p95 | d p95 | spread old/new | gate |
|---|---|---|---|---|---|---|---|---|---|
| decode1-fp8-r0-h64-m0-s0 | eager | 303.5 | 126.2 | -58.4% | 559.7 | 335.8 | -40.0% | 10.4/57.9 | PASS |
| decode1-fp8-r0-h64-m0-s0 | graph | 75.4 | 71.6 | -5.0% | 289.7 | 89.4 | -69.1% | 0.1/5.4 | PASS |
| decode32-fp8-r0-h64-m0-s0 | eager | 277.6 | 239.4 | -13.7% | 846.8 | 566.2 | -33.1% | 8.4/17.3 | PASS |
| decode32-fp8-r0-h64-m0-s0 | graph | 90.2 | 80.2 | -11.1% | 313.0 | 95.5 | -69.5% | 0.2/0.5 | PASS |
| decode128-fp8-r0-h64-m0-s0 | eager | 318.5 | 304.9 | -4.3% | 320.7 | 306.7 | -4.4% | 0.6/0.5 | PASS |
| decode128-fp8-r0-h64-m0-s0 | graph | 318.2 | 309.9 | -2.6% | 319.9 | 332.4 | +3.9% | 0.1/0.1 | PASS |
| tp8-fp8-r0-h8-m0-s0 | eager | 293.8 | 70.5 | -76.0% | 488.3 | 272.8 | -44.1% | 5.4/92.0 | PASS |
| tp8-fp8-r0-h8-m0-s0 | graph | 77.3 | 72.6 | -6.1% | 92.9 | 266.9 | +187.4% | 0.1/0.1 | FAIL |
| verify-fp8-r0-h64-m0-s0 | eager | 275.1 | 129.9 | -52.8% | 439.1 | 190.6 | -56.6% | 2.2/5.3 | PASS |
| verify-fp8-r0-h64-m0-s0 | graph | 134.9 | 130.3 | -3.4% | 135.3 | 130.5 | -3.5% | 0.0/0.0 | PASS |
| chunk-fp8-r0-h64-m0-s0 | eager | 2239.7 | 2122.1 | -5.2% | 2244.4 | 2124.5 | -5.3% | 0.2/0.0 | PASS |
| chunk-fp8-r0-h64-m0-s0 | graph | 2243.3 | 2126.3 | -5.2% | 2246.8 | 2128.1 | -5.3% | 0.0/0.0 | PASS |
| expanded-fp8-r0-h64-m0-s0 | eager | 2440.1 | 2420.1 | -0.8% | 2444.8 | 2422.8 | -0.9% | 0.1/0.0 | PASS |
| expanded-fp8-r0-h64-m0-s0 | graph | 2438.3 | 2423.9 | -0.6% | 2442.5 | 2426.3 | -0.7% | 0.0/0.0 | PASS |
| dcp1-fp8-r0-h64-m0-s1 | eager | 276.9 | 88.5 | -68.0% | 537.1 | 272.8 | -49.2% | 13.9/34.4 | PASS |
| dcp1-fp8-r0-h64-m0-s1 | graph | 55.1 | 57.9 | +5.0% | 57.5 | 308.6 | +436.8% | 4.0/9.2 | FAIL |
| dcp32-fp8-r0-h64-m0-s1 | eager | 148.7 | 138.7 | -6.7% | 191.3 | 354.0 | +85.1% | 5.8/65.7 | FAIL |
| dcp32-fp8-r0-h64-m0-s1 | graph | 58.1 | 56.3 | -3.2% | 93.8 | 61.3 | -34.7% | 0.5/1.8 | PASS |
| dcp128-fp8-r0-h64-m0-s1 | eager | 180.2 | 169.6 | -5.8% | 200.1 | 171.5 | -14.3% | 2.2/0.3 | PASS |
| dcp128-fp8-r0-h64-m0-s1 | graph | 178.7 | 170.7 | -4.5% | 293.3 | 265.7 | -9.4% | 0.2/0.2 | PASS |
| dcpVerify-fp8-r0-h64-m0-s1 | eager | 276.1 | 106.6 | -61.4% | 369.0 | 144.8 | -60.8% | 12.3/18.0 | PASS |
| dcpVerify-fp8-r0-h64-m0-s1 | graph | 85.3 | 80.9 | -5.1% | 85.7 | 81.2 | -5.3% | 0.0/0.2 | PASS |
| dcpSkew-fp8-r0-h64-m0-s1 | eager | 258.4 | 122.4 | -52.6% | 566.3 | 151.7 | -73.2% | 57.4/5.0 | PASS |
| dcpSkew-fp8-r0-h64-m0-s1 | graph | 71.6 | 86.9 | +21.3% | 71.9 | 96.2 | +33.7% | 0.0/1.2 | FAIL |
| dcpSplit-fp8-r0-h128-m0-s1 | eager | 240.4 | 131.8 | -45.2% | 607.1 | 219.5 | -63.8% | 5.8/4.8 | PASS |
| dcpSplit-fp8-r0-h128-m0-s1 | graph | 56.8 | 69.5 | +22.4% | 212.7 | 78.7 | -63.0% | 1.2/5.9 | FAIL |
| decode1-fp8-r64-h64-m3-s0 | eager | 100.0 | 118.5 | +18.5% | 176.6 | 163.9 | -7.2% | 45.6/5.0 | FAIL |
| decode1-fp8-r64-h64-m3-s0 | graph | 79.5 | 75.9 | -4.6% | 299.9 | 276.9 | -7.7% | 0.0/0.1 | PASS |
| decode32-fp8-r64-h64-m3-s0 | eager | 90.5 | 117.4 | +29.8% | 360.2 | 207.9 | -42.3% | 0.3/67.4 | FAIL |
| decode32-fp8-r64-h64-m3-s0 | graph | 88.9 | 85.9 | -3.4% | 89.6 | 87.8 | -2.0% | 0.0/0.1 | PASS |
| decode128-fp8-r64-h64-m3-s0 | eager | 330.2 | 324.3 | -1.8% | 332.3 | 1064.8 | +220.4% | 0.0/0.1 | FAIL |
| decode128-fp8-r64-h64-m3-s0 | graph | 328.5 | 328.9 | +0.1% | 331.0 | 519.9 | +57.1% | 0.1/0.1 | FAIL |
| tp8-fp8-r64-h8-m3-s0 | eager | 265.2 | 155.7 | -41.3% | 350.2 | 216.6 | -38.1% | 10.9/20.3 | PASS |
| tp8-fp8-r64-h8-m3-s0 | graph | 76.9 | 77.2 | +0.3% | 77.2 | 436.6 | +465.3% | 0.0/0.0 | FAIL |
| verify-fp8-r64-h64-m3-s0 | eager | 140.7 | 136.0 | -3.3% | 144.0 | 149.1 | +3.5% | 2.2/37.3 | PASS |
| verify-fp8-r64-h64-m3-s0 | graph | 142.3 | 139.3 | -2.1% | 142.7 | 557.9 | +291.1% | 0.0/120.0 | FAIL |
| chunk-fp8-r64-h64-m3-s0 | eager | 2392.6 | 2251.4 | -5.9% | 2418.2 | 2253.7 | -6.8% | 0.0/0.0 | PASS |
| chunk-fp8-r64-h64-m3-s0 | graph | 2399.2 | 2255.9 | -6.0% | 2402.9 | 2257.7 | -6.0% | 0.0/0.0 | PASS |
| expanded-fp8-r64-h64-m3-s0 | eager | 2534.3 | 2558.2 | +0.9% | 2540.9 | 2560.8 | +0.8% | 0.1/0.0 | PASS |
| expanded-fp8-r64-h64-m3-s0 | graph | 2543.3 | 2562.1 | +0.7% | 2549.0 | 2564.5 | +0.6% | 0.0/0.0 | PASS |
| dcp1-fp8-r64-h64-m0-s1 | eager | 113.4 | 167.8 | +48.0% | 123.5 | 411.1 | +232.8% | 3.2/50.2 | FAIL |
| dcp1-fp8-r64-h64-m0-s1 | graph | 71.9 | 78.5 | +9.2% | 85.9 | 376.8 | +338.7% | 2.8/580.2 | FAIL |
| dcp32-fp8-r64-h64-m0-s1 | eager | 148.7 | 53.2 | -64.2% | 202.6 | 379.1 | +87.1% | 28.7/165.1 | FAIL |
| dcp32-fp8-r64-h64-m0-s1 | graph | 77.1 | 55.2 | -28.3% | 100.4 | 77.9 | -22.4% | 1.0/19.4 | PASS |
| dcp128-fp8-r64-h64-m0-s1 | eager | 229.2 | 187.8 | -18.1% | 362.0 | 640.5 | +77.0% | 5.1/52.1 | FAIL |
| dcp128-fp8-r64-h64-m0-s1 | graph | 183.4 | 187.7 | +2.4% | 185.2 | 379.2 | +104.8% | 0.1/0.4 | FAIL |
| dcpVerify-fp8-r64-h64-m0-s1 | eager | 231.7 | 261.4 | +12.8% | 429.1 | 376.1 | -12.3% | 4.3/6.3 | FAIL |
| dcpVerify-fp8-r64-h64-m0-s1 | graph | 86.7 | 86.9 | +0.3% | 123.3 | 289.9 | +135.0% | 3.2/0.2 | FAIL |
| dcpSkew-fp8-r64-h64-m0-s1 | eager | 197.9 | 251.4 | +27.0% | 681.3 | 388.5 | -43.0% | 80.6/19.3 | FAIL |
| dcpSkew-fp8-r64-h64-m0-s1 | graph | 87.9 | 73.3 | -16.7% | 117.4 | 73.6 | -37.4% | 3.1/0.2 | PASS |
| dcpSplit-fp8-r64-h128-m0-s1 | eager | 118.0 | 247.2 | +109.5% | 410.3 | 585.0 | +42.6% | 59.2/10.9 | FAIL |
| dcpSplit-fp8-r64-h128-m0-s1 | graph | 55.3 | 57.6 | +4.2% | 57.0 | 290.1 | +409.4% | 3.3/3.1 | FAIL |
| decode1-i8-r0-h64-m0-s0 | eager | - | 159.3 | - | - | 717.5 | - | -/87.8 | NO_BASELINE |
| decode1-i8-r0-h64-m0-s0 | graph | - | 68.7 | - | - | 71.3 | - | -/0.2 | NO_BASELINE |
| decode32-i8-r0-h64-m0-s0 | eager | - | 238.1 | - | - | 429.7 | - | -/5.2 | NO_BASELINE |
| decode32-i8-r0-h64-m0-s0 | graph | - | 79.1 | - | - | 302.6 | - | -/0.7 | NO_BASELINE |
| decode128-i8-r0-h64-m0-s0 | eager | - | 295.2 | - | - | 296.6 | - | -/0.0 | NO_BASELINE |
| decode128-i8-r0-h64-m0-s0 | graph | - | 301.1 | - | - | 563.0 | - | -/14.3 | NO_BASELINE |
| tp8-i8-r0-h8-m0-s0 | eager | - | 128.6 | - | - | 651.9 | - | -/130.1 | NO_BASELINE |
| tp8-i8-r0-h8-m0-s0 | graph | - | 95.1 | - | - | 557.7 | - | -/236.2 | NO_BASELINE |
| verify-i8-r0-h64-m0-s0 | eager | - | 227.6 | - | - | 355.7 | - | -/114.2 | NO_BASELINE |
| verify-i8-r0-h64-m0-s0 | graph | - | 125.9 | - | - | 126.3 | - | -/0.0 | NO_BASELINE |
| chunk-i8-r0-h64-m0-s0 | eager | - | 2047.2 | - | - | 2049.1 | - | -/0.0 | NO_BASELINE |
| chunk-i8-r0-h64-m0-s0 | graph | - | 2050.8 | - | - | 2052.2 | - | -/0.0 | NO_BASELINE |
| expanded-i8-r0-h64-m0-s0 | eager | - | 2347.2 | - | - | 2350.5 | - | -/0.0 | NO_BASELINE |
| expanded-i8-r0-h64-m0-s0 | graph | - | 2351.0 | - | - | 2353.2 | - | -/0.0 | NO_BASELINE |
| dcp1-i8-r0-h64-m0-s1 | eager | - | 222.3 | - | - | 392.6 | - | -/10.9 | NO_BASELINE |
| dcp1-i8-r0-h64-m0-s1 | graph | - | 58.9 | - | - | 64.9 | - | -/1.1 | NO_BASELINE |
| dcp32-i8-r0-h64-m0-s1 | eager | - | 241.7 | - | - | 337.8 | - | -/21.8 | NO_BASELINE |
| dcp32-i8-r0-h64-m0-s1 | graph | - | 64.7 | - | - | 67.4 | - | -/1.2 | NO_BASELINE |
| dcp128-i8-r0-h64-m0-s1 | eager | - | 164.0 | - | - | 166.0 | - | -/0.2 | NO_BASELINE |
| dcp128-i8-r0-h64-m0-s1 | graph | - | 165.1 | - | - | 335.4 | - | -/0.3 | NO_BASELINE |
| dcpVerify-i8-r0-h64-m0-s1 | eager | - | 75.8 | - | - | 287.4 | - | -/0.3 | NO_BASELINE |
| dcpVerify-i8-r0-h64-m0-s1 | graph | - | 78.6 | - | - | 78.9 | - | -/0.1 | NO_BASELINE |
| dcpSkew-i8-r0-h64-m0-s1 | eager | - | 225.1 | - | - | 364.8 | - | -/6.3 | NO_BASELINE |
| dcpSkew-i8-r0-h64-m0-s1 | graph | - | 86.1 | - | - | 289.6 | - | -/2.2 | NO_BASELINE |
| dcpSplit-i8-r0-h128-m0-s1 | eager | - | 164.1 | - | - | 726.6 | - | -/108.4 | NO_BASELINE |
| dcpSplit-i8-r0-h128-m0-s1 | graph | - | 71.3 | - | - | 126.7 | - | -/3.3 | NO_BASELINE |
| decode1-i8-r64-h64-m3-s0 | eager | - | 197.4 | - | - | 553.9 | - | -/7.0 | NO_BASELINE |
| decode1-i8-r64-h64-m3-s0 | graph | - | 74.0 | - | - | 76.4 | - | -/3.1 | NO_BASELINE |
| decode32-i8-r64-h64-m3-s0 | eager | - | 164.0 | - | - | 279.5 | - | -/60.1 | NO_BASELINE |
| decode32-i8-r64-h64-m3-s0 | graph | - | 478.1 | - | - | 770.3 | - | -/89.4 | NO_BASELINE |
| decode128-i8-r64-h64-m3-s0 | eager | - | 281.9 | - | - | 283.9 | - | -/0.1 | NO_BASELINE |
| decode128-i8-r64-h64-m3-s0 | graph | - | 313.5 | - | - | 650.7 | - | -/72.1 | NO_BASELINE |
| tp8-i8-r64-h8-m3-s0 | eager | - | 179.2 | - | - | 265.7 | - | -/4.6 | NO_BASELINE |
| tp8-i8-r64-h8-m3-s0 | graph | - | 83.0 | - | - | 764.4 | - | -/256.7 | NO_BASELINE |
| verify-i8-r64-h64-m3-s0 | eager | - | 171.5 | - | - | 219.0 | - | -/18.0 | NO_BASELINE |
| verify-i8-r64-h64-m3-s0 | graph | - | 109.3 | - | - | 259.1 | - | -/0.1 | NO_BASELINE |
| chunk-i8-r64-h64-m3-s0 | eager | - | 2038.9 | - | - | 2043.5 | - | -/0.1 | NO_BASELINE |
| chunk-i8-r64-h64-m3-s0 | graph | - | 2039.1 | - | - | 2043.1 | - | -/0.0 | NO_BASELINE |
| expanded-i8-r64-h64-m3-s0 | eager | - | 2176.8 | - | - | 2181.9 | - | -/0.0 | NO_BASELINE |
| expanded-i8-r64-h64-m3-s0 | graph | - | 2177.0 | - | - | 2181.8 | - | -/0.0 | NO_BASELINE |
| dcp1-i8-r64-h64-m0-s1 | eager | - | 141.7 | - | - | 334.1 | - | -/14.6 | NO_BASELINE |
| dcp1-i8-r64-h64-m0-s1 | graph | - | 56.4 | - | - | 62.0 | - | -/0.5 | NO_BASELINE |
| dcp32-i8-r64-h64-m0-s1 | eager | - | 107.6 | - | - | 131.2 | - | -/11.7 | NO_BASELINE |
| dcp32-i8-r64-h64-m0-s1 | graph | - | 55.6 | - | - | 62.5 | - | -/11.1 | NO_BASELINE |
| dcp128-i8-r64-h64-m0-s1 | eager | - | 183.1 | - | - | 759.4 | - | -/30.2 | NO_BASELINE |
| dcp128-i8-r64-h64-m0-s1 | graph | - | 181.4 | - | - | 293.5 | - | -/0.1 | NO_BASELINE |
| dcpVerify-i8-r64-h64-m0-s1 | eager | - | 235.9 | - | - | 688.2 | - | -/44.5 | NO_BASELINE |
| dcpVerify-i8-r64-h64-m0-s1 | graph | - | 88.2 | - | - | 105.7 | - | -/1.6 | NO_BASELINE |
| dcpSkew-i8-r64-h64-m0-s1 | eager | - | 264.7 | - | - | 358.6 | - | -/2.2 | NO_BASELINE |
| dcpSkew-i8-r64-h64-m0-s1 | graph | - | 70.5 | - | - | 190.9 | - | -/14.5 | NO_BASELINE |
| dcpSplit-i8-r64-h128-m0-s1 | eager | - | 257.4 | - | - | 720.0 | - | -/7.6 | NO_BASELINE |
| dcpSplit-i8-r64-h128-m0-s1 | graph | - | 54.1 | - | - | 72.6 | - | -/0.7 | NO_BASELINE |
