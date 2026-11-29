# Offline merge-rule study: summary (Step 2)

Branch `merge-ablation`. Raw per-row CSVs and provenance JSONs are in this folder; every number below is computed by `scripts/misfp/merge_ablation/make_tables.py` from them.

## What the results show

1. Delta is a pair score, not a mixture distance: across 1352 first-merge decisions on synthetic mixtures its Spearman correlation with the actual KL increase of each candidate pair has median 0.94 (IQR 0.90-0.97), it picks the KL-cheapest pair in 70% of decisions (chance 9%, Runnalls B 77%), and the pair it picks costs on average 0.0042 nats more than the best pair.
2. Greedy-Delta is not optimal: on synthetic instances with m >= 2 it reaches the KL optimum (within one paired MC SE) in 65.4% (95% CI [63.85, 66.98]) of 5412 instances, matches the optimal partition exactly in 55.3%, and has mean KL/KL_opt 1.33 (CI [1.23, 1.49]); the median ratio is 1.00 so the gap is concentrated in a tail of instances.
3. It is also not optimal on its own objective (mean J/J_opt 1.008 for greedy), and Delta's own optimum is the wrong target: exhaustive-J reaches the KL optimum in only 62.7% of instances, so part of the gap is the objective and part is the greedy search.
4. Against alternatives, KL-greedy reaches the optimum in 75.6% (mean KL/KL_opt 1.28), random in 5.6% and drop-smallest in 1.9% (mean KL/KL_opt 2620.0, and it breaks moment preservation, max error 1.2e+00); Delta-greedy beats 92.9% of random seeds strictly on average (4.3% tied).
5. Determinism holds only as far as the tests show: Delta-greedy, KL-greedy and exhaustive produced byte-identical packets under every input permutation tried (3 permutations per instance, see determinism.csv) whereas random depends on its seed in 100% of instances.
6. On real MiSFP-K4 mixtures (634 instances with m >= 2, rounds 5/30/60) Delta-greedy reaches the KL optimum in 51.7% with mean KL/KL_opt 1.07, while KL-greedy reaches it in 95.3% (mean ratio 1.00); held-out NLL/d is -0.718 for Delta-greedy and -0.749 for the exhaustive-KL optimum versus -0.459 for the unmerged p, i.e. merging IMPROVES held-out NLL here (the 70%-fit components overfit tiny per-client samples), so held-out NLL and KL(p||q) do not rank rules identically.

## Table A

KL: mean over instances (random: mean ± mean within-instance SD over 20 seeds). 'At KL opt.' = KL within one paired MC SE of the exhaustive-KL optimum (common random numbers, 20,000 samples). J/J_opt, NLL/d and moment error as defined in make_tables.py. The exhaustive-KL optimum is the minimum of the estimator on the scoring samples, so ratios are >= 1 by construction; the selection-bias check (independent sample set) is in offline_numbers.json. LaTeX: `table_A.tex`.

**Synthetic, all m (6764 instances)**

| rule | mean KL | median KL/KL_opt | % at KL opt. | mean J/J_opt | NLL/d | max moment err. | ms/call | deterministic |
|---|---|---|---|---|---|---|---|---|
| delta_greedy | 0.798 | 1.000 | 72.3 | 1.006 | -- | 6.5e-16 | 2.97 | yes |
| kl_greedy | 0.790 | 1.000 | 80.5 | 1.059 | -- | 6.5e-16 | 3.58 | yes |
| random | 1.036 ± 0.132 | 1.843 | 24.5 | 208.956 | -- | 9.7e-16 | 2.68 | no (seed-dependent) |
| drop_smallest | 3.706 | 4.416 | 1.5 | -- | -- | 2.4e+00 | 1.95 | yes |
| exhaustive-KL | 0.786 | 1.000 | 100.0 | 1.188 | -- | 7.9e-16 | 3187.25 | yes |
| exhaustive-J | 0.802 | 1.000 | 70.1 | 1.000 | -- | 7.9e-16 | 53.90 | yes |

**Synthetic, m >= 2 (5412 instances)**

| rule | mean KL | median KL/KL_opt | % at KL opt. | mean J/J_opt | NLL/d | max moment err. | ms/call | deterministic |
|---|---|---|---|---|---|---|---|---|
| delta_greedy | 0.578 | 1.000 | 65.4 | 1.008 | -- | 6.1e-16 | 2.76 | yes |
| kl_greedy | 0.567 | 1.000 | 75.6 | 1.074 | -- | 6.1e-16 | 3.28 | yes |
| random | 0.875 ± 0.165 | 2.311 | 5.6 | 260.907 | -- | 9.7e-16 | 2.47 | no (seed-dependent) |
| drop_smallest | 2.207 | 3.977 | 1.9 | -- | -- | 1.2e+00 | 1.81 | yes |
| exhaustive-KL | 0.562 | 1.000 | 100.0 | 1.235 | -- | 7.4e-16 | 3663.24 | yes |
| exhaustive-J | 0.582 | 1.000 | 62.7 | 1.000 | -- | 7.4e-16 | 62.32 | yes |

**Real (MiSFP-K4, CIFAR-100, Dir(0.1)), all m (962 instances)**

| rule | mean KL | median KL/KL_opt | % at KL opt. | mean J/J_opt | NLL/d | max moment err. | ms/call | deterministic |
|---|---|---|---|---|---|---|---|---|
| delta_greedy | 45.592 | 1.000 | 68.2 | 1.011 | -0.739 | 5.0e-16 | 4.96 | yes |
| kl_greedy | 44.464 | 1.000 | 96.9 | 1.083 | -0.762 | 5.0e-16 | 6.03 | yes |
| random | 49.206 ± 2.911 | 1.160 | 44.6 | 1.584 | -0.752 | 5.0e-16 | 4.80 | no (seed-dependent) |
| drop_smallest | 362.012 | 2.766 | 0.0 | -- | 0.017 | 1.7e+00 | 3.60 | yes |
| exhaustive-KL | 44.443 | 1.000 | 100.0 | 1.088 | -0.762 | 5.0e-16 | 9366.36 | yes |
| exhaustive-J | 45.275 | 1.000 | 72.8 | 1.000 | -0.743 | 5.0e-16 | 37.80 | yes |
| original p (R comps) | 0 | 1 | -- | -- | -0.474 | -- | -- | -- |

**Real (MiSFP-K4, CIFAR-100, Dir(0.1)), m >= 2 (634 instances)**

| rule | mean KL | median KL/KL_opt | % at KL opt. | mean J/J_opt | NLL/d | max moment err. | ms/call | deterministic |
|---|---|---|---|---|---|---|---|---|
| delta_greedy | 31.213 | 1.002 | 51.7 | 1.017 | -0.718 | 4.0e-16 | 4.55 | yes |
| kl_greedy | 29.501 | 1.000 | 95.3 | 1.126 | -0.750 | 4.0e-16 | 5.60 | yes |
| random | 36.697 ± 4.417 | 1.255 | 15.9 | 1.886 | -0.736 | 4.9e-16 | 4.47 | no (seed-dependent) |
| drop_smallest | 170.877 | 2.502 | 0.0 | -- | -0.259 | 6.0e-01 | 3.41 | yes |
| exhaustive-KL | 29.469 | 1.000 | 100.0 | 1.133 | -0.749 | 4.1e-16 | 11675.09 | yes |
| exhaustive-J | 30.732 | 1.000 | 58.7 | 1.000 | -0.723 | 4.2e-16 | 50.25 | yes |
| original p (R comps) | 0 | 1 | -- | -- | -0.459 | -- | -- | -- |

## Figures

- Figure B (CDF of KL/KL_opt): `figB_cdf.pdf`
- Figure C (optimality ratio vs R and m): `figC_ratio.pdf`

## Pair score vs mixture distance (Spearman)

Per-decision rank correlation between Delta and the KL increase of each candidate merge (delta-greedy trajectory, KL measured against the original p). `table_spearman.csv` / `.tex`.

| data | scope | n_decisions | rho_delta_median | rho_delta_q25 | rho_delta_q75 | rho_B_median | top1_delta | top1_B | top1_chance | pooled_rho_delta |
|---|---|---|---|---|---|---|---|---|---|---|
| synthetic | first merge (R->R-1) | 1352 | 0.943 | 0.896 | 0.975 | 0.975 | 0.703 | 0.769 | 0.09 | 0.937 |
| synthetic | every step on the greedy path | 5412 | 0.936 | 0.829 | 0.982 | 0.97 | 0.683 | 0.776 | 0.16 | 0.925 |
| real | first merge (R->R-1) | 328 | 0.79 | 0.5 | 0.969 | 1.0 | 0.512 | 0.963 | 0.228 | 0.023 |
| real | every step on the greedy path | 634 | 0.823 | 0.5 | 1.0 | 1.0 | 0.588 | 0.965 | 0.234 | 0.048 |

## Draft paragraph for Sec. IV-B (numbers filled from the CSVs)

The merge cost \Delta(a,b)=\frac{n_a n_b}{n_a+n_b}W_2^2(a,b) scores a single pair; it is a heuristic, not a distance between mixtures, and greedy minimisation of it is not guaranteed optimal. In an offline study we reduced 5412 synthetic and 634 real (class mixture, m) instances (R<=10) to m<R components and compared against exhaustive search over all partitions, scoring KL(p||q) on shared Monte-Carlo samples. Greedy-$\Delta$ reached the KL optimum (within MC error) in 65% of synthetic instances with m>=2 (mean KL/KL_opt 1.33, median 1.00) and 52% of real instances (mean ratio 1.07); the rank correlation between $\Delta$ and the KL increase of a candidate merge had median 0.94, and $\Delta$ selected the KL-cheapest pair in 70% of first merges. A KL-based (Runnalls) greedy rule reached the optimum more often (76% synthetic, 95% real) but is likewise a heuristic. Merging is deterministic in the sense tested: the serialised packet was byte-identical under every input permutation we tried (3 per instance) for $\Delta$-greedy; we make no claim beyond those tests.

## Failure cases


### Synthetic -- worst by ratio KL/KL_opt (can be dominated by near-zero KL_opt)

**syn_d2_R8_overlapping_05** (d=2, R=8, m=6, regime=overlapping): KL(delta_greedy)=0.0002 vs optimum 0.0000, ratio 304.87; kl_greedy ratio 304.87. Component weights [0.2268, 0.1902, 0.121, 0.1156, 0.1084, 0.1019, 0.0893, 0.0468]. delta_greedy partition `0|1|2|3,5|4,6|7`; optimum partition `0,7|1|2|3,5|4|6`.
  First departure from the optimum at greedy step 1: delta_greedy merged groups [4] and [6] (weights [0.1084, 0.0893]; Delta=8.08, true KL increase 0.0002) because that pair had the smallest Delta; the pair that increases KL least at that step was [[0], [7]] (KL increase -0.0000, Delta rank 4 of 21). The smallest component (index 7, weight 0.0468) was not involved in the merge delta_greedy chose.

**syn_d2_R8_imbalanced_46** (d=2, R=8, m=6, regime=imbalanced): KL(delta_greedy)=0.0010 vs optimum 0.0000, ratio 107.99; kl_greedy ratio 1.00. Component weights [0.2271, 0.1956, 0.135, 0.1203, 0.1185, 0.1138, 0.0671, 0.0225]. delta_greedy partition `0|1,7|2,5|3|4|6`; optimum partition `0|1,3,7|2|4|5|6`.
  First departure from the optimum at greedy step 1: delta_greedy merged groups [2] and [5] (weights [0.135, 0.1138]; Delta=43.9, true KL increase 0.0010) because that pair had the smallest Delta; the pair that increases KL least at that step was [[1, 7], [3]] (KL increase -0.0000, Delta rank 2 of 21). The smallest component (index 7, weight 0.0225) was not involved in the merge delta_greedy chose.

**syn_d2_R6_overlapping_36** (d=2, R=6, m=4, regime=overlapping): KL(delta_greedy)=0.0002 vs optimum 0.0000, ratio 37.42; kl_greedy ratio 37.42. Component weights [0.2856, 0.2002, 0.1947, 0.1743, 0.1112, 0.034]. delta_greedy partition `0|1|2|3,4,5`; optimum partition `0|1,5|2|3,4`.
  First departure from the optimum at greedy step 1: delta_greedy merged groups [3, 4] and [5] (weights [0.2855, 0.034]; Delta=22.5, true KL increase 0.0002) because that pair had the smallest Delta; the pair that increases KL least at that step was [[1], [5]] (KL increase -0.0000, Delta rank 2 of 10). The smallest component (index 5, weight 0.0340) was involved in the merge delta_greedy chose.

### Synthetic -- worst by absolute excess KL (KL - KL_opt, nats)

**syn_d8_R4_separated_45** (d=8, R=4, m=2, regime=separated): KL(delta_greedy)=2.5276 vs optimum 1.8516, ratio 1.37; kl_greedy ratio 1.00. Component weights [0.3775, 0.2497, 0.1926, 0.1802]. delta_greedy partition `0,1|2,3`; optimum partition `0|1,2,3`.
  First departure from the optimum at greedy step 1: delta_greedy merged groups [0] and [1] (weights [0.3775, 0.2497]; Delta=8.89e+03, true KL increase 1.9051) because that pair had the smallest Delta; the pair that increases KL least at that step was [[2, 3], [1]] (KL increase 1.2291, Delta rank 2 of 3). The smallest component (index 3, weight 0.1802) was not involved in the merge delta_greedy chose.

**syn_d8_R4_separated_42** (d=8, R=4, m=2, regime=separated): KL(delta_greedy)=2.7709 vs optimum 2.1034, ratio 1.32; kl_greedy ratio 1.00. Component weights [0.3685, 0.2727, 0.2005, 0.1582]. delta_greedy partition `0,1|2,3`; optimum partition `0|1,2,3`.
  First departure from the optimum at greedy step 1: delta_greedy merged groups [0] and [1] (weights [0.3685, 0.2727]; Delta=8.67e+03, true KL increase 1.9837) because that pair had the smallest Delta; the pair that increases KL least at that step was [[2, 3], [1]] (KL increase 1.3162, Delta rank 3 of 3). The smallest component (index 3, weight 0.1582) was not involved in the merge delta_greedy chose.

**syn_d32_R4_separated_41** (d=32, R=4, m=3, regime=separated): KL(delta_greedy)=1.8956 vs optimum 1.3371, ratio 1.42; kl_greedy ratio 1.00. Component weights [0.4746, 0.2316, 0.1686, 0.1252]. delta_greedy partition `0,3|1|2`; optimum partition `0|1|2,3`.
  First departure from the optimum at greedy step 0: delta_greedy merged groups [0] and [3] (weights [0.4746, 0.1252]; Delta=4.86e+03, true KL increase 1.8956) because that pair had the smallest Delta; the pair that increases KL least at that step was [[2], [3]] (KL increase 1.3371, Delta rank 2 of 6). The smallest component (index 3, weight 0.1252) was involved in the merge delta_greedy chose.

### Real -- worst by ratio KL/KL_opt (can be dominated by near-zero KL_opt)

**real_r060_e3_c075** (d=128, R=6, m=5, regime=real): KL(delta_greedy)=16.9282 vs optimum 9.0890, ratio 1.86; kl_greedy ratio 1.00. Component weights [0.3333, 0.2381, 0.1905, 0.1429, 0.0476, 0.0476]. delta_greedy partition `0|1|2|3|4,5`; optimum partition `0|1|2,3|4|5`.
  First departure from the optimum at greedy step 0: delta_greedy merged groups [4] and [5] (weights [0.0476, 0.0476]; Delta=1.04, true KL increase 16.9282) because that pair had the smallest Delta; the pair that increases KL least at that step was [[2], [3]] (KL increase 9.0890, Delta rank 7 of 15). The smallest component (index 4, weight 0.0476) was involved in the merge delta_greedy chose.

**real_r005_e3_c032** (d=128, R=5, m=4, regime=real): KL(delta_greedy)=14.7179 vs optimum 8.2165, ratio 1.79; kl_greedy ratio 1.00. Component weights [0.4444, 0.3889, 0.0556, 0.0556, 0.0556]. delta_greedy partition `0|1|2,4|3`; optimum partition `0,1|2|3|4`.
  First departure from the optimum at greedy step 0: delta_greedy merged groups [2] and [4] (weights [0.0556, 0.0556]; Delta=0.919, true KL increase 14.7179) because that pair had the smallest Delta; the pair that increases KL least at that step was [[0], [1]] (KL increase 8.2165, Delta rank 3 of 10). The smallest component (index 2, weight 0.0556) was involved in the merge delta_greedy chose.

**real_r060_e4_c054** (d=128, R=4, m=3, regime=real): KL(delta_greedy)=23.0859 vs optimum 14.0094, ratio 1.65; kl_greedy ratio 1.00. Component weights [0.4, 0.2667, 0.2667, 0.0667]. delta_greedy partition `0|1,3|2`; optimum partition `0,2|1|3`.
  First departure from the optimum at greedy step 0: delta_greedy merged groups [1] and [3] (weights [0.2667, 0.0667]; Delta=2.42, true KL increase 23.0859) because that pair had the smallest Delta; the pair that increases KL least at that step was [[0], [2]] (KL increase 14.0094, Delta rank 2 of 6). The smallest component (index 3, weight 0.0667) was involved in the merge delta_greedy chose.

### Real -- worst by absolute excess KL (KL - KL_opt, nats)

**real_r005_e3_c004** (d=128, R=3, m=2, regime=real): KL(delta_greedy)=66.9052 vs optimum 45.0913, ratio 1.48; kl_greedy ratio 1.00. Component weights [0.6667, 0.1667, 0.1667]. delta_greedy partition `0|1,2`; optimum partition `0,2|1`.
  First departure from the optimum at greedy step 0: delta_greedy merged groups [1] and [2] (weights [0.1667, 0.1667]; Delta=2.13, true KL increase 66.9052) because that pair had the smallest Delta; the pair that increases KL least at that step was [[0], [2]] (KL increase 45.0913, Delta rank 2 of 3). The smallest component (index 1, weight 0.1667) was involved in the merge delta_greedy chose.

**real_r005_e3_c058** (d=128, R=3, m=2, regime=real): KL(delta_greedy)=54.4393 vs optimum 34.6619, ratio 1.57; kl_greedy ratio 1.00. Component weights [0.7143, 0.1429, 0.1429]. delta_greedy partition `0|1,2`; optimum partition `0,1|2`.
  First departure from the optimum at greedy step 0: delta_greedy merged groups [1] and [2] (weights [0.1429, 0.1429]; Delta=1.45, true KL increase 54.4393) because that pair had the smallest Delta; the pair that increases KL least at that step was [[0], [1]] (KL increase 34.6619, Delta rank 2 of 3). The smallest component (index 1, weight 0.1429) was involved in the merge delta_greedy chose.

**real_r005_e3_c083** (d=128, R=4, m=2, regime=real): KL(delta_greedy)=92.3737 vs optimum 75.1976, ratio 1.23; kl_greedy ratio 1.00. Component weights [0.4286, 0.2857, 0.1429, 0.1429]. delta_greedy partition `0|1,2,3`; optimum partition `0,1,3|2`.
  First departure from the optimum at greedy step 1: delta_greedy merged groups [1, 3] and [2] (weights [0.4286, 0.1429]; Delta=5.13, true KL increase 49.2704) because that pair had the smallest Delta; the pair that increases KL least at that step was [[1, 3], [0]] (KL increase 32.0944, Delta rank 3 of 3). The smallest component (index 2, weight 0.1429) was involved in the merge delta_greedy chose.


