# End-to-end merge-rule study: summary

Branch `merge-ablation`. Everything below is computed from files in this folder by scripts in `scripts/misfp/merge_ablation/`.

## What the results show

1. The compression function (`compress_classes`/`greedy_merge_to_cap`) is deterministic for kappa-greedy and delta-greedy as tested: 0 mismatches in 3,090,400 permutation comparisons on the cap path (100 permutations of 7726 mixture-m cases, float32 and float16) and 244,800 on the byte-budget path (1220 of 1224 cases merged across classes), none across 3 fresh processes or for CUDA-tensor inputs; merging itself always runs on the CPU, and this says nothing about the training pipeline.
2. Selecting the exhaustive optimum on the scoring samples biases it very little: on 3 independent sample sets the mean optimal KL moves by +0.0005 nats (0.10%) on synthetic and +0.042 nats (0.14%, 95% CI 0.004 to 0.081) on real instances, and no ranking of the rules (by mean KL, mean ratio or % at optimum) changes.
3. No end-to-end comparison exists yet (0 of 32 queued runs finished): the 3-round smoke gate showed that S2 (client budget 2.0) performs no client merges at all, so the queue was not started and no accuracy claim is made.
4. In the smoke runs merging happens only at the edge output at default caps (S1: roughly 0.3 merges per class per round) and about 0.9-1.0 merges per class per round with edge-output cap 2 (S3); clients hold under 1.6 components per class on average, so client-side merging cannot exceed about 0.5 merges per class.
5. Nothing measured here contradicts the paper's choice of kappa-greedy offline (it reaches the KL optimum more often than delta-greedy), but two statements need care: delta-greedy is better only on its own objective J (and marginally faster) and not on any KL measure, and merging improves held-out NLL relative to the unmerged mixture, so KL fidelity is not generalization; the end-to-end effect is untested.

## Table XIII (end-to-end, final-round test top-1/macro-F1; `table_e2e.tex`)

Queued runs: 32 (P1 20, P2 6, P3 6). Missing runs are not imputed.

| setting | rule | runs finished | acc (%) | macro-F1 (%) | acc diff vs kappa (mean ± SD [95% CI], n) | total MB | proto MB | merges/round | wall h |
|---|---|---|---|---|---|---|---|---|---|
| S1 | kl_greedy | 0/3 | missing | missing | missing | missing | missing | missing | missing |
| S1 | delta_greedy | 0/3 | missing | missing | missing | missing | missing | missing | missing |
| S2 | kl_greedy | 0/5 | missing | missing | missing | missing | missing | missing | missing |
| S2 | delta_greedy | 0/5 | missing | missing | missing | missing | missing | missing | missing |
| S2 | random | 0/3 | missing | missing | missing | missing | missing | missing | missing |
| S2 | drop_smallest | 0/3 | missing | missing | missing | missing | missing | missing | missing |
| S3 | kl_greedy | 0/5 | missing | missing | missing | missing | missing | missing | missing |
| S3 | delta_greedy | 0/5 | missing | missing | missing | missing | missing | missing | missing |

## Smoke gate: merges per site (3 rounds, kappa-greedy, seed 1; not part of Table XIII)

| setting | site | merges/round (mean of 3 rounds) | merges per class | components/class before -> after |
|---|---|---|---|---|
| S1 | client | 0 | 0.000 | 1.48 -> 1.48 |
| S1 | edge_in | 0 | 0.000 | 2.56 -> 2.56 |
| S1 | edge_out | 110 | 0.311 | 2.56 -> 2.25 |
| S1 | cloud | 0 | 0.000 | 7.92 -> 7.92 |
| S2 | client | 0 | 0.000 | 1.48 -> 1.48 |
| S2 | edge_in | 0 | 0.000 | 2.56 -> 2.56 |
| S2 | edge_out | 110 | 0.311 | 2.56 -> 2.25 |
| S2 | cloud | 0 | 0.000 | 7.92 -> 7.92 |
| S3 | client | 0 | 0.000 | 1.48 -> 1.48 |
| S3 | edge_in | 0 | 0.000 | 2.56 -> 2.56 |
| S3 | edge_out | 331 | 0.940 | 2.56 -> 1.62 |
| S3 | cloud | 0 | 0.000 | 5.71 -> 5.71 |

## Part A: determinism

```
{
 "n_instances_tested": 1680,
 "n_instance_m_cases": 7726,
 "perms_per_instance": 100,
 "rules": [
  "kl_greedy",
  "delta_greedy"
 ],
 "precisions": [
  "float32",
  "float16"
 ],
 "cap_path": {
  "checks": 3090400,
  "mismatches": 0,
  "by_rule_prec": {}
 },
 "n_overflow_float16_identity": 0,
 "budget_path": {
  "checks": 244800,
  "mismatches": 0,
  "by_rule_prec": {},
  "n_groups": 204,
  "budgets": [
   0.8,
   0.6,
   0.4
  ],
  "n_cases": 1224,
  "n_cases_with_cross_class_merges": 1220
 },
 "fresh_processes": {
  "n_processes": 3,
  "n_hashes_each": 33352,
  "mismatches": 0
 },
 "device": {
  "cuda_available": true,
  "merge_device_in_pipeline": "cpu",
  "why": "compress_classes only sees ClassMixture, whose __post_init__ moves counts/means/variances to CPU; hierarchy_misfp.py calls compress_classes on deserialised packets and fit output (CPU)",
  "cuda_input_checks": 33352,
  "cuda_input_mismatches": 0
 },
 "total_mismatches": 0,
 "wall_s": 1304.5446152687073
}
```

## Part B: selection bias (independent samples; `table_A_independent.tex`)

```
{
 "shift_synthetic": {
  "n_instances_m_ge_2": 5412,
  "mean_kl_opt_E1": 0.561726191927607,
  "mean_kl_opt_independent": 0.5622660127073349,
  "mean_shift_nats": 0.0005398207797277906,
  "shift_ci95": [
   0.0001346278801118311,
   0.0009760565812137895
  ],
  "mean_shift_relative": 0.0009610033989608953
 },
 "shift_real": {
  "n_instances_m_ge_2": 634,
  "mean_kl_opt_E1": 29.469366513221505,
  "mean_kl_opt_independent": 29.51089210540436,
  "mean_shift_nats": 0.04152559218284847,
  "shift_ci95": [
   0.003676038818892949,
   0.08135626553845235
  ],
  "mean_shift_relative": 0.0014091104457307527
 }
}
```

Independent-sample vs original statistics per rule: `selection_bias_table.csv`. Rankings by mean KL, mean ratio and % at optimum are identical on both sample sets for synthetic and real.

