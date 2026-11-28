# Path A report (go/no-go for the frozen-encoder residual adapter)

Branch `path-a` (from `tune-v2`). All accuracies are **validation** (mean of the last 5 evaluated rounds unless stated); test is not read.

## P0: implementation checks

Flags added (all default off): `client_adapter_rank` (0 = off), `client_adapter_loss` (`anchor` | `supcon`), `client_adapter_mu`, `client_adapter_tau` (0.1), `client_adapter_lr` (1e-3), `client_anchor_beta` (0.9). Requires `client_frozen=true`, `client_sync=true` and `input_size == image_size`.

| Check (2 rounds, t1=1, t2=2, seed 1) | validation after rounds 1, 2 | total comm (MB) | result |
|---|---|---|---|
| frozen on tune-v2 (reference) | [29.08, 41.46] | 31.5572 | - |
| frozen on path-a, flags off | [29.08, 41.46] | 31.5572 | identical to reference |
| adapter, lr = 0 (identity), after RNG fix | [29.08, 41.46] | 58.3150 | identical to reference |
| adapter, lr = 0, BEFORE the RNG fix | [29.14, 41.2] | 58.3150 | DIFFERS from reference |

The first identity run failed: `torch.manual_seed(0)` inside `fork_rng(devices=[])` reseeded the CUDA generator and never restored it, which shifted GPU randomness. Fixed by saving and restoring the CPU state and seeding the adapter from its own generator; a CUDA-RNG unit test was added. One stray unnamed run was started by mistake into `pathA/p0/` (left in place).
Unit tests: 40 pass (29 original + 6 shared-covariance + barycenter + 4 adapter, incl. 'backward/step changes only adapter parameters').

## P1a: offline frozen baselines (same frozen 112 px layer-4 features, same partitions and validation split, seed 1)

Uplink = one-shot, full participation (all 200 clients), fp32. Not comparable to the per-round cost of the federated runs. FedCOF uses the official server classes (`dipamgoswami/FedCOF`, read before use); all other baselines are my reimplementations.

| Method | iid s1 val | dir0.1 s1 val | uplink MB (iid s1) |
|---|---|---|---|
| centralized_logreg | 63.22 | 63.22 | - |
| fedncm | 50.44 | 50.44 | 35.0 |
| fed3r | 57.78 | 57.78 | 135.2 |
| fedcof | 58.56 | 58.02 | 35.0 |
| fedpft_K1 | 60.88 | 57.06 | 70.0 |
| fedpft_K4 | 61.00 | 61.12 | 166.8 |
| fedpft_K10 | 60.20 | 61.74 | 175.9 |
| gh_naive_bayes_diag | 47.70 | 47.70 | 70.0 |
| gh_lda | 57.46 | 57.46 | 135.2 |
| gh_qda_shrunk | 60.28 | 60.28 | 9005.0 |

## P1b: federated screening (60 rounds, seed 1)

**IID**

| Run | val | comm / round (MB) | total (GB) | hours | note |
|---|---|---|---|---|---|
| F0 frozen, no cov (phase-5 run) | 55.22 | 11.28 | 0.66 | 1.2 | reused, not rerun |
| F1 frozen + shared cov, cap 8 (phase-5 run) | 56.32 | 22.39 | 1.31 | 1.1 | reused, not rerun |
| A-sup (SupCon only) | 54.66 | 22.16 | 1.30 | 2.8 | base: frozen cap 8, rank 64 |
| A-anc (mu=0) | 52.72 | 23.53 | 1.38 | 2.5 | base: frozen cap 8, rank 64 |
| A-reg (mu=0.1) | 53.16 | 23.53 | 1.38 | 2.5 | base: frozen cap 8, rank 64 |
| A-reg1 (mu=1.0) | 54.79 | 23.53 | 1.38 | 2.5 | base: frozen cap 8, rank 64 |
| A-r16 (rank 16) | 54.30 | 15.84 | 0.93 | 2.1 | base: best anchor variant |
| A-lr (lr 3e-4) | 54.59 | 23.53 | 1.38 | 2.1 | base: best anchor variant |
| A-cov (+shared cov) | 55.87 | 34.18 | 2.00 | 2.2 | base: best anchor variant |

**Dir(0.1)**

| Run | val | comm / round (MB) | total (GB) | hours | note |
|---|---|---|---|---|---|
| F0 | 52.10 | 5.70 | 0.33 | 1.1 |  |
| F1 | 53.94 | 16.44 | 0.96 | 1.1 |  |
| adapter_top1 | 53.62 | 28.27 | 1.66 | 1.3 | rank 64, loss anchor, mu 1.0, lr 0.001, cov True |
| adapter_top2 | 51.07 | 17.62 | 1.03 | 1.3 | rank 64, loss anchor, mu 1.0, lr 0.001, cov False |

## Gate A1

- **IID**: best frozen = explore6 56.32; best adapter = refine2 55.87 -> gain -0.45 (needs >= +2.00): **fail**; adapter comm/round 34.18 MB vs 2x F1 = 44.78 MB: **pass**
- **Dir(0.1)**: best frozen = F1 53.94; best adapter = adapter_top1 53.62 -> gain -0.32 (needs >= +2.00): **fail**; adapter comm/round 28.27 MB vs 2x F1 = 32.88 MB: **pass**

**Gate A1: FAIL -> stop; no further tuning**

## Control and observations

- A-sup (SupCon only, the current client objective) scores 54.66 against F0 55.22 (-0.56). It is below F0, which is consistent with the finding that local client training does not help. (A-sup uses edge cap 8 and F0 the default cap; one seed.)
- Anchor runs by regularisation strength mu: mu=0.0: 52.72, mu=0.1: 53.16, mu=1.0: 54.79. Stronger pull toward the pretrained feature scores higher, i.e. every step away from the frozen feature cost accuracy.
- Single seed, 60 rounds, validation only; differences below about 0.5 points are within the run-to-run variation seen elsewhere in this project.

## P2

Not run: gate A1 did not pass, so per the protocol the investigation stops here without further tuning.

