# MiSFP CIFAR-100 tuning: progress note

Last updated: 2026-11-27 19:20 (+07). Phase 2 finished (see "Phase 2 results" below). Machine: RTX 4070 12 GB, 20 cores, 31 GB RAM.
WORK = `/home/dung/misfp_work` (venv: `$WORK/venv`, conda Python 3.11, torch 2.5.1+cu121).
Protocol (fixed): IID, 200 clients, 5 edges, frac 0.1, t1=5, t2=10, val_from_train=0.1.
Selection is on validation only (mean of last 5 evaluated rounds). `--comm-ratio 2.0` (communication per round
at most 2x the untuned default K4). Test accuracy has never been used for selection.

## Where the accuracy is, and the gap to the paper

| What | Accuracy |
|---|---|
| Paper, MiSFP-K4 IID CIFAR-100, 200 rounds | 60.01 (H-SFP 55.10) |
| Repo's own earlier campaign, 60 rounds, same config (`journal_v1/provenance/misfp_iid_*_s1.json`) | H-SFP 10.8, K1 10.4, K2 15.9, K4 15.8 |
| This session, default K4, 60 rounds (validation) | 15.3 |
| This session, best selectable config, 60 rounds (validation) | 20.0 |
| Same config family at 200 rounds (s5, validation) | 19.7-19.9 |

The gap to the paper is about 40 points, not 20. The paper's table is not reproduced by this code.
Where the paper's numbers come from still needs to be checked.

## Phase 1 (finished through s5; s6 stopped by me)

Tuner: `Sources/scripts/misfp/tune_cifar100.py`, state `$WORK/tune/tune_state.json`, reports `$WORK/tune_reports/`.
Branch `tune-cifar100` (commit 9540744).

| Stage | Winner (val) | Note |
|---|---|---|
| s1_pipeline | 19.35: `cloud_head=normlinear freeze_backbone=True` | default K4 15.32. Client sync scored 16.45 but cost 6.7 GB vs 1.5 GB (excluded) |
| s2_depth | 19.35 (unchanged) | depth 4 + sync 24.25 and depth 3 + sync 22.71, both excluded by the communication limit |
| s3_optim | 20.03: + `syn_epochs_cloud=20` | local_bs=32 19.81, others lower, supcon_temperature=0.2 14.65 |
| s4_misfp | 20.03 (unchanged) | k2 19.99, edge_out_cap=8 19.90, boundary refit 19.86, boundary samples=200 20.00 |
| s5_horizon (200 rounds) | 19.86: + `misfp_variant=k2` | top1 19.73, top2 19.86; about 9.9 h per run |
| s6_final | not completed | stopped on request; partial runs and logs kept, nothing deleted |

Finding: 200 rounds did not improve on 60 rounds. The tuned config plateaus at about 20% validation.

## Why (offline probes, `$WORK/diag/probe*.py`, train/val split only, no test data)

Linear head trained only on synthetic features from fitted statistics:

| Encoder (128-d split after layer 2) | Real-feature probe | Synthetic, diag Gaussian |
|---|---|---|
| Repo today (random 3x3 stem) | 33.4 | 15.0 |
| Pretrained ImageNet stem kept | 45.7 | 32.7 |
| Pretrained, 64 px, layer 3 (256-d) | 58.4 | 43.0 |
| Pretrained, 112 px, layer 4 (512-d) | 60.6 | 50.1 |

- The random stem feeds pretrained layers inputs they were not trained on (-12 points real, -17 synthetic).
- A diagonal Gaussian discards within-class correlation (about 18 points on the repo encoder).
  Shared full covariance from one round of data (4.5k samples): 15 -> 24 (repo encoder), 32.7 -> 36.3 (pretrained stem).
- l2/sqrt feature transforms: no effect.
- W2-barycenter prototypes: no better than moment pooling (K1: 31.0 vs 32.7; k-means with barycenter centers K4: 33.9 vs 35.7
  for the repo's greedy W2 merge + moment pooling). H-SFP's plain average: 30.6. Keeping every client component: 40.8
  (but near-raw statistics, higher communication, weaker privacy). The loss is the component cap, not the merge rule.

## Phase 2 (running)

Branch `tune-v2` (commit f1fea9e), tuner `Sources/scripts/misfp/tune_phase2.py`, state `$WORK/tune2`,
reports `$WORK/tune_reports2/`, tmux session `misfp-tune2`, driver `$WORK/drive2.sh`, log `$WORK/drive2.log`.
Started 2026-11-26 08:29 (+07). Base = phase-1 winner (`normlinear freeze_backbone syn_epochs_cloud=20`).

New code (both off by default; 29 old tests still pass, 6 new tests in `tests/test_misfp_shared_cov.py`, which is gitignored
and was added with `git add -f`):
1. `client_stem=pretrained`: keep ImageNet conv1/maxpool (`models/cnn_cifar.py`, `MiSFP/runner.py`).
2. `misfp_shared_cov=true`: class-shared within-class covariance in packets (clients, edges, cloud), correlated sampling,
   component diagonals unchanged (`misfp/packets.py`, `sampling.py`, `config.py`, `hierarchy_misfp.py`).
   Cost about 0.6 MB per round on edge->cloud (about 1% of total communication in smoke runs).

Stages: p1_repr (base, stem, cov, combo if both gain >= 0.5) -> p2_tune (k2, syn 200, cloud epochs 40, shrink 0.3,
client epochs 5) -> p3_horizon (top-3 at 200 rounds) -> p4_final (seeds 1-3 + matched H-SFP; test shown only here).
Expected: first p1 scores about 2 h after launch (about 10:30), p1 done in 4-6 h.

## Resume tomorrow

```bash
tmux attach -t misfp-tune2                      # or: tail -f /home/dung/misfp_work/drive2.log
cd /home/dung/Split-Federated-Merging-Learning/Sources
MISFP_TUNE_ROOT=/home/dung/misfp_work/tune2 MISFP_REF_STATE=/home/dung/misfp_work/tune/tune_state.json \
  /home/dung/misfp_work/venv/bin/python scripts/misfp/tune_phase2.py rank --comm-ratio 2.0
```
If a stage failed, read the run's `run.log` (path printed), fix, and rerun the same stage command (only unfinished runs rerun).
Run directories and logs must not be deleted. Nothing has been pushed to GitHub.

## Open decisions for the user

- Protocol-changing options not applied: freeze the whole client encoder (no client training, almost no model-sync traffic),
  deeper pretrained split (layer 3/4, bigger input). The probe says these are what could approach 60%.
- Whether `--comm-ratio 2.0` stays firm.
- Whether to add a larger edge->cloud component cap to p2_tune.
- Check how the paper's 60% was obtained before using it as a target.


## Phase 2 results (finished 2026-11-27 09:20; selection on validation; test shown once, after p4_final)

Reports: `$WORK/tune_reports2/` (`final.txt` has the ranked table with test). Best config (validation 33.72, 200 rounds, seed 1):
`--set client_stem=pretrained --set cloud_head=normlinear --set freeze_backbone=true --set ssl_epochs_client=5 --set syn_epochs_cloud=20`

| Stage | Result (validation) |
|---|---|
| p1_repr (60 r) | base 20.03; `misfp_shared_cov` 19.95 (no gain); **`client_stem=pretrained` 32.80 (+12.8)**; no combo run (only one factor gained) |
| p2_tune (60 r, on stem) | `ssl_epochs_client=5` 33.40; k2 32.68; cloud epochs 40 32.38; 200 synthetic samples/class 31.89 |
| p3_horizon (200 r) | top1 33.72, top3 (k2) 32.71, top2 32.60 |
| p4_final (200 r, 3 seeds) | MiSFP val 32.95 +- 0.71, test 32.73 +- 0.12; H-SFP matched val 20.27 +- 0.55, test 20.11 +- 0.29 |

- Communication at 200 rounds: MiSFP 5.2 GB, matched H-SFP 4.8 GB; per round the same as the untuned default K4 (about 26 MB). Nearly all of it is model sync.
- 200 rounds adds only about 0.3 over 60 rounds (33.4 -> 33.7): plateau.
- The shared covariance helped in the offline probe but not in the full pipeline. Not yet understood.
- H-SFP with the same pretrained stem stays at about 20%, so MiSFP's gain over it (+12.6 test) is not explained by the stem alone. Not yet understood.
- Gap to the paper's 60.01: about 27 points (was about 40).
- Seeds 2 and 3 were not used for selection and confirm seed 1 (32.32, 32.79 validation).
- The tmux session `misfp-tune2` has exited; all stages are complete.

## Phase 3 (started 2026-11-27 19:32): component cap and 400 rounds

Correction to the phase-2 note: the 200-round curve is not flat. Validation of the best run climbs from about 29% (round 100)
to 33.7% (round 200). The runs use a cosine LR schedule annealed to their own last round, so a 60-round and a 200-round run both
end annealed (33.4 vs 33.7). Whether more rounds help is untested, not shown to be useless.

Offline probe (`$WORK/diag/probe5.py`, pretrained stem, 3 seeds, 200 clients, synthetic-probe accuracy):
moment pooling beats W2-barycentre aggregation at K<=4 by 1.4-2 points (K=1: 32.5 vs 30.5; K=4: 35.3 vs 33.9);
the gap closes at K=16 (37.0 vs 36.8). More components help: K=1 32.5, K=4 35.3, K=8 36.1, K=16 37.0.

Running: tmux `misfp-tune3`, driver `$WORK/drive3.sh`, tuner `Sources/scripts/misfp/tune_phase3.py` (branch tune-v2), state `$WORK/tune3`,
reports `$WORK/tune_reports3/`. q1_cap: base, `misfp_edge_out_cap` 8 and 16 (60 rounds). q2_long: top-2 configs at 400 rounds.
Expected: q1 about 2-3 h, q2 about 12-14 h more. Larger caps raise edge->cloud traffic.

## Barycentre aggregation and weights (2026-11-28)

Offline probe `$WORK/diag/probe6.py` (pretrained stem, 3 seeds, synthetic-probe acc). Weights: equal / count / robust
(Weiszfeld weights in W2 space x count). Columns: moment pooling equal/count/robust | W2 barycentre equal/count/robust.

| Scenario | K | moment eq/cnt/rob | barycentre eq/cnt/rob |
|---|---|---|---|
| IID, 20 clients | 1 | 27.7 / 28.6 / 28.8 | 25.1 / 27.1 / 27.1 |
| Dir0.3, 20 clients | 1 | 24.9 / 28.1 / 26.5 | 22.6 / 27.0 / 25.8 |
| Dir0.3, 200 clients | 1 | 31.7 / 32.5 / 32.4 | 28.5 / 31.8 / 32.0 |
| Dir0.3, 200 clients | 4 | 33.7 / 33.8 / 33.9 | 33.0 / 33.2 / 33.3 |

Count weights matter most (equal -> count: +1 to +3 moment, +2 to +3.5 barycentre). W2-distance (robust) weights add at most
+0.2 and hurt under Dir0.3 with 20 clients (28.1 -> 26.5): they down-weight clients that hold real class modes.
Barycentre never beat count-weighted moment pooling.

Code (branch tune-v2, commit 220079a): `misfp_merge_rule=barycenter` (count-weighted pairwise W2 barycentre merge; default `moment`).
Queued: tmux `misfp-tune4` (`$WORK/drive4.sh`) waits for phase 3, then runs r1_merge at 60 rounds: base, barycentre, edge_out_cap=1,
edge_out_cap=1 + barycentre. State `$WORK/tune4`, reports `$WORK/tune_reports4/`. Robust-weight option is not in the pipeline (offline: no gain).

## Diagnostic A and phase 5 (2026-11-28)

Diagnostic A (`$WORK/diag/diagA.py`, finished run p4_final misfp_best seed 2, run's own train/val split, real-feature linear probes):
untouched pretrained prefix 45.4 -> client output after federated training 37.7 -> edge output 37.0 -> pipeline cloud accuracy 32.5.
Loss budget: client training -7.6, edge -0.8, synthesis -4.5. Synthesis changes (shared cov, more components, barycentre) can recover at most about 4 points,
which is why they did nothing in the pipeline. The largest cheap loss is client training of the stem on ~2 samples/class.

New code (branch tune-v2): `client_frozen=true` (+ `client_sync=true`): fully frozen public pretrained client, no local training, no model transfer;
`image_size=64|112` (upsample + ImageNet normalisation); depth via `client_split_depth=3|4`.
Smoke (2 rounds): frozen layer 2 val 24.2, layer 3 @64px 32.3, layer 4 @112px 37.5; communication 17-32 MB vs 226 MB for a trained client.

Phase 5 running (tmux `misfp-tune5`, `$WORK/drive5.sh`, tuner `tune_phase5.py`, state `$WORK/tune5`, reports `$WORK/tune_reports5/`), 60 rounds, validation only:
B1 unfreeze+sync, B2 + supervised client objective, C0 frozen L2, C1 frozen L3@64, C2 frozen L4@112, D1 = C1 + shared cov + cap 8, D2 = C2 + same.
Then t2_long: top-2 at 200 rounds. Phase 3 (400 rounds) still finishing; phase 4 (barycentre merge) not yet queued again.

## Phase 5 results (2026-11-28 17:40): the 60% target is reached on validation (seed 1)

| Run (60 rounds unless noted) | Val | Comm |
|---|---|---|
| B1 unfreeze + client sync (SupCon) | 32.64 | 6.8 GB |
| B2 B1 + supervised client objective | 32.53 | 6.8 GB |
| C0 frozen layer 2, 32 px | 38.60 | 0.3 GB |
| C1 frozen layer 3, 64 px | 49.62 | 0.4 GB |
| C2 frozen layer 4, 112 px | 55.22 | 0.7 GB |
| D1 C1 + shared cov + cap 8 | 49.59 | 0.7 GB |
| D2 C2 + shared cov + cap 8 | 56.32 | 1.3 GB |
| 200 rounds: D2 | **60.63** | 4.4 GB |
| 200 rounds: C2 (no shared cov) | 59.08 | 2.2 GB |

Config of the 60.63 run: `client_frozen=true client_sync=true client_split_depth=4 image_size=112 client_stem=pretrained cloud_head=normlinear
freeze_backbone=true misfp_shared_cov=true misfp_edge_out_cap=8 ssl_epochs_client=5 syn_epochs_cloud=20` (phase-5 state `$WORK/tune5`).

Phase 3 (finished): 400 rounds gave 32.86 / 32.94 validation, no gain over 200 rounds (about 33); more rounds do not help.

Caveats: validation only, one seed; test hidden until t3_final (seeds 2, 3; running, tmux `misfp-tune5b`, about 4 h) completes.
The winner is a frozen ImageNet ResNet-18 (all four stages, 112 px upsampled input): clients do not train, which differs from the paper's
layer-2 split, so comparisons with the paper's rows are not like for like. A matched H-SFP baseline under the same frozen encoder has not been run:
the untouched H-SFP class cannot run a frozen client (no gradients), so it needs a small adapter first.
