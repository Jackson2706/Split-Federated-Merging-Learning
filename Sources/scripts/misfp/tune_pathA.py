"""Path A (P1b): frozen encoder + trainable residual adapter trained against shared class anchors.

Grid is fixed by the task: u1_adapter (A-sup, A-anc, A-reg, A-reg1), u2_refine on the best anchor variant
(A-r16, A-lr, A-cov; one group, so no automatic combo), u3_dir (Dir(0.1): F0, F1, two best adapter variants).
F0/F1 on IID are the existing phase-5 runs (tune5 explore4 / explore6). Validation only; no test is read.

Phase 5 description follows.

Phase 5: where the 60% gap closes: unfreeze+sync (B), frozen deeper pretrained encoders (C), + synthesis (D).

Phase-3 description follows.

Phase 3: component cap and horizon on top of the phase-2 winner (validation-selected).

Phase-2 description follows.

Phase 2: representation and synthesis search for MiSFP on CIFAR-100 (validation-selected).

Same machinery as tune_cifar100.py (state, ranking, comm-ratio, validation-only selection), but
starts from the phase-1 winner and tests the two new mechanisms:

    client_stem=pretrained   keep the ImageNet conv1/maxpool (no random 3x3 stem)
    misfp_shared_cov=true    class-shared within-class covariance in the packets, correlated sampling

Stages: p1_repr, p2_tune (60 rounds), u3_dir (top-3 at 200 rounds), u4_final (seeds + matched H-SFP).
Run with MISFP_TUNE_ROOT set to a NEW directory; MISFP_REF_STATE (read-only) points at the phase-1
tune_state.json so --comm-ratio is relative to the same untuned default K4 run.

Original docstring follows.


Run from Sources/:

    python scripts/misfp/tune_cifar100.py plan   --stage s1_pipeline          # print runs, launch nothing
    python scripts/misfp/tune_cifar100.py run    --stage s1_pipeline --lanes 8 --gpus 0
    python scripts/misfp/tune_cifar100.py rank                                 # validation leaderboard
    python scripts/misfp/tune_cifar100.py best                                 # best config as --set flags
    python scripts/misfp/tune_cifar100.py status

Stages, in order (each starts from the best config found so far):

    s1_pipeline  frozen pretrained blocks, client sync, cloud head, residual edge,
                 client objective, synthetic samples per class
    s2_depth     client split depth 3 / 4 (forces client sync)
    s3_optim     learning rates, batch size, local epochs, SupCon temperature
    s4_misfp     K2, edge-output cap, boundary estimation, logit adjustment (non-IID)
    u3_dir   top-3 screened configs at the final horizon (default 200 rounds)
    u4_final     best 200-round config on seeds 2-3, plus H-SFP with the same
                 shared settings on seeds 1-3 (matched comparison)

--comm-ratio R keeps the search honest about MiSFP's point: a run is only selectable if
its communication per round is at most R times that of the untuned default K4 run.

Selection uses ONLY the validation split (val_from_train=0.1): the score is the mean
validation accuracy over the last 5 evaluated rounds. Test accuracy is never used for
selection and is shown only by `rank --show-test` once u4_final is complete.

A stage runs every single-factor option on top of its base config; if two or more
factor groups each beat the base by >= --min-gain points, it then runs one combined
config. The stage winner is its best run. Protocol settings that change the
communication budget (t1, t2, frac, num_users) are never tuned.
"""

import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CFG = "configs/classification/misfp/cifar100_misfp_k4_resnet50_5_10.yaml"
OUT = os.environ.get("MISFP_TUNE_ROOT", os.path.join(ROOT, "results", "misfp", "tune_pathA"))
REF_STATE = os.environ.get("MISFP_REF_STATE")
BASE0 = {"client_stem": "pretrained", "cloud_head": "normlinear", "freeze_backbone": True,
         "ssl_epochs_client": 5, "syn_epochs_cloud": 20}  # phase-2 winner
PARTITIONS = {"iid": {}, "dir0.7": {"partition": "dirichlet", "dirichlet_alpha": 0.7},
              "dir0.3": {"partition": "dirichlet", "dirichlet_alpha": 0.3},
              "dir0.1": {"partition": "dirichlet", "dirichlet_alpha": 0.1}}
SYNC = {"client_sync": True, "client_global_sync": True}

# Each stage: {group: [option, ...]}; options in one group are mutually exclusive.
# F0: frozen, no covariance (phase-5 C2).  F1: frozen + shared covariance + edge cap 8 (phase-5 D2).
F0 = {"client_stem": "pretrained", "cloud_head": "normlinear", "freeze_backbone": True, "ssl_epochs_client": 5,
      "syn_epochs_cloud": 20, "client_frozen": True, "client_sync": True, "client_split_depth": 4, "image_size": 112}
F1 = {**F0, "misfp_shared_cov": True, "misfp_edge_out_cap": 8}
# Adapter base: frozen config with K4 and edge cap 8, no covariance; client augmentation size must equal image_size.
ADAPT = {**F0, "input_size": 112, "misfp_edge_out_cap": 8, "client_adapter_rank": 64,
         "client_adapter_loss": "anchor"}      # client_adapter_mu defaults to 0; A-anc sets it explicitly
BASE0 = dict(ADAPT)
STAGES = {
    "u1_adapter": {
        "adapter": [
            {"client_adapter_loss": "supcon"},                 # A-sup (control): SupCon only, no anchors
            {"client_adapter_mu": 0.0},                        # A-anc
            {"client_adapter_mu": 0.1},                        # A-reg
            {"client_adapter_mu": 1.0},                        # A-reg1
        ],
    },
    "u2_refine": {   # applied on top of the best of A-anc / A-reg / A-reg1; one group => no combo run
        "refine": [
            {"client_adapter_rank": 16},                       # A-r16
            {"client_adapter_lr": 3e-4},                       # A-lr
            {"misfp_shared_cov": True},                        # A-cov
        ],
    },
}
SCREEN_STAGES = list(STAGES)
ALL_STAGES = SCREEN_STAGES + ["u3_dir"]


# ----------------------------------------------------------------------------- state
def _state_path():
    return os.path.join(OUT, "tune_state.json")


def load_state():
    p = _state_path()
    if os.path.exists(p):
        with open(p) as fh:
            return json.load(fh)
    return {"runs": {}, "stage_base": {}}


def save_state(state):
    os.makedirs(OUT, exist_ok=True)
    tmp = _state_path() + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(state, fh, indent=2, sort_keys=True)
    os.replace(tmp, _state_path())


def signature(overrides, rounds, seed, partition):
    blob = json.dumps({"o": overrides, "r": rounds, "s": seed, "p": partition}, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def describe(overrides):
    return " ".join(f"{k}={v}" for k, v in sorted(overrides.items())) or "(default K4)"


# ----------------------------------------------------------------------------- results
def read_summary(run):
    hits = sorted(glob.glob(os.path.join(run["out_dir"], "**", "misfp_summary.json"), recursive=True))
    if not hits:
        return None
    with open(hits[-1]) as fh:
        s = json.load(fh)
    val = [100.0 * float(v) for v in (s.get("validation_accuracy") or []) if v is not None]
    if not val:
        return None
    tail = val[-5:]
    return {
        "score": sum(tail) / len(tail), "val_best": max(val), "val_final": val[-1],
        "rounds_logged": len(val),
        "test_final": 100.0 * (s.get("test_final_round") or {}).get("accuracy", float("nan")),
        "test_best_val": 100.0 * (s.get("test_best_val_checkpoint") or {}).get("accuracy", float("nan")),
        "total_comm_MB": (s.get("communication_MB") or {}).get("total_comm_MB"),
        "wall_h": (s.get("wall_time_s") or 0) / 3600.0,
        "summary_path": hits[-1],
    }


def refresh(state):
    for run in state["runs"].values():
        if run["status"] in ("done",):
            continue
        res = read_summary(run) if run.get("out_dir") else None
        if res is not None:
            run.update(status="done", **res)
    return state


def done_runs(state, stages=None, rounds=None):
    out = [r for r in state["runs"].values() if r["status"] == "done"]
    if stages is not None:
        out = [r for r in out if r["stage"] in stages]
    if rounds is not None:
        out = [r for r in out if r["rounds"] == rounds]
    return out


COMM_RATIO = None  # set by --comm-ratio
_STATE = None


def _ref_comm_per_round(partition):
    """Communication per round of the untuned default K4 run (the s1 base)."""
    sources = [(_STATE or {})]
    if REF_STATE and os.path.exists(REF_STATE):
        with open(REF_STATE) as fh:
            sources.append(json.load(fh))
    for st in sources:
        for r in st.get("runs", {}).values():
            if (r["status"] == "done" and r["overrides"] == {} and r["partition"] == partition
                    and r.get("total_comm_MB")):
                return r["total_comm_MB"] / r["rounds"]
    return None


def eligible(run):
    """A run is selectable unless it uses more than COMM_RATIO x the default's traffic per round."""
    comm, ref = run.get("total_comm_MB"), _ref_comm_per_round(run["partition"])
    if COMM_RATIO is None or comm is None or ref is None:
        return True
    return comm / run["rounds"] <= COMM_RATIO * ref


def best_of(runs):
    runs = [r for r in runs if eligible(r)]
    return max(runs, key=lambda r: r["score"]) if runs else None


# ----------------------------------------------------------------------------- planning
def register(state, stage, name, overrides, rounds, seed, partition):
    sig = signature(overrides, rounds, seed, partition)
    for rid, run in state["runs"].items():
        if run["sig"] == sig:  # identical config already planned or run: reuse it
            if stage not in run.setdefault("also_stages", []) and run["stage"] != stage:
                run["also_stages"].append(stage)
            return rid
    rid = f"{stage}__{name}__s{seed}_r{rounds}_{sig}"
    state["runs"][rid] = {"id": rid, "stage": stage, "name": name, "overrides": overrides,
                          "rounds": rounds, "seed": seed, "partition": partition, "sig": sig,
                          "status": "pending", "attempt": 0, "out_dir": None}
    return rid


def in_stage(run, stage):
    return run["stage"] == stage or stage in run.get("also_stages", [])


def stage_base(state, stage, args):
    """Base config for a screening stage = best screened config of the earlier stages."""
    if stage in state["stage_base"]:
        return state["stage_base"][stage]
    idx = SCREEN_STAGES.index(stage)
    prev = SCREEN_STAGES[:idx]
    for p in prev:
        if p not in state["stage_base"] or not stage_complete(state, p):
            sys.exit(f"[tune] stage {p} is not complete; run it before {stage}")
        if plan_combo(state, p, args) and not stage_complete(state, p):
            save_state(state)
            sys.exit(f"[tune] stage {p} still has its combined config to run; run {p} again")
    prev_runs = [r for r in done_runs(state, rounds=args.screen_rounds)
                 if any(in_stage(r, p) for p in prev) and r["partition"] == args.partition
                 and r["overrides"].get("client_adapter_loss") == "anchor"]
    base = dict(best_of(prev_runs)["overrides"]) if prev_runs else dict(BASE0)
    state["stage_base"][stage] = base
    return base


def plan_singles(state, stage, args):
    base = stage_base(state, stage, args)
    ids = []  # no base run in this grid
    for group, options in STAGES[stage].items():
        if group == "shrink" and not base.get("misfp_shared_cov"):
            continue  # only meaningful with the shared covariance on
        if group == "prior" and (args.partition == "iid" or base.get("cloud_head", "mlp") == "mlp"):
            continue  # logit adjustment needs a non-IID prior and a head with log_prior
        for i, opt in enumerate(options):
            if all(base.get(k) == v for k, v in opt.items()):
                continue  # already part of the base
            cfg = {**base, **opt}
            ids.append(register(state, stage, f"{group}{i}", cfg, args.screen_rounds,
                                args.seed, args.partition))
    return ids


def plan_combo(state, stage, args):
    base = state["stage_base"][stage]
    runs = [r for r in done_runs(state, rounds=args.screen_rounds)
            if in_stage(r, stage) and r["partition"] == args.partition]
    base_run = next((r for r in runs if r["overrides"] == base), None)
    if base_run is None:
        return []
    picks = {}
    for group, options in STAGES[stage].items():
        cands = [r for r in runs for opt in options
                 if r["overrides"] == {**base, **opt} and r["overrides"] != base]
        top = best_of(cands)
        if top is not None and top["score"] - base_run["score"] >= args.min_gain:
            picks[group] = top
    if len(picks) < 2:
        return []
    cfg = dict(base)
    for r in picks.values():
        cfg.update(r["overrides"])
    if cfg.get("client_split_depth", 2) > 2:
        cfg.update(SYNC)
    return [register(state, stage, "combo", cfg, args.screen_rounds, args.seed, args.partition)]


def plan_dir(state, args):
    """Dir(0.1): F0, F1 and the two best adapter variants (by IID validation, any u1/u2 adapter run)."""
    iid = [r for r in done_runs(state, rounds=args.screen_rounds)
           if r["partition"] == "iid" and r["overrides"].get("client_adapter_rank")]
    top, seen = [], set()
    for r in sorted(iid, key=lambda r: -r["score"]):
        k = json.dumps(r["overrides"], sort_keys=True)
        if k not in seen:
            seen.add(k); top.append(r)
        if len(top) == 2:
            break
    ids = [register(state, "u3_dir", "F0", dict(F0), args.screen_rounds, args.seed, "dir0.1"),
           register(state, "u3_dir", "F1", dict(F1), args.screen_rounds, args.seed, "dir0.1")]
    ids += [register(state, "u3_dir", f"adapter_top{i + 1}", dict(r["overrides"]), args.screen_rounds, args.seed, "dir0.1")
            for i, r in enumerate(top)]
    return ids


def plan_final(state, args):
    finals = [r for r in done_runs(state, stages=None, rounds=args.final_rounds)
              if in_stage(r, "u3_dir") and r["partition"] == args.partition]
    top = best_of(finals)
    if top is None:
        sys.exit("[tune] run u3_dir first")
    cfg = dict(top["overrides"])
    ids = [register(state, "u4_final", "misfp_best", cfg, args.final_rounds, s, args.partition)
           for s in args.final_seeds]
    shared = {k: v for k, v in cfg.items() if not k.startswith("misfp_")}
    if args.no_hsfp:   # the untouched H-SFP class cannot run a frozen client; matched baseline is added separately
        return ids
    hsfp = {**shared, "misfp_variant": "hsfp"}
    ids += [register(state, "u4_final", "hsfp_matched", hsfp, args.final_rounds, s, args.partition)
            for s in args.final_seeds]
    return ids


def stage_complete(state, stage):
    runs = [r for r in state["runs"].values() if in_stage(r, stage)]
    return bool(runs) and all(r["status"] == "done" for r in runs)


# ----------------------------------------------------------------------------- launching
def command(run):
    sets = {"epochs": run["rounds"], **PARTITIONS[run["partition"]], **run["overrides"],
            "output_dir": run["out_dir"]}
    cmd = [sys.executable, "main.py", "--task", "classification", "--method", "misfp",
           "--cfg", CFG, "--seed", str(run["seed"])]
    for k, v in sets.items():
        if isinstance(v, bool):
            v = "true" if v else "false"
        cmd += ["--set", f"{k}={v}"]
    return cmd


def launch(state, ids, args):
    queue = [rid for rid in ids if state["runs"][rid]["status"] != "done"]
    if not queue:
        print("[tune] nothing to run")
        return
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    running = {}  # rid -> (Popen, fh)
    n = 0
    while queue or running:
        while queue and len(running) < args.lanes:
            rid = queue.pop(0)
            run = state["runs"][rid]
            run["attempt"] += 1
            run["out_dir"] = os.path.join(OUT, "runs", rid, f"attempt{run['attempt']}")
            os.makedirs(run["out_dir"], exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[n % len(gpus)],
                       OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                       PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
            n += 1
            fh = open(os.path.join(run["out_dir"], "run.log"), "w")
            cmd = command(run)
            fh.write(" ".join(cmd) + "\n\n")
            fh.flush()
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
            run.update(status="running", started=time.time(), pid=proc.pid,
                       gpu=env["CUDA_VISIBLE_DEVICES"], command=" ".join(cmd))
            running[rid] = (proc, fh)
            save_state(state)
            print(f"[tune] start {rid} on GPU {env['CUDA_VISIBLE_DEVICES']}: {describe(run['overrides'])}")
        time.sleep(args.poll)
        for rid, (proc, fh) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            fh.close()
            run = state["runs"][rid]
            res = read_summary(run)
            if rc == 0 and res is not None:
                run.update(status="done", returncode=rc, **res)
                print(f"[tune] done  {rid}: val score {res['score']:.2f} ({res['wall_h']:.1f} h)")
            else:
                run.update(status="failed", returncode=rc)
                print(f"[tune] FAILED {rid} (exit {rc}); log: {os.path.join(run['out_dir'], 'run.log')}")
            del running[rid]
            save_state(state)


# ----------------------------------------------------------------------------- reporting
def print_rank(state, args):
    runs = [r for r in done_runs(state) if r["partition"] == args.partition]
    if not runs:
        print("[tune] no finished runs yet")
        return
    final_done = stage_complete(state, "u4_final")
    show_test = args.show_test and final_done
    if args.show_test and not final_done:
        print("[tune] test accuracy stays hidden until u4_final is complete (selection is on validation)")
    hdr = f"{'score':>6} {'val_best':>8} {'comm_GB':>7} {'rounds':>6} {'seed':>4}  {'stage':<12} config"
    if show_test:
        hdr = f"{'test':>6} " + hdr
    print(hdr)
    for r in sorted(runs, key=lambda r: (-r["rounds"], -r["score"])):
        comm = r.get("total_comm_MB")
        comm_s = f"{comm / 1024:7.1f}" if comm is not None else f"{'?':>7}"
        flag = "" if eligible(r) else "   [over --comm-ratio]"
        line = (f"{r['score']:6.2f} {r['val_best']:8.2f} {comm_s} {r['rounds']:6d} {r['seed']:4d}  "
                f"{r['stage']:<12} {describe(r['overrides'])}{flag}")
        if show_test:
            line = (f"{r['test_final']:6.2f} " if in_stage(r, "u4_final") else f"{'-':>6} ") + line
        print(line)
    if final_done:
        def _mean_sd(vals):
            m = sum(vals) / len(vals)
            return m, (sum((v - m) ** 2 for v in vals) / max(len(vals) - 1, 1)) ** 0.5
        for name, is_hsfp in (("MiSFP (tuned)", False), ("H-SFP (matched)", True)):
            rs = [r for r in runs if in_stage(r, "u4_final")
                  and (r["overrides"].get("misfp_variant") == "hsfp") == is_hsfp]
            if not rs:
                continue
            m, sd = _mean_sd([r["score"] for r in rs])
            line = f"[tune] {name}: validation {m:.2f} ± {sd:.2f}"
            if show_test:
                tm, tsd = _mean_sd([r["test_final"] for r in rs])
                line += f" | final-round test {tm:.2f} ± {tsd:.2f}"
            print(line + f"  (seeds {sorted(r['seed'] for r in rs)})")


def print_status(state):
    for r in sorted(state["runs"].values(), key=lambda r: (ALL_STAGES.index(r["stage"]), r["id"])):
        extra = f"score {r['score']:.2f}" if r["status"] == "done" else (r.get("out_dir") or "")
        print(f"{r['status']:8s} {r['stage']:<12} {r['name']:<14} r{r['rounds']:<4} s{r['seed']} {extra}")


def print_best(state, args):
    rounds = args.final_rounds if done_runs(state, rounds=args.final_rounds) else args.screen_rounds
    top = best_of([r for r in done_runs(state, rounds=rounds) if r["partition"] == args.partition])
    if top is None:
        print("[tune] no finished runs yet")
        return
    print(f"# best at {rounds} rounds: validation score {top['score']:.2f} ({top['id']})")
    print(" ".join(f"--set {k}={'true' if v is True else 'false' if v is False else v}"
                   for k, v in sorted(top["overrides"].items())))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("plan", "run", "rank", "best", "status"))
    ap.add_argument("--stage", choices=ALL_STAGES)
    ap.add_argument("--partition", choices=sorted(PARTITIONS), default="iid")
    ap.add_argument("--screen-rounds", type=int, default=60)
    ap.add_argument("--final-rounds", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--final-seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--min-gain", type=float, default=0.5, help="points over the stage base")
    ap.add_argument("--lanes", type=int, default=8, help="concurrent runs")
    ap.add_argument("--gpus", default="0", help="comma-separated GPU ids, assigned round-robin")
    ap.add_argument("--threads", type=int, default=6, help="CPU threads per run")
    ap.add_argument("--poll", type=int, default=30, help="seconds between checks")
    ap.add_argument("--show-test", action="store_true")
    ap.add_argument("--no-hsfp", action="store_true", help="u4_final: MiSFP seeds only")
    ap.add_argument("--comm-ratio", type=float, default=None,
                    help="only select runs whose communication per round is at most this multiple "
                         "of the default K4 run's; pass the same value on every call")
    args = ap.parse_args()
    global COMM_RATIO, _STATE
    COMM_RATIO = args.comm_ratio

    state = _STATE = refresh(load_state())
    if args.action in ("rank", "best", "status"):
        {"rank": lambda: print_rank(state, args), "best": lambda: print_best(state, args),
         "status": lambda: print_status(state)}[args.action]()
        save_state(state)
        return
    if not args.stage:
        ap.error("--stage is required for plan/run")

    if args.stage in STAGES:
        ids = plan_singles(state, args.stage, args)
    elif args.stage == "u3_dir":
        ids = plan_dir(state, args)
    else:
        sys.exit("unknown stage")
    save_state(state)

    if args.action == "plan":
        for rid in ids:
            run = dict(state["runs"][rid], out_dir=state["runs"][rid]["out_dir"] or "<set at launch>")
            print(f"# {rid} [{run['status']}]\n{' '.join(command(run))}")
        print(f"# {len(ids)} runs; combo run (if any) is planned after the singles finish")
        return

    launch(state, ids, args)
    if args.stage in STAGES:
        combo = plan_combo(refresh(state), args.stage, args)
        save_state(state)
        if combo:
            print(f"[tune] combining winning factors: {describe(state['runs'][combo[0]]['overrides'])}")
            launch(state, combo, args)
    save_state(refresh(state))
    stage_runs = [r for r in state["runs"].values() if in_stage(r, args.stage)]
    winner = best_of([r for r in stage_runs if r["status"] == "done"])
    if winner:
        print(f"[tune] {args.stage} winner: {winner['score']:.2f} val  {describe(winner['overrides'])}")
    failed = [r["id"] for r in stage_runs if r["status"] == "failed"]
    if failed:
        print(f"[tune] {len(failed)} failed run(s); rerun the stage to retry: {failed}")


if __name__ == "__main__":
    main()
