"""Bit-identity check for speed-ups (debug config, paper reference pipeline, oracle every round).

  python tools/prof/equiv_check.py OUTDIR [--device cpu|cuda] [--base "<args>"] [--cand "<args>"]
                                   [--base-env K=V,...] [--cand-env K=V,...] [--skip-acc]

Runs main.py twice (baseline, candidate) and compares, exactly (string equality of the CSV fields):
training columns of metrics.csv, every column of oracle.csv, and summary.json test_accuracy.
--skip-acc compares accuracy/macro_f1 only on rounds where both runs evaluated (for eval_every)
and skips test_accuracy (the selected checkpoint depends on which rounds were evaluated).
Exit code 0 = identical.
"""
import argparse
import csv
import json
import os
import shlex
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REF = ["--ablation", "full_e_hsfp", "--set", "ehsfp.use_serverless_simulation=false",
       "--set", "ehsfp.dropout_mode=both", "--set", "supcon_temperature=0.5",
       "--set", "synthesis=shared_cov", "--set", "client_sync=true",
       "--oracle", "1", "--oracle-every", "1", "--rounds", "4"]
LOSS_COLS = ("round", "cloud_loss", "edge_loss", "client_loss", "no_valid_minibatch", "episodes")
ACC_COLS = ("accuracy", "macro_f1")


def run(out, extra, env, device, root=ROOT):
    cmd = [sys.executable, "main.py", "--task", "classification", "--method", "h-sfp",
           "--cfg", "configs/debug.yaml", "--seed", "0", "--out", out, *REF, *extra]
    e = {**os.environ, **env}
    e.pop("PYTHONPATH", None)
    if device == "cpu":
        e["CUDA_VISIBLE_DEVICES"] = ""
    r = subprocess.run(cmd, cwd=root, capture_output=True, text=True, env=e)
    if r.returncode != 0:
        sys.exit(f"run failed: {' '.join(cmd)}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")


def rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def env_arg(s):
    return dict(kv.split("=", 1) for kv in s.split(",")) if s else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--base", default="")
    ap.add_argument("--cand", default="")
    ap.add_argument("--base-env", default="")
    ap.add_argument("--cand-env", default="")
    ap.add_argument("--skip-acc", action="store_true")
    ap.add_argument("--base-root", default=ROOT, help="code tree (Sources dir) for the baseline run")
    a = ap.parse_args()
    b, c = os.path.join(a.out, "base"), os.path.join(a.out, "cand")
    for d in (b, c):
        if os.path.exists(d):
            sys.exit(f"{d} exists; use a fresh OUTDIR")
    run(os.path.abspath(b), shlex.split(a.base), env_arg(a.base_env), a.device, a.base_root)
    run(os.path.abspath(c), shlex.split(a.cand), env_arg(a.cand_env), a.device)
    bad = []
    mb, mc = rows(os.path.join(b, "metrics.csv")), rows(os.path.join(c, "metrics.csv"))
    if len(mb) != len(mc):
        bad.append(f"metrics rows {len(mb)} vs {len(mc)}")
    for rb, rc in zip(mb, mc):
        for k in LOSS_COLS:
            if rb[k] != rc[k]:
                bad.append(f"metrics round {rb['round']} {k}: {rb[k]} != {rc[k]}")
        for k in ACC_COLS:
            if a.skip_acc and (rb[k] == "" or rc[k] == ""):
                continue
            if rb[k] != rc[k]:
                bad.append(f"metrics round {rb['round']} {k}: {rb[k]} != {rc[k]}")
    ob, oc = rows(os.path.join(b, "oracle.csv")), rows(os.path.join(c, "oracle.csv"))
    if len(ob) != len(oc):
        bad.append(f"oracle rows {len(ob)} vs {len(oc)}")
    for i, (rb, rc) in enumerate(zip(ob, oc)):
        for k in rb:
            if rb[k] != rc[k]:
                bad.append(f"oracle row {i} {k}: {rb[k]} != {rc[k]}")
    if not a.skip_acc:
        tb = json.load(open(os.path.join(b, "summary.json")))["test_accuracy"]
        tc = json.load(open(os.path.join(c, "summary.json")))["test_accuracy"]
        if tb != tc:
            bad.append(f"test_accuracy {tb} != {tc}")
    print(f"rounds={len(mb)} oracle_rows={len(ob)}")
    if bad:
        print("NOT IDENTICAL:")
        print("\n".join(bad[:30]))
        sys.exit(1)
    print("IDENTICAL")


if __name__ == "__main__":
    main()
