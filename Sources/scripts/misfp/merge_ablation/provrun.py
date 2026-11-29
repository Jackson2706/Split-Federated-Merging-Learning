#!/usr/bin/env python3
"""Run a command and write a provenance JSON in the journal_v1 format.

Reuses scripts/campaign/runmeta.py (the campaign's own provenance writer) so the fields are
identical: command, git_head, git_dirty_files, source_fingerprint, versions, gpus, start/end,
exit_code, status. One additive field, ``seed``, is stored because this study asks for it.

    provrun.py --prov results/.../provenance/E.json --eid E --seed 1 [--log F] -- cmd arg ...
"""
import argparse
import json
import os
import shlex
import subprocess
import sys

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
RUNMETA = os.path.join(SRC, "scripts", "campaign", "runmeta.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prov", required=True)
    ap.add_argument("--eid", required=True)
    ap.add_argument("--seed", type=int, default=-1)
    ap.add_argument("--log", default=None)
    ap.add_argument("--gpu", default=os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        sys.exit("no command given")
    os.makedirs(os.path.dirname(os.path.abspath(a.prov)), exist_ok=True)
    py = sys.executable
    subprocess.run([py, RUNMETA, "start", a.prov, "--eid", a.eid, "--cmd", " ".join(map(shlex.quote, cmd)),
                    "--gpu", a.gpu], check=True, cwd=SRC)
    prov = json.load(open(a.prov))
    prov["seed"] = a.seed
    json.dump(prov, open(a.prov, "w"), indent=2, sort_keys=True)
    if a.log:
        os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
        with open(a.log, "w") as fh:
            rc = subprocess.run(cmd, cwd=SRC, stdout=fh, stderr=subprocess.STDOUT).returncode
    else:
        rc = subprocess.run(cmd, cwd=SRC).returncode
    status = "PASS" if rc == 0 else f"FAIL_exit{rc}"
    subprocess.run([py, RUNMETA, "finish", a.prov, "--rc", str(rc), "--status", status], check=True, cwd=SRC)
    sys.exit(rc)


if __name__ == "__main__":
    main()
