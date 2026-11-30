#!/usr/bin/env python3
"""Merge events of a MiSFP run, per site and round, from misfp_rounds.jsonl (CompressionReport summaries).

Sites: client (client->edge packets, incl. byte-budget merges), edge_in (edge-input pooling),
edge_out (edge->cloud packets), cloud (cloud pooling).

    merge_events.py RUN_DIR [--csv out.csv]

merges_per_class = merges / classes summed over the site's packets of that round (the smoke
criterion: ~1 merge per class per round at the intended site).
"""
import argparse
import glob
import json
import os

import pandas as pd


def find_rounds(run_dir):
    f = glob.glob(os.path.join(run_dir, "**", "misfp_rounds.jsonl"), recursive=True)
    if len(f) != 1:
        raise FileNotFoundError("expected one misfp_rounds.jsonl under %s, found %d" % (run_dir, len(f)))
    return f[0]


def site_rows(run_dir):
    rows = []
    for line in open(find_rounds(run_dir)):
        r = json.loads(line)
        rnd = r["round"]
        pk = {"client": list(r.get("client_compress") or []),
              "edge_in": [e["input"] for e in r.get("edge") or [] if e.get("input")],
              "edge_out": [e["output"] for e in r.get("edge") or [] if e.get("output")],
              "cloud": [r["cloud"]] if r.get("cloud") else []}
        for site, reps in pk.items():
            rows.append({"round": rnd, "site": site, "n_packets": len(reps),
                         "merges": sum(x["merges"] for x in reps),
                         "merge_cost_sum": sum(x["merge_cost_total"] for x in reps),
                         "components_before": sum(x["components_before"] for x in reps),
                         "components_after": sum(x["components_after"] for x in reps),
                         "classes": sum(x["classes"] for x in reps),
                         "infeasible": sum(x["status"] != "ok" for x in reps)})
    df = pd.DataFrame(rows)
    df["merges_per_class"] = df.merges / df.classes.where(df.classes > 0)
    df["comps_per_class_before"] = df.components_before / df.classes.where(df.classes > 0)
    df["comps_per_class_after"] = df.components_after / df.classes.where(df.classes > 0)
    return df


def run_summary(run_dir):
    """One dict of per-site totals/means over rounds."""
    df = site_rows(run_dir)
    out = {"rounds": int(df["round"].nunique())}
    for site, g in df.groupby("site"):
        out[site] = {"merges_total": int(g.merges.sum()), "merges_per_round": float(g.merges.mean()),
                     "merge_cost_total": float(g.merge_cost_sum.sum()), "merges_per_class_mean": float(g.merges_per_class.mean()),
                     "comps_per_class_before": float(g.comps_per_class_before.mean()),
                     "comps_per_class_after": float(g.comps_per_class_after.mean()),
                     "infeasible_packets": int(g.infeasible.sum())}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    df = site_rows(a.run_dir)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    if a.csv:
        df.to_csv(a.csv, index=False)
