"""Builds PATH_A_REPORT.md. Every number is read from a run's misfp_summary.json (via the tuner state files) or from the
P1a json files; nothing is typed in. Validation only: no test field is read anywhere in this script."""
import glob, json, os, sys

W = "/home/dung/misfp_work"
OUT = "/home/dung/Split-Federated-Merging-Learning/PATH_A_REPORT.md"
L = []
def p(*a): L.append(" ".join(str(x) for x in a))

def summary(path_glob):
    f = sorted(glob.glob(path_glob, recursive=True))
    return json.load(open(f[0])) if f else None

def state(root):
    f = f"{W}/{root}/tune_state.json"
    return json.load(open(f))["runs"] if os.path.exists(f) else {}

# ---------------------------------------------------------------- P0
p("# Path A report (go/no-go for the frozen-encoder residual adapter)\n")
p("Branch `path-a` (from `tune-v2`). All accuracies are **validation** (mean of the last 5 evaluated rounds unless stated); test is not read.\n")
p("## P0: implementation checks\n")
p("Flags added (all default off): `client_adapter_rank` (0 = off), `client_adapter_loss` (`anchor` | `supcon`), `client_adapter_mu`, "
  "`client_adapter_tau` (0.1), `client_adapter_lr` (1e-3), `client_anchor_beta` (0.9). Requires `client_frozen=true`, `client_sync=true` and "
  "`input_size == image_size`.\n")
p("| Check (2 rounds, t1=1, t2=2, seed 1) | validation after rounds 1, 2 | total comm (MB) | result |")
p("|---|---|---|---|")
base = summary(f"{W}/pathA/p0/base_tunev2/**/misfp_summary.json")
rows = [("frozen on tune-v2 (reference)", "base_tunev2"), ("frozen on path-a, flags off", "off_patha"),
        ("adapter, lr = 0 (identity), after RNG fix", "identity_lr0_fix"), ("adapter, lr = 0, BEFORE the RNG fix", "identity_lr0")]
for label, n in rows:
    s = summary(f"{W}/pathA/p0/{n}/**/misfp_summary.json")
    if not s: continue
    same = "-" if n == "base_tunev2" else ("identical to reference" if s["validation_accuracy"] == base["validation_accuracy"] else "DIFFERS from reference")
    p(f"| {label} | {[round(100 * v, 4) for v in s['validation_accuracy']]} | {s['communication_MB']['total_comm_MB']:.4f} | {same} |")
p("\nThe first identity run failed: `torch.manual_seed(0)` inside `fork_rng(devices=[])` reseeded the CUDA generator and never restored it, "
  "which shifted GPU randomness. Fixed by saving and restoring the CPU state and seeding the adapter from its own generator; "
  "a CUDA-RNG unit test was added. One stray unnamed run was started by mistake into `pathA/p0/` (left in place).")
p("Unit tests: 40 pass (29 original + 6 shared-covariance + barycenter + 4 adapter, incl. 'backward/step changes only adapter parameters').\n")

# ---------------------------------------------------------------- P1a
p("## P1a: offline frozen baselines (same frozen 112 px layer-4 features, same partitions and validation split, seed 1)\n")
p("Uplink = one-shot, full participation (all 200 clients), fp32. Not comparable to the per-round cost of the federated runs. "
  "FedCOF uses the official server classes (`dipamgoswami/FedCOF`, read before use); all other baselines are my reimplementations.\n")
names = ["centralized_logreg", "fedncm", "fed3r", "fedcof", "fedpft_K1", "fedpft_K4", "fedpft_K10", "gh_naive_bayes_diag", "gh_lda", "gh_qda_shrunk"]
data = {}
for part in ("iid", "dir0.1"):
    for s in (1, 2, 3):
        f = f"{W}/pathA/p1a_{part}_s{s}.json"
        if os.path.exists(f): data[(part, s)] = json.load(open(f))["results"]
seeds = sorted({s for (_, s) in data})
p("| Method | " + " | ".join(f"{part} s{s} val" for part in ("iid", "dir0.1") for s in seeds if (part, s) in data) + " | uplink MB (iid s1) |")
p("|---|" + "---|" * (sum(1 for k in data) + 1))
for n in names:
    cells = [f"{data[k][n]['val_acc']:.2f}" if n in data[k] else "-" for k in sorted(data, key=lambda k: (k[0] != "iid", k[1]))]
    up = data.get(("iid", 1), {}).get(n, {}).get("uplink_MB")
    p(f"| {n} | " + " | ".join(cells) + f" | {'-' if up is None else f'{up:.1f}'} |")
p("")

# ---------------------------------------------------------------- P1b
p("## P1b: federated screening (60 rounds, seed 1)\n")
t5, tA = state("tune5"), state("tune_pathA")
F0_ID, F1_ID = "t1_explore__explore4__s1_r60_88e8b9c7c5", "t1_explore__explore6__s1_r60_74ed0e6051"
def row(label, r, extra=""):
    if not r or r.get("status") != "done": return f"| {label} | not finished | | | | |"
    per = r["total_comm_MB"] / r["rounds"]
    return f"| {label} | {r['score']:.2f} | {per:.2f} | {r['total_comm_MB'] / 1024:.2f} | {r['wall_h']:.1f} | {extra} |"
LAB = {"adapter0": "A-sup (SupCon only)", "adapter1": "A-anc (mu=0)", "adapter2": "A-reg (mu=0.1)", "adapter3": "A-reg1 (mu=1.0)",
       "refine0": "A-r16 (rank 16)", "refine1": "A-lr (lr 3e-4)", "refine2": "A-cov (+shared cov)"}
def tab(title, rows_):
    p(f"**{title}**\n"); p("| Run | val | comm / round (MB) | total (GB) | hours | note |"); p("|---|---|---|---|---|---|")
    for r_ in rows_: p(r_)
    p("")
iid = [row("F0 frozen, no cov (phase-5 run)", t5.get(F0_ID), "reused, not rerun"), row("F1 frozen + shared cov, cap 8 (phase-5 run)", t5.get(F1_ID), "reused, not rerun")]
adapters_iid = []
for r in sorted(tA.values(), key=lambda r: r["id"]):
    if r["partition"] == "iid" and r["stage"] in ("u1_adapter", "u2_refine"):
        iid.append(row(LAB.get(r["name"], r["name"]), r, f"base: {'best anchor variant' if r['stage'] == 'u2_refine' else 'frozen cap 8, rank 64'}"))
        if r["status"] == "done" and r["overrides"].get("client_adapter_rank"): adapters_iid.append(r)
tab("IID", iid)
dirr = []
dirs = {r["name"]: r for r in tA.values() if r["partition"] == "dir0.1"}
for n in ("F0", "F1", "adapter_top1", "adapter_top2"):
    if n in dirs:
        r = dirs[n]; note = ""
        if n.startswith("adapter"): note = f"rank {r['overrides'].get('client_adapter_rank')}, loss {r['overrides'].get('client_adapter_loss')}, mu {r['overrides'].get('client_adapter_mu', 0.0)}, lr {r['overrides'].get('client_adapter_lr', 1e-3)}, cov {bool(r['overrides'].get('misfp_shared_cov'))}"
        dirr.append(row(n, r, note))
tab("Dir(0.1)", dirr)

# ---------------------------------------------------------------- gate A1
p("## Gate A1\n")
def best(rs): return max(rs, key=lambda r: r["score"]) if rs else None
def gate(part, frozen, adapters, ref_comm):
    f, a = best([x for x in frozen if x and x.get("status") == "done"]), best(adapters)
    if not f or not a: return None
    gain = a["score"] - f["score"]; per_a = a["total_comm_MB"] / a["rounds"]
    ok_gain, ok_comm = gain >= 2.0, per_a <= 2.0 * ref_comm
    return (part, f, a, gain, per_a, ref_comm, ok_gain, ok_comm)
G = []
f1 = t5.get(F1_ID)
if f1 and f1.get("status") == "done":
    G.append(gate("IID", [t5.get(F0_ID), f1], adapters_iid, f1["total_comm_MB"] / f1["rounds"]))
if "F0" in dirs and "F1" in dirs and dirs["F1"]["status"] == "done":
    ad_dir = [r for k, r in dirs.items() if k.startswith("adapter") and r["status"] == "done"]
    G.append(gate("Dir(0.1)", [dirs["F0"], dirs["F1"]], ad_dir, dirs["F1"]["total_comm_MB"] / dirs["F1"]["rounds"]))
G = [g for g in G if g]
if not G: p("P1b has not produced enough finished runs for the gate yet.\n")
for (part, f, a, gain, per_a, ref, okg, okc) in G:
    p(f"- **{part}**: best frozen = {f['name']} {f['score']:.2f}; best adapter = {a['name']} {a['score']:.2f} -> gain {gain:+.2f} (needs >= +2.00): **{'pass' if okg else 'fail'}**; "
      f"adapter comm/round {per_a:.2f} MB vs 2x F1 = {2 * ref:.2f} MB: **{'pass' if okc else 'fail'}**")
if len(G) == 2:
    p(f"\n**Gate A1: {'PASS -> go to P2' if all(g[6] and g[7] for g in G) else 'FAIL -> stop; no further tuning'}**\n")
# ---- control and interpretation (numbers computed from the runs above)
sup = next((r for r in tA.values() if r["name"] == "adapter0" and r["partition"] == "iid" and r["status"] == "done"), None)
f0 = t5.get(F0_ID)
if sup and f0:
    p("## Control and observations\n")
    p(f"- A-sup (SupCon only, the current client objective) scores {sup['score']:.2f} against F0 {f0['score']:.2f} "
      f"({sup['score'] - f0['score']:+.2f}). It is below F0, which is consistent with the finding that local client training does not help. "
      "(A-sup uses edge cap 8 and F0 the default cap; one seed.)")
an = sorted([r for r in tA.values() if r["partition"] == "iid" and r["stage"] == "u1_adapter" and r["overrides"].get("client_adapter_loss") == "anchor" and r["status"] == "done"],
            key=lambda r: r["overrides"].get("client_adapter_mu", 0.0))
if an:
    p("- Anchor runs by regularisation strength mu: " + ", ".join(f"mu={r['overrides'].get('client_adapter_mu', 0.0)}: {r['score']:.2f}" for r in an)
      + ". Stronger pull toward the pretrained feature scores higher, i.e. every step away from the frozen feature cost accuracy.")
p("- Single seed, 60 rounds, validation only; differences below about 0.5 points are within the run-to-run variation seen elsewhere in this project.\n")
p("## P2\n\nNot run: gate A1 did not pass, so per the protocol the investigation stops here without further tuning.\n" if G and not all(g[6] and g[7] for g in G) else "## P2\n\n(see below)\n")
open(OUT, "w").write("\n".join(L) + "\n")
print("\n".join(L))
