"""P1a: offline frozen-feature baselines on the SAME frozen encoder, partitions and validation split as the
federated runs (CIFAR-100, 112 px, frozen ImageNet ResNet-18 through layer 4, 512-d).

usage: python -I p1a_offline.py <seed> <partition: iid|dir0.1>

Only validation accuracy is used for every choice (shrinkage / lambda / K). Test accuracy is never computed here.
Uplink bytes are the one-shot, full-participation (all 200 clients) cost of each method in fp32, so they are NOT the
per-round cost of the federated MiSFP runs.
"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

S = "/home/dung/Split-Federated-Merging-Learning/Sources"
sys.path[:0] = [S + "/classification/H-SFP", S, "/home/dung/misfp_work/pathA/ext/FedCOF"]
from data.get_data import get_dataset                 # the repo's own loader: same split / partitions
from models.cnn_cifar import ClientModel
from federate_classes import (FedNCMServer, Fed3RServer, FedCOFServer)   # official FedCOF code (read before use)

seed, part = int(sys.argv[1]), sys.argv[2]
W = "/home/dung/misfp_work/pathA"
dev = "cuda"
C, D = 100, 512
cfg = {"dataset": "cifar100", "dataset_root": S + "/data/cifar/", "iid": True, "num_users": 200, "val_from_train": 0.1,
       "seed": seed, "image_size": 112, "num_classes": C}
if part == "dir0.1":
    cfg.update({"partition": "dirichlet", "dirichlet_alpha": 0.1})
train, val, test, groups = get_dataset(cfg)
val_idx = np.array(val.indices)

# ---- frozen features, cached once per seed-independent image set (features do not depend on the partition)
cache = f"{W}/feats_112_l4.pt"
if not os.path.exists(cache):
    enc = ClientModel(split_depth=4, pretrained_stem=True, frozen=True).to(dev).eval()
    def extract(ds):
        out, ys = [], []
        dl = torch.utils.data.DataLoader(ds, batch_size=250, shuffle=False, num_workers=4)
        with torch.no_grad():
            for x, y in dl:
                out.append(enc(x.to(dev)).float().flatten(1).cpu()); ys.append(y)
        return torch.cat(out), torch.cat(ys)
    t0 = time.time(); Ftr, Ytr = extract(train); Fte, Yte = extract(test)
    torch.save({"Ftr": Ftr, "Ytr": Ytr, "Fte": Fte, "Yte": Yte}, cache); print("features cached", time.time() - t0, flush=True)
c = torch.load(cache)
Ftr, Ytr = c["Ftr"], c["Ytr"]                                  # NB: test features are cached but never read here
Fva, Yva = Ftr[val_idx], Ytr[val_idx]

clients = {int(k): np.array(v, dtype=np.int64) for k, v in groups.items() if len(v) > 0}
fp32 = 4
res = {}

def acc_of(logits, y): return round(float((logits.argmax(1) == y).float().mean() * 100), 2)

def standardize(a, b):
    mu, sd = a.mean(0), a.std(0) + 1e-6
    return (a - mu) / sd, (b - mu) / sd

# 1. centralized logistic regression (frozen-feature ceiling); weight decay picked on validation
all_idx = np.concatenate(list(clients.values()))
Xa, Ya = Ftr[all_idx], Ytr[all_idx]
Xs, Vs = standardize(Xa, Fva)
best = None
for wd in (1e-5, 1e-4, 1e-3, 1e-2):
    lin = torch.nn.Linear(D, C).to(dev); opt = torch.optim.LBFGS(lin.parameters(), lr=1, max_iter=200, line_search_fn="strong_wolfe")
    Xd, Yd = Xs.to(dev), Ya.to(dev)
    def closure():
        opt.zero_grad(); l = F.cross_entropy(lin(Xd), Yd) + wd * lin.weight.pow(2).sum(); l.backward(); return l
    opt.step(closure)
    a = acc_of(lin(Vs.to(dev)).cpu(), Yva)
    if best is None or a > best[0]: best = (a, wd)
res["centralized_logreg"] = {"val_acc": best[0], "wd": best[1], "uplink_MB": None, "note": "pooled raw features (ceiling, not federated)"}

# per-client sufficient statistics (computed once)
stats = {}
n_c = torch.zeros(C, dtype=torch.double); sum_c = torch.zeros(C, D, dtype=torch.double); sq_c = torch.zeros(C, D, D, dtype=torch.double)
for cid, idx in clients.items():
    X, Y = Ftr[idx].double(), Ytr[idx]
    d = {"n": {}, "mean": {}, "var": {}, "G": X.T @ X}
    for k in Y.unique().tolist():
        Xk = X[Y == k]
        d["n"][k] = Xk.shape[0]; d["mean"][k] = Xk.mean(0); d["var"][k] = Xk.var(0, unbiased=False)
        n_c[k] += Xk.shape[0]; sum_c[k] += Xk.sum(0); sq_c[k] += Xk.T @ Xk      # accumulated, not stored per client
    stats[cid] = d
Cc = sum(len(d["n"]) for d in stats.values())                  # total (client, class) pairs
tri = D * (D + 1) // 2

# 2-4. FedNCM / Fed3R / FedCOF through the OFFICIAL server classes
def as_cd(cid, d, fed3r=False):
    if fed3r:
        return {"G": d["G"].float(), "B": {k: d["mean"][k].float() * d["n"][k] for k in d["n"]}}
    return {"class_means": {k: d["mean"][k].float() for k in d["n"]}, "sample_per_mean": d["n"]}
cd = {cid: as_cd(cid, d) for cid, d in stats.items()}
srv = FedNCMServer(cd, C, D); srv.aggregate()
res["fedncm"] = {"val_acc": acc_of(Fva @ F.normalize(srv.class_means).T, Yva), "uplink_MB": Cc * (D + 1) * fp32 / 2**20}
best = None
cd3 = {cid: as_cd(cid, d, True) for cid, d in stats.items()}
for lam in (1e-2, 1e-1, 1, 10, 100, 1000):
    s3 = Fed3RServer(cd3, C, D, lam); s3.aggregate()
    a = acc_of(Fva @ s3.get_classifier_weights().T, Yva)
    if best is None or a > best[0]: best = (a, lam)
res["fed3r"] = {"val_acc": best[0], "lambda": best[1], "uplink_MB": (len(stats) * tri + Cc * D) * fp32 / 2**20}
best = None
for gam in (1e-3, 1e-2, 1e-1, 1, 10):
    sc = FedCOFServer(cd, C, D, gam); sc.aggregate()
    a = acc_of(Fva @ sc.get_classifier_weights().T, Yva)
    if best is None or a > best[0]: best = (a, gam)
res["fedcof"] = {"val_acc": best[0], "gamma_shrink": best[1], "uplink_MB": Cc * (D + 1) * fp32 / 2**20, "note": "official FedCOF server classes"}

# 5. FedPFT: per-client per-class diagonal GMM (K components), linear head on synthetic features
def kmeans(X, K, it=15):
    c = X[torch.randperm(len(X))[:K]].clone()
    for _ in range(it):
        a = torch.cdist(X, c).argmin(1)
        for k in range(K):
            if (a == k).any(): c[k] = X[a == k].mean(0)
    return a
torch.manual_seed(seed)
for K in (1, 4, 10):
    xs, ys, comps = [], [], 0
    for cid, idx in clients.items():
        X, Y = Ftr[idx], Ytr[idx]
        for k in Y.unique().tolist():
            Xk = X[Y == k]
            Kk = min(K, len(Xk)); a = kmeans(Xk, Kk) if Kk > 1 else torch.zeros(len(Xk), dtype=torch.long)
            for j in range(Kk):
                Xj = Xk[a == j]
                if len(Xj) == 0: continue
                comps += 1; n = max(int(round(20 * len(Xj))), 5)       # 20 synthetic samples per real sample
                std = Xj.var(0, unbiased=False).clamp_min(1e-6).sqrt()
                xs.append(Xj.mean(0) + std * torch.randn(n, D)); ys.append(torch.full((n,), k))
    Xs_, Ys_ = torch.cat(xs), torch.cat(ys)
    mu, sd = Xs_.mean(0), Xs_.std(0) + 1e-6
    Xd, Yd, Vd = ((Xs_ - mu) / sd).to(dev), Ys_.to(dev), ((Fva - mu) / sd).to(dev)
    lin = torch.nn.Linear(D, C).to(dev); opt = torch.optim.Adam(lin.parameters(), 1e-2, weight_decay=1e-4)
    for _ in range(300):
        opt.zero_grad(); F.cross_entropy(lin(Xd), Yd).backward(); opt.step()
    res[f"fedpft_K{K}"] = {"val_acc": acc_of(lin(Vd).cpu(), Yva), "uplink_MB": comps * (2 * D + 1) * fp32 / 2**20, "components": comps}

# 6. GH-OFL-style closed-form Gaussian heads (naive Bayes diag, LDA, QDA with shrinkage), shrinkage on validation
mu_c = sum_c / n_c[:, None].clamp_min(1)
cov_c = sq_c / n_c[:, None, None].clamp_min(1) - mu_c[:, :, None] * mu_c[:, None, :]
pooled = (cov_c * n_c[:, None, None]).sum(0) / n_c.sum()
prior = torch.log(n_c / n_c.sum())
V = Fva.double()
def gauss_scores(cov_stack):
    sc = []
    for k in range(C):
        L = torch.linalg.cholesky(cov_stack[k]); diff = (V - mu_c[k]).T
        sol = torch.cholesky_solve(diff, L)
        sc.append(-0.5 * (diff * sol).sum(0) - torch.log(torch.diagonal(L)).sum() + prior[k])
    return torch.stack(sc, 1)
def best_over(shrinks, builder):
    best = None
    for s in shrinks:
        a = acc_of(gauss_scores(builder(s)).float(), Yva)
        if best is None or a > best[0]: best = (a, s)
    return best
eye = torch.eye(D, dtype=torch.double)
dg = torch.diagonal(cov_c, dim1=1, dim2=2)
nb = best_over((1e-3, 1e-2, 1e-1), lambda s: torch.diag_embed(dg + s * dg.mean()))
res["gh_naive_bayes_diag"] = {"val_acc": nb[0], "shrink": nb[1], "uplink_MB": Cc * (2 * D + 1) * fp32 / 2**20}
lda = best_over((1e-3, 1e-2, 1e-1, 1), lambda s: (pooled + s * pooled.diagonal().mean() * eye).expand(C, D, D))
res["gh_lda"] = {"val_acc": lda[0], "shrink": lda[1], "uplink_MB": (len(stats) * tri + Cc * (D + 1)) * fp32 / 2**20}
qda = best_over((1e-2, 1e-1, 0.3, 1), lambda s: (1 - min(s, 1) * 0.5) * cov_c + (min(s, 1) * 0.5) * pooled + 1e-2 * pooled.diagonal().mean() * eye)
res["gh_qda_shrunk"] = {"val_acc": qda[0], "shrink": qda[1], "uplink_MB": (Cc * tri + Cc * (D + 1)) * fp32 / 2**20}

out = {"seed": seed, "partition": part, "n_clients": len(clients), "n_val": len(val_idx), "results": res}
json.dump(out, open(f"{W}/p1a_{part}_s{seed}.json", "w"), indent=1)
for k, v in res.items():
    print("%-22s val %5.2f  uplink %s" % (k, v["val_acc"], "-" if v["uplink_MB"] is None else "%.1f MB" % v["uplink_MB"]))
