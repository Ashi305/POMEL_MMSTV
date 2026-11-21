"""A small GraphSAGE-style GNN in plain PyTorch (no torch-geometric needed).

Graph:  unit nodes (chat or PR)  --  repo nodes, language nodes, prompt-intent nodes,
developer nodes (the GitHub author of the chat / PR), reviewer nodes (when reviewer lists exist),
and unit--unit edges between prompts with similar wording (kNN on TF-IDF/SVD space).
When survey features (hum_*) are present, developer nodes carry the developer's psychometric vector,
so motivation and leadership information propagates into the units by message passing (roadmap section 5.3).
The GNN learns relations between *how prompts are written* and *what happens in the GitHub context*.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from mmstv import config as C
from mmstv.models.common import TASKS, get_xy, groups_of, make_group_split, metrics


def build_graph(d: pd.DataFrame, feats: list[str], k_nn: int = 5, dev_nodes: bool = True):
    n = len(d)
    X = d[feats].astype(float)
    X = X.fillna(X.median()).fillna(0.0)
    X = ((X - X.mean()) / X.std().replace(0, 1)).clip(-5, 5).values.astype(np.float32)

    others, src, dst = {}, [], []

    def node(key):
        if key not in others:
            others[key] = len(others)
        return n + others[key]

    # the offset is applied lazily: others are numbered after units, so collect then connect
    for i, (repo, lang) in enumerate(zip(d.get("repo", pd.Series([None] * n)), d.get("repo_language", pd.Series([None] * n)))):
        if pd.notna(repo):
            j = node(("repo", repo)); src += [i, j]; dst += [j, i]
        if pd.notna(lang):
            j = node(("lang", lang)); src += [i, j]; dst += [j, i]
    if dev_nodes and "author" in d:
        for i, a in enumerate(d["author"].astype("string").str.lower()):
            if pd.notna(a):
                j = node(("dev", a)); src += [i, j]; dst += [j, i]
    if dev_nodes and "reviewers" in d:
        for i, revs in enumerate(d["reviewers"]):
            for r in (revs if isinstance(revs, (list, tuple, np.ndarray)) else []):
                j = node(("rev", str(r).lower())); src += [i, j]; dst += [j, i]
    for col in [c for c in d.columns if c.startswith("fp_int_")]:
        for i in np.where(d[col].values > 0)[0]:
            j = node(("intent", col)); src += [int(i), j]; dst += [j, int(i)]
    svd_cols = sorted([c for c in d.columns if c.startswith("fp_svd_")], key=lambda s: int(s.split("_")[-1]))
    if svd_cols and k_nn > 0 and n > k_nn + 1:
        Z = d[svd_cols].fillna(0).values
        nn_ = NearestNeighbors(n_neighbors=k_nn + 1, metric="cosine").fit(Z)
        _, idx = nn_.kneighbors(Z)
        for i in range(n):
            for j in idx[i][1:]:
                src += [i, int(j)]; dst += [int(j), i]
    n_other = len(others)
    # psychometric vectors on developer nodes (mean of the developer's hum_* values; 0 = not surveyed)
    hum = [f for f in feats if f.startswith("hum_")]
    OF = np.zeros((max(n_other, 1), len(hum) + 1), dtype=np.float32) if hum else None
    if hum and "author" in d:
        hv = d.assign(_a=d["author"].astype("string").str.lower()).groupby("_a")[hum].mean()
        hv = ((hv - hv.mean()) / hv.std().replace(0, 1)).fillna(0.0)
        for (kind, key), idx in others.items():
            if kind == "dev" and key in hv.index:
                OF[idx, :-1] = hv.loc[key].values
                OF[idx, -1] = 1.0
    total = n + n_other
    A = sp.coo_matrix((np.ones(len(src), dtype=np.float32), (dst, src)), shape=(total, total)).tocsr()
    A.data[:] = 1.0                                   # de-duplicate parallel edges
    deg = np.asarray(A.sum(1)).ravel()
    A = sp.diags(1.0 / np.maximum(deg, 1)) @ A         # mean aggregation
    A = A.tocoo()
    At = torch.sparse_coo_tensor(np.vstack([A.row, A.col]), A.data.astype(np.float32), A.shape).coalesce()
    n_dev = sum(1 for k in others if k[0] == "dev")
    n_rev = sum(1 for k in others if k[0] == "rev")
    of = torch.from_numpy(OF) if OF is not None else None
    return torch.from_numpy(X), At, n_other, of, dict(dev=n_dev, reviewer=n_rev)


class SAGE(nn.Module):
    def __init__(self, d_in, n_other, h=64, layers=2, dropout=0.3, d_other=0):
        super().__init__()
        self.n_other = n_other
        self.inp = nn.Linear(d_in, h)
        self.emb = nn.Parameter(torch.randn(max(n_other, 1), h) * 0.1)
        self.other_in = nn.Linear(d_other, h, bias=False) if d_other else None
        self.self_l = nn.ModuleList([nn.Linear(h, h) for _ in range(layers)])
        self.nei_l = nn.ModuleList([nn.Linear(h, h, bias=False) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(h, 1)

    def forward(self, x, A, of=None):
        n = x.shape[0]
        e = self.emb[: self.n_other]
        if self.other_in is not None and of is not None:
            e = e + self.other_in(of[: self.n_other])
        h = torch.cat([self.inp(x), e], 0)
        for ls, ln in zip(self.self_l, self.nei_l):
            h = torch.relu(ls(h) + ln(torch.sparse.mm(A, h)))
            h = self.drop(h)
        return self.head(h[:n]).squeeze(-1), h[:n]


def run_task(name: str, df: pd.DataFrame, epochs: int = 300, patience: int = 40, k_nn: int = 5, verbose=True,
             dev_nodes: bool = True, tag: str = ""):
    """tag = '' writes gnn_results.json; any other tag (e.g. '_nodev' for the ablation) writes gnn_results<tag>.json."""
    from mmstv.models import xgb_model

    task = TASKS[name]
    d, feats = get_xy(df, task)
    kind = task["kind"]
    if len(d) < 60 or not feats:
        print(f"  skip GNN {name}: {len(d)} rows") if verbose else None
        return None
    y = d[task["target"]].values.astype(np.float32)
    if (kind == "clf" and len(np.unique(y)) < 2) or (kind == "reg" and np.std(y) < 1e-9):
        return None
    torch.manual_seed(C.SEED)
    split = make_group_split(groups_of(d))
    tr, va, te = split
    X, A, n_other, of, counts = build_graph(d, feats, k_nn, dev_nodes)
    mu, sd = (y[tr].mean(), y[tr].std() + 1e-6) if kind == "reg" else (0.0, 1.0)
    yt = torch.from_numpy((y - mu) / sd)
    model = SAGE(X.shape[1], n_other, d_other=of.shape[1] if of is not None else 0)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-3)
    pw = torch.tensor(max((y[tr] == 0).sum(), 1) / max((y[tr] == 1).sum(), 1)) if kind == "clf" else None
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw) if kind == "clf" else nn.MSELoss()
    tri, vai, tei = map(torch.from_numpy, (tr, va, te))
    best, best_state, bad, hist = 1e9, None, 0, []
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        out, _ = model(X, A, of)
        loss = lossf(out[tri], yt[tri]); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            out, _ = model(X, A, of)
            vl = lossf(out[vai], yt[vai]).item()
        hist.append((float(loss.item()), vl))
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        out, emb = model(X, A, of)
    pred = torch.sigmoid(out).numpy() if kind == "clf" else out.numpy() * sd + mu
    gnn_m = metrics(kind, y[te], pred[te], base_pred=y[tr].mean())
    xgb_m = xgb_model.holdout(name, df, split)
    e2 = PCA(2, random_state=C.SEED).fit_transform(emb.numpy())
    split_lab = np.empty(len(d), dtype=object)
    split_lab[tr], split_lab[va], split_lab[te] = "train", "val", "test"
    odir = C.MODELS / name
    odir.mkdir(parents=True, exist_ok=True)
    if not tag:
        pd.DataFrame({"unit_id": d["unit_id"], "split": split_lab, "y": y, "pred": pred,
                      "emb_x": e2[:, 0], "emb_y": e2[:, 1],
                      "cluster": d["cluster"] if "cluster" in d else -1}).to_parquet(odir / "gnn_embeddings.parquet")
    res = dict(task=name, gnn_test=gnn_m, xgb_test=xgb_m, epochs_run=len(hist), n_units=len(d),
               n_other_nodes=int(n_other), n_features=len(feats), history=hist,
               dev_nodes=bool(dev_nodes), n_developer_nodes=counts["dev"], n_reviewer_nodes=counts["reviewer"],
               human_features_on_dev_nodes=int(of.shape[1] - 1) if of is not None else 0,
               split_sizes=dict(train=len(tr), val=len(va), test=len(te)))
    (odir / f"gnn_results{tag}.json").write_text(json.dumps(res, indent=2))
    if verbose:
        print(f"  GNN{tag} {name} (developer nodes={counts['dev']}): test={ {k: round(v, 3) for k, v in gnn_m.items() if isinstance(v, float)} }")
        print(f"  XGB {name}: test={ {k: round(v, 3) for k, v in xgb_m.items() if isinstance(v, float)} }")
    return res
