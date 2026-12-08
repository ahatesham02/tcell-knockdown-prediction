"""Fine-tune scGPT to predict knockdown effects of genes never screened in T cells.

The frozen-feature models (script 09) put a ridge on scGPT gene embeddings. Here the transformer itself is
trained on the screen. For each state, scGPT reads that state's baseline T cell profile: the readout genes
(1,992 of 2,000 in the vocabulary) with their binned baseline expression as context tokens, plus one token
for the knocked-down gene. Context tokens attend only to the context, so they are the same for every
knockdown, and each knockdown token attends to the context and itself, so many knockdowns share one forward
pass. The knockdown token carries a learned perturbation vector, added at the input of the first trained
layer. Training minimizes the skill score itself (each knockdown's squared error divided by its error under
the mean prediction, own gene excluded), so weak and strong knockdowns count equally, as in evaluation.
The effect on readout gene j is predicted with a bilinear head,
    yhat_ij = (A z_i) . (U h_j + e_cj) + b_cj
where z_i is the output of the knockdown token, h_j that of readout gene j, and e_cj, b_cj are per-state
gene terms. The bottom layers and the gene embedding table stay frozen (a held-out gene's embedding is then
treated exactly like a training gene's), so their outputs are computed once.

Variants: --train-layers K fine-tunes the top K of 12 layers (0 = heads only, the frozen baseline).
Same five gene folds as all other models; one model is trained per fold on all three states, with 10% of the
training genes held out for early stopping. Knockdowns whose gene is not in the vocabulary get the mean.
For reference, the ridge on frozen contextual scGPT embeddings is scored on the same folds.

usage: 37_finetune_scgpt.py [--train-layers 6] [--folds 0 1 2 3 4]
Writes: results/metrics/ft_scgpt_L{K}_per_knockdown.csv.gz, features-free OOF predictions in
        $DATA/features/ft_scgpt_L{K}_oof.npz
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from tcellpert.config import CONDITIONS, FEATURES, METRICS, N_FOLDS, PROC, SCGPT_DIR, TOP_K
from tcellpert.features.scgpt import bin_values, load_scgpt
from tcellpert.io import load_condition, load_folds
from tcellpert.metrics import evaluate
from tcellpert.models import FeatureSource

ap = argparse.ArgumentParser()
ap.add_argument("--train-layers", type=int, default=6)
ap.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--patience", type=int, default=6)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=5e-5, help="transformer layers")
ap.add_argument("--lr-head", type=float, default=1e-3)
ap.add_argument("--rank", type=int, default=128)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--wd", type=float, default=0.01)
ap.add_argument("--tag", default="")
ap.add_argument("--dropout", type=float, default=0.1)
ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else
                ("cuda" if torch.cuda.is_available() else "cpu"))
args = ap.parse_args()
dev = torch.device(args.device)
torch.manual_seed(args.seed)
np.random.seed(args.seed)
K = args.train_layers


def layer_fwd(layer, x, attn_mask):
    """scgpt _Layer forward with a full boolean attention mask (True = may attend)."""
    b, n, d = x.shape
    q, k, v = layer.Wqkv(x).view(b, n, 3, layer.nhead, d // layer.nhead).unbind(2)
    a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=attn_mask)
    x = layer.norm1(x + layer.out_proj(a.transpose(1, 2).reshape(b, n, d)))
    return layer.norm2(x + layer.linear2(F.relu(layer.linear1(x))))


def make_mask(L, B):
    """Boolean attention mask for L context tokens followed by B knockdown tokens.

    Every token sees the context; each knockdown token also sees itself.
    """
    m = torch.zeros(L + B, L + B, dtype=torch.bool)
    m[:, :L] = True                                   # everyone sees the context
    m[torch.arange(L, L + B), torch.arange(L, L + B)] = True   # knockdown tokens see themselves
    return m.to(dev)


# ---------------------------------------------------------------- data
genes = pd.read_csv(PROC / "genes.csv")
readout = pd.read_csv(PROC / "readout_genes.csv")
base = pd.read_csv(PROC / "baseline_expression.csv", index_col="gene_id").reindex(genes.gene_id)
model, vocab = load_scgpt(SCGPT_DIR, dev)
for p in model.parameters():
    p.requires_grad_(False)
tok = genes.gene_name.map(vocab)
ro_in = readout.gene_name.isin(vocab).to_numpy()
ro_tok = readout.gene_name[ro_in].map(vocab).astype(int).to_numpy()
fold_of = load_folds()
D = {c: load_condition(c) for c in CONDITIONS}
NF = len(model.layers) - K

# Run the frozen layers once per state and cache context and knockdown token states
state = {}
with torch.no_grad():
    for c in CONDITIONS:
        expr = base[c].to_numpy()
        use = tok.notna().to_numpy() & (expr > 0)
        bins = np.zeros(len(genes), np.float32)
        bins[use] = bin_values(expr[use])
        p = D[c].perts
        kd_tok = p.target_contrast_gene_name.map(vocab)
        has = kd_tok.notna().to_numpy()
        kd_col = p.target_col.to_numpy()
        ids_ctx = torch.tensor(ro_tok, device=dev)
        v_ctx = torch.tensor(bins[readout.col.to_numpy()[ro_in]], device=dev)
        ids_kd = torch.tensor(kd_tok.fillna(0).astype(int).to_numpy(), device=dev)
        v_kd = torch.tensor(bins[kd_col], device=dev)

        def embed(ids, v):
            """scGPT input embedding: gene token embedding plus the encoded expression bin value."""
            return model.gene_tokens(ids) + model.v_norm(model.v2(F.relu(model.v1(v.clamp(max=512)[..., None]))))

        L = len(ro_tok)
        H_kd = torch.zeros(len(p), 512, device=dev)
        for s in range(0, len(p), 256):
            sl = slice(s, min(s + 256, len(p)))
            x = torch.cat([embed(ids_ctx, v_ctx), embed(ids_kd[sl], v_kd[sl])])[None]
            m = make_mask(L, x.shape[1] - L)
            for layer in model.layers[:NF]:
                x = layer_fwd(layer, x, m)
            H_ctx, H_kd[sl] = x[0, :L], x[0, L:]
        folds = p.target_contrast.map(fold_of).to_numpy()
        state[c] = dict(H_ctx=H_ctx.clone(), H_kd=H_kd, has=has, Y=D[c].Y.astype(np.float32), folds=folds,
                        tpos=D[c].target_readout_pos(), perts=p)
        print(f"{c}: {len(p)} knockdowns, {has.sum()} in vocabulary; frozen layers {NF}, context {L}", flush=True)


# ---------------------------------------------------------------- model
class FT(nn.Module):
    """Trainable top scGPT layers with a low-rank, state-specific readout head.

    The last K layers are copied and trained on cached frozen-layer states. A knockdown token's
    output is decoded to readout-gene effects through a rank-limited map whose gene weights
    are adjusted by the contextual readout-gene states.
    """
    def __init__(self):
        """Copy the top scGPT layers and set up the perturbation vector and decoder (output starts at zero)."""
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(l) for l in model.layers[NF:]])
        for p_ in self.layers.parameters():
            p_.requires_grad_(True)
        self.pert = nn.Parameter(0.02 * torch.randn(512))
        self.A, self.U = nn.Linear(512, args.rank), nn.Linear(512, args.rank, bias=False)
        nn.init.zeros_(self.A.weight)          # start exactly at the training mean
        nn.init.zeros_(self.A.bias)
        self.drop = nn.Dropout(args.dropout)
        G = len(readout)
        self.e = nn.ParameterDict({c: nn.Parameter(torch.zeros(G, args.rank)) for c in CONDITIONS})
        self.b = nn.ParameterDict({c: nn.Parameter(torch.zeros(G)) for c in CONDITIONS})
        self.ro_in = torch.tensor(ro_in, device=dev)

    def forward(self, c, idx):
        """Predict readout effects (deviation from the training mean) for knockdown rows idx in state c."""
        st = state[c]
        L = st["H_ctx"].shape[0]
        x = torch.cat([st["H_ctx"], st["H_kd"][idx] + self.pert])[None]
        m = make_mask(L, len(idx))
        for layer in self.layers:
            x = layer_fwd(layer, x, m)
        h, z = x[0, :L], x[0, L:]
        W = self.e[c].clone()
        W[self.ro_in] = W[self.ro_in] + self.U(h)
        return self.A(self.drop(z)) @ W.T + self.b[c]


def ridge(Xtr, R, Xte):
    """Standardize and clip features, fit RidgeCV on training rows, and predict test rows."""
    sc = StandardScaler().fit(Xtr)
    return RidgeCV(alphas=np.logspace(0, 6, 13)).fit(np.clip(sc.transform(Xtr), -5, 5), R).predict(
        np.clip(sc.transform(Xte), -5, 5))


# Train and evaluate one model per gene fold
rec, oof = [], {c: np.zeros_like(state[c]["Y"]) for c in CONDITIONS}
for k in args.folds:
    t0 = time.time()
    torch.manual_seed(args.seed + k)
    rng = np.random.RandomState(args.seed + k)
    split = {}
    # Per state: train, validation and test genes, and skill weights
    for c in CONDITIONS:
        st = state[c]
        tr = np.where(st["folds"] != k)[0]
        te = np.where(st["folds"] == k)[0]
        trh = tr[st["has"][tr]]
        val = rng.rand(len(trh)) < 0.1
        mu = st["Y"][tr].mean(0)
        Rn = st["Y"] - mu
        M = np.ones_like(Rn)                      # the knocked-down gene's own readout is not scored
        tp = st["tpos"]
        M[np.where(tp >= 0)[0], tp[tp >= 0]] = 0
        base = (Rn ** 2 * M).sum(1) / M.sum(1)    # each knockdown's error under the mean prediction
        wt = 1 / np.maximum(base, np.quantile(base[tr], 0.05))
        split[c] = dict(tr=trh[~val], va=trh[val], te=te, mu=mu, R=torch.tensor(Rn, device=dev),
                        W=torch.tensor(M * wt[:, None] / M.sum(1, keepdims=True), device=dev))
    # Model and optimizer (separate learning rates for head and transformer layers)
    net = FT().to(dev)
    heads = [p_ for n, p_ in net.named_parameters() if not n.startswith("layers.")]
    groups = [{"params": heads, "lr": args.lr_head}]
    if K:
        groups.append({"params": net.layers.parameters(), "lr": args.lr})
    opt = torch.optim.AdamW(groups, weight_decay=args.wd)

    def val_loss():
        """Skill-weighted squared error of the current network on the validation genes of all states."""
        net.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for c in CONDITIONS:
                va = split[c]["va"]
                for s in range(0, len(va), 256):
                    idx = va[s:s + 256]
                    tot += (split[c]["W"][idx] * (net(c, torch.tensor(idx, device=dev)) - split[c]["R"][idx]) ** 2).sum().item()
                    n += len(idx)
        return tot / n

    # Train with early stopping on the validation loss
    best, best_state, bad = val_loss(), copy.deepcopy(net.state_dict()), 0
    v0, best_ep = best, 0
    for ep in range(args.epochs):
        net.train()
        batches = [(c, b_) for c in CONDITIONS
                   for b_ in np.array_split(rng.permutation(split[c]["tr"]), max(1, len(split[c]["tr"]) // args.batch))]
        rng.shuffle(batches)
        for c, idx in batches:
            # the skill score per knockdown: squared error relative to that knockdown's mean-baseline error
            loss = (split[c]["W"][idx] * (net(c, torch.tensor(idx, device=dev)) - split[c]["R"][idx]) ** 2).sum() / len(idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = val_loss()
        if v < best - 1e-6:
            best, best_state, bad, best_ep = v, copy.deepcopy(net.state_dict()), 0, ep + 1
        else:
            bad += 1
            if bad >= args.patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    # one shrinkage factor per state, fitted on the validation genes (as for the other neural models)
    shrink = {}
    with torch.no_grad():
        for c in CONDITIONS:
            va = split[c]["va"]
            P = net(c, torch.tensor(va, device=dev)).cpu().numpy()
            Rv, Wv = split[c]["R"][va].cpu().numpy(), split[c]["W"][va].cpu().numpy()
            shrink[c] = float(np.clip((Wv * P * Rv).sum() / max((Wv * P * P).sum(), 1e-12), 0, 1))
    msg = [f"shrink " + ",".join(f"{shrink[c]:.2f}" for c in CONDITIONS)]
    # Predict test genes and score them
    for c in CONDITIONS:
        st, sp = state[c], split[c]
        te = sp["te"]
        pr = np.zeros((len(te), st["Y"].shape[1]), np.float32)
        h = st["has"][te]
        with torch.no_grad():
            for s in range(0, h.sum(), 256):
                idx = te[h][s:s + 256]
                pr[np.where(h)[0][s:s + 256]] = net(c, torch.tensor(idx, device=dev)).cpu().numpy()
        pr *= shrink[c]
        oof[c][te] = pr
        preds = {f"ft_scgpt_L{K}": pr}
        if K == 6:   # reference: ridge on frozen contextual embeddings, same fold
            tr_all = np.where(st["folds"] != k)[0]
            X, hx = FeatureSource("scgpt_ctx", c).transform(st["perts"])
            rp = np.zeros_like(pr)
            if hx[te].any():
                rp[hx[te]] = ridge(X[tr_all][hx[tr_all]], (st["Y"][tr_all] - sp["mu"])[hx[tr_all]], X[te][hx[te]])
            preds["ridge_scgpt_ctx"] = rp
        for name, p_ in preds.items():
            mm = evaluate(sp["mu"] + p_, st["Y"][te], sp["mu"], st["tpos"][te], TOP_K)
            mm.insert(0, "knockdown", st["perts"]["index"].to_numpy()[te])
            mm.insert(0, "fold", k)
            mm.insert(0, "model", name)
            mm.insert(0, "condition", c)
            rec.append(mm)
            msg.append(f"{c[:6]} {name} {100 * mm.skill_mse.mean():+.2f}")
    print(f"fold {k} ({time.time() - t0:.0f}s, best epoch {best_ep}/{ep + 1}, val {best:.3f} vs mean {v0:.3f}, "
          f"{100 * (1 - best / v0):+.2f}% val skill, per knockdown): " + "  ".join(msg), flush=True)

# Write per-knockdown metrics and out-of-fold predictions
per = pd.concat(rec, ignore_index=True)
tag = f"ft_scgpt_L{K}{args.tag}" + ("" if args.folds == list(range(N_FOLDS)) else "_folds" + "".join(map(str, args.folds)))
per.to_csv(METRICS / f"{tag}_per_knockdown.csv.gz", index=False)
np.savez(FEATURES / f"{tag}_oof.npz", **oof)
s = per.groupby(["condition", "model", "fold"]).skill_mse.mean().groupby(["condition", "model"]).mean().unstack(0) * 100
print(s[CONDITIONS].round(2).to_string())
