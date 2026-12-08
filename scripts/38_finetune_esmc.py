"""Fine-tune the ESM C 600M protein language model to predict knockdown effects from the protein sequence.

The frozen-feature model (script 09) puts a ridge on mean-pooled ESM C embeddings. Here the top transformer
blocks are trained on the screen: the knocked-down gene's protein sequence (random 1,022-residue crop in
training, centre crop at test) -> ESM C -> mean over residues -> dropout -> shared 256-d layer -> one linear
map per state to the 2,000 readout genes. Training minimizes the per-knockdown skill score (own gene excluded), as in evaluation.
One protein predicts all three states at once (loss masked to the
states in which the gene was screened). The output layer starts at zero (= training mean); bottom blocks and
the token embedding stay frozen. After early stopping on 10% of the training genes, one shrinkage factor per
state is fitted on those genes. Same five gene folds as all other models; the ridge on frozen mid-layer
ESM C embeddings is scored on the same folds for reference.

Meant for a CUDA GPU (bf16 autocast, fp16 with loss scaling on V100); one fold per job: 38_finetune_esmc.py --fold k [--train-blocks 12]
Writes: results/metrics/ft_esmc_B{K}_fold{k}_per_knockdown.csv.gz and $DATA/features/ft_esmc_B{K}_fold{k}.npz
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from tcellpert.config import CONDITIONS, ESMC_WEIGHTS, FEATURES, METRICS, PROC, TOP_K
from tcellpert.features.esmc import load_esmc
from tcellpert.io import load_condition, load_folds
from tcellpert.metrics import evaluate
from tcellpert.models import FeatureSource

ap = argparse.ArgumentParser()
ap.add_argument("--fold", type=int, required=True)
ap.add_argument("--train-blocks", type=int, default=12)
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--patience", type=int, default=4)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--lr-head", type=float, default=1e-3)
ap.add_argument("--dropout", type=float, default=0.1)
ap.add_argument("--crop", type=int, default=1022)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--smoke", type=int, default=0, help="test run on this many genes, nothing written")
args = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(args.seed + args.fold)
rng = np.random.RandomState(args.seed + args.fold)
K, k = args.train_blocks, args.fold
# bf16 on Ampere/Hopper; fp16 with loss scaling on older GPUs (V100)
AMP = torch.bfloat16 if dev.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda" and AMP == torch.float16)

# ---------------------------------------------------------------- data: one row per gene, NaN where not screened
D = {c: load_condition(c) for c in CONDITIONS}
fold_of = load_folds()
seqs = pd.read_csv(PROC / "gene_protein_map.csv").dropna(subset=["sequence"]).set_index("gene_id").sequence
gene_ids = sorted(set().union(*[set(D[c].perts.target_contrast) for c in CONDITIONS]) & set(seqs.index))
if args.smoke:
    gene_ids = list(np.random.RandomState(0).choice(gene_ids, args.smoke, replace=False))
    for c in CONDITIONS:
        keep = np.where(D[c].perts.target_contrast.isin(gene_ids))[0]
        D[c] = D[c].subset(keep)
gpos = pd.Series(np.arange(len(gene_ids)), index=gene_ids)
G = D[CONDITIONS[0]].Y.shape[1]
Yg = {c: np.full((len(gene_ids), G), np.nan, np.float32) for c in CONDITIONS}
for c in CONDITIONS:
    p = D[c].perts
    ok = p.target_contrast.isin(gpos.index).to_numpy()
    Yg[c][gpos[p.target_contrast[ok]].to_numpy()] = D[c].Y[ok]
# Gene folds and train / validation split
gfold = pd.Series(gene_ids).map(fold_of).to_numpy()
tr_g = np.where(gfold != k)[0]
val = rng.rand(len(tr_g)) < 0.1
va_g, tr_g = tr_g[val], tr_g[~val]
mu = {c: D[c].Y[D[c].perts.target_contrast.map(fold_of).to_numpy() != k].mean(0) for c in CONDITIONS}
R = torch.tensor(np.stack([Yg[c] - mu[c] for c in CONDITIONS], 1))      # genes x states x readout (NaN = missing)
# loss = skill score per knockdown: squared error over that knockdown's mean-baseline error, own gene excluded
ro_pos = pd.Series(np.arange(G), index=D[CONDITIONS[0]].readout)
gcol = pd.read_csv(PROC / "genes.csv").set_index("gene_id").col
tcol = ro_pos.reindex(gcol.reindex(gene_ids).to_numpy()).to_numpy()
Mg = np.ones((len(gene_ids), G), np.float32)
hit = ~np.isnan(tcol)
Mg[np.where(hit)[0], tcol[hit].astype(int)] = 0
Wn = np.zeros((len(gene_ids), len(CONDITIONS), G), np.float32)
for s_, c in enumerate(CONDITIONS):
    base = np.nansum((Yg[c] - mu[c]) ** 2 * Mg, 1) / Mg.sum(1)
    ok = ~np.isnan(Yg[c][:, 0])
    floor = np.quantile(base[ok & np.isin(np.arange(len(gene_ids)), tr_g)], 0.05)
    Wn[ok, s_] = (Mg / Mg.sum(1, keepdims=True))[ok] / np.maximum(base[ok], floor)[:, None]
Wt = torch.tensor(Wn)
print(f"fold {k}: {len(gene_ids)} genes with a sequence; train {len(tr_g)}, val {len(va_g)}", flush=True)

# ---------------------------------------------------------------- model
esm, tok = load_esmc(ESMC_WEIGHTS, "cpu")
enc = esm.esmc.to(dev)
for p_ in enc.parameters():
    p_.requires_grad_(False)
blocks = enc.transformer.blocks
for b in blocks[len(blocks) - K:]:
    for p_ in b.parameters():
        p_.requires_grad_(True)
if K:
    for n_, p_ in enc.named_parameters():      # final norm follows the trained blocks
        if "norm" in n_ and "blocks" not in n_:
            p_.requires_grad_(True)


class Head(nn.Module):
    """MLP head mapping a mean-pooled protein embedding to readout effects in every state."""
    def __init__(self, d=1152, h=256):
        """Dropout, hidden layer (d -> h) and a zero-initialized output layer (h -> states x readout genes)."""
        super().__init__()
        self.drop = nn.Dropout(args.dropout)
        self.A = nn.Sequential(nn.Linear(d, h), nn.GELU())
        self.W = nn.Linear(h, len(CONDITIONS) * G)
        nn.init.zeros_(self.W.weight)
        nn.init.zeros_(self.W.bias)

    def forward(self, z):
        """Return predictions of shape (batch, states, readout genes)."""
        return self.W(self.A(self.drop(z))).view(len(z), len(CONDITIONS), G)


head = Head().to(dev)


def encode(idx, train):
    """Embed the proteins of genes idx with ESM C and apply the head.

    Sequences longer than args.crop are cropped (random window if train, else the central window);
    residues are mean-pooled with BOS and EOS excluded.
    """
    toks = []
    for i in idx:
        s = seqs[gene_ids[i]]
        if len(s) > args.crop:
            st = rng.randint(0, len(s) - args.crop + 1) if train else (len(s) - args.crop) // 2
            s = s[st:st + args.crop]
        toks.append(tok.encode(s))
    L = max(map(len, toks))
    ids = torch.full((len(toks), L), tok.pad_token_id, dtype=torch.long)
    for j, t in enumerate(toks):
        ids[j, :len(t)] = torch.tensor(t)
    am = ids != tok.pad_token_id
    ids, am = ids.to(dev), am.to(dev)
    with torch.autocast("cuda", dtype=AMP, enabled=dev.type == "cuda"):
        h = enc(input_ids=ids, attention_mask=am).last_hidden_state
    m = am.clone()
    m[:, 0] = False                                         # BOS
    m[torch.arange(len(toks)), am.sum(1) - 1] = False      # EOS
    m = m[..., None].float()
    return head((h.float() * m).sum(1) / m.sum(1))


def loss_on(idx, train):
    """Skill-weighted squared error on genes idx, averaged over observed (gene, state) pairs."""
    P = encode(idx, train)
    T = R[idx].to(dev)
    ok = ~torch.isnan(T[:, :, 0])
    return (Wt[idx].to(dev) * (P - torch.nan_to_num(T)) ** 2).sum() / ok.sum()


# Optimizer with separate learning rates for head and encoder
params = [{"params": head.parameters(), "lr": args.lr_head}]
if K:
    params.append({"params": [p_ for p_ in enc.parameters() if p_.requires_grad], "lr": args.lr})
opt = torch.optim.AdamW(params, weight_decay=0.01)


def by_length(idx):          # batches of similar length: less padding
    """Split idx into batches of genes with similar (cropped) sequence length."""
    idx = np.asarray(idx)
    o = idx[np.argsort([min(len(seqs[gene_ids[i]]), args.crop) for i in idx])]
    return [o[s:s + args.batch] for s in range(0, len(o), args.batch)]


def evaluate_loss(idx):
    """Skill-weighted loss on genes idx without gradients (models in eval mode)."""
    enc.eval(); head.eval()
    tot = n = 0.0
    with torch.no_grad():
        for b in by_length(idx):
            T = R[b].to(dev)
            ok = ~torch.isnan(T[:, :, 0])
            tot += (Wt[b].to(dev) * (encode(b, False) - torch.nan_to_num(T)) ** 2).sum().item()
            n += ok.sum().item()
    return tot / n


def snapshot():
    """Copy the head weights and the trainable encoder weights (top blocks and final norm)."""
    return {"head": {a: v.detach().clone() for a, v in head.state_dict().items()},
            "enc": {a: v.detach().clone() for a, v in enc.state_dict().items()
                    if any(f"blocks.{i}." in a for i in range(len(blocks) - K, len(blocks))) or
                    ("norm" in a and "blocks" not in a)}}


# Train with early stopping on the validation loss
t0 = time.time()
best, best_state, bad = evaluate_loss(va_g), snapshot(), 0
print(f"start val {best:.3f}", flush=True)
for ep in range(args.epochs):
    enc.train(); head.train()
    bs = by_length(rng.permutation(tr_g))
    rng.shuffle(bs)
    for b in bs:
        loss = loss_on(b, True)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    v = evaluate_loss(va_g)
    print(f"epoch {ep + 1}: val {v:.3f} ({time.time() - t0:.0f}s)", flush=True)
    if v < best - 1e-4:
        best, best_state, bad = v, snapshot(), 0
    else:
        bad += 1
        if bad >= args.patience:
            break
head.load_state_dict(best_state["head"])
enc.load_state_dict(best_state["enc"], strict=False)
enc.eval(); head.eval()


def predict(idx):
    """Predict all states for genes idx; returns an array of shape (len(idx), states, readout genes)."""
    out = np.zeros((len(idx), len(CONDITIONS), G), np.float32)
    pos = {g: j for j, g in enumerate(idx)}
    with torch.no_grad():
        for b in by_length(idx):
            out[[pos[g] for g in b]] = encode(b, False).cpu().numpy()
    return out


# One shrinkage factor per state, fitted on the validation genes
Pv = predict(va_g)
shrink = {}
for s, c in enumerate(CONDITIONS):
    ok = ~np.isnan(Yg[c][va_g, 0])
    P, T, Wv = Pv[ok, s], (Yg[c][va_g] - mu[c])[ok], Wn[va_g][ok, s]
    shrink[c] = float(np.clip((Wv * P * T).sum() / max((Wv * P * P).sum(), 1e-12), 0, 1))
print("shrink", shrink, flush=True)


def ridge(Xtr, Rr, Xte):
    """Standardize and clip features, fit RidgeCV on training rows, and predict test rows."""
    sc = StandardScaler().fit(Xtr)
    return RidgeCV(alphas=np.logspace(0, 6, 13)).fit(np.clip(sc.transform(Xtr), -5, 5), Rr).predict(
        np.clip(sc.transform(Xte), -5, 5))


# Score test knockdowns, with the frozen ESM C ridge as reference
rec, save = [], {}
for s, c in enumerate(CONDITIONS):
    p = D[c].perts
    folds = p.target_contrast.map(fold_of).to_numpy()
    te, tr_all = np.where(folds == k)[0], np.where(folds != k)[0]
    has = p.target_contrast.iloc[te].isin(gpos.index).to_numpy()
    pr = np.zeros((len(te), G), np.float32)
    if has.any():
        pr[has] = predict(gpos[p.target_contrast.iloc[te][has]].to_numpy())[:, s] * shrink[c]
    X, hx = FeatureSource("esmc_mid", c).transform(p)
    rp = np.zeros_like(pr)
    rp[hx[te]] = ridge(X[tr_all][hx[tr_all]], (D[c].Y[tr_all] - mu[c])[hx[tr_all]], X[te][hx[te]])
    save[c] = pr
    save[c + "_index"] = p["index"].to_numpy()[te].astype(str)
    for name, P in [(f"ft_esmc_B{K}", pr), ("ridge_esmc_mid", rp)]:
        mm = evaluate(mu[c] + P, D[c].Y[te], mu[c], D[c].target_readout_pos()[te], TOP_K)
        mm.insert(0, "knockdown", p["index"].to_numpy()[te])
        mm.insert(0, "fold", k)
        mm.insert(0, "model", name)
        mm.insert(0, "condition", c)
        rec.append(mm)
        print(f"{c} {name} skill {100 * mm.skill_mse.mean():+.2f}", flush=True)
# Write metrics and predictions (skipped in smoke runs)
if args.smoke:
    sys.exit(0)
pd.concat(rec, ignore_index=True).to_csv(METRICS / f"ft_esmc_B{K}_fold{k}_per_knockdown.csv.gz", index=False)
np.savez(FEATURES / f"ft_esmc_B{K}_fold{k}.npz", **save)
print(f"done in {time.time() - t0:.0f}s")
