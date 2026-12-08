"""Limitations 3 and 5: donor-level checks with the per-donor-pair DE estimates.

GWCD4i.DE_stats.by_donors.h5mu holds DESeq2 estimates fitted on each pair of the 4 donors.
The 4 donors split into two disjoint halves in 3 ways (AB|CD, AC|BD, AD|BC), giving fully
independent replicate estimates of every knockdown effect on our 2,000 readout genes.

(a) Noise ceiling on our targets. Split-half r between the two halves (knocked-down gene
    excluded), Spearman-Brown to the 4-donor estimate, ceiling = sqrt(rho). Computed for the
    full effect and for the knockdown-specific part (each half minus its mean over knockdowns).
(b) Donor-held-out evaluation. Train on one half's estimates (training genes only, same gene
    folds), test against the other half's estimates for test genes: both genes and donors unseen.
(c) State specificity without shared noise: r between the rest effect from one half and the
    stimulated effect from the other half, disattenuated by the within-state split-half
    correlations of the same halves (all half-vs-half, so no Spearman-Brown step).

Outputs: results/tables/donor_ceiling.csv, donor_ceiling_matched.csv, donor_heldout_summary.csv,
         state_specific_donor.csv; results/metrics/donor_heldout_per_knockdown.csv.gz
(figure: 19_week3_report.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from tcellpert.baselines import Mean, RidgePCA
from tcellpert.config import CONDITIONS, METRICS, N_FOLDS, PROC, RAW, RESULTS, TOP_K
from tcellpert.io import ConditionData, load_donor_halves, load_folds
from tcellpert.metrics import evaluate, summarize
from tcellpert.models import FeatureModel

TABLES = RESULTS / "tables"
genes = pd.read_csv(PROC / "genes.csv")
readout = pd.read_csv(PROC / "readout_genes.csv")["col"].to_numpy()
ro_ids = genes.gene_id.to_numpy()[readout]

# ---------------------------------------------------------------- load all pairs
# per-pair log fold changes for our knockdowns (cached by script 21; falls back to the raw h5mu)
data = load_donor_halves()
pairs = list(data)
donors = sorted({d for p in pairs for d in p.split("_")})

# Pair each donor pair with its complementary (disjoint) pair
splits = []
for p in pairs:
    a = set(p.split("_"))
    q = "_".join(sorted(set(donors) - a))
    if q in data and (q, p) not in splits:
        splits.append((p, q))
print("disjoint donor splits:", splits)


def pearson(a, b):
    """Pearson correlation of two vectors; NaN if either is constant."""
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


# Per condition and split: split-half reliability and donor-held-out CV
fold_of = load_folds()
ceil_rows, per_rows, pert_tabs = [], [], {}
for cond in CONDITIONS:
    perts = pd.read_csv(PROC / f"perts_{cond}.csv")
    pert_tabs[cond] = perts
    tcol = pd.Series(np.arange(len(readout)), index=readout)
    tpos_all = perts.target_col.map(tcol).fillna(-1).astype(int).to_numpy()
    for A, B in splits:
        common = perts["index"].isin(data[A].index) & perts["index"].isin(data[B].index)
        idx = np.where(common)[0]
        YA_full = data[A].loc[perts["index"].iloc[idx]].to_numpy()
        YB_full = data[B].loc[perts["index"].iloc[idx]].to_numpy()
        YA, YB = YA_full[:, readout], YB_full[:, readout]
        mA, mB = YA.mean(0), YB.mean(0)
        # (a) split-half reliability per knockdown, full and knockdown-specific
        for j, i in enumerate(idx):
            keep = np.ones(len(readout), dtype=bool)
            if tpos_all[i] >= 0:
                keep[tpos_all[i]] = False
            ceil_rows.append({"condition": cond, "split": f"{A}|{B}", "knockdown": perts["index"].iloc[i],
                              "n_downstream": int(perts.n_downstream.iloc[i]),
                              "r_split": pearson(YA[j, keep], YB[j, keep]),
                              "r_split_specific": pearson((YA[j] - mA)[keep], (YB[j] - mB)[keep])})
        # (b) donor-held-out CV: train on half X, test against half Y, both directions
        sub = perts.iloc[idx].reset_index(drop=True)
        folds = sub.target_contrast.map(fold_of).to_numpy()
        tpos = tpos_all[idx]
        for train_half, test_half, Ytr_full, Yte in [(A, B, YA_full, YB), (B, A, YB_full, YA)]:
            half = ConditionData(cond, sub, Ytr_full, Ytr_full[:, readout], readout)
            for k in range(N_FOLDS):
                tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
                train = half.subset(tr)
                train_mean = train.Y.mean(0)
                models = {"mean": Mean(), "ridge_pca": RidgePCA(), "ridge:esmc_mid": FeatureModel("esmc_mid", cond),
                          "ridge:string": FeatureModel("string", cond),
                          "ridge:string_no_literature": FeatureModel("string_no_literature", cond)}
                for name, mdl in models.items():
                    pred = mdl.fit(train).predict(sub.iloc[te])
                    m = evaluate(pred, Yte[te], train_mean, tpos[te], TOP_K)
                    m.insert(0, "knockdown", sub["index"].to_numpy()[te])
                    m.insert(0, "fold", k)
                    m.insert(0, "split", f"{train_half}->{test_half}")
                    m.insert(0, "condition", cond)
                    m.insert(0, "model", name)
                    per_rows.append(m)
        print(f"{cond} {A}|{B}: {len(idx)} knockdowns in both halves", flush=True)

# ---------------------------------------------------------------- (a) ceilings
cr = pd.DataFrame(ceil_rows)
k = cr.groupby(["condition", "knockdown", "n_downstream"])[["r_split", "r_split_specific"]].mean().reset_index()
for c in ["r_split", "r_split_specific"]:
    r = k[c].clip(lower=0)
    k[c.replace("r_split", "ceiling")] = np.sqrt(2 * r / (1 + r))
bins = [10, 25, 50, 100, 250, 1000, 10**5]
labels = ["10-24", "25-49", "50-99", "100-249", "250-999", "1000+"]
k["strength"] = pd.cut(k.n_downstream, bins, right=False, labels=labels)
k.to_csv(TABLES / "donor_reliability_per_knockdown.csv", index=False)

per = pd.concat(per_rows, ignore_index=True)
per.to_csv(METRICS / "donor_heldout_per_knockdown.csv.gz", index=False)
per = per.merge(k[["knockdown", "condition", "strength", "ceiling", "ceiling_specific"]], on=["knockdown", "condition"])
ceil_tab = k.groupby("strength", observed=True).agg(n=("knockdown", "size"), r_split=("r_split", "median"),
                                                    ceiling_r=("ceiling", "mean"),
                                                    ceiling_r_resid=("ceiling_specific", "mean"))
for mname, lab in [("mean", "Mean"), ("ridge:esmc_mid", "ESM C"), ("ridge:string", "STRING")]:
    g = per[per.model == mname].groupby("strength", observed=True)
    ceil_tab[f"r_{lab}"] = g.pearson_all.mean()
    ceil_tab[f"r_resid_{lab}"] = g.pearson_resid.mean()
ceil_tab.loc["all"] = [len(k), k.r_split.median(), k.ceiling.mean(), k.ceiling_specific.mean()] + [
    per[per.model == m][c].mean() for m in ["mean", "ridge:esmc_mid", "ridge:string"] for c in ["pearson_all", "pearson_resid"]]
ceil_tab.to_csv(TABLES / "donor_ceiling.csv")
print("\n(a) Noise ceiling on the readout genes from independent donor halves:")
print(ceil_tab.round(3).to_string())

# ---------------------------------------------------------------- (b) donor-held-out summary
s = per.groupby(["condition", "model", "split", "fold"])[["pearson_all", "pearson_resid", "skill_mse"]].mean()
s = s.groupby(["condition", "model"]).agg(["mean", "std"])
s.columns = [f"{a}_{b}" for a, b in s.columns]
s = s.reset_index()
s.to_csv(TABLES / "donor_heldout_summary.csv", index=False)
print("\n(b) Donor-held-out evaluation, MSE skill (%) and residual r:")
tab = (100 * s.pivot(index="model", columns="condition", values="skill_mse_mean")[CONDITIONS]).round(2)
tab = tab.join(s.pivot(index="model", columns="condition", values="pearson_resid_mean")[CONDITIONS].round(3),
               rsuffix="_rresid")
print(tab.to_string())

# ---------------------------------------------------------------- (c) state specificity
rows = []
for target in ["Stim8hr", "Stim48hr"]:
    rest, stim = pert_tabs["Rest"], pert_tabs[target]
    common = np.intersect1d(rest.target_contrast, stim.target_contrast)
    rkey = rest.set_index("target_contrast")["index"]
    skey = stim.set_index("target_contrast")["index"]
    for g in common:
        rk, sk = rkey[g], skey[g]
        tc = genes.set_index("gene_id").col.get(g, -1)
        keep = readout != tc
        cross, wr, ws = [], [], []
        for A, B in splits:
            if not all(x in data[h].index for h in (A, B) for x in (rk, sk)):
                continue
            rA, rB = data[A].loc[rk].to_numpy()[readout][keep], data[B].loc[rk].to_numpy()[readout][keep]
            sA, sB = data[A].loc[sk].to_numpy()[readout][keep], data[B].loc[sk].to_numpy()[readout][keep]
            cross.append((pearson(rA, sB) + pearson(rB, sA)) / 2)
            wr.append(pearson(rA, rB))
            ws.append(pearson(sA, sB))
        if not cross:
            continue
        c, a, b = np.mean(cross), np.mean(wr), np.mean(ws)
        rows.append({"gene_id": g, "condition": target, "r_cross_half": c, "r_split_rest": a, "r_split_stim": b,
                     "r_corrected": c / np.sqrt(a * b) if a > 0 and b > 0 else np.nan,
                     "n_downstream_rest": int(rest.set_index("target_contrast").n_downstream[g]),
                     "n_downstream_stim": int(stim.set_index("target_contrast").n_downstream[g])})
st = pd.DataFrame(rows).merge(genes[["gene_id", "gene_name"]], on="gene_id")
st["reliable_both"] = (st.r_split_rest >= 0.1) & (st.r_split_stim >= 0.1) & (st.n_downstream_stim >= 100)
st["state_specific"] = st.reliable_both & (st.r_corrected < 0.3)
st = st.sort_values("r_corrected")
st.to_csv(TABLES / "state_specific_donor.csv", index=False)
ok = st[st.reliable_both]
print(f"\n(c) Strong stimulated knockdowns reproducible across donor halves in both states: {len(ok)}")
print(f"    median corrected rest-vs-stim r = {ok.r_corrected.median():.2f}; "
      f"fraction > 1: {(ok.r_corrected > 1).mean():.2f}; state-specific (r_corr < 0.3): {ok.state_specific.sum()}")
print(ok.head(15)[["gene_name", "condition", "r_cross_half", "r_split_rest", "r_split_stim", "r_corrected",
                   "n_downstream_rest", "n_downstream_stim"]].round(3).to_string(index=False))

# ---------------------------------------------------------------- matched ceilings
# models in (b) are scored against 2-donor targets, so their ceiling is sqrt(r_split), not the
# Spearman-Brown 4-donor ceiling above (which applies to the main 4-donor evaluation)
k["ceil_half"] = np.sqrt(k.r_split.clip(lower=0))
k["ceil_half_spec"] = np.sqrt(k.r_split_specific.clip(lower=0))
pm = pd.read_csv(METRICS / "donor_heldout_per_knockdown.csv.gz").merge(
    k[["knockdown", "condition", "strength", "ceil_half", "ceil_half_spec"]], on=["knockdown", "condition"])
# Matched ceiling table per strength bin
rows = []
for b, g in list(pm.groupby("strength", observed=True)) + [("all", pm)]:
    u = g.drop_duplicates(["knockdown", "condition"])
    r = {"strength": b, "n": g.knockdown.nunique(), "ceiling_half_r": u.ceil_half.mean(),
         "ceiling_half_r_resid": u.ceil_half_spec.mean()}
    for m, l in [("mean", "Mean"), ("ridge:esmc_mid", "ESMC"), ("ridge:string", "STRING")]:
        x = g[g.model == m]
        r[f"r_{l}"], r[f"rres_{l}"] = x.pearson_all.mean(), x.pearson_resid.mean()
    r["frac_r_STRING"] = r["r_STRING"] / r["ceiling_half_r"]
    r["frac_rres_STRING"] = r["rres_STRING"] / r["ceiling_half_r_resid"]
    r["frac_r_Mean"] = r["r_Mean"] / r["ceiling_half_r"]
    rows.append(r)
pd.DataFrame(rows).set_index("strength").to_csv(TABLES / "donor_ceiling_matched.csv")
print("figures and LaTeX tables: run 19_week3_report.py")
