"""MSE-skill ceiling set by measurement noise, and achieved skill by knockdown strength.

The ceiling is the skill of the noise-free effect s of each knockdown. Against the four-donor target
y = s + e its MSE is var(e), so the skill against the mean baseline m is 1 - var(e) / mean((y - m)^2).
var(e) is estimated per knockdown from independent donor halves A and B: if y ~ (yA + yB) / 2, then
var(e) ~ mean((yA - yB)^2) / 4 (averaged over the three ways of splitting the four donors). This is an
approximation (the four-donor DESeq2 fit is not exactly the mean of the halves), and it is available only
for the 3,300 knockdowns the authors fitted per donor pair (those changing >= 30 genes).

Needs: 28_gated_transfer.py --std (results/metrics/gated_std_per_knockdown.csv.gz)
Writes: results/tables/skill_ceiling_by_strength.csv, paper/tables/skill_ceiling.tex
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from tcellpert.config import CONDITIONS, METRICS, PROC, RESULTS
from tcellpert.io import load_condition, load_donor_halves

ROOT = Path(__file__).resolve().parents[1]
BINS = [10, 25, 50, 100, 250, 1000, 10 ** 5]
LABELS = ["10-24", "25-49", "50-99", "100-249", "250-999", "1000+"]
MODELS = {"cond:string": "STRING", "cond:k562": "K562 alone", "stack_k562": "Stack + K562",
          "gate_full_noise": "Gated transfer"}

H = load_donor_halves()
readout = pd.read_csv(PROC / "readout_genes.csv")["col"].to_numpy()
donors = sorted({d for p in H for d in p.split("_")})
splits = []
for p in H:
    q = "_".join(sorted(set(donors) - set(p.split("_"))))
    if q in H and (q, p) not in splits:
        splits.append((p, q))

rows = []
for c in CONDITIONS:
    d = load_condition(c)
    idx = d.perts["index"].to_numpy()
    m = d.Y.mean(0)
    tpos = d.target_readout_pos()
    ok = np.ones(len(idx), bool)
    for A, B in splits:
        ok &= np.isin(idx, H[A].index) & np.isin(idx, H[B].index)
    y, tp = d.Y[ok], tpos[ok]
    mask = np.ones_like(y, bool)
    has = tp >= 0
    mask[np.where(has)[0], tp[has]] = False
    base = ((y - m) ** 2 * mask).sum(1) / mask.sum(1)
    noise = np.zeros(len(y))
    for A, B in splits:
        ya = H[A].loc[idx[ok]].to_numpy()[:, readout]
        yb = H[B].loc[idx[ok]].to_numpy()[:, readout]
        noise += ((ya - yb) ** 2 * mask).sum(1) / mask.sum(1) / 4 / len(splits)
    rows.append(pd.DataFrame({"condition": c, "knockdown": idx[ok], "ceiling": 1 - noise / base,
                              "n_downstream": d.perts.n_downstream.to_numpy()[ok]}))
ceil = pd.concat(rows, ignore_index=True)

per = pd.read_csv(METRICS / ("gated_skillw_std_per_knockdown.csv.gz" if "--skillw" in sys.argv else "gated_std_per_knockdown.csv.gz"))
per = per[per.model.isin(MODELS)]
perts = pd.concat([pd.read_csv(PROC / f"perts_{c}.csv")[["index", "n_downstream"]].assign(condition=c)
                   for c in CONDITIONS]).rename(columns={"index": "knockdown"})
per = per.merge(perts, on=["condition", "knockdown"])
per["strength"] = pd.cut(per.n_downstream, BINS, right=False, labels=LABELS)
ceil["strength"] = pd.cut(ceil.n_downstream, BINS, right=False, labels=LABELS)

# achieved skill (all test knockdowns) and on the donor-data subset, next to the ceiling
sub = per.merge(ceil[["condition", "knockdown", "ceiling"]], on=["condition", "knockdown"])
out = []
for b in LABELS + ["All"]:
    g = per if b == "All" else per[per.strength == b]
    gs = sub if b == "All" else sub[sub.strength == b]
    gc = ceil if b == "All" else ceil[ceil.strength == b]
    row = {"strength": b, "n_knockdowns": int((g.model == "gate_full_noise").sum())}
    for k, name in MODELS.items():
        row[name] = 100 * g[g.model == k].skill_mse.mean()
    row["n_with_donor_data"] = int((gs.model == "gate_full_noise").sum())
    row["Gated (donor subset)"] = 100 * gs[gs.model == "gate_full_noise"].skill_mse.mean() if len(gs) else np.nan
    row["Ceiling mean"] = 100 * gc.ceiling.mean() if len(gc) else np.nan
    row["Ceiling median"] = 100 * gc.ceiling.median() if len(gc) else np.nan
    out.append(row)
out = pd.DataFrame(out)
out.to_csv(RESULTS / "tables" / "skill_ceiling_by_strength.csv", index=False)
pd.set_option("display.width", 200)
print(out.round(2).to_string(index=False))
print("\nceiling by state (mean / median %):")
print((100 * ceil.groupby("condition").ceiling.agg(["mean", "median"])).round(1))

fmt = lambda v: "" if pd.isna(v) else f"{v:+.2f}"
lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
         r"Genes changed & $n$ & STRING & K562 & Stack & Gated & Ceiling (mean) & Ceiling (median) \\", r"\midrule"]
for _, r in out.iterrows():
    if r.strength == "All":
        lines.append(r"\midrule")
    cm = "" if pd.isna(r["Ceiling mean"]) else f"{r['Ceiling mean']:.1f}"
    cd = "" if pd.isna(r["Ceiling median"]) else f"{r['Ceiling median']:.1f}"
    lines.append(f"{r.strength} & {r.n_knockdowns:,} & {fmt(r['STRING'])} & {fmt(r['K562 alone'])} & "
                 f"{fmt(r['Stack + K562'])} & \\textbf{{{fmt(r['Gated transfer'])}}} & {cm} & {cd} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(ROOT / "paper" / "tables" / "skill_ceiling.tex").write_text("\n".join(lines) + "\n")
print("wrote paper/tables/skill_ceiling.tex")
