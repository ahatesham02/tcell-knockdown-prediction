"""Transferability-gated transfer: decide per knockdown and per measured gene how far to trust K562.

Two experts, both predicting the deviation from the condition's training mean:
  A  transfer expert   convex stack of the ridge models on the measured K562 effect (cond:k562, pool:k562);
                       0 (= the mean) for knockdowns whose target was not screened in K562
  B  feature expert    convex stack of all other base models (ESM C, scGPT, STRING, PCA, MLP)
Prediction for knockdown i and measured gene j:
  pred_ij = B_ij + g_ij (A_ij - B_ij),   g_ij = sigmoid(a . z_i + b . u_j + c)
z_i describes the knockdown without using any T cell knockdown data (K562 strength, efficiency and
reproducibility, target expression in K562 and in T cells, essentiality, conservation of the effect
across cell lines, agreement between the two experts); u_j describes the measured gene (expressed in
K562, expression in K562 and T cells, size and spread of its average response). The current final
model (one global stack) is the special case a = b = 0 with base-level weights.

The gate is fitted per condition on the inner out-of-fold expert predictions of the training genes,
minimising sum_i w_i sum_j (R_ij - pred_ij)^2 + lam (|a|^2 + |b|^2). Noise-aware weights w_i: the
reliability of each training knockdown, 1 - noise / observed variance, with the noise variance
c / n_cells estimated by regressing each knockdown's effect variance on 1 / n_cells (method of
moments; uses training targets only, so it is also valid in the donor-held-out setting).
"""
import numpy as np
import pandas as pd
import torch

from .config import FEATURES, PROC, SKILL_WEIGHTS

KD_COLS = ["has_k562", "k562_ctrl", "k562_ad", "k562_energy", "k562_fold", "rho_k", "essential",
           "conservation", "has_conservation", "t_expr", "agree_cos", "log_norm_a", "log_norm_b"]
K562_ONLY = {"k562_ctrl", "k562_ad", "k562_energy", "k562_fold", "rho_k", "conservation", "has_conservation",
             "agree_cos", "log_norm_a"}
CTX_COLS = ["partner_shift", "pathway_shift", "immune_frac", "n_sets"]  # rewiring-aware inputs (script 30)
RO_COLS = ["k562_expressed", "k562_ctrl", "t_expr", "log_abs_mean", "log_sd"]

_META = {}


def _meta():
    """Load and cache the gate metadata (knockdown and readout tables, T cell expression, gene list)."""
    if not _META:
        z = np.load(FEATURES / "gate_meta.npz")
        _META["kd"] = pd.DataFrame(z["knockdown"], index=z["knockdown_gene"], columns=z["knockdown_cols"])
        _META["ro"] = pd.DataFrame(z["readout"], index=z["readout_gene"], columns=z["readout_cols"])
        _META["expr"] = pd.read_csv(PROC / "baseline_expression.csv", index_col="gene_id")
        _META["genes"] = pd.read_csv(PROC / "genes.csv")
        ctx = FEATURES / "gate_context.npz"
        if ctx.exists():
            c = np.load(ctx)
            _META["ctx"] = pd.DataFrame(c["X"], index=c["gene_id"], columns=c["cols"])
    return _META


def knockdown_features(perts, cond, A, B, context=False):
    """Raw gate inputs for each knockdown (rows of perts) given its two expert predictions.

    context=True adds the rewiring-aware inputs CTX_COLS (T cell vs K562 activity of the target's
    network and pathway partners, immune gene-set share, how well studied the gene is)."""
    m = _meta()
    g = perts.target_contrast.to_numpy()
    kd = m["kd"].reindex(g)
    Z = pd.DataFrame(index=np.arange(len(g)))
    Z["has_k562"] = kd.k562_ad.notna().to_numpy().astype(float)
    for col in ["k562_ctrl", "k562_ad", "k562_energy", "k562_fold", "rho_k", "conservation"]:
        Z[col] = kd[col].to_numpy()
    Z["essential"] = kd.essential.fillna(0).to_numpy()
    Z["has_conservation"] = kd.conservation.notna().to_numpy().astype(float)
    Z["t_expr"] = np.log1p(m["expr"][cond].reindex(g).fillna(0).to_numpy())
    na, nb = np.linalg.norm(A, axis=1), np.linalg.norm(B, axis=1)
    Z["agree_cos"] = (A * B).sum(1) / np.maximum(na * nb, 1e-12)
    Z["log_norm_a"] = np.log(na + 1e-3)
    Z["log_norm_b"] = np.log(nb + 1e-3)
    if context:
        c = m["ctx"].reindex(g)
        for col in CTX_COLS:
            Z[col] = c[col].to_numpy()
        return Z[KD_COLS + CTX_COLS]
    return Z[KD_COLS]


def readout_features(readout_cols, cond, train_Y):
    """Raw gate inputs u_j for each measured gene.

    Args:
        readout_cols: column positions of the measured genes in genes.csv.
        cond: condition name, used to pick the T cell baseline expression column.
        train_Y: (n_train_knockdowns, n_readouts) training effects, for the response mean and spread.
    Returns:
        DataFrame (n_readouts, len(RO_COLS)).
    """
    m = _meta()
    gid = m["genes"].gene_id.to_numpy()[readout_cols]
    ro = m["ro"].reindex(gid)
    U = pd.DataFrame({"k562_expressed": ro.k562_expressed.fillna(0).to_numpy(),
                      "k562_ctrl": ro.k562_ctrl.fillna(0).to_numpy(),
                      "t_expr": np.log1p(m["expr"][cond].reindex(gid).fillna(0).to_numpy()),
                      "log_abs_mean": np.log(np.abs(train_Y.mean(0)) + 1e-3),
                      "log_sd": np.log(train_Y.std(0) + 1e-3)})
    return U[RO_COLS]


def noise_weights(R, n_cells, floor=0.05):
    """Reliability of each training knockdown from its effect variance and cell count."""
    s = (R ** 2).mean(1)
    # fit s = s0 + c / n_cells; c / n_cells is the noise share of each knockdown's variance
    x = 1.0 / np.maximum(n_cells, 1.0)
    X = np.c_[np.ones_like(x), x]
    coef, *_ = np.linalg.lstsq(X, s, rcond=None)
    c = max(coef[1], 0.0)
    return np.clip(1.0 - c * x / np.maximum(s, 1e-12), floor, 1.0)


class Gate:
    """g_ij = sigmoid(a . z_i + b . u_j + c); mode 'const' (a = b = 0), 'kd' (b = 0) or 'full'."""

    def __init__(self, mode="full", lam=1e-3, max_iter=200):
        """Store the gate mode, L2 penalty lam on a and b, and the LBFGS iteration cap."""
        self.mode, self.lam, self.max_iter = mode, lam, max_iter

    def _prep(self, Z, U, fit=False):
        """Standardise Z and U (fitting the scalers when fit=True) and return them as torch tensors."""
        Z, U = Z.to_numpy(dtype=np.float64), U.to_numpy(dtype=np.float64)
        if fit:
            self.zmu, self.zsd = np.nanmean(Z, 0), np.nanstd(Z, 0) + 1e-6
            self.umu, self.usd = U.mean(0), U.std(0) + 1e-6
        Zs = np.nan_to_num((Z - self.zmu) / self.zsd)
        # K562-derived inputs carry no information when the target was not screened in K562
        no = Z[:, self.zcols.index("has_k562")] < 0.5
        for col in K562_ONLY:
            Zs[no, self.zcols.index(col)] = 0.0
        Us = (U - self.umu) / self.usd
        return torch.tensor(Zs), torch.tensor(Us)

    def _logit(self, Zt, Ut):
        """Gate logits a . z_i + b . u_j + c as an (n_knockdowns, n_readouts) tensor."""
        out = self.c.expand(Zt.shape[0], Ut.shape[0])
        if self.mode in ("kd", "full"):
            out = out + (Zt @ self.a)[:, None]
        if self.mode == "full":
            out = out + (Ut @ self.b)[None, :]
        return out

    def fit(self, A, B, R, Z, U, w=None):
        """Fit the gate parameters by weighted least squares with LBFGS.

        Args:
            A, B: (n, m) transfer and feature expert predictions (deviations).
            R: (n, m) observed deviations from the training mean.
            Z: DataFrame (n, kd features); U: DataFrame (m, readout features).
            w: optional (n,) per-knockdown weights.
        Returns:
            self.
        """
        self.zcols = list(Z.columns)
        Zt, Ut = self._prep(Z, U, fit=True)
        At, Bt, Rt = (torch.tensor(np.asarray(x, dtype=np.float64)) for x in (A, B, R))
        # pred - R = B + g D - R, so the residual is E - g D
        D, E = At - Bt, Rt - Bt
        wt = torch.tensor(np.ones(len(A)) if w is None else np.asarray(w, dtype=np.float64))
        scale = float((wt[:, None] * E ** 2).sum())
        self.a = torch.zeros(Zt.shape[1], dtype=torch.float64, requires_grad=True)
        self.b = torch.zeros(Ut.shape[1], dtype=torch.float64, requires_grad=True)
        self.c = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        params = [self.c] + ([self.a] if self.mode in ("kd", "full") else []) + ([self.b] if self.mode == "full" else [])
        opt = torch.optim.LBFGS(params, max_iter=self.max_iter, line_search_fn="strong_wolfe", tolerance_grad=1e-9)

        def closure():
            """Compute the normalised weighted loss plus penalty and its gradient for LBFGS."""
            opt.zero_grad()
            g = torch.sigmoid(self._logit(Zt, Ut))
            loss = (wt[:, None] * (E - g * D) ** 2).sum() / scale
            loss = loss + self.lam * ((self.a ** 2).sum() + (self.b ** 2).sum())
            loss.backward()
            return loss

        opt.step(closure)
        return self

    def gate(self, Z, U):
        """Gate values g as an (n_knockdowns, n_readouts) numpy array."""
        Zt, Ut = self._prep(Z, U)
        with torch.no_grad():
            return torch.sigmoid(self._logit(Zt, Ut)).numpy()

    def coefficients(self):
        """Fitted intercept and coefficients, keyed 'intercept', 'kd:<col>' and 'ro:<col>'."""
        out = {"intercept": float(self.c.detach())}
        out.update({f"kd:{n}": float(v) for n, v in zip(self.zcols, self.a.detach().numpy())})
        out.update({f"ro:{n}": float(v) for n, v in zip(RO_COLS, self.b.detach().numpy())})
        return out


def _convex(P, R, members, row_w=None):
    """Stacking weights over the named base predictions P[n], normalised to sum to one."""
    from .pooled import stack_weights
    w = stack_weights([P[n] for n in members], R, row_w)
    return w / w.sum() if w.sum() > 0 else w


GATED = {  # name: (expert B members, gate mode, noise weights, rewiring-aware inputs, base set)
    "gate_const": ("all", "const", False, False, "old"),
    "gate_kd": ("all", "kd", False, False, "old"),
    "gate_full": ("all", "full", False, False, "old"),
    "gate_full_noise": ("all", "full", True, False, "old"),
    "gate_full_noise_litfree": ("litfree", "full", True, False, "old"),
}


def gated_fold(datas, names, inner, test, tr, te, literature, variants=None, new_bases=(), gate_key="gate_full_noise"):
    """Gated variants for one outer fold, from base_predictions() output.

    variants   {model: (B members 'all'/'litfree', gate mode, noise weights, context inputs, 'old'/'new' bases)}
    new_bases  base-model names that only the 'new' base set may use
    Returns {cond: {model: test deviation}}, {cond: {model: coefficients}}, {cond: {model: mean gate per test knockdown}}.
    """
    variants = GATED if variants is None else variants
    k562 = [n for n in names if n.endswith(":k562")]
    sets = {}
    for bset in ("old", "new"):
        pool = [n for n in names if n not in k562 and (bset == "new" or n not in new_bases)]
        sets[(bset, "all")] = pool
        sets[(bset, "litfree")] = [n for n in pool if n not in literature]
    preds, coefs, gates = {}, {}, {}
    for c, d in datas.items():
        order, R, P = inner[c]
        T = test[c]
        sw = None
        if SKILL_WEIGHTS:
            from .pooled import skill_weights
            sw = skill_weights(R, d.target_readout_pos()[order])
        wa = _convex(P, R, k562, sw)
        A_in, A_te = sum(w * P[n] for w, n in zip(wa, k562)), sum(w * T[n] for w, n in zip(wa, k562))
        out, cf, gg = {"expert_k562": A_te}, {}, {}
        Ex = {}
        for key, members in sets.items():
            if not any(v[0] == key[1] and v[4] == key[0] for v in variants.values()):
                continue
            wb = _convex(P, R, members, sw)
            Ex[key] = (sum(w * P[n] for w, n in zip(wb, members)), sum(w * T[n] for w, n in zip(wb, members)))
        for key in Ex:
            out["expert_features_" + key[1] + ("" if key[0] == "old" else "_new")] = Ex[key][1]
        U = readout_features(d.readout, c, d.Y[tr[c]])
        w_noise = noise_weights(R, d.perts.n_cells_target.to_numpy()[order])
        for name, (bkey, mode, use_w, ctx, bset) in variants.items():
            B_in, B_te = Ex[(bset, bkey)]
            Z_in = knockdown_features(d.perts.iloc[order], c, A_in, B_in, ctx)
            Z_te = knockdown_features(d.perts.iloc[te[c]], c, A_te, B_te, ctx)
            gw = w_noise if use_w else None
            if sw is not None:
                gw = sw if gw is None else gw * sw
            gate = Gate(mode).fit(A_in, B_in, R, Z_in, U, gw)
            g = gate.gate(Z_te, U)
            out[name] = (B_te + g * (A_te - B_te)).astype(np.float32)
            cf[name] = gate.coefficients()
            gg[name] = g.mean(1)
        preds[c], coefs[c], gates[c] = out, cf, gg
    return preds, coefs, gates
