"""scGPT whole-human (33M cells) gene embeddings without the scgpt package.

The scgpt package pins old torch/flash-attn versions that do not build on Apple
silicon, so this re-implements the inference path of scgpt.model.TransformerModel
for the released checkpoint (args.json: 12 layers, 8 heads, 512-d, post-norm,
continuous value encoding of 51 expression bins, generative pretraining):

    gene token -> Embedding -> LayerNorm                       (GeneEncoder)
    binned value -> Linear(1,512) -> ReLU -> Linear -> LayerNorm (ContinuousValueEncoder)
    sum -> 12 x post-norm TransformerEncoderLayer (fused Wqkv, ReLU FFN)
    -> ExprDecoder MLP predicts each gene's (masked) expression bin

Two kinds of gene features are produced:
  token       the learned gene embedding (GeneEncoder output); context-free
  contextual  transformer outputs when the model reads a T cell expression profile,
              so the embedding reflects the gene's role in that condition
"""
import json

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

N_BINS = 51
MASK_VALUE = -1.0
MAX_SEQ_LEN = 1200


class _Layer(nn.Module):
    """Post-norm transformer encoder layer with fused QKV projection and a ReLU feed-forward block."""

    def __init__(self, d, nhead, d_hid):
        """Create the attention and feed-forward weights for model width d and FFN width d_hid."""
        super().__init__()
        self.nhead = nhead
        self.Wqkv = nn.Linear(d, 3 * d)
        self.out_proj = nn.Linear(d, d)
        self.linear1, self.linear2 = nn.Linear(d, d_hid), nn.Linear(d_hid, d)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, x, key_padding_mask=None):
        """Apply one layer to x of shape (batch, seq, d); key_padding_mask is True at padded positions."""
        b, n, d = x.shape
        qkv = self.Wqkv(x).view(b, n, 3, self.nhead, d // self.nhead)
        q, k, v = qkv.unbind(2)  # (b, n, h, dh)
        # SDPA boolean masks mark positions that may be attended, so invert the padding mask
        mask = None if key_padding_mask is None else ~key_padding_mask[:, None, None, :]
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                           attn_mask=mask)
        x = self.norm1(x + self.out_proj(a.transpose(1, 2).reshape(b, n, d)))
        return self.norm2(x + self.linear2(F.relu(self.linear1(x))))


class ScGPT(nn.Module):
    """Inference-only re-implementation of the scGPT TransformerModel with its expression decoder."""

    def __init__(self, n_tokens, d=512, nhead=8, d_hid=512, nlayers=12):
        """Build gene and value encoders, nlayers transformer layers and the expression decoder."""
        super().__init__()
        self.embedding = nn.Embedding(n_tokens, d)
        self.enc_norm = nn.LayerNorm(d)
        self.v1, self.v2, self.v_norm = nn.Linear(1, d), nn.Linear(d, d), nn.LayerNorm(d)
        self.layers = nn.ModuleList([_Layer(d, nhead, d_hid) for _ in range(nlayers)])
        self.dec = nn.Sequential(nn.Linear(d, d), nn.LeakyReLU(), nn.Linear(d, d), nn.LeakyReLU(),
                                 nn.Linear(d, 1))

    def gene_tokens(self, ids):
        """Context-free gene embeddings (GeneEncoder output) for token ids."""
        return self.enc_norm(self.embedding(ids))

    def forward(self, ids, values, key_padding_mask=None):
        """Encode a batch of gene sequences.

        Args:
            ids: (batch, seq) gene token ids.
            values: (batch, seq) binned expression values (MASK_VALUE for masked genes).
            key_padding_mask: optional (batch, seq) bool, True at padded positions.
        Returns:
            (hidden states (batch, seq, d), predicted expression bins (batch, seq)).
        """
        v = values.clamp(max=512)[..., None]
        x = self.gene_tokens(ids) + self.v_norm(self.v2(F.relu(self.v1(v))))
        for layer in self.layers:
            x = layer(x, key_padding_mask)
        return x, self.dec(x).squeeze(-1)


def load_scgpt(model_dir, device="cpu"):
    """Load the released scGPT checkpoint from model_dir into ScGPT.

    Renames the original state-dict keys to this module's names. Returns (model in eval mode, vocab dict).
    """
    args = json.load(open(model_dir / "args.json"))
    vocab = json.load(open(model_dir / "vocab.json"))
    sd = torch.load(model_dir / "best_model.pt", map_location="cpu", weights_only=False)
    rename = {"encoder.embedding.weight": "embedding.weight", "encoder.enc_norm.weight": "enc_norm.weight",
              "encoder.enc_norm.bias": "enc_norm.bias",
              "value_encoder.linear1.weight": "v1.weight", "value_encoder.linear1.bias": "v1.bias",
              "value_encoder.linear2.weight": "v2.weight", "value_encoder.linear2.bias": "v2.bias",
              "value_encoder.norm.weight": "v_norm.weight", "value_encoder.norm.bias": "v_norm.bias"}
    new = {}
    for k, v in sd.items():
        if k in rename:
            new[rename[k]] = v
        elif k.startswith("transformer_encoder.layers."):
            new[k.replace("transformer_encoder.layers.", "layers.").replace("self_attn.", "")] = v
        elif k.startswith("decoder.fc."):
            new["dec." + k[len("decoder.fc."):]] = v
    model = ScGPT(len(vocab), args["embsize"], args["nheads"], args["d_hid"], args["nlayers"])
    model.load_state_dict(new, strict=True)
    return model.to(device).eval(), vocab


def bin_values(x, n_bins=N_BINS):
    """scGPT binning: non-zero values -> quantile bins 1..n_bins-1, zeros stay 0."""
    out = np.zeros_like(x, dtype=np.float32)
    nz = x > 0
    edges = np.quantile(x[nz], np.linspace(0, 1, n_bins - 1))
    out[nz] = np.digitize(x[nz], edges)
    return out


@torch.no_grad()
def masked_value_r(model, cls_id, ids, bins, n_trials=10, frac=0.25, seed=0):
    """Sanity check: Pearson r between true and predicted bins of masked genes."""
    rng = np.random.default_rng(seed)
    dev = next(model.parameters()).device
    true, pred = [], []
    for _ in range(n_trials):
        pick = rng.choice(len(ids), min(MAX_SEQ_LEN - 1, len(ids)), replace=False)
        g = np.r_[cls_id, ids[pick]]
        v = np.r_[0.0, bins[pick]].astype(np.float32)
        m = np.r_[False, rng.random(len(pick)) < frac]
        vin = v.copy(); vin[m] = MASK_VALUE  # position 0 is the CLS token and is never masked
        _, out = model(torch.tensor(g)[None].to(dev), torch.tensor(vin)[None].to(dev))
        true.append(v[m]); pred.append(out[0].cpu().numpy()[m])
    return float(np.corrcoef(np.concatenate(true), np.concatenate(pred))[0, 1])


@torch.no_grad()
def contextual_embeddings(model, cls_id, ids, bins, n_reps=8, seed=0):
    """Average transformer output per gene over random 1,199-gene contexts.

    Every expressed gene appears once per repetition; with n_reps repetitions each
    gene is embedded in n_reps different random contexts and the outputs averaged.
    """
    rng = np.random.default_rng(seed)
    dev = next(model.parameters()).device
    d = model.embedding.embedding_dim
    acc = np.zeros((len(ids), d), dtype=np.float64)
    chunk = MAX_SEQ_LEN - 1
    for _ in range(n_reps):
        order = rng.permutation(len(ids))
        for s in range(0, len(ids), chunk):
            pick = order[s : s + chunk]
            g = torch.tensor(np.r_[cls_id, ids[pick]])[None].to(dev)
            v = torch.tensor(np.r_[0.0, bins[pick]].astype(np.float32))[None].to(dev)
            h, _ = model(g, v)
            acc[pick] += h[0, 1:].float().cpu().numpy()
    return (acc / n_reps).astype(np.float32)
