"""ESM C 600M protein embeddings, loaded from the original 2024-12 weight file.

esm >= 3.4 reorganised the ESMC module tree (fused Transformer-Engine-style names)
and expects a Hub snapshot with a populated config.json, which the published
biohub/esmc-600m-2024-12 repo does not have. The original checkpoint maps onto the
new tree one-to-one, so we rename the keys and load it directly.
"""
import numpy as np
import torch
from esm.models.esmc.config import EsmcConfig
from esm.models.esmc.model import EsmcForMaskedLM
from esm.tokenization import get_esmc_model_tokenizers

ESMC_600M = dict(vocab_size=64, hidden_size=1152, num_attention_heads=18, num_hidden_layers=36)
MAX_LEN = 2048  # residues; longer proteins are embedded in overlapping windows

_BLOCK_RENAME = {
    "attn.layernorm_qkv.0.weight": "attn.layernorm_qkv.layer_norm_weight",
    "attn.layernorm_qkv.0.bias": "attn.layernorm_qkv.layer_norm_bias",
    "attn.layernorm_qkv.1.weight": "attn.layernorm_qkv.weight",
    "ffn.0.weight": "ffn.layer_norm_weight",
    "ffn.0.bias": "ffn.layer_norm_bias",
    "ffn.1.weight": "ffn.fc1_weight",
    "ffn.3.weight": "ffn.fc2_weight",
}


def convert_legacy_state_dict(sd):
    """Original ESMC checkpoint keys -> esm>=3.4 EsmcForMaskedLM keys."""
    out = {}
    for k, v in sd.items():
        if k.startswith("sequence_head."):
            out["lm_head." + k[len("sequence_head."):]] = v
            continue
        if k.startswith("transformer.blocks."):
            _, _, idx, leaf = k.split(".", 3)
            leaf = _BLOCK_RENAME.get(leaf, leaf)
            k = f"transformer.blocks.{idx}.{leaf}"
        out["esmc." + k] = v
    return out


def load_esmc(weights_path, device="cpu"):
    """Build ESM C 600M and load the legacy checkpoint at weights_path.

    Rotary buffers may be missing (they are recomputed); any other mismatch raises RuntimeError.
    Returns (model in eval mode, tokenizer).
    """
    model = EsmcForMaskedLM(EsmcConfig(**ESMC_600M, attn_implementation="sdpa"))
    sd = convert_legacy_state_dict(torch.load(weights_path, map_location="cpu"))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if "rotary" not in k and "inv_freq" not in k]
    if missing or unexpected:
        raise RuntimeError(f"ESM C weight mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    return model.to(device).eval(), get_esmc_model_tokenizers()


@torch.no_grad()
def masked_lm_accuracy(model, tokenizer, sequences, frac=0.15, seed=0):
    """Sanity check: fraction of masked residues the model recovers (random ~5%)."""
    g = torch.Generator().manual_seed(seed)
    dev = next(model.parameters()).device
    hits = total = 0
    for s in sequences:
        ids = torch.tensor(tokenizer.encode(s[: MAX_LEN]))[None]
        pos = torch.rand(ids.shape[1], generator=g) < frac
        pos[0] = pos[-1] = False  # never mask BOS/EOS
        inp = ids.clone()
        inp[0, pos] = tokenizer.mask_token_id
        logits = model(input_ids=inp.to(dev)).logits[0].cpu()
        hits += (logits[pos].argmax(-1) == ids[0, pos]).sum().item()
        total += pos.sum().item()
    return hits / total


@torch.no_grad()
def embed_sequence(model, tokenizer, seq, layers=(-1,)):
    """Mean-pooled residue embedding (BOS/EOS excluded) for the requested layers.

    Layer indices follow the hidden-state convention (0 = token embedding, i = output
    of block i-1, -1 = final normalised output). Intermediate layers are captured
    with forward hooks instead of output_hidden_states=True, which would keep all 37
    layers in memory and runs out of MPS memory on 2,048-residue windows.
    Proteins longer than MAX_LEN are split into windows with 50% overlap and the
    per-residue embeddings are averaged before pooling.
    """
    dev = next(model.parameters()).device
    blocks = model.esmc.transformer.blocks
    captured, hooks = {}, []
    for l in layers:
        if l != -1:
            hooks.append(blocks[l - 1].register_forward_hook(
                lambda mod, i, o, l=l: captured.__setitem__(l, o[0] if isinstance(o, tuple) else o)))
    step = MAX_LEN // 2
    # window starts every MAX_LEN // 2 residues so consecutive windows overlap by half
    starts = [0] if len(seq) <= MAX_LEN else list(range(0, len(seq) - step, step))
    acc = {l: torch.zeros(len(seq), model.config.hidden_size) for l in layers}
    cnt = torch.zeros(len(seq), 1)
    try:
        for s in starts:
            chunk = seq[s : s + MAX_LEN]
            ids = torch.tensor(tokenizer.encode(chunk))[None].to(dev)
            out = model.esmc(input_ids=ids)
            for l in layers:
                h = out.last_hidden_state if l == -1 else captured[l]
                acc[l][s : s + len(chunk)] += h[0, 1:-1].float().cpu()
            cnt[s : s + len(chunk)] += 1
            del out
            captured.clear()
            if dev.type == "mps" and len(starts) > 1:
                torch.mps.empty_cache()
    finally:
        for h in hooks:
            h.remove()
    return {l: (acc[l] / cnt).mean(0).numpy() for l in layers}
