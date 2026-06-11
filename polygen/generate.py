"""Conditional sampling: turn a target property value into candidate monomers."""

from __future__ import annotations

import torch

from . import chem
from .data import Tokenizer, PropertyStats
from .model import ConditionalGPT


def sample_monomers(
    model: ConditionalGPT,
    tok: Tokenizer,
    stats: PropertyStats,
    target_value: float,
    n: int = 200,
    temperature: float = 1.0,
    top_k: int | None = None,
    batch_size: int = 128,
    device: str = "cpu",
) -> list[str]:
    """Generate ``n`` SELFIES at ``target_value`` and decode to polymer SMILES.

    Returns *all* decoded SMILES (including invalid ones); filtering/dedup is
    the caller's job so that validity can be measured honestly.
    """
    model.to(device)
    z = stats.normalize(float(target_value))
    smiles_out = []
    remaining = n
    while remaining > 0:
        b = min(batch_size, remaining)
        cond = torch.full((b, 1), z, dtype=torch.float32, device=device)
        seqs = model.generate(
            cond, max_new_tokens=model.cfg.block_size, temperature=temperature, top_k=top_k
        )
        for ids in seqs:
            selfies = tok.decode(ids)
            try:
                smiles_out.append(chem.selfies_to_smiles(selfies))
            except Exception:
                smiles_out.append("")  # decoding failed -> counts as invalid
        remaining -= b
    return smiles_out
