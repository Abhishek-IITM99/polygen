"""Generation metrics, including property-targeting accuracy (the headline)."""

from __future__ import annotations

import numpy as np

from . import chem


def basic_metrics(generated_smiles: list[str], train_canonical: set[str], n_star: int = 2) -> dict:
    """Validity / uniqueness / novelty over a batch of generated SMILES."""
    n = len(generated_smiles)
    valid = [s for s in generated_smiles if s and chem.is_valid_polymer(s, n_star)]
    canon = [chem.canonical_smiles(s) for s in valid]
    canon = [c for c in canon if c is not None]
    unique = set(canon)
    novel = unique - train_canonical
    return {
        "n_generated": n,
        "validity": len(valid) / n if n else 0.0,
        "uniqueness": len(unique) / len(canon) if canon else 0.0,  # among valid
        "novelty": len(novel) / len(unique) if unique else 0.0,    # among unique
        "valid_smiles": valid,
        "unique_canonical": list(unique),
    }


def internal_diversity(smiles: list[str], sample: int = 200, seed: int = 0) -> float:
    """Mean pairwise Tanimoto *distance* (1 - similarity); higher = more diverse."""
    rng = np.random.default_rng(seed)
    pool = list({s for s in smiles if s})
    if len(pool) < 2:
        return 0.0
    if len(pool) > sample:
        pool = [pool[i] for i in rng.choice(len(pool), sample, replace=False)]
    dists = []
    for i in range(len(pool)):
        for j in range(i + 1, len(pool)):
            dists.append(1.0 - chem.tanimoto(pool[i], pool[j]))
    return float(np.mean(dists)) if dists else 0.0


def property_targeting(predictor, valid_smiles: list[str], target_value: float) -> dict:
    """How close are generated monomers to the requested property value, per the
    surrogate? (Fast internal screen — DFT is the validation of record.)"""
    if not valid_smiles:
        return {"n": 0, "pred_mean": None, "pred_std": None, "mae_to_target": None}
    preds, mask = predictor.predict(valid_smiles)
    if len(preds) == 0:
        return {"n": 0, "pred_mean": None, "pred_std": None, "mae_to_target": None}
    return {
        "n": int(len(preds)),
        "pred_mean": float(np.mean(preds)),
        "pred_std": float(np.std(preds)),
        "mae_to_target": float(np.mean(np.abs(preds - target_value))),
    }
