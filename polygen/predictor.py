"""Property surrogate model.

A fast, well-understood cheminformatics baseline: Morgan fingerprints fed to
gradient-boosted trees. We use it for two things:
  1. As a *fast internal screen* — predict the property of generated monomers
     so we can (cheaply) measure whether conditional generation hits the
     requested value, BEFORE spending DFT on the promising ones.
  2. As a sanity check that the dataset carries a learnable structure->property
     signal.

It is deliberately NOT a neural net: it trains in seconds on CPU, has no
hyperparameter mystery, and every interviewer-level question about it has a
clean answer. NOTE: the surrogate is *not* the validation of record — for the
paper, generated candidates are validated by independent DFT (see README).
"""

from __future__ import annotations

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import mean_absolute_error, r2_score

from . import chem


def featurize(smiles_list, n_bits: int = 2048):
    """Return (X, mask) where X is the fingerprint matrix for parseable SMILES
    and mask marks which inputs were usable."""
    feats, mask = [], []
    for smi in smiles_list:
        fp = chem.morgan_fingerprint(smi, n_bits=n_bits)
        if fp is None:
            mask.append(False)
        else:
            feats.append(fp)
            mask.append(True)
    X = np.array(feats, dtype=np.float32) if feats else np.empty((0, n_bits), np.float32)
    return X, np.array(mask)


class PropertyPredictor:
    """Morgan-FP + gradient-boosted-trees regressor for the conditioning property."""

    def __init__(self, n_bits: int = 2048, random_state: int = 42):
        self.n_bits = n_bits
        self.model = HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.08, max_depth=None, random_state=random_state
        )

    def fit(self, smiles_list, values):
        X, mask = featurize(smiles_list, self.n_bits)
        y = np.asarray(values, dtype=np.float32)[mask]
        self.model.fit(X, y)
        return self

    def cross_validate(self, smiles_list, values, cv: int = 5) -> dict:
        """Honest out-of-fold performance estimate."""
        X, mask = featurize(smiles_list, self.n_bits)
        y = np.asarray(values, dtype=np.float32)[mask]
        pred = cross_val_predict(self.model, X, y, cv=cv)
        return {
            "mae": float(mean_absolute_error(y, pred)),
            "r2": float(r2_score(y, pred)),
            "n": int(len(y)),
        }

    def predict(self, smiles_list):
        """Predict the property; returns (preds, mask) so callers know which were valid."""
        X, mask = featurize(smiles_list, self.n_bits)
        if len(X) == 0:
            return np.array([]), mask
        return self.model.predict(X), mask

    def save(self, path):
        joblib.dump({"model": self.model, "n_bits": self.n_bits}, path)

    @classmethod
    def load(cls, path):
        blob = joblib.load(path)
        obj = cls(n_bits=blob["n_bits"])
        obj.model = blob["model"]
        return obj
