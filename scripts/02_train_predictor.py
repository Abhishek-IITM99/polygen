"""Step 2: train the property surrogate (Morgan FP + gradient-boosted trees).

    python 02_train_predictor.py --property tg
"""

import argparse
import json

import _bootstrap as B
import numpy as np
import pandas as pd

from polygen.config import get_property
from polygen.predictor import PropertyPredictor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--property", default="tg")
    args = p.parse_args()
    spec = get_property(args.property)
    art = B.art_for(spec.key)

    train = pd.read_csv(art / "train.csv")
    test = pd.read_csv(art / "test.csv")

    predictor = PropertyPredictor()
    cv = predictor.cross_validate(train.SMILES.tolist(), train.value.tolist())
    print(f"5-fold CV on train: MAE {cv['mae']:.2f} {spec.unit} | R2 {cv['r2']:.3f} | n {cv['n']}")

    predictor.fit(train.SMILES.tolist(), train.value.tolist())

    preds, mask = predictor.predict(test.SMILES.tolist())
    y = test.value.to_numpy()[mask]
    test_mae = float(np.mean(np.abs(preds - y)))
    ss_res = float(np.sum((y - preds) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    test_r2 = 1 - ss_res / ss_tot
    print(f"held-out test: MAE {test_mae:.2f} {spec.unit} | R2 {test_r2:.3f} | n {len(y)}")

    predictor.save(art / "predictor.joblib")
    (art / "predictor_metrics.json").write_text(
        json.dumps({"cv": cv, "test_mae": test_mae, "test_r2": test_r2}, indent=2)
    )
    print(f"saved predictor -> {art / 'predictor.joblib'}")


if __name__ == "__main__":
    main()
