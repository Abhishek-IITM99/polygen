"""Step 4: generate at several target values and report the full metric suite.

    python 04_generate_and_evaluate.py --property tg --targets 0 100 200 300 --n 300
    python 04_generate_and_evaluate.py --property bandgap --n 300

The headline (internal) result is *property targeting*: as the requested value
rises, does the surrogate-predicted value of the generations rise to match?
This is the fast in-loop check — the paper's validation of record is independent
DFT on the generated candidates (the ``candidates_for_dft.csv`` export).
"""

import argparse
import json

import _bootstrap as B
import pandas as pd
import torch

from polygen import chem
from polygen.config import get_property
from polygen.data import Tokenizer, PropertyStats
from polygen.model import ConditionalGPT, GPTConfig
from polygen.generate import sample_monomers
from polygen.predictor import PropertyPredictor
from polygen.evaluate import basic_metrics, internal_diversity, property_targeting


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--property", default="tg")
    p.add_argument("--n", type=int, default=300, help="samples per target")
    p.add_argument("--targets", type=float, nargs="+", default=None)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=None)
    args = p.parse_args()

    spec = get_property(args.property)
    art = B.art_for(spec.key)
    targets = args.targets if args.targets is not None else list(spec.default_targets)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer.load(art / "tokenizer.json")
    stats = PropertyStats.load(art / "stats.json")
    predictor = PropertyPredictor.load(art / "predictor.joblib")

    blob = torch.load(art / "generator.pt", map_location=device)
    cfg = GPTConfig(**blob["cfg"])
    model = ConditionalGPT(cfg)
    model.load_state_dict(blob["state_dict"])
    model.to(device)

    train = pd.read_csv(art / "train.csv")
    train_canon = {chem.canonical_smiles(s) for s in train.SMILES}
    train_canon.discard(None)

    report = []
    candidates = []  # exported for independent DFT validation (the prof's side)
    for tgt in targets:
        gen = sample_monomers(
            model, tok, stats, target_value=tgt, n=args.n,
            temperature=args.temperature, top_k=args.top_k, device=device,
        )
        m = basic_metrics(gen, train_canon)
        div = internal_diversity(m["valid_smiles"])
        prop = property_targeting(predictor, m["valid_smiles"], tgt)
        report.append({
            "target": tgt,
            "validity": round(m["validity"], 3),
            "uniqueness": round(m["uniqueness"], 3),
            "novelty": round(m["novelty"], 3),
            "diversity": round(div, 3),
            "achieved_mean": round(prop["pred_mean"], 2) if prop["pred_mean"] is not None else None,
            "achieved_std": round(prop["pred_std"], 2) if prop["pred_std"] is not None else None,
            "mae_to_target": round(prop["mae_to_target"], 2) if prop["mae_to_target"] is not None else None,
        })
        # novel candidates near the target (by surrogate) -> hand these to DFT
        preds, mask = predictor.predict(m["unique_canonical"])
        for smi, pv in zip([s for s, ok in zip(m["unique_canonical"], mask) if ok], preds):
            if smi not in train_canon:
                candidates.append({"target": tgt, "smiles": smi, "surrogate_pred": round(float(pv), 3)})

    df = pd.DataFrame(report)
    print(f"\n=== Conditional generation report [{spec.symbol} in {spec.unit}] ===")
    print(df.to_string(index=False))

    ok = df.dropna(subset=["achieved_mean"])
    if len(ok) >= 2:
        corr = ok["target"].corr(ok["achieved_mean"])
        print(f"\nrequested vs achieved {spec.symbol} correlation: {corr:.3f}  (1.0 = perfect control)")
        print("NOTE: surrogate-based; confirm on novel molecules with independent DFT.")

    df.to_csv(art / "generation_report.csv", index=False)
    pd.DataFrame(candidates).to_csv(art / "candidates_for_dft.csv", index=False)
    (art / "generation_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nsaved report + {len(candidates)} DFT candidates -> {art}")


if __name__ == "__main__":
    main()
