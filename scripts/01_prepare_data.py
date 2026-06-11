"""Step 1: clean the raw csv, split, build the tokenizer + property stats.

    python 01_prepare_data.py --property tg
    python 01_prepare_data.py --property bandgap --vocab-corpus data/pi1m.csv --vocab-corpus-rows 200000

``--vocab-corpus`` extends the tokenizer with SELFIES symbols from an unlabeled
corpus (e.g. PI1M) so that later PRETRAINING on that corpus is not bottlenecked
by the small labeled-set vocabulary.
"""

import argparse

import _bootstrap as B

from polygen.config import get_property
from polygen.data import (
    Tokenizer,
    PropertyStats,
    load_clean_frame,
    load_unlabeled_frame,
    split_frame,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--property", default="tg")
    p.add_argument("--raw", default=None, help="override raw csv path")
    p.add_argument("--vocab-corpus", default=None, help="unlabeled csv to extend the tokenizer vocab")
    p.add_argument("--vocab-corpus-rows", type=int, default=200_000)
    args = p.parse_args()

    spec = get_property(args.property)
    raw = args.raw or (B.DATA / f"{spec.key}_raw.csv")
    df = load_clean_frame(raw, spec.column)
    print(f"[{spec.symbol}] clean monomers: {len(df)}")

    train, val, test = split_frame(df)
    print(f"split: train {len(train)} | val {len(val)} | test {len(test)}")

    vocab_selfies = train.selfies.tolist()
    if args.vocab_corpus:
        extra = load_unlabeled_frame(args.vocab_corpus, max_rows=args.vocab_corpus_rows)
        vocab_selfies = vocab_selfies + extra.selfies.tolist()
        print(f"vocab extended with {len(extra)} corpus monomers from {args.vocab_corpus}")
    tok = Tokenizer.build(vocab_selfies)

    stats = PropertyStats(mean=float(train.value.mean()), std=float(train.value.std()))
    print(f"vocab {tok.vocab_size} | {spec.symbol} mean {stats.mean:.2f} std {stats.std:.2f} {spec.unit}")

    art = B.art_for(spec.key)
    for name, frame in [("train", train), ("val", val), ("test", test)]:
        frame.to_csv(art / f"{name}.csv", index=False)
    tok.save(art / "tokenizer.json")
    stats.save(art / "stats.json")
    print(f"artifacts -> {art}")


if __name__ == "__main__":
    main()
