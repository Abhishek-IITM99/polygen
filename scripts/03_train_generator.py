"""Step 3: train the conditional SELFIES generator.

    # plain conditional training (Tg demo)
    python 03_train_generator.py --property tg --epochs 30

    # pretrain on PI1M, then condition on the labeled band-gap set
    python 03_train_generator.py --property bandgap \
        --pretrain-csv data/pi1m.csv --pretrain-epochs 3 --epochs 60

Pretraining is unconditional: every sequence is conditioned on the dataset mean
(normalized 0), so the model first learns valid polymer 'grammar', then
specializes to the property during conditional training. (Build the tokenizer
with ``01_prepare_data.py --vocab-corpus`` so PI1M symbols are in-vocab.)
"""

import argparse
import json

import _bootstrap as B
import pandas as pd
import torch

from polygen.config import get_property
from polygen.data import PolymerDataset, Tokenizer, PropertyStats, load_unlabeled_frame
from polygen.model import ConditionalGPT, GPTConfig
from polygen.train import train_generator


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--property", default="tg")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--block-size", type=int, default=160)
    p.add_argument("--n-embd", type=int, default=128)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--pretrain-csv", default=None, help="unlabeled corpus (e.g. PI1M) for pretraining")
    p.add_argument("--pretrain-epochs", type=int, default=1)
    p.add_argument("--pretrain-max-rows", type=int, default=None)
    args = p.parse_args()

    spec = get_property(args.property)
    art = B.art_for(spec.key)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1337)

    tok = Tokenizer.load(art / "tokenizer.json")
    stats = PropertyStats.load(art / "stats.json")
    cfg = GPTConfig(
        vocab_size=tok.vocab_size,
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
    )
    model = ConditionalGPT(cfg)
    print(f"device {device} | model params {model.num_params() / 1e6:.2f}M")

    # ---- optional unconditional pretraining on a large unlabeled corpus -------
    if args.pretrain_csv:
        pre = load_unlabeled_frame(args.pretrain_csv, max_rows=args.pretrain_max_rows)
        pre["value"] = stats.mean  # condition on the mean => normalized 0
        pre_ds = PolymerDataset(pre, tok, stats, args.block_size)
        print(f"[pretrain] {len(pre_ds)} unlabeled seqs from {args.pretrain_csv}")
        pre_hist, _ = train_generator(
            model, pre_ds, pre_ds,
            epochs=args.pretrain_epochs, batch_size=args.batch_size, lr=args.lr, device=device,
        )
        (art / "pretrain_history.json").write_text(json.dumps(pre_hist, indent=2))
        torch.save({"state_dict": model.state_dict(), "cfg": cfg.__dict__}, art / "generator_pretrained.pt")

    # ---- conditional training on the labeled set ------------------------------
    train = pd.read_csv(art / "train.csv")
    val = pd.read_csv(art / "val.csv")
    train_ds = PolymerDataset(train, tok, stats, args.block_size)
    val_ds = PolymerDataset(val, tok, stats, args.block_size)
    print(f"[conditional] train seqs {len(train_ds)} | val seqs {len(val_ds)}")

    history, best_val = train_generator(
        model, train_ds, val_ds,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, device=device,
    )
    print(f"best val loss: {best_val:.4f}")

    torch.save({"state_dict": model.state_dict(), "cfg": cfg.__dict__}, art / "generator.pt")
    (art / "train_history.json").write_text(json.dumps(history, indent=2))
    print(f"saved generator -> {art / 'generator.pt'}")


if __name__ == "__main__":
    main()
