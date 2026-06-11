"""Data pipeline: load monomers, tokenize SELFIES, build conditioning targets.

The generator is a conditional language model over SELFIES tokens. Each
training example is a sequence ``[BOS] s1 s2 ... sN [EOS]`` paired with a
scalar conditioning value (a normalized target property — glass-transition
temperature Tg, or electronic band gap Eg).

The pipeline is property-agnostic: a raw-csv ``column`` (chosen via
``polygen.config.PropertySpec``) is mapped to an internal ``value`` column, so
swapping the conditioning property is a one-line change, not a refactor.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from . import chem

PAD, BOS, EOS, UNK = "[PAD]", "[BOS]", "[EOS]", "[UNK]"
SPECIAL_TOKENS = [PAD, BOS, EOS, UNK]
PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3


@dataclass
class Tokenizer:
    """Maps SELFIES symbols <-> integer ids, with special tokens reserved."""

    itos: list[str]

    def __post_init__(self):
        self.stoi = {s: i for i, s in enumerate(self.itos)}

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @classmethod
    def build(cls, selfies_list: list[str]) -> "Tokenizer":
        symbols = set()
        for s in selfies_list:
            symbols.update(chem.selfies_tokens(s))
        # special tokens first (fixed ids), then the SELFIES alphabet sorted
        return cls(itos=SPECIAL_TOKENS + sorted(symbols))

    def encode(self, selfies: str) -> list[int]:
        ids = [BOS_ID]
        for tok in chem.selfies_tokens(selfies):
            # unknown symbol -> [UNK]: keeps pretraining on a larger corpus
            # robust even if a symbol is absent from the labeled-set vocab.
            ids.append(self.stoi.get(tok, UNK_ID))
        ids.append(EOS_ID)
        return ids

    def decode(self, ids: list[int]) -> str:
        """Ids -> SELFIES string, dropping special tokens."""
        toks = [self.itos[i] for i in ids if i not in (PAD_ID, BOS_ID, EOS_ID, UNK_ID)]
        return "".join(toks)

    def save(self, path: str | Path):
        Path(path).write_text(json.dumps({"itos": self.itos}, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Tokenizer":
        return cls(itos=json.loads(Path(path).read_text())["itos"])


@dataclass
class PropertyStats:
    """Normalization stats (mean/std) for the scalar conditioning property."""

    mean: float
    std: float

    def normalize(self, v):
        return (v - self.mean) / self.std

    def denormalize(self, z):
        return z * self.std + self.mean

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))


def _normalize_pstar(smiles: str) -> str:
    """Normalize polymer attachment points to this repo's bare-``*`` convention.

    PI1M / p-SMILES write the attachment point as ``[*]``; the Tg set uses a
    bare ``*``. We standardize on ``*`` so ``chem`` handles both."""
    return str(smiles).replace("[*]", "*")


def load_clean_frame(csv_path: str | Path, column: str, n_star: int = 2) -> pd.DataFrame:
    """Load a labeled csv → canonical linear monomers with ``value`` + ``selfies``.

    ``column`` is the raw property column (e.g. ``tg`` or ``bandgap``); it is
    mapped to a generic ``value`` column. Rows that are not linear (``n_star``
    attachment points), duplicate, missing the property, or not SELFIES-
    encodable are dropped."""
    df = pd.read_csv(csv_path)
    if column not in df.columns:
        raise SystemExit(
            f"column '{column}' not in {csv_path} (have: {list(df.columns)})"
        )
    df["SMILES"] = df["SMILES"].map(_normalize_pstar)
    df = df[df.SMILES.str.count(r"\*") == n_star].copy()
    df = df.drop_duplicates(subset="SMILES").reset_index(drop=True)
    df["value"] = pd.to_numeric(df[column], errors="coerce")
    df = df[df["value"].notna()].reset_index(drop=True)

    selfies, keep = [], []
    for smi in df.SMILES:
        try:
            selfies.append(chem.smiles_to_selfies(smi))
            keep.append(True)
        except Exception:
            keep.append(False)
    df = df[keep].reset_index(drop=True)
    df["selfies"] = selfies
    return df[["SMILES", "value", "selfies"]]


def load_unlabeled_frame(
    csv_path: str | Path, smiles_col: str = "SMILES", n_star: int = 2, max_rows: int | None = None
) -> pd.DataFrame:
    """Load an unlabeled corpus (e.g. PI1M) for pretraining → ``SMILES`` + ``selfies``."""
    df = pd.read_csv(csv_path, nrows=max_rows)
    if smiles_col not in df.columns:
        for c in ("SMILES", "smiles", "psmiles", "PSMILES", df.columns[0]):
            if c in df.columns:
                smiles_col = c
                break
    df = df.rename(columns={smiles_col: "SMILES"})
    df["SMILES"] = df["SMILES"].map(_normalize_pstar)
    df = df[df.SMILES.str.count(r"\*") == n_star].copy()
    df = df.drop_duplicates(subset="SMILES").reset_index(drop=True)

    selfies, keep = [], []
    for smi in df.SMILES:
        try:
            selfies.append(chem.smiles_to_selfies(smi))
            keep.append(True)
        except Exception:
            keep.append(False)
    df = df[keep].reset_index(drop=True)
    df["selfies"] = selfies
    return df[["SMILES", "selfies"]]


class PolymerDataset(Dataset):
    """Padded token sequences + normalized property value, for next-token prediction."""

    def __init__(self, df: pd.DataFrame, tok: Tokenizer, stats: PropertyStats, block_size: int):
        self.tok = tok
        self.block_size = block_size
        self.stats = stats
        self.rows = []
        for _, r in df.iterrows():
            ids = tok.encode(r.selfies)
            if len(ids) <= block_size:  # keep sequences that fit the context
                self.rows.append((ids, float(r.value)))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        ids, val = self.rows[idx]
        # input = sequence[:-1], target = sequence[1:]  (shifted by one)
        x = torch.full((self.block_size,), PAD_ID, dtype=torch.long)
        y = torch.full((self.block_size,), PAD_ID, dtype=torch.long)
        seq = torch.tensor(ids, dtype=torch.long)
        x[: len(seq) - 1] = seq[:-1]
        y[: len(seq) - 1] = seq[1:]
        cond = torch.tensor([self.stats.normalize(val)], dtype=torch.float32)
        return x, y, cond


def split_frame(df: pd.DataFrame, seed: int = 42, fracs=(0.8, 0.1, 0.1)):
    """Deterministic train/val/test split."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    n1 = int(fracs[0] * len(df))
    n2 = int((fracs[0] + fracs[1]) * len(df))
    return (
        df.iloc[idx[:n1]].reset_index(drop=True),
        df.iloc[idx[n1:n2]].reset_index(drop=True),
        df.iloc[idx[n2:]].reset_index(drop=True),
    )
