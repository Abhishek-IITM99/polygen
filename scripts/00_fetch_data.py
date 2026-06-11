"""Step 0 (optional): fetch public datasets.

PI1M  — ~1M unlabeled polymer SMILES, used for unconditional PRETRAINING of the
        generator (learn polymer 'grammar' before conditioning on a small
        labeled set). Ma & Luo, JCIM 2020. Academic use only.

Band gap (the conditioning labels) — the Polymer Genome / Khazana DFT dataset
        (Huan et al., Sci. Data 2016; ~1k polymers with GGA & HSE06 band gaps)
        is NOT a single click-through CSV. Download it from
        http://khazana.uconn.edu/  (or use the group's in-house DFT set) and
        save it as  data/bandgap_raw.csv  with columns:

            SMILES,bandgap

        (SMILES = repeat unit with two '*' attachment points; bandgap in eV.)

Usage:
    python 00_fetch_data.py --pi1m                 # full ~1M corpus
    python 00_fetch_data.py --pi1m --max-rows 5000 # small sample (smoke test)
"""

import argparse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

# PI1M_v2 also carries synthetic-accessibility (SA) scores — useful later for
# a synthesizability screen on generated candidates.
PI1M_URL = "https://raw.githubusercontent.com/RUIMINMA1996/PI1M/master/PI1M_v2.csv"


def fetch_pi1m(max_rows: int | None = None) -> Path:
    out = DATA / "pi1m.csv"
    print(f"downloading PI1M -> {out}")
    if max_rows is None:
        urllib.request.urlretrieve(PI1M_URL, out)
    else:
        # stream and stop early so a smoke test doesn't pull the full file
        with urllib.request.urlopen(PI1M_URL) as resp, open(out, "wb") as f:
            for i, line in enumerate(resp):
                f.write(line)
                if i > max_rows:  # +1 for the header
                    break
    n = sum(1 for _ in open(out, encoding="utf-8")) - 1
    print(f"done: {n} rows in {out}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pi1m", action="store_true", help="download the PI1M pretraining corpus")
    p.add_argument("--max-rows", type=int, default=None, help="cap rows (for a quick sample)")
    args = p.parse_args()
    if args.pi1m:
        fetch_pi1m(args.max_rows)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
