"""Make the ``polygen`` package importable when running scripts directly,
and define shared artifact paths."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"
ART = ROOT / "artifacts"
ART.mkdir(exist_ok=True)


def art_for(key: str) -> Path:
    """Per-property artifact directory, e.g. artifacts/tg/ or artifacts/bandgap/."""
    d = ART / key
    d.mkdir(parents=True, exist_ok=True)
    return d
