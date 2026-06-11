"""Property configuration — makes the whole pipeline property-agnostic.

The generator conditions on a single scalar property. Which property (and the
raw-csv column it lives in, its symbol, units, and sensible default generation
targets) is selected here. Tg is the demonstrated example; ``bandgap`` is the
target of the inverse-design study (clean per-molecule DFT validation).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PropertySpec:
    key: str                      # short id: artifact subdir + --property value
    column: str                   # column name in the raw csv
    name: str                     # human-readable name
    symbol: str                   # e.g. "Tg", "Eg"
    unit: str                     # e.g. "C", "eV"
    default_targets: tuple        # default generation targets for step 04


TG = PropertySpec(
    key="tg",
    column="tg",
    name="glass-transition temperature",
    symbol="Tg",
    unit="C",
    default_targets=(0.0, 100.0, 200.0, 300.0),
)

# Electronic band gap — the inverse-design target. Conditioning labels come
# from the Polymer Genome / Khazana DFT set (GGA/HSE06 gap); generated
# candidates are validated by re-running the SAME DFT protocol.
BANDGAP = PropertySpec(
    key="bandgap",
    column="bandgap",
    name="electronic band gap",
    symbol="Eg",
    unit="eV",
    default_targets=(1.0, 2.0, 3.0, 4.0, 5.0),
)

PROPERTIES = {p.key: p for p in (TG, BANDGAP)}


def get_property(key: str) -> PropertySpec:
    if key not in PROPERTIES:
        raise SystemExit(f"unknown --property '{key}'; choose from {sorted(PROPERTIES)}")
    return PROPERTIES[key]
