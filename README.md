# polygen — property-conditioned generation of polymer repeat units

Generate candidate **polymer repeat units** (monomer SMILES) for a **requested
target property**, using a small conditional Transformer over SELFIES — and
**validate the generations with independent first-principles DFT**, not a
co-trained surrogate.

The research goal of this repository is **inverse design conditioned on the
electronic band gap (Eg)** — a property that DFT computes cleanly per molecule,
so every generated candidate can be checked by re-running the *same* DFT
protocol that produced the training labels. The pipeline is property-agnostic;
the **glass-transition temperature (Tg)** track is included as a fully working
demonstration of the conditioning machinery.

> This extends the unconditional SELFIES/transformer study in *"AI-Generated
> Macromolecules"* (Karmakar, Balaji & Patra, IIT Madras, 2025) from
> **unconditional** generation to **property-targeted inverse design with a
> first-principles validation loop.**

---

## Status

| Track | State |
|---|---|
| Conditional generator + full metric suite | ✅ working |
| **Tg** demonstration (data → predictor → generator → eval) | ✅ runs end-to-end (provide `data/tg_raw.csv`) |
| Property-agnostic config, PI1M pretraining hook, DFT-candidate export | ✅ in place |
| **Band-gap** conditioning labels (Polymer Genome / Khazana) | ⛏️ data ingest documented; drop in `data/bandgap_raw.csv` |
| **DFT validation** of generated candidates | 🤝 collaboration (see *Roadmap*) — the contribution of record |

## Why band gap (the DFT-validatable property)

Validating **Tg** requires simulating an amorphous polymer bulk (slow-cooled MD;
cooling-rate and finite-size dependent) — slow and contestable. The **electronic
band gap** is the opposite: a well-defined, reproducible, *per-molecule* DFT
observable, already tabulated (GGA **and** HSE06) in the Polymer Genome / Khazana
DFT dataset. So "validate with DFT" simply means **re-running the same HSE06
protocol on the generated monomers** and comparing to the requested value. Strong
application pull, too: low-gap conjugated polymers for organic electronics / OPV.

## Method

| Component | Choice | Why |
|---|---|---|
| Representation | **SELFIES** (polymer `*` handled by `*`↔`[Lr]`, 100% round-trip) | every string decodes to a valid molecule, so the story moves to **novelty** and **property control** |
| Generator | decoder-only Transformer, from scratch (~1 M params, CPU-friendly) | small data, every line explainable, no black box |
| Conditioning | scalar property → MLP → vector **added to every token embedding** (FiLM-style) | whole sequence sees the property; simplest mechanism that works |
| Pretraining | optional unconditional pretrain on **PI1M (~1 M SMILES)** → condition on the labeled set | the DFT-labeled band-gap set is small (~1 k); pretraining supplies the chemistry |
| Fast screen | Morgan-FP + gradient-boosted trees | trains in seconds; pre-filters candidates **before** DFT — *not* the validation of record |

## Results — Tg demonstration

The Tg track shows the conditioning machinery works end-to-end (these validate
the *method*; the band-gap study is the scientific contribution):

- Property surrogate (held-out): **R² ≈ 0.89, MAE ≈ 26 °C**
- Conditional generation: requested-vs-achieved Tg **correlation ≈ 0.97**
  (distributional, across target setpoints), **validity 85–94%**,
  **uniqueness ≈ 100%**, **novelty 95–100%**
- Emergent chemistry: low-Tg → flexible aliphatic esters; high-Tg → rigid
  aromatic imides

> Honest caveat carried into the band-gap work: the correlation above is a
> *distributional* mean-tracking result scored by a surrogate. Per-molecule
> control is looser, and a surrogate is least reliable on novel molecules —
> which is exactly why the band-gap study validates candidates with **independent
> DFT** and reports a **DFT-confirmed hit rate** and **enrichment over
> unconditional** generation.

## Quickstart

```bash
pip install -r requirements.txt

# --- Tg demonstration (place the Tg dataset at data/tg_raw.csv: cols SMILES,tg) ---
python scripts/01_prepare_data.py      --property tg
python scripts/02_train_predictor.py   --property tg
python scripts/03_train_generator.py   --property tg --epochs 30
python scripts/04_generate_and_evaluate.py --property tg --targets 0 100 200 300 --n 300

# --- Band-gap inverse-design track ---
# 1) pretraining corpus (optional but recommended)
python scripts/00_fetch_data.py --pi1m
# 2) get the DFT band-gap labels -> data/bandgap_raw.csv  (cols: SMILES,bandgap)
#    from http://khazana.uconn.edu/  (or the group's in-house DFT set)
# 3) build vocab over PI1M so pretraining is in-vocab, then pretrain -> condition
python scripts/01_prepare_data.py    --property bandgap --vocab-corpus data/pi1m.csv
python scripts/02_train_predictor.py --property bandgap
python scripts/03_train_generator.py --property bandgap \
       --pretrain-csv data/pi1m.csv --pretrain-epochs 3 --epochs 60
python scripts/04_generate_and_evaluate.py --property bandgap
#    -> artifacts/bandgap/candidates_for_dft.csv  (hand to DFT validation)
```

All outputs land in `artifacts/<property>/` (gitignored). Step 04 exports
`candidates_for_dft.csv` — the novel generated monomers, with surrogate
predictions, to be validated by DFT.

## Evaluation philosophy

- **Surrogate = fast in-loop screen**, used only to pre-filter candidates.
- **DFT = validation of record.** Generated, *novel* candidates are confirmed by
  re-running the dataset's DFT protocol. Headline metrics:
  - **DFT-confirmed hit rate** — fraction landing within tolerance of the request;
  - **enrichment over unconditional** — how much conditioning beats sampling +
    rejection;
  - **surrogate-vs-DFT discrepancy** — an honest applicability domain.

## Layout

```
polygen/
  config.py      PropertySpec presets (tg, bandgap) — property selection
  chem.py        SMILES<->SELFIES, validity, fingerprints, descriptors
  data.py        cleaning, tokenizer, dataset, splits, normalization
  model.py       ConditionalGPT (property-conditioned decoder Transformer)
  predictor.py   fast property surrogate (Morgan FP + HistGradientBoosting)
  train.py       training loop with best-val checkpointing
  generate.py    conditional sampling
  evaluate.py    validity / uniqueness / novelty / diversity / targeting
scripts/         00 fetch · 01 prepare · 02 predictor · 03 generator · 04 eval
```

## Roadmap

- **Paper 1 (one-shot validation):** band-gap-conditioned generation + DFT
  confirmation of novel candidates; enrichment over unconditional; ablations
  (FiLM vs prepend), seeds + error bars; synthesizability (SA) screen.
- **Paper 2:** closed active-learning loop (generate → DFT → retrain).
- **Paper 3:** multi-property (band gap + a second DFT-clean property).

## Collaboration & scope

This is a joint study. **Generator + conditioning + evaluation pipeline:** this
repo (Abhishek Chankapure). **First-principles DFT validation of generated
candidates:** Prof. Tarak K. Patra's group (CAMD, IIT Madras). The surrogate
here is intentionally *not* the arbiter of success — DFT is.

## Data & licensing

- **Tg demo set** — derived from the parent work; obtain from the group and
  place at `data/tg_raw.csv` (not redistributed here).
- **PI1M** (Ma & Luo, *JCIM* 2020) — ~1 M generated polymer SMILES, **academic
  use only**; fetched on demand, not redistributed here.
- **Polymer Genome / Khazana** (Huan et al., *Sci. Data* 2016) — DFT band gaps;
  obtain from the source and place at `data/bandgap_raw.csv`.

## References

1. Karmakar, Balaji & Patra. *AI-Generated Macromolecules.* 2025. (parent work)
2. Huan et al. *A polymer dataset for accelerated property prediction and
   design.* *Sci. Data* **3**, 160012 (2016).
3. Ma & Luo. *PI1M: A Benchmark Database for Polymer Informatics.* *JCIM* **60**,
   4684 (2020).
4. Krenn et al. *Self-Referencing Embedded Strings (SELFIES).* 2020.
