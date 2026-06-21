# CADASIL Two-Panel Plasma-Protein Triage Cascade — Reproducibility Package

This repository accompanies the manuscript **"Plasma Proteomic Profiling
Identifies STAMBP and SIRT2 as Complementary Biomarkers Specific to CADASIL"**
([journal info, DOI to be added on acceptance]). It provides:

1. A portable reference implementation (`cadasil_gates.py`) of the two-gate
   sensitivity-weighted cascade defined in **Supplementary Methods 1** and
   **Supplementary Table 1**, written so that any external dataset (Olink
   Target 96 Inflammation panel NPX values) can be scored with three lines
   of Python.
2. A script (`reproduce_figure2.py`) that reproduces all four panels of
   manuscript **Figure 2** from raw NPX values and prints all reported
   screening-performance metrics.

The companion analysis files (Olink NPX matrix, manuscript, supplementary
tables/figures) are distributed separately as part of the journal submission.

---

## Contents

| File | Description |
| --- | --- |
| `cadasil_gates.py` | Core scoring module. Fixed model coefficients (Supp. Table 1), Gate A / B probability functions, three-tier classifier, performance metrics. |
| `reproduce_figure2.py` | CLI script that takes an NPX Excel file and reproduces Figure 2 + per-sample scoring CSV. |
| `requirements.txt` | Pinned Python dependencies (NumPy, pandas, scikit-learn, matplotlib, openpyxl). |
| `README.md` | This file. |

---

## Requirements

- Python ≥ 3.9
- See `requirements.txt`. Install with:

```bash
pip install -r requirements.txt
```

---

## Input data format

A single Excel sheet with one row per sample. Required columns:

- **`Group`** — string, one of `CADASIL`, `Healthy`, `Stroke`.
- **Ten NPX columns** (Olink Target 96 Inflammation panel, log₂-NPX scale):

  - Gate A: `SIRT2`, `CCL4`, `CST5`, `IL33`, `FGF-21`
  - Gate B: `CXCL1`, `IL-10RA`, `STAMBP`, `CCL3`, `CCL11`

A `Sample name` column is permitted but not required. Additional protein
columns are ignored.

---

## Quick start

### Score one sample programmatically

```python
import pandas as pd
from cadasil_gates import run_cascade, screening_performance

df = pd.read_excel("my_npx.xlsx")          # rows = samples, log2-NPX columns
result = run_cascade(df)

# Per-sample output
print(result.to_dataframe().head())
#       P_A     P_B     Risk_tier   Refer_HIGH+INT   Refer_HIGH_only
# 0  0.842   0.913        HIGH                True               True
# 1  0.190   0.275         LOW               False              False
# ...

# Aggregate metrics (if you have ground truth):
y = (df["Group"] == "CADASIL").astype(int).values
print(screening_performance(result.tier, y, screen="refer"))
# {'screen': 'refer', 'TP': 23, 'FN': 1, 'TN': 23, 'FP': 31,
#  'sensitivity': 0.96, 'specificity': 0.43, 'PPV': 0.43, 'NPV': 0.96}
```

### Reproduce Figure 2 from the command line

```bash
python reproduce_figure2.py \
    --npx    Olink_CADASIL_NPX.xlsx \
    --sheet  Sheet1 \
    --out_dir figures/
```

This will produce:

- `figures/Figure2_reproduced.png` — 4-panel figure (200 dpi)
- `figures/Figure2_reproduced.tif` — same, 300 dpi LZW-compressed TIFF for publication
- `figures/per_sample_scores.csv` — per-sample `P_A`, `P_B`, tier assignment

Console output prints risk-tier composition by group and screening
performance at both operating points (`HIGH+INTERMEDIATE` referral; `HIGH`
tier only), allowing direct comparison with the published Figure 2C/D.

---

## Expected output on the published cohort (n = 78)

Running the script on the manuscript's discovery cohort
(CADASIL = 24, Healthy = 30, Stroke = 24) should print:

```
Risk-tier composition
  Healthy   HIGH= 3  INT=17  LOW=10
  Stroke    HIGH= 4  INT= 7  LOW=13
  CADASIL   HIGH=20  INT= 3  LOW= 1

Screening performance
  refer  Sens=0.96  Spec=0.43  PPV=0.43  NPV=0.96   (TP=23 FN=1 TN=23 FP=31)
  high   Sens=0.83  Spec=0.87  PPV=0.74  NPV=0.92   (TP=20 FN=4 TN=47 FP=7)
```

Notes:

- The minor difference between the apparent AUCs printed here (Gate A
  ≈ 0.94, Gate B ≈ 0.95) and the cross-validated AUCs reported in the
  manuscript (Gate A 0.87 ± 0.02, Gate B 0.86 ± 0.03) is expected. The
  apparent AUCs use the final-model coefficients on in-sample data; the
  manuscript's CV-AUCs use 5-fold × 50-repeat cross-validation. See
  Supplementary Methods 1 for details.
- The risk-tier composition in this script (run on the full 78-sample
  cohort with the fixed Supp. Table 1 coefficients) may differ by ± 1
  subject from the published Figure 2C, because the published figure
  uses out-of-fold cross-validated probabilities (leakage-free), whereas
  this reference implementation uses the final-fit coefficients applied
  in-sample. This is a routine difference and does not affect the
  cascade's clinical conclusion (sensitivity ≈ 0.96).

---

## Citation

If you use this code or apply the cascade to your own data, please cite:

> [Author list]. *Plasma Proteomic Profiling Identifies STAMBP and SIRT2
> as Complementary Biomarkers Specific to CADASIL.* Journal of Stroke
> [year]; [vol]:[pages]. DOI: [to be added].

---

## License

CC-BY 4.0. Free for academic use with citation. For commercial use, please
contact the corresponding author.

---

## Contact

Corresponding author: [name, email, affiliation — to be filled before
submission].

For technical questions about this package, open an issue at the
journal's data-availability repository (link will be added on
acceptance) or email the corresponding author.
