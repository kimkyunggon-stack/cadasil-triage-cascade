"""
cadasil_gates.py
================

Two-panel sensitivity-weighted plasma-protein triage cascade for CADASIL,
as published in [Citation]. Companion to Supplementary Methods 1 and
Supplementary Table 1.

The module provides:
- compute_gate_a(npx_df) : Gate A probability (CADASIL vs Healthy)
- compute_gate_b(npx_df) : Gate B probability (CADASIL vs Stroke)
- assign_tier(p_a, p_b)  : HIGH / INTERMEDIATE / LOW risk tier
- run_cascade(npx_df)    : full pipeline -> per-sample tier + summary

Input
-----
npx_df : pandas.DataFrame with NPX (log2) columns for the 10 panel proteins:
    Gate A: CCL4, CST5, IL33, SIRT2, FGF-21
    Gate B: CXCL1, IL-10RA, STAMBP, CCL3, CCL11

Notes
-----
1. Coefficients (β) and standardization parameters (μ, σ) are fixed values
   from the discovery cohort fit; see Supplementary Table 1.
2. The "raw-NPX equivalent" formula in the docstrings below is mathematically
   identical to applying β to standardized NPX (z) and adding β0; either
   formulation yields the same P(CADASIL).
3. Operating thresholds (P_A ≥ 0.45; P_B ≥ 0.38) correspond to the
   sensitivity-weighted points chosen in the published cascade.
4. This file is intended as a portable reference implementation for external
   validation. It does not retrain the model.

License: CC-BY 4.0 (academic use; please cite the paper).
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, Optional
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Fixed parameters from the discovery cohort (Supplementary Table 1)
# ---------------------------------------------------------------------------
# μ and σ: full 78-sample study cohort (Healthy 30, CADASIL 24, Stroke 24).
# β: standardized logistic-regression coefficient on z = (NPX - μ) / σ.
# Positive coefficients → protein higher in CADASIL; negative → lower.

GATE_A_PARAMS = {
    # (μ, σ, β_standardized)
    "SIRT2":  (6.039, 1.354, +2.987),
    "CCL4":   (7.855, 0.669, -2.137),
    "CST5":   (7.092, 0.739, +1.948),
    "IL33":   (1.185, 0.274, -1.504),
    "FGF-21": (6.804, 1.171, -0.597),
}
GATE_A_INTERCEPT = -0.249  # β0

GATE_B_PARAMS = {
    "CXCL1":   (7.336, 1.209, +1.983),
    "IL-10RA": (4.917, 0.297, +1.891),
    "STAMBP":  (7.611, 1.108, +1.888),
    "CCL3":    (5.893, 0.611, -1.786),
    "CCL11":   (8.308, 0.464, -1.536),
}
GATE_B_INTERCEPT = +0.080  # β0

# Operating thresholds (sensitivity-weighted, ≈88% within-gate sensitivity)
THRESHOLD_A = 0.45  # P_A ≥ 0.45 → gate-A positive
THRESHOLD_B = 0.38  # P_B ≥ 0.38 → gate-B positive


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------
def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    return np.where(z >= 0,
                    1.0 / (1.0 + np.exp(-z)),
                    np.exp(z) / (1.0 + np.exp(z)))


def _linear_predictor(npx_df: pd.DataFrame,
                      params: dict,
                      intercept: float) -> np.ndarray:
    """Compute z = β0 + Σ β_i · (NPX_i - μ_i)/σ_i for one gate."""
    missing = [p for p in params if p not in npx_df.columns]
    if missing:
        raise KeyError(
            f"Missing protein columns for this gate: {missing}. "
            f"Expected columns: {list(params)}."
        )
    z = np.full(len(npx_df), intercept, dtype=float)
    for prot, (mu, sigma, beta) in params.items():
        z += beta * (npx_df[prot].values - mu) / sigma
    return z


def compute_gate_a(npx_df: pd.DataFrame) -> np.ndarray:
    """
    Gate A: P(CADASIL) vs Healthy controls.

    Equivalent raw-NPX form (mathematically identical):
      zA = 2.795 − 3.193·CCL4 + 2.636·CST5 − 5.497·IL33
           + 2.207·SIRT2 − 0.510·FGF-21
      P_A = 1 / (1 + exp(-zA))
    """
    return _sigmoid(_linear_predictor(npx_df, GATE_A_PARAMS, GATE_A_INTERCEPT))


def compute_gate_b(npx_df: pd.DataFrame) -> np.ndarray:
    """
    Gate B: P(CADASIL) vs sporadic Stroke.

    Equivalent raw-NPX form:
      zB = −11.507 + 6.374·IL-10RA + 1.705·STAMBP + 1.640·CXCL1
           − 3.314·CCL11 − 2.925·CCL3
      P_B = 1 / (1 + exp(-zB))
    """
    return _sigmoid(_linear_predictor(npx_df, GATE_B_PARAMS, GATE_B_INTERCEPT))


def assign_tier(p_a: np.ndarray,
                p_b: np.ndarray,
                threshold_a: float = THRESHOLD_A,
                threshold_b: float = THRESHOLD_B) -> np.ndarray:
    """
    Three-tier risk stratification:
      HIGH         : P_A ≥ threshold_a AND P_B ≥ threshold_b
      INTERMEDIATE : exactly one gate positive
      LOW          : neither gate positive

    Returns array of strings ('HIGH' | 'INTERMEDIATE' | 'LOW').
    """
    p_a = np.asarray(p_a); p_b = np.asarray(p_b)
    a_pos = p_a >= threshold_a
    b_pos = p_b >= threshold_b
    tier = np.where(a_pos & b_pos, "HIGH",
            np.where(a_pos ^ b_pos, "INTERMEDIATE", "LOW"))
    return tier


# ---------------------------------------------------------------------------
# Convenience pipeline
# ---------------------------------------------------------------------------
@dataclass
class CascadeResult:
    """Per-sample scores + tier; full results from run_cascade()."""
    p_a: np.ndarray              # Gate A probabilities
    p_b: np.ndarray              # Gate B probabilities
    tier: np.ndarray             # HIGH / INTERMEDIATE / LOW
    refer: np.ndarray            # bool, True if HIGH or INTERMEDIATE
    high_only: np.ndarray        # bool, True if HIGH

    def to_dataframe(self,
                     ids: Optional[Iterable] = None) -> pd.DataFrame:
        out = pd.DataFrame({
            "P_A":         self.p_a,
            "P_B":         self.p_b,
            "Risk_tier":   self.tier,
            "Refer_HIGH+INT": self.refer,
            "Refer_HIGH_only": self.high_only,
        })
        if ids is not None:
            out.insert(0, "Sample_ID", list(ids))
        return out


def run_cascade(npx_df: pd.DataFrame,
                threshold_a: float = THRESHOLD_A,
                threshold_b: float = THRESHOLD_B) -> CascadeResult:
    """Apply the full two-gate cascade and assign risk tiers."""
    p_a = compute_gate_a(npx_df)
    p_b = compute_gate_b(npx_df)
    tier = assign_tier(p_a, p_b, threshold_a, threshold_b)
    refer = np.isin(tier, ["HIGH", "INTERMEDIATE"])
    high_only = tier == "HIGH"
    return CascadeResult(p_a=p_a, p_b=p_b, tier=tier,
                         refer=refer, high_only=high_only)


# ---------------------------------------------------------------------------
# Performance reporting (when ground truth is available)
# ---------------------------------------------------------------------------
def screening_performance(tier: np.ndarray,
                          y_true_cadasil: np.ndarray,
                          screen: str = "refer") -> dict:
    """
    Compute Sensitivity / Specificity / PPV / NPV for one screen strategy.

    Parameters
    ----------
    tier : array of 'HIGH'/'INTERMEDIATE'/'LOW'
    y_true_cadasil : array of 0/1 (1 = CADASIL)
    screen : 'refer' (HIGH+INTERMEDIATE positive) or 'high' (HIGH only)
    """
    y = np.asarray(y_true_cadasil).astype(int)
    if screen == "refer":
        pred = np.isin(tier, ["HIGH", "INTERMEDIATE"]).astype(int)
    elif screen == "high":
        pred = (tier == "HIGH").astype(int)
    else:
        raise ValueError("screen must be 'refer' or 'high'")
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    return {
        "screen": screen,
        "TP": tp, "FN": fn, "TN": tn, "FP": fp,
        "sensitivity": tp / (tp + fn) if (tp + fn) > 0 else float("nan"),
        "specificity": tn / (tn + fp) if (tn + fp) > 0 else float("nan"),
        "PPV":         tp / (tp + fp) if (tp + fp) > 0 else float("nan"),
        "NPV":         tn / (tn + fn) if (tn + fn) > 0 else float("nan"),
    }
