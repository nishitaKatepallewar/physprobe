"""The paper's formal Physics Emergence Zone criterion (Joseph et al. 2026, App. D.2).

Fit a four-parameter sigmoid to a layer-wise curve (x = layer / (n_layers - 1)):
    y = lo + (hi - lo) / (1 + exp(-k (x - x0)))
A curve satisfies the criterion if (1) the fit's R^2 > 0.9, (2) the inflection x0 <= 0.5, and
(3) the peak is >= 15 points above chance (accuracy) or the peak R^2 >= 0.1 (regression).

Not stated in the paper and chosen here: the fit is least squares with lo, hi free, k >= 0
(a rising curve), x0 searched over [-0.5, 1.5]. A curve that is already high at layer 0 can
still pass (its inflection can sit at or before layer 0), so the rise from layer 0 to the peak
and the inflection layer are reported alongside, to tell "emerges at one-third depth" apart
from "present from the start".
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _sig(x, lo, hi, k, x0):
    return lo + (hi - lo) / (1.0 + np.exp(-k * (x - x0)))


def fit(layers, values) -> dict:
    from scipy.optimize import curve_fit
    layers = np.asarray(layers, float)
    y = np.asarray(values, float)
    x = (layers - layers.min()) / max(layers.max() - layers.min(), 1)
    best = None
    for x0 in np.linspace(-0.25, 1.0, 11):
        for k in (5.0, 20.0, 60.0):
            try:
                p, _ = curve_fit(_sig, x, y, p0=[y.min(), y.max(), k, x0],
                                 bounds=([-np.inf, -np.inf, 0.0, -0.5], [np.inf, np.inf, 500.0, 1.5]),
                                 maxfev=20000)
            except Exception:
                continue
            sse = float(((y - _sig(x, *p)) ** 2).sum())
            if best is None or sse < best[0]:
                best = (sse, p)
    if best is None:
        return {"fit_r2": np.nan}
    sse, (lo, hi, k, x0) = best
    sst = float(((y - y.mean()) ** 2).sum()) or 1e-12
    return {"fit_r2": 1 - sse / sst, "inflection_frac": float(x0),
            "inflection_layer": float(layers.min() + x0 * (layers.max() - layers.min())),
            "lo": float(lo), "hi": float(hi), "slope": float(k),
            "first": float(y[0]), "peak": float(y.max()), "rise": float(y.max() - y[0])}


def criterion(layers, values, kind: str, chance: float = 0.5) -> dict:
    r = fit(layers, values)
    if not np.isfinite(r.get("fit_r2", np.nan)):
        return {**r, "pez": False}
    big = (r["peak"] - chance >= 0.15) if kind == "accuracy" else (r["peak"] >= 0.1)
    r.update(c1_fit=r["fit_r2"] > 0.9, c2_inflection=r["inflection_frac"] <= 0.5, c3_magnitude=bool(big))
    r["pez"] = bool(r["c1_fit"] and r["c2_inflection"] and r["c3_magnitude"])
    return r


def from_summary(summary: pd.DataFrame, target: str, column: str | None = None) -> dict:
    """Apply the criterion to one target of a probe_summary.csv."""
    s = summary[summary.target == target].sort_values("layer")
    if column is None:
        column = next(c for c in ("paired_accuracy_mean", "accuracy_mean", "r2_mean") if c in s)
    kind = "accuracy" if "accuracy" in column else "r2"
    return {"target": target, "column": column, **criterion(s.layer, s[column], kind)}
