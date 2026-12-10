"""Run all models on one return series; compute metrics against proxy (and true variance if known)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import coverage, dm_test, loss_series, summarize, walk_forward
from .features import EPS, future_mean, future_mean_sq


def save_forecasts(path, origins, targets, preds):
    """One row per forecast origin: the targets and every model's forecast (variance, and log-mean / log-sd if any)."""
    d = {"origin": origins}
    for k, v in targets.items():
        d[k] = v[origins]
    for name, f in preds.items():
        d[name] = f.var[origins]
        if f.log_mu is not None and not np.all(np.isnan(f.log_mu[origins])):
            d[f"{name}_log_mu"] = f.log_mu[origins]
        if f.log_sd is not None and not np.all(np.isnan(f.log_sd[origins])):
            d[f"{name}_log_sd"] = f.log_sd[origins]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(d).to_csv(path, index=False)


def run_experiment(r, models, h, test_start, refit_every, true_var=None, verbose=True, train_window=None,
                   save_to=None):
    """Returns (metrics DataFrame, dict name -> Forecast, origins array, targets dict)."""
    n = len(r)
    origins = np.arange(test_start, n - h)
    mask = np.zeros(n, dtype=bool)
    mask[origins] = True
    targets = {"proxy": future_mean_sq(r, h)}
    if true_var is not None:
        targets["true"] = future_mean(true_var, h)

    preds = {}
    for m in models:
        if verbose:
            print(f"    fitting/forecasting {m.name} ...", flush=True)
        preds[m.name] = walk_forward(m, r, h, test_start, refit_every, train_window)
    if save_to is not None:
        save_forecasts(save_to, origins, targets, preds)

    rows = []
    for tname, tv in targets.items():
        ls = {name: loss_series(f.var[mask], tv[mask]) for name, f in preds.items()}
        for name, f in preds.items():
            row = {"model": name, "target": tname, **summarize(f.var, tv, mask)}
            if "GARCH" in preds and name != "GARCH":
                s, p = dm_test(ls[name]["qlike"], ls["GARCH"]["qlike"], h)
                sm, pm = dm_test(ls[name]["mse"], ls["GARCH"]["mse"], h)
                row.update(dm_stat_vs_garch=s, dm_p_vs_garch=p, dm_stat_mse_vs_garch=sm, dm_p_mse_vs_garch=pm)
            if f.log_sd is not None and not np.all(np.isnan(f.log_sd)):
                cov = coverage(f.log_mu[mask], f.log_sd[mask], np.log(tv[mask] + EPS))
                row.update({f"cov{int(k * 100)}": v for k, v in cov.items()})
            rows.append(row)
    return pd.DataFrame(rows), preds, origins, targets


def by_vol_regime(r, preds, target, origins, window=22):
    """Split test origins into calm / turbulent days by trailing realised variance (known at t)."""
    trail = pd.Series(np.asarray(r) ** 2).rolling(window, min_periods=1).mean().to_numpy()
    thr = np.median(trail[origins])
    rows = []
    for label, sel in (("calm", trail[origins] <= thr), ("turbulent", trail[origins] > thr)):
        mask = np.zeros(len(r), dtype=bool)
        mask[origins[sel]] = True
        for name, f in preds.items():
            rows.append({"regime": label, "model": name, **summarize(f.var, target, mask)})
    return pd.DataFrame(rows)