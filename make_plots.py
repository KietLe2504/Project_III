"""Ve hinh cho cac thuoc do tu file ket qua (khong chay lai thi nghiem).

  python make_plots.py

Doc:  results/synthetic/synthetic_runs.csv, results/real/real_runs.csv, results/real/real_by_regime.csv,
      results/extra/{leverage-synth,leverage,horizon,learning}/runs.csv
Ghi:  results/figures/*.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.stats import spearmanr

from volfc.plots import COLORS, ORDER

METRICS = [("qlike", "QLIKE (robust, primary)", "linear"),
           ("mse", "MSE on the variance (robust)", "log"),
           ("rmse", "RMSE on the volatility (NOT robust)", "linear"),
           ("mae", "MAE on the volatility (NOT robust)", "linear")]
ROBUST = {"qlike", "mse"}
OUT = Path("results/figures")


def color(m):
    return COLORS.get(m, "#777777")


def models_of(df):
    ms = [m for m in ORDER if m in set(df.model)]
    return ms + [m for m in sorted(set(df.model)) if m not in ms]


def read(path):
    p = Path(path)
    if not p.exists():
        print(f"  (skip: {p} not found)")
        return None
    return pd.read_csv(p)


def dm_marks(df, group, metric):
    """'*' = significantly worse than GARCH, dagger = significantly better (DM test, 5%). Only if one row per (group, model)."""
    cols = {"qlike": ("dm_stat_vs_garch", "dm_p_vs_garch"),
            "mse": ("dm_stat_mse_vs_garch", "dm_p_mse_vs_garch")}.get(metric)
    if cols is None or any(c not in df.columns for c in cols):
        return {}
    marks = {}
    for (g, m), d in df.groupby([group, "model"]):
        if len(d) != 1:
            continue
        s, p = float(d[cols[0]].iloc[0]), float(d[cols[1]].iloc[0])
        if np.isfinite(p) and p < 0.05:
            marks[(g, m)] = "*" if s > 0 else "\u2020"
    return marks


def metrics_figure(df, group, out, title, order=None, stars=False):
    """Grouped bars: one panel per metric (QLIKE, MSE: robust; RMSE, MAE: not robust)."""
    avail = [m for m in METRICS if m[0] in df.columns]
    if not any(m[0] == "mse" for m in avail):
        print("  (no 'mse' column: rerun the experiment with the new code to get MSE)")
    ms = models_of(df)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.8))
    for ax in axes.ravel():
        ax.set_visible(False)
    for ax, (key, label, scale) in zip(axes.ravel(), avail):
        ax.set_visible(True)
        tab = df.groupby([group, "model"])[key].mean().unstack("model")
        if order is not None:
            tab = tab.loc[[o for o in order if o in tab.index]]
        x = np.arange(len(tab.index))
        w = 0.8 / len(ms)
        marks = dm_marks(df, group, key) if stars else {}
        for i, m in enumerate(ms):
            if m not in tab.columns:
                continue
            xs = x + (i - (len(ms) - 1) / 2) * w
            vals = tab[m].to_numpy()
            ax.bar(xs, vals, width=w, color=color(m))
            for xx, g, v in zip(xs, tab.index, vals):
                mk = marks.get((g, m))
                if mk:
                    ax.text(xx, v, mk, ha="center", va="bottom", fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels([str(i) for i in tab.index])
        ax.set_ylabel(key.upper())
        ax.set_title(label, fontsize=11, color="#1b7f3b" if key in ROBUST else "#a33333")
        if scale == "log":
            ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.3)
    fig.legend([Patch(color=color(m)) for m in ms], ms, loc="lower center", ncol=len(ms), frameon=False)
    if stars:
        fig.text(0.5, 0.045, "* significantly worse than GARCH, \u2020 significantly better (Diebold-Mariano, 5%)",
                 ha="center", fontsize=9, color="#555555")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"  saved {out}")


def lines_figure(df, xcol, out, title, order=None):
    """QLIKE and MSE (the two robust metrics) as lines against `xcol`."""
    ms = models_of(df)
    avail = [m for m in METRICS if m[0] in ("qlike", "mse") and m[0] in df.columns]
    fig, axes = plt.subplots(1, len(avail), figsize=(5.6 * len(avail), 4.4))
    axes = np.atleast_1d(axes)
    for ax, (key, label, scale) in zip(axes, avail):
        d = df.copy()
        d[xcol] = d[xcol].astype(str)
        p = d.groupby([xcol, "model"])[key].mean().unstack("model")
        if order is not None:
            p = p.loc[[o for o in order if o in p.index]]
        for m in ms:
            if m in p.columns:
                ax.plot(range(len(p.index)), p[m].to_numpy(), marker="o", color=color(m), label=m)
        ax.set_xticks(range(len(p.index)))
        ax.set_xticklabels([str(i) for i in p.index])
        ax.set_xlabel(xcol)
        ax.set_ylabel(key.upper())
        ax.set_title(label, fontsize=11, color="#1b7f3b")
        if scale == "log":
            ax.set_yscale("log")
        ax.grid(alpha=0.3)
    fig.legend([Patch(color=color(m)) for m in ms], ms, loc="lower center", ncol=len(ms), frameon=False)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=[0, 0.09, 1, 0.93])
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"  saved {out}")


def agreement_figure(runs, out):
    """Heston: do the model rankings obtained with the noisy proxy match those obtained with the ground truth?"""
    cells = ["regime", "n_train"]
    rows = []
    for key, label, _ in METRICS:
        if key not in runs.columns:
            continue
        t = runs[runs.target == "true"].pivot_table(index=cells, columns="model", values=key)
        p = runs[runs.target == "proxy"].pivot_table(index=cells, columns="model", values=key)
        idx = t.index.intersection(p.index)
        cols = [c for c in t.columns if c in p.columns]
        t, p = t.loc[idx, cols], p.loc[idx, cols]
        same = float((t.idxmin(axis=1) == p.idxmin(axis=1)).mean())
        rho = float(np.nanmean([spearmanr(t.loc[i], p.loc[i])[0] for i in idx]))
        rows.append((key, same, rho))
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    cols_ = ["#2e8b57" if r[0] in ROBUST else "#999999" for r in rows]
    for ax, j, ttl in zip(axes, (1, 2), ("Same best model (share of the 8 cells)", "Mean Spearman rank correlation")):
        ax.bar([r[0].upper() for r in rows], [r[j] for r in rows], color=cols_)
        ax.set_ylim(0, 1.05)
        ax.set_title(ttl, fontsize=11)
        ax.grid(axis="y", alpha=0.3)
    fig.legend([Patch(color="#2e8b57"), Patch(color="#999999")], ["robust", "not robust"], loc="lower center",
               ncol=2, frameon=False)
    fig.suptitle("Heston: ranking with the noisy proxy vs ranking with the ground truth", fontsize=12)
    fig.tight_layout(rect=[0, 0.08, 1, 0.93])
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"  saved {out}")
    print("  " + ", ".join(f"{r[0]}: same best {r[1]:.2f}, Spearman {r[2]:.2f}" for r in rows))


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    print("Heston (synthetic)")
    syn = read("results/synthetic/synthetic_runs.csv")
    if syn is not None:
        t = syn[syn.target == "true"]
        metrics_figure(t, "regime", OUT / "synthetic_by_regime.png", "Heston: metrics against the ground truth, by regime")
        metrics_figure(t, "n_train", OUT / "synthetic_by_ntrain.png", "Heston: metrics against the ground truth, by training size")
        agreement_figure(syn, OUT / "synthetic_loss_robustness.png")

    print("Real data")
    real = read("results/real/real_runs.csv")
    if real is not None:
        t = real[real.target == "proxy"].copy()
        keys = [m[0] for m in METRICS if m[0] in t.columns]
        mean = t.groupby("model")[keys].mean().reset_index()
        mean["symbol"] = "Mean"
        both = pd.concat([t, mean], ignore_index=True)
        order = list(t.symbol.unique()) + ["Mean"]
        metrics_figure(both, "symbol", OUT / "real_by_symbol.png", "Vietnamese stocks (h=5): metrics against the proxy",
                       order=order, stars=True)
    reg = read("results/real/real_by_regime.csv")
    if reg is not None:
        metrics_figure(reg, "regime", OUT / "real_calm_turbulent.png", "Vietnamese stocks: calm vs turbulent periods",
                       order=["calm", "turbulent"])

    print("Extra experiments")
    ls = read("results/extra/leverage-synth/runs.csv")
    if ls is not None:
        metrics_figure(ls[ls.target == "true"], "regime", OUT / "leverage_heston.png",
                       "Leverage study on Heston: metrics against the ground truth")
    lv = read("results/extra/leverage/runs.csv")
    if lv is not None:
        metrics_figure(lv[lv.target == "proxy"], "symbol", OUT / "leverage_real.png",
                       "Leverage study on Vietnamese stocks (h=5)", stars=True)
    hz = read("results/extra/horizon/runs.csv")
    if hz is not None:
        lines_figure(hz[hz.target == "proxy"], "h", OUT / "horizon.png", "Forecast horizon (Vietnamese stocks, mean over series)")
    lc = read("results/extra/learning/runs.csv")
    if lc is not None:
        lines_figure(lc[lc.target == "proxy"], "train_window", OUT / "learning_curve.png",
                     "Learning curve (Vietnamese stocks, same test period)", order=["250", "500", "1000", "1500", "all"])
    print(f"\nDone. Figures in {OUT}/")


if __name__ == "__main__":
    main()