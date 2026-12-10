"""Chan doan do tre giua du bao va proxy.
  python run_real.py --symbols HPG --models naive garch har gp      # tao results/real/forecasts_HPG.csv
  python lag_check.py --symbol HPG --plot
Doc ket qua: k am = du bao giong mot ban sao TRE cua proxy (du bao o ngay t khop nhat voi proxy cua ngay t+k, k<0)."""
import argparse

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--symbol", default="HPG")
ap.add_argument("--dir", default="results/real")
ap.add_argument("--h", type=int, default=5)
ap.add_argument("--maxlag", type=int, default=12)
ap.add_argument("--plot", action="store_true")
a = ap.parse_args()

df = pd.read_csv(f"{a.dir}/forecasts_{a.symbol}.csv")
q = np.log(df["proxy"].to_numpy() + 1e-3)              # proxy theo ngay goc t (cua so t+1..t+h), cac dong lien tiep
models = [c for c in df.columns if c not in ("origin", "proxy", "true") and not c.endswith(("_log_mu", "_log_sd"))]


def corr_at(f, q, k):
    """corr(f[t], q[t+k]) tren cac ngay goc lien tiep."""
    if k >= 0:
        x, y = f[: len(f) - k], q[k:]
    else:
        x, y = f[-k:], q[: len(q) + k]
    return float(np.corrcoef(x, y)[0, 1])


h = a.h
echo = corr_at(q, q, -h)                                  # proxy cua h ngay truoc dung lam du bao ("ban sao tre")
print(f"{a.symbol}: {len(df)} test origins, h={h}")
print(f"'Echo' benchmark corr(q[t-h], q[t]) = {echo:.3f}  (proxy cua h ngay truoc dung lam du bao)\n")
rows = []
lags = list(range(-a.maxlag, a.maxlag + 1))
for m in models:
    f = np.log(df[m].to_numpy())
    cs = [corr_at(f, q, k) for k in lags]
    kbest = lags[int(np.argmax(cs))]
    rows.append({"model": m, "corr k=0": corr_at(f, q, 0), f"corr k=-{h}": corr_at(f, q, -h),
                 "peak k": kbest, "corr at peak": max(cs)})
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("\nPeak k = 0 : du bao khop nhat voi cai no dang du bao.  Peak k < 0 : du bao tre (giong proxy cua k ngay truoc).")

if a.plot:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ann = lambda v: np.sqrt(252 * np.maximum(v, 1e-12))
    sl = slice(max(0, len(df) - 300), len(df))
    x = df["origin"].to_numpy()[sl]
    qq = df["proxy"].to_numpy()
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(x, ann(qq[sl]), color="#bbbbbb", lw=1, label="proxy (next h days)")
    delayed = np.concatenate([np.full(h, np.nan), qq[:-h]])
    ax.plot(x, ann(delayed[sl]), "k--", lw=1, label=f"proxy delayed by h={h} days (past realised variance)")
    for m in models:
        ax.plot(x, ann(df[m].to_numpy()[sl]), lw=1.1, label=m)
    ax.set_xlabel("forecast origin t"); ax.set_ylabel("annualised volatility (%)"); ax.set_title(f"{a.symbol}: forecasts vs proxy")
    ax.legend(fontsize=8, ncol=3); fig.tight_layout(); fig.savefig(f"{a.dir}/fig_lag_{a.symbol}.png", dpi=140)
    print(f"saved {a.dir}/fig_lag_{a.symbol}.png")