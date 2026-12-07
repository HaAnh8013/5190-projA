"""
analyze_errors.py  --  where does the model fail?

  python analyze_errors.py --weights /content/model_val.pt \
                           --csv /content/model_val_valsplit.csv --out /content/errors

Use a model + photos it did NOT train on (train.py writes <out>_valsplit.csv).
Writes to --out:
  errors.csv        every photo, true vs predicted, error in meters (worst first)
  worst_photos.jpg  the worst photos with their error
  error_map.png     true spots (blue) -> predictions (orange); red lines = big errors
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import model as M
import preprocess as P


def haversine_m(a, b):
    a, b = np.radians(a), np.radians(b)
    h = np.sin((b[:, 0] - a[:, 0]) / 2) ** 2 + \
        np.cos(a[:, 0]) * np.cos(b[:, 0]) * np.sin((b[:, 1] - a[:, 1]) / 2) ** 2
    return 2 * 6_371_000 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="errors")
    ap.add_argument("--n_worst", type=int, default=24)
    ap.add_argument("--big", type=float, default=40.0, help="error (m) drawn in red on the map")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    model = M.Model(weights_path=a.weights)
    X, y = P.prepare_data(a.csv)
    pred = np.concatenate([np.asarray(model.predict(X[i:i + 64])) for i in range(0, len(X), 64)])
    y = y.numpy()
    err = haversine_m(y, pred)
    paths, _ = P.read_csv(a.csv)

    df = pd.DataFrame({"image_path": paths, "Latitude": y[:, 0], "Longitude": y[:, 1],
                       "pred_lat": pred[:, 0], "pred_lon": pred[:, 1], "err_m": err})
    df["who"] = [os.path.basename(p).split("-")[0].split("__")[0] for p in paths]
    df = df.sort_values("err_m", ascending=False)
    df.to_csv(os.path.join(a.out, "errors.csv"), index=False)

    k = max(1, len(err) // 10)
    print(f"{len(err)} photos | mean {err.mean():.1f} m | median {np.median(err):.1f} m | "
          f"p90 {np.percentile(err, 90):.1f} m | max {err.max():.1f} m")
    print(f"mean WITHOUT the worst 10%: {np.sort(err)[:-k].mean():.1f} m   "
          f"(big gap = a few outliers dominate the score)")
    print(f"share of the total error caused by the worst 10%: {np.sort(err)[-k:].sum() / err.sum():.0%}")
    if df.who.nunique() > 1:
        print("\nmean error by source zip / photographer:")
        print(df.groupby("who").err_m.agg(["count", "mean", "median"]).round(1).to_string())
    print("\nworst photos:")
    print(df.head(15)[["image_path", "err_m"]].assign(
        image_path=lambda d: d.image_path.map(os.path.basename)).to_string(index=False))

    # worst photos grid
    n = min(a.n_worst, len(df))
    cols = 6
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.9))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, i in zip(np.atleast_1d(axes).ravel(), df.index[:n]):
        ax.imshow(X[i].permute(1, 2, 0).numpy())
        ax.set_title(f"{err[i]:.0f} m\n{os.path.basename(paths[i])[-22:]}", fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "worst_photos.jpg"), dpi=110)
    plt.close()

    # map
    plt.figure(figsize=(7, 9))
    for _, r in df.iterrows():
        big = r.err_m > a.big
        plt.plot([r.Longitude, r.pred_lon], [r.Latitude, r.pred_lat], "-",
                 color="red" if big else "lightgray", lw=1.0 if big else 0.6, zorder=1 if big else 0)
    plt.scatter(df.Longitude, df.Latitude, s=9, c="tab:blue", label="true", zorder=2)
    plt.scatter(df.pred_lon, df.pred_lat, s=9, c="tab:orange", label="predicted", zorder=2)
    plt.gca().set_aspect(1 / np.cos(np.radians(M.LAT0)))
    plt.legend()
    plt.title(f"validation errors (red > {a.big:.0f} m), mean {err.mean():.1f} m")
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "error_map.png"), dpi=110)
    plt.close()
    print(f"\nsaved {a.out}/errors.csv, worst_photos.jpg, error_map.png")


if __name__ == "__main__":
    main()
