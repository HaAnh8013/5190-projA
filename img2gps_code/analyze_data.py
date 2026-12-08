"""
analyze_data.py  --  look closely at one failing capture spot

Run AFTER analyze_errors.py (it reads errors.csv):

  python analyze_data.py --errors /content/errors_val/errors.csv \
                         --train_csv /content/data/train/metadata.csv \
                         --spot "12_4__IMG_782" --neighbors "12_4__IMG_78" --out /content/spot_check

  --spot       text that selects the held-out photos of the spot (part of their file name)
  --neighbors  text that selects the shots taken before/after it (same folder), to check the GPS labels

Prints the spot's true vs predicted positions, the GPS labels of neighboring shots, and
the distance from the spot to the nearest photo the model actually TRAINED on. Saves:
  spot_photos.jpg   the spot's photos with their errors
  spot_map.png       training photos only (grey), the spot (blue), its predictions (orange)
  train_only_map.png training photos only (grey): what the model actually learned from
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

import model as M


def to_m(df: pd.DataFrame, lat: str = "Latitude", lon: str = "Longitude") -> np.ndarray:
    return M.latlon_to_m(torch.tensor(df[[lat, lon]].values, dtype=torch.float64)).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--errors", default="/content/errors_val/errors.csv")
    ap.add_argument("--train_csv", required=True, help="the full metadata.csv used for training")
    ap.add_argument("--spot", default="12_4__IMG_782")
    ap.add_argument("--neighbors", default=None, help="default: same as --spot")
    ap.add_argument("--out", default="spot_check")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    err = pd.read_csv(a.errors)
    full = pd.read_csv(a.train_csv)
    d = os.path.dirname(os.path.abspath(a.train_csv))
    full["image_path"] = [p if os.path.isabs(p) else os.path.abspath(os.path.join(d, p))
                          for p in full.image_path]
    train = full[~full.image_path.isin(set(err.image_path))]          # what the model trained on

    spot = err[err.image_path.str.contains(a.spot, regex=False)].sort_values("image_path")
    if spot.empty:
        raise SystemExit(f"no held-out photo matches --spot {a.spot!r}")

    # 1) the spot: true vs predicted, in local meters too
    xy, pxy = to_m(spot), to_m(spot, "pred_lat", "pred_lon")
    spot = spot.assign(east_m=xy[:, 0].round(1), north_m=xy[:, 1].round(1),
                       pred_east_m=pxy[:, 0].round(1), pred_north_m=pxy[:, 1].round(1))
    T = to_m(train)
    dist = np.linalg.norm(xy[:, None, :] - T[None, :, :], axis=2)
    spot["nearest_train_m"] = dist.min(1).round(1)
    spot["train_within_20m"] = (dist < 20).sum(1)
    print("THE SPOT (held-out photos):")
    print(spot.assign(image_path=spot.image_path.map(os.path.basename))[
        ["image_path", "err_m", "east_m", "north_m", "pred_east_m", "pred_north_m",
         "nearest_train_m", "train_within_20m"]].round(1).to_string(index=False))

    # 2) GPS labels of the neighboring shots (taken seconds before/after)
    nb = full[full.image_path.str.contains(a.neighbors or a.spot, regex=False)].sort_values("image_path")
    nxy = to_m(nb)
    nb = nb.assign(east_m=nxy[:, 0].round(1), north_m=nxy[:, 1].round(1),
                   held_out=nb.image_path.isin(set(err.image_path)))
    print("\nNEIGHBORING SHOTS (consistent east/north = believable labels):")
    print(nb.assign(image_path=nb.image_path.map(os.path.basename))[
        ["image_path", "east_m", "north_m", "held_out"]].to_string(index=False))

    # 3) does coverage explain errors in general? (all held-out photos)
    V = to_m(err)
    err["nearest_train_m"] = np.linalg.norm(V[:, None, :] - T[None, :, :], axis=2).min(1)
    err["coverage"] = pd.cut(err.nearest_train_m, [0, 5, 10, 20, 1e4],
                             labels=["<5 m", "5-10 m", "10-20 m", ">20 m"])
    print("\nALL HELD-OUT PHOTOS: error vs distance to the nearest training photo")
    print(err.groupby("coverage", observed=True).err_m.agg(["count", "mean", "median"]).round(1).to_string())
    print(f"correlation(error, nearest training photo distance): "
          f"{err.err_m.corr(err.nearest_train_m):.2f}")

    # photos
    n = len(spot)
    fig, ax = plt.subplots(1, n, figsize=(3.2 * n, 4))
    for axi, (_, r) in zip(np.atleast_1d(ax), spot.iterrows()):
        axi.imshow(Image.open(r.image_path)); axi.axis("off")
        axi.set_title(f"{os.path.basename(r.image_path)[-12:]}  {r.err_m:.0f} m", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "spot_photos.jpg"), dpi=110); plt.close()

    # map
    plt.figure(figsize=(6, 8))
    plt.scatter(train.Longitude, train.Latitude, s=2, c="lightgray", label="training photos only")
    plt.scatter(spot.Longitude, spot.Latitude, s=40, c="tab:blue", label="spot (true)")
    plt.scatter(spot.pred_lon, spot.pred_lat, s=40, c="tab:orange", label="spot (predicted)")
    for _, r in spot.iterrows():
        plt.plot([r.Longitude, r.pred_lon], [r.Latitude, r.pred_lat], "r-", lw=1)
    plt.gca().set_aspect(1 / np.cos(np.radians(M.LAT0)))
    plt.legend(loc="lower right", fontsize=8); plt.tight_layout()
    plt.savefig(os.path.join(a.out, "spot_map.png"), dpi=110); plt.close()

    # training photos only (what the model learned from; held-out photos are NOT shown)
    plt.figure(figsize=(6, 8))
    plt.scatter(train.Longitude, train.Latitude, s=2, c="lightgray")
    plt.gca().set_aspect(1 / np.cos(np.radians(M.LAT0)))
    plt.title(f"training photos only ({len(train)})"); plt.tight_layout()
    plt.savefig(os.path.join(a.out, "train_only_map.png"), dpi=110); plt.close()

    print(f"\nGoogle Maps: https://www.google.com/maps?q={spot.Latitude.mean():.6f},{spot.Longitude.mean():.6f}")
    print(f"saved {a.out}/spot_photos.jpg, spot_map.png, train_only_map.png")


if __name__ == "__main__":
    main()
