"""
train.py  --  Img2GPS (Project A) training script (run on a Colab GPU)

  python train.py --train_csv data/train/metadata.csv --epochs 25
  python train.py --train_csv data/train/metadata.csv data/weather_aug/metadata.csv \
                  --val_csv data/val_otherday/metadata.csv --epochs 25

Validation:
  * --val_csv given  -> use it (best: photos from a different day / time / phone)
  * otherwise        -> hold out --val_frac of capture SPOTS (photos within
                        --group_m meters share a spot, so the 8 views of one spot
                        never leak between train and val). Synthetic rows
                        (column synthetic==1) are never used for validation.
  * --val_frac 0     -> train on everything, save the last epoch (final run).

Output: model.pt (a plain state_dict for model.Model), loadable by the evaluator.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import random
import time

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import model as M
from preprocess import load_images_parallel, read_csv


# ----------------------------------------------------------------------------- utils
def haversine_m(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (a[:, 0], a[:, 1], b[:, 0], b[:, 1]))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000.0 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def seed_all(s: int) -> None:
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def load_table(csv_paths) -> pd.DataFrame:
    frames = []
    for c in csv_paths:
        paths, latlon = read_csv(c)
        df = pd.DataFrame({"path": paths, "lat": latlon[:, 0], "lon": latlon[:, 1]})
        raw = pd.read_csv(c)
        df["synthetic"] = raw["synthetic"].astype(int).values if "synthetic" in raw.columns else 0
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    ok = df[["lat", "lon"]].notna().all(axis=1) & ~((df.lat == 0) & (df.lon == 0))
    exists = df.path.map(os.path.exists)
    if (~exists).any():
        print(f"WARNING: {(~exists).sum()} image files missing, dropped. e.g. {df.path[~exists].iloc[0]}")
    return df[ok & exists].reset_index(drop=True)


def cached_images(paths, size, cache_dir) -> np.ndarray:
    """Decode + resize once, keep as uint8 .npy (huge speed-up on Colab's 2 CPUs)."""
    os.makedirs(cache_dir, exist_ok=True)
    key = hashlib.md5(("|".join(paths) + str(size)).encode()).hexdigest()[:16]
    f = os.path.join(cache_dir, f"imgs_{size}_{key}.npy")
    if os.path.exists(f):
        return np.load(f, mmap_mode="r")
    t = time.time()
    arr = load_images_parallel(list(paths), size, workers=16)
    np.save(f, arr)
    print(f"  cached {len(paths)} images @ {size}px in {time.time() - t:.0f}s -> {f}")
    return arr


# ----------------------------------------------------------------- augmentation
def realistic_train_aug() -> A.Compose:
    """Only changes a real phone photo could plausibly have: framing / tilt,
    exposure, white balance, blur, sensor noise, compression. No fake rain,
    snow, fog, flares, cut-out boxes or flips (a flip mirrors the scene)."""
    return A.Compose([
        A.Rotate(limit=6, border_mode=cv2.BORDER_REFLECT_101, p=0.4),        # hand tilt
        A.Perspective(scale=(0.02, 0.05), keep_size=True, p=0.3),            # phone pitch/yaw
        A.RandomResizedCrop(size=(M_IMG, M_IMG), scale=(0.7, 1.0), ratio=(0.85, 1.18)),  # framing / step
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.7),  # exposure
        A.RandomGamma(gamma_limit=(75, 135), p=0.3),                         # dusk / bright noon
        A.PlanckianJitter(mode="blackbody", p=0.3),                          # color temperature
        A.HueSaturationValue(hue_shift_limit=4, sat_shift_limit=20, val_shift_limit=0, p=0.4),
        A.RandomToneCurve(scale=0.1, p=0.2),                                 # phone tone mapping
        A.OneOf([A.MotionBlur(blur_limit=(3, 7)),                            # hand shake
                 A.Defocus(radius=(1, 3)),                                   # missed focus
                 A.GaussianBlur(blur_limit=(3, 5))], p=0.2),
        A.ISONoise(color_shift=(0.01, 0.04), intensity=(0.1, 0.4), p=0.15),  # low light noise
        A.Downscale(scale_range=(0.5, 0.9), p=0.15),                         # older / zoomed phones
        A.ImageCompression(quality_range=(50, 95), p=0.3),                   # messaging apps
    ])


M_IMG = 224


class GeoDataset(Dataset):
    def __init__(self, imgs: np.ndarray, target_m: np.ndarray, aug: A.Compose | None):
        self.imgs, self.t, self.aug = imgs, target_m.astype(np.float32), aug

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        img = np.array(self.imgs[i], copy=True)
        if self.aug is not None:
            img = self.aug(image=img)["image"]
        elif img.shape[0] != M_IMG:
            img = cv2.resize(img, (M_IMG, M_IMG), interpolation=cv2.INTER_LINEAR)
        return torch.from_numpy(img).permute(2, 0, 1).contiguous(), torch.tensor(self.t[i])


# --------------------------------------------------------------------- loss
def geo_loss(logits, pred_m, target_m, centers, sigma, lam):
    d2 = ((target_m[:, None, :] - centers[None]) ** 2).sum(-1)       # (B,K)
    soft = torch.softmax(-d2 / (2 * sigma ** 2), dim=-1)              # Gaussian soft labels
    l_cls = -(soft * F.log_softmax(logits.float(), dim=-1)).sum(-1).mean()
    dist = torch.sqrt(((pred_m - target_m) ** 2).sum(-1) + 1e-6)      # meters (= metric)
    return l_cls + lam * dist.mean() / M.CELL, dist.mean().item()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, tgts = [], []
    for x, t in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            _, pm = model.forward_parts(model.normalize(x))
        preds.append(M.m_to_latlon(pm.double().cpu()).numpy())
        tgts.append(M.m_to_latlon(t.double()).numpy())
    d = haversine_m(np.concatenate(tgts), np.concatenate(preds))
    return d.mean(), np.median(d), np.percentile(d, 90)


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", nargs="+", required=True)
    ap.add_argument("--val_csv", nargs="*", default=None)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--group_m", type=float, default=8.0, help="photos this close = same spot")
    ap.add_argument("--val_pattern", default=None,
                    help="hold out every photo whose path contains this text, e.g. images_rachel "
                         "(= a photographer the model never saw: a harder, more honest test)")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--lr_backbone", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--sigma", type=float, default=None, help="soft-label width in m (default = CELL)")
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the distance loss")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2))
    ap.add_argument("--cache_dir", default="/content/cache" if os.path.isdir("/content") else "cache")
    ap.add_argument("--out", default="model.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_pretrained", action="store_true", help="debug only")
    args = ap.parse_args()
    seed_all(args.seed)
    sigma = args.sigma or M.CELL
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name()})" if device.type == "cuda" else ""))

    # ---------------- data
    df = load_table(args.train_csv)
    df_m = M.latlon_to_m(torch.tensor(df[["lat", "lon"]].values)).numpy()
    df["x"], df["y"] = df_m[:, 0], df_m[:, 1]
    print(f"train table: {len(df)} images ({df.synthetic.sum()} synthetic)")

    cx, cy = np.median(df.x), np.median(df.y)
    if math.hypot(cx, cy) > 30:
        lat_c, lon_c = M.m_to_latlon(torch.tensor([[cx, cy]], dtype=torch.float64))[0].tolist()
        print(f"WARNING: data center is {math.hypot(cx, cy):.0f} m from model.py's LAT0/LON0.\n"
              f"         Consider setting in model.py:  LAT0 = {lat_c:.5f}   LON0 = {lon_c:.5f}")
    outside = ~((df.x > M.X_MIN) & (df.x < M.X_MAX) & (df.y > M.Y_MIN) & (df.y < M.Y_MAX))
    if outside.any():
        print(f"WARNING: {outside.sum()} images lie outside the model grid; dropping them "
              f"(GPS glitches or photos outside the campus box).")
        df = df[~outside].reset_index(drop=True)

    if args.val_pattern:
        in_val = df.path.str.contains(args.val_pattern, regex=False)
        if not in_val.any():
            raise SystemExit(f"--val_pattern {args.val_pattern!r} matches no image path. "
                             f"Example path: {df.path.iloc[0]}")
        tr = df[~in_val].reset_index(drop=True)
        va = df[in_val & (df.synthetic == 0)].reset_index(drop=True)
    elif args.val_csv:
        tr, va = df, load_table(args.val_csv)
        va = va[va.synthetic == 0].reset_index(drop=True)
    elif args.val_frac > 0:
        gid = (np.floor(df.x / args.group_m).astype(int).astype(str) + "_" +
               np.floor(df.y / args.group_m).astype(int).astype(str))
        groups = np.array(sorted(gid.unique()))
        rng = np.random.default_rng(args.seed)
        val_groups = set(rng.choice(groups, size=max(1, int(len(groups) * args.val_frac)), replace=False))
        in_val = gid.isin(val_groups)
        tr = df[~in_val].reset_index(drop=True)
        va = df[in_val & (df.synthetic == 0)].reset_index(drop=True)
    else:
        tr, va = df, None
    print(f"split: {len(tr)} train / {0 if va is None else len(va)} val")
    if va is not None and len(va):
        split_csv = os.path.splitext(args.out)[0] + "_valsplit.csv"
        va.rename(columns={"path": "image_path", "lat": "Latitude", "lon": "Longitude"})[
            ["image_path", "Latitude", "Longitude"]].to_csv(split_csv, index=False)
        print(f"validation photos listed in {split_csv}")

    tr_imgs = cached_images(tr.path.tolist(), 256, args.cache_dir)
    tr_t = M.latlon_to_m(torch.tensor(tr[["lat", "lon"]].values)).numpy()
    train_dl = DataLoader(GeoDataset(tr_imgs, tr_t, realistic_train_aug()), batch_size=args.bs,
                          shuffle=True, drop_last=len(tr) > args.bs, num_workers=args.workers,
                          pin_memory=True, persistent_workers=args.workers > 0)
    val_dl = None
    if va is not None and len(va):
        va_imgs = cached_images(va.path.tolist(), M_IMG, args.cache_dir)  # same as prepare_data
        va_t = M.latlon_to_m(torch.tensor(va[["lat", "lon"]].values)).numpy()
        val_dl = DataLoader(GeoDataset(va_imgs, va_t, None), batch_size=128, num_workers=args.workers)
        base = haversine_m(va[["lat", "lon"]].values,
                           np.tile(tr[["lat", "lon"]].values.mean(0), (len(va), 1))).mean()
        print(f"val error of 'always predict train mean': {base:.1f} m")

    # ---------------- model
    model = M.Model(weights_path="", pretrained=not args.no_pretrained).to(device)
    centers = model.centers
    head = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.lr_backbone},
        {"params": head, "lr": args.lr_head}], weight_decay=args.wd)
    steps = args.epochs * len(train_dl)
    warm = len(train_dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best = float("inf")
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, run_loss, run_d, n = time.time(), 0.0, 0.0, 0
        for x, t in train_dl:
            x, t = x.to(device, non_blocking=True), t.to(device, non_blocking=True)
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                logits, pm = model.forward_parts(model.normalize(x))
            loss, d = geo_loss(logits, pm, t, centers, sigma, args.lam)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            run_loss += loss.item() * len(t); run_d += d * len(t); n += len(t)
        msg = f"ep {ep:3d}/{args.epochs} | loss {run_loss / n:.3f} | train dist {run_d / n:6.1f} m"
        if val_dl is not None:
            mean_d, med_d, p90 = evaluate(model, val_dl, device)
            msg += f" | VAL mean {mean_d:6.1f} m  median {med_d:5.1f}  p90 {p90:5.1f}"
            if mean_d < best:
                best = mean_d
                torch.save(model.state_dict(), args.out)
                msg += "  *saved*"
        print(msg + f" | {time.time() - t0:.0f}s", flush=True)

    if val_dl is None:
        torch.save(model.state_dict(), args.out)
        print(f"saved final weights -> {args.out}")
    else:
        print(f"best val mean distance {best:.1f} m -> {args.out}")


if __name__ == "__main__":
    main()
