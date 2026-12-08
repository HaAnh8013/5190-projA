mport pandas as pd, numpy as np, matplotlib.pyplot as plt
from PIL import Image
import preprocess as P, model as M

df = pd.read_csv("/content/errors_val/errors.csv")
spot = df[df.image_path.str.contains("12_4__IMG_782")].sort_values("image_path")
print(spot[["image_path", "Latitude", "Longitude", "pred_lat", "pred_lon", "err_m"]].to_string(index=False))

# 1) what the photos look like
fig, ax = plt.subplots(1, len(spot), figsize=(4 * len(spot), 4))
for a, (_, r) in zip(np.atleast_1d(ax), spot.iterrows()):
        a.imshow(Image.open(r.image_path)); a.set_title(f"{r.image_path[-12:]}  {r.err_m:.0f} m"); a.axis("off")
        plt.show()

        # 2) is the GPS label believable? compare with the shots taken just before/after (same folder)
        full = pd.read_csv(TRAIN_CSV)
        near = full[full.image_path.str.contains("12_4__IMG_78")].sort_values("image_path")
        xy = M.latlon_to_m(__import__("torch").tensor(near[["Latitude", "Longitude"]].values)).numpy()
        near["east_m"], near["north_m"] = xy[:, 0].round(1), xy[:, 1].round(1)
        print(near[["image_path", "Latitude", "Longitude", "east_m", "north_m"]].to_string(index=False))

        # 3) where it is on campus: true spot (blue), predictions (orange), all training photos (grey)
        plt.figure(figsize=(6, 8))
        plt.scatter(full.Longitude, full.Latitude, s=2, c="lightgray")
        plt.scatter(spot.Longitude, spot.Latitude, s=40, c="tab:blue", label="true (label)")
        plt.scatter(spot.pred_lon, spot.pred_lat, s=40, c="tab:orange", label="predicted")
        for _, r in spot.iterrows():
                plt.plot([r.Longitude, r.pred_lon], [r.Latitude, r.pred_lat], "r-", lw=1)
                plt.gca().set_aspect(1 / np.cos(np.radians(39.95))); plt.legend(); plt.show()
                print(f"Google Maps: https://www.google.com/maps?q={spot.Latitude.mean():.6f},{spot.Longitude.mean():.6f}")

# 4) all training photos only (grey)
plt.figure(figsize=(6, 8))
plt.scatter(full.Longitude, full.Latitude, s=2, c="lightgray")
plt.gca().set_aspect(1 / np.cos(np.radians(39.95))); plt.legend(); plt.show()
print(f"Google Maps: https://www.google.com/maps?q={spot.Latitude.mean():.6f},{spot.Longitude.mean():.6f}")
