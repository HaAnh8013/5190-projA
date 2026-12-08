# Img2GPS: predicting where on campus a photo was taken

CIS 5190 Project A, team **Hello Kitty**.

A model that takes a phone photo taken on Penn's campus and predicts its GPS position `[lat, lon]`.

---

## 1. Project spec

| | |
|---|---|
| **Task** | Image → `[latitude, longitude]` in raw degrees |
| **Region** | Penn campus block between **33rd & Walnut** and **34th & Spruce** (≈ 200 m × 350 m). Test photos are taken along walkways. |
| **Input size** | Images must be resized to **224 × 224** |
| **Metric** | **Mean Haversine distance in meters**, lower is better (R = 6,371,000 m) |
| **Test set** | Hidden; designed to test robustness to distribution shift (lighting, weather, phones, people). Its CSV has `Latitude`/`Longitude` set to 0, so code must not rely on them. |
| **Baseline** | ResNet-18, direct lat/lon regression, MSE, 2 epochs (126.4 m on the leaderboard) |
| **Grader limits** | Inference runs on CPU. There appears to be a ~7 s inference limit; our ResNet-50 takes ~4.0–4.6 s total (≈ 33–38 ms/image) on the ~120-image leaderboard set. |

### Required interface (what the grader calls)

**`preprocess.py`**
```python
def prepare_data(csv_path: str) -> (X, y)
```
- CSV columns: image path (`image_path` / `filepath` / `image` / `path` / `file_name`), latitude (`Latitude` / `latitude` / `lat`), longitude (`Longitude` / `longitude` / `lon`)
- `X`: inputs for `model.predict(batch)`, here a `uint8` tensor `(N, 3, 224, 224)`
- `y`: `(N, 2)` raw `[lat, lon]` degrees

**`model.py`** provides `get_model()` and a class `Model` that can be created with no arguments.
- The grader calls `model.predict(batch)` and expects one `[lat, lon]` pair in raw degrees per image.
- Normalization stats are **hard-coded** in `model.py`.

**`model.pt`**: a `state_dict` loaded on CPU with `torch.load` and a forgiving `load_state_dict` (keys must match `model.py`).

**Submission = `model.py` + `preprocess.py` + `model.pt`**, all three from the same training run.

---

## 2. Our approach

### Model: ResNet-50 + grid classifier + offset regressor

```
photo 224×224 → ResNet-50 (ImageNet-pretrained, fine-tuned) → 2048 features
   ├── classifier: probabilities over 520 grid cells (20 × 26 cells of 20 m × 20 m, covering
   │               [-200, 200] × [-260, 260] m around the origin, a margin around the campus box)
   └── regressor:  (east, north) offset inside each cell, up to ±20 m
prediction (meters) = Σ_k p_k · (center_k + offset_k)  →  converted to [lat, lon]
```

- **Classification** handles look-alike spots well. Plain regression tends to predict a point halfway between two candidate places.
- **Offsets** give precision finer than the 20 m cells.
- **Training loss** = soft-label cross-entropy (Gaussian over nearby cells, σ = 20 m) + **distance in meters** (matches the metric).
- Coordinates are converted to a local east/north grid in meters around `LAT0, LON0` = (39.9518, −75.1915) (1° of longitude ≠ 1° of latitude in meters).

### Augmentation: realistic changes only
Small tilt/perspective, reframing crops, brightness/contrast/gamma, white balance (color temperature), slight hue/saturation, motion/focus blur, sensor noise, downscaling, JPEG compression.
**Not used:** horizontal flips (they mirror the scene, so the GPS label becomes wrong), fake rain/snow/fog, cut-out boxes.
Optional: `weather_augment.py` makes realistic weather edits with InstructPix2Pix (not used in any submitted model).

### Validation and which checkpoint to submit
- **Default:** holds out ~15% of *capture spots* (8 m grid groups), so the views of one spot never end up in both train and validation. `train.py` saves the **best-validation epoch**.
- **Harder test:** `--val_pattern images_rachel` holds out one zip/photographer completely, which is closer to the hidden test.
- **All photos:** `--val_frac 0` has no validation, so it saves the **last** epoch. Our 25-epoch all-photos run scored worse on the leaderboard (40.6 m) than validation-selected checkpoints (35.2 m).
  **Submit the validation run's checkpoint (`model_val.pt`)**, or retrain on all photos only with `--epochs` set to the best validation epoch.

---

## 3. Files

| File | Runs on | Purpose |
|---|---|---|
| `preprocess.py` | laptop + grader | `prepare_data()` for the grader; `build` command turns photo zips into JPGs + `metadata.csv` |
| `model.py` | Colab + grader | Model definition and hard-coded constants (`BACKBONE`, `LAT0`, `LON0`, grid, normalization) |
| `train.py` | Colab (GPU) | Training; saves `model*.pt` and `*_valsplit.csv` (held-out photos) |
| `analyze_errors.py` | Colab | Per-photo errors, per-zip errors, worst-photos grid, error map |
| `analyze_data.py` | Colab | Close look at one failing spot: true vs predicted positions, neighbors' GPS labels, distance to the nearest training photo, error vs coverage for all held-out photos; maps show **training photos only** (grey) |
| `weather_augment.py` | Colab (optional) | Realistic weather variants (diffusion), labeled `synthetic=1` |
| `eval_project_a.py` | laptop / Colab | Course evaluator, used for local checks |
| `cis_5190_colab_training.ipynb` | Colab | End-to-end training notebook |

---

## 4. Instructions

### 4.1 Laptop: build the dataset

```bash
conda activate coding
pip install torch torchvision pillow pillow-heif pandas numpy

# Pass ALL photo zips (and/or folders) every time
python preprocess.py build --src images/*.zip --dst dataset/train
```
- Reads photos **directly from the zips** (no unzipping to disk), converts HEIC → upright JPG, shrinks to 640 px, and reads GPS from EXIF (or Google Takeout JSON).
- **Duplicates** across zips are skipped (identical file bytes, or same original filename + capture time).
- **Re-runs** skip photos already converted; `metadata.csv` always lists every photo.
- Options: `--workers 2` if the process gets killed (RAM), `--max-side 0` to keep full resolution.
- Check: the printed counts (photos written, duplicates skipped, "no GPS" skipped), and that coordinates are ≈ 39.95, −75.19.

### 4.2 Upload the data (pick one)

**Hugging Face (recommended)**: private dataset repo `5190-rjh-hello-kitty/5190-dataset`:
```python
from huggingface_hub import login, upload_folder
login()   # token with WRITE access to the org; never paste it into code or chat
upload_folder(folder_path="dataset", repo_id="5190-rjh-hello-kitty/5190-dataset",
              repo_type="dataset", allow_patterns=["train/**", "val/**"])
```
Download in Colab (add `HF_TOKEN` in Colab 🔑 Secrets):
```python
from huggingface_hub import snapshot_download
snapshot_download("5190-rjh-hello-kitty/5190-dataset", repo_type="dataset", local_dir="/content/data")
```

**Google Drive**: `cd dataset && zip -r ../dataset.zip . && cd ..`, then upload `dataset.zip` + `img2gps_code.zip` to `MyDrive/cis5190/images_hanna/`.
Watch for Drive creating `dataset (1).zip` instead of replacing the old file.

### 4.3 Colab: train (T4 GPU)

Open `cis_5190_colab_training.ipynb` → Runtime → Change runtime type → **T4 GPU**.
First, in the settings cell, set `DRIVE_DIR` (the Drive folder with `dataset.zip` and `img2gps_code.zip`) and un-comment `drive.mount(...)` in the first cell; set `HOLDOUT` (e.g. `images_rachel`) only if you run step 3. Then run top to bottom:

| Step | Output |
|---|---|
| 1. Settings + fresh copy | finds the code and `metadata.csv` automatically |
| 2. Train with validation | `/content/model_val.pt` (best epoch), `/content/model_val_valsplit.csv`; prints **VAL mean** each epoch ← **submit this** |
| 3. (optional) Photographer holdout | `/content/model_holdout.pt` |
| 4. (optional) Train on all photos | `/content/model_no_val.pt`; only useful with `EPOCHS_FINAL` = best epoch from step 2 |
| 5. Save to Drive | `runs/<date-time>/` with the models, val lists, `model.py`, `preprocess.py` |
| 6. Course evaluator | honest score on held-out photos |
| 7. Worst-case analysis | `errors.csv`, `worst_photos.jpg`, `error_map.png` |

Manual commands (inside the code folder):
```bash
python train.py --train_csv <CSV> --epochs 25 --bs 64 --out /content/model_val.pt                 # with validation
python train.py --train_csv <CSV> --val_pattern images_rachel --epochs 25 --out /content/model_holdout.pt
python train.py --train_csv <CSV> --epochs <BEST_EPOCH> --bs 64 --val_frac 0 --out /content/model_no_val.pt
python analyze_errors.py --weights /content/model_val.pt --csv /content/model_val_valsplit.csv --out /content/errors_val
python analyze_data.py --errors /content/errors_val/errors.csv --train_csv <CSV> --spot "12_4__IMG_782" --out /content/spot_check
```
Useful flags: `--epochs`, `--lam` (distance-loss weight, default 1), `--sigma` (soft-label width, default 20 m), `--seed`, `--val_csv` (separate validation set).

Note: the evaluator's `avg_infer_ms` in Colab (~170 ms/image on Colab's CPU) is much slower than the grader (~36 ms/image); use the leaderboard's timing for the time limit.

### 4.4 Laptop: check and submit

```bash
mkdir -p submission
cp runs/<date-time>/{model.py,preprocess.py} submission/          # from the SAME run as the weights
cp runs/<date-time>/model_val.pt submission/model.pt
# optional: halve the upload size (16-bit weights; scores identical to ~1 cm)
python -c "import torch; sd=torch.load('submission/model.pt',map_location='cpu'); torch.save({k:(v.half() if v.is_floating_point() else v) for k,v in sd.items()}, 'submission/model.pt')"
cd submission
python ../eval_project_a.py --model model.py --preprocess preprocess.py --weights model.pt \
       --csv ../dataset/train/metadata.csv
```
Then upload `model.py`, `preprocess.py`, and `model.pt` to the leaderboard. After upload the status shows **PENDING** while the job waits in the queue; don't resubmit.

---

## 5. Rules that prevent silent failures

- **`model.pt` only works with the `model.py` it was trained with.** If `BACKBONE`, `LAT0`/`LON0`, or the grid change, the grader loads only the matching keys, does so silently, and predictions become garbage.
- If `train.py` warns that the data center is far from `LAT0`/`LON0`, update them in `model.py` **before** training, then submit that `model.py`.
- Keep track of which file was submitted: save each submitted `model.pt` under a name with the date/time and the run it came from.
- Train from local disk (`/content/...`), never directly from the mounted Drive.
- Everything in `/content` is deleted when the Colab session ends, so copy results to Drive (step 5).

---

## 6. Results log

| Date (ET) | Model / checkpoint | Data | Own VAL (251 held-out spots photos) | Leaderboard (`img_val`, ~120 photos) |
|---|---|---|---|---|
| Nov 1 | Course baseline (ResNet-18, MSE) | | | 126.38 m |
| Dec 6 | Frozen CLIP + GeoCLIP-style head | earlier 1,969-photo set | different split (see report) | 135.00 m |
| Dec 7, 12:16 pm | ResNet-50 hybrid, validation-selected checkpoint (**exact run to confirm**) | 2,251 photos | TBC | **35.16 m** (best) |
| Dec 7, 6:52 / 8:27 / 8:36 pm | ResNet-50 hybrid, most likely all photos, last of 25 epochs (`--val_frac 0`); 8:36 pm = 16-bit copy | 2,251 photos | – | 40.63 / 40.63 / 40.64 m |
| Dec 8 | ResNet-50 hybrid, 25 epochs, **best epoch 17** (`model_val.pt`) | 2,000 train / 251 val | **15.7 m** (median 11.7, p90 32.4, max 143.8) | not yet submitted |
| Dec 8 | ResNet-50 hybrid, all photos, last of 25 epochs (`model_no_val.pt`) | 2,251 photos | – (3.4 m on its own training photos; not a validation score) | not yet submitted |

Reference: always predicting the training mean gives 82.0 m on our validation split.

### Error analysis of `model_val.pt` (Dec 8, `analyze_errors.py` + `analyze_data.py`)
- Mean 15.7 m, median 11.7 m, p90 32.4 m, max 143.8 m. Without the worst 10% of photos: 11.8 m; the worst 10% cause 33% of the total error.
- Training error vs held-out error: 3.4 m on training photos (all-photos model) vs 15.7 m on unseen spots vs ~35 m on the leaderboard → limited by generalization, not capacity.
- By source folder: Hanna's main sessions (`images`) 11.9 m (107 photos), Hanna's `12_4` folder (`images_hanna`) 28.8 m (21; ≈16 m without one spot), Rachel (`images_rachel`) 16.9 m (123). Hanna overall ≈ 14.7 m.
- Failures cluster by spot: consecutive shots of one spot fail together. Worst spot: 34th St sidewalk at the block's west edge (`images_hanna/12_4/IMG_7818–7825`, ≈ 30 m north of Spruce). All 8 GPS labels agree within ~1 m (not label noise). Views looking along/across the street (bike lane, bollards, identical trees, streetlights, at night) are off by 46–144 m and all predicted further north on the same sidewalk; views of the adjacent building's covered walkway are within 16–20 m. The spot-grouped split held out this spot and its neighbor, so the nearest training photos may be far away; check with `analyze_data.py` (error vs distance to the nearest training photo).

---

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `killed` during `preprocess.py build` | Out of RAM → `--workers 2` |
| `No space left on device` | Delete `dataset/train/_extracted` (old version leftovers); the current version doesn't unzip to disk |
| Colab "Connecting…" / "Failed to assign a backend" | No free GPU → retry later, use Kaggle (free T4), or CPU with `BACKBONE = "resnet18"` |
| `nvidia-smi: command not found` | Not on a GPU runtime → Runtime → Change runtime type → T4 GPU |
| `can't open file .../train.py` or `metadata.csv` not found | Zip folder layout differs → `!find /content -name train.py -not -path "*/drive/*"` |
| `No module named albumentations` | Run the `pip install` cell again (needed after every restart) |
| `No module named torch` on laptop | `conda activate coding` |
| Hugging Face 401 | Invalid or old token → `hf auth logout && hf auth login`; check `echo $HF_TOKEN` isn't overriding it |
| Hugging Face 403 | Token lacks write access to the org, or your org role is read-only |
| Leaderboard upload slow | Upload the 16-bit `model.pt` (~51 MB, see 4.4) |
| Leaderboard stuck at "PENDING" | Queued behind other teams; wait, don't resubmit |
| Many photos with "no GPS" | Location was stripped on export → export originals with location data |
