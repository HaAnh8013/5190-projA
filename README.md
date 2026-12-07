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
| **Baseline** | ResNet-18, direct lat/lon regression, MSE, 2 epochs (only slightly better than predicting the mean) |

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
   ├── classifier: probabilities over 494 grid cells (20 m × 20 m covering the campus box)
   └── regressor:  (east, north) offset inside each cell, up to ±20 m
prediction (meters) = Σ_k p_k · (center_k + offset_k)  →  converted to [lat, lon]
```

- **Classification** handles look-alike spots well. Plain regression tends to predict a point halfway between two candidate places.
- **Offsets** give precision finer than the 20 m cells.
- **Training loss** = soft-label cross-entropy (Gaussian over nearby cells) + **distance in meters** (matches the metric).
- Coordinates are converted to a local east/north grid in meters around `LAT0, LON0` (1° of longitude ≠ 1° of latitude in meters).

### Augmentation: realistic changes only
Small tilt/perspective, reframing crops, brightness/contrast/gamma, white balance (color temperature), slight hue/saturation, motion/focus blur, sensor noise, downscaling, JPEG compression.
**Not used:** horizontal flips (they mirror the scene, so the GPS label becomes wrong), fake rain/snow/fog, cut-out boxes.
Optional: `weather_augment.py` makes realistic weather edits with InstructPix2Pix.

### Validation
- **Default:** holds out ~15% of *capture spots*, so the 8 views of one spot never end up in both train and validation.
- **Harder test:** `--val_pattern images_rachel` holds out one photographer's photos completely, which is closer to the hidden test.
- **Final model:** `--val_frac 0` trains on all photos.

---

## 3. Files

| File | Runs on | Purpose |
|---|---|---|
| `preprocess.py` | laptop + grader | `prepare_data()` for the grader; `build` command turns photo zips into JPGs + `metadata.csv` |
| `model.py` | Colab + grader | Model definition and hard-coded constants (`BACKBONE`, `LAT0`, `LON0`, grid, normalization) |
| `train.py` | Colab (GPU) | Training; saves `model*.pt` and `*_valsplit.csv` (held-out photos) |
| `analyze_errors.py` | Colab | Per-photo errors, worst photos grid, error map |
| `weather_augment.py` | Colab (optional) | Realistic weather variants (diffusion), labeled `synthetic=1` |
| `eval_project_a.py` | laptop / Colab | Course evaluator, used for local checks |
| `colab_train.ipynb` | Colab | End-to-end training notebook |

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
- Check: the number of photos skipped for "no GPS", and that coordinates are ≈ 39.95, −75.19.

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

Open `colab_train.ipynb` → Runtime → Change runtime type → **T4 GPU** → run top to bottom:

| Step | Output |
|---|---|
| 1. Settings + fresh copy | finds the code and `metadata.csv` automatically |
| 2. Train with validation | `/content/model_val.pt`, `/content/model_val_valsplit.csv`; prints **VAL mean** each epoch |
| 3. (optional) Photographer holdout | `/content/model_holdout.pt` |
| 4. Train on all photos | `/content/model_no_val.pt` ← **submit this** |
| 5. Save to Drive | `runs/<date-time>/` with both models, val lists, `model.py`, `preprocess.py`, `model.pt` |
| 6. Course evaluator | honest score on held-out photos |
| 7. Worst-case analysis | `errors.csv`, `worst_photos.jpg`, `error_map.png` |

Manual commands (inside the code folder):
```bash
python train.py --train_csv <CSV> --epochs 25 --bs 64 --out /content/model_val.pt                 # with validation
python train.py --train_csv <CSV> --val_pattern images_rachel --epochs 25 --out /content/model_holdout.pt
python train.py --train_csv <CSV> --epochs 25 --bs 64 --val_frac 0 --out /content/model_no_val.pt  # final
python analyze_errors.py --weights /content/model_val.pt --csv /content/model_val_valsplit.csv --out /content/errors_val
```
Useful flags: `--epochs`, `--lam` (distance-loss weight, default 1), `--sigma` (soft-label width, default 20 m), `--seed`, `--val_csv` (separate validation set).

Set `EPOCHS_FINAL` to roughly the epoch with the best VAL mean from step 2.

### 4.4 Laptop: check and submit

```bash
mkdir -p submission
cp runs/<date-time>/{model.py,preprocess.py,model.pt} submission/    # all from the SAME run
cd submission
python ../eval_project_a.py --model model.py --preprocess preprocess.py --weights model.pt \
       --csv ../dataset/train/metadata.csv
```
Then upload `model.py`, `preprocess.py`, and `model.pt` to the leaderboard.

---

## 5. Rules that prevent silent failures

- **`model.pt` only works with the `model.py` it was trained with.** If `BACKBONE`, `LAT0`/`LON0`, or the grid change, the grader loads only the matching keys, does so silently, and predictions become garbage.
- If `train.py` warns that the data center is far from `LAT0`/`LON0`, update them in `model.py` **before** training, then submit that `model.py`.
- Train from local disk (`/content/...`), never directly from the mounted Drive.
- Everything in `/content` is deleted when the Colab session ends, so copy results to Drive (step 5).

---

## 6. Results log

| Date | Model | Data | Own VAL mean | Leaderboard (`img_val`) |
|---|---|---|---|---|
| 2026-12-07 | ResNet-50 + grid/offset, 5 epochs (training stopped early) | 2,251 photos | 26.9 m | 35.16 m |
| | | | | |

Reference: always predicting the mean location gives ≈ 82 m on our validation split.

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
| Many photos with "no GPS" | Location was stripped on export → export originals with location data |
