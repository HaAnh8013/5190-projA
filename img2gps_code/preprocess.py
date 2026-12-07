"""
preprocess.py  --  Img2GPS (Project A)

Two jobs:

1) prepare_data(csv_path) -> (X, y)      <- called by the evaluation backend
     X : uint8 tensor  (N, 3, 224, 224)   raw RGB pixels, NOT normalized
         (model.py holds the hard-coded normalization stats)
     y : float64 tensor (N, 2)            [lat, lon] in raw degrees
         (in the hidden test CSV these are zeros; nothing here depends on them)

2) Command-line tool to build a training set from your phone photos:
     - converts HEIC/HEIF -> JPG (and optionally shrinks them so uploads are fast)
     - reads GPS from EXIF and writes a CSV in the format the backend expects

   python preprocess.py build --src photos.zip --dst data/train/
   python preprocess.py build --src day1.zip day2.zip more_photos/ --dst data/train/
   python preprocess.py heic2jpg --src photos.zip --dst jpgs/          (conversion only)

   Photos are read directly from the zips (nothing is unzipped to disk). Pass ALL zips
   every time: photos that appear in several zips are kept once, and photos already
   converted by an earlier run are not converted again.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import os
import shutil
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

# HEIC support is optional: the grading server may not have pillow-heif installed.
try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIF_OK = True
except Exception:  # pragma: no cover
    HEIF_OK = False

IMG_SIZE = 224
IMAGE_COLS = ["image_path", "filepath", "image", "path", "file_name"]
LAT_COLS = ["Latitude", "latitude", "lat"]
LON_COLS = ["Longitude", "longitude", "lon"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"}


# --------------------------------------------------------------------------- #
# Shared image loading (used by prepare_data AND train.py so they match)
# --------------------------------------------------------------------------- #
def load_image(path: str, size: Optional[int] = IMG_SIZE) -> np.ndarray:
    """Open any supported image, fix phone rotation, RGB, squash-resize to size x size.
    Returns HxWx3 uint8. size=None keeps the original resolution."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)  # phones store rotation in EXIF
        im = im.convert("RGB")
        if size is not None:
            im = im.resize((size, size), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8).copy()


def _resolve_column(columns: List[str], aliases: List[str]) -> str:
    for name in aliases:
        if name in columns:
            return name
    raise KeyError(f"Could not find any of the columns {aliases} in {columns}")


def _resolve_path(p: str, csv_dir: str) -> str:
    p = str(p)
    if os.path.isabs(p) and os.path.exists(p):
        return p
    for cand in (os.path.join(csv_dir, p), p, os.path.join(csv_dir, os.path.basename(p))):
        if os.path.exists(cand):
            return cand
    # HEIC listed in CSV but converted to jpg (or vice versa)
    stem = os.path.splitext(os.path.join(csv_dir, p))[0]
    for ext in (".jpg", ".jpeg", ".JPG", ".png", ".heic", ".HEIC"):
        if os.path.exists(stem + ext):
            return stem + ext
    return os.path.join(csv_dir, p)


def read_csv(csv_path: str) -> Tuple[List[str], np.ndarray]:
    """Returns (absolute image paths, Nx2 float array of [lat, lon])."""
    df = pd.read_csv(csv_path)
    cols = df.columns.tolist()
    img_col = _resolve_column(cols, IMAGE_COLS)
    lat_col = _resolve_column(cols, LAT_COLS)
    lon_col = _resolve_column(cols, LON_COLS)
    csv_dir = os.path.dirname(os.path.abspath(csv_path))
    paths = [_resolve_path(p, csv_dir) for p in df[img_col].tolist()]
    latlon = df[[lat_col, lon_col]].to_numpy(dtype=np.float64)
    return paths, latlon


def load_images_parallel(paths: List[str], size: int = IMG_SIZE, workers: int = 8) -> np.ndarray:
    def _one(p):
        try:
            return load_image(p, size)
        except Exception as e:  # never crash grading on one bad file
            print(f"[preprocess] WARNING: could not read {p}: {e}", file=sys.stderr)
            return np.zeros((size, size, 3), dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        imgs = list(ex.map(_one, paths))
    return np.stack(imgs, axis=0) if imgs else np.zeros((0, size, size, 3), np.uint8)


# --------------------------------------------------------------------------- #
# Backend entry point
# --------------------------------------------------------------------------- #
def prepare_data(csv_path: str) -> Tuple[torch.Tensor, torch.Tensor]:
    paths, latlon = read_csv(csv_path)
    imgs = load_images_parallel(paths, IMG_SIZE)                 # N,224,224,3 uint8
    X = torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous()  # N,3,224,224 uint8
    y = torch.from_numpy(latlon)                                 # N,2 raw degrees
    return X, y


# --------------------------------------------------------------------------- #
# EXIF GPS + HEIC conversion utilities (dataset building)
# --------------------------------------------------------------------------- #
def _to_float(x) -> float:
    try:
        return float(x)
    except TypeError:  # (num, den) tuple in old Pillow
        return float(x[0]) / float(x[1])


def read_gps(path: str) -> Optional[Tuple[float, float]]:
    """Return (lat, lon) in degrees from EXIF, or None."""
    try:
        with Image.open(path) as im:
            gps = im.getexif().get_ifd(0x8825)
    except Exception:
        return None
    if not gps or 2 not in gps or 4 not in gps:
        return None

    def dms(v):
        d, m, s = (_to_float(t) for t in v)
        return d + m / 60.0 + s / 3600.0

    lat, lon = dms(gps[2]), dms(gps[4])
    if str(gps.get(1, "N")).upper().startswith("S"):
        lat = -lat
    if str(gps.get(3, "E")).upper().startswith("W"):
        lon = -lon
    if lat == 0.0 and lon == 0.0:
        return None
    return lat, lon


def convert_to_jpg(src: str, dst: str, max_side: Optional[int] = None, quality: int = 92) -> None:
    """HEIC/HEIF/PNG/JPG -> upright JPG (EXIF kept, orientation reset to 1).
    Shrinks BEFORE rotating/converting so only one full-size copy is ever in memory,
    and writes atomically (tmp file + rename) so a killed run never leaves half files."""
    with Image.open(src) as im:
        exif = im.getexif()
        if max_side and max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.LANCZOS, reducing_gap=3.0)  # in place
        im = ImageOps.exif_transpose(im).convert("RGB")
        exif[0x0112] = 1  # already rotated upright
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        tmp = dst + ".part"
        im.save(tmp, "JPEG", quality=quality, exif=exif.tobytes())
    os.replace(tmp, dst)


def _list_images(src: str) -> List[str]:
    out = []
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d != "__MACOSX"]
        for f in files:
            if os.path.splitext(f)[1].lower() in IMG_EXTS and not f.startswith("._"):
                out.append(os.path.join(root, f))
    return sorted(out)


# ----------------------------------------------------------------------------- sources
# Photos are read straight out of the zip files (nothing is unzipped to disk),
# so the only disk space needed is for the small output JPGs.
_tls = threading.local()


def _zip_handle(path: str) -> zipfile.ZipFile:
    cache = getattr(_tls, "zips", None)
    if cache is None:
        cache = _tls.zips = {}
    if path not in cache:
        cache[path] = zipfile.ZipFile(path)
    return cache[path]


def _iter_sources(srcs: List[str], tmp_dir: str):
    """Yield dicts {kind, path, member, label, names} for every image in the given
    folders / zip files (zips inside folders or zips are handled too)."""
    zips, used_stems = [], set()
    for s in srcs:
        s = os.path.abspath(os.path.expanduser(s))
        if os.path.isdir(s):
            for p in _list_images(s):
                yield {"kind": "file", "path": p, "member": None,
                       "label": os.path.relpath(p, s).replace(os.sep, "__")}
            for r, dirs, files in os.walk(s):
                dirs[:] = [d for d in dirs if d != "__MACOSX"]
                zips += [os.path.join(r, f) for f in files
                         if f.lower().endswith(".zip") and not f.startswith("._")]
        elif zipfile.is_zipfile(s):
            zips.append(s)
        else:
            print(f"WARNING: {s} is neither a folder nor a zip file, skipped")
    while zips:
        z = zips.pop(0)
        if not zipfile.is_zipfile(z):
            continue
        stem = os.path.splitext(os.path.basename(z))[0]
        k = 1
        while stem in used_stems:
            k += 1
            stem = f"{os.path.splitext(os.path.basename(z))[0]}_{k}"
        used_stems.add(stem)
        with zipfile.ZipFile(z) as zf:
            infos = [i for i in zf.infolist() if not i.is_dir()]
            names = {i.filename for i in infos}
            n_img = 0
            for i in infos:
                parts = i.filename.split("/")
                if "__MACOSX" in parts or parts[-1].startswith("._"):
                    continue
                ext = os.path.splitext(parts[-1])[1].lower()
                if ext == ".zip":   # nested zip: copy just that file out, process later
                    os.makedirs(tmp_dir, exist_ok=True)
                    out = os.path.join(tmp_dir, f"{stem}__{parts[-1]}")
                    with zf.open(i) as src, open(out, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    zips.append(out)
                elif ext in IMG_EXTS:
                    n_img += 1
                    yield {"kind": "zip", "path": z, "member": i.filename, "names": names,
                           "label": stem + "__" + i.filename.replace("/", "__")}
        print(f"  {os.path.basename(z)}: {n_img} images", flush=True)


def _read_bytes(item) -> bytes:
    if item["kind"] == "file":
        with open(item["path"], "rb") as fh:
            return fh.read()
    with _zip_handle(item["path"]).open(item["member"]) as fh:
        return fh.read()


def _gps_from_json(meta: dict) -> Optional[Tuple[float, float]]:
    for key in ("geoDataExif", "geoData"):
        g = meta.get(key) or {}
        lat, lon = g.get("latitude", 0.0), g.get("longitude", 0.0)
        if lat and lon:
            return float(lat), float(lon)
    return None


def read_gps_sidecar(path: str) -> Optional[Tuple[float, float]]:
    """Google Takeout sometimes strips EXIF GPS and puts it in a JSON next to the photo."""
    cands = [path + ".json", os.path.splitext(path)[0] + ".json"] + \
        sorted(glob.glob(glob.escape(path) + ".*.json"))
    for c in cands:
        if os.path.isfile(c):
            try:
                with open(c) as fh:
                    g = _gps_from_json(json.load(fh))
                if g:
                    return g
            except Exception:
                pass
    return None


def _gps_sidecar_in_zip(item) -> Optional[Tuple[float, float]]:
    m, names = item["member"], item["names"]
    cands = [m + ".json", os.path.splitext(m)[0] + ".json"] + \
        sorted(n for n in names if n.startswith(m + ".") and n.endswith(".json"))
    for c in cands:
        if c in names:
            try:
                with _zip_handle(item["path"]).open(c) as fh:
                    g = _gps_from_json(json.load(fh))
                if g:
                    return g
            except Exception:
                pass
    return None


def _photo_keys(data: bytes, filename: str) -> List[str]:
    """Keys that identify the same photo across zips: identical bytes, or the same
    original file name + capture time (catches re-exported copies too)."""
    keys = ["md5:" + hashlib.md5(data).hexdigest()]
    try:
        with Image.open(io.BytesIO(data)) as im:
            sub = im.getexif().get_ifd(0x8769)
        t = sub.get(0x9003)
        if t:
            stem = os.path.splitext(os.path.basename(filename))[0].lower()
            keys.append(f"shot:{stem}|{t}|{sub.get(0x9291, '')}")
    except Exception:
        pass
    return keys


def build_dataset(srcs, dst: str, max_side: Optional[int] = 640, workers: Optional[int] = None) -> str:
    """Folders / zip files of photos -> dst/images/*.jpg + dst/metadata.csv.
    Pass ALL your zips every time: duplicates across zips are skipped, photos already
    converted in an earlier run are not converted again, and the CSV lists every photo."""
    if isinstance(srcs, str):
        srcs = [srcs]
    if not HEIF_OK:
        print("WARNING: pillow-heif not installed -> HEIC files will be skipped "
              "(pip install pillow-heif)")
    # each worker holds one full-size decoded photo (~100-400 MB for 12-48 MP): keep this modest
    workers = workers or min(4, os.cpu_count() or 4)
    img_dir = os.path.join(dst, "images")
    tmp_dir = os.path.join(dst, "_tmp_nested_zips")
    os.makedirs(img_dir, exist_ok=True)
    shutil.rmtree(os.path.join(dst, "_extracted"), ignore_errors=True)  # leftovers of old versions
    t0 = time.time()
    print("reading zip contents ...", flush=True)
    items = list(_iter_sources(srcs, tmp_dir))
    print(f"found {len(items)} images; converting with {workers} threads ...", flush=True)

    seen, lock = set(), threading.Lock()

    def _one(item):
        label = item["label"]
        try:
            data = _read_bytes(item)
        except Exception as e:
            return None, f"unreadable: {label}: {e}"
        keys = _photo_keys(data, item["member"] or item["path"])
        with lock:
            if any(k in seen for k in keys):
                return None, "dup"
            seen.update(keys)
        gps = read_gps(io.BytesIO(data))
        if gps is None:
            gps = read_gps_sidecar(item["path"]) if item["kind"] == "file" else _gps_sidecar_in_zip(item)
        if gps is None:
            return None, f"no GPS: {label}"
        name = os.path.splitext(label)[0] + ".jpg"
        out = os.path.join(img_dir, name)
        try:
            if not os.path.exists(out):          # resume: skip photos already converted
                convert_to_jpg(io.BytesIO(data), out, max_side)
        except Exception as e:
            return None, f"failed: {label}: {e}"
        return {"image_path": f"images/{name}", "Latitude": gps[0], "Longitude": gps[1]}, None

    rows, problems, dups = [], [], 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (row, err) in enumerate(ex.map(_one, items), 1):
            if row:
                rows.append(row)
            elif err == "dup":
                dups += 1
            else:
                problems.append(err)
            if i % 100 == 0 or i == len(items):
                el = time.time() - t0
                print(f"  {i}/{len(items)}  ({el:.0f}s elapsed, ~{el / i * (len(items) - i):.0f}s left)", flush=True)

    rows.sort(key=lambda r: r["image_path"])
    csv_path = os.path.join(dst, "metadata.csv")
    pd.DataFrame(rows, columns=["image_path", "Latitude", "Longitude"]).to_csv(csv_path, index=False)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"{len(rows)} images in {img_dir}; CSV: {csv_path}  ({time.time() - t0:.0f}s)")
    if dups:
        print(f"{dups} duplicate photos (same photo in more than one zip/folder) skipped")
    if problems:
        print(f"{len(problems)} skipped (first 10):")
        for p in problems[:10]:
            print("   ", p)
        if sum(p.startswith("no GPS") for p in problems) > 0.5 * max(1, len(items)):
            print("Most photos have no GPS: location was probably stripped on export/sharing. "
                  "Export originals with location (e.g. iCloud 'Download Originals', or AirDrop "
                  "with Options > All Photos Data / Include Location).")
    return csv_path


def heic_to_jpg(srcs, dst: str, max_side: Optional[int] = None, workers: Optional[int] = None) -> None:
    if isinstance(srcs, str):
        srcs = [srcs]
    tmp_dir = os.path.join(dst, "_tmp_nested_zips")
    items = [it for it in _iter_sources(srcs, tmp_dir) if it["label"].lower().endswith((".heic", ".heif"))]

    def _one(item):
        out = os.path.join(dst, os.path.splitext(item["label"])[0] + ".jpg")
        if not os.path.exists(out):
            convert_to_jpg(io.BytesIO(_read_bytes(item)), out, max_side)

    with ThreadPoolExecutor(max_workers=workers or min(4, os.cpu_count() or 4)) as ex:
        list(ex.map(_one, items))
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"converted {len(items)} HEIC files -> {dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="photos (folders or .zip) -> JPGs + metadata.csv")
    b.add_argument("--src", required=True, nargs="+", help="folder(s) and/or .zip file(s)")
    b.add_argument("--dst", required=True)
    b.add_argument("--max-side", type=int, default=640, help="0 = keep full resolution")
    b.add_argument("--workers", type=int, default=None, help="parallel conversions (default 4; lower it if the process gets killed)")
    h = sub.add_parser("heic2jpg", help="convert HEIC/HEIF (folders or .zip) to JPG only")
    h.add_argument("--src", required=True, nargs="+")
    h.add_argument("--dst", required=True)
    h.add_argument("--max-side", type=int, default=0)
    h.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    ms = a.max_side or None
    if a.cmd == "build":
        build_dataset(a.src, a.dst, ms, a.workers)
    else:
        heic_to_jpg(a.src, a.dst, ms, a.workers)
