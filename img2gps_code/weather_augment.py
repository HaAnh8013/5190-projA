"""
weather_augment.py  --  realistic weather / lighting variants with a diffusion model
(run once on a Colab GPU, BEFORE training)

Uses InstructPix2Pix to edit real photos ("make it rainy", "make it dusk", ...)
while keeping buildings and layout in place. Each edited image keeps the SAME
GPS label as its source and is marked synthetic=1, so train.py never uses it for
validation.

  pip install diffusers transformers accelerate
  python weather_augment.py --csv data/train/metadata.csv --out data/weather_aug \
                            --frac 0.2 --variants 1

Then train with both CSVs:
  python train.py --train_csv data/train/metadata.csv data/weather_aug/metadata.csv

ALWAYS look through data/weather_aug/preview.jpg (and some images): if a prompt
changes buildings / adds objects, drop it or raise --image_guidance.
Speed on a T4: about 2-4 s per image at 512 px / 20 steps.
"""
from __future__ import annotations

import argparse
import os
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image

from preprocess import load_image, read_csv

PROMPTS = {
    "overcast": "make it a cloudy overcast day with soft diffuse light",
    "rain": "make it a rainy day with wet reflective pavement and grey sky",
    "dusk": "make it dusk in the evening with streetlights on",
    "sunny": "make it a bright sunny day with strong shadows",
    "snow": "add a thin layer of snow on the ground and grass, winter",
    "autumn": "make the trees have autumn leaves",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frac", type=float, default=0.2, help="fraction of source images to edit")
    ap.add_argument("--variants", type=int, default=1, help="edits per selected image")
    ap.add_argument("--prompts", nargs="+", default=list(PROMPTS), choices=list(PROMPTS))
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--guidance", type=float, default=7.0, help="text strength")
    ap.add_argument("--image_guidance", type=float, default=1.6,
                    help="faithfulness to the original (higher = fewer changes; 1.4-2.0)")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from diffusers import StableDiffusionInstructPix2PixPipeline, EulerAncestralDiscreteScheduler

    random.seed(args.seed)
    paths, latlon = read_csv(args.csv)
    idx = random.sample(range(len(paths)), max(1, int(len(paths) * args.frac)))
    jobs = [(i, random.choice(args.prompts)) for i in idx for _ in range(args.variants)]
    print(f"{len(jobs)} edits from {len(idx)} source images")

    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        "timbrooks/instruct-pix2pix", torch_dtype=torch.float16, safety_checker=None)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)

    img_dir = os.path.join(args.out, "images")
    os.makedirs(img_dir, exist_ok=True)
    rows, previews = [], []
    gen = torch.Generator("cuda").manual_seed(args.seed)
    for b in range(0, len(jobs), args.bs):
        chunk = jobs[b:b + args.bs]
        srcs = [Image.fromarray(load_image(paths[i], None)) for i, _ in chunk]
        sizes = [s.size for s in srcs]
        ins = [s.resize((args.size, args.size), Image.BICUBIC) for s in srcs]
        outs = pipe([PROMPTS[p] for _, p in chunk], image=ins, num_inference_steps=args.steps,
                    guidance_scale=args.guidance, image_guidance_scale=args.image_guidance,
                    generator=gen).images
        for (i, p), o, (w, h), s in zip(chunk, outs, sizes, ins):
            scale = args.size / max(w, h)  # restore aspect ratio at ~512 long side
            o = o.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BICUBIC)
            name = f"{os.path.splitext(os.path.basename(paths[i]))[0]}_{p}_{len(rows)}.jpg"
            o.save(os.path.join(img_dir, name), quality=92)
            rows.append({"image_path": f"images/{name}", "Latitude": latlon[i, 0],
                         "Longitude": latlon[i, 1], "synthetic": 1, "source": paths[i], "prompt": p})
            if len(previews) < 8:
                previews.append(np.concatenate([np.asarray(s.resize((256, 256))),
                                                np.asarray(o.resize((256, 256)))], axis=1))
        print(f"  {min(b + args.bs, len(jobs))}/{len(jobs)}", flush=True)

    pd.DataFrame(rows).to_csv(os.path.join(args.out, "metadata.csv"), index=False)
    if previews:
        Image.fromarray(np.concatenate(previews, axis=0)).save(os.path.join(args.out, "preview.jpg"))
    print(f"done -> {args.out}/metadata.csv  (check {args.out}/preview.jpg: left=original, right=edit)")


if __name__ == "__main__":
    main()
