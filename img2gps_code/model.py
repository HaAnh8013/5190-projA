"""
model.py  --  Img2GPS (Project A)

Hybrid classification + regression geolocator:

  ResNet-50 backbone
     |-> cell logits   (K grid cells covering the campus box, ~20 m each)
     |-> cell offsets  (K x 2, a learned east/north correction inside each cell)

  prediction (meters) = sum_k softmax(logits)_k * (center_k + offset_k)
  -> converted back to raw [lat, lon] degrees in predict().

Everything the evaluator needs is hard-coded here: image normalization stats,
the local meter projection (LAT0/LON0) and the grid. Train with train.py,
which uses the SAME constants, so update them here before training if
train.py tells you to.
"""
from __future__ import annotations

import math
import os
from typing import Any, Iterable, List

import torch
import torch.nn.functional as F
from torch import nn
import torchvision

# ----------------------------- hard-coded constants ----------------------------- #
# Image normalization (ImageNet stats; inputs arrive as uint8 0..255)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# Local projection origin: approx. center of 33rd-34th / Walnut-Spruce block.
# train.py prints the center of YOUR data; paste it here if it differs by > ~30 m.
LAT0 = 39.9518
LON0 = -75.1915
M_PER_DEG_LAT = 111_320.0
M_PER_DEG_LON = 111_320.0 * math.cos(math.radians(LAT0))

# Grid in local meters (east = x, north = y), relative to (LAT0, LON0).
# The test box is ~200 m x ~350 m; this grid covers it with margin.
X_MIN, X_MAX = -200.0, 200.0
Y_MIN, Y_MAX = -260.0, 260.0
CELL = 20.0  # meters

BACKBONE = "resnet50"
# -------------------------------------------------------------------------------- #

NX = int(round((X_MAX - X_MIN) / CELL))
NY = int(round((Y_MAX - Y_MIN) / CELL))
NUM_CELLS = NX * NY


def latlon_to_m(latlon: torch.Tensor) -> torch.Tensor:
    """(N,2) [lat, lon] degrees -> (N,2) [east, north] meters."""
    lat, lon = latlon[..., 0], latlon[..., 1]
    return torch.stack([(lon - LON0) * M_PER_DEG_LON, (lat - LAT0) * M_PER_DEG_LAT], dim=-1)


def m_to_latlon(xy: torch.Tensor) -> torch.Tensor:
    """(N,2) [east, north] meters -> (N,2) [lat, lon] degrees."""
    x, y = xy[..., 0], xy[..., 1]
    return torch.stack([LAT0 + y / M_PER_DEG_LAT, LON0 + x / M_PER_DEG_LON], dim=-1)


def cell_centers() -> torch.Tensor:
    xs = X_MIN + CELL * (torch.arange(NX, dtype=torch.float32) + 0.5)
    ys = Y_MIN + CELL * (torch.arange(NY, dtype=torch.float32) + 0.5)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # (K,2)


def _make_backbone(name: str, pretrained: bool):
    if name == "resnet50":
        w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        net = torchvision.models.resnet50(weights=w)
    elif name == "resnet34":
        w = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.resnet34(weights=w)
    elif name == "resnet18":
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.resnet18(weights=w)
    else:
        raise ValueError(name)
    dim = net.fc.in_features
    net.fc = nn.Identity()
    return net, dim


class Model(nn.Module):
    def __init__(self, weights_path: str | None = None, pretrained: bool = False) -> None:
        super().__init__()
        self.backbone, dim = _make_backbone(BACKBONE, pretrained)
        self.dropout = nn.Dropout(0.2)
        self.cls_head = nn.Linear(dim, NUM_CELLS)
        self.off_head = nn.Linear(dim, NUM_CELLS * 2)
        nn.init.zeros_(self.off_head.weight)
        nn.init.zeros_(self.off_head.bias)
        # non-persistent: rebuilt from the constants above, never stored in model.pt
        self.register_buffer("centers", cell_centers(), persistent=False)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

        # Optional self-loading (evaluator passes a non-existent sentinel path -> skipped)
        if weights_path is None:
            weights_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pt")
        if weights_path and os.path.isfile(weights_path):
            sd = torch.load(weights_path, map_location="cpu")
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
            self.load_state_dict(sd, strict=False)
        self.eval()

    # ---------------------------------------------------------------- core
    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        is_u8 = x.dtype == torch.uint8
        x = x.float()
        if is_u8 or x.max() > 1.5:
            x = x / 255.0
        return (x - self.mean) / self.std

    def forward_parts(self, x: torch.Tensor):
        """x: already-normalized float (B,3,H,W). Returns logits (B,K), pred_m (B,2)."""
        f = self.dropout(self.backbone(x))
        logits = self.cls_head(f)
        off = torch.tanh(self.off_head(f).view(-1, NUM_CELLS, 2)) * CELL  # +-1 cell
        p = logits.float().softmax(dim=-1)
        pred_m = (p.unsqueeze(-1) * (self.centers.unsqueeze(0) + off.float())).sum(dim=1)
        return logits, pred_m

    def forward(self, x) -> torch.Tensor:
        """Raw uint8 / 0..255 images -> (B,2) [lat, lon] degrees."""
        x = self._to_batch(x)
        _, pred_m = self.forward_parts(self.normalize(x))
        return m_to_latlon(pred_m.double())

    # ---------------------------------------------------------------- evaluator API
    def _to_batch(self, batch) -> torch.Tensor:
        if isinstance(batch, torch.Tensor):
            x = batch if batch.dim() == 4 else batch.unsqueeze(0)
        else:
            x = torch.stack([torch.as_tensor(b) for b in batch], dim=0)
        if x.shape[-1] == 3 and x.shape[1] != 3:  # NHWC -> NCHW
            x = x.permute(0, 3, 1, 2)
        dev = self.cls_head.weight.device
        return x.to(dev)

    @torch.no_grad()
    def predict(self, batch: Iterable[Any]) -> List[List[float]]:
        was_training = self.training
        super().eval()
        out = self.forward(batch).cpu().tolist()
        if was_training:
            self.train()
        return out


def get_model() -> Model:
    return Model()
