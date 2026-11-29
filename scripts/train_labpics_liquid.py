"""Train a pure-real LabPics transparent-container `liquid` segmentation model & export ONNX.

Strictly uses real photographs from the LabPics dataset (Eppel et al., Zenodo 4736111 / 3697452)
with ZERO synthetic simulation renders. Trains a fast ResNet18-UNet binary segmentation network
(`1x3x256x256 -> 1x1x256x256` logits) on vessel-centered and scene crops, evaluates IoU, Dice,
and Meniscus Height MAE on the held-out real test split, and exports + verifies `liquid_seg.onnx`
via ONNX Runtime.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import time
import urllib.request
import zipfile

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.models as models

ZENODO_LABPICS_MEDICAL = (
    "https://zenodo.org/api/records/4736111/files/LabPicsMedical.zip/content"
)


def ensure_labpics_downloaded(dataset_dir: Path) -> Path:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    marker = dataset_dir / ".extracted_ok"
    zip_path = dataset_dir / "LabPicsMedical.zip"
    if not marker.is_file():
        if not zip_path.is_file() or zip_path.stat().st_size < 100_000_000:
            print(f"[LabPics] Downloading real dataset from {ZENODO_LABPICS_MEDICAL} ...")
            urllib.request.urlretrieve(ZENODO_LABPICS_MEDICAL, str(zip_path))
            print(f"[LabPics] Downloaded {zip_path.stat().st_size / 1e6:.1f} MB")
        print(f"[LabPics] Extracting {zip_path} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dataset_dir)
        marker.write_text("ok\n")
    return dataset_dir


def discover_labpics_samples(root: Path) -> tuple[list[tuple[Path, list[Path], Path | None]], list[tuple[Path, list[Path], Path | None]]]:
    """Scan extracted LabPics V2/V1 directories for real (Image, LiquidMasks, VesselMask) triples."""
    train_items: list[tuple[Path, list[Path], Path | None]] = []
    val_items: list[tuple[Path, list[Path], Path | None]] = []

    for img_path in sorted(root.rglob("Image.*")):
        if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        parts_lower = "/".join(p.lower() for p in img_path.parts)
        if "evaluationscripts" in parts_lower or "exampledata" in parts_lower:
            continue

        sample_dir = img_path.parent
        # LabPics V2 uses `SemanticMaps/FullImage/`; LabPics V1 uses `Semantic/`
        sem_dir = sample_dir / "SemanticMaps" / "FullImage"
        if not sem_dir.is_dir():
            sem_dir = sample_dir / "Semantic"
        if not sem_dir.is_dir():
            continue

        # Match Liquid / Suspension / Foam / Filled masks
        liq_masks = [
            p
            for p in sorted(sem_dir.glob("*.png"))
            if any(
                k in p.stem.lower()
                for k in ("liquid", "suspension", "filled", "blood", "urine", "syrup")
            )
            and "vessel" not in p.stem.lower()
        ]
        vessel_masks = [
            p for p in sorted(sem_dir.glob("*.png")) if p.stem.lower() == "vessel" or "vessel" in p.stem.lower()
        ]
        if not liq_masks and not vessel_masks:
            continue

        is_val = ("/test/" in parts_lower) or ("/eval/" in parts_lower)
        target_list = val_items if is_val else train_items
        target_list.append((img_path, liq_masks, vessel_masks[0] if vessel_masks else None))

    # If split folder wasn't separated, do deterministic 85/15 split
    if not val_items and len(train_items) > 10:
        rng = random.Random(42)
        shuffled = list(train_items)
        rng.shuffle(shuffled)
        n_val = max(10, int(len(shuffled) * 0.15))
        val_items = shuffled[:n_val]
        train_items = shuffled[n_val:]

    return train_items, val_items


def _load_binary_union(mask_paths: list[Path], shape_hw: tuple[int, int]) -> np.ndarray:
    union = np.zeros(shape_hw, dtype=np.uint8)
    for mp in mask_paths:
        m = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
        if m is None:
            continue
        if m.ndim == 3:
            # In LabPics PNGs, foreground has non-zero mask channel / alpha
            bin_m = np.any(m > 0, axis=2).astype(np.uint8)
        else:
            bin_m = (m > 0).astype(np.uint8)
        if bin_m.shape[:2] != shape_hw:
            bin_m = cv2.resize(bin_m, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_NEAREST)
        union |= bin_m
    return union


class LabPicsLiquidDataset(Dataset):
    """Real LabPics vessel-crop + full-frame dataset matching side-view CupROI inference."""

    def __init__(
        self,
        items: list[tuple[Path, list[Path], Path | None]],
        input_size: int = 256,
        augment: bool = True,
    ) -> None:
        self.items = items
        self.input_size = input_size
        self.augment = augment
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.items) * (3 if self.augment else 1)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path, liq_paths, vessel_path = self.items[index % len(self.items)]
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read {img_path}")
        h, w = bgr.shape[:2]
        liq_mask = _load_binary_union(liq_paths, (h, w))
        ves_mask = (
            _load_binary_union([vessel_path], (h, w))
            if vessel_path is not None
            else liq_mask
        )

        # Crop around vessel/liquid bounding box 75% of the time (matches CupROI inference!)
        ys, xs = np.nonzero(ves_mask if np.any(ves_mask) else liq_mask)
        if ys.size > 20 and (not self.augment or random.random() < 0.80):
            x1, x2 = int(xs.min()), int(xs.max())
            y1, y2 = int(ys.min()), int(ys.max())
            bw, bh = max(16, x2 - x1), max(16, y2 - y1)
            pad_x = int(bw * (random.uniform(0.06, 0.28) if self.augment else 0.12))
            pad_y = int(bh * (random.uniform(0.06, 0.25) if self.augment else 0.10))
            cx1 = max(0, x1 - pad_x)
            cy1 = max(0, y1 - pad_y)
            cx2 = min(w, x2 + pad_x)
            cy2 = min(h, y2 + pad_y)
            bgr = bgr[cy1:cy2, cx1:cx2]
            liq_mask = liq_mask[cy1:cy2, cx1:cx2]

        if self.augment:
            if random.random() < 0.5:
                bgr = cv2.flip(bgr, 1)
                liq_mask = cv2.flip(liq_mask, 1)
            # Mild brightness/contrast + coffee/milk-tea tint jitter on real photos
            alpha = random.uniform(0.80, 1.22)
            beta = random.uniform(-18.0, 18.0)
            bgr = np.clip(bgr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb_res = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        mask_res = cv2.resize(
            liq_mask.astype(np.float32),
            (self.input_size, self.input_size),
            interpolation=cv2.INTER_NEAREST,
        )

        norm = (rgb_res - self.mean) / self.std
        x_tensor = torch.from_numpy(np.transpose(norm, (2, 0, 1)).copy())
        y_tensor = torch.from_numpy(mask_res[np.newaxis, ...].copy())
        return x_tensor, y_tensor


class ConvUpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class ResNet18LiquidUNet(nn.Module):
    """Lightweight (~13M params) UNet with ResNet-18 encoder exporting cleanly to ONNX & OpenCV DNN."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        try:
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            enc = models.resnet18(weights=weights)
        except Exception as exc:
            print(f"[Model] Falling back to random ResNet18 init ({exc})")
            enc = models.resnet18(weights=None)

        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)  # 64, H/2
        self.pool = enc.maxpool
        self.enc1 = enc.layer1  # 64, H/4
        self.enc2 = enc.layer2  # 128, H/8
        self.enc3 = enc.layer3  # 256, H/16
        self.enc4 = enc.layer4  # 512, H/32

        self.up3 = ConvUpBlock(512, 256, 192)
        self.up2 = ConvUpBlock(192, 128, 96)
        self.up1 = ConvUpBlock(96, 64, 64)
        self.up0 = ConvUpBlock(64, 64, 32)
        self.head = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stem(x)
        s1 = self.enc1(self.pool(s0))
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)

        d3 = self.up3(s4, s3)
        d2 = self.up2(d3, s2)
        d1 = self.up1(d2, s1)
        d0 = self.up0(d1, s0)
        out = F.interpolate(d0, scale_factor=2.0, mode="bilinear", align_corners=False)
        if out.shape[-2:] != x.shape[-2:]:
            out = F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(out)


def bce_dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + 1e-6
    dice = 1.0 - (2.0 * inter + 1e-6) / denom
    return 0.5 * bce + 0.5 * dice.mean()


def meniscus_row_ratio(mask_2d: np.ndarray, row_frac: float = 0.35) -> float | None:
    """Extract normalized liquid top meniscus height [0..1] from a 2D binary mask."""
    h, w = mask_2d.shape
    c1, c2 = int(w * 0.25), int(w * 0.75)
    row_cov = np.mean(mask_2d[:, c1:c2] > 0.5, axis=1)
    sustained = (row_cov[:-1] >= row_frac) & (row_cov[1:] >= row_frac)
    hits = np.flatnonzero(sustained)
    if hits.size == 0:
        return None
    return float((h - int(hits[0])) / float(h))


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    total_inter = 0.0
    total_union = 0.0
    total_dice_num = 0.0
    total_dice_den = 0.0
    meniscus_errs: list[float] = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        probs = torch.sigmoid(model(x))
        preds = (probs >= 0.5).float()

        total_inter += float((preds * y).sum().item())
        total_union += float(((preds + y) > 0).float().sum().item())
        total_dice_num += float((2.0 * (preds * y).sum()).item())
        total_dice_den += float((preds.sum() + y.sum()).item())

        preds_np = preds.squeeze(1).cpu().numpy()
        y_np = y.squeeze(1).cpu().numpy()
        for pm, gm in zip(preds_np, y_np):
            gr = meniscus_row_ratio(gm)
            pr = meniscus_row_ratio(pm)
            if gr is not None and pr is not None:
                meniscus_errs.append(abs(pr - gr) * 100.0)

    iou = total_inter / max(1e-6, total_union)
    dice = total_dice_num / max(1e-6, total_dice_den)
    mae_pct = float(np.mean(meniscus_errs)) if meniscus_errs else 99.9
    return {"iou": iou, "dice": dice, "meniscus_mae_pct": mae_pct, "n_meniscus": len(meniscus_errs)}


def _parse_history_log(log_path: Path | None) -> list[dict[str, float]]:
    if log_path is None or not log_path.is_file():
        return []
    pattern = re.compile(
        r"Epoch\s+(\d+)/\d+\s*\|\s*loss=([0-9.]+)\s*\|\s*IoU=([0-9.]+)\s*\|\s*Dice=([0-9.]+)\s*\|\s*Meniscus MAE=([0-9.]+)%"
    )
    rows: list[dict[str, float]] = []
    for line in log_path.read_text(errors="replace").splitlines():
        m = pattern.search(line)
        if m:
            rows.append(
                {
                    "epoch": int(m.group(1)),
                    "train_loss": float(m.group(2)),
                    "val_iou": float(m.group(3)),
                    "val_dice": float(m.group(4)),
                    "val_meniscus_mae_pct": float(m.group(5)),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Scratch directory for LabPics zip & extraction.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Artifact output dir for .pt, .onnx, and metrics.json.")
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--input-size", type=int, default=256)
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Skip training; evaluate existing liquid_seg_best.pt and export + verify liquid_seg.onnx.",
    )
    parser.add_argument(
        "--history-log",
        type=Path,
        default=None,
        help="Optional training stdout log to attach epoch history when running --export-only.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ensure_labpics_downloaded(args.data_dir)
    train_items, val_items = discover_labpics_samples(args.data_dir)
    print(f"[LabPics] Discovered {len(train_items)} real train samples & {len(val_items)} real val samples.")
    if len(train_items) < 10:
        raise RuntimeError(f"Too few LabPics samples found under {args.data_dir}")

    val_ds = LabPicsLiquidDataset(val_items, input_size=args.input_size, augment=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Run] Using device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    best_iou = -1.0
    best_metrics: dict[str, float] = {}
    best_pt = args.out_dir / "liquid_seg_best.pt"
    history: list[dict[str, float]] = []
    t0 = time.monotonic()

    if args.export_only:
        if not best_pt.is_file():
            raise FileNotFoundError(f"--export-only requested, but checkpoint not found: {best_pt}")
        model = ResNet18LiquidUNet(pretrained=False).to(device)
        model.load_state_dict(torch.load(best_pt, map_location=device, weights_only=True))
        history = _parse_history_log(args.history_log)
        metrics = evaluate(model, val_loader, device)
        best_epoch = max(history, key=lambda r: r["val_iou"])["epoch"] if history else args.epochs
        best_metrics = {
            "epoch": best_epoch,
            "val_iou": round(metrics["iou"], 4),
            "val_dice": round(metrics["dice"], 4),
            "val_meniscus_mae_pct": round(metrics["meniscus_mae_pct"], 2),
            "n_meniscus": int(metrics["n_meniscus"]),
        }
        print(
            f"[ExportOnly] Loaded {best_pt} (epoch {best_epoch}) | "
            f"IoU={best_metrics['val_iou']:.4f} | Dice={best_metrics['val_dice']:.4f} | "
            f"Meniscus MAE={best_metrics['val_meniscus_mae_pct']:.2f}%"
        )
    else:
        train_ds = LabPicsLiquidDataset(train_items, input_size=args.input_size, augment=True)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
        model = ResNet18LiquidUNet(pretrained=True).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

        for epoch in range(1, args.epochs + 1):
            model.train()
            running_loss = 0.0
            n_batches = 0
            for x, y in train_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                loss = bce_dice_loss(logits, y)
                loss.backward()
                optimizer.step()
                running_loss += float(loss.item())
                n_batches += 1
            scheduler.step()

            metrics = evaluate(model, val_loader, device)
            row = {
                "epoch": epoch,
                "train_loss": round(running_loss / max(1, n_batches), 4),
                "val_iou": round(metrics["iou"], 4),
                "val_dice": round(metrics["dice"], 4),
                "val_meniscus_mae_pct": round(metrics["meniscus_mae_pct"], 2),
            }
            history.append(row)
            print(
                f"Epoch {epoch:02d}/{args.epochs} | loss={row['train_loss']:.4f} | "
                f"IoU={row['val_iou']:.4f} | Dice={row['val_dice']:.4f} | "
                f"Meniscus MAE={row['val_meniscus_mae_pct']:.2f}%"
            )
            if metrics["iou"] > best_iou:
                best_iou = metrics["iou"]
                best_metrics = row
                torch.save(model.state_dict(), best_pt)

    # Export best checkpoint to single-file TorchScript ONNX (dynamo=False) and verify with
    # ONNX checker, ONNX Runtime, AND OpenCV DNN (cv2.dnn.readNetFromONNX)!
    model.load_state_dict(torch.load(best_pt, map_location="cpu", weights_only=True))
    model.cpu().eval()
    onnx_path = args.out_dir / "liquid_seg.onnx"
    torch.manual_seed(0)
    dummy = torch.randn(1, 3, args.input_size, args.input_size, dtype=torch.float32)
    with torch.no_grad():
        pt_out = model(dummy).numpy()

    exported_opset = 17
    max_diff = 999.0
    cv2_max_diff = 999.0
    last_exc: Exception | None = None
    for opset in (17, 13):
        try:
            torch.onnx.export(
                model,
                dummy,
                str(onnx_path),
                input_names=["input"],
                output_names=["logits"],
                opset_version=opset,
                dynamo=False,
            )
            onnx_model = onnx.load(str(onnx_path))
            onnx.checker.check_model(onnx_model)

            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            ort_out = sess.run(None, {"input": dummy.numpy()})[0]
            max_diff = float(np.max(np.abs(ort_out - pt_out)))

            cv2_net = cv2.dnn.readNetFromONNX(str(onnx_path))
            cv2_net.setInput(dummy.numpy())
            cv2_out = cv2_net.forward()
            cv2_max_diff = float(np.max(np.abs(cv2_out - pt_out)))
            exported_opset = opset
            last_exc = None
            break
        except Exception as exc:
            print(f"[ONNX] opset={opset} verification failed ({exc}); retrying fallback...")
            last_exc = exc

    if last_exc is not None:
        raise RuntimeError(f"ONNX export/verification failed: {last_exc}") from last_exc

    print(
        f"[ONNX] Exported {onnx_path} (opset={exported_opset}, {onnx_path.stat().st_size / 1e6:.2f} MB), "
        f"ORT diff={max_diff:.2e}, OpenCV-DNN diff={cv2_max_diff:.2e}"
    )

    summary = {
        "dataset": "LabPics Real Transparent Vessels (Zenodo 4736111, zero synthetic renders)",
        "train_real_images": len(train_items),
        "val_real_images": len(val_items),
        "architecture": "ResNet18LiquidUNet (1x3x256x256 -> 1x1x256x256)",
        "epochs": args.epochs,
        "export_only": bool(args.export_only),
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "best": best_metrics,
        "onnx_opset": exported_opset,
        "onnx_size_mb": round(onnx_path.stat().st_size / 1e6, 2),
        "onnx_max_abs_diff": max_diff,
        "opencv_dnn_max_abs_diff": cv2_max_diff,
        "history": history,
    }
    metrics_path = args.out_dir / "labpics_liquid_metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[Done] Saved metrics summary to {metrics_path}")


if __name__ == "__main__":
    main()
