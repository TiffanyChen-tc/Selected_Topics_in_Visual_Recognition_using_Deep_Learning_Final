#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
infer_outrunner_submission.py

Run full-image sliding-window inference and create Kaggle submission CSV.

Default:
- scale 0.48
- patch size / stride 300
- Outrunner manual adjustment enabled
"""

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from tqdm import tqdm


LABEL_COLUMNS = [
    "adult_males",
    "subadult_males",
    "adult_females",
    "juveniles",
    "pups",
]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_model(arch="vgg16_bn", pretrained=False, out_dim=5, nonnegative=True):
    """Must match the training script's model definition exactly."""
    weights = None

    if arch == "vgg16_bn":
        if pretrained:
            weights = models.VGG16_BN_Weights.DEFAULT
        model = models.vgg16_bn(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, out_dim)
    elif arch == "vgg16":
        if pretrained:
            weights = models.VGG16_Weights.DEFAULT
        model = models.vgg16(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, out_dim)
    elif arch == "resnet18":
        if pretrained:
            weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, out_dim)
    elif arch == "resnet34":
        if pretrained:
            weights = models.ResNet34_Weights.DEFAULT
        model = models.resnet34(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, out_dim)
    elif arch == "resnet50":
        if pretrained:
            weights = models.ResNet50_Weights.DEFAULT
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, out_dim)
    elif arch == "efficientnet_b0":
        if pretrained:
            weights = models.EfficientNet_B0_Weights.DEFAULT
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, out_dim)
    else:
        raise ValueError(f"Unknown arch: {arch}")

    if nonnegative:
        model = nn.Sequential(model, nn.Softplus())
    return model

def parse_float_list(s):
    vals = []
    for x in str(s).split(","):
        x = x.strip()
        if x:
            vals.append(float(x))
    if not vals:
        raise ValueError("empty scale list")
    return vals


def numeric_sort_key(p):
    stem = Path(p).stem
    return (0, int(stem)) if stem.isdigit() else (1, stem)


def list_images(image_dir):
    image_dir = Path(image_dir)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return sorted([p for p in image_dir.iterdir() if p.suffix.lower() in exts], key=numeric_sort_key)


def make_transform():
    return T.Compose([
        T.ToPILImage(),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def invert_target(x, target_mode):
    if target_mode == "log1p":
        return torch.expm1(x).clamp_min(0)
    return x.clamp_min(0)


def make_masked_resized_image(bgr, scale, use_black_mask=True):
    if use_black_mask:
        mask = (np.sum(bgr, axis=2) > 20).astype(np.uint8)
        mask3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        bgr = bgr * mask3

    h, w = bgr.shape[:2]
    new_w = max(int(w * scale), 1)
    new_h = max(int(h * scale), 1)
    return cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def generate_patch_coords(h, w, patch_size, stride, cover_full):
    if h < patch_size or w < patch_size:
        return []
    ys = list(range(0, h - patch_size + 1, stride))
    xs = list(range(0, w - patch_size + 1, stride))

    if cover_full:
        if ys[-1] != h - patch_size:
            ys.append(h - patch_size)
        if xs[-1] != w - patch_size:
            xs.append(w - patch_size)

    return [(y, x) for y in ys for x in xs]


def apply_outrunner_adjustment(pred):
    out = pred.astype(np.float64).copy()
    original_juveniles = out[3]
    out[2] = max(out[2] - 0.5 * original_juveniles, 0.0)
    out[3] = out[3] + 0.5 * original_juveniles
    out[4] = out[4] * 1.2
    return np.clip(out, 0, None)


def load_checkpoint(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    ckpt_args = ckpt.get("args", {}) or {}

    arch = ckpt_args.get("arch", "vgg16_bn")
    target_mode = ckpt_args.get("target_mode", "raw")
    nonnegative = bool(int(ckpt_args.get("nonnegative", 1)))

    # pretrained=False is correct here: checkpoint weights overwrite the random init.
    model = build_model(
        arch=arch,
        pretrained=False,
        out_dim=len(LABEL_COLUMNS),
        nonnegative=nonnegative,
    )
    state_dict = ckpt["model"]
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    meta = {
        "epoch": ckpt.get("epoch"),
        "best_rmse": ckpt.get("best_rmse"),
        "arch": arch,
        "target_mode": target_mode,
        "nonnegative": nonnegative,
        "metrics": ckpt.get("metrics"),
    }
    return model, meta


@torch.no_grad()
def predict_one_image(
    model,
    bgr,
    scales,
    device,
    target_mode,
    patch_size,
    stride,
    batch_size,
    amp,
    cover_full,
    use_black_mask,
    apply_adjustment,
    multi_scale_mode,
):
    model.eval()
    tfm = make_transform()
    scale_preds = []
    scale_infos = []

    for scale in scales:
        resized = make_masked_resized_image(bgr, scale=scale, use_black_mask=use_black_mask)
        h, w = resized.shape[:2]
        coords = generate_patch_coords(h, w, patch_size=patch_size, stride=stride, cover_full=cover_full)

        total = torch.zeros(5, dtype=torch.float32, device=device)

        for start in range(0, len(coords), batch_size):
            batch_coords = coords[start:start + batch_size]
            xs = []
            for y, x in batch_coords:
                patch_bgr = resized[y:y + patch_size, x:x + patch_size]
                patch_rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB)
                xs.append(tfm(patch_rgb))
            if not xs:
                continue

            images = torch.stack(xs, dim=0).to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=(amp and device.type == "cuda")):
                pred = model(images)
                pred = invert_target(pred, target_mode)
            total += pred.sum(dim=0)

        scale_preds.append(total.detach().cpu().numpy().astype(np.float64))
        scale_infos.append({
            "scale": float(scale),
            "resized_h": int(h),
            "resized_w": int(w),
            "num_patches": int(len(coords)),
        })

    pred_stack = np.stack(scale_preds, axis=0) if scale_preds else np.zeros((1, 5), dtype=np.float64)
    if multi_scale_mode == "median":
        pred = np.median(pred_stack, axis=0)
    else:
        pred = np.mean(pred_stack, axis=0)

    raw_pred = np.clip(pred, 0, None)
    final_pred = apply_outrunner_adjustment(raw_pred) if apply_adjustment else raw_pred
    return final_pred, raw_pred, scale_preds, scale_infos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--output_csv", type=str, required=True)
    parser.add_argument("--debug_json", type=str, default="")

    parser.add_argument("--scales", type=str, default="0.48")
    parser.add_argument("--multi_scale_mode", type=str, default="mean", choices=["mean", "median"])
    parser.add_argument("--patch_size", type=int, default=300)
    parser.add_argument("--stride", type=int, default=300)
    parser.add_argument("--cover_full", type=int, default=0)
    parser.add_argument("--use_black_mask", type=int, default=1)

    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--amp", type=int, default=1)
    parser.add_argument("--apply_outrunner_adjustment", type=int, default=1)
    parser.add_argument("--round_output", type=int, default=1)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scales = parse_float_list(args.scales)

    print("[INFO] device     :", device)
    print("[INFO] checkpoint :", args.checkpoint)
    print("[INFO] image_dir  :", args.image_dir)
    print("[INFO] output_csv :", args.output_csv)
    print("[INFO] scales     :", scales)

    model, meta = load_checkpoint(args.checkpoint, device)
    target_mode = meta["target_mode"]
    print("[INFO] ckpt meta  :", json.dumps(meta, ensure_ascii=False, default=str))

    image_paths = list_images(args.image_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found in {args.image_dir}")

    rows = []
    debug_rows = []

    for img_path in tqdm(image_paths, desc="infer"):
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            print("[WARN] skip unreadable:", img_path)
            continue

        final_pred, raw_pred, scale_preds, scale_infos = predict_one_image(
            model=model,
            bgr=bgr,
            scales=scales,
            device=device,
            target_mode=target_mode,
            patch_size=args.patch_size,
            stride=args.stride,
            batch_size=args.batch_size,
            amp=bool(args.amp),
            cover_full=bool(args.cover_full),
            use_black_mask=bool(args.use_black_mask),
            apply_adjustment=bool(args.apply_outrunner_adjustment),
            multi_scale_mode=args.multi_scale_mode,
        )

        final_pred = np.clip(final_pred, 0, None)
        if args.round_output:
            final_out = np.rint(final_pred).astype(int)
        else:
            final_out = final_pred.astype(float)

        row = {"test_id": img_path.stem}
        for c, v in zip(LABEL_COLUMNS, final_out.tolist()):
            row[c] = int(v) if args.round_output else float(v)
        rows.append(row)

        debug_rows.append({
            "image": str(img_path),
            "test_id": img_path.stem,
            "original_h": int(bgr.shape[0]),
            "original_w": int(bgr.shape[1]),
            "raw_pred": raw_pred.tolist(),
            "final_pred": final_pred.tolist(),
            "final_out": final_out.tolist(),
            "scale_infos": scale_infos,
            "scale_preds": [p.tolist() for p in scale_preds],
        })

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["test_id"] + LABEL_COLUMNS).to_csv(out_csv, index=False)
    print("[DONE] saved:", out_csv)
    print(pd.DataFrame(rows).head(10).to_string(index=False))

    if args.debug_json:
        dbg = {
            "meta": meta,
            "args": vars(args),
            "rows": debug_rows,
        }
        debug_path = Path(args.debug_json)
        debug_path.parent.mkdir(parents=True, exist_ok=True)
        debug_path.write_text(json.dumps(dbg, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[DONE] debug:", debug_path)


if __name__ == "__main__":
    main()
