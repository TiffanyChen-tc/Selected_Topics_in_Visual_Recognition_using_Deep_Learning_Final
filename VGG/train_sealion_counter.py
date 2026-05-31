#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.models as models
from PIL import Image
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


class RandomRotate90:
    def __call__(self, img):
        k = random.randint(0, 3)
        if k == 0:
            return img
        return img.rotate(90 * k, expand=False)


class SeaLionPatchDataset(Dataset):
    def __init__(self, csv_path, patch_root, train=True, target_mode="raw"):
        self.csv_path = Path(csv_path)
        self.patch_root = Path(patch_root)
        self.train = bool(train)
        self.target_mode = target_mode

        self.df = pd.read_csv(self.csv_path)
        if "patch_path" not in self.df.columns:
            raise ValueError(f"CSV 缺少 patch_path 欄位：{self.csv_path}")
        if self.df["patch_path"].isna().any() or (self.df["patch_path"].astype(str).str.len() == 0).any():
            raise ValueError(
                "patch_path 是空的。你前面 prepare_sealion_patches.py 必須用 --save_patch_images 1 先存 patch 圖。"
            )

        missing_cols = [c for c in LABEL_COLUMNS if c not in self.df.columns]
        if missing_cols:
            raise ValueError(f"CSV 缺少 label 欄位：{missing_cols}")

        if self.train:
            self.tfms = T.Compose([
                T.ToPILImage(),
                RandomRotate90(),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomVerticalFlip(p=0.5),
                T.ColorJitter(brightness=0.20, contrast=0.20, saturation=0.15, hue=0.0),
                T.ToTensor(),
                T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])
        else:
            self.tfms = T.Compose([
                T.ToPILImage(),
                T.ToTensor(),
                T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self.patch_root / str(row["patch_path"])

        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"讀不到 patch 圖：{img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        x = self.tfms(img)

        y = row[LABEL_COLUMNS].to_numpy(dtype=np.float32)
        if self.target_mode == "log1p":
            y = np.log1p(y)
        y = torch.from_numpy(y)
        return x, y


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def build_model(arch="vgg16_bn", pretrained=False, out_dim=5, nonnegative=True):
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


def make_loss(name):
    if name == "mse":
        return nn.MSELoss()
    if name == "smoothl1":
        return nn.SmoothL1Loss(beta=1.0)
    raise ValueError(f"Unknown loss: {name}")


def invert_target(x, target_mode):
    if target_mode == "log1p":
        return torch.expm1(x).clamp_min(0)
    return x.clamp_min(0)


@torch.no_grad()
def evaluate(model, loader, device, target_mode="raw"):
    model.eval()
    pred_list = []
    true_list = []

    for images, targets in tqdm(loader, desc="val", leave=False):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        preds = model(images)

        preds_count = invert_target(preds, target_mode)
        targets_count = invert_target(targets, target_mode)

        pred_list.append(preds_count.detach().cpu())
        true_list.append(targets_count.detach().cpu())

    pred = torch.cat(pred_list, dim=0)
    true = torch.cat(true_list, dim=0)

    diff = pred - true
    rmse = torch.sqrt(torch.mean(diff ** 2)).item()
    mae = torch.mean(torch.abs(diff)).item()

    per_class_rmse = torch.sqrt(torch.mean(diff ** 2, dim=0)).numpy().tolist()
    per_class_mae = torch.mean(torch.abs(diff), dim=0).numpy().tolist()

    total_pred = pred.sum(dim=0)
    total_true = true.sum(dim=0)
    total_abs_error = torch.abs(total_pred - total_true)

    metrics = {
        "rmse": float(rmse),
        "mae": float(mae),
        "per_class_rmse": {k: float(v) for k, v in zip(LABEL_COLUMNS, per_class_rmse)},
        "per_class_mae": {k: float(v) for k, v in zip(LABEL_COLUMNS, per_class_mae)},
        "total_pred": {k: float(v) for k, v in zip(LABEL_COLUMNS, total_pred.numpy().tolist())},
        "total_true": {k: float(v) for k, v in zip(LABEL_COLUMNS, total_true.numpy().tolist())},
        "total_abs_error": {k: float(v) for k, v in zip(LABEL_COLUMNS, total_abs_error.numpy().tolist())},
    }
    return metrics


def save_checkpoint(path, model, optimizer, scaler, epoch, best_rmse, args, metrics):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "best_rmse": best_rmse,
        "args": vars(args),
        "label_columns": LABEL_COLUMNS,
        "metrics": metrics,
    }
    torch.save(state, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patch_root", type=str, required=True, help="prepare 輸出的 out_dir，也就是含 patches/ 的資料夾")
    parser.add_argument("--train_csv", type=str, required=True)
    parser.add_argument("--val_csv", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)

    parser.add_argument("--arch", type=str, default="vgg16_bn", choices=[
        "vgg16", "vgg16_bn", "resnet18", "resnet34", "resnet50", "efficientnet_b0"
    ])
    parser.add_argument("--pretrained", type=int, default=0)
    parser.add_argument("--target_mode", type=str, default="raw", choices=["raw", "log1p"])
    parser.add_argument("--loss", type=str, default="mse", choices=["mse", "smoothl1"])
    parser.add_argument("--nonnegative", type=int, default=1)

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", type=int, default=1)
    parser.add_argument("--resume", type=str, default="")
    args = parser.parse_args()

    seed_everything(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device      : {device}")
    print(f"[INFO] arch        : {args.arch}")
    print(f"[INFO] pretrained  : {bool(args.pretrained)}")
    print(f"[INFO] target_mode : {args.target_mode}")
    print(f"[INFO] loss        : {args.loss}")

    train_ds = SeaLionPatchDataset(args.train_csv, args.patch_root, train=True, target_mode=args.target_mode)
    val_ds = SeaLionPatchDataset(args.val_csv, args.patch_root, train=False, target_mode=args.target_mode)

    persistent_workers = args.num_workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers,
        prefetch_factor=4 if args.num_workers > 0 else None,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers,
        prefetch_factor=4 if args.num_workers > 0 else None,
        drop_last=False,
    )

    model = build_model(
        arch=args.arch,
        pretrained=bool(args.pretrained),
        out_dim=5,
        nonnegative=bool(args.nonnegative),
    ).to(device)

    criterion = make_loss(args.loss)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=(bool(args.amp) and device.type == "cuda"))

    start_epoch = 1
    best_rmse = math.inf
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_rmse = float(ckpt.get("best_rmse", math.inf))
        print(f"[INFO] resume from {args.resume}, start_epoch={start_epoch}, best_rmse={best_rmse:.6f}")

    history = []
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        seen = 0

        pbar = tqdm(train_loader, desc=f"epoch {epoch:03d}/{args.epochs}")
        for images, targets in pbar:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(bool(args.amp) and device.type == "cuda")):
                preds = model(images)
                loss = criterion(preds, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            bs = images.size(0)
            running_loss += float(loss.item()) * bs
            seen += bs
            pbar.set_postfix(loss=running_loss / max(seen, 1), lr=optimizer.param_groups[0]["lr"])

        scheduler.step()
        train_loss = running_loss / max(seen, 1)
        metrics = evaluate(model, val_loader, device, target_mode=args.target_mode)
        elapsed = time.time() - t0

        row = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_rmse": metrics["rmse"],
            "val_mae": metrics["mae"],
            "lr": float(optimizer.param_groups[0]["lr"]),
            "seconds": float(elapsed),
            "metrics": metrics,
        }
        history.append(row)

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train_loss={train_loss:.6f} | "
            f"val_rmse={metrics['rmse']:.6f} | "
            f"val_mae={metrics['mae']:.6f} | "
            f"time={elapsed:.1f}s"
        )

        save_checkpoint(out_dir / "last.pt", model, optimizer, scaler, epoch, best_rmse, args, metrics)
        if metrics["rmse"] < best_rmse:
            best_rmse = metrics["rmse"]
            save_checkpoint(out_dir / "best.pt", model, optimizer, scaler, epoch, best_rmse, args, metrics)
            print(f"[SAVE] best.pt updated, best_rmse={best_rmse:.6f}")

        with open(out_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)

    print(f"[DONE] best_rmse={best_rmse:.6f}")
    print(f"[OUTPUT] {out_dir / 'best.pt'}")
    print(f"[OUTPUT] {out_dir / 'last.pt'}")
    print(f"[OUTPUT] {out_dir / 'history.json'}")


if __name__ == "__main__":
    main()
