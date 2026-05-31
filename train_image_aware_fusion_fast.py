#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fast Image-Aware Dynamic Fusion.

Why this exists:
  The first image-aware fusion script is CPU-heavy because it computes image statistics
  on full-resolution images and trains sklearn models. This version is faster:
    - computes image stats on resized thumbnails
    - supports multiprocessing with --num-workers
    - supports --no-image-stats for prediction-only learned fusion
    - still CPU-based by design; sklearn tree models do not use GPU

Example:
  python train_image_aware_fusion_fast.py \
    --data-dir /nfs_drive/yunching/KaggleNOAASeaLions \
    --a-valid A_valid.csv \
    --b-valid B_valid.csv \
    --gt-valid valid_gt.csv \
    --a-test A_test.csv \
    --b-test B_test.csv \
    --out fusion_fast_gate_et.csv \
    --mode gate \
    --model et \
    --num-workers 8 \
    --img-size 512

    python train_image_aware_fusion_fast.py   --data-dir ../Lee/sealion/KaggleNOAASeaLions/   --a-valid fusion_data/unet_train.csv   --b-valid fusion_data/vgg_train.csv   --gt-valid fusion_data/gt.csv   --a-test fusion_data/unet_test.csv   --b-test fusion_data/vgg_test.csv  --out fusion_pred_only_gate_et.csv   --mode gate   --model et   --round   --num-workers 16   --img-size 512
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

import cv2
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


CLASSES = [
    "adult_males",
    "subadult_males",
    "adult_females",
    "juveniles",
    "pups",
]


def detect_id_col(df: pd.DataFrame) -> str:
    for c in ["image_id", "test_id", "train_id", "id", "img_id"]:
        if c in df.columns:
            return c
    return df.columns[0]


def normalize_id_series(s: pd.Series) -> pd.Series:
    return (
        s.astype(str)
        .str.replace(".jpg", "", regex=False)
        .str.replace(".png", "", regex=False)
    )


def align_by_id(a: pd.DataFrame, b: pd.DataFrame, gt: pd.DataFrame | None = None):
    id_col = detect_id_col(a)
    b_id_col = detect_id_col(b)

    a = a.copy()
    b = b.copy()
    a[id_col] = normalize_id_series(a[id_col])
    b[b_id_col] = normalize_id_series(b[b_id_col])

    if b_id_col != id_col:
        b = b.rename(columns={b_id_col: id_col})

    b = b.set_index(id_col).loc[a[id_col]].reset_index()

    if gt is None:
        return a, b, None, id_col

    gt = gt.copy()
    gt_id_col = detect_id_col(gt)
    gt[gt_id_col] = normalize_id_series(gt[gt_id_col])
    if gt_id_col != id_col:
        gt = gt.rename(columns={gt_id_col: id_col})
    gt = gt.set_index(id_col).loc[a[id_col]].reset_index()
    return a, b, gt, id_col


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def rmse_like(gt: pd.DataFrame, pred: pd.DataFrame) -> float:
    return float(np.sqrt(np.mean([
        mean_squared_error(gt[c].astype(float), pred[c].astype(float))
        for c in CLASSES
    ])))


def find_image_path(data_dir: Path, split: str, image_id: str) -> Path:
    candidates = [
        data_dir / split / f"{image_id}.jpg",
        data_dir / split / f"{image_id}.png",
        data_dir / split / str(image_id),
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Cannot find image id={image_id} under {data_dir / split}")


def _one_image_stats_task(args):
    image_id, path_str, img_size = args
    path = Path(path_str)
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)

    h0, w0 = img.shape[:2]

    # Resize early. This is the main speed-up.
    scale = img_size / max(h0, w0)
    if scale < 1.0:
        new_w = max(1, int(round(w0 * scale)))
        new_h = max(1, int(round(h0 * scale)))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]

    img_f = img.astype(np.float32) / 255.0
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    gray_u8 = (gray * 255).astype(np.uint8)
    lap_var = float(cv2.Laplacian(gray_u8, cv2.CV_64F).var())
    edges = cv2.Canny(gray_u8, 50, 150)

    mean_rgb = img_f.reshape(-1, 3).mean(axis=0)
    std_rgb = img_f.reshape(-1, 3).std(axis=0)
    q10, q50, q90 = np.quantile(gray, [0.10, 0.50, 0.90])

    return {
        "image_id": str(image_id),
        "orig_h": float(h0),
        "orig_w": float(w0),
        "orig_area": float(h0 * w0),
        "orig_aspect": float(w0 / max(h0, 1)),
        "stat_h": float(h),
        "stat_w": float(w),
        "brightness_mean": float(gray.mean()),
        "brightness_std": float(gray.std()),
        "brightness_q10": float(q10),
        "brightness_q50": float(q50),
        "brightness_q90": float(q90),
        "black_ratio": float((gray < 0.03).mean()),
        "dark_ratio": float((gray < 0.12).mean()),
        "bright_ratio": float((gray > 0.85).mean()),
        "blur_lap_var": lap_var,
        "edge_ratio": float((edges > 0).mean()),
        "r_mean": float(mean_rgb[0]),
        "g_mean": float(mean_rgb[1]),
        "b_mean": float(mean_rgb[2]),
        "r_std": float(std_rgb[0]),
        "g_std": float(std_rgb[1]),
        "b_std": float(std_rgb[2]),
    }


def build_image_stats(
    ids: List[str],
    data_dir: Path,
    split: str,
    cache_path: Path,
    img_size: int,
    num_workers: int,
) -> pd.DataFrame:
    ids = [str(x).replace(".jpg", "").replace(".png", "") for x in ids]

    if cache_path.exists():
        df = pd.read_csv(cache_path)
        df["image_id"] = normalize_id_series(df["image_id"])
        if set(ids).issubset(set(df["image_id"])):
            print(f"[cache] using {cache_path}")
            return df.set_index("image_id").loc[ids].reset_index()

    tasks = []
    for image_id in ids:
        p = find_image_path(data_dir, split, image_id)
        tasks.append((image_id, str(p), img_size))

    print(f"[image-stats] split={split}, n={len(tasks)}, workers={num_workers}, img_size={img_size}")

    rows = []
    if num_workers <= 1:
        for i, t in enumerate(tasks, 1):
            rows.append(_one_image_stats_task(t))
            if i % 100 == 0:
                print(f"  {i}/{len(tasks)}")
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as ex:
            futs = [ex.submit(_one_image_stats_task, t) for t in tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                rows.append(fut.result())
                if i % 100 == 0:
                    print(f"  {i}/{len(tasks)}")

    df = pd.DataFrame(rows)
    df["image_id"] = normalize_id_series(df["image_id"])
    df = df.set_index("image_id").loc[ids].reset_index()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    print(f"[OK] saved cache: {cache_path}")
    return df


def build_pred_features(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame()

    for c in CLASSES:
        av = a[c].astype(float).values
        bv = b[c].astype(float).values

        X[f"{c}_a"] = av
        X[f"{c}_b"] = bv
        X[f"{c}_avg"] = 0.5 * (av + bv)
        X[f"{c}_diff"] = av - bv
        X[f"{c}_absdiff"] = np.abs(av - bv)
        X[f"{c}_min"] = np.minimum(av, bv)
        X[f"{c}_max"] = np.maximum(av, bv)
        X[f"{c}_ratio_a_b"] = av / (bv + 1.0)
        X[f"{c}_ratio_b_a"] = bv / (av + 1.0)

    total_a = a[CLASSES].astype(float).sum(axis=1).values
    total_b = b[CLASSES].astype(float).sum(axis=1).values

    X["total_a"] = total_a
    X["total_b"] = total_b
    X["total_avg"] = 0.5 * (total_a + total_b)
    X["total_diff"] = total_a - total_b
    X["total_absdiff"] = np.abs(total_a - total_b)

    eps = 1.0
    for c in CLASSES:
        X[f"{c}_share_a"] = a[c].astype(float).values / (total_a + eps)
        X[f"{c}_share_b"] = b[c].astype(float).values / (total_b + eps)

    X["juvenile_to_female_a"] = a["juveniles"].astype(float).values / (a["adult_females"].astype(float).values + eps)
    X["juvenile_to_female_b"] = b["juveniles"].astype(float).values / (b["adult_females"].astype(float).values + eps)
    X["pups_to_female_a"] = a["pups"].astype(float).values / (a["adult_females"].astype(float).values + eps)
    X["pups_to_female_b"] = b["pups"].astype(float).values / (b["adult_females"].astype(float).values + eps)

    return X.replace([np.inf, -np.inf], 0).fillna(0)


def build_all_features(a, b, image_stats, id_col, no_image_stats=False):
    X = build_pred_features(a, b)

    if not no_image_stats:
        stats = image_stats.copy()
        stats["image_id"] = normalize_id_series(stats["image_id"])
        ids = normalize_id_series(a[id_col])
        stats = stats.set_index("image_id").loc[ids].reset_index(drop=True)
        X_img = stats.drop(columns=["image_id"], errors="ignore")
        X = pd.concat([X.reset_index(drop=True), X_img.reset_index(drop=True)], axis=1)

    return X.replace([np.inf, -np.inf], 0).fillna(0)


def get_base_model(name: str):
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=5.0))
    if name == "et":
        return ExtraTreesRegressor(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=2,
            max_features=0.8,
            random_state=42,
            n_jobs=-1,
        )
    if name == "rf":
        return RandomForestRegressor(
            n_estimators=400,
            max_depth=14,
            min_samples_leaf=3,
            max_features=0.8,
            random_state=42,
            n_jobs=-1,
        )
    if name == "hgb":
        return HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.035,
            max_leaf_nodes=31,
            l2_regularization=0.05,
            random_state=42,
        )
    raise ValueError(name)


def ideal_gate_weight(y, a, b):
    denom = a - b
    w = np.full_like(y, 0.5, dtype=np.float32)
    stable = np.abs(denom) > 1.0
    w[stable] = (y[stable] - b[stable]) / (denom[stable] + 1e-6)
    return np.clip(w, 0.0, 1.0)


def train_models(X, a_valid, b_valid, gt_valid, model_name, mode, n_folds):
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    models: Dict[str, list] = {}
    oof = pd.DataFrame(index=np.arange(len(X)))

    for c in CLASSES:
        y = gt_valid[c].astype(float).values
        a = a_valid[c].astype(float).values
        b = b_valid[c].astype(float).values
        pred_oof = np.zeros(len(X), dtype=np.float32)

        fold_models = []
        base = get_base_model(model_name)

        if mode == "gate":
            gate_target = ideal_gate_weight(y, a, b)

        for fold, (tr, va) in enumerate(kf.split(X), 1):
            m = clone(base)

            if mode == "regressor":
                m.fit(X.iloc[tr], y[tr])
                p = m.predict(X.iloc[va])
            elif mode == "gate":
                m.fit(X.iloc[tr], gate_target[tr])
                w = np.clip(m.predict(X.iloc[va]), 0.0, 1.0)
                p = w * a[va] + (1.0 - w) * b[va]
            else:
                raise ValueError(mode)

            pred_oof[va] = np.clip(p, 0, None)
            fold_models.append(m)

        models[c] = fold_models
        oof[c] = pred_oof

        avg = 0.5 * (a + b)
        print(f"\n[{c}]")
        print(f"  A    RMSE={rmse(y, a):.5f} MAE={mean_absolute_error(y, a):.5f}")
        print(f"  B    RMSE={rmse(y, b):.5f} MAE={mean_absolute_error(y, b):.5f}")
        print(f"  AVG  RMSE={rmse(y, avg):.5f} MAE={mean_absolute_error(y, avg):.5f}")
        print(f"  FUSE RMSE={rmse(y, pred_oof):.5f} MAE={mean_absolute_error(y, pred_oof):.5f}")

    return models, oof


def apply_models(X_test, a_test, b_test, models, mode):
    out = a_test.copy()

    for c in CLASSES:
        a = a_test[c].astype(float).values
        b = b_test[c].astype(float).values
        preds = []

        for m in models[c]:
            if mode == "regressor":
                p = m.predict(X_test)
            else:
                w = np.clip(m.predict(X_test), 0.0, 1.0)
                p = w * a + (1.0 - w) * b
            preds.append(p)

        out[c] = np.clip(np.mean(preds, axis=0), 0, None)

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--a-valid", required=True)
    ap.add_argument("--b-valid", required=True)
    ap.add_argument("--gt-valid", required=True)
    ap.add_argument("--a-test", required=True)
    ap.add_argument("--b-test", required=True)
    ap.add_argument("--out", default="fusion_fast.csv")
    ap.add_argument("--model-out", default="fusion_fast_models.joblib")
    ap.add_argument("--mode", default="gate", choices=["gate", "regressor"])
    ap.add_argument("--model", default="et", choices=["ridge", "et", "rf", "hgb"])
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--cache-dir", default="fusion_cache_fast")
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--img-size", type=int, default=512)
    ap.add_argument("--no-image-stats", action="store_true")
    ap.add_argument("--round", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    a_valid = pd.read_csv(args.a_valid)
    b_valid = pd.read_csv(args.b_valid)
    gt_valid = pd.read_csv(args.gt_valid)
    a_test = pd.read_csv(args.a_test)
    b_test = pd.read_csv(args.b_test)

    a_valid, b_valid, gt_valid, id_col = align_by_id(a_valid, b_valid, gt_valid)
    a_test, b_test, _, test_id_col = align_by_id(a_test, b_test, None)

    valid_ids = normalize_id_series(a_valid[id_col]).tolist()
    test_ids = normalize_id_series(a_test[test_id_col]).tolist()

    if args.no_image_stats:
        print("[INFO] --no-image-stats enabled: prediction-only learned fusion")
        valid_stats = pd.DataFrame({"image_id": valid_ids})
        test_stats = pd.DataFrame({"image_id": test_ids})
    else:
        valid_stats = build_image_stats(
            valid_ids,
            data_dir,
            "Train",
            cache_dir / f"valid_image_stats_{args.img_size}.csv",
            args.img_size,
            args.num_workers,
        )
        test_stats = build_image_stats(
            test_ids,
            data_dir,
            "Test",
            cache_dir / f"test_image_stats_{args.img_size}.csv",
            args.img_size,
            args.num_workers,
        )

    X_valid = build_all_features(a_valid, b_valid, valid_stats, id_col, args.no_image_stats)
    X_test = build_all_features(a_test, b_test, test_stats, test_id_col, args.no_image_stats)
    X_test = X_test[X_valid.columns]

    print("[INFO] valid rows:", len(X_valid))
    print("[INFO] test rows :", len(X_test))
    print("[INFO] feature dim:", X_valid.shape[1])
    print("[INFO] mode/model :", args.mode, args.model)

    models, oof = train_models(
        X_valid,
        a_valid,
        b_valid,
        gt_valid,
        args.model,
        args.mode,
        args.n_folds,
    )

    oof_df = pd.DataFrame({id_col: a_valid[id_col].values})
    for c in CLASSES:
        oof_df[c] = oof[c].values
    oof_df.to_csv("fusion_fast_oof_valid.csv", index=False)

    avg_valid = a_valid.copy()
    for c in CLASSES:
        avg_valid[c] = 0.5 * a_valid[c].astype(float) + 0.5 * b_valid[c].astype(float)

    print("\n========== OVERALL VALID ==========")
    print("A    RMSE-like:", rmse_like(gt_valid, a_valid))
    print("B    RMSE-like:", rmse_like(gt_valid, b_valid))
    print("AVG  RMSE-like:", rmse_like(gt_valid, avg_valid))
    print("FUSE RMSE-like:", rmse_like(gt_valid, oof_df))

    sub = apply_models(X_test, a_test, b_test, models, args.mode)

    if args.round:
        for c in CLASSES:
            sub[c] = np.rint(sub[c]).astype(int)

    sub.to_csv(args.out, index=False)

    joblib.dump(
        {
            "models": models,
            "classes": CLASSES,
            "feature_columns": list(X_valid.columns),
            "mode": args.mode,
            "model": args.model,
            "args": vars(args),
        },
        args.model_out,
    )

    Path("fusion_fast_meta.json").write_text(json.dumps({
        "out": args.out,
        "model_out": args.model_out,
        "mode": args.mode,
        "model": args.model,
        "feature_dim": int(X_valid.shape[1]),
        "no_image_stats": bool(args.no_image_stats),
        "img_size": int(args.img_size),
        "num_workers": int(args.num_workers),
    }, indent=2))

    print("\n[OK] saved:", args.out)
    print("[OK] saved:", args.model_out)
    print("[OK] saved: fusion_fast_oof_valid.csv")
    print("[OK] saved: fusion_fast_meta.json")


if __name__ == "__main__":
    main()
