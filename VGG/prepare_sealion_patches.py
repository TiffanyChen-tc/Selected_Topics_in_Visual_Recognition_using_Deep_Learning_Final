
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Prepare NOAA Steller Sea Lion patch manifest by reproducing Outrunner-style preprocessing.

Folder expected:
DATA_ROOT/
  Train/
    0.jpg ...
  TrainDotted/
    0.jpg ...
  MismatchedTrainImages.txt   # optional

Default behavior:
- Detect dot coordinates from TrainDotted - Train.
- Assign five-class counts to 300x300 patches at scales [1, 0.9, 0.81, 0.729, 0.6561].
- Keep ALL positive patches and randomly sample background patches at bg_ratio = 3.
- Split selected full-scale-augmentation dataset into 95% train and 5% val.
- Save CSV manifests and summary.json.
- Does NOT save patch images by default, because 230K small files on NFS is asking for pain.

Columns:
adult_males, subadult_males, adult_females, juveniles, pups
"""

import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.feature import blob_log
from tqdm import tqdm


LABEL_COLUMNS = [
    "adult_males",      # red
    "subadult_males",   # magenta
    "adult_females",    # brown
    "juveniles",        # blue
    "pups",             # green
]


def numeric_sort_key(path_or_name):
    stem = Path(path_or_name).stem
    return (0, int(stem)) if stem.isdigit() else (1, str(path_or_name))


def parse_scales(s):
    vals = []
    for x in s.split(","):
        x = x.strip()
        if x:
            vals.append(float(x))
    if not vals:
        raise ValueError("empty --scales")
    return vals


def load_mismatch_names(data_root):
    candidates = [
        Path(data_root) / "MismatchedTrainImages.txt",
        Path(data_root) / "Train" / "MismatchedTrainImages.txt",
        Path(data_root) / "TrainDotted" / "MismatchedTrainImages.txt",
    ]

    names = set()
    for p in candidates:
        if not p.exists():
            continue
        text = p.read_text(errors="ignore")
        tokens = re.findall(r"\b\d+\.jpg\b|\b\d+\b", text)
        for t in tokens:
            names.add(t if t.endswith(".jpg") else f"{t}.jpg")
    return names


def list_train_files(data_root, include_mismatch=False):
    root = Path(data_root)
    train_dir = root / "Train"
    dotted_dir = root / "TrainDotted"

    if not train_dir.exists():
        raise FileNotFoundError(f"missing folder: {train_dir}")
    if not dotted_dir.exists():
        raise FileNotFoundError(f"missing folder: {dotted_dir}")

    mismatch = load_mismatch_names(root)
    files = []
    for p in sorted(train_dir.glob("*.jpg"), key=numeric_sort_key):
        if not (dotted_dir / p.name).exists():
            continue
        if (not include_mismatch) and p.name in mismatch:
            continue
        files.append(p.name)

    return files, mismatch


def detect_dots_and_colors(dotted_img, train_img):
    """
    Reproduce the public kernel's dot extraction.
    Returns blobs and blurred dotted image for center-color reading.
    """
    blurred = cv2.GaussianBlur(dotted_img, (5, 5), 0)

    diff = cv2.absdiff(dotted_img, train_img)
    mask = cv2.cvtColor(dotted_img, cv2.COLOR_BGR2GRAY)
    mask[mask < 50] = 0
    mask[mask > 0] = 255

    diff_masked = cv2.bitwise_or(diff, diff, mask=mask)
    gray = np.max(diff_masked, axis=2)

    blobs = blob_log(
        gray,
        min_sigma=3,
        max_sigma=7,
        num_sigma=1,
        threshold=0.05,
    )
    return blobs, blurred


def color_to_label_index(b, g, r):
    """
    Input is OpenCV BGR. The thresholds follow the original Outrunner/Radu code.
    """
    if r > 225 and b < 25 and g < 25:                 # RED
        return 0
    if r > 225 and b > 225 and g < 25:                # MAGENTA
        return 1
    if 60 < r < 120 and b < 50 and g < 75:            # BROWN
        return 2
    if r < 75 and 150 < b < 200 and g < 75:           # BLUE
        return 3
    if r < 75 and b < 50 and 150 < g < 200:           # GREEN
        return 4
    return None


def process_one_image(args):
    data_root, filename, scales, patch_size = args
    data_root = Path(data_root)

    dotted_path = data_root / "TrainDotted" / filename
    train_path = data_root / "Train" / filename

    dotted = cv2.imread(str(dotted_path), cv2.IMREAD_COLOR)
    train = cv2.imread(str(train_path), cv2.IMREAD_COLOR)

    if dotted is None or train is None:
        return [], {
            "filename": filename,
            "ok": False,
            "reason": "cv2.imread failed",
        }

    if dotted.shape != train.shape:
        return [], {
            "filename": filename,
            "ok": False,
            "reason": f"shape mismatch dotted={dotted.shape}, train={train.shape}",
        }

    h, w = train.shape[:2]
    blobs, blurred = detect_dots_and_colors(dotted, train)

    # Store label assignments once in original coordinates, then project to each scale.
    dot_items = []
    for blob in blobs:
        y, x, _sigma = blob
        yy = int(y)
        xx = int(x)
        if yy < 0 or yy >= h or xx < 0 or xx >= w:
            continue

        b, g, r = blurred[yy, xx, :]
        cls = color_to_label_index(int(b), int(g), int(r))
        if cls is None:
            continue
        dot_items.append((float(x), float(y), int(cls)))

    rows = []
    for scale_id, scale in enumerate(scales):
        w_scaled = int(w * scale)
        h_scaled = int(h * scale)

        grid_w = w_scaled // patch_size
        grid_h = h_scaled // patch_size

        if grid_w <= 0 or grid_h <= 0:
            continue

        # +1 matches the public code; the final partial border is assigned but not emitted as a patch.
        res = np.zeros((grid_w + 1, grid_h + 1, 5), dtype=np.int16)

        for x, y, cls in dot_items:
            ix = int((x * scale) // patch_size)
            iy = int((y * scale) // patch_size)
            if 0 <= ix <= grid_w and 0 <= iy <= grid_h:
                res[ix, iy, cls] += 1

        for ix in range(grid_w):
            for iy in range(grid_h):
                counts = res[ix, iy, :].astype(int)
                sum_count = int(counts.sum())

                rows.append({
                    "filename": filename,
                    "scale_id": int(scale_id),
                    "scale": float(scale),
                    "ix": int(ix),
                    "iy": int(iy),
                    "x0": int(ix * patch_size),
                    "y0": int(iy * patch_size),
                    "w_scaled": int(w_scaled),
                    "h_scaled": int(h_scaled),
                    LABEL_COLUMNS[0]: int(counts[0]),
                    LABEL_COLUMNS[1]: int(counts[1]),
                    LABEL_COLUMNS[2]: int(counts[2]),
                    LABEL_COLUMNS[3]: int(counts[3]),
                    LABEL_COLUMNS[4]: int(counts[4]),
                    "sum_count": sum_count,
                    "is_positive": int(sum_count > 0),
                })

    info = {
        "filename": filename,
        "ok": True,
        "shape": [int(h), int(w), 3],
        "detected_dots": int(len(blobs)),
        "used_dots": int(len(dot_items)),
        "patch_rows": int(len(rows)),
    }
    return rows, info


def build_manifest(data_root, files, scales, patch_size, workers):
    jobs = [(str(data_root), fn, scales, patch_size) for fn in files]

    all_rows = []
    infos = []

    if workers <= 1:
        iterator = tqdm(jobs, desc="extract labels/patch manifest")
        for job in iterator:
            rows, info = process_one_image(job)
            all_rows.extend(rows)
            infos.append(info)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(process_one_image, job) for job in jobs]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="extract labels/patch manifest"):
                rows, info = fut.result()
                all_rows.extend(rows)
                infos.append(info)

    df = pd.DataFrame(all_rows)
    info_df = pd.DataFrame(infos).sort_values("filename", key=lambda s: s.map(numeric_sort_key))
    return df, info_df


def make_selection(df, scale_ids, bg_ratio, seed):
    sub = df[df["scale_id"].isin(scale_ids)].copy()

    pos = sub[sub["is_positive"] == 1].copy()
    bg = sub[sub["is_positive"] == 0].copy()

    need_bg = int(len(pos) * bg_ratio)
    bg_take = min(len(bg), need_bg)

    if bg_take > 0:
        bg_sel = bg.sample(n=bg_take, random_state=seed)
    else:
        bg_sel = bg.iloc[0:0].copy()

    selected = pd.concat([pos, bg_sel], axis=0)
    selected = selected.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    summary = {
        "candidate_total": int(len(sub)),
        "positive_all": int(len(pos)),
        "background_available": int(len(bg)),
        "selected_positive": int(len(pos)),
        "selected_background": int(len(bg_sel)),
        "selected_total": int(len(selected)),
        "target_background": int(need_bg),
        "bg_ratio_actual": float(len(bg_sel) / max(len(pos), 1)),
    }
    return selected, summary


def add_train_val_split(selected, val_ratio, seed):
    selected = selected.copy().reset_index(drop=True)
    n = len(selected)
    rng = np.random.default_rng(seed)
    order = np.arange(n)
    rng.shuffle(order)

    val_n = int(round(n * val_ratio))
    split = np.array(["train"] * n, dtype=object)
    split[order[:val_n]] = "val"

    selected["split"] = split
    return selected


def status_against_expected(value, expected, tolerance):
    if expected <= 0:
        return "SKIP"
    lo = expected * (1.0 - tolerance)
    hi = expected * (1.0 + tolerance)
    return "OK" if lo <= value <= hi else "CHECK"


def make_masked_scaled_image(data_root, filename, scale):
    data_root = Path(data_root)
    dotted = cv2.imread(str(data_root / "TrainDotted" / filename), cv2.IMREAD_COLOR)
    train = cv2.imread(str(data_root / "Train" / filename), cv2.IMREAD_COLOR)
    if dotted is None or train is None:
        raise RuntimeError(f"failed to read {filename}")
    if dotted.shape != train.shape:
        raise RuntimeError(f"shape mismatch {filename}")

    # Same mask logic as the public patch code.
    valid_mask = (np.sum(dotted, axis=2) > 20).astype("uint8")
    valid_mask = cv2.cvtColor(valid_mask, cv2.COLOR_GRAY2BGR)
    masked = train * valid_mask

    h, w = train.shape[:2]
    w_scaled = int(w * scale)
    h_scaled = int(h * scale)
    img = cv2.resize(masked, (w_scaled, h_scaled), interpolation=cv2.INTER_AREA)
    return img


def save_patch_images(selected, data_root, out_dir, patch_size, jpg_quality):
    out_dir = Path(out_dir)
    patch_paths = [""] * len(selected)

    groups = selected.groupby(["filename", "scale_id"], sort=False)
    for (filename, scale_id), g in tqdm(groups, total=len(groups), desc="save selected patch jpg"):
        scale = float(g.iloc[0]["scale"])
        img = make_masked_scaled_image(data_root, filename, scale)

        stem = Path(filename).stem
        for idx, row in g.iterrows():
            x0 = int(row["x0"])
            y0 = int(row["y0"])
            split = str(row["split"])
            ix = int(row["ix"])
            iy = int(row["iy"])

            patch = img[y0:y0 + patch_size, x0:x0 + patch_size, :]
            if patch.shape[0] != patch_size or patch.shape[1] != patch_size:
                continue

            rel_path = Path("patches") / split / stem / f"{stem}_s{int(scale_id)}_x{ix:03d}_y{iy:03d}.jpg"
            abs_path = out_dir / rel_path
            abs_path.parent.mkdir(parents=True, exist_ok=True)

            ok = cv2.imwrite(
                str(abs_path),
                patch,
                [int(cv2.IMWRITE_JPEG_QUALITY), int(jpg_quality)]
            )
            if not ok:
                raise RuntimeError(f"cv2.imwrite failed: {abs_path}")

            patch_paths[idx] = str(rel_path).replace(os.sep, "/")

    selected = selected.copy()
    selected["patch_path"] = patch_paths
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--patch_size", type=int, default=300)
    parser.add_argument("--scales", type=str, default="1,0.9,0.81,0.729,0.6561")
    parser.add_argument("--bg_ratio", type=int, default=3)
    parser.add_argument("--val_ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--include_mismatch", type=int, default=0)
    parser.add_argument("--save_candidates", type=int, default=0)
    parser.add_argument("--save_patch_images", type=int, default=0)
    parser.add_argument("--jpg_quality", type=int, default=95)
    parser.add_argument("--expected_single", type=int, default=57000)
    parser.add_argument("--expected_full", type=int, default=230000)
    parser.add_argument("--tolerance", type=float, default=0.20)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scales = parse_scales(args.scales)

    files, mismatch = list_train_files(data_root, include_mismatch=bool(args.include_mismatch))
    print(f"[INFO] data_root           : {data_root}")
    print(f"[INFO] out_dir             : {out_dir}")
    print(f"[INFO] Train images used   : {len(files)}")
    print(f"[INFO] Mismatch excluded   : {len(mismatch) if not args.include_mismatch else 0}")
    print(f"[INFO] patch_size          : {args.patch_size}")
    print(f"[INFO] scales              : {scales}")
    print(f"[INFO] bg ratio            : 1 positive + {args.bg_ratio} background")
    print(f"[INFO] save_patch_images   : {bool(args.save_patch_images)}")

    df, info_df = build_manifest(
        data_root=data_root,
        files=files,
        scales=scales,
        patch_size=args.patch_size,
        workers=args.workers,
    )

    if len(df) == 0:
        raise RuntimeError("No patch rows generated. Check DATA_ROOT, Train, TrainDotted, and image format.")

    info_df.to_csv(out_dir / "image_extract_log.csv", index=False)

    if args.save_candidates:
        df.to_csv(out_dir / "candidate_manifest_all_scales.csv", index=False)

    # Count check for the paper text:
    # without scale augmentation = scale_id 0 only
    # with scale augmentation = all scale ids
    single_sel, single_summary = make_selection(
        df=df,
        scale_ids=[0],
        bg_ratio=args.bg_ratio,
        seed=args.seed,
    )
    full_sel, full_summary = make_selection(
        df=df,
        scale_ids=list(range(len(scales))),
        bg_ratio=args.bg_ratio,
        seed=args.seed,
    )

    full_sel = add_train_val_split(full_sel, val_ratio=args.val_ratio, seed=args.seed)

    # Optional: actually save selected patches as jpg.
    # For the first verification pass, keeping this off is saner.
    if args.save_patch_images:
        full_sel = save_patch_images(
            selected=full_sel,
            data_root=data_root,
            out_dir=out_dir,
            patch_size=args.patch_size,
            jpg_quality=args.jpg_quality,
        )
    else:
        full_sel["patch_path"] = ""

    train_df = full_sel[full_sel["split"] == "train"].reset_index(drop=True)
    val_df = full_sel[full_sel["split"] == "val"].reset_index(drop=True)

    full_sel.to_csv(out_dir / "labels_selected_all.csv", index=False)
    train_df.to_csv(out_dir / "labels_train.csv", index=False)
    val_df.to_csv(out_dir / "labels_val.csv", index=False)

    by_scale = []
    for scale_id, g in df.groupby("scale_id"):
        by_scale.append({
            "scale_id": int(scale_id),
            "scale": float(g["scale"].iloc[0]),
            "candidate_total": int(len(g)),
            "positive": int(g["is_positive"].sum()),
            "background": int((g["is_positive"] == 0).sum()),
        })

    summary = {
        "data_root": str(data_root),
        "out_dir": str(out_dir),
        "patch_size": int(args.patch_size),
        "scales": [float(x) for x in scales],
        "bg_ratio": int(args.bg_ratio),
        "val_ratio": float(args.val_ratio),
        "seed": int(args.seed),
        "train_images_used": int(len(files)),
        "mismatch_found": int(len(mismatch)),
        "include_mismatch": bool(args.include_mismatch),
        "candidate_by_scale": by_scale,
        "without_scale_augmentation_scale1_only": single_summary,
        "with_scale_augmentation_all_scales": full_summary,
        "train_val_after_full_selection": {
            "train_total": int(len(train_df)),
            "val_total": int(len(val_df)),
            "all_total": int(len(full_sel)),
            "train_ratio": float(len(train_df) / max(len(full_sel), 1)),
            "val_ratio": float(len(val_df) / max(len(full_sel), 1)),
        },
        "expected_check": {
            "single_scale_expected_about": int(args.expected_single),
            "single_scale_status": status_against_expected(
                single_summary["selected_total"], args.expected_single, args.tolerance
            ),
            "full_scale_expected_about": int(args.expected_full),
            "full_scale_status": status_against_expected(
                full_summary["selected_total"], args.expected_full, args.tolerance
            ),
            "tolerance": float(args.tolerance),
        },
    }

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n========== COUNT CHECK ==========")
    print(
        f"without scale augmentation | selected_total = {single_summary['selected_total']:,} "
        f"= pos {single_summary['selected_positive']:,} + bg {single_summary['selected_background']:,} "
        f"| paper says about {args.expected_single:,} "
        f"| {summary['expected_check']['single_scale_status']}"
    )
    print(
        f"with scale augmentation    | selected_total = {full_summary['selected_total']:,} "
        f"= pos {full_summary['selected_positive']:,} + bg {full_summary['selected_background']:,} "
        f"| paper says about {args.expected_full:,} "
        f"| {summary['expected_check']['full_scale_status']}"
    )
    print(
        f"train / val                | train = {len(train_df):,}, val = {len(val_df):,}, "
        f"all = {len(full_sel):,}"
    )
    print("\n[OUTPUT]")
    print(f"- {out_dir / 'labels_selected_all.csv'}")
    print(f"- {out_dir / 'labels_train.csv'}")
    print(f"- {out_dir / 'labels_val.csv'}")
    print(f"- {out_dir / 'summary.json'}")
    print(f"- {out_dir / 'image_extract_log.csv'}")
    print("=================================\n")


if __name__ == "__main__":
    main()
