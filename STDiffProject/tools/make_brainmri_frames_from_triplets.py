#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
make_brainmri_frames_from_triplets.py

triplets.csv (t0,t1,t2_path が .nii) から、
STDiffProject が読みやすい BAIR風フォルダ構造に変換してPNGを書き出す。

出力構造:
  out_root/
    train/<example_id>/0000.png,0001.png,0002.png
    test/<example_id>/0000.png,0001.png,0002.png
  out_root/index.csv

★安全装置:
- triplets.csv に /half/ が混ざってたら即エラー（FULL運用徹底）
"""

import os
import csv
import argparse
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
from PIL import Image
import nibabel as nib


def percentile_norm_to_uint8(x: np.ndarray, pmin=0.5, pmax=99.5) -> np.ndarray:
    """
    MRI強度を頑健に0..255へ（背景0が多いので 0以外でpercentileを取る）
    """
    x = x.astype(np.float32)
    finite = np.isfinite(x)
    if not np.any(finite):
        return np.zeros_like(x, dtype=np.uint8)

    nz = x[finite & (x != 0)]
    if nz.size < 50:
        return np.zeros_like(x, dtype=np.uint8)

    lo, hi = np.percentile(nz, [pmin, pmax])
    if hi <= lo:
        return np.zeros_like(x, dtype=np.uint8)

    y = np.clip(x, lo, hi)
    y = (y - lo) / (hi - lo + 1e-8)
    y = (y * 255.0).round()
    return y.astype(np.uint8)


def pad_center(img: np.ndarray, target_hw: Tuple[int, int], fill=0) -> np.ndarray:
    """2D (H,W) を target_hw (H,W) に center pad。大きい場合はcenter crop。"""
    assert img.ndim == 2
    th, tw = target_hw
    h, w = img.shape

    # crop if needed
    if h > th:
        top = (h - th) // 2
        img = img[top:top + th, :]
        h = th
    if w > tw:
        left = (w - tw) // 2
        img = img[:, left:left + tw]
        w = tw

    out = np.full((th, tw), fill, dtype=img.dtype)
    top = (th - h) // 2
    left = (tw - w) // 2
    out[top:top + h, left:left + w] = img
    return out


def extract_slice(vol: np.ndarray, axis: int, idx: int) -> np.ndarray:
    """3D volume から axis 方向 idx の2Dを取り出す。戻りは (H,W)。"""
    if vol.ndim != 3:
        raise ValueError(f"volume must be 3D, got {vol.ndim}D")
    if axis == 0:
        sl = vol[idx, :, :]
    elif axis == 1:
        sl = vol[:, idx, :]
    elif axis == 2:
        sl = vol[:, :, idx]
    else:
        raise ValueError("axis must be 0/1/2")
    return np.asarray(sl)


def choose_slice_indices(n_slices: int, mode: str, num: int, start: int, end: int) -> List[int]:
    """
    - mode=even  : start..end の範囲から num 本を等間隔
    - mode=center: 真ん中付近 num 本（連続）
    """
    if end <= 0 or end > n_slices:
        end = n_slices
    start = max(0, start)
    end = max(start + 1, end)

    if mode == "even":
        if num <= 1:
            return [int((start + end - 1) / 2)]
        xs = np.linspace(start, end - 1, num=num)
        return [int(round(v)) for v in xs]
    elif mode == "center":
        mid = (start + end - 1) // 2
        half = num // 2
        idxs = list(range(mid - half, mid - half + num))
        idxs = [min(max(i, start), end - 1) for i in idxs]
        out = []
        for i in idxs:
            if i not in out:
                out.append(i)
        return out
    else:
        raise ValueError("mode must be 'even' or 'center'")


def pid_split(pids: List[str], test_ratio: float, seed: int) -> Dict[str, str]:
    """pid単位で train/test を固定割り当て（リーク防止）"""
    rng = np.random.default_rng(seed)
    pids = sorted(set(pids))
    rng.shuffle(pids)
    n_test = int(round(len(pids) * test_ratio))
    test_set = set(pids[:n_test])
    return {pid: ("test" if pid in test_set else "train") for pid in pids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--triplets", required=True, help="triplets.csv path")
    ap.add_argument("--out_root", required=True, help="出力root (brainmri_frames)")
    ap.add_argument("--axis", type=int, default=2, help="axial slicing axis (default 2)")
    ap.add_argument("--pad", type=int, default=224, help="pad/crop target size (square)")
    ap.add_argument("--slice_mode", choices=["even", "center"], default="center")
    ap.add_argument("--num_slices", type=int, default=1, help="1 triplet から何slice作るか（center+1=中央1枚）")
    ap.add_argument("--slice_start", type=int, default=0, help="slice選択範囲 start (inclusive)")
    ap.add_argument("--slice_end", type=int, default=0, help="slice選択範囲 end (exclusive, 0なら末尾)")
    ap.add_argument("--test_ratio", type=float, default=0.1, help="pid単位 split")
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--max_triplets", type=int, default=0, help="デバッグ用。0=全部")
    ap.add_argument("--pmin", type=float, default=0.5, help="percentile norm pmin")
    ap.add_argument("--pmax", type=float, default=99.5, help="percentile norm pmax")
    args = ap.parse_args()

    df = pd.read_csv(args.triplets)
    if args.max_triplets and args.max_triplets > 0:
        df = df.iloc[:args.max_triplets].copy()

    # ★FULL徹底: /half/ が混ざってたら即死
    for col in ("t0_path", "t1_path", "t2_path"):
        if df[col].astype(str).str.contains("/half/").any():
            raise ValueError(f"triplets contains /half/ in column {col}. Please generate FULL triplets only.")

    out_root = Path(args.out_root).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)

    pid2split = pid_split(df["pid"].tolist(), test_ratio=args.test_ratio, seed=args.seed)

    index_rows = []
    n_written = 0

    for _, r in df.iterrows():
        pid = str(r["pid"])
        split = pid2split[pid]

        t0p, t1p, t2p = r["t0_path"], r["t1_path"], r["t2_path"]
        t0uid, t1uid, t2uid = str(r["t0_uid"]), str(r["t1_uid"]), str(r["t2_uid"])

        v0 = np.asanyarray(nib.load(t0p).dataobj)
        v1 = np.asanyarray(nib.load(t1p).dataobj)
        v2 = np.asanyarray(nib.load(t2p).dataobj)

        n_slices = min(v0.shape[args.axis], v1.shape[args.axis], v2.shape[args.axis])

        idxs = choose_slice_indices(
            n_slices=n_slices,
            mode=args.slice_mode,
            num=args.num_slices,
            start=args.slice_start,
            end=args.slice_end,
        )

        for z in idxs:
            s0 = extract_slice(v0, args.axis, z)
            s1 = extract_slice(v1, args.axis, z)
            s2 = extract_slice(v2, args.axis, z)

            s0 = percentile_norm_to_uint8(s0, pmin=args.pmin, pmax=args.pmax)
            s1 = percentile_norm_to_uint8(s1, pmin=args.pmin, pmax=args.pmax)
            s2 = percentile_norm_to_uint8(s2, pmin=args.pmin, pmax=args.pmax)

            target = (args.pad, args.pad)
            s0 = pad_center(s0, target_hw=target, fill=0)
            s1 = pad_center(s1, target_hw=target, fill=0)
            s2 = pad_center(s2, target_hw=target, fill=0)

            ex_id = f"{pid}__{t0uid}-{t1uid}-{t2uid}__z{z:03d}"
            ex_dir = out_root / split / ex_id
            ex_dir.mkdir(parents=True, exist_ok=True)

            Image.fromarray(s0, mode="L").save(ex_dir / "0000.png")
            Image.fromarray(s1, mode="L").save(ex_dir / "0001.png")
            Image.fromarray(s2, mode="L").save(ex_dir / "0002.png")

            index_rows.append({
                "split": split,
                "example_id": ex_id,
                "pid": pid,
                "z": z,
                "t0_day": r["t0_day"], "t1_day": r["t1_day"], "t2_day": r["t2_day"],
                "dt01_years": r.get("dt01_years", ""), "dt12_years": r.get("dt12_years", ""),
                "t0_uid": t0uid, "t1_uid": t1uid, "t2_uid": t2uid,
                "t0_path": t0p, "t1_path": t1p, "t2_path": t2p,
            })
            n_written += 1

    index_path = out_root / "index.csv"
    with index_path.open("w", newline="") as f:
        if index_rows:
            w = csv.DictWriter(f, fieldnames=list(index_rows[0].keys()))
            w.writeheader()
            w.writerows(index_rows)
        else:
            f.write("")

    print(f"[OK] wrote {n_written} examples into: {out_root}")
    print(f"[OK] index: {index_path}")


if __name__ == "__main__":
    main()
