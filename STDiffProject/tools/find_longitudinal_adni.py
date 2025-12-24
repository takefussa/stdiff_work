#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
find_longitudinal_adni.py (FULL ONLY)

ADNI1/2/3 の meta JSON から:
- timeline.csv    : 1行=1スキャン（pidごと・日付順）
- subjects.csv    : 1行=1患者（時点数・期間など）
- modalities.csv  : cohort×modality 件数
- longitudinal_pids.csv : 縦断に使える患者（min_tp以上のユニークday）
- triplets.csv    : 2->1 学習用（t0,t1->t2）の連続3時点一覧（全スライディング）

★重要: この版は FULL 固定です。
- path は常に path_full / path_full_mni を使用（half は一切使わない）
"""

import os
import json
import csv
import argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict, Counter


def parse_date(s: str):
    """よくある日付表記をなるべく拾う"""
    if s is None:
        return None
    s = str(s).strip()
    if not s:
        return None

    fmts = [
        "%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d",
        "%m/%d/%Y", "%m-%d-%Y",
        "%Y%m%d",
    ]
    for fmt in fmts:
        try:
            return datetime.strptime(s, fmt)
        except Exception:
            pass
    return None


def guess_modality(rec: dict) -> str:
    """
    JSON内の文字列からざっくり modality 推定
    """
    keys = (
        "preprocessing", "plane", "path_full", "path_half",
        "path_full_mni", "path_half_mni", "series", "desc"
    )
    txt = " ".join(str(rec.get(k, "")) for k in keys).upper()

    if "FLAIR" in txt:
        return "FLAIR"
    if "DTI" in txt or "DIFF" in txt or "DWI" in txt:
        return "dMRI"
    if "FMRI" in txt or "REST" in txt:
        return "fMRI"
    if "ASL" in txt:
        return "ASL"
    if "GRE" in txt or "T2*" in txt:
        return "T2*GRE"
    if "T2" in txt:
        return "T2"
    if "MT1" in txt or " T1" in txt or "T1 " in txt or "T1_" in txt or "T1W" in txt:
        return "T1w"
    return "unknown"


def guess_plane(rec: dict) -> str:
    """
    plane が無いことが多いので、文字列からも推測して返す
    """
    # まずは明示キー
    p = str(rec.get("plane", "")).upper().strip()
    if p:
        if "AX" in p:
            return "AXIAL"
        if "SAG" in p:
            return "SAGITTAL"
        if "COR" in p:
            return "CORONAL"
        return p

    # 無い場合は path / preprocessing あたりから推測
    txt = " ".join(str(rec.get(k, "")) for k in ("preprocessing", "path_full", "path_half", "desc", "series")).upper()
    if "AXIAL" in txt or "_AX_" in txt or " AX " in txt:
        return "AXIAL"
    if "SAGITTAL" in txt or "_SAG_" in txt or " SAG " in txt:
        return "SAGITTAL"
    if "CORONAL" in txt or "_COR_" in txt or " COR " in txt:
        return "CORONAL"
    return "unknown"


def pick_path_full_only(rec: dict, mni: bool = False):
    """★FULL固定：halfは絶対に使わない"""
    return rec.get("path_full_mni") if mni else rec.get("path_full")


def safe_float(x):
    try:
        if x in (None, "", "nan", "NaN"):
            return None
        return float(x)
    except Exception:
        return None


def years_between(d0: datetime, d1: datetime) -> float:
    if not (d0 and d1):
        return 0.0
    return (d1 - d0).days / 365.2425


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="出力フォルダ")
    ap.add_argument("--jsons", nargs="*", default=[
        "/data2/radiology_datas/clean3/meta/json/ADNI1.json",
        "/data2/radiology_datas/clean3/meta/json/ADNI2.json",
        "/data2/radiology_datas/clean3/meta/json/ADNI3.json",
    ], help="入力JSON群（省略可）")

    # ★size引数は廃止（FULL固定）
    ap.add_argument("--mni", action="store_true", help="MNIパス（path_full_mni）を使う")

    ap.add_argument("--target_modality", default="T1w", help="縦断抽出の対象modality（例: T1w）")
    ap.add_argument("--target_plane", default="", help="縦断抽出の対象plane（例: AXIAL）。空なら無視")
    ap.add_argument("--min_tp", type=int, default=3, help="縦断と見なす最低時点数（ユニークday数）")

    ap.add_argument("--require_path", action="store_true", help="path が無いレコードは捨てる")
    ap.add_argument("--check_exists", action="store_true", help="path の実体が存在するものだけ採用")
    ap.add_argument("--dedupe_by_day", action="store_true", help="同一pid・同一dayの重複を1つにまとめる（最小uid優先）")

    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []

    # ---- load JSONs ----
    for jp in args.jsons:
        jp = Path(jp)
        cohort = jp.stem.upper()
        if not jp.exists():
            print(f"[WARN] missing: {jp}")
            continue

        try:
            data = json.loads(jp.read_text())
        except Exception as e:
            print(f"[WARN] failed to read json: {jp} ({e})")
            continue

        if not isinstance(data, list):
            print(f"[WARN] json is not list: {jp}")
            continue

        for rec in data:
            if not isinstance(rec, dict):
                continue

            pid = rec.get("pid")
            uid = rec.get("uid")
            day = rec.get("day")
            dt = parse_date(day)

            if not pid or uid is None or not day or not dt:
                continue

            modality = guess_modality(rec)
            plane = guess_plane(rec)

            # ★FULL固定
            path = pick_path_full_only(rec, args.mni)

            row = {
                "cohort": cohort,
                "pid": pid,
                "uid": str(uid),
                "day": str(day),
                "year": dt.year,
                "plane": plane,
                "modality": modality,
                "class": rec.get("class"),
                "mmse": rec.get("mmse"),
                "moca": rec.get("moca"),
                "strength": rec.get("strength"),
                "manufacturer": rec.get("manufacturer"),
                "model": rec.get("model"),
                "path": path,
            }
            all_rows.append(row)

    if not all_rows:
        raise SystemExit("[ERROR] no valid records loaded (check json paths / keys)")

    # ---- filters for timeline ----
    if args.require_path:
        all_rows = [r for r in all_rows if r.get("path")]

    if args.check_exists:
        tmp = []
        for r in all_rows:
            p = r.get("path")
            if p and os.path.exists(p):
                tmp.append(r)
        all_rows = tmp

    if not all_rows:
        raise SystemExit("[ERROR] all rows filtered out. (full paths missing or not exists)")

    # ---- timeline.csv ----
    all_rows.sort(key=lambda r: (r["pid"], r["day"], r["uid"]))
    timeline_path = out_dir / "timeline.csv"
    with timeline_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"[OK] timeline.csv: {timeline_path} ({len(all_rows)} rows)")

    # ---- subjects.csv ----
    by_pid = defaultdict(list)
    for r in all_rows:
        by_pid[r["pid"]].append(r)

    subjects = []
    for pid, rs in by_pid.items():
        rs_sorted = sorted(rs, key=lambda r: (r["day"], r["uid"]))
        dts = [parse_date(r["day"]) for r in rs_sorted]
        d0 = dts[0] if dts else None
        d1 = dts[-1] if dts else None

        day_set = sorted(set(r["day"] for r in rs_sorted))
        span = round(years_between(d0, d1), 3) if (d0 and d1) else ""

        classes = [r["class"] for r in rs_sorted if r.get("class")]
        mmse_vals = [safe_float(r.get("mmse")) for r in rs_sorted]
        mmse_vals = [v for v in mmse_vals if v is not None]

        subjects.append({
            "pid": pid,
            "n_scans": len(rs_sorted),
            "n_unique_days": len(day_set),
            "first_day": rs_sorted[0]["day"],
            "last_day": rs_sorted[-1]["day"],
            "span_years": span,
            "classes_seen": "|".join(sorted(set(map(str, classes)))) if classes else "",
            "planes": "|".join(sorted(set(r["plane"] for r in rs_sorted))),
            "modalities": "|".join(sorted(set(r["modality"] for r in rs_sorted))),
            "strengths": "|".join(sorted(set(str(r.get("strength")) for r in rs_sorted))),
            "manufacturers": "|".join(sorted(set(str(r.get("manufacturer")) for r in rs_sorted))),
            "mmse_first": mmse_vals[0] if mmse_vals else "",
            "mmse_last": mmse_vals[-1] if mmse_vals else "",
        })

    subjects.sort(key=lambda r: r["pid"])
    subjects_path = out_dir / "subjects.csv"
    with subjects_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(subjects[0].keys()))
        w.writeheader()
        w.writerows(subjects)
    print(f"[OK] subjects.csv: {subjects_path} ({len(subjects)} pids)")

    # ---- modalities.csv ----
    cnt = Counter((r["cohort"], r["modality"]) for r in all_rows)
    mod_rows = [{"cohort": c, "modality": m, "count": n} for (c, m), n in sorted(cnt.items())]
    mod_path = out_dir / "modalities.csv"
    with mod_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cohort", "modality", "count"])
        w.writeheader()
        w.writerows(mod_rows)
    print(f"[OK] modalities.csv: {mod_path}")

    # ---- longitudinal extraction ----
    TARGET_MODALITY = args.target_modality
    TARGET_PLANE = args.target_plane.strip().upper()

    longitudinal_rows = []
    triplet_rows = []

    for pid, rs in by_pid.items():
        # 1) filter modality/plane/path
        rs_f = []
        for r in rs:
            if r.get("modality") != TARGET_MODALITY:
                continue
            if TARGET_PLANE and r.get("plane") != TARGET_PLANE:
                continue
            if args.require_path and not r.get("path"):
                continue
            if args.check_exists and r.get("path") and (not os.path.exists(r["path"])):
                continue
            rs_f.append(r)

        if not rs_f:
            continue

        # 2) sort by date
        rs_f = sorted(rs_f, key=lambda r: (r["day"], r["uid"]))

        # 3) dedupe same day (optional)
        if args.dedupe_by_day:
            by_day = {}
            for r in rs_f:
                d = r["day"]
                if d not in by_day:
                    by_day[d] = r
                else:
                    if str(r["uid"]) < str(by_day[d]["uid"]):
                        by_day[d] = r
            rs_u = [by_day[d] for d in sorted(by_day.keys())]
        else:
            rs_u = rs_f

        unique_days = sorted(set(r["day"] for r in rs_u))
        if len(unique_days) < args.min_tp:
            continue

        # triplet用: 日付ごと代表（重複日があっても代表化）
        by_day2 = {}
        for r in rs_f:
            by_day2.setdefault(r["day"], r)
        rs_rep = [by_day2[d] for d in sorted(by_day2.keys())]

        if len(rs_rep) < args.min_tp:
            continue

        d0 = parse_date(rs_rep[0]["day"])
        d1 = parse_date(rs_rep[-1]["day"])

        longitudinal_rows.append({
            "pid": pid,
            "n_timepoints": len(rs_rep),
            "first_day": rs_rep[0]["day"],
            "last_day": rs_rep[-1]["day"],
            "span_years": round(years_between(d0, d1), 3) if (d0 and d1) else "",
            "modality": TARGET_MODALITY,
            "plane": TARGET_PLANE if TARGET_PLANE else "",
            "paths": "|".join(str(r.get("path", "")) for r in rs_rep),
            "uids": "|".join(str(r.get("uid", "")) for r in rs_rep),
            "cohorts": "|".join(str(r.get("cohort", "")) for r in rs_rep),
        })

        # 5) triplets sliding window
        for i in range(len(rs_rep) - 2):
            r0, r1, r2 = rs_rep[i], rs_rep[i + 1], rs_rep[i + 2]
            dt0, dt1, dt2 = parse_date(r0["day"]), parse_date(r1["day"]), parse_date(r2["day"])
            if not (dt0 and dt1 and dt2):
                continue

            triplet_rows.append({
                "pid": pid,
                "t0_day": r0["day"], "t1_day": r1["day"], "t2_day": r2["day"],
                "dt01_years": round(years_between(dt0, dt1), 4),
                "dt12_years": round(years_between(dt1, dt2), 4),
                "t0_uid": r0["uid"], "t1_uid": r1["uid"], "t2_uid": r2["uid"],
                "t0_path": r0.get("path", ""), "t1_path": r1.get("path", ""), "t2_path": r2.get("path", ""),
                "cohort0": r0.get("cohort", ""), "cohort1": r1.get("cohort", ""), "cohort2": r2.get("cohort", ""),
            })

    longitudinal_path = out_dir / "longitudinal_pids.csv"
    with longitudinal_path.open("w", newline="") as f:
        if longitudinal_rows:
            w = csv.DictWriter(f, fieldnames=list(longitudinal_rows[0].keys()))
            w.writeheader()
            w.writerows(longitudinal_rows)
        else:
            f.write("")
    print(f"[OK] longitudinal_pids.csv: {longitudinal_path} ({len(longitudinal_rows)} pids)")

    triplets_path = out_dir / "triplets.csv"
    with triplets_path.open("w", newline="") as f:
        if triplet_rows:
            w = csv.DictWriter(f, fieldnames=list(triplet_rows[0].keys()))
            w.writeheader()
            w.writerows(triplet_rows)
        else:
            f.write("")
    print(f"[OK] triplets.csv: {triplets_path} ({len(triplet_rows)} triplets)")

    print("\n[INFO] FULL ONLY mode is enabled:")
    print("  - using path_full (or path_full_mni with --mni)")
    print("  Longitudinal (=経年) means: same pid has >=min_tp unique scan days after filtering.")
    print("  triplets.csv is directly usable for 2->1 training (t0,t1 -> t2).")


if __name__ == "__main__":
    main()
