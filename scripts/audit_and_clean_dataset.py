"""Audit, clean, deduplicate, and re-split the Vietnamese traffic sign dataset.

Key operations:
1. Canonicalize fragmented class names (e.g., 102_1..102_50, 102, p102 -> p102).
2. Convert YOLO polygon annotations into normalized axis-aligned bounding boxes.
3. Detect exact duplicates (SHA-256) and near-duplicate clusters (64-bit dHash).
4. Perform group-stratified train/valid/test splitting to prevent cross-split leakage.
5. Export cleaned YOLO dataset, optional zip archive, and JSON/Markdown audit reports.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageOps


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class SampleRecord:
    sample_id: str
    orig_split: str
    image_path: Path
    label_path: Path
    width: int
    height: int
    sha256: str
    dhash: int
    boxes: List[Tuple[int, float, float, float, float]] = field(default_factory=list)
    raw_bbox_count: int = 0
    raw_poly_count: int = 0


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def parse_raw_names(yaml_path: Path) -> List[str]:
    text = yaml_path.read_text(encoding="utf-8")
    match = re.search(r"names:\s*(\[.*?\])", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"Could not parse 'names' list from {yaml_path}")
    return [str(x) for x in ast.literal_eval(match.group(1))]


def canonicalize_class_name(raw_name: str) -> str:
    base = re.sub(r"_\d+$", "", raw_name.strip().lower())
    if not base.startswith("p"):
        base = "p" + base
    return base


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def parse_yolo_line_to_bbox(line: str) -> Tuple[int, float, float, float, float, bool] | None:
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    cls_id = int(parts[0])
    coords = [float(v) for v in parts[1:]]

    if len(parts) == 5:
        xc, yc, w, h = coords
        is_poly = False
    else:
        if len(coords) % 2 != 0:
            coords = coords[:-1]
        xs = coords[0::2]
        ys = coords[1::2]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        xc = (x_min + x_max) / 2.0
        yc = (y_min + y_max) / 2.0
        w = x_max - x_min
        h = y_max - y_min
        is_poly = True

    x1 = max(0.0, min(1.0, xc - w / 2.0))
    y1 = max(0.0, min(1.0, yc - h / 2.0))
    x2 = max(0.0, min(1.0, xc + w / 2.0))
    y2 = max(0.0, min(1.0, yc + h / 2.0))
    nw = x2 - x1
    nh = y2 - y1
    if nw <= 1e-4 or nh <= 1e-4:
        return None
    nxc = (x1 + x2) / 2.0
    nyc = (y1 + y2) / 2.0
    return cls_id, nxc, nyc, nw, nh, is_poly


def load_records(
    raw_dir: Path,
    raw_names: List[str],
    canon_to_id: Dict[str, int],
) -> Tuple[List[SampleRecord], Dict[str, int]]:
    records: List[SampleRecord] = []
    stats = Counter()

    for split in ("train", "valid", "test"):
        img_dir = raw_dir / split / "images"
        lbl_dir = raw_dir / split / "labels"
        if not img_dir.exists():
            continue

        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                stats["missing_label_files"] += 1
                continue

            try:
                raw_bytes = img_path.read_bytes()
                sha = hashlib.sha256(raw_bytes).hexdigest()
                with Image.open(img_path) as im:
                    im = ImageOps.exif_transpose(im)
                    w, h = im.size
                    dh = compute_dhash(im)
            except Exception:
                stats["corrupt_images"] += 1
                continue

            boxes: List[Tuple[int, float, float, float, float]] = []
            raw_bbox_count = 0
            raw_poly_count = 0

            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                stats["empty_label_files"] += 1

            for ln in lines:
                parsed = parse_yolo_line_to_bbox(ln)
                if parsed is None:
                    stats["dropped_invalid_boxes"] += 1
                    continue
                raw_cid, xc, yc, bw, bh, is_poly = parsed
                if is_poly:
                    raw_poly_count += 1
                else:
                    raw_bbox_count += 1
                canon_name = canonicalize_class_name(raw_names[raw_cid])
                new_cid = canon_to_id[canon_name]
                boxes.append((new_cid, xc, yc, bw, bh))

            records.append(
                SampleRecord(
                    sample_id=f"{split}_{img_path.stem}",
                    orig_split=split,
                    image_path=img_path,
                    label_path=lbl_path,
                    width=w,
                    height=h,
                    sha256=sha,
                    dhash=dh,
                    boxes=boxes,
                    raw_bbox_count=raw_bbox_count,
                    raw_poly_count=raw_poly_count,
                )
            )
            stats["total_loaded_images"] += 1
            stats["total_raw_bbox"] += raw_bbox_count
            stats["total_raw_poly"] += raw_poly_count

    return records, dict(stats)


def deduplicate_exact(records: List[SampleRecord]) -> Tuple[List[SampleRecord], int, int]:
    """Remove exact SHA-256 duplicates, keeping the record with most boxes."""
    by_hash: Dict[str, List[SampleRecord]] = defaultdict(list)
    for rec in records:
        by_hash[rec.sha256].append(rec)

    kept: List[SampleRecord] = []
    exact_dups_removed = 0
    cross_split_exact_leaks = 0

    for group in by_hash.values():
        if len(group) > 1:
            splits = {r.orig_split for r in group}
            if len(splits) > 1:
                cross_split_exact_leaks += 1
            group.sort(key=lambda r: (len(r.boxes), r.orig_split == "train"), reverse=True)
            exact_dups_removed += len(group) - 1
        kept.append(group[0])

    return kept, exact_dups_removed, cross_split_exact_leaks


def cluster_near_duplicates(
    records: List[SampleRecord],
    max_hamming: int = 6,
) -> Tuple[List[List[SampleRecord]], int]:
    """Cluster near-duplicate images via 64-bit dHash Hamming distance."""
    n = len(records)
    uf = UnionFind(n)
    hashes = [r.dhash for r in records]

    for i in range(n):
        hi = hashes[i]
        for j in range(i + 1, n):
            if (hi ^ hashes[j]).bit_count() <= max_hamming:
                uf.union(i, j)

    groups_map: Dict[int, List[SampleRecord]] = defaultdict(list)
    for idx, rec in enumerate(records):
        groups_map[uf.find(idx)].append(rec)

    groups = list(groups_map.values())
    cross_split_near_leaks = sum(
        1 for g in groups if len(g) > 1 and len({r.orig_split for r in g}) > 1
    )
    return groups, cross_split_near_leaks


def group_stratified_split(
    groups: List[List[SampleRecord]],
    num_classes: int,
    train_ratio: float = 0.75,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[SampleRecord]]:
    """Assign each near-duplicate group atomically to train/valid/test with stratification."""
    rng = random.Random(seed)
    target_ratios = {
        "train": train_ratio,
        "valid": val_ratio,
        "test": max(0.0, 1.0 - train_ratio - val_ratio),
    }

    total_class_counts = Counter()
    group_class_counts: List[Counter] = []
    for g in groups:
        c = Counter()
        for r in g:
            for box in r.boxes:
                c[box[0]] += 1
        group_class_counts.append(c)
        total_class_counts.update(c)

    # Sort groups by rarest contained class first (greedy iterative stratification)
    indexed_groups = list(enumerate(groups))
    rng.shuffle(indexed_groups)

    def group_priority(item: Tuple[int, List[SampleRecord]]) -> Tuple[int, int]:
        idx, g = item
        c = group_class_counts[idx]
        if not c:
            return (10**9, -len(g))
        rarest = min(total_class_counts[cid] for cid in c)
        return (rarest, -len(g))

    indexed_groups.sort(key=group_priority)

    split_records: Dict[str, List[SampleRecord]] = {"train": [], "valid": [], "test": []}
    split_class_counts: Dict[str, Counter] = {s: Counter() for s in split_records}
    total_images = sum(len(g) for g in groups)

    for idx, g in indexed_groups:
        gc = group_class_counts[idx]
        best_split = "train"
        best_score = -1e18

        for split_name, ratio in target_ratios.items():
            # Image-count deficit
            desired_imgs = ratio * total_images
            img_deficit = (desired_imgs - len(split_records[split_name])) / max(1.0, desired_imgs)

            # Class-count deficit weighted toward rarer classes
            if gc:
                class_deficits = []
                for cid in gc:
                    desired_c = ratio * total_class_counts[cid]
                    cur_c = split_class_counts[split_name][cid]
                    deficit = (desired_c - cur_c) / max(0.5, desired_c)
                    weight = 1.0 / max(1.0, float(total_class_counts[cid]))
                    class_deficits.append(deficit * (1.0 + 10.0 * weight))
                score = sum(class_deficits) / len(class_deficits) + 0.35 * img_deficit
            else:
                score = img_deficit

            if score > best_score:
                best_score = score
                best_split = split_name

        split_records[best_split].extend(g)
        split_class_counts[best_split].update(gc)

    return split_records


def export_cleaned_dataset(
    split_records: Dict[str, List[SampleRecord]],
    canon_names: List[str],
    out_dir: Path,
) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)

    for split_name, recs in split_records.items():
        img_out = out_dir / split_name / "images"
        lbl_out = out_dir / split_name / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for idx, rec in enumerate(recs):
            stem = f"{split_name}_{idx:05d}"
            dst_img = img_out / f"{stem}{rec.image_path.suffix.lower()}"
            dst_lbl = lbl_out / f"{stem}.txt"
            shutil.copy2(rec.image_path, dst_img)

            lines = [
                f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"
                for cid, xc, yc, bw, bh in rec.boxes
            ]
            dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    names_str = ", ".join(f"'{n}'" for n in canon_names)
    yaml_content = (
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n\n"
        f"nc: {len(canon_names)}\n"
        f"names: [{names_str}]\n"
    )
    (out_dir / "data.yaml").write_text(yaml_content, encoding="utf-8")


def zip_directory(src_dir: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(src_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(src_dir))


def build_report(
    raw_names: List[str],
    canon_names: List[str],
    load_stats: Dict[str, int],
    exact_dups_removed: int,
    cross_split_exact_leaks: int,
    near_groups: List[List[SampleRecord]],
    cross_split_near_leaks: int,
    split_records: Dict[str, List[SampleRecord]],
) -> Dict:
    per_split_counts = {}
    class_counts_by_split: Dict[str, Dict[str, int]] = {}
    bbox_size_buckets = Counter()
    total_clean_boxes = 0

    for split_name, recs in split_records.items():
        per_split_counts[split_name] = len(recs)
        c = Counter()
        for r in recs:
            for cid, _, _, bw, bh in r.boxes:
                c[canon_names[cid]] += 1
                total_clean_boxes += 1
                area_ratio = bw * bh
                if area_ratio < 0.0025:
                    bbox_size_buckets["small (<0.25% area)"] += 1
                elif area_ratio < 0.0225:
                    bbox_size_buckets["medium (0.25%-2.25%)"] += 1
                else:
                    bbox_size_buckets["large (>=2.25% area)"] += 1
        class_counts_by_split[split_name] = dict(c)

    total_per_class = Counter()
    for c in class_counts_by_split.values():
        total_per_class.update(c)

    multi_clusters = [g for g in near_groups if len(g) > 1]

    return {
        "raw_class_count": len(raw_names),
        "canonical_class_count": len(canon_names),
        "load_stats": load_stats,
        "exact_duplicates_removed": exact_dups_removed,
        "raw_cross_split_exact_leak_groups": cross_split_exact_leaks,
        "near_duplicate_cluster_count": len(multi_clusters),
        "near_duplicate_images_in_clusters": sum(len(g) for g in multi_clusters),
        "raw_cross_split_near_leak_groups": cross_split_near_leaks,
        "clean_split_image_counts": per_split_counts,
        "clean_total_images": sum(per_split_counts.values()),
        "clean_total_boxes": total_clean_boxes,
        "bbox_size_distribution": dict(bbox_size_buckets),
        "top_10_classes": total_per_class.most_common(10),
        "bottom_10_classes": total_per_class.most_common()[-10:],
        "class_counts_total": dict(total_per_class.most_common()),
        "class_counts_by_split": class_counts_by_split,
    }


def write_markdown_summary(report: Dict, out_md: Path) -> None:
    ls = report["load_stats"]
    splits = report["clean_split_image_counts"]
    lines = [
        "# Data Audit & Cleaning Report",
        "",
        "## 1. Key Findings & Remediation",
        f"- **Class Fragmentation Fixed:** Merged `{report['raw_class_count']}` raw classes into `{report['canonical_class_count']}` canonical QCVN 41:2019 classes.",
        f"- **Annotation Format Unified:** Converted `{ls.get('total_raw_poly', 0)}` polygon annotations and `{ls.get('total_raw_bbox', 0)}` bounding boxes into `{report['clean_total_boxes']}` normalized YOLO bounding boxes.",
        f"- **Exact Duplicates Removed:** `{report['exact_duplicates_removed']}` exact duplicate images removed (`{report['raw_cross_split_exact_leak_groups']}` cross-split exact leak groups in raw split).",
        f"- **Near-Duplicate Leakage Prevented:** Detected `{report['near_duplicate_cluster_count']}` near-duplicate clusters (`{report['near_duplicate_images_in_clusters']}` images, `{report['raw_cross_split_near_leak_groups']}` raw cross-split leak clusters) and assigned each cluster atomically to a single split.",
        "",
        "## 2. Clean Dataset Split (Group-Stratified)",
        f"- **Train:** {splits['train']} images",
        f"- **Valid:** {splits['valid']} images",
        f"- **Test:** {splits['test']} images",
        f"- **Total:** {report['clean_total_images']} images, {report['clean_total_boxes']} bounding boxes",
        "",
        "## 3. Bounding Box Scale Distribution",
    ]
    for bucket, count in report["bbox_size_distribution"].items():
        pct = 100.0 * count / max(1, report["clean_total_boxes"])
        lines.append(f"- **{bucket}:** {count} ({pct:.1f}%)")

    lines.extend(["", "## 4. Rarest 10 Classes (Long-Tail Monitoring)"])
    for cname, cnt in report["bottom_10_classes"]:
        tr = report["class_counts_by_split"]["train"].get(cname, 0)
        va = report["class_counts_by_split"]["valid"].get(cname, 0)
        te = report["class_counts_by_split"]["test"].get(cname, 0)
        lines.append(f"- `{cname}`: total={cnt} (train={tr}, valid={va}, test={te})")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit and clean VN traffic signs YOLO dataset.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw/VN traffic signs.v4i.yolov11"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed/vn_traffic_signs_clean"),
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("reports"),
    )
    parser.add_argument("--max-hamming", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--zip", action="store_true", help="Also create a zip archive for Colab upload.")
    args = parser.parse_args()

    raw_names = parse_raw_names(args.raw_dir / "data.yaml")
    canon_names = sorted({canonicalize_class_name(n) for n in raw_names})
    canon_to_id = {name: idx for idx, name in enumerate(canon_names)}

    records, load_stats = load_records(args.raw_dir, raw_names, canon_to_id)
    dedup_records, exact_dups_removed, cross_split_exact_leaks = deduplicate_exact(records)
    near_groups, cross_split_near_leaks = cluster_near_duplicates(dedup_records, max_hamming=args.max_hamming)
    split_records = group_stratified_split(near_groups, num_classes=len(canon_names), seed=args.seed)

    export_cleaned_dataset(split_records, canon_names, args.out_dir)

    report = build_report(
        raw_names=raw_names,
        canon_names=canon_names,
        load_stats=load_stats,
        exact_dups_removed=exact_dups_removed,
        cross_split_exact_leaks=cross_split_exact_leaks,
        near_groups=near_groups,
        cross_split_near_leaks=cross_split_near_leaks,
        split_records=split_records,
    )

    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "data_audit_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_markdown_summary(report, args.report_dir / "data_audit_summary.md")

    if args.zip:
        zip_path = args.out_dir.parent / f"{args.out_dir.name}.zip"
        zip_directory(args.out_dir, zip_path)
        print(f"Created zip archive: {zip_path}")

    print(json.dumps({
        "raw_classes": report["raw_class_count"],
        "clean_classes": report["canonical_class_count"],
        "exact_dups_removed": report["exact_duplicates_removed"],
        "raw_cross_split_exact_leaks": report["raw_cross_split_exact_leak_groups"],
        "near_dup_clusters": report["near_duplicate_cluster_count"],
        "raw_cross_split_near_leaks": report["raw_cross_split_near_leak_groups"],
        "clean_splits": report["clean_split_image_counts"],
        "clean_total_boxes": report["clean_total_boxes"],
    }, indent=2))


if __name__ == "__main__":
    main()
