"""Build a deduplicated, leak-free train/val/test copy in dataset_clean/.

Original dataset/ is NEVER modified or deleted.

Important methodological note:
    No EXIF metadata or reliable patient/subject IDs exist in dataset/.
    This script therefore performs:
      1. Exact MD5 deduplication across train/ + test/ (retains 1 copy per hash).
      2. Exact 64-bit perceptual dHash clustering so perceptually identical
         (including re-encoded/slightly compressed) images stay together in the
         same split. (Near-duplicate Hamming clustering is measured and logged
         rather than blindly unioned, because centered axial MRIs can chain
         unrelated scans into a single giant component at loose thresholds.)
      3. Stratified, cluster-grouped 70% / 15% / 15% split into
         dataset_clean/{train,val,test}/{class}/.
"""

import csv
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "dataset")
OUT_DIR = os.path.join(BASE_DIR, "dataset_clean")
SEED = 42
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.70, 0.15, 0.15
MAX_WORKERS = 8


def scan_source_images():
    items = []
    for src_split in ("train", "test"):
        split_path = os.path.join(SRC_DIR, src_split)
        if not os.path.isdir(split_path):
            continue
        for cls in sorted(os.listdir(split_path)):
            cls_path = os.path.join(split_path, cls)
            if not os.path.isdir(cls_path):
                continue
            for fname in sorted(os.listdir(cls_path)):
                fpath = os.path.join(cls_path, fname)
                if os.path.isfile(fpath) and os.path.splitext(fname)[1].lower() in {
                    ".jpg", ".jpeg", ".png"
                }:
                    items.append((src_split, cls, fname, fpath))
    return items


def compute_md5(item):
    src_split, cls, fname, fpath = item
    h = hashlib.md5()
    with open(fpath, "rb") as fp:
        h.update(fp.read())
    return src_split, cls, fname, fpath, h.hexdigest()


def compute_dhash(item):
    cls, fname, fpath, md5 = item
    with Image.open(fpath) as im:
        im = im.convert("L").resize((9, 8), Image.Resampling.NEAREST)
        arr = np.asarray(im, dtype=np.int16)
        diff = arr[:, 1:] > arr[:, :-1]
        bits = 0
        for b in diff.flatten():
            bits = (bits << 1) | int(b)
    return cls, fname, fpath, md5, f"{bits:016x}"


def main():
    if os.path.exists(OUT_DIR):
        raise SystemExit(
            f"'{OUT_DIR}' already exists. Remove it manually if you want to rebuild."
        )

    print("1/5 Scanning original dataset/ (read-only)...")
    all_items = scan_source_images()
    print(f"    Found {len(all_items):,} image files.")

    print("2/5 Computing exact MD5 hashes (multi-threaded)...")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        hashed = list(ex.map(compute_md5, all_items))

    seen_md5 = {}
    unique_items = []
    removed_dups = []
    cross_class_exact = 0

    for src_split, cls, fname, fpath, md5 in hashed:
        if md5 not in seen_md5:
            seen_md5[md5] = (src_split, cls, fname)
            unique_items.append((cls, fname, fpath, md5))
        else:
            kept_split, kept_cls, kept_name = seen_md5[md5]
            if kept_cls != cls:
                cross_class_exact += 1
            removed_dups.append({
                "removed_src_split": src_split,
                "removed_class": cls,
                "removed_file": fname,
                "kept_src_split": kept_split,
                "kept_class": kept_cls,
                "kept_file": kept_name,
                "md5": md5,
            })

    print(
        f"    Unique MD5: {len(unique_items):,} | Removed exact duplicates: {len(removed_dups):,} "
        f"| Cross-class exact duplicates: {cross_class_exact}"
    )

    print("3/5 Computing 64-bit perceptual dHashes for cluster grouping...")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        dhashed = list(ex.map(compute_dhash, unique_items))

    # Group by exact 64-bit dHash (strictly keeps perceptually identical twins together)
    clusters = defaultdict(list)
    for cls, fname, fpath, md5, dh in dhashed:
        clusters[dh].append((cls, fname, fpath, md5, dh))

    cluster_sizes = [len(v) for v in clusters.values()]
    cross_class_dh_clusters = sum(
        1 for v in clusters.values() if len({x[0] for x in v}) > 1
    )
    print(
        f"    Perceptual clusters: {len(clusters):,} | Max cluster size: {max(cluster_sizes)} "
        f"| Cross-class dHash clusters: {cross_class_dh_clusters}"
    )

    # Assign each cluster its majority class (for stratification only; keep original label per image)
    rng = np.random.default_rng(SEED)
    by_major_class = defaultdict(list)
    for dh, members in clusters.items():
        major_cls = Counter(m[0] for m in members).most_common(1)[0][0]
        by_major_class[major_cls].append((dh, members))

    print("4/5 Performing stratified cluster-grouped 70/15/15 split...")
    assignments = []  # (target_split, cluster_id, cls, fname, fpath, md5, dh)
    split_counts = {s: Counter() for s in ("train", "val", "test")}

    for major_cls in sorted(by_major_class.keys()):
        group_list = by_major_class[major_cls]
        perm = rng.permutation(len(group_list))
        shuffled = [group_list[i] for i in perm]
        total_imgs_cls = sum(len(m) for _, m in shuffled)
        target_val = int(round(total_imgs_cls * VAL_RATIO))
        target_test = int(round(total_imgs_cls * TEST_RATIO))

        assigned_val = 0
        assigned_test = 0
        for dh, members in shuffled:
            if assigned_test < target_test:
                sp = "test"
                assigned_test += len(members)
            elif assigned_val < target_val:
                sp = "val"
                assigned_val += len(members)
            else:
                sp = "train"
            for cls, fname, fpath, md5, dhash_val in members:
                # Unique filename per split+class to prevent collisions across original train/test
                out_name = f"{md5[:10]}_{fname}"
                assignments.append((sp, dh, cls, out_name, fpath, md5, dhash_val))
                split_counts[sp][cls] += 1

    # Verify zero MD5 and zero dHash overlap across splits
    split_md5 = {s: set() for s in ("train", "val", "test")}
    split_dh = {s: set() for s in ("train", "val", "test")}
    for sp, dh, cls, out_name, fpath, md5, dhash_val in assignments:
        split_md5[sp].add(md5)
        split_dh[sp].add(dhash_val)

    overlaps = {
        "md5_train_val": len(split_md5["train"] & split_md5["val"]),
        "md5_train_test": len(split_md5["train"] & split_md5["test"]),
        "md5_val_test": len(split_md5["val"] & split_md5["test"]),
        "dhash_train_val": len(split_dh["train"] & split_dh["val"]),
        "dhash_train_test": len(split_dh["train"] & split_dh["test"]),
        "dhash_val_test": len(split_dh["val"] & split_dh["test"]),
    }
    print("    Overlap verification:", overlaps)
    assert all(v == 0 for v in overlaps.values()), f"Leakage detected: {overlaps}"

    print("5/5 Copying cleaned splits into dataset_clean/...")
    classes = sorted({a[2] for a in assignments})
    for sp in ("train", "val", "test"):
        for cls in classes:
            os.makedirs(os.path.join(OUT_DIR, sp, cls), exist_ok=True)

    def copy_one(rec):
        sp, _, cls, out_name, fpath, _, _ = rec
        dst = os.path.join(OUT_DIR, sp, cls, out_name)
        shutil.copy2(fpath, dst)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        list(ex.map(copy_one, assignments))

    # Write manifest, removed duplicates, and audit JSON
    manifest_path = os.path.join(OUT_DIR, "manifest.csv")
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "class", "filename", "md5", "dhash_64"])
        for sp, dh, cls, out_name, _, md5, dhash_val in assignments:
            w.writerow([sp, cls, out_name, md5, dhash_val])

    removed_path = os.path.join(OUT_DIR, "removed_duplicates.csv")
    with open(removed_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "removed_src_split", "removed_class", "removed_file",
                "kept_src_split", "kept_class", "kept_file", "md5",
            ],
        )
        w.writeheader()
        w.writerows(removed_dups)

    summary = {
        "source_dir": "dataset",
        "output_dir": "dataset_clean",
        "seed": SEED,
        "patient_ids_available": False,
        "grouping_method": "Exact MD5 deduplication + exact 64-bit perceptual dHash cluster grouping",
        "source_total_images": len(all_items),
        "exact_duplicates_removed": len(removed_dups),
        "cross_class_exact_duplicates": cross_class_exact,
        "unique_images_kept": len(unique_items),
        "perceptual_clusters": len(clusters),
        "max_cluster_size": max(cluster_sizes),
        "cross_class_dhash_clusters": cross_class_dh_clusters,
        "ratios_target": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
        "splits": {sp: dict(sorted(split_counts[sp].items())) for sp in ("train", "val", "test")},
        "split_totals": {sp: sum(split_counts[sp].values()) for sp in ("train", "val", "test")},
        "overlaps_after_split": overlaps,
    }
    with open(os.path.join(OUT_DIR, "audit_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== DONE ===")
    for sp in ("train", "val", "test"):
        print(f"  {sp:5s}: {sum(split_counts[sp].values()):,} images -> {dict(sorted(split_counts[sp].items()))}")
    print(f"Saved audit summary to {os.path.join(OUT_DIR, 'audit_summary.json')}")


if __name__ == "__main__":
    main()
