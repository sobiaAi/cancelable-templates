"""Extract open-iris templates from a CASIA-Iris-Interval style folder.

Usage (from the project folder):
    .venv-iris/Scripts/python -I src/iris_extract.py data/casia-interval cache/interval [--limit N] [--overlays K]

Folder layout expected: <root>/<subject>/<L|R>/<file>.jpg
Writes one .npz per image to <out>/templates/ (iris codes + mask codes),
plus <out>/failures.csv and <out>/summary.json. Already-done images are skipped,
so the job can be stopped and restarted.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import iris


def list_images(root: Path):
    items = []
    for subj in sorted(p for p in root.iterdir() if p.is_dir()):
        for side_dir in sorted(p for p in subj.iterdir() if p.is_dir()):
            side = side_dir.name.upper()
            if side not in ("L", "R"):
                continue
            for img in sorted(side_dir.glob("*.jpg")):
                items.append((subj.name, side, img))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_root")
    ap.add_argument("out_dir")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (smoke test)")
    ap.add_argument("--overlays", type=int, default=0, help="save segmentation overlays for the first K images")
    ap.add_argument("--shard", type=int, default=0, help="this worker's index (0-based)")
    ap.add_argument("--of", type=int, default=1, help="number of parallel workers")
    args = ap.parse_args()

    root, out = Path(args.data_root), Path(args.out_dir)
    tdir = out / "templates"
    odir = out / "overlays"
    tdir.mkdir(parents=True, exist_ok=True)
    if args.overlays:
        odir.mkdir(parents=True, exist_ok=True)

    items = list_images(root)
    if args.limit:
        items = items[: args.limit]
    all_items = len(items)
    if args.of > 1:
        items = items[args.shard :: args.of]

    pipeline = iris.IRISPipeline()
    fail_path = out / (f"failures_{args.shard}.csv" if args.of > 1 else "failures.csv")
    failures = {}
    if fail_path.exists():
        with open(fail_path, newline="") as f:
            for row in csv.DictReader(f):
                failures[row["file"]] = row["error"]

    done = skipped = 0
    t0 = time.time()
    for k, (subj, side, img_path) in enumerate(items):
        name = img_path.stem
        target = tdir / f"{name}.npz"
        if target.exists() or name in failures:
            skipped += 1
            continue
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            failures[name] = "unreadable image"
            continue
        eye = "left" if side == "L" else "right"
        try:
            output = pipeline(iris.IRImage(img_data=img, image_id=name, eye_side=eye))
        except Exception as e:  # keep going; record it
            failures[name] = f"{type(e).__name__}: {e}"[:300]
            continue
        err = output.get("error")
        tmpl = output.get("iris_template")
        if err is not None or tmpl is None:
            failures[name] = str(err)[:300] if err is not None else "no template"
            continue
        codes = np.stack([np.asarray(c, dtype=bool) for c in tmpl.iris_codes])
        masks = np.stack([np.asarray(m, dtype=bool) for m in tmpl.mask_codes])
        np.savez_compressed(target, codes=codes, masks=masks, subject=subj, side=side)
        done += 1

        if args.overlays and k < args.overlays:
            seg = pipeline.call_trace.get("geometry_estimation") if hasattr(pipeline, "call_trace") else None
            vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            if seg is not None:
                for arr, colour in ((seg.pupil_array, (0, 0, 255)), (seg.iris_array, (0, 255, 0))):
                    pts = np.round(arr).astype(np.int32).reshape(-1, 1, 2)
                    cv2.polylines(vis, [pts], True, colour, 1)
            cv2.imwrite(str(odir / f"{name}.png"), vis)

        if done % 100 == 0:
            rate = done / (time.time() - t0)
            print(f"{done} done, {len(failures)} failed, {rate:.1f} img/s", flush=True)

    with open(fail_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "error"])
        for name, e in sorted(failures.items()):
            w.writerow([name, e])

    # Summary over every worker's results found so far.
    all_failures = set()
    for fp in out.glob("failures*.csv"):
        with open(fp, newline="") as f:
            all_failures |= {row["file"] for row in csv.DictReader(f)}
    n_templates = len(list(tdir.glob("*.npz")))
    summary = {
        "images_listed": all_items,
        "templates": n_templates,
        "failures": len(all_failures),
        "failure_to_extract_rate": len(all_failures) / max(all_items, 1),
        "complete": n_templates + len(all_failures) == all_items,
        "open_iris_version": iris.__version__,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
