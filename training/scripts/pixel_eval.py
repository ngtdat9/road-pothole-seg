"""Pixel-level metrics of the released package on val, with bootstrap CIs (report, Week 5).

Usage:
    python -m training.scripts.pixel_eval
    python -m training.scripts.pixel_eval --examples pr_120_jpg pr_138_jpg

Runs the v1.0 package (`Segmenter` -> `analyse_potholes`, settings from
`configs/pipeline.yaml`) on every val image and compares it with the hand labels:
- pothole: union of predicted pothole masks vs union of labelled ones, per image;
  pooled IoU and Dice (sums over all images) and the mean over images that have a
  labelled or predicted pothole;
- road: only on val_real_road.txt (hand-drawn road), with and without potholes
  filled into the road mask (`fill_road`).
95% CIs come from a seeded bootstrap over images. Val only: test was opened once for
the final mAP and is not used here. Writes docs/runs/baseline/pixel_val.json; with
`--examples`, also image | labels | prediction panels in docs/figures/examples/.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from road_pothole_seg import Segmenter, analyse_potholes

REPO_ROOT = Path(__file__).resolve().parents[2]
ROAD_BGR = (178, 114, 0)  # Okabe-Ito blue #0072B2
POTHOLE_BGR = (0, 159, 230)  # Okabe-Ito orange #E69F00


@dataclass
class ImageStats:
    name: str
    real_road: bool
    h: int
    w: int
    p_inter: int
    p_union: int
    p_pred: int
    p_gt: int
    r_inter: int = 0
    r_union: int = 0
    r_inter_fill: int = 0
    r_union_fill: int = 0


def label_masks(label: Path, h: int, w: int, road_id: int, pothole_id: int
                ) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """(road, pothole) HxW bool masks from a YOLO polygon label file."""
    masks = {road_id: np.zeros((h, w), np.uint8), pothole_id: np.zeros((h, w), np.uint8)}
    if label.exists():
        for line in label.read_text().splitlines():
            v = line.split()
            if len(v) < 7 or int(float(v[0])) not in masks:
                continue
            poly = np.array(v[1:], float).reshape(-1, 2) * [w, h]
            cv2.fillPoly(masks[int(float(v[0]))], [np.round(poly).astype(np.int32)], 1)
    return masks[road_id].astype(bool), masks[pothole_id].astype(bool)


def overlap(pred: np.ndarray, gt: np.ndarray) -> tuple[int, int]:
    """(intersection, union) pixel counts."""
    return int((pred & gt).sum()), int((pred | gt).sum())


def image_stats(name: str, real_road: bool, pred_road: np.ndarray, pred_holes: np.ndarray,
                gt_road: np.ndarray, gt_holes: np.ndarray) -> ImageStats:  # fmt: skip
    pi, pu = overlap(pred_holes, gt_holes)
    s = ImageStats(name, real_road, *gt_holes.shape, pi, pu, int(pred_holes.sum()),
                   int(gt_holes.sum()))  # fmt: skip
    if real_road:
        s.r_inter, s.r_union = overlap(pred_road, gt_road)
        s.r_inter_fill, s.r_union_fill = overlap(pred_road | pred_holes, gt_road)
    return s


def metrics(stats: list[ImageStats]) -> dict[str, float]:
    """Point estimates over a list of images (NaN where undefined)."""
    pi = sum(s.p_inter for s in stats)
    pu = sum(s.p_union for s in stats)
    pp = sum(s.p_pred + s.p_gt for s in stats)
    per = [s.p_inter / s.p_union for s in stats if s.p_union]
    road = [s for s in stats if s.real_road and s.r_union]
    nan = float("nan")
    return {
        "pothole_iou_pooled": pi / pu if pu else nan,
        "pothole_dice_pooled": 2 * pi / pp if pp else nan,
        "pothole_iou_mean_per_image": float(np.mean(per)) if per else nan,
        "road_iou_mean": float(np.mean([s.r_inter / s.r_union for s in road])) if road else nan,
        "road_iou_mean_fill": (
            float(np.mean([s.r_inter_fill / s.r_union_fill for s in road])) if road else nan
        ),
    }


def bootstrap(stats: list[ImageStats], n: int, seed: int) -> dict[str, list[float] | None]:
    """95% percentile CI per metric, resampling images with replacement (None: no data)."""
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {}
    for _ in range(n):
        sample = [stats[i] for i in rng.integers(0, len(stats), len(stats))]
        for k, v in metrics(sample).items():
            draws.setdefault(k, []).append(v)
    out: dict[str, list[float] | None] = {}
    for k, v in draws.items():
        a = np.array(v)[~np.isnan(v)]
        out[k] = [round(float(np.percentile(a, q)), 4) for q in (2.5, 97.5)] if a.size else None
    return out


def size_share(stats: list[ImageStats]) -> dict[str, float]:
    """Class balance on val: labelled share of all pixels."""
    total = sum(s.h * s.w for s in stats)
    return {"pothole_pixel_share": round(sum(s.p_gt for s in stats) / total, 4)}


def overlay(image: np.ndarray, road: np.ndarray, holes: np.ndarray) -> np.ndarray:
    out = image.copy()
    for mask, colour, alpha in ((road, ROAD_BGR, 0.35), (holes, POTHOLE_BGR, 0.6)):
        out[mask] = (out[mask] * (1 - alpha) + np.array(colour) * alpha).astype(np.uint8)
    for mask, colour in ((holes, POTHOLE_BGR),):
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_SIMPLE)  # fmt: skip
        cv2.drawContours(out, cs, -1, colour, max(1, image.shape[1] // 300))
    return out


def panel(image: np.ndarray, gt: tuple[np.ndarray, np.ndarray],
          pred: tuple[np.ndarray, np.ndarray], width: int = 420) -> np.ndarray:  # fmt: skip
    """image | labels | prediction, each `width` px wide."""
    tiles = [image, overlay(image, *gt), overlay(image, *pred)]
    h = round(image.shape[0] * width / image.shape[1])
    tiles = [cv2.resize(t, (width, h), interpolation=cv2.INTER_AREA) for t in tiles]
    gap = np.full((h, 6, 3), 255, np.uint8)
    return np.hstack([tiles[0], gap, tiles[1], gap, tiles[2]])


def run(data_root: Path, model: Path, config: dict, out: Path, examples: list[str],
        example_dir: Path, n_boot: int, seed: int) -> dict:  # fmt: skip
    road_id, pothole_id = (lambda n: (n.index("road"), n.index("pothole")))(
        [
            v
            for _, v in sorted(
                yaml.safe_load((data_root / "data.yaml").read_text())["names"].items()
            )
        ]  # fmt: skip
    )
    seg = Segmenter(str(model), **{**config["segmenter"], "fill_road": False})
    val = (data_root / "val.txt").read_text().split()
    real = {Path(x).stem for x in (data_root / "val_real_road.txt").read_text().split()}
    stats, wanted = [], set(examples)
    for line in val:
        path = data_root / line
        name = path.stem
        image = cv2.imread(str(path))
        h, w = image.shape[:2]
        gt_road, gt_holes = label_masks(data_root / "labels" / f"{name}.txt", h, w,
                                        road_id, pothole_id)  # fmt: skip
        s = seg(image)
        holes = np.zeros((h, w), bool)
        for p in analyse_potholes(s, **config["postprocess"]):
            holes |= p.mask
        road = s.road_mask if s.road_mask is not None else np.zeros((h, w), bool)
        stats.append(image_stats(name, name in real, road, holes, gt_road, gt_holes))
        if name in wanted:
            example_dir.mkdir(parents=True, exist_ok=True)
            pred_road = road | holes if config["segmenter"]["fill_road"] else road
            img = panel(image, (gt_road, gt_holes), (pred_road, holes))
            cv2.imwrite(str(example_dir / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    point = {k: round(v, 4) for k, v in metrics(stats).items()}
    report = {
        "split": "val",
        "model": model.name,
        "images": len(stats),
        "real_road_images": sum(s.real_road for s in stats),
        "images_with_pothole_label": sum(s.p_gt > 0 for s in stats),
        "settings": {**config["segmenter"], **config["postprocess"]},
        "bootstrap": {"resamples": n_boot, "seed": seed, "level": 0.95},
        "metrics": point,
        "ci95": bootstrap(stats, n_boot, seed),
        **size_share(stats),
        "per_image": [asdict(s) for s in stats],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data" / "merged-v1")
    parser.add_argument("--model", type=Path, default=REPO_ROOT / "models" / "baseline-640.onnx")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "pipeline.yaml")
    parser.add_argument(
        "--out", type=Path, default=REPO_ROOT / "docs" / "runs" / "baseline" / "pixel_val.json"
    )
    parser.add_argument("--examples", nargs="*", default=[], help="val image stems to render")
    parser.add_argument(
        "--example-dir", type=Path, default=REPO_ROOT / "docs" / "figures" / "examples"
    )
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)  # fmt: skip
    config = yaml.safe_load(args.config.read_text())
    r = run(args.data, args.model, config, args.out, args.examples, args.example_dir,
            args.resamples, args.seed)  # fmt: skip
    for k, v in r["metrics"].items():
        print(f"{k}: {v} (95% CI {r['ci95'][k][0]}-{r['ci95'][k][1]})")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
