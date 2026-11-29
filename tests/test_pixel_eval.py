import math
from pathlib import Path

import numpy as np

from training.scripts.pixel_eval import ImageStats, bootstrap, image_stats, label_masks, metrics


def _stats(name: str, inter: int, union: int, real_road: bool = False) -> ImageStats:
    return ImageStats(name, real_road, 10, 10, inter, union, inter, inter + (union - inter))


def test_label_masks_reads_polygons_and_skips_boxes(tmp_path: Path) -> None:
    label = tmp_path / "a.txt"
    label.write_text(
        "0 0 0.5 1 0.5 1 1 0 1\n"  # road: bottom half
        "1 0 0 0.5 0 0.5 0.5 0 0.5\n"  # pothole: top-left quarter
        "1 0.5 0.5 0.2 0.2\n"  # box-only line: ignored
    )
    road, hole = label_masks(label, 20, 20, 0, 1)
    assert road[15, 10] and not road[2, 10]
    assert hole[2, 2] and not hole[15, 15]
    assert 90 <= hole.sum() <= 130
    empty_road, empty_hole = label_masks(tmp_path / "missing.txt", 5, 5, 0, 1)
    assert not empty_road.any() and not empty_hole.any()


def test_image_stats_and_fill_road() -> None:
    gt_road = np.zeros((4, 4), bool)
    gt_road[2:] = True
    gt_hole = np.zeros((4, 4), bool)
    gt_hole[3, 0] = True
    pred_road = gt_road.copy()
    pred_road[3, 0] = False  # hole in the predicted road where the pothole is
    s = image_stats("x", True, pred_road, gt_hole, gt_road, gt_hole)
    assert (s.p_inter, s.p_union) == (1, 1)
    assert (s.r_inter, s.r_union) == (7, 8)
    assert (s.r_inter_fill, s.r_union_fill) == (8, 8)  # filling closes the hole


def test_metrics_pooled_vs_mean_and_nan_when_undefined() -> None:
    stats = [_stats("a", 1, 2), _stats("b", 9, 10), _stats("c", 0, 0)]
    m = metrics(stats)
    assert m["pothole_iou_pooled"] == 10 / 12
    assert m["pothole_iou_mean_per_image"] == (0.5 + 0.9) / 2  # c has no pothole: skipped
    assert math.isnan(m["road_iou_mean"])


def test_bootstrap_is_seeded_and_brackets_the_estimate() -> None:
    stats = [_stats(str(i), i % 5 + 1, 6) for i in range(40)]
    a, b = bootstrap(stats, 200, 0), bootstrap(stats, 200, 0)
    assert a == b
    lo, hi = a["pothole_iou_pooled"]
    assert lo <= metrics(stats)["pothole_iou_pooled"] <= hi
