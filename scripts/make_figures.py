"""Figures and numbers for the progress report and the README, from saved results only.

Usage:
    python scripts/make_figures.py

Reads the result files under docs/runs/ (and configs/pipeline.yaml for settings) and
writes:
- docs/figures/*.svg: the charts (colourblind-safe: greys plus one accent colour);
- docs/report/numbers.json: every number the report prints, with the file and key it
  came from;
- docs/report/numbers.js: the same values for report.html (`window.NUMBERS`).
No number is typed in by hand: report.html shows only values from numbers.js.
"""

from __future__ import annotations

import csv
import json
from html import escape
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "docs" / "runs"
FIG = REPO / "docs" / "figures"
REPORT = REPO / "docs" / "report"

ACCENT = "#0072B2"  # Okabe-Ito blue: the one accent colour
INK = "#1F2328"
GREY = ("#4D4D4D", "#8C8C8C", "#BDBDBD", "#E0E0E0")
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"

NUMBERS: dict[str, dict[str, str]] = {}


# ---------------------------------------------------------------- numbers


def load(rel: str) -> Any:
    path = REPO / rel
    return json.loads(path.read_text()) if path.suffix == ".json" else yaml.safe_load(
        path.read_text())  # fmt: skip


def dig(data: Any, path: str) -> Any:
    """Follow a dotted path; keys that contain dots (e.g. `images_below_0.8`) also work."""
    parts = path.split(".")
    while parts:
        if isinstance(data, list):
            data = data[int(parts.pop(0))]
            continue
        for n in range(len(parts), 0, -1):
            key = ".".join(parts[:n])
            if key in data:
                data, parts = data[key], parts[n:]
                break
        else:
            raise KeyError(path)
    return data


def fmt(value: Any, spec: str) -> str:
    if spec == "pct":
        return f"{100 * value:.1f}%"
    if spec == "pct2":
        return f"{100 * value:.2f}%"
    if spec == "pct0":
        return f"{100 * value:.0f}%"
    if spec == "int":
        return f"{int(round(value)):,}"
    if spec == "str":
        return str(value)
    return format(value, spec)


def put(key: str, value: Any, source: str, spec: str = ".3f") -> Any:
    """Register a number the report prints, with where it came from."""
    if key in NUMBERS:
        raise KeyError(f"duplicate number key {key}")
    NUMBERS[key] = {"value": fmt(value, spec), "source": source}
    return value


def take(key: str, rel: str, path: str, spec: str = ".3f") -> Any:
    """put() a value read from `rel` at the dotted `path`."""
    return put(key, dig(load(rel), path), f"{rel} → {path}", spec)


def derive(key: str, value: Any, how: str, spec: str = ".3f") -> Any:
    return put(key, value, f"computed: {how}", spec)


def read_csv(rel: str) -> list[dict[str, str]]:
    with open(REPO / rel, newline="") as f:
        return [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(f)]


# ---------------------------------------------------------------- SVG helpers


class Svg:
    """Minimal SVG writer: fixed width, text in CSS px."""

    def __init__(self, w: int, h: int, title: str) -> None:
        self.w, self.h, self.parts = w, h, []
        self.title = title

    def rect(self, x: float, y: float, w: float, h: float, fill: str, **kw: str) -> None:
        extra = "".join(f' {k.replace("_", "-")}="{v}"' for k, v in kw.items())
        self.parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" '
                          f'height="{max(h, 0):.1f}" fill="{fill}"{extra}/>')  # fmt: skip

    def line(self, x1: float, y1: float, x2: float, y2: float, stroke: str = GREY[2],
             width: float = 1, dash: str = "") -> None:  # fmt: skip
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                          f'stroke="{stroke}" stroke-width="{width}"{d}/>')  # fmt: skip

    def text(self, x: float, y: float, s: str, size: float = 12, fill: str = INK,
             anchor: str = "start", weight: str = "normal") -> None:  # fmt: skip
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}" stroke="#ffffff" stroke-width="3" '
            f'stroke-linejoin="round" paint-order="stroke">{escape(s)}</text>'
        )

    def path(self, points: list[tuple[float, float]], stroke: str, width: float = 2) -> None:
        d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(points))
        self.parts.append(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{width}" '
                          f'stroke-linejoin="round"/>')  # fmt: skip

    def circle(self, x: float, y: float, r: float, fill: str, stroke: str = "none") -> None:
        self.parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" '
                          f'stroke="{stroke}" stroke-width="1.5"/>')  # fmt: skip

    def save(self, name: str) -> None:
        FIG.mkdir(parents=True, exist_ok=True)
        body = "\n".join(self.parts)
        (FIG / name).write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" '
            f'width="{self.w}" height="{self.h}" font-family="{FONT}" role="img">\n'
            f"<title>{escape(self.title)}</title>\n"
            f'<rect width="{self.w}" height="{self.h}" fill="#ffffff"/>\n{body}\n</svg>\n'
        )


def hbars(name: str, title: str, rows: list[tuple[str, list[tuple[float, str]], str]],
          xmax: float, xlabel: str, legend: list[tuple[str, str]], ticks: list[float],
          tick_fmt: str = "{:g}", label_w: int = 190, w: int = 680) -> None:  # fmt: skip
    """Horizontal (stacked) bars: rows of (label, [(value, colour)...], end label)."""
    bar_h, gap, top = 22, 12, 34 if legend else 12
    h = top + len(rows) * (bar_h + gap) + 40
    s = Svg(w, h, title)
    x0, x1 = label_w, w - 70
    sx = lambda v: x0 + (x1 - x0) * v / xmax  # noqa: E731
    lx = x0
    for lab, col in legend:
        s.rect(lx, 8, 12, 12, col)
        s.text(lx + 17, 18, lab, 11)
        lx += 30 + 6.2 * len(lab)
    for t in ticks:
        s.line(sx(t), top - 4, sx(t), h - 34, GREY[3])
        s.text(sx(t), h - 20, tick_fmt.format(t), 11, GREY[0], "middle")
    s.text((x0 + x1) / 2, h - 4, xlabel, 11, GREY[0], "middle")
    for i, (lab, segs, end) in enumerate(rows):
        y = top + i * (bar_h + gap)
        s.text(x0 - 8, y + bar_h / 2 + 4, lab, 12, INK, "end")
        acc = 0.0
        for v, col in segs:
            s.rect(sx(acc), y, sx(acc + v) - sx(acc), bar_h, col)
            acc += v
        s.text(sx(acc) + 6, y + bar_h / 2 + 4, end, 11, GREY[0])
    s.save(name)


# ---------------------------------------------------------------- sections


def data_numbers() -> None:
    cur, mer = "docs/runs/dataset/curated_report.json", "docs/runs/dataset/merged_report.json"
    m = load(mer)
    short = {"potholes-and-roads-instance-segmentation-nga49-v1": ("pr", "Potholes and Roads"),
             "road-segmentation-onvjk-v2": ("rs", "road segmentation"),
             "pothole-segmentation-7fnkw-v2": ("gn", "GNSoft2 Pothole Seg.")}  # fmt: skip
    rows, tot_orig = [], 0
    for src, (k, label) in short.items():
        orig = take(f"src_{k}_orig", cur, f"sources.{src}.originals", "int")
        kept_rules = take(f"src_{k}_curated", cur, f"sources.{src}.kept", "int")
        dup = take(f"src_{k}_dup", cur, f"dedup.removed_per_source.{src}", "int")
        derive(f"src_{k}_kept", kept_rules - dup, f"{k}: curated − duplicates", "int")
        derive(f"src_{k}_rules", orig - kept_rules, f"{k}: originals − curated", "int")
        tot_orig += orig
        rows.append((label, [(kept_rules - dup, ACCENT), (dup, GREY[1]),
                             (orig - kept_rules, GREY[3])], f"{orig:,}"))  # fmt: skip
    derive("src_total_orig", tot_orig, "sum of originals per source", "int")
    derive("src_total_rules", tot_orig - load(cur)["total_kept"],
           f"sum of originals − {cur} → total_kept", "int")  # fmt: skip
    take("box_only_dropped", cur, "sources.potholes-and-roads-instance-segmentation-nga49-v1"
         ".dropped_box_only_image", "int")  # fmt: skip
    take("dji_excluded", cur, "sources.road-segmentation-onvjk-v2.excluded", "int")
    for lab in ("vehicle", "sewer", "manhole"):
        take(f"deleted_{lab}", cur,
             f"sources.pothole-segmentation-7fnkw-v2.labels_deleted.{lab}", "int")  # fmt: skip
    take("curated_total", cur, "total_kept", "int")
    take("dup_removed", cur, "dedup.removed_total", "int")
    take("dedup_kept", cur, "dedup.kept_total", "int")
    take("dedup_remove_max", cur, "dedup.remove_max", "int")
    take("dedup_link_max", cur, "dedup.link_max", "int")
    take("groups", cur, "dedup.groups_after_linking", "int")
    take("largest_group", cur, "dedup.largest_groups.0.images", "int")
    take("road_frac", cur, "imbalance.road_area_frac_mean_real_road_images", "pct0")
    take("pothole_frac", cur, "imbalance.pothole_area_frac_mean", "pct")
    take("no_pothole_images", cur, "imbalance.images_without_pothole", "int")
    n = {sp: take(f"n_{sp}", mer, f"pseudo_road.images.{sp}", "int")
         for sp in ("train", "val", "test")}  # fmt: skip
    derive("n_total", sum(n.values()), "train + val + test images", "int")
    take("seed_split", mer, "seed", "int")
    for sp in ("train", "val", "test"):
        take(f"share_{sp}", mer, f"ratios.{sp}", "pct0")
        take(f"real_road_{sp}", mer, f"{sp}.real_road_images", "int")
    take("pseudo_n", mer, "pseudo_road.pseudo_labelled", "int")
    derive("pseudo_rejected", len(m["pseudo_road"]["rejected"]),
           f"len({mer} → pseudo_road.rejected)", "int")  # fmt: skip
    take("offroad_dropped", mer, "pseudo_road.offroad_pothole_labels_dropped", "int")
    px = take("val_pothole_px", "docs/runs/baseline/pixel_val.json", "pothole_pixel_share", "pct")
    derive("trivial_acc", 1 - px, "1 − val pothole pixel share (accuracy of predicting none)",
           "pct0")  # fmt: skip
    hbars("data_funnel.svg", "Images per source: kept, duplicates removed, dropped by merge rules",
          rows, 2000, "images",
          [("kept", ACCENT), ("near-duplicates removed", GREY[1]),
           ("dropped by merge rules", GREY[3])], [0, 500, 1000, 1500, 2000], "{:,.0f}")  # fmt: skip


def training_numbers() -> None:
    base = "docs/runs/baseline/args.yaml"
    for k, spec in (("epochs", "int"), ("imgsz", "int"), ("batch", "int"), ("seed", "int"),
                    ("patience", "int"), ("close_mosaic", "int"), ("lr0", "g"), ("lrf", "g"),
                    ("momentum", "g"), ("weight_decay", "g"), ("warmup_epochs", "g"),
                    ("scale", "g"), ("translate", "g"), ("mosaic", "g"), ("fliplr", "g"),
                    ("flipud", "g"), ("optimizer", "str"), ("model", "str")):  # fmt: skip
        take(f"arg_{k}", base, k, spec)
    take("tune1_epochs", "docs/runs/tune1/args.yaml", "epochs", "int")
    take("tune2_scale", "docs/runs/tune2/args.yaml", "scale", "g")
    take("small_model", "docs/runs/small/summary.json", "config.model", "str")
    take("teacher_epochs", "docs/runs/teacher/args.yaml", "epochs", "int")
    take("sanity_epochs", "docs/runs/sanity/args.yaml", "epochs", "int")
    curves = {}
    for run in ("baseline", "small", "tune1", "tune2"):
        rel = f"docs/runs/{run}/summary.json"
        for cls in ("pothole", "road"):
            for met in ("map50", "map50_95"):
                take(f"val_{run}_{cls}_{met}", rel, f"metrics.{cls}.{met}")
        take(f"commit_{run}", rel, "commit", "str")
        rows = read_csv(f"docs/runs/{run}/results.csv")
        ys = [float(r["metrics/mAP50-95(M)"]) for r in rows]
        curves[run] = ys
        best = max(range(len(ys)), key=ys.__getitem__)
        derive(f"best_epoch_{run}", best + 1, f"docs/runs/{run}/results.csv: epoch of max "
               "metrics/mAP50-95(M)", "int")  # fmt: skip
        derive(f"hours_{run}", float(rows[-1]["time"]) / 3600,
               f"docs/runs/{run}/results.csv: last `time` / 3600", ".1f")  # fmt: skip
    take("val_teacher_road_map50_95", "docs/runs/teacher/summary.json", "metrics.road.map50_95")
    take("val_sanity_pothole_map50_95", "docs/runs/sanity/summary.json",
         "metrics.pothole.map50_95")  # fmt: skip
    b = load("docs/runs/baseline/summary.json")["metrics"]["pothole"]["map50_95"]
    for run in ("small", "tune1", "tune2"):
        v = load(f"docs/runs/{run}/summary.json")["metrics"]["pothole"]["map50_95"]
        derive(f"delta_{run}", v - b, f"{run} − baseline, val pothole mAP50-95", "+.3f")

    # training curves
    w, h, lft, r, t, bm = 680, 250, 56, 160, 14, 40
    s = Svg(w, h, "Val mask mAP50-95 (both classes) per epoch")
    ymin, ymax, xmax = 0.3, 0.65, 150
    sx = lambda e: lft + (w - lft - r) * e / xmax  # noqa: E731
    sy = lambda v: t + (h - t - bm) * (ymax - v) / (ymax - ymin)  # noqa: E731
    for v in (0.3, 0.4, 0.5, 0.6):
        s.line(lft, sy(v), w - r, sy(v), GREY[3])
        s.text(lft - 6, sy(v) + 4, f"{v:.1f}", 11, GREY[0], "end")
    for e in (0, 50, 100, 150):
        s.text(sx(e), h - bm + 16, str(e), 11, GREY[0], "middle")
    s.text((lft + w - r) / 2, h - 6, "epoch", 11, GREY[0], "middle")
    styles = {"small": GREY[2], "tune1": GREY[1], "tune2": GREY[2], "baseline": ACCENT}
    for run in ("small", "tune2", "tune1", "baseline"):
        ys = curves[run]
        s.path([(sx(i + 1), sy(y)) for i, y in enumerate(ys)], styles[run],
               2.2 if run == "baseline" else 1.3)  # fmt: skip
    ends = sorted(((curves[k][-1], k) for k in curves), reverse=True)
    last_y = -99.0
    names = {"baseline": "baseline (nano, 100 ep)", "small": "small model",
             "tune1": "tune1 (150 ep)", "tune2": "tune2 (scale 0.7)"}  # fmt: skip
    for v, k in ends:
        y = max(sy(v) + 4, last_y + 13)
        last_y = y
        s.text(sx(xmax) + 10, y, f"{names[k]} {v:.3f}", 11,
               ACCENT if k == "baseline" else GREY[0])  # fmt: skip
    s.text(sx(xmax) + 10, t + 2, "last epoch:", 10, GREY[0])
    s.save("training_curves.svg")

    # run comparison (val pothole mAP50-95), with a ±0.01 band around the baseline
    runs = [("baseline", "baseline (nano)"), ("small", "small model"),
            ("tune1", "150 epochs"), ("tune2", "zoom-out 0.7")]  # fmt: skip
    w, h, lft = 680, 190, 150
    s = Svg(w, h, "Val pothole mask mAP50-95 per run")
    lo, hi = 0.38, 0.43
    sx = lambda v: lft + (w - lft - 60) * (v - lo) / (hi - lo)  # noqa: E731
    s.rect(sx(b - 0.01), 10, sx(b + 0.01) - sx(b - 0.01), 4 * 30 + 6, "#DCEAF5")
    s.text(sx(b + 0.01) + 4, 22, "baseline ± 0.01", 10, ACCENT)
    for v in (0.38, 0.39, 0.40, 0.41, 0.42, 0.43):
        s.line(sx(v), 10, sx(v), 136, GREY[3])
        s.text(sx(v), 152, f"{v:.2f}", 11, GREY[0], "middle")
    s.text((lft + w - 60) / 2, 176, "val pothole mask mAP50-95", 11, GREY[0], "middle")
    for i, (run, lab) in enumerate(runs):
        y = 26 + i * 30
        v = load(f"docs/runs/{run}/summary.json")["metrics"]["pothole"]["map50_95"]
        s.text(lft - 10, y + 4, lab, 12, INK, "end")
        s.circle(sx(v), y, 6, ACCENT if run == "baseline" else GREY[0])
        s.text(sx(v) + 10, y + 4, f"{v:.3f}", 11, GREY[0])
    s.save("run_comparison.svg")


def test_numbers() -> None:
    rel = "docs/runs/baseline/eval_test.json"
    for size in ("640", "480", "320"):
        for cls in ("pothole", "road"):
            for met in ("map50", "map50_95"):
                take(f"test_{size}_{cls}_{met}", rel, f"sizes.{size}.{cls}.{met}")
        take(f"valsz_{size}_pothole_map50", "docs/runs/baseline/eval_val.json",
             f"sizes.{size}.pothole.map50")  # fmt: skip
    take("test_commit", rel, "commit", "str")
    take("test_date", rel, "date", "str")
    naive = take("naive_own_map50", "docs/runs/naive/eval_test.json", "sizes.640.pothole.map50")
    clean = take("naive_clean_map50", "docs/runs/naive/eval_test_clean.json",
                 "sizes.640.pothole.map50")  # fmt: skip
    take("naive_own_map50_95", "docs/runs/naive/eval_test.json", "sizes.640.pothole.map50_95")
    take("naive_clean_map50_95", "docs/runs/naive/eval_test_clean.json",
         "sizes.640.pothole.map50_95")  # fmt: skip
    base = load(rel)["sizes"]["640"]["pothole"]["map50"]
    derive("leak_gap", naive - clean, "naive on own test − naive on clean test, mAP50")
    derive("leak_gap_pct", (naive - clean) / clean, "leak_gap / naive on clean test", "pct0")
    derive("naive_vs_base", clean - base, "naive − baseline, both on clean test", "+.3f")
    hbars("leakage.svg", "Pothole mask mAP50 on test: the same naive model scores higher on its "
          "own leaky split", [
              ("naive merge, own test", [(naive, GREY[1])], f"{naive:.3f}  (leaky)"),
              ("naive merge, clean test", [(clean, GREY[1])], f"{clean:.3f}"),
              ("de-duplicated (baseline), clean test", [(base, ACCENT)], f"{base:.3f}"),
          ], 1.0, "pothole mask mAP50, test split, 640 px", [], [0, 0.2, 0.4, 0.6, 0.8, 1.0],
          "{:.1f}", label_w=250)  # fmt: skip


def package_numbers() -> None:
    rel = "docs/runs/baseline/onnx_eval_val.json"
    for size in ("640", "480", "320"):
        take(f"onnx_{size}_pothole_map50", rel, f"{size}.pothole.map50")
        take(f"onnx_{size}_pothole_map50_95", rel, f"{size}.pothole.map50_95")
        take(f"onnx_{size}_road_map50_95", rel, f"{size}.road.map50_95")
    chk = "docs/runs/baseline/onnx_check.json"
    take("chk_frames", chk, "same_model.frames", "int")
    take("chk_images", chk, "images", "int")
    take("chk_matched", chk, "same_model.matched", "int")
    take("chk_mean_iou", chk, "same_model.mean_pothole_iou")
    take("chk_min_iou", chk, "same_model.min_pothole_iou", ".4f")
    take("chk_score_diff", chk, "same_model.max_score_diff")
    take("chk_road_iou", chk, "same_model.mean_road_iou")
    take("chk_pt_mean_iou", chk, "pytorch.mean_pothole_iou")
    take("chk_pt_unmatched_ours", chk, "pytorch.unmatched_ours", "int")
    take("chk_pt_unmatched_ref", chk, "pytorch.unmatched_ref", "int")
    rows = []
    for mode in ("dashcam", "drone"):
        tr = f"docs/runs/baseline/track_sim_{mode}.json"
        det = take(f"trk_{mode}_det", tr, "detector_coverage")
        cov = take(f"trk_{mode}_cov", tr, "chosen.coverage")
        take(f"trk_{mode}_switches", tr, "chosen.switches", "int")
        take(f"trk_{mode}_false", tr, "chosen.false_tracks", "int")
        take(f"trk_{mode}_gt", tr, "chosen.gt_tracks", "int")
        take(f"trk_{mode}_clips", tr, "clips", "int")
        take(f"trk_{mode}_frames", tr, "frames_per_clip", "int")
        take(f"trk_{mode}_rate", tr, "frame_rate", "g")
        rows += [(f"{mode}: detector alone", [(det, GREY[1])], f"{det:.3f}"),
                 (f"{mode}: tracked", [(cov, ACCENT)], f"{cov:.3f}")]  # fmt: skip
    hbars("tracker.svg", "Share of visible labelled-pothole frames covered", rows, 1.0,
          "coverage of visible labelled-pothole frames (synthetic clips from val)", [],
          [0, 0.2, 0.4, 0.6, 0.8, 1.0], "{:.1f}", label_w=170)  # fmt: skip


def speed_numbers() -> None:
    rel, cml = "docs/runs/benchmark_mac-m1.json", "docs/runs/benchmark_mac-m1-coreml.json"
    take("bench_cpu", rel, "cpu", "str")
    take("bench_cores", rel, "logical_cpus", "int")
    take("bench_ort", rel, "onnxruntime", "str")
    take("bench_frames", rel, "frames", "int")
    take("bench_warmup", rel, "warmup", "int")
    take("bench_w", rel, "frame_size.0", "d")
    take("bench_h", rel, "frame_size.1", "d")
    stages = [("preprocess", GREY[2]), ("inference", ACCENT), ("postprocess", GREY[0]),
              ("analyse", GREY[1]), ("track", GREY[3])]  # fmt: skip
    rows = []
    for size in ("640", "480", "320"):
        fps = take(f"fps_{size}", rel, f"sizes.{size}.fps", ".1f")
        tot = take(f"ms_{size}", rel, f"sizes.{size}.total.median_ms", ".0f")
        take(f"p90_{size}", rel, f"sizes.{size}.total.p90_ms", ".0f")
        take(f"cml_fps_{size}", cml, f"sizes.{size}.fps", ".1f")
        for st, _ in stages:
            take(f"ms_{size}_{st}", rel, f"sizes.{size}.{st}.median_ms", ".1f")
        d = load(rel)["sizes"][size]
        rows.append((f"{size} px", [(d[st]["median_ms"], c) for st, c in stages],
                     f"{tot:.0f} ms · {fps:.1f} FPS"))  # fmt: skip
    d = load(rel)["sizes"]["640"]
    derive("infer_share_640", d["inference"]["median_ms"] / d["total"]["median_ms"],
           f"{rel}: 640 inference / total median", "pct0")  # fmt: skip
    hbars("speed.svg", "Median latency per frame by stage, Mac M1 CPU, 1280x720 video", rows,
          70, "median milliseconds per frame (full pipeline)", list(stages),
          [0, 10, 20, 30, 40, 50, 60, 70], label_w=70)  # fmt: skip


def error_numbers() -> None:
    rel = "docs/runs/baseline/failures_val.json"
    for k, spec in (("labels", "int"), ("predictions", "int"), ("found", "int"),
                    ("missed", "int"), ("false", "int"), ("precision", ".3f"),
                    ("recall", ".3f"), ("f1", ".3f"), ("mean_matched_iou", ".3f")):  # fmt: skip
        take(f"fail_{k}", rel, f"pothole.{k}", spec)
    take("fail_conf", rel, "conf", "g")
    take("fail_iou", rel, "iou", "g")
    take("fail_road_iou", rel, "road.mean_iou")
    take("fail_road_below", rel, "road.images_below_0.8", "int")
    rows = []
    sizes = (("tiny <0.1%", "tiny"), ("small 0.1-1%", "small"), ("medium 1-5%", "medium"),
             ("large >=5%", "large"))  # fmt: skip
    for k, (key, lab) in enumerate(sizes):
        rec = take(f"rec_{lab}", rel, f"pothole.recall_by_size.{key}.recall", ".2f")
        n = take(f"rec_{lab}_n", rel, f"pothole.recall_by_size.{key}.labels", "int")
        rows.append((f"{lab} ({key.split(' ', 1)[1].replace('>=', '≥ ')})",
                     [(rec, ACCENT if k == 0 else GREY[1])], f"{rec:.2f}  (n = {n})"))  # fmt: skip
    hbars("recall_by_size.svg", "Pothole recall by size (share of image), val", rows, 1.0,
          "recall (mask IoU ≥ 0.5, confidence ≥ 0.25), val split", [],
          [0, 0.2, 0.4, 0.6, 0.8, 1.0], "{:.1f}", label_w=150)  # fmt: skip
    cases = [r for r in read_csv("docs/failures_baseline.csv") if r["kind"] == "pothole"]
    derive("cause_total", len(cases), "docs/failures_baseline.csv: rows with kind=pothole", "int")
    for cause in ("distant", "crack", "label_error", "other", "puddle", "patch", "small"):
        derive(f"cause_{cause}", sum(r["cause"] == cause for r in cases),
               f"docs/failures_baseline.csv: kind=pothole, cause={cause}", "int")  # fmt: skip
    road_cases = [r for r in read_csv("docs/failures_baseline.csv") if r["kind"] == "road"]
    derive("road_cases", len(road_cases), "docs/failures_baseline.csv: rows with kind=road",
           "int")  # fmt: skip
    pix = "docs/runs/baseline/pixel_val.json"
    take("pix_images", pix, "images", "int")
    take("pix_real_road", pix, "real_road_images", "int")
    take("pix_with_pothole", pix, "images_with_pothole_label", "int")
    take("pix_resamples", pix, "bootstrap.resamples", "int")
    for k in ("pothole_iou_pooled", "pothole_dice_pooled", "pothole_iou_mean_per_image",
              "road_iou_mean", "road_iou_mean_fill"):  # fmt: skip
        take(f"pix_{k}", pix, f"metrics.{k}")
        take(f"pix_{k}_lo", pix, f"ci95.{k}.0")
        take(f"pix_{k}_hi", pix, f"ci95.{k}.1")
    examples = load(pix)["per_image"]
    by_name = {e["name"]: e for e in examples}
    for name in ("pr_img-411_jpg", "pr_vlcsnap-2020-04-12-02h34m20s408_jpg", "pr_G0267328_jpg",
                 "rs_Norway_007210_jpg", "gn_ys_057_png_jpg", "gn_ys_003_png_jpg",
                 "pr_img-401_jpg"):  # fmt: skip
        e = by_name[name]
        idx = examples.index(e)
        key = name.replace("-", "_").replace(".", "_")
        if e["p_union"]:
            derive(f"ex_{key}_iou", e["p_inter"] / e["p_union"],
                   f"{pix} → per_image.{idx}: p_inter / p_union", ".2f")  # fmt: skip
        if e["real_road"]:
            derive(f"ex_{key}_road", e["r_inter_fill"] / e["r_union_fill"],
                   f"{pix} → per_image.{idx}: r_inter_fill / r_union_fill", ".2f")  # fmt: skip
    ious = sorted(e["p_inter"] / e["p_union"] for e in examples if e["p_union"])
    derive("pix_median_image_iou", ious[len(ious) // 2],
           f"{pix}: median per-image pothole IoU", ".2f")  # fmt: skip


def settings_numbers() -> None:
    rel = "configs/pipeline.yaml"
    for path, spec in (("segmenter.conf", "g"), ("segmenter.iou", "g"),
                       ("segmenter.mask_threshold", "g"), ("postprocess.min_part", "g"),
                       ("tracker.track_thresh", "g"), ("tracker.min_hits", "int"),
                       ("tracker.match_iou", "g"), ("tracker.low_match_iou", "g"),
                       ("tracker.lost_seconds", "g"), ("tracker.match_buffer", "g"),
                       ("severity.frac.0", "pct2"), ("severity.frac.1", "pct2"),
                       ("severity.m2.0", "g"), ("severity.m2.1", "g")):  # fmt: skip
        take("cfg_" + path.replace(".", "_"), rel, path, spec)


def main() -> None:
    data_numbers()
    training_numbers()
    test_numbers()
    package_numbers()
    speed_numbers()
    error_numbers()
    settings_numbers()
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "numbers.json").write_text(json.dumps(NUMBERS, indent=1, ensure_ascii=False) + "\n")
    values = {k: v["value"] for k, v in NUMBERS.items()}
    (REPORT / "numbers.js").write_text(
        "// Generated by scripts/make_figures.py from docs/runs/; do not edit.\n"
        f"window.NUMBERS = {json.dumps(values, indent=1, ensure_ascii=False)};\n"
        f"window.SOURCES = {json.dumps({k: v['source'] for k, v in NUMBERS.items()}, indent=1, ensure_ascii=False)};\n"  # noqa: E501
    )
    print(f"{len(NUMBERS)} numbers, {len(list(FIG.glob('*.svg')))} figures")


if __name__ == "__main__":
    main()
