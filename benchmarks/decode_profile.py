"""Where Segmenter's post-processing spends its time on this machine (diagnostic).

Usage:
    python -m benchmarks.decode_profile --source data/demo/veo_dashcam.mp4 --name pc-windows

Why: on a 4-core Windows PC, post-processing (NMS + mask decoding) ran 10-45x slower than
on a Mac M1 while inference was about as fast. This script times every step separately,
at each input size, in three modes:
- isolated:    all inference first, then all post-processing (no ONNX Runtime work nearby),
- interleaved: inference right before each post-processing, with ONNX Runtime's default
               spin-waiting threads (Segmenter up to v1.0.0),
- no-spin:     interleaved, with spin-waiting turned off (Segmenter since v1.0.1).
If isolated or no-spin is much faster than interleaved, ONNX Runtime's spinning threads
are starving the post-processing of CPU. If all three are slow, one step is slow on its
own, and the step columns say which. It also records the numpy, OpenCV and ONNX Runtime
builds. Steps mirror `decode_masks` exactly; a test checks the masks are identical.
Writes docs/runs/decode_profile_<name>.json.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import io
import json
import math
import os
import platform
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import yaml

from benchmarks.fps import cpu_name, load_frames
from road_pothole_seg.segmenter import (
    Segmenter,
    _resize_stack,
    _span,
    interp_weights,
    letterbox,
    select_detections,
    to_tensor,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STEPS = ("select", "alloc", "proto_matmul", "logit_resize", "threshold", "weights",
         "mask_matmul", "combine", "total")  # fmt: skip
MODES = ("isolated", "interleaved", "no-spin")


def profiled_postprocess(
    output0: np.ndarray,
    protos: np.ndarray,
    params: tuple[float, int, int, int, int],
    size: int,
    frame_hw: tuple[int, int],
    n_classes: int,
    seg_cfg: dict[str, Any],
) -> tuple[np.ndarray, dict[str, float]]:
    """Segmenter's post-processing with a timer per step; returns (N x H x W masks, ms per step).

    Same code as `select_detections` + `decode_masks` + the road merge in `Segmenter.__call__`.
    """
    ms = dict.fromkeys(STEPS, 0.0)
    clock = time.perf_counter
    start = last = clock()

    def lap(step: str) -> None:
        nonlocal last
        now = clock()
        ms[step] += (now - last) * 1e3
        last = now

    boxes, _, _, coefs = select_detections(output0, n_classes, seg_cfg["conf"], seg_cfg["iou"])
    lap("select")
    h, w = frame_hw
    masks = np.zeros((len(coefs), h, w), dtype=bool)
    lap("alloc")
    if len(coefs):
        _, new_w, new_h, left, top = params
        c, mh, mw = protos.shape
        logits = (coefs @ protos.reshape(c, -1)).reshape(-1, mh, mw).transpose(1, 2, 0)
        logits = np.ascontiguousarray(logits)
        lap("proto_matmul")
        logits = _resize_stack(logits, size, size)
        lap("logit_resize")
        t = min(max(seg_cfg["mask_threshold"], 1e-6), 1 - 1e-6)
        binary = logits > math.log(t / (1 - t))
        lap("threshold")
        sx, sy = new_w / w, new_h / h
        for n, (x1, y1, x2, y2) in enumerate(boxes):
            c0, c1 = _span(x1 - left, x2 - left, new_w)
            r0, r1 = _span(y1 - top, y2 - top, new_h)
            if c0 >= c1 or r0 >= r1:
                continue
            patch = binary[top + r0 : top + r1, left + c0 : left + c1, n]
            if (new_w, new_h) == (w, h):
                masks[n, r0:r1, c0:c1] = patch
                lap("mask_matmul")
                continue
            u0, u1 = max(math.floor((c0 - 1) / sx) - 1, 0), min(math.ceil((c1 + 1) / sx) + 1, w)
            v0, v1 = max(math.floor((r0 - 1) / sy) - 1, 0), min(math.ceil((r1 + 1) / sy) + 1, h)
            lap("mask_matmul")
            wx = interp_weights(u0, u1, sx, new_w, c0, c1)
            wy = interp_weights(v0, v1, sy, new_h, r0, r1)
            lap("weights")
            masks[n, v0:v1, u0:u1] = (wy @ patch.astype(np.float32) @ wx.T) > 0.5
            lap("mask_matmul")
    nonempty = masks.any(axis=(1, 2))
    road = np.zeros((h, w), dtype=bool)
    for mask in masks[nonempty]:  # fill_road: road and potholes all go into the road mask
        road |= mask
    lap("combine")
    ms["total"] = (clock() - start) * 1e3
    return masks, ms


def cpu_session(model_path: str, spin: bool) -> ort.InferenceSession:
    """CPU session whose intra-op threads spin-wait between runs (ORT's default) or sleep."""
    so = ort.SessionOptions()
    so.add_session_config_entry("session.intra_op.allow_spinning", "1" if spin else "0")
    return ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])


def profile_mode(seg: Segmenter, frames: list[np.ndarray], seg_cfg: dict[str, Any], mode: str,
                 warmup: int) -> dict[str, Any]:  # fmt: skip
    """Median and p90 ms per step (plus inference) over `frames` in one mode."""
    size = seg.input_size
    times: dict[str, list[float]] = {s: [] for s in ("inference", *STEPS)}

    def infer(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, Any, float]:
        image, params = letterbox(frame, size)
        tensor = to_tensor(image)
        t0 = time.perf_counter()
        out0, protos = seg.session.run(None, {seg.input_name: tensor})[:2]
        return out0[0], protos[0], params, (time.perf_counter() - t0) * 1e3

    def post(i: int, frame: np.ndarray, out0: np.ndarray, protos: np.ndarray, params: Any) -> None:
        _, ms = profiled_postprocess(out0, protos, params, size, frame.shape[:2],
                                     len(seg.names), seg_cfg)  # fmt: skip
        if i >= warmup:
            for k, v in ms.items():
                times[k].append(v)

    if mode == "isolated":
        outputs = [infer(f) for f in frames]
        for i, (frame, (out0, protos, params, inf_ms)) in enumerate(zip(frames, outputs,
                                                                        strict=True)):  # fmt: skip
            if i >= warmup:
                times["inference"].append(inf_ms)
            post(i, frame, out0, protos, params)
    else:
        for i, frame in enumerate(frames):
            out0, protos, params, inf_ms = infer(frame)
            if i >= warmup:
                times["inference"].append(inf_ms)
            post(i, frame, out0, protos, params)
    return {
        k: {"median_ms": round(float(np.median(v)), 2),
            "p90_ms": round(float(np.percentile(v, 90)), 2)}
        for k, v in times.items()
    }  # fmt: skip


def environment() -> dict[str, Any]:
    """Machine and library builds that could explain a slow step."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.suppress(Exception):
        np.show_config()
    keys = ("Parallel framework", "CPU/HW features", "Baseline", "Dispatched", "Lapack", "BLAS")
    cv_info = [ln.strip() for ln in cv2.getBuildInformation().splitlines()
               if any(k in ln for k in keys)]  # fmt: skip
    return {
        "cpu": cpu_name(),
        "logical_cpus": os.cpu_count(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numpy_config": buf.getvalue().strip().splitlines(),
        "opencv": cv2.__version__,
        "opencv_threads": cv2.getNumThreads(),
        "opencv_optimized": cv2.useOptimized(),
        "opencv_build": cv_info,
        "onnxruntime": ort.__version__,
        "thread_env": {k: os.environ.get(k) for k in
                       ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
    }  # fmt: skip


def format_table(size: int, results: dict[str, dict[str, Any]]) -> str:
    """One text table per input size: modes as rows, median ms per step as columns."""
    cols = ("inference", *STEPS)
    lines = [f"input {size} (median ms)", "mode         " + " ".join(f"{c[:12]:>12}" for c in cols)]
    for mode, r in results.items():
        lines.append(f"{mode:<12} " + " ".join(f"{r[c]['median_ms']:>12.2f}" for c in cols))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", required=True, help="video file")
    parser.add_argument("--name", required=True, help="machine label, e.g. pc-windows")
    parser.add_argument("--sizes", type=int, nargs="+", default=[640, 480, 320])
    parser.add_argument("--models", type=Path, default=REPO_ROOT / "models")
    parser.add_argument("--frames", type=int, default=120, help="at most this many frames")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--frame-width", type=int, default=640)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "pipeline.yaml")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "runs")
    args = parser.parse_args(argv)

    seg_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))["segmenter"]
    frames = load_frames(args.source, args.frames, args.frame_width)
    report: dict[str, Any] = {
        "date": dt.date.today().isoformat(),
        "name": args.name,
        "environment": environment(),
        "source": Path(args.source).name,
        "frame_size": list(frames[0].shape[1::-1]),
        "frames": len(frames),
        "warmup": args.warmup,
        "sizes": {},
    }
    for size in args.sizes:
        model = str(args.models / f"baseline-{size}.onnx")
        seg = Segmenter(model, **{k: seg_cfg[k] for k in ("conf", "iou", "mask_threshold")})
        results = {}
        for mode in MODES:
            seg.session = cpu_session(model, spin=mode != "no-spin")
            results[mode] = profile_mode(seg, frames, seg_cfg, mode, args.warmup)
        report["sizes"][str(size)] = results
        print(format_table(size, results), "\n")

    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"decode_profile_{args.name}.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
