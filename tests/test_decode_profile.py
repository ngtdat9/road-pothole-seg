import numpy as np
import pytest

from benchmarks.decode_profile import STEPS, format_table, profiled_postprocess
from road_pothole_seg.segmenter import decode_masks, letterbox_params, select_detections

SIZE, N_CLASSES, N_COEFS, ANCHORS = 160, 2, 32, 200
CFG = {"conf": 0.25, "iou": 0.5, "mask_threshold": 0.5}


def _model_outputs(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Random output0 (4 + classes + coefs, anchors) with boxes inside the input, and protos."""
    rng = np.random.default_rng(seed)
    cx, cy = rng.uniform(20, SIZE - 20, (2, ANCHORS))
    bw, bh = rng.uniform(10, 120, (2, ANCHORS))
    scores = rng.uniform(0, 1, (N_CLASSES, ANCHORS))
    coefs = rng.normal(0, 1, (N_COEFS, ANCHORS))
    output0 = np.vstack([cx, cy, bw, bh, scores, coefs]).astype(np.float32)
    protos = rng.normal(0, 1, (N_COEFS, SIZE // 4, SIZE // 4)).astype(np.float32)
    return output0, protos


@pytest.mark.parametrize("frame_hw", [(90, 160), (120, 200), (300, 170)])
def test_profiled_masks_match_decode_masks(frame_hw: tuple[int, int]) -> None:
    # (90, 160) fills the input width exactly (no final resize); the others need it.
    output0, protos = _model_outputs(seed=sum(frame_hw))
    params = letterbox_params(*frame_hw, SIZE)
    masks, ms = profiled_postprocess(output0, protos, params, SIZE, frame_hw, N_CLASSES, CFG)

    boxes, _, _, coefs = select_detections(output0, N_CLASSES, CFG["conf"], CFG["iou"])
    expected = decode_masks(coefs, protos, boxes, params, SIZE, frame_hw, CFG["mask_threshold"])
    assert len(expected) > 0 and expected.any()
    np.testing.assert_array_equal(masks, expected)
    assert set(ms) == set(STEPS)
    assert ms["total"] >= sum(v for k, v in ms.items() if k != "total") * 0.99


def test_format_table_has_a_row_per_mode() -> None:
    cell = {"median_ms": 1.5, "p90_ms": 2.0}
    row = dict.fromkeys(("inference", *STEPS), cell)
    text = format_table(480, {"isolated": row, "no-spin": row})
    assert text.splitlines()[0] == "input 480 (median ms)"
    assert text.splitlines()[2].startswith("isolated") and "1.50" in text
