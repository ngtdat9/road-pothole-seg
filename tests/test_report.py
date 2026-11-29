"""The progress report shows only numbers that scripts/make_figures.py read from docs/runs/."""

import importlib.util
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REPORT = REPO / "docs" / "report"


def _make_figures():
    path = REPO / "scripts" / "make_figures.py"
    spec = importlib.util.spec_from_file_location("make_figures", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_report_number_has_a_value_and_source() -> None:
    numbers = json.loads((REPORT / "numbers.json").read_text())
    html = re.sub(r"<!--.*?-->", "", (REPORT / "report.html").read_text(), flags=re.S)
    keys = set(re.findall(r'data-n="([^"]+)"', html))
    keys |= set(re.findall(r'\["[^"]+", "([a-z0-9_]+)"\]', html))  # headline sources table
    assert keys, "report.html has no numbers"
    missing = sorted(keys - numbers.keys())
    assert not missing, f"report.html uses numbers that numbers.json lacks: {missing}"
    assert all(v["source"] for v in numbers.values())


def test_numbers_json_is_up_to_date_with_the_result_files(tmp_path: Path) -> None:
    mf = _make_figures()
    mf.FIG, mf.REPORT = tmp_path / "fig", tmp_path / "report"
    mf.NUMBERS.clear()
    mf.main()
    fresh = json.loads((tmp_path / "report" / "numbers.json").read_text())
    saved = json.loads((REPORT / "numbers.json").read_text())
    assert fresh == saved, "run `python scripts/make_figures.py` and commit the result"


def test_dig_follows_dotted_keys() -> None:
    mf = _make_figures()
    data = {"a": {"images_below_0.8": 3, "b": [{"c": 1}]}}
    assert mf.dig(data, "a.images_below_0.8") == 3
    assert mf.dig(data, "a.b.0.c") == 1
