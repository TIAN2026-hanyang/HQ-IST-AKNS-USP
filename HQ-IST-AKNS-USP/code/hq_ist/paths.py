"""Read archived inputs separately from new experiment outputs."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"
_file = CONFIG / "project.json"
_settings = json.loads(_file.read_text(encoding="utf-8")) if _file.is_file() else {}


def _absolute(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


INPUT_RESULTS = _absolute(os.environ.get("HQ_IST_INPUT_RESULTS", _settings.get("input_results", "results")))
OUTPUT_RESULTS = _absolute(os.environ.get("HQ_IST_OUTPUT_RESULTS", _settings.get("output_results", "results")))
BASE_REL = Path(_settings["layout"]["baseline"])
REPORT_REL = Path(_settings["layout"]["soliton_results"])
RADIATION_REL = Path(_settings["layout"]["radiation_results"])
BASE = INPUT_RESULTS / BASE_REL
OUTPUT_BASE = OUTPUT_RESULTS / BASE_REL
REPORT = OUTPUT_RESULTS / REPORT_REL
RADIATION = OUTPUT_RESULTS / RADIATION_REL
SOURCE_REPORT = INPUT_RESULTS / REPORT_REL
SOURCE_RADIATION = INPUT_RESULTS / RADIATION_REL


def resolve_result(path):
    """Read the exact new output if present, otherwise its archived counterpart."""
    path = Path(path)
    if path.exists():
        return path
    try:
        relative = path.relative_to(OUTPUT_RESULTS)
    except ValueError:
        return path
    return INPUT_RESULTS / relative
