"""The report demo script runs end to end and writes PDF and PNG files."""

import importlib.util
import sys
from pathlib import Path

import matplotlib as mpl


def test_demo_script_runs(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[2] / "examples" / "report_demo.py"
    spec = importlib.util.spec_from_file_location("report_demo", path)
    demo = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "report_demo", demo)  # dataclasses look it up
    spec.loader.exec_module(demo)
    monkeypatch.setattr(demo, "OUT", tmp_path)
    with mpl.rc_context():  # the demo calls use_style(), which is global
        written = demo.main()
    assert {p.suffix for p in written} == {".pdf", ".png"}
    assert all(p.parent == tmp_path for p in written)
