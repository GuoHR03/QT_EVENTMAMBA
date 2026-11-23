"""Regression coverage for the center-only equivalence CLI."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("comparison_status, exit_code", [("verified", 0), ("mismatch", 2)])
def test_cli_compares_center_once_and_preserves_failure_status(
    tmp_path, monkeypatch, capsys, comparison_status, exit_code
):
    # CLI control flow does not need an installed ORT or CUDA device.
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "tools.onnx_windows_runtime_probe", SimpleNamespace(
        _legacy_fps_inputs=None, _next_starts=None,
    ))
    script = Path(__file__).resolve().parents[1] / "tools/onnx_native_fps_equivalence_probe.py"
    spec = importlib.util.spec_from_file_location("isolated_center_probe", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    paths = {name: tmp_path / name for name in ("legacy", "native", "library", "sample")}
    for path in paths.values():
        path.touch()
    monkeypatch.setattr(module, "prepare_windows_cuda_runtime", lambda: None)
    monkeypatch.setattr(module, "_load_events", lambda path: np.zeros((1, 3, 1024), dtype=np.float32))
    comparisons = []

    def compare(mode, legacy, native, library, cases, seed):
        comparisons.append((mode, legacy, native, library, len(cases), seed))
        return {"mode": mode, "status": comparison_status}

    monkeypatch.setattr(module, "_compare_pair", compare)
    monkeypatch.setattr(sys, "argv", [str(script),
        "--legacy-center", str(paths["legacy"]), "--native-center", str(paths["native"]),
        "--custom-op-library", str(paths["library"]), "--sample", str(paths["sample"]),
        "--synthetic-cases", "2", "--seed", "11",
    ])
    assert module.main() == exit_code
    assert comparisons == [("center", paths["legacy"], paths["native"], paths["library"], 3, 11)]
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == comparison_status
    assert payload["results"] == [{"mode": "center", "status": comparison_status}]
