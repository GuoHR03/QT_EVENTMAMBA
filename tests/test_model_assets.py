import os

import pytest

from backend.model_assets import (
    MODE_CENTER,
    MODE_ELLIPSE,
    matrix_path_for_weights,
    validate_model_asset,
)


def test_matrix_path_for_weights_uses_weight_directory():
    assert matrix_path_for_weights(os.path.join("models", "ellipse.pth")) == os.path.join("models", "matrix_A.pt")


def test_validate_center_asset_requires_weight_file():
    with pytest.raises(FileNotFoundError, match="权重文件不存在"):
        validate_model_asset(MODE_CENTER, "missing.pth", exists=lambda _: False)


def test_validate_direct_ellipse_asset_requires_no_matrix(tmp_path):
    weights = tmp_path / "ellipse.pth"
    weights.write_bytes(b"weights")
    (tmp_path / "args.json").write_text('{"model": "PointNetDirectBaseline"}')
    asset = validate_model_asset(MODE_ELLIPSE, str(weights))
    assert asset.matrix_path is None


def test_validate_vsa_ellipse_asset_requires_training_matrix(tmp_path):
    weights = tmp_path / "ellipse.pth"
    weights.write_bytes(b"weights")
    (tmp_path / "args.json").write_text('{"encoding": {"mode": "complete", "bessel_scale": 4}}')
    with pytest.raises(FileNotFoundError, match="matrix_A.pt"):
        validate_model_asset(MODE_ELLIPSE, str(weights))
    (tmp_path / "matrix_A.pt").write_bytes(b"matrix")
    assert validate_model_asset(MODE_ELLIPSE, str(weights)).matrix_path == str(tmp_path / "matrix_A.pt")
