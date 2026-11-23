import os
import json
from dataclasses import dataclass
from typing import Optional

from backend.model_contract import (
    MODE_CENTER,
    MODE_ELLIPSE,
    get_model_spec,
)


MATRIX_A_FILENAME = "matrix_A.pt"


@dataclass(frozen=True)
class ModelAsset:
    mode: str
    weights_path: str
    matrix_path: Optional[str] = None


def matrix_path_for_weights(weights_path):
    if not weights_path:
        return None
    return os.path.join(os.path.dirname(weights_path), MATRIX_A_FILENAME)


def validate_model_asset(mode, weights_path, exists=os.path.exists):
    spec = get_model_spec(mode)
    if not weights_path:
        raise FileNotFoundError("未提供权重文件")
    if not exists(weights_path):
        raise FileNotFoundError(f"权重文件不存在: {weights_path}")

    matrix_path = None
    requires_matrix = spec.requires_matrix
    args_path = os.path.join(os.path.dirname(weights_path), "args.json")
    if spec.mode == MODE_ELLIPSE and os.path.isfile(args_path):
        with open(args_path, encoding="utf-8") as handle:
            training_args = json.load(handle)
        requires_matrix = bool(training_args.get("encoding"))
    if requires_matrix:
        matrix_path = matrix_path_for_weights(weights_path)
        if not exists(matrix_path):
            raise FileNotFoundError(f"椭圆模式缺少 matrix_A.pt，请将其放在权重同目录下: {matrix_path}")

    return ModelAsset(
        mode=spec.mode,
        weights_path=weights_path,
        matrix_path=matrix_path,
    )
