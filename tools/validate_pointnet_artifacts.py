"""Validate the self-contained PointNet ONNX deployment contract."""
import json
from pathlib import Path

import onnx
from onnx import TensorProto

from backend.pointnet_predictors import METADATA_KEY, validate_deployment


def validate_pointnet_model(path):
    path = Path(path)
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    properties = {p.key: p.value for p in model.metadata_props}
    if METADATA_KEY not in properties:
        raise ValueError(f"{path.name}: PointNet deployment metadata is missing")
    metadata = json.loads(properties[METADATA_KEY])
    width = validate_deployment(metadata)
    spec = {"events": (TensorProto.FLOAT, [1, 3, 1024])}
    if metadata["sampling"] == "pointnet-fps":
        spec.update({f"fps{i}": (TensorProto.INT64, [1, count]) for i, count in enumerate((512, 256, 128))})
    actual = {v.name: (v.type.tensor_type.elem_type, [d.dim_value for d in v.type.tensor_type.shape.dim]) for v in model.graph.input}
    if actual != spec:
        raise ValueError(f"{path.name}: incompatible input schema {actual}")
    outputs = model.graph.output
    if len(outputs) != 1 or outputs[0].type.tensor_type.elem_type != TensorProto.FLOAT or [d.dim_value for d in outputs[0].type.tensor_type.shape.dim] != [1, width]:
        raise ValueError(f"{path.name}: incompatible output schema")
    if any(n.domain not in ("", "ai.onnx") for n in model.graph.node):
        raise ValueError(f"{path.name}: PointNet deployments must use standard ONNX operators")
    return {"path": str(path), "model_id": metadata["model_id"], "output": metadata["output"], "encoding": metadata.get("encoding", {}).get("mode"), "inputs": list(actual), "output_shape": [1, width]}
