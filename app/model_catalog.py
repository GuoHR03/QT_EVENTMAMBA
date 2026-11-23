"""Discover the deployed models available to the UI without importing runtimes."""
import json
import logging
import re
from pathlib import PurePosixPath

from .paths import project_root


LOGGER = logging.getLogger(__name__)


def model_display_name(path):
    """Use the actual model file's basename consistently on every UI surface."""
    return PurePosixPath(str(path).replace("\\", "/")).name


def model_filename_sort_key(model):
    """Sort the deployed filenames by family/version as in the file picker."""
    name = model["label"].casefold().replace("_", " ")
    return re.sub(r"\d+", lambda match: match.group().zfill(20), name)


def deployed_models(runtime_kind="windows", on_error=None):
    if runtime_kind not in ("windows", "wsl"):
        raise ValueError("Unsupported model runtime: {}".format(runtime_kind))
    root = project_root().resolve()
    models = []

    def report(message):
        if on_error is not None:
            on_error(message)
        else:
            LOGGER.warning(message)

    center_relative = (
        "artifacts/eventmamba_center.onnx" if runtime_kind == "windows"
        else "checkpoint/eventmamba_center/eventmamba_center.pth"
    )
    try:
        center_path = (root / center_relative).resolve()
        if root in center_path.parents and center_path.is_file():
            models.append({"id": "eventmamba_center", "label": model_display_name(center_path),
                           "description": "EventMamba 中心点", "mode": "center", "path": str(center_path)})
    except (OSError, RuntimeError, ValueError) as exc:
        report("无法读取中心点模型，可手动选择其他模型：{}".format(exc))

    catalog_path = root / "artifacts/pointnet_models.json"
    try:
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        if (not isinstance(catalog, dict) or catalog.get("schema_version") != 1
                or not isinstance(catalog.get("models"), list)):
            raise ValueError("Unsupported deployed model catalog")
    except (OSError, UnicodeError, ValueError) as exc:
        report("无法读取模型目录，可继续使用已有中心点模型或手动选择模型：{}".format(exc))
        return sorted(models, key=model_filename_sort_key)

    seen_ids = {model["id"] for model in models}
    seen_paths = {model["path"] for model in models}
    for item in catalog["models"]:
        try:
            if not isinstance(item, dict):
                raise ValueError("Model entry must be an object")
            model_id = item.get("id")
            if not isinstance(model_id, str) or not model_id or item.get("mode") not in ("center", "ellipse"):
                raise ValueError("Invalid model id or prediction mode")
            relative = item.get("path" if runtime_kind == "windows" else "weights")
            if not isinstance(relative, str) or not relative:
                raise ValueError("Missing model path")
            path = (root / relative).resolve()
            expected_suffix = ".onnx" if runtime_kind == "windows" else ".pth"
            if root not in path.parents or path.suffix.lower() != expected_suffix:
                raise ValueError("Model path must stay inside the project and match the runtime")
            if not path.is_file():
                continue
            if model_id in seen_ids or str(path) in seen_paths:
                raise ValueError("Duplicate model entry")
            description = item.get("description", "")
            if not isinstance(description, str):
                raise ValueError("Model description must be text")
        except (OSError, RuntimeError, ValueError) as exc:
            report("已跳过无效模型目录项：{}".format(exc))
            continue
        models.append({**item, "description": description, "label": model_display_name(path), "path": str(path)})
        seen_ids.add(model_id)
        seen_paths.add(str(path))
    return sorted(models, key=model_filename_sort_key)
