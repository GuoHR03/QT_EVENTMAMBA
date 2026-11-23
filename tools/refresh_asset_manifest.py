"""Regenerate hashes for the deployed center and PointNet ellipse assets."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def refresh_manifest():
    catalog = json.loads((ROOT / "artifacts/pointnet_models.json").read_text(encoding="utf-8"))
    lines = ["# 模型对应表", "", "模型脚本、ONNX 和权重使用同一个基础名称。界面显示实际文件名（含 .onnx 或 .pth 后缀），模型列表按文件名排列。", "",
             "| 统一名称 | 结构 | 模型脚本 | ONNX | 权重 | 训练快照 |",
             "| --- | --- | --- | --- | --- | --- |",
             "| eventmamba_center | EventMamba 中心点 | [eventmamba_center.py](../backend/models/eventmamba_center.py) | [eventmamba_center.onnx](eventmamba_center.onnx) | [eventmamba_center.pth](../checkpoint/eventmamba_center/eventmamba_center.pth) | 原中心点模型 |"]
    for m in catalog["models"]:
        lines.append(f"| {m['id']} | {m['description']} | [{Path(m['script']).name}](../{m['script']}) | [{Path(m['path']).name}]({Path(m['path']).name}) | [{Path(m['weights']).name}](../{m['weights']}) | [train_{m['id']}.py](../{m['training_script']}) |")
    lines.extend(["", "## 原训练目录", "", "新椭圆权重均来自 Pointnet-eye 的 `IOUbest_checkpoint.pth`，只是统一了部署文件名。", "",
                  "| 统一名称 | Pointnet-eye 原训练目录 |", "| --- | --- |"])
    lines.extend(f"| {m['id']} | `{m['source_run']}` |" for m in catalog["models"])
    lines.extend(["", "训练快照保留原始内容用于追溯；模型结构位于上表的模型脚本。共享实现以下划线开头。",
                  "ONNX 内保存权重 SHA-256、原训练目录、模型结构和 VSA 配置；机器可读对应关系见 [pointnet_models.json](pointnet_models.json)。",
                  "中心点权重来自原 `v2_new/P3best_checkpoint.pth`，仅调整了名称。", ""])
    (ROOT / "artifacts/models.md").write_text("\n".join(lines), encoding="utf-8")
    def asset(path, role):
        data = (ROOT / path).read_bytes()
        return {"path": path, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "role": role}
    runtime = [asset("artifacts/eventmamba_center.onnx", "EventMamba center with native FPS")]
    runtime.extend(asset(m["path"], m["label"] + " ellipse; embedded training decoder configuration") for m in catalog["models"])
    runtime.extend([
        asset("artifacts/pointnet_models.json", "Deployed model selection catalog"),
        asset("artifacts/models.md", "Model, ONNX and checkpoint correspondence"),
        asset("native/selective_scan_ort/bin/eventmamba_selective_scan.dll", "EventMamba center selective scan and hierarchical FPS operators"),
    ])
    manifest = {"schema_version": 1, "asset_set": "eventmamba-center-pointnet-ellipse-0.2.1", "runtime_assets": runtime, "source_assets": [asset("artifacts/sources/eventmamba_center_selective_scan_cuda.onnx", "EventMamba center source for native FPS rewrite")]}
    (ROOT / "artifacts/manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    refresh_manifest()
