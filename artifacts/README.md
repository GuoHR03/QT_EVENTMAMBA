# 模型资产目录

模型脚本、权重、ONNX 和界面采用同一基础名称，详见 [模型对应表](models.md)。

根目录保存中心点 ONNX、六个 `pointnet*.onnx` 和 `pointnet_models.json` 选择目录。
新椭圆 ONNX 内置训练矩阵与编码配置，无需另选矩阵。
`sources/` 仅保留中心点 native-FPS 重写源；`experimental/` 保存本地样本和中间结果。

`manifest.json` 记录发布资产的大小与 SHA-256。重新部署后运行：

```powershell
python tools/refresh_asset_manifest.py
.\.venv-dev\Scripts\python.exe tools/validate_asset_manifest.py
.\.venv-dev\Scripts\python.exe tools/validate_windows_inference_artifacts.py
```

`pointnet_export_validation.json` 是导出对照报告。
`pointnet_windows_validation.json` 是真实事件的 CUDA 对照与速度报告。
`pointnet_cpu_validation.json`、`pointnet_ini30_metrics.json` 是本地单个受试者的验证报告。
详细说明见 [部署说明](../docs/pointnet_deployment.md)。
