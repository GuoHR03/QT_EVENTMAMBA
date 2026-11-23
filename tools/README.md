# 工具脚本用途

持续验证命令（从项目根目录执行）：

```powershell
.venv-onnx-win\Scripts\python.exe tools/probe_pointnet_windows.py --warmups 10 --repeats 200 --output build/pointnet_sustained_validation.json
.qtcreator\Pythonvenv\Scripts\python.exe tools/soak_ui_replay.py --duration-s 60 --output build/ui_replay_soak.json
.venv-onnx-win\Scripts\python.exe -m tools.smoke_packaged_backend --port <已启动后端的端口> --soak-seconds 60 --soak-output build/packaged_backend_soak.json
```

PointNet 探针使用保存的真实事件参考输入，先预热再测量，输出均值和 P50/P95/P99，以及采样、模型、解码耗时。
Qt 持续测试使用临时合成 H5、真实回放线程和模拟预测，记录帧数、重复回放次数、预测缓存峰值及 Python 内存采样。
它隔离用户设置并协作关闭窗口；`tracemalloc` 不包含 Qt/CUDA 等原生内存。
后端持续测试向已启动的后端同步发送合成事件，每 100 次切换中心点／椭圆模式，检查输出及执行设备，并报告往返延迟。
同步请求不会测量实时源丢帧；这些测试也不替代实体相机长期录制测试。

这些脚本按需执行；主程序没有自动调用的脚本也可能用于部署、评估或诊断。
命令从项目根目录执行，Python 环境按下表选择。

| 用途 | 脚本 | 环境 / 调用方 |
| --- | --- | --- |
| 开发检查 | `validate_runtime_contract.py`、`validate_source_text.py`、`benchmark_hot_paths.py` | `.venv-dev`；`scripts/check.ps1` 和 CI |
| 模型资产检查 | `validate_asset_manifest.py`、`validate_windows_inference_artifacts.py`、`validate_pointnet_artifacts.py` | `.venv-dev`；开发检查及发布构建 |
| UI 检查 | `smoke_ui_window.py` | Python 3.8 UI 环境；开发检查及 CI |
| 安装包后端检查 | `smoke_packaged_backend.py` | 发布构建调用，启动待验收的后端 |
| CUDA 环境准备 | `install_onnx_cuda_runtime.ps1` | 安装到 `.venv-onnx-win` |
| 原生算子构建 | `build_selective_scan_ort.ps1` | CUDA Toolkit、CMake、C++ 编译环境 |
| 原生算子验证 | `onnx_hierarchical_fps_custom_op_probe.py`、`onnx_selective_scan_custom_op_probe.py` | ONNX CUDA 环境；FPS 探针也由发布构建调用 |
| EventMamba 图转换 | `onnx_replace_selective_scan_loops.py`、`onnx_insert_hierarchical_fps.py` | ONNX 环境；用于重新生成部署图 |
| EventMamba 对照验证 | `onnx_native_fps_equivalence_probe.py`、`onnx_windows_runtime_probe.py` | ONNX Runtime 环境；需要匹配的模型、样本和算子 DLL |
| EventMamba 导出组件 | `onnx_exportable_eventmamba.py`、`onnx_selective_scan_loop_probe.py` | PyTorch 导出环境；前者是模型定义模块，没有命令行入口 |
| PointNet 部署 | `deploy_pointnet_models.py`、`verify_pointnet_deployment.py`、`refresh_asset_manifest.py` | PyTorch / SciPy / ONNX 环境；部署步骤见下方文档 |
| PointNet CUDA 验证 | `probe_pointnet_windows.py` | `.venv-onnx-win` |
| INI30 评估 | `extract_ini30_subject.py`、`evaluate_ini30_onnx.py` | 提取需要 `dv_processing`；评估需要 ONNX Runtime |
| 离线预测 | `predict_aedat_ellipse.py` | 需要 `dv_processing` 和 ONNX Runtime |
| 格式转换 | `convert_aedat4_to_h5.py` | `dv_processing`、`h5py`；可选，UI 也支持直接读取 AEDAT4 |
| 样本提取 | `extract_raw_inference_sample.py` | Metavision UI 环境；提取 RAW 推理样本 |
| 读取性能诊断 | `profile_aedat4_reader.py` | `dv_processing`；手动诊断 |
| 通信性能诊断 | `measure_zmq_latency.py`、`zmq_latency_server.py` | NumPy / ZeroMQ 环境；手动诊断，建议通过 `python -m tools.<模块名>` 执行 |

## 相关目录

- `scripts/check.ps1`：统一开发检查入口。
- `scripts/build_installer.ps1`：发布构建入口。
- `scripts/run_app.bat`：安装包启动入口。
- `scripts/setup_dev.ps1`：创建开发环境。
- `scripts/install_wsl.bat`、`scripts/uninstall_wsl.bat`：手动 WSL 兼容流程。
- `checkpoint/*/train_*.py`：原始训练脚本资料，仍依赖原训练项目的
  `provider_data`、`metrics`、`models.*` 等模块，不是当前仓库的独立训练入口。
  模型目录和部署测试引用这些文件，移动或删除时需同步更新引用。

发布流程见 [PACKAGING.md](../docs/PACKAGING.md)，PointNet 部署见
[pointnet_deployment.md](../docs/pointnet_deployment.md)，EventMamba 图转换见
[ONNX_FEASIBILITY.md](../docs/ONNX_FEASIBILITY.md)。
