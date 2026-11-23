# Pointnet-eye 椭圆模型部署

来源：`E:\OneDrive\桌面\Pointnet-eye`。源训练目录保持不变。
此次复制六个代表模型的 IOU-best 权重、训练参数、必要矩阵及训练脚本快照。
运行时的模型架构在 `backend/models/pointnet/`；权重和训练快照在 `checkpoint/<模型名>/`；
Windows 发布模型在 `artifacts/<模型名>.onnx`。
模型脚本 `<模型名>.py`、权重 `<模型名>.pth` 和 ONNX 使用同一个基础名称。
界面显示完整文件名（包括 `.onnx` 或 `.pth` 后缀），下拉列表按文件名排序，便于与文件夹逐项对应。
完整路径和原训练目录见 [模型对应表](../artifacts/models.md)。

| 模型名 | 代表的结构/输出 | 编码 |
| --- | --- | --- |
| `pointnet_direct` | PointNet 全局特征，直接输出五参数 | Direct |
| `pointnet_vsa` | PointNet + VSA 对照 | Basic |
| `pointnet2_ball_vsa` | PointNet++ SSG 球邻域 | Basic |
| `pointnet2_knn_direct` | PointNet++ KNN，直接回归 | Direct |
| `pointnet2_knn_complete` | PointNet++ KNN + J2 修正 | Complete |
| `pointnet2_fused_vsa` | Anchor 特征归一化 + Max/Attention 融合池化 | Basic |

这组选择覆盖不同骨干、邻域方式、输出表示和局部特征处理。尚未导入全部消融实验和 Mamba 变体。
每个模型统一选原训练目录的 `IOUbest_checkpoint.pth`，部署时改名为 `<模型名>.pth`，避免以训练最后一轮或不同指标最佳轮次混作比较。

## 界面使用

打开源码界面或重新生成的 Windows 便携程序，在“模型管理”的列表中选择已部署模型，
然后点击“启动推理”。模型列表自动同步中心点/椭圆模式。运行中先停止服务再更换模型。
也可通过“选择 ONNX 模型”直接打开 `artifacts/` 下的文件。

中心点 EventMamba 模型保持可用。默认椭圆模型改为 Anchor + Fused VSA，依据是本地
INI30 `id001` 缓存验证集上的结果；这不是完整测试集的最佳模型结论。

## 参数对应方式

- 所有新权重都执行 `load_state_dict(..., strict=True)`；禁止丢弃不匹配参数。
- 新 ONNX 内置 `pointnet.deployment` 配置：模型结构、权重 SHA-256、训练参数 SHA-256、
  `[1, 3, 1024]` 输入、`[t,x,y]` 通道顺序、`t ∈ [0,0.1]`、归一化空间坐标及输出表示。
- VSA ONNX 同时内置训练保存的 `[2,512]` 矩阵、Basic/Complete 模式和 `bessel_scale=4.0`。
  不再从文件名猜解码尺度或从其他模型目录回退取矩阵。
- Basic 和 Complete 解码均使用与训练一致的矩阵伪逆。Basic 的 J0 反函数近似系数和
  Complete 的四阶迭代与来源 `vsa.py` 对齐。运行端使用 NumPy，无需安装 torch 或 SciPy。
- Direct 模型直接使用 `[cx,cy,a,b,theta]` 输出，无需矩阵。
- PointNet++ ONNX 使用三个显式 FPS 索引输入。CPU 采样逐层保留遍历顺序，
  与原始 PointNet++ 训练实现一致；不套用中心点 EventMamba 的排序采样规则。
- ONNX CUDA 配置关闭 TF32，以减少与训练 FP32 参考的偏差。配置依据见
  [ONNX Runtime CUDA 官方说明](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#use_tf32)。
- 推理后端只加载当前模式需要的模型。启动新椭圆模型不依赖旧矩阵、中心点模型或 SelectiveScan DLL。
- Windows 选择 `.pth` 会明确报错；WSL 兼容路径才加载 PyTorch 权重及其 `args.json`。

## 验证结果

导出阶段对六个模型逐一执行严格权重加载、原始 PyTorch FPS 对照、ONNX 检查和三帧输出对照。
合成数据最大绝对输出差小于 `9e-6`，报告在 `artifacts/pointnet_export_validation.json`。

另使用项目已有的 `id001_h5_exact_eval.npz`，共 794 帧，验证真实输入。
每个模型选五帧对照 PyTorch 原始输出以及来源 VSA 解码器，运行报告在：

- `artifacts/pointnet_cpu_validation.json`：CPU 输出、解码一致性及单个受试者指标。
- `artifacts/pointnet_windows_validation.json`：Windows CUDA 对照与端到端推理耗时（含 CPU FPS）。
- `artifacts/pointnet_windows_optimized_validation.json`：复用采样缓冲区后的 Windows CUDA 对照与耗时；保留旧报告用于比较。
- `artifacts/pointnet_ini30_metrics.json`：全部 794 帧的 CUDA 椭圆 IoU、中心点、轴长和角度误差。

真实事件的 KNN 距离存在近似并列，CPU/PyTorch/CUDA 的浮点舍入会影响邻居选择。
验证对五帧的坐标/轴长偏差设置小于 `0.0005` 归一化单位（512 画布约 0.26 像素），
角度偏差小于 `0.005` 弧度；实际结果记录在 JSON 中。这些比较用于验证部署的一致性，
不代表模型预测误差小于这些数值。

使用完整项目测试、类型检查、真实 Qt 窗口创建/模型选择/关闭测试，以及发布后端的
中心点 → 椭圆 → 中心点协议测试验证接入。发布构建会为全部六个椭圆模型执行后端测试。

## 再次部署

导出环境需要 torch、NumPy、SciPy、ONNX 和 ONNX Runtime。以下命令中第一项使用现有
训练 Python，Windows 探针使用专门的 ONNX CUDA 环境。

```powershell
python tools/deploy_pointnet_models.py "E:\OneDrive\桌面\Pointnet-eye"
python tools/verify_pointnet_deployment.py --reference-only
.\.venv-onnx-win\Scripts\python.exe tools/probe_pointnet_windows.py
.\.venv-onnx-win\Scripts\python.exe tools/evaluate_ini30_onnx.py --samples artifacts/experimental/id001_h5_exact_eval.npz --output artifacts/pointnet_ini30_metrics.json
.\.venv-dev\Scripts\python.exe tools/validate_asset_manifest.py
.\.venv-dev\Scripts\python.exe tools/validate_windows_inference_artifacts.py
powershell -File scripts/build_installer.ps1 -SkipInstaller
```

导出工具自动更新发布清单。重新部署会覆盖这六个同名部署文件；替换源检查点后需要重新验证。
PointNet++ 的 FPS 当前在 CPU 计算，因此单帧耗时高于纯 PointNet，可依据验证报告选择模型。
采样已改为复用连续坐标与临时缓冲区，保持 float32 运算顺序、最远点遍历顺序及并列点选择规则。
RTX 3050 Ti 上的优化后短测中，KNN Direct 和 KNN Complete 平均耗时分别约 12.9 ms、13.7 ms；
Ball VSA 和 Fused VSA 的部分帧仍超过 20 ms，不能据此保证所有模型持续达到 50 Hz。
此验证集仅含单个受试者；其来源数据采样未必完全等同新训练目录的测试集，不能用于宣称整体泛化性能。

## 性能诊断

PointNet++ 采样使用连续坐标缓冲区和融合平方求和，保持 float32 累加顺序与并列索引规则。
`tools/benchmark_hot_paths.py --check` 包含 1024 点三级 FPS 回归检查；阈值用于发现明显退化，
不代表特定硬件上的实时帧率保证。

PointNet 预测响应提供可选 `stage_ms`，包含 `sampling`、`model`、`decode` 三项毫秒耗时。
界面性能日志分别显示这三项的 P95；`predict` 仍表示完整预测耗时，不能与三个子阶段再次相加。
模型执行阶段包含 CUDA 失败后的 CPU 会话恢复与重试。无需 FPS 的模型采样耗时为零。
Windows 探针报告也包含各阶段的平均耗时和 P95，旧验证报告保留为历史记录。
没有分阶段信息的后端继续显示总耗时，日志中的三个子阶段为零。

## CUDA 失败回退

PointNet 椭圆模型使用标准 ONNX 算子。CUDA DLL 加载、会话初始化、预热或运行时执行失败时，
后端改用 CPU，并在加载信息及后端日志中说明原因。运行中回退会使用原来的事件输入和 FPS 索引
重试一次；CPU 同样失败则报告错误，不循环重试。中心点 EventMamba 的自定义 CUDA 算子不适用此回退。
已识别的输入、模型图、模型文件错误以及 `ValueError`/`TypeError` 直接报告，不触发 CPU 重建和重试。
没有 CUDA 提供程序时，直接使用 CPU，并记录明确原因。

Windows 后端在配置成功和预测响应中附带可选 `execution` 信息，包括会话首选提供程序和回退原因。
界面模型面板显示“执行设备：CUDA/CPU”，鼠标提示显示回退原因；每次设备或原因变化只记录一次警告。
重启、停止或错误状态会清除旧显示，等待新响应确认。CUDA 会话仍可能让部分算子在 CPU 上执行，
这里显示的是会话首选提供程序，不是每个算子的设备分配。
没有执行设备字段的兼容后端仍可使用，界面保持待确认。只有有效预测计入预测 FPS；配置和错误响应不计入。
CPU 性能取决于电脑和所选模型，回退保证提供运行机会，不保证实时帧率。

## 旧椭圆版本的清理

旧 EventMamba v3 和 RandLA 椭圆脚本、`v14_new`/RandLA 权重、旧 ONNX/矩阵、
椭圆专用导出与探针、临时 `1/` 目录及旧椭圆中间资产均已移出运行目录。
相关发布配置和 CI 不再引用它们。`tools/predict_aedat_ellipse.py` 替代旧的 v3 专用入口。

迁移前已有的修改和被移除文件保存在 `.model-backup/20261002/`，其中 `removed/`
保存移出的资产。该目录被 Git 忽略，不进入便携程序或安装包，常规构建清理也不会删除它。
历史转换/性能报告保留作记录，不表示旧椭圆模型仍可运行。
