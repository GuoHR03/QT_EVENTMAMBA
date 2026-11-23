# Changelog

正式发布使用语义版本号；开发过程中的 `v1`–`v10` 快照记录见
[VERSION.md](docs/VERSION.md)，两者不是同一套版本编号。

## [Unreleased]

### Added

- 增加自适应推理窗口队列：负载健康时保持 FIFO，积压或延迟升高时合并旧窗口，并记录限频丢弃摘要。
- 增加载荷构建、事件窗口切片和队列合并的性能回归基准，接入本地完整检查与 CI。
- 部署六个 Pointnet-eye 椭圆模型，统一模型脚本、权重、ONNX 和界面名称；支持 Windows ONNX 与 WSL/PyTorch 严格参数加载。
- Windows ONNX 模型在后端就绪前完成独立 RNG 预热，避免第一笔正式请求承担 CUDA 初始化开销。

### Fixed

2026-10-02 与 2026-10-03 的检查和修复结果统一记录如下，具体行为由正式回归测试覆盖：

- 模型文件、预测模式和实际启动参数同步，手选模型及 WSL 模式往返切换恢复选择；中心点输出形状严格校验。
- CI 的 ONNX 结构及部署元数据检查独立于本地训练权重；权重齐全时另做哈希对照，保留严格发布验证。
- 两层 Qt 进度信号使用 64 位整数；匹配画面前清理超龄预测。
- 相机／文件错误保留失败原因并允许重试，全局异常弹窗调度至 GUI 主线程；源切换失败后同步实际路径和配置。
- 启动／停止通过原子状态转换和线程锁协调，取消启动按正常停止清理。
- 离线事件保留 int64 时间戳，正确处理 AEDAT4 元组分辨率；UI 与离线工具共享非等比例椭圆变换。
- H5 源构造失败释放文件和渲染器，即使异常 traceback 被保留也不泄漏句柄。
- RAW 录制按真实 SDK 的 `log_raw_data()` 布尔结果更新状态；排他保留文件名，避免同秒或并发录制覆盖旧文件。
- 联合设置更新期间锁定组件，失败恢复生成器、颜色和滤波器；初次降噪失败可用相同参数重试。
- H5／AEDAT4 回放按显示／推理时间边界等待后推进事件和进度，低显示 FPS 不再提前发布推理窗口；动态提高 FPS 时进度不倒退，文件末尾只等待到最后事件时间。
- 模型目录缺失、JSON／编码损坏或结构无效时仍可启动界面并手选模型；逐项跳过无效、重复和越界目录项，保留其他有效模型，并在界面提示原因。
- 中心点模型独立于椭圆目录发现；Windows 保留已有 ONNX，WSL 模型列表补充已有中心点 PTH，模式往返切换恢复对应选择。

### Changed

- 采集到 UI 的第一处边界合并显示帧：只保留最新待绘制图像和时间戳，最多排队一个通知；停止、Seek 和源切换清空缓冲，旧源帧无法覆盖新画面。事件采集、推理窗口和 RAW 录制路径保持原有行为。
- 用 PointNet 椭圆模型替换旧 EventMamba v3／RandLA 椭圆资产和专用工具；EventMamba 中心点模型继续保留。
- 归档 10 个本地检查／构建包装脚本及 8 份阶段性报告，统一在本文件记录当前修复和清理结果。
- Qt Creator 的两份文件列表统一到实际应用源码；VS Code 改用当前 UI 入口和项目检查命令。
- CUDA 探针、运行库安装检查与应用共用 `backend/windows_onnx_runtime.py`；中心点 FPS 等价校验移除重复的旧椭圆比较。
- 正式构建入口统一管理 PyInstaller 缓存和构建日志，不再依赖本地包装脚本。
- H5 与 AEDAT4 共用事件回放计时实现；H5 保留批次中未消费的事件，避免跨帧重复读取和解压同一批数据。
- 根目录仅保留 README 和 CHANGELOG 两份 Markdown；五份专题／历史文档移至 `docs/`，合并打包说明中的重复章节，同步安装器文档路径和阅读链接；移除旧优化记录与 Qt Creator 本机配置。

此前阶段性报告、临时脚本及迁移前模型曾保存在 `.model-backup/`，归档时已逐项校验内容；
2026-10-03 按用户要求删除 `.model-backup/` 和空的 `.agents/`，本地备份已不再保留。
随后清理检查／编译缓存、依赖下载缓存、旧性能分析文件、界面截图和构建临时产物，
共移除 6153 个文件，约 2.14 GiB；保留现用运行环境、模型、录制数据、WSL 文件和打包程序。

### Validation

- 显示帧合并检查：637 项测试及完整检查通过（`build/latest_frame_checks.log`），包括真实 Qt 的 1000 帧突发、绘制期间到帧、源切换、64 位时间戳和旧图像释放；Python 3.8 真实窗口启动／关闭正常。
- 最新完整检查：580 项测试通过，包含新增的 36 项 H5 回放和模型目录回归用例；源文本、资产、类型、性能预算、PowerShell 语法、实际 Metavision SDK 与真实 Qt 窗口检查通过。
- 真实 Qt 窗口覆盖 Windows／WSL 下目录缺失、JSON 损坏、版本无效和无效条目；可选择中心点模型并完成预测模式往返切换。
- Python 3.8 实际 H5Source 使用压缩 H5 文件和模拟时钟验证：600 ms 数据在 1 FPS 下按 600 ms 时间轴回放，首个推理窗口于 20 ms 送出，事件完整保留且文件关闭。
- 实际 CUDA 中心点 native-FPS 对照通过，校验仅执行一组中心点比较；两个探针的独立 CLI 导入检查通过。
- 构建日志覆盖原生进程输出，正常返回、异常返回与禁用日志三种情况下均恢复原 PyInstaller 缓存环境变量。
- 最新完整检查结果保存在 `build/replay_catalog_fix_checks.log`；此前清理检查与 CUDA 对照保存在 `build/project_cleanup_checks.log` 和 `build/project_cleanup_cuda.log`。
- 文档整理后：11 项相关回归测试、51 条本地文档链接、代码块配对、安装器源文件路径、源码文本与模型资产校验通过；本轮未重新构建安装包。
- 实机连续录制、GPU 长时间运行和新安装包验收尚未完成。

### Follow-up

- 测量并优化 PointNet++ FPS，保持训练时的采样顺序和并列距离规则。
- 缓存 VSA 固定矩阵及伪逆，覆盖 Basic／Complete 模式的数值对照。
- 进一步集中模型选择状态与目录；按分发需求独立验证 PointNet CPU 发行版。

## [0.2.1] - 2026-09-08

### Added

- Windows 原生推理服务统一为严格 JSON + float32 二进制 ZeroMQ 协议。
- 增加后端 PID/nonce 身份校验、请求代际隔离和更完整的推理生命周期状态。
- 增加原生三级最远点采样算子、native-FPS center/ellipse 模型和资产校验工具。
- 增加离线回放进度、Seek、倍速、显示参数热更新，以及更完整的 UI/协议/推理测试。
- 增加双 Python 运行时契约、分环境固定依赖清单和发布前版本校验。
- 增加 Windows GitHub Actions CI，覆盖完整测试、类型检查、构建脚本语法和 CPython 3.8 Metavision 运行时冒烟检查。
- 原生 ONNX Runtime算子构建脚本改为自动探测 Visual Studio、CMake、Ninja和CUDA，并支持显式路径覆盖及只解析模式。
- 相机和推理网络线程改为可重试的协作式停止，移除 `QThread.terminate()`；H5/AEDAT4回放等待可由停止事件主动唤醒。
- 相机、回放和推理服务统一使用线程安全的五态生命周期状态机，并增加非法转换、失败恢复和状态回调测试。
- 增加统一应用关闭协调器，串行关闭 Qt 资源与推理后端，合并重复关闭请求，并支持从失败阶段安全重试。
- 拆分过大的 `MainWindow`，将动态布局、事件视口、相机/回放交互和推理操作入口迁移到可独立测试的 UI 组件。
- 收窄 UI 组件依赖范围，以不可变端口对象替代对整个 `MainWindow` 的引用，并支持注入文件选择与事件循环回调。
- 增加独立 `.venv-dev` 测试环境契约、一键环境创建/完整检查脚本，以及真实 MainWindow 离屏构造和协作式关闭检查；Qt 测试桩不再静默启用。

### Changed

- Windows 安装版改为 UI 与推理后端两个独立 PyInstaller onedir 程序，默认不再依赖 WSL。
- 发布包携带 ONNX Runtime、构建时收集的 CUDA/cuDNN DLL、正式模型、自定义算子和 Metavision 用户态运行库。
- 精简 Metavision Debug/CPython 3.9 二进制，并强化安装包资产与冻结后端冒烟检查。

### Validation

- 完整自动化测试套件通过。
- native-FPS center/ellipse 模型、严格 ZMQ 请求和模式切换已加入专项验证工具。

### Known limitations

- 发布 UI 固定使用 CPython 3.8 ABI，推理源码和依赖必须由独立的 CPython 3.13 后端加载。
- 原生 DLL 当前构建目标为 CUDA 架构 7.5 和 8.6；其他 NVIDIA 架构仍需补测或重新编译。
- Windows CPU 推理回退尚未完成正式验证。

## [0.2.0] - 2026-07-21

### Added

- Windows 原生 ONNX Runtime CUDA 推理后端，不再要求中心点推理经过 WSL。
- Windows `selective_scan` CUDA 自定义算子，替换 ONNX 中的 6 个逐步 `Loop`。
- 椭圆模型 Windows ONNX 转换，输出 1024 维 VSA 后解码为 `[x, y, a, b, angle]`。
- 不依赖 PyTorch 的 NumPy `matrix_A` 椭圆解码器。
- 中心点与椭圆 ONNX 模型、椭圆矩阵和已验证的自定义算子 DLL。
- 椭圆模型导出、CUDA 对比和完整 Qt 链路验证工具。

### Changed

- 默认推理运行时从 WSL 切换为 `Windows ONNX CUDA`。
- Qt 模型选择器改为选择 ONNX 模型，并支持中心点/椭圆模式切换。
- 后端启动、健康检查和网络错误提示不再绑定 WSL 表述。
- WSL 后端暂时保留为显式兼容选项，可通过 `EVENTMAMBA_INFERENCE_RUNTIME=wsl` 启用。

### Validation

- 中心点真实 RAW 样本纯模型 GPU 推理约 `18.4 ms`。
- 椭圆纯模型 GPU 推理 10 次平均约 `16.58 ms`。
- 椭圆 Qt、ZMQ、FPS 和 GPU 完整链路预热后平均约 `46.84 ms`。
- 椭圆五参数相对 PyTorch 导出参考最大绝对误差约 `4.13e-05`。
- 自动化测试：`190 passed`。

### Packaging notes

- 这是 `0.2.0` 发布时的历史状态：运行环境需要用户自行准备 NVIDIA GPU、ONNX Runtime GPU 及匹配的 CUDA/cuDNN 运行库。
- 当时 ONNX Runtime 与自定义算子 CUDA 版本尚待正式安装包统一；`Unreleased` 中的后续打包链已经将这些运行库收入安装版。
- WSL 兼容源码继续保留，但后续安装版已经默认使用 Windows 独立后端，不再安装或修改 WSL。
