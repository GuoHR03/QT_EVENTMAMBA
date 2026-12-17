# UI_Event

UI_Event 是一个基于 PyQt6 的事件相机可视化与 EventMamba 推理工具。它可以连接实时 Metavision 相机，也可以回放 RAW、H5/HDF5 和 AEDAT4 事件文件，并在画面上叠加中心点或椭圆预测结果。

当前正式运行链路以 Windows 原生 ONNX Runtime CUDA 后端为主。安装版不需要目标电脑安装 Python、WSL、CUDA Toolkit 或 cuDNN；WSL/PyTorch 后端仅作为源码兼容与结果对照方案保留。

## 主要功能

- 实时 Metavision 相机预览和 RAW 数据录制。
- RAW、H5/HDF5、AEDAT4 离线回放，支持进度、拖拽定位和播放倍速。
- `Dark`、`Light`、`CoolWarm`、`Gray` 四种事件调色板。
- Activity、Trail、STC、AntiFlicker 去噪。
- 实时相机硬件 ROI 尝试配置，以及离线文件软件 ROI 热更新。
- EventMamba `center` 中心点预测和 `ellipse` 椭圆预测。
- 预测结果按事件时间戳与图像帧匹配后叠加显示。
- Windows 原生 ONNX/CUDA 推理，以及可选的 WSL/PyTorch 兼容后端。

## 输入能力

| 输入源 | 显示 | 进度/Seek | 倍速 | ROI | 去噪 | 推理 | 录制 | 额外要求 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 实时 Metavision 相机 | 是 | 不适用 | 不适用 | 硬件 ROI 优先 | 是 | 是 | RAW | 相机及设备驱动 |
| RAW | 是 | 是 | 是 | 软件 ROI | 是 | 是 | 否 | Metavision SDK/运行库 |
| H5/HDF5 | 是 | 是 | 是 | 软件 ROI | 是 | 是 | 否 | `h5py`、Metavision 帧生成组件 |
| AEDAT4 | 是 | 是 | 是 | 软件 ROI | 是 | 是 | 否 | `dv_processing` |

RAW 是主要离线格式；H5/HDF5 和 AEDAT4 作为兼容输入保留。界面的“选择事件文件”按钮可以选择这三类离线格式。

说明：RAW 和 AEDAT4 会向底层 reader 转发主动停止；H5/AEDAT4 的回放等待可由会话停止事件立即唤醒。H5 正在执行的单次数据集读取仍会在当前小批次结束后退出。

## 5 分钟快速开始

### 使用已经构建好的 Windows 版本

1. 安装 `UI_Event_Setup.exe`，或完整解压/复制便携目录 `dist/UI_Event/`。
2. 启动 `UI_Event.exe`。便携版不能只复制 EXE，必须保留同目录的 `_internal/`、`backend_runtime/`、`artifacts/`、`metavision/` 和 `native/`。
3. 点击画面右下角的设置按钮，展开设置面板。
4. 选择“实时相机”或“选择事件文件”，然后启动相机或文件回放。
5. 如需推理，选择“中心点”或“椭圆”模式，再选择匹配的 ONNX 模型并启动推理服务。
6. 模型启动成功后，预测结果会按时间戳叠加在事件画面上；详细状态和错误显示在状态条及日志区。

安装版运行要求：

- Windows 10/11 x64。
- 兼容的 NVIDIA GPU 和驱动；当前原生 DLL 构建目标为 CUDA 架构 7.5 和 8.6，其他架构尚未完整验证。
- Microsoft Visual C++ 2015–2022 x64 Runtime。
- 使用实时相机时，需要相应的 Metavision 设备驱动和受支持硬件。

目前没有经过完整验证的 Windows CPU 推理回退；没有兼容 NVIDIA GPU 时，事件显示和文件回放仍可使用，但原生 EventMamba 推理不可保证可用。

### 从当前源码工作区启动

项目涉及两个 Python 版本，并使用三个相互隔离的虚拟环境：

| 虚拟环境 | Python | 用途 |
| --- | --- | --- |
| `.qtcreator/Pythonvenv` | 3.8.20 | UI、Metavision，以及 UI 发布构建 |
| `.venv-onnx-win` | 3.13.5 | Windows ONNX/CUDA 推理，以及后端发布构建 |
| `.venv-dev` | 3.13.5 | pytest、mypy 和本地开发检查，不参与发布运行 |

三个虚拟环境不能混用。前两个是正式运行/发布环境，第三个是无硬件依赖的开发测试环境。如果两个正式运行环境和模型资产已经准备好，可在项目根目录运行：

```powershell
.\.qtcreator\Pythonvenv\Scripts\python.exe main.py
```

UI 基础依赖包括 PyQt6、pyzmq、NumPy 和 h5py；AEDAT4 兼容输入还需要单独安装 `dv_processing`。Windows 推理环境需要 ONNX Runtime GPU，以及与模型配套的 CUDA/cuDNN 运行库和自定义算子 DLL。

两个正式运行环境的精确版本记录在 `runtime-contract.json`；可安装依赖分别位于
`requirements/ui-py38.txt` 和 `requirements/backend-py313.txt`。CUDA/cuDNN
Windows Wheel 由 `tools/install_onnx_cuda_runtime.ps1` 安装。发布构建开始前会
校验解释器、关键包、Metavision SDK 版本和 CPython ABI，禁止混用运行环境。

完整构建环境、资产准备和安装包验收流程见 [PACKAGING.md](docs/PACKAGING.md)。

### 本地开发与测试环境

测试不使用全局 Anaconda，也不向两个正式运行环境安装 pytest/mypy。项目使用
独立的 `.venv-dev`；它与推理环境使用相同的 CPython 3.13.5，但拥有独立的
依赖集合。因此项目共有三个虚拟环境、两个 Python 版本。

首次创建或修复开发环境：

```powershell
.\scripts\setup_dev.ps1
```

如果 `python` 没有指向 CPython 3.13.5，可显式传入解释器：

```powershell
.\scripts\setup_dev.ps1 -Python E:\Path\To\Python313\python.exe
```

统一运行测试、类型检查、PowerShell 语法检查、两个正式运行时契约、Metavision
组件冒烟检查以及真实 MainWindow 离屏构造/关闭检查：

```powershell
.\scripts\check.ps1
```

`check.ps1` 会拒绝全局解释器或错误版本，并要求测试从 `.venv-dev` 执行。
常规测试要求真实 PyQt6 可导入；仅在明确进行无 Qt 的纯逻辑诊断时，才可手动
设置 `UI_EVENT_ALLOW_QT_STUBS=1` 使用测试桩。完整测试依赖契约位于
`requirements/test-py313.txt`，本地开发和 CI 共用该文件。

### 自动化检查

GitHub Actions 会在每次 push 和 pull request 时运行两组无硬件检查：

- Python 3.13.5：固定测试依赖契约、真实 PyQt6 导入、完整 pytest、mypy 和 PowerShell 构建脚本语法检查。
- Python 3.8.20：UI 运行时契约检查、Metavision Python 扩展、事件渲染器、去噪组件，以及真实 MainWindow 离屏构造和协作式关闭测试。

真实相机、NVIDIA GPU、自定义 CUDA 算子和最终安装包仍由本机发布流程验收；云端 CI 不替代这些硬件检查。

## 使用说明

### 输入与回放

- 实时相机直接读取事件流，不显示进度、Seek 或倍速控件。
- RAW 按事件时间戳进行真实时间回放，并优先从 `.raw.tmp_index` 获取总时长。
- 拖动进度条时显示目标时间，松开后定位。对于带有效 2.0 版索引的 EVT3 RAW 文件，
  跳转到 0.2 秒至 1 小时内的位置时，会尝试从目标附近开始解码。若首选索引项不可用，
  会向前最多查找 80 毫秒，选择最近且通过时间和位置校验的索引项。索引文件缺失、
  过旧、格式不支持或范围内没有可用项时，自动使用原 SDK 顺序定位。
- H5/HDF5 自动识别支持的事件数据集和字段。
- AEDAT4 从头播放时顺序读取。跳转时优先按时间范围分段读取，读取器不支持时沿用顺序定位。
- H5 和 AEDAT4 在关闭模型时仅按显示帧处理事件，开启模型后恢复独立推理切窗。
- 播放进度通常每秒更新不超过 15 次。拖动预览、起始和结束位置单独处理，不限制画面刷新速度。
- 切换输入源或 Seek 时，旧画面、旧进度和在途推理响应会被丢弃，避免混入新时间点。
- Palette、显示 FPS 和离线播放倍速可以在播放过程中更新，不需要重新打开文件。
- 窗口几何、面板状态、Palette、FPS、倍速、预测模式、去噪设置和最近目录会通过
  QSettings 持久化；ROI、相机状态和推理启动状态不会自动恢复。

显示 FPS 决定事件帧的切分和生成节奏；播放倍速只改变离线文件的时间推进速度。推理使用独立的 20 ms 事件窗口，不直接复用显示帧窗口。

采集线程到 UI 的显示缓冲只保留最新待绘制帧及其原始时间戳，最多排队一个绘制通知。UI 忙碌时，新帧覆盖尚未绘制的旧帧，避免显示积压；正在绘制的帧不受影响。停止、Seek 和切换输入源会清空缓冲并拒绝旧源帧。此合并只作用于显示，不改变事件采集、推理窗口或 RAW 录制。

### ROI 与去噪

ROI 使用 `X、Y、宽度、高度` 四个整数：

- 坐标原点位于图像左上角，X 向右、Y 向下。
- X、Y 必须大于等于 0，宽度和高度必须大于 0。
- 四个输入框全部留空并应用设置，可清除 ROI。
- ROI 与当前图像无交集时，界面会拒绝应用。
- 实时相机会优先尝试硬件 ROI；离线文件使用软件 ROI，可在播放中热更新。

去噪发生在显示和推理之前，阈值单位为微秒（μs）。算法选择、阈值方向和推荐范围见 [METAVISION_DENOISE.md](docs/METAVISION_DENOISE.md)。

### 推理模式与输出

画面下方的“显示预测”默认勾选。点击或按 `Alt+P` 可从下一帧起隐藏或恢复中心点和椭圆。
切换时模型继续推理，真实标注和 RAW 录制不受影响。重新启动应用后恢复默认显示。

| 模式 | 输出 | 含义 |
| --- | --- | --- |
| `center` | `[x, y]` | 目标中心位置 |
| `ellipse` | `[x, y, a, b, angle]` | 中心位置、长半轴、短半轴、旋转角 |

当前模型通常输出归一化坐标；UI 会结合输入分辨率和生效 ROI 映射回像素位置。椭圆的 `a`、`b` 是归一化半轴，`angle` 使用弧度，绘制时转换为角度。

Windows UI 通过本机 ZeroMQ 调用独立推理进程。安装版启动冻结后的 `backend_runtime/UI_Event_Backend.exe`；源码模式启动独立的 Windows 推理 Python。两者均使用 ONNX Runtime CUDA 和项目自定义算子完成 EventMamba 推理。

### RAW 录制

录制仅对实时相机开放，离线文件回放时不可录制。文件名格式为：

```text
recording_YYYYMMDD_HHMMSS.raw
```

- 源码模式默认写入项目的 `record/` 目录。
- 安装版默认写入 `%LOCALAPPDATA%\UI_Event\record`。
- 手动结束录制后，运行日志显示实际保存路径。同一秒内再次录制会追加编号，保留已有文件。

卸载程序不会删除用户录制文件和日志。

## Windows 推理资产

中心点模型继续使用 `artifacts/eventmamba_center.onnx` 和
`native/selective_scan_ort/bin/eventmamba_selective_scan.dll`。
椭圆预测已部署六个 Pointnet-eye 代表模型：

| 模型 | `artifacts/` 下的 ONNX 文件 |
| --- | --- |
| PointNet 直接回归 | `pointnet_direct.onnx` |
| PointNet VSA Basic | `pointnet_vsa.onnx` |
| PointNet++ 球邻域 VSA Basic | `pointnet2_ball_vsa.onnx` |
| PointNet++ KNN 直接回归 | `pointnet2_knn_direct.onnx` |
| PointNet++ KNN VSA Complete | `pointnet2_knn_complete.onnx` |
| PointNet++ Anchor + Fused VSA | `pointnet2_fused_vsa.onnx` |

界面、模型脚本 `.py`、权重 `.pth` 和 ONNX 使用同一名称，完整路径及训练来源见 [模型对应表](artifacts/models.md)。

在“模型管理”的已部署模型列表选择模型，界面会同步预测模式，再点击“启动推理”。更换模型时先停止推理。

新 ONNX 内置训练矩阵、Basic/Complete 编码方式、Bessel 尺度、输入格式和权重 SHA-256。
直接回归模型无需解码。新椭圆模型使用标准 ONNX 算子，支持 CUDA 或 CPU。
PointNet++ 的三级 FPS 在 CPU 生成，保留训练脚本的采样顺序。

模型代码在 `backend/models/pointnet/`；IOU-best 权重、`args.json`、VSA 矩阵和训练脚本快照在 `checkpoint/<model>/`。
WSL 椭圆后端根据 `args.json` 创建模型并严格加载参数。旧 EventMamba v3 和 RandLA 椭圆版本已移除。

`artifacts/manifest.json` 记录资产大小和 SHA-256。发布版携带六个椭圆模型及 `pointnet_models.json` 目录。
详细部署与验证说明见 [PointNet 部署说明](docs/pointnet_deployment.md)。

## 环境变量

Windows 是默认推理运行时，通常不需要设置第一项：

```text
EVENTMAMBA_INFERENCE_RUNTIME=windows
EVENTMAMBA_WINDOWS_PYTHON=.venv-onnx-win/Scripts/python.exe
EVENTMAMBA_WINDOWS_BACKEND_EXECUTABLE=backend_runtime/UI_Event_Backend.exe
EVENTMAMBA_CENTER_ONNX_MODEL=artifacts/eventmamba_center.onnx
EVENTMAMBA_ELLIPSE_ONNX_MODEL=artifacts/pointnet2_fused_vsa.onnx
EVENTMAMBA_SELECTIVE_SCAN_DLL=native/selective_scan_ort/bin/eventmamba_selective_scan.dll
EVENTMAMBA_BACKEND_READY_TIMEOUT_S=180
METAVISION_SDK_PATH=E:\Metavision\Prophesee
```

源码兼容的 WSL 后端可使用：

```text
EVENTMAMBA_INFERENCE_RUNTIME=wsl
EVENTMAMBA_WSL_DISTRO=EventMamba_mini
EVENTMAMBA_LINUX_PYTHON=/opt/miniconda3/envs/eventmamba/bin/python
```

PowerShell 中可按下面方式启动源码 UI，使模型选择器接受 `.pth` 权重：

```powershell
$env:EVENTMAMBA_INFERENCE_RUNTIME = "wsl"
$env:EVENTMAMBA_WSL_DISTRO = "EventMamba_mini"
& .\.qtcreator\Pythonvenv\Scripts\python.exe main.py
```

UI 与推理后端使用 `eventmamba/v1` 协议：控制消息为受限 JSON，事件数据为固定 `(1024, 3)` little-endian `float32` 二进制帧。更新协议后必须同时替换 UI 与后端，不能混用新旧可执行文件。

## 构建 Windows 发布版

构建便携目录：

```powershell
.\scripts\build_installer.ps1 -Clean -SkipInstaller
```

构建可直接复制到另一台电脑的便携 ZIP：

```powershell
.\scripts\build_installer.ps1 -Clean -SkipInstaller -PortableArchive
```

构建安装程序：

```powershell
.\scripts\build_installer.ps1 -Clean
```

安装包输出为 `installer/UI_Event_Setup.exe`；便携 ZIP 输出为
`installer/UI_Event-<version>-windows-x64-portable.zip`，并在构建结束时打印
SHA-256。完整依赖、目录结构、资产验证和干净电脑验收项目见
[PACKAGING.md](docs/PACKAGING.md)。

## 常见问题

- **无法识别实时相机：**检查设备驱动、USB 连接和 Metavision HAL 插件，并查看界面日志。
- **无法打开 AEDAT4：**确认当前 UI 环境已安装 `dv_processing`。
- **推理服务无法启动：**检查 GPU/驱动、两个 ONNX 模型、椭圆矩阵和自定义算子 DLL 是否齐全且来自同一构建版本。
- **模型已启动但没有预测：**确认回放或相机正在产生事件，ROI 内事件数量足够，并检查去噪是否过强。
- **H5 停止稍有延迟：**回放计时等待可以立即唤醒，但已经进入 h5py 的单次数据集读取需要在当前小批次结束后退出。
- **中文显示乱码：**源码和文档使用 UTF-8；PowerShell 可使用 `Get-Content -Encoding UTF8` 查看。

应用日志位于 `%LOCALAPPDATA%\UI_Event`：`ui.log` 使用大小轮转，未处理异常会
追加到 `crash.log`，推理子进程输出写入 `eventmamba_backend.log`。需要在诊断或
自动化环境中调整全部日志目录时，可以设置 `UI_EVENT_LOG_DIR`。

默认只在画面上显示预测结果，保留设备状态和异常提示。需要性能诊断时，在启动前
设置 `UI_EVENT_PERFORMANCE=1`，即可记录预测坐标和每 5 秒一次的性能摘要。
`tools/soak_ui_replay.py` 自动启用诊断。单独使用 `--benchmark-repeats` 测试
已启动的打包后端时，需要在启动后端前设置同一变量。

推理载荷线程会根据窗口积压、窗口年龄、到达间隔和近期处理耗时自适应合并旧
窗口；处理能力充足时保持 FIFO，落后时只构建最新窗口，以减少无效 CPU 开销和
预测延迟。开发环境可单独运行 `python tools/benchmark_hot_paths.py --check` 检查
载荷构建、窗口切片和队列合并热路径的性能预算；完整 `scripts/check.ps1` 和 CI
也会执行相同的回归基准。

## 开发者概览

- `app/`：PyQt6 界面、用户操作、状态显示和预测叠加；`MainWindow` 只负责装配与顶层 Qt 事件，布局、视口、相机/回放、推理和关闭流程由独立组件负责。行为组件通过显式端口接收所需控制器、控件和回调，不持有整个窗口对象。
- `backend/`：输入源、事件管线、回放、录制、推理服务和通信协议。
- `artifacts/`：正式 ONNX/矩阵资产及本地实验产物。
- `native/selective_scan_ort/`：Windows ONNX Runtime 自定义算子。
- `scripts/`：安装、运行和打包脚本。
- `tools/`：模型转换、等价验证、性能测试和诊断工具。
- `tests/`：协议、输入源、播放、推理、UI 状态和打包逻辑测试。
- `docs/`：专题说明、模型部署、项目流程图和历史开发记录。

相机、回放和推理服务共用线程安全的生命周期状态机：`stopped → starting → running → stopping → stopped`，异常统一进入 `failed`，并拒绝跳过启动或停止阶段的非法转换。应用关闭由阶段协调器按“UI/Qt 资源 → 推理后端 → 窗口退出”的顺序执行；失败时保留已完成阶段，用户重试关闭不会重复释放已有资源。推理服务使用 nonce/PID 标识每次后端实例，WSL 停止流程只处理经过命令行 nonce 验证的 PID，不会扫描或广域终止其他任务。切源、Seek 和重启通过请求代际隔离旧画面与旧响应。

## 文档导航

- [CHANGELOG.md](CHANGELOG.md)：正式版本与当前未发布改动。
- [VERSION.md](docs/VERSION.md)：早期内部开发快照历史，不代表正式版本号。
- [PACKAGING.md](docs/PACKAGING.md)：Windows 打包、安装和发布验收。
- [METAVISION_DENOISE.md](docs/METAVISION_DENOISE.md)：去噪算法、阈值和调参建议。
- [ONNX_FEASIBILITY.md](docs/ONNX_FEASIBILITY.md)：历史 EventMamba ONNX/CUDA 转换验证记录。
- [PROJECT_FLOWCHART.md](docs/PROJECT_FLOWCHART.md)：界面、事件处理、推理和关闭流程。
- [PointNet 部署说明](docs/pointnet_deployment.md)：当前椭圆模型、权重与部署验证。
- [native/selective_scan_ort/README.md](native/selective_scan_ort/README.md)：自定义算子约束与组件开发。

## 当前验证与已知限制

- 完整自动化测试套件通过。
- Windows 原生推理只验证了 NVIDIA/CUDA 路径，没有完整验证 CPU 回退。
- 原生 DLL 当前构建目标为 CUDA 架构 7.5 和 8.6，其他 NVIDIA 架构需要额外验证或重新编译。
- 发布 UI 固定使用 CPython 3.8 ABI；Windows 推理源码和依赖只由独立的 CPython 3.13 后端加载。
- H5/AEDAT4 属兼容输入；新格式或非标准字段布局应先做打开和时间轴验证。
