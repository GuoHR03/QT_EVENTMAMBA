# UI_Event 项目功能与实现报告

- 生成日期：2026-11-23
- 代码基线：`main` 分支本地工作区（含未提交的健壮性修复与精简改动）
- 适用读者：需要了解系统全貌、接手维护或做二次开发的工程师

---

## 目录

1. [项目定位与运行形态](#1-项目定位与运行形态)
2. [总体架构](#2-总体架构)
3. [功能总览](#3-功能总览)
4. [启动与装配](#4-启动与装配)
5. [输入源与事件采集](#5-输入源与事件采集)
6. [事件管线：ROI、去噪与切窗](#6-事件管线roi去噪与切窗)
7. [画面渲染与显示投递](#7-画面渲染与显示投递)
8. [离线回放：进度、Seek 与倍速](#8-离线回放进度seek-与倍速)
9. [RAW 录制](#9-raw-录制)
10. [推理服务生命周期](#10-推理服务生命周期)
11. [推理传输协议与网络线程](#11-推理传输协议与网络线程)
12. [推理后端与模型实现](#12-推理后端与模型实现)
13. [推理载荷构建与自适应合并](#13-推理载荷构建与自适应合并)
14. [预测结果解析与叠加显示](#14-预测结果解析与叠加显示)
15. [模型管理与模式联动](#15-模型管理与模式联动)
16. [设置、状态显示与持久化](#16-设置状态显示与持久化)
17. [日志、性能指标与异常报告](#17-日志性能指标与异常报告)
18. [关闭流程与资源释放](#18-关闭流程与资源释放)
19. [线程模型与生命周期状态机](#19-线程模型与生命周期状态机)
20. [模型资产与数据契约](#20-模型资产与数据契约)
21. [工程保障：测试、检查与打包](#21-工程保障测试检查与打包)
22. [配置参考](#22-配置参考)
23. [已知限制](#23-已知限制)
24. [代码地图](#24-代码地图)

---

## 1. 项目定位与运行形态

UI_Event 是一个基于 PyQt6 的**事件相机可视化与 EventMamba / PointNet 推理工具**。

它支持两类输入：

- 实时 Metavision 相机：预览、录制、硬件 ROI、实时推理。
- 离线事件文件：RAW、H5/HDF5、AEDAT4，支持进度、拖拽 Seek、倍速、软件 ROI 和推理。

推理在独立进程中执行，通过本机 ZeroMQ 通信。正式运行链路以 **Windows 原生 ONNX Runtime CUDA** 为主；WSL/PyTorch 后端作为源码兼容与结果对照保留。

项目同时使用两个 Python 版本、三个隔离环境：

| 环境 | Python | 职责 |
| --- | --- | --- |
| `.qtcreator/Pythonvenv` | 3.8.20 | UI、Metavision、UI 发布构建 |
| `.venv-onnx-win` | 3.13.5 | Windows ONNX/CUDA 推理与后端发布构建 |
| `.venv-dev` | 3.13.5 | pytest、mypy、开发期检查（不参与发布） |

精确依赖记录在 `runtime-contract.json`，发布前由 `tools/validate_runtime_contract.py` 强制校验，禁止混用解释器。

---

## 2. 总体架构

### 2.1 进程与线程

```mermaid
flowchart TB
    subgraph UI["UI 进程 · CPython 3.8"]
        MW["MainWindow<br/>装配 + Qt 事件"]
        CO["行为协调器<br/>CameraUi / InferenceOperation / SettingsUi / ModelSelection"]
        CTRL["AppController<br/>UI 控制门面"]
        API["BackendAPI<br/>后端统一入口"]
        VP["EventViewportPresenter<br/>画面 + 叠加"]
        CAMQ["CameraThread (QThread)<br/>采集 / 回放"]
        NET["NetworkThread (QThread)<br/>ZMQ REQ"]
        PAY["InferencePayloadWorker<br/>载荷线程"]
    end

    subgraph BE["推理进程 · CPython 3.13"]
        PROC["BackendProcess<br/>子进程管理"]
        ENTRY["windows_backend.py / linux_backend.py"]
        SRV["ZmqInferenceServer (REP)"]
        PRED["PredictorRegistry<br/>ONNX Runtime CUDA"]
    end

    MW --> CO --> CTRL --> API
    API --> CAMQ
    CAMQ -->|"最新帧"| VP
    CAMQ -->|"20 ms 事件窗口"| PAY --> NET
    NET <-->|"eventmamba/v1"| SRV --> PRED
    NET -->|"预测结果"| VP
    API --> PROC --> ENTRY --> SRV
```

关键点：

- **UI 进程不直接加载 PyTorch 或 CUDA 推理库**，避免 3.8 环境与模型运行时耦合。
- 相机采集、网络请求、推理载荷构建都在独立线程，UI 线程只做绘制与状态更新。
- 推理进程由 `BackendProcess` 启动，READY 握手完成后，才由 UI 线程启动网络线程。

### 2.2 数据流

事件数据从输入源进入 `EventPipeline` 后**分岔**为两条线路：

1. **显示线路**：按显示 FPS 切分为显示帧 → 渲染成图像 → 合并投递到 UI → 叠加预测。
2. **推理线路**：按 20 ms 时间窗切分为 `(1024, 3)` 事件载荷 → 工作线程 → ZMQ → 推理进程 → 预测回包。

两条线路在 `EventViewportPresenter` 汇合：以**事件时间戳**而不是到达顺序匹配预测与画面。

---

## 3. 功能总览

| 功能 | 用户可见行为 | 主要实现位置 |
| --- | --- | --- |
| 实时相机预览 | 启动/停止相机，状态条与日志反馈 | `backend/camera_service.py`、`backend/Camera.py` |
| 离线回放 | 打开 RAW/H5/AEDAT4，播放、暂停、进度、Seek、倍速 | `backend/event_replay.py`、`backend/playback_coordinator.py` |
| 事件调色板 | Dark / Light / CoolWarm / Gray 实时切换 | `backend/palettes.py`、`backend/frame_renderer.py` |
| 去噪 | Activity / Trail / STC / AntiFlicker，阈值 μs | `backend/noise_filter.py` |
| ROI | 实时硬件 ROI 优先；离线软件 ROI 热更新 | `backend/metavision_source.py`、`backend/event_processing.py` |
| RAW 录制 | 实时相机录制为 `.raw` | `backend/recording.py` |
| 中心点预测 | center 模式输出 `[x, y]` | `backend/eventmamba_predictors.py`、`backend/windows_onnx_predictor.py` |
| 椭圆预测 | ellipse 模式输出 `[x, y, a, b, angle]` | `backend/pointnet_predictors.py`、`backend/ellipse_decoder.py` |
| 预测叠加 | 按时间戳匹配并绘制 | `app/prediction_overlay.py`、`app/event_viewport_presenter.py` |
| 模型管理 | 自动发现模型、模式联动、每模式记忆 | `app/model_catalog.py`、`app/model_selection_coordinator.py` |
| 设置持久化 | 窗口几何、面板、调色板、FPS、倍速、模式、去噪 | `app/preferences.py`、`app/settings.py` |
| 推理服务控制 | 启动 / 停止 / 重启 / 重载模型 | `backend/inference_service.py`、`app/inference_operation_coordinator.py` |
| 性能观测 | 诊断模式下每 5 秒输出 p95 性能摘要 | `app/performance_metrics.py` |
| 有序关闭 | 阶段化、可重试的资源释放 | `app/shutdown_coordinator.py` |

---

## 4. 启动与装配

**入口链路**：`main.py` → `app/bootstrap.py` → `app/widget.py::MainWindow`。

### 4.1 引导阶段

`app/bootstrap.py` 负责：

- `configure_runtime()`：设置 Qt 插件路径、Metavision SDK/DLL 搜索路径、无控制台运行时的日志目录。
- `runtime_dirs()`：解析源码模式与冻结（PyInstaller）模式的资产目录差异。
- 只做环境准备，不创建业务对象，便于测试替换。

### 4.2 MainWindow 装配

`MainWindow` 只负责**装配**和顶层 Qt 事件，具体行为拆给组件：

1. `MainWindowLayoutMixin`（`app/main_window_layout.py`）动态创建全部控件与布局。
2. 创建 `AppController`，再创建 `MainViewState(self)`。
3. 创建 `ModelSelectionCoordinator` 并调用 `_configure_inference_runtime_ui()` 填充模型下拉框。
4. 创建预测状态、回放进度、性能指标、日志限流等纯逻辑对象。
5. `_connect_signals()` 统一连接按钮、滑块、下拉框与后端信号。
6. `_init_view_state()` 把控件初始化到“未运行”状态，启动 1 秒推理健康检查定时器。

**端口化设计**：`app/controller_ports.py` 定义 `Protocol`，例如 `CameraController`、`SettingsController`、`InferenceController`。协调器只声明自己用到的能力，因此：

- 生产环境传入真实的 `AppController` / 控件；
- 测试传入轻量替身，不需要构造完整窗口。

装配顺序如下图所示：

```mermaid
flowchart TD
    A["main.py"] --> B["bootstrap.configure_runtime()<br/>Qt 插件 · Metavision · DLL · 日志目录"]
    B --> C["构造 MainWindow"]
    C --> D["MainWindowLayoutMixin<br/>创建控件与布局"]
    D --> E["AppController<br/>BackendAPI 门面"]
    E --> F["MainViewState<br/>控件状态适配器"]
    F --> G["ModelSelectionCoordinator<br/>填充已部署模型"]
    G --> H["_connect_signals()<br/>按钮 / 滑块 / 后端信号"]
    H --> I["_init_view_state()<br/>未运行状态 + 健康检查定时器"]
    I --> J["进入 Qt 事件循环"]
```

---

## 5. 输入源与事件采集

### 5.1 输入源工厂

`backend/source_factory.py` 根据路径或源类型创建：

| 输入 | 实现 | 读取方式 |
| --- | --- | --- |
| 实时相机 | `backend/metavision_source.py` | Metavision SDK 事件回调 |
| RAW | 同上（离线读取） | Metavision raw reader |
| H5/HDF5 | `backend/h5_source.py` | `h5py` 数据集，自动识别字段 |
| AEDAT4 | `backend/aedat4_source.py` | `dv_processing` 批次读取 |

`backend/source_metadata.py` 负责轻量元数据：源类型判断、AEDAT4 分辨率、时间范围；时长查询由 `SourceMetadataService` 在后台执行并缓存，避免阻塞 UI。

### 5.2 采集线程

`backend/camera_service.py` 管理采集生命周期：

- 创建/停止 `CameraThread`（`backend/Camera.py`）。
- 成功启动后按输入类型选择运行循环：实时/RAW/AEDAT4/H5。
- 对外暴露 `start/stop/restart/apply_config/start_recording/stop_recording`。
- 通过 Qt 信号向 UI 发送状态、源就绪尺寸、录制状态与结束事件。

`backend/camera_source_runner.py` 把“运行一个源”和“关闭一个源”的公共逻辑抽出来，统一处理线程停止、信号断连与异常回收。

启动采集的完整链路：

```mermaid
flowchart TD
    U["用户：实时相机 / 选择事件文件"] --> C["CameraUiCoordinator"]
    C --> AC["AppController.start_camera()"]
    AC --> API["BackendAPI.start_camera()"]
    API --> CS["CameraService<br/>生命周期 starting"]
    CS --> T["CameraThread（QThread）"]
    T --> S{"输入源类型"}
    S -->|实时| M["Metavision 事件回调<br/>硬件 ROI 优先"]
    S -->|RAW| R["RAW reader<br/>按事件时间戳回放"]
    S -->|H5| H5["h5py 数据集读取"]
    S -->|AEDAT4| A4["dv_processing 批次读取"]
    M --> P["EventPipeline"]
    R --> P
    H5 --> P
    A4 --> P
    CS -->|source_ready 尺寸| UI["UI 更新状态与按钮"]
    CS -->|failed| ERR["状态条 + 日志 + 错误提示"]
```

### 5.3 实时相机的硬件 ROI

`backend/metavision_source.py::apply_hardware_roi` 尝试向设备写入 ROI 属性；成功则只读取 ROI 内事件，失败或无该能力时回退为整幅采集 + 软件 ROI。UI 侧不区分两者，只以“生效 ROI”显示。

---

## 6. 事件管线：ROI、去噪与切窗

`backend/event_pipeline.py` 是核心分岔点，处理顺序固定：

```mermaid
flowchart TD
    E["事件批次"] --> ROI["ROI 过滤<br/>normalize_roi / filter_events_by_roi"]
    ROI --> NF["去噪<br/>Activity / Trail / STC / AntiFlicker"]
    NF --> SL["EventWindowSlicer"]
    SL -->|显示窗口| FR["FrameRenderer<br/>调色板着色"]
    SL -->|20 ms 窗口| IP["InferencePayloadProcessor<br/>抽样 1024 条"]
    FR --> MB["LatestFrameMailbox<br/>只保留最新帧"]
    MB --> DISP["UI 绘制 + 预测叠加"]
    IP --> PQ["推理队列<br/>自适应合并旧窗口"]
    PQ --> NET["NetworkThread<br/>ZMQ 请求"]
```

### 6.1 ROI 过滤

- 统一使用 `(x, y, width, height)`，原点左上，宽高必须为正。
- `normalize_roi()` 负责校验与归一化；`filter_events_by_roi()` 做 NumPy 掩码过滤。
- UI 应用设置前会检查 ROI 与当前图像是否有交集，无交集直接拒绝。

### 6.2 去噪

`backend/noise_filter.py::NoiseFilterPipeline`：

- 懒加载 `metavision_sdk_cv`，缺库时降级为“直通 + 一次性告警”，不阻塞预览。
- 四种算法分别构造：`ActivityNoiseFilterAlgorithm`、`TrailFilterAlgorithm`、`SpatioTemporalContrastAlgorithm`、`AntiFlickerAlgorithm`。
- 阈值单位微秒；`update_settings()` 在参数变化时重建算法，失败会回滚到上一份快照。
- `apply()` 异常时只告警一次并返回原始事件，保证显示不断流。
- 提供 `snapshot_state / restore_state / configuration_transaction`，供回放协调器在热更新配置失败时回滚。

### 6.3 显示帧切分

`EventWindowSlicer` 按事件时间戳（微秒）累加窗口：

- 窗口边界对齐到 `frame_interval_us`，不按到达时间切分，因此回放倍速不会改变帧内容。
- 当出现时间空洞时，会跳过空的窗口边界，不产生无意义空帧。
- 每个显示窗口产出一份事件数组与起止时间戳，交给渲染器。

### 6.4 推理窗口

- 固定 20 ms 事件窗口，条数固定 1024（不足时由载荷处理器补齐/重采样）。
- 每条样本为 `(x, y, t)` 的 float32，最终在传输层转为 `(1024, 3)` little-endian 二进制。
- 推理窗口与显示帧窗口**相互独立**：改显示 FPS 不会改变推理频率与内容。

---

## 7. 画面渲染与显示投递

### 7.1 渲染

| 场景 | 实现 |
| --- | --- |
| 实时/RAW（Metavision 后端） | `backend/renderer_factory.py` 创建 Metavision 渲染器 |
| H5/AEDAT4/通用帧 | `backend/frame_renderer.py` / `event_frame_renderer.py`，NumPy 累积成图 |

调色板由 `backend/palettes.py` 提供：Dark、Light、CoolWarm、Gray。渲染器按累积强度映射颜色，支持正/负极性区分。

### 7.2 显示投递：只保留最新帧

采集线程与 UI 线程之间由 `backend/latest_frame.py::LatestFrameMailbox` 解耦：

- 最多保留**一个待绘制帧**与**一个绘制通知**。
- UI 忙碌时，新帧覆盖尚未绘制的旧帧；正在绘制的帧不受影响。
- 停止、Seek、切换源会递增源代际并清空缓冲，旧源帧直接丢弃。
- 仅诊断模式下，`DisplayDeliveryMetrics` 记录合并次数与投递延迟，供性能统计使用。

`backend/qt_frame_dispatcher.py` 负责在正确的 Qt 线程上排空 mailbox 并发出信号，自身不保留旧帧引用，避免内存增长。

### 7.3 呈现与叠加

`app/event_viewport_presenter.py`：

- 接收帧与时间戳，按视口尺寸等比缩放绘制，处理留白与坐标换算。
- 接收预测结果后调用 `app/prediction_overlay.py` 绘制中心点或椭圆。
- 把“帧时间戳、预测时间戳、生效 ROI、输入分辨率”统一换算到像素坐标。

---

## 8. 离线回放：进度、Seek 与倍速

### 8.1 回放循环

`backend/event_replay.py::run_event_replay_loop`：

1. 从输入源按批次读取事件。
2. 用 `ReplayClock` 依据事件时间戳做真实时间节拍（可被播放倍速缩放）。
3. 把批次送入 `EventPipeline`，产生显示帧与推理窗口。
4. 每帧回调进度；结束或停止时发出结束事件。

`ReplayClock`（`backend/replay_clock.py`）负责：

- `normalize_fps`：把 UI 的 FPS 取值约束到合法范围。
- `frame_interval_us`：由 FPS 推导窗口长度。
- `should_reset_replay_clock`：Seek 或倍速突变时重置计时基准，避免瞬间追赶。
- 通过可中断的等待实现“停止信号可立即唤醒”。

### 8.2 会话与协调

- `backend/playback_session.py`：一次回放的运行上下文（源、管线、队列、停止事件）。
- `backend/playback_coordinator.py`：把“启动新回放 / 热更新配置 / Seek / 停止”串行化。
  - 配置热更新通过 `configuration_transaction()` 在锁内完成，失败回滚。
  - 切换配置需要重建会话时，会先保留队列中的控制消息（CONFIG/STOP），丢弃过期数据帧，避免配置丢失或画面穿越。
  - 停止时会清空队列并唤醒所有等待者，防止线程卡在 `queue.get()`。

### 8.3 进度与 Seek

- `app/playback_progress.py` 是纯逻辑层：`PlaybackProgressState`、`PlaybackSeek`、`format_playback_time_us`。
- 拖拽时 UI 只更新预览值，松开后调用 `controller.seek_playback(fraction)`。
- Seek 会递增请求代际，旧的在途推理结果与旧帧被丢弃。
- RAW 时长优先读取 `.raw.tmp_index`，其次 sidecar / info JSON；H5 由数据集时间范围计算；AEDAT4 由 reader 提供。

Seek 的交互与内部时序：

```mermaid
sequenceDiagram
    participant U as 用户
    participant UI as 进度控件
    participant C as AppController
    participant P as PlaybackCoordinator
    participant S as PlaybackSession
    participant K as ReplayClock
    participant E as EventPipeline
    U->>UI: 拖动进度条
    UI->>C: seek_playback(fraction)
    C->>P: seek
    P->>S: 停止当前会话并递增请求代际
    P->>S: 以目标时间新建回放会话
    S->>K: 重置节拍基准
    S->>E: 继续生产显示帧与推理窗口
    E-->>UI: 新帧（旧代际帧被丢弃）
    Note over P,E: 旧的在途预测因代际不匹配，不会叠加到新画面
```

### 8.4 倍速与显示 FPS 的区别

- **显示 FPS**：决定事件窗口切分和画面刷新节奏。
- **播放倍速**：只改变离线文件的时间推进速度。
- 两者互不影响：倍速 2x 时，同一时间段内产生的显示帧数量不变，只是更早到达。

---

## 9. RAW 录制

`backend/recording.py::RawRecorder`：

- 仅实时相机可录制，离线回放时 UI 禁用录制按钮。
- 通过 Metavision 设备的 `get_i_events_stream().log_raw_data(path)` 写入。
- 文件名 `recording_YYYYMMDD_HHMMSS.raw`；同名时追加 `_001`、`_002` 递增。
- 先以 `open("xb")` 预留文件，启动失败时只删除本次预留的空文件，不碰 SDK 已有输出。
- 源码模式默认写项目 `record/`；冻结模式写 `%LOCALAPPDATA%\UI_Event\record`。
- 录制状态经 `CameraService` 信号回到 UI，按钮与状态条同步。

---

## 10. 推理服务生命周期

### 10.1 状态机

推理服务（`backend/lifecycle.py`）与相机、回放共用同一状态机：

```text
stopped → starting → running → stopping → stopped
                      ↘ failed ↗（任何阶段异常）
```

非法转换会被拒绝（例如 running → starting 必须先 stopping）。

### 10.2 InferenceService

`backend/inference_service.py` 负责：

- 串行化启动/停止/重启操作，避免并发切换。
- 启动顺序：解析运行时配置 → `BackendStartup` 启动子进程 → 等待 READY（带 PID 校验）→ 创建网络线程 → 进入 running。
- 停止顺序：先停网络线程（协作式 join，不嵌套事件循环）→ 再停后端进程。
- 失败清理：记录 `last_error`，保留已完成阶段的句柄以便重试，不重复释放。
- 每次后端实例使用 nonce/PID 标识；WSL 停止只处理命令行 nonce 匹配的 PID。

启动推理的协作时序：

```mermaid
sequenceDiagram
    participant U as 用户
    participant O as InferenceOperationCoordinator
    participant W as InferenceOperationThread
    participant S as InferenceService
    participant B as BackendStartup / BackendProcess
    participant N as NetworkThread
    U->>O: 启动推理
    O->>W: 在后台线程执行
    W->>S: start_backend / start_network
    S->>B: 启动推理子进程
    B-->>S: READY(pid, nonce)
    S->>N: 创建并启动网络线程
    N-->>S: running
    S-->>O: 成功或失败
    O-->>U: 恢复按钮与状态
    Note over S,B: 失败或取消时保留已完成阶段，重试不会重复释放
```

### 10.3 后端进程与启动握手

- `backend/backend_process.py`：封装启动/停止/存活检查/日志尾读。
- `backend/inference_backend_runtime.py`：构造 Windows 或 WSL 启动命令（`BackendLaunch`），解析环境变量、路径与超时。
- `backend/backend_startup.py`：启动进程并绑定 READY 握手，校验 READY 中的 PID 与预期一致，防止误连到旧进程。
- `backend/backend_healthcheck.py`：按超时轮询日志/端口，READY 前可被取消（`StartupCancelledError`）。

### 10.4 UI 侧操作协调

`app/inference_operation_coordinator.py`：

- 用 `InferenceOperationThread`（`app/inference_operation.py`）把阻塞的启动/停止放到后台线程。
- 同一时刻只允许一个推理操作；`busy` 同时覆盖“worker 运行中”和“网络停止待完成”。
- 操作完成后统一恢复按钮、状态与预测开关。
- `InferenceOperationState`（`app/inference_operation_state.py`）集中管理 `worker/close_pending/cleanup_pending` 等标志，避免分散布尔量互相矛盾。

---

## 11. 推理传输协议与网络线程

### 11.1 协议 `eventmamba/v1`

- 传输：本机 ZeroMQ REQ/REP。
- 控制消息：受限 JSON；结果消息：`PREDICTION` / `STATUS` / `ERROR`（`backend/protocol.py`）。
- 事件数据：固定 `(1024, 3)` little-endian `float32` 二进制帧。
- `backend/zmq_protocol.py` 负责消息编码/解码、长度上限与错误类型（`ZmqProtocolError`），并统一 socket 缓冲区限制。
- UI 与后端必须**同版本**更新，协议变更不保证向后兼容。

### 11.2 NetworkThread

`backend/NetworkThread.py`：

- 运行在独立 QThread 中，持有 REQ socket。
- 只保留“最新待发送载荷”，发送前检查请求代际：过期载荷直接丢弃。
- 请求失败时重建 socket 并继续下一次请求，不让单次错误终止线程。
- 通过 `invalidate_generation()` / `resume_generation()` 与切源、Seek、重启隔离旧响应。
- 回包经 `ctx.is_generation_current()` 过滤后再发 Qt 信号，避免旧结果覆盖新画面。

一次推理请求的完整往返：

```mermaid
sequenceDiagram
    participant P as InferencePayloadWorker
    participant N as NetworkThread
    participant Z as ZmqInferenceServer
    participant R as PredictorRegistry
    participant V as EventViewportPresenter
    P->>N: 最新载荷 1024×3 + 代际
    N->>N: 发送前校验代际
    N->>Z: REQ eventmamba/v1
    Z->>R: 选择预测器并执行推理
    R-->>Z: center 或 ellipse 预测值
    Z-->>N: PREDICTION / STATUS / ERROR
    N->>N: is_generation_current?
    N-->>V: prediction 信号（仅当前代际）
    V->>V: 时间戳匹配 + 坐标映射 + 绘制
```

### 11.3 服务端

`backend/inference_server.py::ZmqInferenceServer` 在推理进程中运行：

1. 接收事件载荷与配置。
2. 调用 `InferencePayloadProcessor` / `process_inference_request`。
3. 用 `PredictorRegistry` 选择当前模型对应的预测器。
4. 返回统一格式的预测响应，附带 `inference_ms`、分阶段耗时与执行信息。

`backend/inference_request.py` 负责请求解析与配置校验；`backend/inference_worker_control.py` 提供推理停止消息的入队封装。

---

## 12. 推理后端与模型实现

### 12.1 模型契约

`backend/model_contract.py` 定义 UI、传输与运行时共享的模型能力：

- 模式：`center`、`ellipse`。
- `ModelSpec` 描述输入形状、是否需要 FPS 预计算、解码方式与运行时类型。
- `normalize_model_mode()` 统一模式字符串，非法值被拒绝。

### 12.2 预测器注册

`backend/predictor_registry.py` 按模式/模型注册预测器；`backend/realtime_inference.py` 构建默认注册表。Windows 服务端最终调用：

| 模式 | 实现 |
| --- | --- |
| center | `backend/eventmamba_predictors.py::CenterPredictor` |
| ellipse（Windows） | `backend/windows_onnx_predictor.py` 或 `backend/pointnet_predictors.py` |
| ellipse（WSL） | `backend/pointnet_torch_predictor.py`（按 `args.json` 重建 PyTorch 模型并严格加载） |

### 12.3 PointNet 系列椭圆模型

`backend/models/pointnet/` 下按部署名称提供独立模型定义：

- `pointnet_direct`：直接回归。
- `pointnet_vsa`、`pointnet2_ball_vsa`、`pointnet2_knn_complete`：VSA 编码 + 解码头。
- `pointnet2_knn_direct`：KNN 邻域直接回归。
- `pointnet2_fused_vsa`：Anchor + Fused VSA。

实现细节：

- 三级 FPS 采样在 CPU 上按训练脚本的遍历顺序生成（`backend/pointnet_sampling.py`），保证与训练一致。
- VSA 解码由 `backend/ellipse_decoder.py` 完成：basic / complete 两种编码，结合内置训练矩阵、Bessel 尺度与坐标轴约定还原椭圆。
- 新 ONNX 模型内置矩阵与权重 SHA-256，`backend/pointnet_predictors.py::validate_deployment` 在加载时校验输入形状与编码矩阵，避免错配。
- 直接回归模型无需解码。
- 预测器支持在 provider 不可用时**一次性回退到 CPU**（`_can_retry_on_cpu`），仅在模型加载/运行错误时触发。

### 12.4 Windows 自定义算子

EventMamba 的 selective scan 由 `native/selective_scan_ort/` 下的自定义算子 DLL 提供；`backend/windows_onnx_runtime.py` 在创建会话前准备 CUDA/cuDNN DLL 搜索路径。缺 DLL 或 CUDA 架构不匹配时，推理启动失败并在 UI 与日志中给出具体原因。

---

## 13. 推理载荷构建与自适应合并

### 13.1 载荷处理

`backend/inference_payload.py::InferencePayloadProcessor`：

- 接收 20 ms 事件窗口；窗口内不足 1024 条时**直接丢弃**（不补齐），避免伪造事件。
- 超过 1024 条时随机无放回抽样到 1024 条，并按索引排序保持时间顺序。
- 归一化规则：有 ROI 时在 ROI 内归一化（`cropped=True`），否则按整幅宽高归一化；x、y 映射到 `[0, 1)`，t 线性映射到 `[0, 0.1]`。
- 产出 `msg_type=EVENTS` 载荷（列顺序 `t, x, y`，float32）并附加生效 ROI 与各阶段时间戳；预测器再转置为 `(1, 3, 1024)` 送入模型。
- 构建失败或事件为空时返回 `None`，不阻塞后续窗口。

### 13.2 自适应队列

`backend/adaptive_inference_queue.py` 与 `backend/inference_payload_worker.py`：

- 正常情况保持 FIFO，逐窗口处理。
- 当积压增加（窗口年龄、到达间隔、近期处理耗时超阈值）时，合并旧窗口，只构建最新窗口，降低延迟与无效 CPU 开销。
- 合并只影响推理，不影响显示与录制。

### 13.3 队列语义

`backend/event_processing.py::put_latest` / `replace_oldest_nowait` 统一“保留最新数据”的语义：

- 队列满时优先丢弃最旧的数据帧；
- 但 CONFIG / STOP 等控制消息会被保留并在回填时优先恢复，避免配置丢失。

---

## 14. 预测结果解析与叠加显示

从后端回包到画面叠加的处理链：

```mermaid
flowchart TD
    R["后端结果 dict / 旧版字符串"] --> P["parse_prediction_result<br/>校验 msg_type 与 values"]
    P --> C{"select_prediction_for_frame<br/>时间戳是否在容差内"}
    C -->|是| M["map_prediction_to_pixel<br/>归一化 → 像素 → 视口坐标"]
    C -->|否| N["本帧不绘制"]
    M --> D["draw_prediction<br/>中心点 / 椭圆"]
    D --> Q["QPainter 叠加到事件画面"]
    P --> L["format_prediction_log<br/>日志限流"]
```

### 14.1 解析

`app/prediction_overlay.py::parse_prediction_result`：

- 结构化 dict：读取 `msg_type/values/mode/cropped/effective_roi/inference_ms`。
- 旧版字符串格式：仅在包含旧标记时解析（兼容历史后端）。
- `format_prediction_log()` 生成统一中文日志文本。

### 14.2 时间戳匹配

- `PredictionState`（`app/prediction_state.py`）按时间戳保存最近结果，并按固定间隔淘汰过期样本。
- `select_prediction_for_frame()` 为每个显示帧选取**时间上最接近且在容差内**的预测；没有匹配则不画，避免“预测超前/滞后”地贴到错误画面上。

### 14.3 坐标映射与绘制

`map_prediction_to_pixel()`：

- 归一化坐标 × 输入分辨率 → 原始像素。
- 再按生效 ROI 偏移与视口缩放换算到控件坐标。
- 椭圆角度由弧度转角度，`a/b` 为归一化半轴，乘以对应方向分辨率。

`draw_prediction()` 使用 QPainter 绘制中心点或椭圆，颜色与线宽由主题统一提供。

### 14.4 状态与吞吐

`app/inference_result_presenter.py` 负责把结果、状态与错误分流到叠加层、状态条和日志；`app/ui_log.py::PredictionLogThrottle` 限制同类预测日志频率，防止日志刷屏。

---

## 15. 模型管理与模式联动

### 15.1 模型发现

`app/model_catalog.py`：

- Windows 运行时读取 `artifacts/pointnet_models.json`，并补充 `artifacts/eventmamba_center.onnx` 作为中心点模型。
- WSL 运行时接受 `checkpoint/<model>/` 下的 `.pth` 权重。
- 每条记录包含：名称、显示名、路径、模式、描述。
- 目录缺失或条目损坏时返回“可展示的错误信息”，不影响 UI 启动。

### 15.2 选择与记忆

`app/model_selection_coordinator.py`：

- `populate()` 填充下拉框，首项为占位项。
- `select(index)`：校验当前是否允许切换（推理运行/操作忙碌时拒绝，并恢复下拉框显示），然后设置权重路径、预测模式并应用。
- 每个模式单独记住上次选择；手动选择的自定义权重会以“自定义”条目追加。
- `sync_selected_model()` 在用户手动选择权重文件后，把下拉框与当前权重对齐。
- `align_to_mode()` 在用户切换 center/ellipse 时，自动选择该模式上次使用的模型。

### 15.3 UI 联动

- 选择模型会同步预测模式单选按钮。
- 切换模式时，如果推理已运行，会提示先停止或自动重启（由设置协调器决定）。
- 推理运行期间禁用模型下拉框与选择权重按钮，避免运行中换模型。

---

## 16. 设置、状态显示与持久化

### 16.1 设置项

`app/settings.py::AppSettings` 保存：

- 预测模式（center / ellipse）
- ROI
- 去噪类型与阈值
- 调色板、显示 FPS、播放倍速
- 输入文件路径

`app/settings_ui_coordinator.py`：

- 读取控件值 → 校验 ROI → 计算“是否改变了 ROI/模式”。
- 调用 `controller.apply_settings(...)` 应用到后端。
- 应用失败时把控件恢复为“上次生效值”（`SettingsEditor` 抽象出控件读写，便于测试）。
- `apply()` 成功后才更新“已生效快照”。

### 16.2 显示状态

`app/view_state.py::MainViewState` 是**纯 UI 状态适配器**：

- `set_camera_running/stopped/failed`：更新按钮可用性、录制按钮、状态标签。
- `set_model_starting/running/stopping/stopped/error`：更新模型按钮、模型下拉框、预测开关。
- `set_source_status()`：显示当前输入源名称。
- `set_weight_file()`：显示权重文件名与完整路径提示。

所有方法只操作控件，不访问后端，保证状态变化可测试、可预测。

### 16.3 持久化

`app/preferences.py::PreferenceStore` 基于 `QSettings`：

- 保存窗口几何、设置面板展开状态、调色板、FPS、倍速、预测模式、去噪参数、最近目录。
- **不恢复** ROI、相机运行状态与推理启动状态，避免重启后自动连接硬件。
- 每个 getter 都有默认值与类型收敛，损坏的配置不会导致启动失败。

---

## 17. 日志、性能指标与异常报告

### 17.1 日志

`app/logging_config.py`：

- 日志目录默认 `%LOCALAPPDATA%\UI_Event`，可用 `UI_EVENT_LOG_DIR` 覆盖。
- `ui.log` 使用大小轮转。
- 未捕获异常追加到 `crash.log`，并安装 `sys.excepthook`。
- 推理子进程输出独立写入 `eventmamba_backend.log`。

`app/log_formatter.py` 把模式、ROI、去噪设置与后端消息格式化为统一中文文本。

### 17.2 性能指标

默认关闭预测日志与模型性能统计。启用 `UI_EVENT_PERFORMANCE=1` 后，`app/performance_metrics.py::PerformanceMetrics` 每 5 秒最多输出一条 `[Performance]` 摘要：

- UI 实际显示 FPS、预测吞吐。
- UI 延迟、推理载荷构建、队列等待、ZMQ、ONNX 推理、端到端延迟的 p95。
- 无画面/无预测时不输出，避免空日志。

诊断模式下，显示投递延迟单独写入 `[Display delivery]` 日志。

### 17.3 界面状态条

状态条分“相机/回放”“模型”两个目标，状态值为 `starting/running/stopping/stopped/failed`，由 `MainViewState` 统一驱动；`app/ui_status.py` 负责输入源显示名。

---

## 18. 关闭流程与资源释放

`app/shutdown_coordinator.py::ApplicationShutdownCoordinator` 把关闭拆成有序阶段：

```text
UI/Qt 资源（相机线程、网络线程、定时器）
        ↓
推理后端进程（验证 PID/nonce 后停止）
        ↓
窗口退出
```

关闭流程与重试路径：

```mermaid
flowchart TD
    A["closeEvent"] --> B{"有推理操作在途?"}
    B -->|是| C["挂起关闭请求<br/>操作结束后自动继续"]
    B -->|否| D["停止相机线程<br/>异步 join"]
    D --> E["停止网络线程<br/>异步 join"]
    E --> F["close_ui_resources<br/>标记 UI 阶段完成"]
    F --> G{"后端进程仍在运行?"}
    G -->|是| H["校验 PID / nonce 后停止"]
    G -->|否| I["跳过"]
    H --> J["close_backend_resources"]
    I --> J
    J --> K["accept 退出并销毁 Qt 对象"]
    D -.失败.-> X["记录阶段错误<br/>下次 closeEvent 从该阶段重试"]
    E -.失败.-> X
    H -.失败.-> X
```

特性：

- 每个阶段完成后记录，重试关闭时不重复释放。
- 阶段失败保留错误信息，下次 `begin()` 从该阶段继续。
- 关闭期间拒绝新的推理/相机操作，`close_pending` 标志防止重入。
- 相机/网络停止通过 `AsyncThreadJoin`（`backend/qt_thread_join.py`）与 `wait_for_thread`（`backend/qt_thread_wait.py`）协作式等待，不嵌套 Qt 事件循环。

`MainWindow.closeEvent` 的处理顺序：

1. 首次收到关闭请求 → 进入关闭流程，禁用界面、停止健康检查定时器。
2. 若有推理操作在途 → 挂起关闭请求，等操作完成后自动继续。
3. 相机异步停止完成 → 网络异步停止完成 → 执行 `close_ui_resources()` → `close_backend_resources()`。
4. 所有阶段完成后再真正 `accept()` 退出；销毁 Qt 对象后不再访问。

---

## 19. 线程模型与生命周期状态机

### 19.1 线程职责

| 线程 | 职责 | 关键约束 |
| --- | --- | --- |
| UI 主线程 | 控件、绘制、状态、操作调度 | 不做阻塞 IO；耗时操作交给工作线程 |
| `CameraThread` | 读取相机/文件、切窗、渲染 | 通过 mailbox 只把最新帧给 UI |
| `NetworkThread` | ZMQ 请求/响应 | 只保留最新载荷；按代际丢弃过期响应 |
| 推理载荷线程 | 构建 1024×3 载荷 | 积压时合并旧窗口 |
| 推理操作线程 | 阻塞式启停后端 | 全应用同一时刻仅一个 |

### 19.2 生命周期

`backend/lifecycle.py::LifecycleStateMachine`：

- 线程安全（锁保护），供相机、回放、推理服务共用。
- 显式校验合法转换，拒绝跳过启动或停止阶段。
- 失败统一进入 `failed`，错误信息随状态一起保存。
- `STATE_ERROR` 作为 `STATE_FAILED` 的兼容别名保留。

状态转换关系：

```mermaid
stateDiagram-v2
    [*] --> stopped
    stopped --> starting: start
    starting --> running: ready
    starting --> failed: error / cancel
    running --> stopping: stop
    stopping --> stopped: joined
    stopping --> failed: timeout
    failed --> starting: retry
    failed --> stopped: reset
```

### 19.3 代际（generation）隔离

- 切源、Seek、重启都会递增请求代际。
- 显示侧：旧代际的帧直接丢弃。
- 推理侧：发送前检查载荷代际，回包前检查 `is_generation_current`。
- 效果：新画面不会收到旧时间点的预测，旧预测也不会覆盖新画面。

---

## 20. 模型资产与数据契约

### 20.1 资产清单

| 资产 | 位置 | 说明 |
| --- | --- | --- |
| 中心点 ONNX | `artifacts/eventmamba_center.onnx` | EventMamba center |
| 椭圆 ONNX ×6 | `artifacts/pointnet*.onnx` | PointNet 系列 |
| 模型目录 | `artifacts/pointnet_models.json` | UI 下拉框数据源 |
| 矩阵/权重元数据 | 内置于 ONNX | 训练矩阵、Bessel、SHA-256 |
| 自定义算子 | `native/selective_scan_ort/bin/*.dll` | selective scan |
| 资产清单 | `artifacts/manifest.json` | 大小与 SHA-256 |

### 20.2 推理输入/输出契约

- 输入：`events: float32[1, 3, 1024]`；部分模型额外需要 `fps_starts` / FPS 预计算输入。
- 输出：
  - center：`[x, y]`（归一化）。
  - ellipse：`[x, y, a, b, angle]`（归一化 + 弧度）。
- 结果统一经 `make_prediction_response()` 包装，附带耗时与执行信息。

### 20.3 版本约束

- UI 与推理后端必须同版本部署，协议或模型契约变更需同时更新。
- 模型文件、矩阵、权重与 `.py` 训练脚本同名对应，完整映射见 `artifacts/models.md`。

---

## 21. 工程保障：测试、检查与打包

### 21.1 测试

- 755 个 pytest 用例，覆盖协议、输入源、回放、推理、UI 状态、关闭流程与打包逻辑。
- 测试默认要求真实 PyQt6；仅在纯逻辑诊断时可设置 `UI_EVENT_ALLOW_QT_STUBS=1` 使用桩。
- 测试依赖契约位于 `requirements/test-py313.txt`，本地与 CI 共用。

### 21.2 统一检查

`scripts/check.ps1` 一次执行：

1. 解释器与虚拟环境校验（拒绝全局 Python）。
2. pytest 全量测试。
3. mypy 类型检查。
4. PowerShell 语法检查。
5. 两个正式运行时契约校验。
6. 源码文本/资产清单校验。
7. 热路径性能回归基准（`tools/benchmark_hot_paths.py --check`）。
8. 真实 MainWindow 离屏构造/关闭冒烟。

公共 PowerShell 函数集中在 `scripts/common.ps1`，由 `check.ps1`、`setup_dev.ps1`、`build_installer.ps1` 共享。

### 21.3 CI

GitHub Actions 运行两组无硬件检查：

- Python 3.13.5：依赖契约、真实 PyQt6、pytest、mypy、PowerShell 语法。
- Python 3.8.20：UI 运行时契约、Metavision 扩展、渲染与去噪组件、MainWindow 离屏冒烟。

真实相机、GPU、自定义算子与安装包由本机发布流程验收。

### 21.4 打包

`scripts/build_installer.ps1`：

- 校验运行时契约、模型资产与许可证。
- 用 PyInstaller 分别构建 UI（3.8）与后端（3.13）。
- 组装 `dist/UI_Event/`，包含 `_internal/`、`backend_runtime/`、`artifacts/`、`metavision/`、`native/`。
- 可选生成便携 ZIP 或 Inno Setup 安装包，并输出 SHA-256。

---

## 22. 配置参考

常用环境变量：

| 变量 | 作用 |
| --- | --- |
| `EVENTMAMBA_INFERENCE_RUNTIME` | `windows`（默认）或 `wsl` |
| `EVENTMAMBA_WINDOWS_PYTHON` | 源码模式下的后端解释器 |
| `EVENTMAMBA_WINDOWS_BACKEND_EXECUTABLE` | 冻结后的后端可执行文件 |
| `EVENTMAMBA_CENTER_ONNX_MODEL` | 中心点模型路径 |
| `EVENTMAMBA_ELLIPSE_ONNX_MODEL` | 默认椭圆模型路径 |
| `EVENTMAMBA_SELECTIVE_SCAN_DLL` | 自定义算子 DLL |
| `EVENTMAMBA_BACKEND_READY_TIMEOUT_S` | READY 等待超时 |
| `EVENTMAMBA_WSL_DISTRO` / `EVENTMAMBA_LINUX_PYTHON` | WSL 兼容后端 |
| `METAVISION_SDK_PATH` | Metavision SDK 根目录 |
| `UI_EVENT_LOG_DIR` | 日志目录覆盖 |

---

## 23. 已知限制

- Windows 原生推理只完整验证了 NVIDIA/CUDA 路径；CPU 回退未经完整验证。
- 自定义 DLL 当前构建目标为 CUDA 架构 7.5 / 8.6，其他架构需重新编译验证。
- H5/AEDAT4 属兼容输入；非标准字段布局需先做打开与时间轴验证。
- H5 正在执行的单次数据集读取需在当前小批次结束后才能退出，停止可能有短暂延迟。
- UI 固定 CPython 3.8 ABI，推理仅由 CPython 3.13 环境加载。
- 源码与文档统一 UTF-8；PowerShell 查看中文请使用 `Get-Content -Encoding UTF8`。

---

## 24. 代码地图

### 24.1 应用层 `app/`

| 文件 | 职责 |
| --- | --- |
| `widget.py` | MainWindow：装配、信号连接、顶层事件、关闭入口 |
| `main_window_layout.py` | 动态布局与控件创建 |
| `bootstrap.py` | 启动环境配置（Qt/Metavision/DLL/日志目录） |
| `controller.py` | UI 控制门面，封装 BackendAPI 与线程等待 |
| `controller_ports.py` | 协调器所需的窄接口 Protocol |
| `camera_ui_coordinator.py` | 相机/录制/源选择/回放交互 |
| `inference_operation_coordinator.py` | 异步推理启停、忙碌状态、失败恢复 |
| `inference_operation.py` | 后台阻塞式推理操作线程 |
| `inference_operation_state.py` | 推理操作标志与名称（无 Qt 依赖） |
| `inference_result_presenter.py` | 结果/状态/错误分流 |
| `settings_ui_coordinator.py` | 设置校验、应用与失败回滚 |
| `model_catalog.py` | 模型发现与排序 |
| `model_selection_coordinator.py` | 模型选择、模式联动、记忆 |
| `view_state.py` | 控件状态适配（纯 UI） |
| `event_viewport_presenter.py` | 帧绘制、缩放、叠加入口 |
| `prediction_overlay.py` | 预测解析、时间匹配、坐标映射、绘制 |
| `prediction_state.py` | 预测样本缓存与淘汰 |
| `playback_progress.py` | 进度/Seek 纯状态逻辑 |
| `performance_metrics.py` | 5 秒性能摘要与 p95 |
| `preferences.py` | QSettings 持久化 |
| `shutdown_coordinator.py` | 阶段化关闭 |
| `logging_config.py` / `log_formatter.py` / `ui_log.py` | 日志、格式化、限流 |
| `theme.py` / `file_dialogs.py` / `display_names.py` / `paths.py` | 主题、对话框、名称与路径 |

### 24.2 后端层 `backend/`

| 分组 | 文件 | 职责 |
| --- | --- | --- |
| 门面 | `api.py` | 对 UI 暴露统一后端 API |
| 采集 | `camera_service.py`、`Camera.py`、`camera_source_runner.py`、`source_factory.py` | 采集生命周期与源选择 |
| 输入 | `metavision_source.py`、`h5_source.py`、`aedat4_source.py`、`source_metadata*.py`、`raw_metadata.py` | 各格式读取与元数据 |
| 管线 | `event_pipeline.py`、`event_processing.py`、`noise_filter.py` | ROI、去噪、切窗 |
| 渲染 | `frame_renderer.py`、`event_frame_renderer.py`、`renderer_factory.py`、`palettes.py` | 帧生成与配色 |
| 投递 | `latest_frame.py`、`qt_frame_dispatcher.py` | 最新帧合并与 Qt 线程投递 |
| 回放 | `event_replay.py`、`playback_coordinator.py`、`playback_session.py`、`replay_clock.py`、`replay_speed.py`、`playback_config.py` | 回放调度、节拍、热更新 |
| 录制 | `recording.py` | RAW 录制 |
| 推理生命周期 | `inference_service.py`、`backend_process.py`、`backend_startup.py`、`backend_healthcheck.py`、`inference_backend_runtime.py`、`inference_runtime.py` | 启停、握手、运行时构造 |
| 推理传输 | `NetworkThread.py`、`zmq_protocol.py`、`protocol.py`、`inference_transport.py` | ZMQ 与消息协议 |
| 推理服务端 | `inference_server.py`、`inference_request.py`、`predictor_registry.py`、`realtime_inference.py` | 请求处理与预测器选择 |
| 模型 | `model_contract.py`、`model_assets.py`、`pointnet_*.py`、`eventmamba_predictors.py`、`windows_onnx_predictor.py`、`ellipse_decoder.py`、`models/` | 模型定义、加载、解码 |
| 载荷 | `inference_payload.py`、`inference_payload_worker.py`、`adaptive_inference_queue.py` | 载荷构建与自适应合并 |
| 线程工具 | `qt_thread_join.py`、`qt_thread_wait.py`、`lifecycle.py` | 协作式 join 与状态机 |
| 进程工具 | `windows_process.py`、`wsl_process.py` | 原生/WSL 子进程 |

### 24.3 其他目录

| 目录 | 内容 |
| --- | --- |
| `artifacts/` | ONNX 模型、模型目录、资产清单 |
| `native/selective_scan_ort/` | CUDA 自定义算子实现与构建 |
| `checkpoint/` | 训练权重、`args.json`、训练脚本快照 |
| `scripts/` | 环境安装、统一检查、发布打包 |
| `tools/` | 模型转换、ONNX 验证、性能与诊断工具 |
| `tests/` | 全量 pytest 用例 |
| `docs/` | 流程图、打包、去噪、模型部署等专题文档 |

---

## 附：阅读建议

1. 先看第 2 章架构图与第 24 章代码地图，建立目录与模块的对应关系。
2. 若要改显示效果：第 6、7 章 + `event_pipeline.py`、`frame_renderer.py`、`event_viewport_presenter.py`。
3. 若要改推理：第 10–14 章 + `inference_service.py`、`NetworkThread.py`、`pointnet_predictors.py`。
4. 若要改 UI 交互：第 15–16 章 + 各 coordinator 与 `view_state.py`。
5. 若要排查关闭/卡死：第 18–19 章 + `shutdown_coordinator.py`、`qt_thread_join.py`、`latest_frame.py`。
