# 智绘地形 GeoRelief

基于 **Kotlin + Jetpack Compose (Material 3 Expressive) + Camera2 + OpenGL ES 2.0 + Flutter Windows Desktop (M3E) + KV-SLAM** 的开源全链路移动地形测绘与实时三维重建套件（**GNU GPL v3.0**）。

手机端融合多星座 GNSS、NMEA/EGM2008 大地水准面高程改正、气压计锚定解耦滤波、静止抗漂移检测与原生 Camera2 测绘相机，支持传统测点走测、定向拍照与 **KV-SLAM 视频 + 15 Hz 遥测同步扫描**；电脑端提供 **Flutter M3E 一键安装包**，将手机采集的测区 ZIP 或手持视频实时重建为高精度真实米制点云、三维网格与高分辨率 DEM。

> 安装包下载：[Releases v1.6.0（Android 正式签名 APK + Windows 一键安装包）](https://github.com/chengxixian/GeoRelief/releases/tag/v1.6.0)
>
> 开源协议：[GNU General Public License v3.0 (GPL-3.0)](LICENSE)

---

## v1.6.0 重大更新：KV-SLAM 手机端采集整合 & GeoRelief Desktop 电脑端工作站

全面整合论文 **[KV-SLAM: Real-Time SLAM via Flexible KV Caching](https://arxiv.org/abs/2612.00050)**，打通「**手机端多传感器 SLAM 扫描采集 → 电脑端一键三维重建与地理配准 → 多格式 GIS / 3D / 3DGS 导出**」完整工作流：

### 1. 手机端（Android）KV-SLAM 同步采集与测区打包 v2
- **原生 Camera2 相机双模式切换**：在 `SurveyCameraScreen` 中新增 M3E 风格「**定向拍照 / SLAM 扫描**」胶囊切换开关。
- **几何一致性视频 + 15 Hz 同步遥测**：SLAM 扫描时自动关闭电子防抖（EIS）、锁定焦距并录制 30fps MP4 视频，同时以 15 Hz 写入 `telemetry.jsonl`（融合 ENU 坐标、绝对海拔正高、水平/垂向精度、静止标记、三维相机姿态）及 `camera_intrinsics.json`（Camera2 物理焦距、主点与畸变系数）和 `manifest.json`。
- **SQLite v4 与测区 ZIP v2 打包**：新增 `slam_captures` 数据表；导出测区 ZIP 时自动打包 `slam/<capture_id>/` 与 `survey.slam.csv`，并完全向后兼容旧版测区归档。
- **沿用正式发行签名**：保持与 `v1.5.1` 完全一致的正式发行证书（SHA-256 `599491f8…8eab`，`versionCode = 8`），可直接覆盖升级不丢数据。

### 2. 电脑端（GeoRelief Desktop · Windows x64）
- **Flutter Material 3 Expressive 桌面前端（`desktop/app/`）**：
  - 完整继承手机端 4 套自然地貌主题配色（森野青 / 松石蓝 / 落日赭 / 暮山紫）与浅色/深色/跟随系统切换。
  - **支持自由切换计算设备（`自动` / `GPU CUDA` / `CPU`）**：工作台与设置页实时同步并自动记住偏好；在有 NVIDIA 显卡的电脑上默认启用 CUDA `bfloat16` 加速，也支持随时切至纯 CPU 模式（0 显存占用）或在无独显电脑上自动回退 CPU。
  - **设置页内置 PyTorch 与运行时一键安装/切换**：新电脑首次启动自动弹出引导页一键安装；在「设置」中也可随时选择安装/切换 **CUDA 12.6 GPU 版** 或 **纯 CPU 轻量版** PyTorch、自定义虚拟环境目录、开启国内镜像加速并实时查看安装日志。
  - 内置 60 FPS 三维点云与相机轨迹实时交互视口、二维高分辨率 DEM 热力图/等高线预览、模型管理器与批量导出中心。
- **训练无关（Training-Free）KV-SLAM 重建引擎（`desktop/engine/`）**：
  - 实现交替全局注意力层 KV-Cache 实时追踪、零同步批量 GPU 点图匹配、子模贪心历史支持帧选择、Map Reuse 地图复用校验、无偏对称尺度 3D Huber IRLS `Sim(3)` 配准、运动模糊/坏关键帧质量门控、深度边缘飞点滤除、均值中心化防误闭环检测与 `O(1)` 滑动窗口 / 闭环回滚保护位姿图优化（长序列全程稳速不退化）。
  - 支持多种几何基础模型：默认 Apache-2.0 的 **`DA3-Small` / `DA3-Base`**，并可选接入第三方自下载模型 **`VGGT-1B` (`facebook/VGGT-1B`)** 与 **`π³X` (`yyfz233/Pi3X`)**。
  - 通过 **RANSAC-Umeyama** 自动将视觉三维重建配准至 GeoRelief 真实米制 ENU / WGS84 / 正高坐标系。
  - 一键导出 **`.ply` / `.xyz` 彩色点云**、**`.obj` / `.glb` 泊松去重影网格**、**`.asc` 高分辨率 DEM**、**`.geojson` / `.tum` 三维轨迹**、**COLMAP 稀疏重建（可直接导入 3D Gaussian Splatting）** 与 **`.kvmap` 工程归档**。
- **可覆盖升级的一键 Windows 安装程序（`desktop/installer/`）**：
  - 基于 100% 开源的 **NSIS 3** 打包 `GeoRelief-Desktop-Setup-x64.exe`（轻量在线引导版，约 18 MB），无需管理员提权即可安装。
  - **支持直接选择已有安装文件夹进行覆盖升级**：安装/升级时自动关闭运行中的旧版主程序与本地 KV-SLAM Sidecar 进程，无文件占用报错，并完整保留用户偏好、本地模型缓存以及文件夹内的个人文件。
  - 首次启动内置 M3E 引导向导，自动检测 NVIDIA CUDA / CPU 并支持国内镜像（上海交大 PyTorch 镜像 + 清华 PyPI + `hf-mirror`）一键配置本地 Python 运行时；打包脚本同时支持 `-OfflineBundle` 参数生成全离线安装包。

---

## 历史版本亮点

### v1.5.0 / v1.5.1 丝滑性能优化、单色图标与物理动效
- **单色黑白等高棱柱体图标**：支持 Android Adaptive Icon 与 `<monochrome>` 主题图标。
- **全应用重组风暴与切页卡顿根治**：将高频旋转矢量姿态流与 GNSS/气压遥测流解耦，主界面采用 Keep-Alive 保活页签容器与弹簧物理转场（`GeoMotion`）。
- **二维地形图后台预计算 + 三维 `TextureView` GPU 引擎**：高程热力图预烘焙为 GPU 纹理、等高线与纵断面异步构建；三维地形采用独立 EGL14 线程渲染，支持轻滑惯性、高程夸张 Uniform 实时调节与自动休眠省电。

### v1.4.0 测区 ZIP 打包与静态控制点平差
- 在「记录」页支持「保存 ZIP」与「分享 ZIP」，打包原始照片（`photos/`）、测点表（`survey.csv`）、照片方位表（`survey.photos.csv`）、`survey.geojson`、`survey.xyz`、`survey.asc` 与 `survey.obj`。
- 静态控制点积累 ≥5 次观测后，按水平与高程偏差中位数筛除野值并执行逆方差加权平差。

---

## 核心测绘技术亮点（手机端）

### 1. 无漂移多传感器高精度定位与高程融合
- **气压锚定解耦卡尔曼高程滤波（`ElevationKalmanFilter`）**：支持 5 秒卫星 + 气压抗差联合校准（MAD 剔除 + 逆方差加权），以短中期高重复性的气压高度为主锚点，垂向移动不向气压偏置泄漏误差；GNSS 仅在静止/低动态下通过慢环解耦跟踪天气气压变化。
- **纯 GNSS + 静止锁定水平卡尔曼滤波（`HorizontalKalmanFilter`）**：加速度传感器（`AccelerometerDriftGuard`）仅用于静止判定与漂移锁定，绝不积分加速度或计步。
- **椭球高 → 海拔正高转换**：优先解析 NMEA `$G*GGA` 正高与大地水准面差距 $N$（兼容差分/RTK 与 `$G*GST`）；Android 14+ 自动调用本地 EGM2008 `AltitudeConverter`。

### 2. 应用内 Camera2 定向测绘相机
- 前台不中断定位的原生 Camera2 取景器，基于后置光轴与地磁偏角真北修正解算无万向节锁的方位角、俯仰角、横滚角及 35mm 等效焦距与 FOV。
- 拍照时用融合高精度坐标覆盖写入 EXIF，按 `纬度_经度.jpg` 命名并同步至系统相册，自动在二维图绘制视场角扇形、在三维图绘制视线标柱。

### 3. 几何建模与 Material 3 Expressive 视觉
- 支持平地/坡面最小二乘拟合（`SurfacePatchEngine`）约束 DEM 栅格与三维渲染。
- 手机端与电脑端统一采用 M3E 设计语言，支持浅色/深色/跟随系统与多套自然地貌配色。

---

## 项目结构

```text
GeoRelief/
├── LICENSE                                 # GNU GPL v3.0 开源协议
├── app/                                    # Android 手机端 (Kotlin + Jetpack Compose M3E)
│   └── src/main/java/com/georelief/survey/
│       ├── MainActivity.kt                 # 权限管理、弹簧页签转场与相机浮层
│       ├── domain/                         # 遥测模型、ENU 投影、卡尔曼融合、地形/面片引擎
│       ├── sensor/                         # GNSS、气压计、静止守卫与相机姿态追踪
│       ├── service/                        # 息屏持续测绘前台服务
│       ├── data/
│       │   ├── SurveyDatabase.kt           # SQLite v4（测区、测点、面片、照片、SLAM 扫描）
│       │   ├── SlamCaptureWriter.kt        # KV-SLAM 15Hz 遥测 JSONL、内参与清单写入器
│       │   ├── SurveyExporter.kt           # ZIP v2（含 slam/）与 6 种标准 GIS/3D 导出
│       │   └── PhotoMetadataHelper.kt      # 软件坐标覆盖 EXIF 与相册同步
│       └── ui/                             # M3E 界面（含定向拍照 / SLAM 扫描双模式相机）
├── desktop/
│   ├── app/                                # Flutter Windows Desktop M3E 工作站
│   │   ├── lib/
│   │   │   ├── main.dart                   # 主壳层、导航栏与首次配置引导切换
│   │   │   ├── theme/georelief_theme.dart  # 与手机端同步的 4 套 M3E 地貌配色
│   │   │   ├── state/app_controller.dart   # 重建任务、WebSocket 流、CPU/GPU 与主题偏好
│   │   │   ├── services/                   # FastAPI 客户端、Sidecar 进程管理、Win32 原生对话框
│   │   │   ├── widgets/                    # 60 FPS 三维点云视口与二维 DEM 热力图/等高线视图
│   │   │   └── screens/                    # 工作台、模型与导出中心、首次引导向导、设置页
│   │   └── test/widget_test.dart           # 桌面端 UI 与配置序列化测试
│   ├── engine/                             # KV-SLAM + GeoRelief 地理配准 Python 引擎
│   │   ├── kv_slam/
│   │   │   ├── config.py                   # KV-SLAM 论文默认参数与 auto/cuda/cpu 设备配置
│   │   │   ├── pipeline.py                 # 完整 KV-SLAM 追踪/局部建图/复用/融合/配准流水线
│   │   │   ├── geometry.py                 # Sim(3) 李代数、RANSAC-Umeyama、迭代点图匹配
│   │   │   ├── selector.py                 # 几何支撑度评估与子模贪心历史视角选择
│   │   │   ├── pose_graph.py               # 稀疏 Huber LM 全局 Sim(3) + log(β_w) 位姿图优化
│   │   │   ├── loop_closure.py             # DINOv2-GeM / SALAD 闭环检索与双向校验
│   │   │   ├── georef.py                   # GeoRelief ZIP v2 读取与 GNSS/气压 ENU 地理配准
│   │   │   ├── postprocess.py              # Open3D 去噪、泊松网格、DEM、COLMAP/3DGS/.kvmap 导出
│   │   │   └── backbones/                  # DA3-Small/Base (Apache-2.0) 与可选 π³X KV-Cache 适配
│   │   ├── server/app.py                   # FastAPI + WebSocket 本地 Sidecar 服务
│   │   ├── setup_runtime.ps1               # 首次运行自动配置 CUDA/CPU Python 运行时脚本
│   │   └── tests/test_kv_slam_e2e.py       # 几何/PGO/KV-Cache/地理配准端到端测试
│   └── installer/
│       ├── georelief_desktop.nsi           # NSIS 3 可覆盖升级中文安装脚本（GPL v3 兼容）
│       └── build_installer.ps1             # 一键编译 Flutter Release 与安装包（支持 -OfflineBundle）
└── scripts/
    └── env_georelief.ps1                   # 本地工具链与缓存隔离加载脚本
```

---

## 构建与测试

### 1. 手机端（Android）

```bash
# 运行全部单元测试（含 KV-SLAM 采集与 ZIP v2 归档测试）
./gradlew :app:testDebugUnitTest

# 构建未签名 Release APK
./gradlew :app:assembleRelease
```

如需正式签名打包，可通过环境变量（或本地被 `.gitignore` 忽略的 `keystore.properties`）传入密钥库信息，密码不写入仓库：

```powershell
$env:GEORELIEF_KEYSTORE_FILE = "path\to\georelief-release.jks"
$env:GEORELIEF_KEYSTORE_PASSWORD = "<password>"
$env:GEORELIEF_KEY_ALIAS = "georelief"
$env:GEORELIEF_KEY_PASSWORD = "<password>"
./gradlew :app:assembleRelease
```

### 2. 电脑端（Flutter Desktop + KV-SLAM 引擎 + 一键安装包）

```powershell
# 运行 KV-SLAM Python 引擎端到端测试
python desktop/engine/tests/test_kv_slam_e2e.py

# 静态检查、单元测试并构建 Flutter Windows Release
cd desktop/app
flutter analyze
flutter test
flutter build windows --release

# 编译轻量在线引导版一键安装包（dist/GeoRelief-Desktop-Setup-x64.exe）
powershell -ExecutionPolicy Bypass -File desktop/installer/build_installer.ps1

# 可选：构建全离线安装包（将本地 CUDA venv 一并打包）
powershell -ExecutionPolicy Bypass -File desktop/installer/build_installer.ps1 -OfflineBundle
```

---

## 开源协议与模型合规声明（GNU GPL v3.0）

- 本仓库全部原创与整合源码（Android 端、Flutter 桌面端、KV-SLAM 处理引擎与 NSIS 打包脚本）均遵循 **[GNU General Public License v3.0 (GPL-3.0)](LICENSE)** 开源发布。
- **默认几何基础模型**：采用 ByteDance Seed 开源的 **Depth Anything 3 (`DA3-Small` / `DA3-Base`)**，协议为 **Apache-2.0**（允许商用，与 GPL v3 完全兼容）；闭环检索支持零开销 **DINOv2-GeM** 与 **GPL-3.0** 的 **SALAD**。
- **可选第三方高精度模型（不随安装包分发）**：
  - **`VGGT-1B` (`facebook/VGGT-1B`)** 遵循 Meta **VGGT License** 与可接受使用政策；
  - **`π³X` (`yyfz233/Pi3X`)** 权重遵循 **CC BY-NC 4.0（非商用）** 协议。
  - 以上第三方模型代码包与权重均**不随本仓库或安装包分发**；桌面端内置协议确认守卫，仅在用户主动阅读并确认遵守上游协议后，由用户自行从 HuggingFace 拉取至本地使用。
- **学术致谢**：核心实时重建方法参考论文 Zhang, Cheng, Taher, Davison (Imperial College London), *"KV-SLAM: Real-Time SLAM via Flexible KV Caching"* ([arXiv:2612.00050](https://arxiv.org/abs/2612.00050), 2026)。
