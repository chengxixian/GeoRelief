<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-banner-light.svg" />
    <img alt="GeoRelief · 智绘地形 — 移动多传感器地形测绘 × 实时 KV-SLAM 三维重建" src="docs/assets/hero-banner-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <strong>简体中文</strong> &nbsp;|&nbsp; <a href="README_EN.md">English</a>
</p>

<p align="center">
  <strong>开源全链路移动地形测绘 × 实时 KV-SLAM / PanoVGGT 360° 全景 / LoopVGGT 三维重建套件</strong><br />
  集多传感器融合野外采集、<code>O(1)</code> 长序列 / 硬件 FP8 / LoopVGGT 循环精修 / 360° 全景重建、自动 4K TSDF 贴图烘焙以及 10 种专业 GIS / 3D / 3DGS 导出于一体
</p>

<p align="center">
  <a href="https://github.com/chengxixian/GeoRelief/releases/tag/v1.7.9"><img src="https://img.shields.io/badge/Release-v1.7.9-0F766E?style=flat-square&logo=github" alt="Release v1.7.9" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL--3.0-0D9488?style=flat-square&logo=gnu&logoColor=white" alt="License GPL-3.0" /></a>
  <a href="#快速开始"><img src="https://img.shields.io/badge/Android-8.0%2B-3DDC84?style=flat-square&logo=android&logoColor=white" alt="Android 8.0+" /></a>
  <a href="#快速开始"><img src="https://img.shields.io/badge/Windows-x64-0284C7?style=flat-square" alt="Windows x64" /></a>
  <a href="#系统架构"><img src="https://img.shields.io/badge/Flutter-M3E-02569B?style=flat-square&logo=flutter&logoColor=white" alt="Flutter M3E" /></a>
  <a href="#性能实测"><img src="https://img.shields.io/badge/PyTorch-CUDA%20%2F%20ROCm%20%2F%20FP8-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch CUDA/ROCm/FP8" /></a>
  <a href="https://arxiv.org/abs/2612.00050"><img src="https://img.shields.io/badge/KV--SLAM-arXiv:2612.00050-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv:2612.00050" /></a>
  <a href="https://arxiv.org/abs/2611.38227"><img src="https://img.shields.io/badge/LoopVGGT-arXiv:2611.38227-1E3A8A?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv:2611.38227" /></a>
</p>

<p align="center">
  <a href="#特性亮点">特性亮点</a> &nbsp;·&nbsp;
  <a href="#系统架构">系统架构</a> &nbsp;·&nbsp;
  <a href="#性能实测">性能实测</a> &nbsp;·&nbsp;
  <a href="#快速开始">快速开始</a> &nbsp;·&nbsp;
  <a href="#模型矩阵">模型矩阵</a> &nbsp;·&nbsp;
  <a href="#导出生态">导出生态</a> &nbsp;·&nbsp;
  <a href="#开源协议">开源协议</a>
</p>

---

**GeoRelief（智绘地形）** 是一套基于 **GNU GPL v3.0** 协议的端到端开源地形测绘与三维重建系统。它将 **Android 多传感器外业采集端**（Kotlin + Jetpack Compose M3E + Camera2 + OpenGL ES 2.0）与 **Windows 桌面重建工作站**（Flutter M3E + 原生 D3D11 硬件渲染 + 训练无关 KV-SLAM / **PanoVGGT 360° 全景** / **LoopVGGT 循环推理增强**引擎）无缝串联：外业只需一部手机（或 360° 全景相机）即可采集同步遥测与扫描视频；内业在 NVIDIA CUDA / AMD ROCm / 纯 CPU 环境下即可一键输出 120 万点真彩点云、自动 4K UV 贴图 TSDF 网格、高分辨率 DEM 以及 3D Gaussian Splatting 可用的 COLMAP 工程。

---

## 特性亮点

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>1. 移动端多传感器融合测绘（Android 8.0+）</strong><br /><br />
      <ul>
        <li><strong>无漂移多源定位与高程融合</strong>：气压锚定解耦卡尔曼高程滤波（5 秒 MAD + 逆方差联合校准）、纯 GNSS + 静止锁定水平滤波（绝不积分加速度），原生解析 NMEA <code>$G*GGA</code> / <code>$G*GST</code> 与 Android 14+ EGM2008 <code>AltitudeConverter</code>。</li>
        <li><strong>Camera2 双模式测绘相机</strong>：M3E 胶囊一键切换<strong>定向拍照</strong>（融合坐标 EXIF 覆盖与真北视场扇形）与 <strong>SLAM 扫描</strong>（30fps H.264、自动关闭 EIS 防抖、15 Hz 同步遥测 <code>telemetry.jsonl</code> 与物理内参 <code>camera_intrinsics.json</code>）。</li>
        <li><strong>SQLite v4 与测区 ZIP v2</strong>：静置控制点抗差平差、平/坡面最小二乘约束、异步预烘焙二维地形图与独立 EGL14 线程三维地形渲染，向后兼容旧版归档。</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <strong>2. KV-SLAM + PanoVGGT 全景 + LoopVGGT 核心引擎</strong><br /><br />
      <ul>
        <li><strong>灵活交替注意力 KV-Cache 与动态显存缓存</strong>：工程实现 <a href="https://arxiv.org/abs/2612.00050">KV-SLAM (arXiv:2612.00050)</a>，配合显存自适应 <code>CacheWindow</code>（最高 24 帧）、局部逐帧补算重放、交叉验证 RGB-D 位姿精修与 <code>O(1)</code> 滑窗 PGO，1,500 帧实测 <code>9.53 FPS</code>、<code>0</code> 跳变。</li>
        <li><strong>PanoVGGT 360° 等距柱状全景重建（MIT）</strong>：原生支持已拼接 <code>2∶1</code> 全景视频/图像序列（含非正方形像素 SAR 自动识别与前 64 帧试跑）、显存自适应重叠滑窗 <code>Sim(3)</code> 拼接、球面多视角去重影，以及六面体 <code>VoxelBlockGrid</code> TSDF + 球面 Z-Buffer 360° 高清贴图烘焙。</li>
        <li><strong>LoopVGGT 免训练推理期循环增强（MIT）</strong>：完整复现 <a href="https://arxiv.org/abs/2611.38227">LoopVGGT (arXiv:2611.38227)</a>，<strong>零额外权重下载</strong>，工作台一键开启阻尼欧拉块窗口重放（全系支持 <code>DA3</code> / <code>VGGT-1B FP8</code> / <code>VGGT-Ω FP8</code> / <code>π³X</code> / <code>PanoVGGT</code>），原生兼容 KV-Cache 与 CUDA Graph。</li>
      </ul>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>3. Flutter M3E 桌面工作站与原生 D3D11 渲染</strong><br /><br />
      <ul>
        <li><strong>跨端一致的 Material 3 Expressive 视觉</strong>：工作台 / 三维 / 地形图 / 导出模型 / 设置 5 大视图，完整同步手机端 4 套自然地貌配色，并内置原生 <strong>Direct3D 11 核显硬件渲染器</strong>（最高 <strong>100 万点 <code>GRPC</code> 二进制实时渲染</strong>与贴图网格中心向外扩散切换特效）。</li>
        <li><strong>全平台 NVIDIA CUDA / AMD ROCm / CPU 双运行时管理</strong>：支持 <code>自动 / CUDA / ROCm / CPU</code> 切换与独立虚拟环境隔离（Windows 11 AMD 780M 自动适配 <code>gfx1103</code>），支持接入已有环境与国内加速镜像。</li>
        <li><strong>可控防爆与时光回溯</strong>：同屏原视频对照、人工暂停回溯到任意关键帧并支持局部逐帧加密重算，配合 Blender 风格 XYZ 导航球与单轴锁旋转。</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <strong>4. 自动 4K 贴图烘焙与 10 格式 GIS / 3DGS 生态</strong><br /><br />
      <ul>
        <li><strong>一键自动烘焙高清贴图网格</strong>：稀疏 <code>VoxelBlockGrid</code> TSDF（<code>8³</code> 体素块，全景自动切换六面体分块融合）+ 可选纯 PyTorch <code>NeuralSDF</code> 补洞 + 平面/柱体几何体吸附 + Open3D UVAtlas 与原视频 <strong>1K / 2K / 4K</strong> 双视角高清贴图重投影。</li>
        <li><strong>10 种行业标准一键导出</strong>：覆盖自动烘焙贴图 <code>GLB</code> / <code>OBJ+MTL+PNG</code>、去重影稠密点云 <code>PLY</code> / <code>XYZ</code>、原始全量关键帧点云 <code>raw_ply</code>、<code>0.25 m</code> <code>ASC</code> DEM、<code>GeoJSON</code> / <code>TUM</code> 轨迹、<strong>COLMAP 3DGS 稀疏工程</strong>与 <code>.kvmap</code> 归档。</li>
        <li><strong>无提权可覆盖升级安装包</strong>：纯开源 NSIS 3 打包（约 19 MB），自动优雅关闭旧版进程与 Sidecar，完整保留配置、模型缓存与 Python 环境。</li>
      </ul>
    </td>
  </tr>
</table>

---

## 系统架构

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg" />
    <img alt="GeoRelief × KV-SLAM 端到端四阶段系统架构图" src="docs/assets/architecture-light.svg" width="100%" />
  </picture>
</p>

| 阶段 | 核心模块 | 关键输入 / 输出与机制 |
| :--- | :--- | :--- |
| **Stage 1 · 野外采集** | Android 客户端（`app/`） | Camera2 30fps 无防抖视频 + 15 Hz 多源融合遥测（GNSS / 气压 / IMU / 物理内参）→ SQLite v4 & 测区 ZIP v2 |
| **Stage 2 · KV-SLAM 重建** | Python 推理引擎（`desktop/engine/kv_slam/`） | 交替全局注意力 KV-Cache（`DA3` / `VGGT-1B FP8` / `π³X`）· GPU 迭代点图匹配 · 子模视角选择 · `O(1)` 滑窗 PGO · 均值中心化闭环检测 |
| **Stage 3 · 地理配准** | `georef.py` + `postprocess.py` | RANSAC + 精度加权 Umeyama `Sim(3)` 对齐真实米制 ENU / WGS84 / 正高；统计滤波、泊松网格（`depth=8`）与 `0.25 m` DEM 生成 |
| **Stage 4 · 工作站与导出** | Flutter M3E 客户端 + FastAPI Sidecar (`:18765`) | WebSocket 流式推送 60 FPS 三维点云（最高 60k 实时 / 80k 终版）与二维 DEM，并一键导出 9 种 GIS / 3D / 3DGS 格式 |

---

## 性能实测

以下全部数据均在 **NVIDIA RTX 4070 Laptop GPU（8 GB VRAM，Ada Lovelace SM 8.9）** 上基于真实外业手持视频端到端实测获得，未作任何估算或合成。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks-light.svg" />
    <img alt="GeoRelief 1,500 帧长序列稳定性与 VGGT-1B 硬件 FP8 端到端性能实测图" src="docs/assets/benchmarks-light.svg" width="100%" />
  </picture>
</p>

### 1. 1,500 帧长序列稳定性对比（`DA3-Base @ 308²`）

| 指标 | 优化前基线 | 优化后 `O(1)` KV-SLAM | 提升 / 说明 |
| :--- | :---: | :---: | :--- |
| 总耗时（1,500 帧） | `231.0 s` | **`160.6 s`** | **耗时降低 30.5%** |
| 全程平均帧率 | `7.20 FPS` | **`9.53 FPS`** | **吞吐提升 +32.4%** |
| 分段帧率（`1→300` 至 `1200→1500`） | 后期衰减 | **`8.94 → 9.74 FPS`** | 长序列全程平直稳升，零退化 |
| 显存占用（GPU VRAM） | 随帧增长 | **`514–681 MB`** | 历史帧卸载 CPU，显存恒定 `O(1)` |
| 尺度中位数 / 关键帧跳变 | — | **`1.000` / `0` 次跳变** | 滑窗 PGO + 回滚保护保障几何稳定 |

### 2. 多模型与 VGGT-1B 原生硬件 FP8 端到端实测（RTX 4070 8 GB, `target_fps = 10.0`）

> 硬件 FP8（`float8_e4m3fn` via `torch._scaled_mm`）在 Ada / Hopper / Blackwell 架构（`SM ≥ 8.9`，如 RTX 40/50 系）上自动启用：将 `aggregator` 与 `camera_head` 全部线性层量化为 FP8（权重显存由 `2.48 GB` 降至 **`1.28 GB`，-48%**），并在 `CameraHead` KV-Cache 中保留参考相机 token（`ref_cam_tokens`，~24 KB）消除 `S = 1` 姿态退化，配合 cuDNN FlashAttention 与预计算 RoPE，在 `308²`（`N = 6`）下实现 `build_cache = 374 ms`、纯 `query_cache` 追踪 **`90 ms`（~11.1 FPS）**。

| 模型与精度 | 分辨率（有效像素） | 测试帧数 | 端到端 SLAM FPS | 关键帧数 | 峰值分配显存（Reserved） | 跳变数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DA3-Base`**（BF16，默认） | `308²` | 1,500 帧 | **`9.53 FPS`** | 长序列 | **`0.67 GB`** (`514–681 MB`) | **`0`** |
| **`VGGT-1B`**（**硬件 FP8**） | `224²` (`168×294`) | 200 帧 | **`5.27 FPS`** (`49.6 s`) | `50 / 200` | **`1.93 GB`** (`2.13 GB`) | **`0`** |
| **`VGGT-1B`**（**硬件 FP8**） | `308²` (`238×406`) | 200 帧 | **`4.64 FPS`** (`56.1 s`, **+6.7%**) | `45 / 200` | **`2.65 GB`** (`3.07 GB`, **-25.9%**) | **`0`** |
| `VGGT-1B`（原生 BF16 对照） | `308²` (`238×406`) | 200 帧 | `4.35 FPS` (`58.1 s`) | `42 / 200` | `3.58 GB` (`3.89 GB`) | `0` |
| **`VGGT-1B`**（**硬件 FP8**） | `512²` (`378×686`) | 30 帧 | **`1.91 FPS`** (`27.1 s`) | `8 / 30` | **`4.93 GB`** (`6.31 GB`)<sup>†</sup> | **`0`** |

<sup>†</sup> `VGGT-1B FP8 @ 512²` 输出 139,873 点，尺度中位数 `1.000`，峰值显存完整容纳于 8 GB 显卡内且无共享内存溢出。

### 3. LoopVGGT 免训练循环增强与 PanoVGGT 360° 全景实测（RTX 4070 8 GB）

| 模型 | LoopVGGT 层窗配置（论文默认） | Raw → Loop 单帧查询 / 窗耗时 | 峰值显存（Raw → Loop） | 特性说明 |
| :--- | :--- | :---: | :---: | :--- |
| **`DA3-Base`** | 单视角块 `[2, 2] × K=3` | **`13 ms → 12 ms`** | `754 MB → 809 MB` | 预计算缓存复用 + CUDA Graph，几乎零额外耗时 |
| **`VGGT-1B` (FP8)** | 交替层对 `[5, 8] × K=4` | **`36 ms → 46 ms`** | `1,898 MB → 2,197 MB` | 论文 HiRoom 重建 F1 `+6.64`，支持无重载热切换 |
| **`VGGT-Ω` (FP8)** | 交替层对 `[8, 9] × K=4`（Patch · `β=0.125`） | **`24 ms → 27 ms`** | `1,624 MB → 1,814 MB` | 仅增 **3 ms**，保持相机/寄存器 Token 锚定稳定 |
| **`PanoVGGT`**（`308×616`） | 球面层对 `[4, 8] × K=3`（4 帧窗） | **`332 ms → 440 ms`** | `1,912 MB → 1,962 MB` | 6 帧全流程 `1.12M` 点 + 六面体 TSDF 烘焙 `9.1s`（**`90.5%`** 高清贴图覆盖） |

---

## 快速开始

### 一键下载安装（推荐普通用户）

前往 **[GitHub Releases v1.7.9](https://github.com/chengxixian/GeoRelief/releases/tag/v1.7.9)** 直接下载官方预编译安装包：

| 平台 | 安装包直链 | 体积 | 核心特性 |
| :--- | :--- | :---: | :--- |
| **Android 手机端**<br />(Android 8.0+, API 26+) | [**`GeoRelief-v1.7.3-release.apk`**](https://github.com/chengxixian/GeoRelief/releases/download/v1.7.9/GeoRelief-v1.7.3-release.apk) | `13.26 MiB` | 正式 V2+V3 发行签名（`versionCode = 10`，证书 SHA-256 `599491f8…8eab`）；内置 **100 Hz 无磁 6 轴硬件 IMU** + **Camera2 逐帧硬件曝光时间戳** + **30 Hz 遥测与固定 30 FPS 录像**，可直接覆盖升级保留全部测区数据 |
| **Windows 电脑端**<br />(Windows 10/11 x64) | [**`GeoRelief-Desktop-Setup-x64.exe`**](https://github.com/chengxixian/GeoRelief/releases/download/v1.7.9/GeoRelief-Desktop-Setup-x64.exe) | `19.01 MiB` | **`v1.7.9`** 开源 NSIS 3 单用户安装包，**无需管理员 UAC**；整合 **LoopVGGT 循环推理增强**、**PanoVGGT 360° 全景重建与六面体 TSDF 烘焙**、**4K 自动贴图烘焙**与 **CUDA/ROCm 双运行时**，支持直接覆盖升级 |

**三步上手工作流：**
1. **外业采集**：打开 Android 端 GeoRelief，进入相机切换至 **「SLAM 扫描」**，围绕目标地貌匀速移动拍摄，随后在「记录」页导出 **测区 ZIP v2**（也可直接导入任意手持 MP4/MOV 视频）。
2. **首次环境配置**：安装并启动 **GeoRelief Desktop**，内置 M3E 引导向导会自动检测 NVIDIA GPU，一键配置 **CUDA 12.6 GPU**（约 2.6 GB）或 **纯 CPU 轻量版**（约 300 MB）PyTorch 运行时，支持国内镜像加速；后续也可在「设置」页随时切换 `自动 / GPU CUDA / CPU` 或重新安装 PyTorch。
3. **实时重建与导出**：拖入测区 ZIP 或视频，选择模型与分辨率（默认 `DA3-Base @ 308²`），实时预览 60 FPS 三维点云与二维 DEM，完成后在「导出模型」页一键导出 9 种行业格式。

### 开发者源码构建

<details>
<summary><strong>Android 移动端（Kotlin + Jetpack Compose M3E）</strong></summary>

前置要求：JDK 17、Android SDK（`compileSdk = 37`, `targetSdk = 35`, `minSdk = 26`）。

```bash
# 运行全部单元测试（含多传感器融合、KV-SLAM 采集与 ZIP v2 归档测试）
./gradlew :app:testDebugUnitTest

# 构建未签名 Release APK
./gradlew :app:assembleRelease
```

如需构建正式签名 APK，请通过环境变量（或本地 `.gitignore` 忽略的 `keystore.properties`）提供签名信息，切勿将任何密码写入仓库：

```powershell
$env:GEORELIEF_KEYSTORE_FILE = "path/to/your-release.jks"
$env:GEORELIEF_KEYSTORE_PASSWORD = "<your-keystore-password>"
$env:GEORELIEF_KEY_ALIAS = "<your-key-alias>"
$env:GEORELIEF_KEY_PASSWORD = "<your-key-password>"
./gradlew :app:assembleRelease
```

</details>

<details>
<summary><strong>Python KV-SLAM 重建引擎（FastAPI Sidecar + 端到端测试）</strong></summary>

前置要求：Python 3.11+，可选 NVIDIA CUDA 12.6 GPU（RTX 40/50 系自动启用硬件 FP8）。

```bash
# 创建并激活独立虚拟环境
python -m venv .venv

# 安装 PyTorch（GPU CUDA 12.6 示例；纯 CPU 请改用 --index-url https://download.pytorch.org/whl/cpu）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 安装引擎核心依赖与默认 Depth Anything 3 (Apache-2.0) 骨干包
pip install -r desktop/engine/requirements.txt
pip install --no-deps https://github.com/ByteDance-Seed/Depth-Anything-3/archive/refs/heads/main.zip

# 运行几何 / PGO / KV-Cache / 地理配准端到端验证测试
python desktop/engine/tests/test_kv_slam_e2e.py

# 手动启动本地 Sidecar 服务（默认监听 127.0.0.1:18765）
cd desktop/engine
python -m uvicorn server.app:app --host 127.0.0.1 --port 18765
```

</details>

<details>
<summary><strong>Flutter Windows 工作站 &amp; NSIS 3 一键安装包</strong></summary>

前置要求：Flutter SDK（Dart `^3.10.0`）、Visual Studio 2022（C++ 桌面开发组件）、NSIS 3.x。

```powershell
# 1. 静态分析、单元测试与构建 Windows x64 Release
cd desktop/app
flutter pub get
flutter analyze
flutter test
flutter build windows --release

# 2. 返回仓库根目录，编译轻量在线引导版安装包（输出至 desktop/installer/dist/GeoRelief-Desktop-Setup-x64.exe）
cd ../..
powershell -ExecutionPolicy Bypass -File desktop/installer/build_installer.ps1

# 可选：附加 -SkipFlutterBuild 复用已有构建，或附加 -OfflineBundle 打包全离线安装包（GeoRelief-Desktop-Offline-Setup-x64.exe）
powershell -ExecutionPolicy Bypass -File desktop/installer/build_installer.ps1 -SkipFlutterBuild -OfflineBundle
```

</details>

<details>
<summary><strong>移动端与桌面端核心算法与版本演进（v1.4.0 – v1.7.9）</strong></summary>

- **v1.7.9**：新增 **LoopVGGT（`arXiv:2611.38227`，MIT）免训练推理期循环精修**——零额外权重下载，工作台一键开启，在 `DA3-Small/Base`、`VGGT-1B FP8`、`VGGT-Ω FP8`（Patch 作用域 + 锚定 `β=0.125`）、`π³X` 与 `PanoVGGT` 全系骨干上支持阻尼欧拉层窗重放与热切换，原生兼容 KV-Cache 与 CUDA Graph。
- **v1.7.8**：全面支持 **PanoVGGT（MIT）360° 等距柱状全景三维重建**——涵盖 `2∶1` 宽高比与非正方形像素 SAR 自动识别、前 64 帧试跑、显存自适应重叠滑窗 `Sim(3)` 对齐与精确窗尺度 `gamma_w` 位姿图优化、球面空域去重影、长轨迹分块 + 六面体 `VoxelBlockGrid` TSDF 构网与球面 Z-Buffer 360° 高清贴图重投影（保留后半球 `z ≤ 0` 全部点云）。
- **v1.7.7**：修复旧版 15 Hz 欧拉角万向节锁导致的 180° 罗盘翻转；解锁 **120 万点稠密点云 + `GRPC` 二进制分片 100 万点 D3D11 实时渲染**；升级稀疏 `VoxelBlockGrid` TSDF（`8³` 体素块、26 万面、4K 贴图）与可选纯 PyTorch `NeuralSDF`；整合 **Windows 11 AMD ROCm 双运行时隔离**、**显存自适应动态 `CacheWindow`**、**局部逐帧重放补算**与**交叉验证 RGB-D 位姿精修**。
- **v1.7.5 / v1.7.6**：上线**解析完成自动烘焙高清贴图模型**（去悬浮噪点 + 平面/柱体几何体规整 + Open3D UVAtlas + 原视频高清双视角贴图重投影 + D3D11 中心向外扩散切换动画）及原始关键帧点云 `raw_ply` 导出。
- **v1.7.4**：改进桌面端点云融合，实时预览和导出使用相同的多视图去重规则，修复相机位姿更新后旧点残留和长序列末段缺失。
- **v1.7.3**：**手机端与桌面端双端 VIO 精度协同升级**——手机端新增 `SlamImuRecorder`（**100 Hz 无磁 6 轴 `TYPE_GAME_ROTATION_VECTOR` 四元数 + 原始陀螺仪/线加速度 `imu.jsonl`**）、Camera2 `onCaptureStarted` **逐帧硬件曝光时间戳（`video_frames.jsonl`，`< 1 ms` 同源时钟同步）**、`30 Hz` 遥测 1:1 匹配固定 `30 FPS` 录像与 GNSS 更新时间戳；桌面端全面接入 `100 Hz` 原始 IMU 与真实容器 PTS（消除 VFR 漂移与 `15 Hz` 帧率错位误差），升级为 **VIO 互补融合 + `±4.5°` 有界旋转 3D 点图 ICP 精配准 + 5 ms 在线时钟细化 + 位姿图内气压计高程/室外 GNSS 尺度位置约束**，显著收敛双层墙重影与长序列尺度漂移。
- **v1.7.2**：全面升级为**软件记录传感器姿态权威驱动（Sensor-Authoritative KV-SLAM）**——相机 3D 朝向与重力水平直接由手机端记录的 15 Hz 姿态遥测主导（全序列中位重力误差 `0.00°`、航向误差 `< 1°`），配合**固定旋转已知姿态 3D 点图平移配准（`SENSOR_LOCK`）**与**气压计/GNSS/速度先验无死锁桥接（`SENSOR_BRIDGE`）**，彻底解决旧版防爆点云拦截后永久冻结不出点云及 AI 错判转向导致爆点云的难题；同步重构桌面端 3D 视口 HUD、工作台进度条与时光回溯栏自适应布局，彻底消除窄屏/分屏下的控件相互遮挡。
- **v1.7.1**：新增**视频方向实时预览缩略图与手动矫正**（`自动 / 顺转90° / 倒置180° / 逆转90°`），配合 IMU 滚转角自动覆盖错误 MP4 旋转标签、启动期按键晃动跳过与 IMU 错标自愈；新增**原生 Direct3D 11 核显硬件 3D 点云渲染器**（双卡优先核显 + 保留 Windows 核显合成偏好，无核显台式机自动无缝回退独显/Canvas）；新增**单轴锁定（`锁X / 锁Y / 锁Z` 及导航球单轴拖动）**精确旋转与严格防爆点云门控。
- **v1.7.0**：**抗毒化三轴 IMU 水平/竖直朝向硬拦截与主动稳态**、LOST 冻结防扩散 + 全局重定位 + 毒化关键帧自动回滚；**人工暂停与时光回溯**（关键帧滑块回退 + 跳帧 + 预览恢复）；**3D 拍摄机位视锥体 & 测绘点显示** + 重建实时**跟随视角**；Blender 风格 XYZ 三轴四元数旋转与交互坐标球；GPU 满载管线（CUDA Graph + 异步融合 + GPU 27 邻域去噪）及多模型切换显存彻底释放；手机端横屏姿态解算与高程/罗盘精度全面升级。
- **v1.6.0**：全面整合 KV-SLAM 手机端同步采集（Camera2 双模式、30fps 无防抖视频 + 15 Hz 遥测 + 物理内参、SQLite v4、ZIP v2）与 GeoRelief Desktop（Flutter M3E 工作站、设备自由切换、设置页 PyTorch 管理、RTX 40/50 原生 FP8 加速、9 格式导出与可覆盖升级 NSIS 安装包）。
- **v1.5.0 / v1.5.1**：单色黑白等高棱柱体自适应图标；高频姿态流与 GNSS/气压流彻底解耦，Keep-Alive 保活页签与 `GeoMotion` 弹簧动效；后台异步预烘焙二维地形图与独立 EGL14 `TextureView` GPU 三维地形渲染（支持实时高程夸张与休眠省电）。
- **v1.4.0**：测区 ZIP 一键归档与分享，以及 ≥5 次观测静态控制点 MAD 剔除与逆方差加权平差。

</details>

---

## 模型矩阵

GeoRelief 严格恪守 **GNU GPL v3.0 协议边界**：本仓库与所有预编译安装包**绝不捆绑任何非商用或受限许可的模型代码与权重**。默认推荐使用与 GPL v3 完全兼容的 Apache-2.0 模型；所有第三方受限模型均内置桌面端协议确认守卫，仅在用户主动阅读并确认上游协议后，由用户自行从 HuggingFace 拉取至本地缓存使用。

| 几何基础模型 / 组件 | 上游仓库 | 开源协议 | 允许商用 | 随包分发 | 权重体积 / 推荐显存 | 适用场景与技术特性 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`DA3-Small`** | `depth-anything/DA3-SMALL` | `Apache-2.0` | 是 | 按需下载 | `~131 MB` / ≥ 4 GB | 极速轻量预览，与 GPL v3 完全兼容，适合低显存或超长视频初筛 |
| **`DA3-Base`**（**默认**） | `depth-anything/DA3-BASE` | `Apache-2.0` | 是 | 按需下载 | `~516 MB` / ≥ 6 GB | **默认均衡推荐**：GPL v3 兼容，8 GB 显存下实测 `9.53 FPS` 且仅占 `~0.67 GB` 显存 |
| **`PanoVGGT`**（**360° 全景**） | `YijingGuo/PanoVGGT` | `MIT / Apache-2.0` | 是 | 按需下载 | `~3.76 GB` / ≥ 6 GB | **360° 等距柱状全景专用**：GPL v3 兼容，支持 `2∶1` 全景视频/序列、球面滑窗对齐与六面体 TSDF 烘焙 |
| **`LoopVGGT`**（**循环精修**） | `Visionary-Laboratory/LoopVGGT` | `MIT` | 是 | 内置引擎 | **`0 MB`（免训练）** | 推理期阻尼欧拉层窗循环增强，无需额外权重，通吃上述全部几何基础模型 |
| **`VGGT-Ω`**（`vggt-omega`） | `wincentIsMe/VGGT-Omega` | `FAIR-Noncommercial-v1` | **否** | **否** | `~4.58 GB` 下载 / ≥ 6 GB | 新一代 `patch_size=16` + Register Attention + 动态场景增强；**RTX 40/50 自动 FP8（权重 `1.22 GB`）**，确认协议后按需拉取 |
| **`VGGT-1B`** | `facebook/VGGT-1B` | `Meta VGGT-License` | 否（AUP） | **否** | `~4.8 GB` 下载 / ≥ 6 GB | 1.26B 72 层 ViT-L；**RTX 40/50 (`SM ≥ 8.9`) 自动 FP8（权重 `1.28 GB`）**，确认协议后按需拉取 |
| **`π³X`**（`pi3x`） | `yyfz233/Pi3X` | `CC-BY-NC-4.0` | **否** | **否** | `~5.19 GB` / ≥ 8 GB | KV-SLAM 论文原版高精度模型；严禁商用，确认协议后由用户自行下载 |
| **闭环检索（VPR）** | `DINOv2-GeM` / `serizba/salad` | 内置 / `GPL-3.0` | 是（GPL v3） | 内置 / 可选 | `0 MB` / 可选 | 默认零额外开销均值中心化 `DINOv2-GeM`，可选挂载 GPL-3.0 `SALAD` |

---

## 导出生态

桌面端「导出模型」中心支持一次重建、全链路一键输出 **10 种标准测绘、三维建模与神经渲染格式**：

| # | 格式 | 输出文件名 | 内容与核心规格 | 典型下游生态 |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **GLB（自动烘焙）** | `*_baked.glb` | 单文件 glTF 2.0 二进制，内嵌 **1K/2K/4K 原视频 UV 高清照片贴图**（TSDF / 六面体全景 TSDF / NeuralSDF） | Windows 3D 查看器 · Blender · Web 3D |
| 2 | **OBJ + 贴图包** | `*_baked.{obj,mtl,png}` | 几何体规整后的高精度构网 + 完整 UV 漫反射贴图包 | Blender · MeshLab · 工程 CAD |
| 3 | **PLY（稠密融合）** | `*_cloud.ply` | 二进制小端全量去重影 RGB 稠密三维点云（最高 120 万点，不按预览裁减） | CloudCompare · MeshLab · Blender |
| 4 | **Raw PLY** | `*_raw_cloud.ply` | 全部关键帧逐像素有效深度原始点云（全景模式完整保留 `z ≤ 0` 后半球） | 科研评测 · 原始深度分析 |
| 5 | **XYZ** | `*_cloud.xyz` | 纯文本真实米制 ENU `X Y Z R G B` 坐标表 | GIS 批处理 · CAD · 自定义脚本 |
| 6 | **ASC DEM** | `*_dem.asc` | ESRI ASCII Grid 高分辨率数字高程模型（默认 `0.25 m` 格网） | QGIS · ArcGIS · Global Mapper |
| 7 | **GeoJSON** | `*_trajectory.geojson` | WGS84 三维轨迹 `LineString` 与地理配准 RMSE 属性 | GeoRelief Android · QGIS · WebGIS |
| 8 | **TUM** | `*_trajectory.tum` | 标准 TUM 相机位姿序列（`timestamp tx ty tz qx qy qz qw`） | `evo` 精度评测 · SLAM 学术对比 |
| 9 | **COLMAP 3DGS** | `*_colmap/{cameras,images,points3D}.txt` | 标准 COLMAP 稀疏重建目录（全景模式附等距柱状说明头） | **3D Gaussian Splatting** · Nerfstudio |
| 10 | **`.kvmap`** | `*.kvmap` | 压缩工程归档（含 `manifest.json`、`keyframe_poses.json`、`cloud.npz`，支持 Windows 文件关联） | GeoRelief Desktop 二次加载与归档 |

---

## 项目结构

<details>
<summary><strong>展开完整仓库目录树（Android 客户端 + Flutter M3E 桌面端 + KV-SLAM 引擎 + NSIS 打包）</strong></summary>

```text
GeoRelief/
├── LICENSE                                 # GNU GPL v3.0 开源协议
├── README.md / README_EN.md                # 中英双语文档
├── docs/assets/                            # 自适应深浅色 SVG 架构与实测图表
├── app/                                    # Android 手机端 (Kotlin + Jetpack Compose M3E + Camera2 + GLES2)
│   ├── build.gradle.kts                    # v1.7.0 (versionCode 9), minSdk 26, targetSdk 35
│   └── src/main/java/com/georelief/survey/
│       ├── MainActivity.kt                 # 权限管理、Keep-Alive 弹簧页签转场与相机浮层
│       ├── data/                           # SurveyDatabase (SQLite v4), SlamCaptureWriter, SurveyExporter (ZIP v2), PhotoMetadataHelper
│       ├── domain/                         # fusion/ (Kalman / NMEA / StaticAvg), geo/ (WGS84 ENU), model/, terrain/ (DEM / SurfacePatch)
│       ├── sensor/                         # GnssSurveyManager, BarometerManager, AccelerometerDriftGuard, CameraOrientationTracker
│       ├── service/                        # SurveyForegroundService (息屏持续测绘前台服务)
│       └── ui/                             # screens/ (Survey, Topo2D, Terrain3D, Records, SurveyCamera), components/, theme/ (4 套 M3E 配色)
├── desktop/
│   ├── app/                                # Flutter Windows x64 M3E 工作站 (1.7.4+1)
│   │   ├── pubspec.yaml
│   │   └── lib/                            # main.dart, models/, screens/ (workspace, models_export, setup_wizard, settings), services/, state/, theme/, widgets/ (3D 视口, 2D DEM)
│   ├── engine/                             # Python KV-SLAM + GeoRelief 地理配准引擎
│   │   ├── requirements.txt & setup_runtime.ps1
│   │   ├── kv_slam/                        # config, pipeline, geometry, selector, pose_graph, loop_closure, georef, postprocess, backbones/{base,registry,da3_kv,vggt_kv,pi3x_kv}.py
│   │   ├── server/app.py                   # FastAPI + WebSocket 本地 Sidecar 服务 (port 18765)
│   │   └── tests/test_kv_slam_e2e.py       # 几何 / PGO / KV-Cache / 地理配准端到端验证测试
│   └── installer/                          # georelief_desktop.nsi (NSIS 3) & build_installer.ps1
└── scripts/
    └── env_georelief.ps1                   # 本地开发工具链环境辅助脚本
```

</details>

---

## 开源协议

- **核心源码**：本仓库全部原创与整合源码（Android 端、Flutter 桌面工作站、KV-SLAM 重建引擎与 NSIS 安装脚本）均遵循 **[GNU General Public License v3.0 (GPL-3.0)](LICENSE)** 开源发布。
- **第三方模型独立合规**：`DA3-Small` / `DA3-Base` 遵循 ByteDance Seed `Apache-2.0` 协议；`PanoVGGT` 与 `LoopVGGT` 遵循 `MIT / Apache-2.0` 协议（均与 GPL v3 兼容）；`VGGT-Ω` 遵循 `FAIR-Noncommercial-v1`；`VGGT-1B` 遵循 Meta `VGGT-License`；`π³X` 权重遵循 `CC-BY-NC-4.0`（非商用）。所有第三方模型权重及上游受限代码包均独立于本 GPL v3 仓库，不随源码或安装包分发。

### 学术引用

如果本项目或其中的 KV-SLAM / LoopVGGT 工程实现为您的研究或工程带来了帮助，欢迎引用相关论文及 GeoRelief 项目：

```bibtex
@article{zhang2026kvslam,
  title         = {KV-SLAM: Real-Time SLAM via Flexible KV Caching},
  author        = {Zhang, Shuyuan and Cheng, Yuzhou and Taher, Marwan and Davison, Andrew J.},
  journal       = {arXiv preprint arXiv:2612.00050},
  eprint        = {2612.00050},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  year          = {2026},
  url           = {https://arxiv.org/abs/2612.00050}
}

@article{loopvggt2026,
  title         = {Training-Free Looped Vision Geometry Transformers},
  author        = {Visionary Laboratory},
  journal       = {arXiv preprint arXiv:2611.38227},
  eprint        = {2611.38227},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  year          = {2026},
  url           = {https://github.com/Visionary-Laboratory/LoopVGGT}
}

@software{georelief_suite,
  title   = {GeoRelief: Open-Source Mobile Multi-Sensor Terrain Surveying and Real-Time KV-SLAM 3D Reconstruction Suite},
  author  = {GeoRelief Contributors},
  version = {1.7.9},
  year    = {2026},
  license = {GPL-3.0},
  url     = {https://github.com/chengxixian/GeoRelief}
}
```
