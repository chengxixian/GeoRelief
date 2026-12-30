<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-banner-light.svg" />
    <img alt="GeoRelief · 智绘地形 — Mobile Multi-Sensor Surveying × Real-Time KV-SLAM 3D Reconstruction" src="docs/assets/hero-banner-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <a href="README.md">简体中文</a> &nbsp;|&nbsp; <strong>English</strong>
</p>

<p align="center">
  <strong>Open-Source End-to-End Mobile Terrain Surveying × Real-Time KV-SLAM / PanoVGGT 360° / LoopVGGT 3D Reconstruction Suite</strong><br />
  Unified multi-sensor field acquisition, <code>O(1)</code> long-sequence &amp; hardware-FP8 / LoopVGGT / 360° panorama reconstruction, automatic 4K TSDF texture baking, and 10-format GIS / 3D / 3DGS export
</p>

<p align="center">
  <a href="https://github.com/chengxixian/GeoRelief/releases/tag/v1.7.9"><img src="https://img.shields.io/badge/Release-v1.7.9-0F766E?style=flat-square&logo=github" alt="Release v1.7.9" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL--3.0-0D9488?style=flat-square&logo=gnu&logoColor=white" alt="License GPL-3.0" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Android-8.0%2B-3DDC84?style=flat-square&logo=android&logoColor=white" alt="Android 8.0+" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Windows-x64-0284C7?style=flat-square" alt="Windows x64" /></a>
  <a href="#architecture"><img src="https://img.shields.io/badge/Flutter-M3E-02569B?style=flat-square&logo=flutter&logoColor=white" alt="Flutter M3E" /></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/PyTorch-CUDA%20%2F%20ROCm%20%2F%20FP8-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch CUDA/ROCm/FP8" /></a>
  <a href="https://arxiv.org/abs/2612.00050"><img src="https://img.shields.io/badge/KV--SLAM-arXiv:2612.00050-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv:2612.00050" /></a>
  <a href="https://arxiv.org/abs/2611.38227"><img src="https://img.shields.io/badge/LoopVGGT-arXiv:2611.38227-1E3A8A?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv:2611.38227" /></a>
</p>

<p align="center">
  <a href="#highlights">Highlights</a> &nbsp;·&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#model-matrix">Model Matrix</a> &nbsp;·&nbsp;
  <a href="#export-ecosystem">Export Ecosystem</a> &nbsp;·&nbsp;
  <a href="#license">License</a>
</p>

---

**GeoRelief (智绘地形)** is a **GNU GPL v3.0** open-source suite bridging **multi-sensor Android field surveying** (Kotlin + Jetpack Compose M3E + Camera2 + OpenGL ES 2.0) and **real-time desktop 3D reconstruction** (Flutter M3E + native Direct3D 11 rendering + training-free KV-SLAM, **PanoVGGT 360° panorama**, and **LoopVGGT looped-transformer refinement**). Capture synchronized GNSS/barometer/IMU SLAM scans on a smartphone—or stitched `2:1` 360° panoramas—and reconstruct 1.2M-point metric clouds, automatic 4K UV-textured TSDF meshes, high-resolution DEMs, and 3DGS COLMAP datasets on NVIDIA CUDA, AMD ROCm, or CPU hardware.

---

## Highlights

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>1. Mobile Multi-Sensor Surveying (Android 8.0+)</strong><br /><br />
      <ul>
        <li><strong>Drift-Free Positioning &amp; Elevation Fusion</strong>: Barometer-anchored decoupled Kalman elevation filter (5s MAD + inverse-variance GNSS/baro calibration), GNSS-only horizontal filter with stationary drift lock (zero accelerometer integration), NMEA <code>$G*GGA</code> / <code>$G*GST</code> parsing, and Android 14+ EGM2008 <code>AltitudeConverter</code>.</li>
        <li><strong>Dual-Mode Native Camera2</strong>: M3E capsule switch between <strong>Oriented Photo</strong> (fused-coordinate EXIF overwrite &amp; true-north FOV fan) and <strong>SLAM Scan</strong> (30fps H.264 with EIS disabled, synchronized 15 Hz <code>telemetry.jsonl</code>, and physical <code>camera_intrinsics.json</code>).</li>
        <li><strong>SQLite v4 &amp; Survey ZIP v2</strong>: Static control-point MAD adjustment, least-squares plane/slope constraints, async pre-baked 2D topo maps, and standalone EGL14 3D terrain rendering, fully backward-compatible with v1 archives.</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <strong>2. KV-SLAM + PanoVGGT 360° + LoopVGGT Core Engine</strong><br /><br />
      <ul>
        <li><strong>Flexible KV Caching &amp; Dynamic VRAM Budget</strong>: Implements <a href="https://arxiv.org/abs/2612.00050">KV-SLAM (arXiv:2612.00050)</a> with VRAM-adaptive <code>CacheWindow</code> (up to 24 frames), local full-rate dense replay, cross-checked RGB-D pose refinement, and <code>O(1)</code> sliding-window PGO (<code>9.53 FPS</code>, <code>0</code> jumps across 1,500 frames).</li>
        <li><strong>PanoVGGT 360° Equirectangular Reconstruction (MIT)</strong>: Native support for stitched <code>2:1</code> panoramic videos &amp; image sequences (including non-square pixel SAR detection &amp; 64-frame trial mode), overlapping sliding-window <code>Sim(3)</code> stitching, spherical de-ghosting, and 6-face cube-map <code>VoxelBlockGrid</code> TSDF + spherical Z-buffer texture baking.</li>
        <li><strong>LoopVGGT Training-Free Looped Inference (MIT)</strong>: Implements <a href="https://arxiv.org/abs/2611.38227">LoopVGGT (arXiv:2611.38227)</a> with <strong>zero extra weights</strong>—one toggle replays damped-Euler transformer block windows across <code>DA3</code>, <code>VGGT-1B FP8</code>, <code>VGGT-Ω FP8</code>, <code>π³X</code>, and <code>PanoVGGT</code>, fully compatible with KV caching and CUDA Graphs.</li>
      </ul>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>3. Flutter M3E Workstation &amp; Native D3D11 Renderer</strong><br /><br />
      <ul>
        <li><strong>Unified Material 3 Expressive Design</strong>: 5 NavigationRail views sharing all 4 Android topographic palettes, powered by a native <strong>Direct3D 11 iGPU-first renderer</strong> supporting <strong>1M-point <code>GRPC</code> binary streaming</strong> and center-outward radial morphing from point clouds into baked textured meshes.</li>
        <li><strong>NVIDIA CUDA / AMD ROCm / CPU Dual-Runtime Manager</strong>: Live <code>Auto / CUDA / ROCm / CPU</code> switching with isolated side-by-side virtual environments (Windows 11 AMD 780M auto-selects <code>gfx1103</code>), existing-venv attach, and mirror acceleration.</li>
        <li><strong>Time-Travel Rewind &amp; Synced Split View</strong>: Side-by-side live source video sync, manual pause/rewind to any keyframe with optional dense local replay, and Blender-style XYZ orbit gizmo with single-axis locks.</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <strong>4. Automatic 4K Texture Baking &amp; 10-Format Export</strong><br /><br />
      <ul>
        <li><strong>One-Click Textured Mesh Auto-Baking</strong>: Sparse <code>VoxelBlockGrid</code> TSDF (<code>8³</code> blocks; tiled 6-face cube-map fusion for 360° panoramas), optional pure-PyTorch <code>NeuralSDF</code> hole-filling, plane/cylinder regularization, Open3D UVAtlas, and <strong>1K / 2K / 4K</strong> multi-view HD texture projection.</li>
        <li><strong>10 Industry-Standard Formats</strong>: One-click export to UV-textured <code>GLB</code> / <code>OBJ+MTL+PNG</code>, de-ghosted 1.2M-pt <code>PLY</code> / <code>XYZ</code>, raw per-keyframe <code>raw_ply</code>, <code>0.25 m</code> ESRI <code>ASC</code> DEMs, <code>GeoJSON</code> / <code>TUM</code> trajectories, <strong>COLMAP 3DGS</strong>, and <code>.kvmap</code> archives.</li>
        <li><strong>Overwrite-Safe Non-Admin Installer</strong>: Open-source NSIS 3 per-user setup (~19 MB) that cleanly stops running app/sidecar processes during upgrades while preserving preferences, model caches, and Python runtimes.</li>
      </ul>
    </td>
  </tr>
</table>

---

## Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg" />
    <img alt="GeoRelief × KV-SLAM End-to-End 4-Stage Architecture" src="docs/assets/architecture-light.svg" width="100%" />
  </picture>
</p>

| Stage | Module | Data Flow & Core Mechanisms |
| :--- | :--- | :--- |
| **Stage 1 · Field Capture** | Android Client (`app/`) | Camera2 30fps EIS-off video + 15 Hz fused GNSS/Baro/IMU telemetry & physical intrinsics → SQLite v4 & Survey ZIP v2 |
| **Stage 2 · KV-SLAM Core** | Python Engine (`desktop/engine/kv_slam/`) | Alternating global-attention KV-Cache (`DA3` / `VGGT-1B FP8` / `π³X`) · Batched GPU pointmap matching · Submodular view selection · `O(1)` sliding-window PGO · Mean-centered loop closure |
| **Stage 3 · Georeferencing** | `georef.py` + `postprocess.py` | RANSAC + accuracy-weighted Umeyama `Sim(3)` to metric ENU / WGS84 / MSL; statistical outlier removal, Screened Poisson mesh (`depth=8`), and `0.25 m` DEM generation |
| **Stage 4 · Workstation & Export** | Flutter M3E App + FastAPI Sidecar (`:18765`) | WebSocket streaming to 60 FPS 3D viewport (up to 60k live / 80k final pts) & 2D DEM viewer, plus 1-click 9-format GIS / 3D / 3DGS export |

---

## Benchmarks

All numbers below are directly measured end-to-end on real handheld field video using an **NVIDIA RTX 4070 Laptop GPU (8 GB VRAM, Ada Lovelace SM 8.9)**—zero synthetic projections.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks-light.svg" />
    <img alt="GeoRelief 1,500-Frame Long-Sequence Stability and VGGT-1B Hardware FP8 Benchmarks" src="docs/assets/benchmarks-light.svg" width="100%" />
  </picture>
</p>

### 1. 1,500-Frame Long-Sequence Stability (`DA3-Base @ 308²`)

| Metric | Unoptimized Baseline | `O(1)` KV-SLAM | Gain / Notes |
| :--- | :---: | :---: | :--- |
| Total Wall Time (1,500 frames) | `231.0 s` | **`160.6 s`** | **-30.5% runtime** |
| Mean End-to-End Throughput | `7.20 FPS` | **`9.53 FPS`** | **+32.4% throughput** |
| Segmented FPS (`1→300` to `1200→1500`) | Late-stage decay | **`8.94 → 9.74 FPS`** | Flat-to-rising, zero slowdown |
| GPU VRAM Footprint | Grows with length | **`514–681 MB`** | Constant `O(1)` via CPU history offload |
| Median KF Scale / KF Jumps | — | **`1.000` / `0` jumps** | Sliding-window PGO + rollback guard |

### 2. Multi-Backbone & VGGT-1B Hardware FP8 vs. BF16 End-to-End SLAM (RTX 4070 8 GB, `target_fps = 10.0`)

> Native hardware FP8 (`float8_e4m3fn` via `torch._scaled_mm`) activates automatically on Ada / Hopper / Blackwell GPUs (`SM ≥ 8.9`, e.g., RTX 40/50 series). All `aggregator` and `camera_head` linear layers are quantized to FP8—cutting model weight VRAM from `2.48 GB` (BF16) to **`1.28 GB` (`-48%`)**—while preserving `ref_cam_tokens` (~24 KB) in the `CameraHead` KV-Cache to eliminate `S = 1` pose collapse. Combined with cuDNN FlashAttention and cached 2D RoPE, `308²` (`N = 6`) achieves `build_cache = 374 ms` and pure `query_cache` tracking at **`90 ms/frame` (~11.1 FPS)**.

| Backbone & Precision | Resolution (Effective) | Frames | End-to-End SLAM FPS | Keyframes | Peak Alloc VRAM (Reserved) | Jumps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DA3-Base`** (BF16, default) | `308²` | 1,500 | **`9.53 FPS`** | Long seq | **`0.67 GB`** (`514–681 MB`) | **`0`** |
| **`VGGT-1B`** (**Hardware FP8**) | `224²` (`168×294`) | 200 | **`5.27 FPS`** (`49.6 s`) | `50 / 200` | **`1.93 GB`** (`2.13 GB`) | **`0`** |
| **`VGGT-1B`** (**Hardware FP8**) | `308²` (`238×406`) | 200 | **`4.64 FPS`** (`56.1 s`, **+6.7%**) | `45 / 200` | **`2.65 GB`** (`3.07 GB`, **-25.9%**) | **`0`** |
| `VGGT-1B` (Native BF16) | `308²` (`238×406`) | 200 | `4.35 FPS` (`58.1 s`) | `42 / 200` | `3.58 GB` (`3.89 GB`) | `0` |
| **`VGGT-1B`** (**Hardware FP8**) | `512²` (`378×686`) | 30 | **`1.91 FPS`** (`27.1 s`) | `8 / 30` | **`4.93 GB`** (`6.31 GB`)<sup>†</sup> | **`0`** |

<sup>†</sup> `VGGT-1B FP8 @ 512²` reconstructs 139,873 points with median scale `1.000`, fitting cleanly inside 8 GB VRAM with zero host-memory spill.

### 3. LoopVGGT Looped Inference & PanoVGGT 360° Benchmarks (RTX 4070 8 GB)

| Backbone | LoopVGGT Preset (Paper Default) | Raw → Loop Query / Window Time | Peak VRAM (Raw → Loop) | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **`DA3-Base`** | Single-view block `[2, 2] × K=3` | **`13 ms → 12 ms`** | `754 MB → 809 MB` | Pre-alt token cache + CUDA Graph: effectively zero overhead |
| **`VGGT-1B` (FP8)** | Pair window `[5, 8] × K=4` | **`36 ms → 46 ms`** | `1,898 MB → 2,197 MB` | Paper HiRoom F1 `+6.64`; instant hot-toggle with no reload |
| **`VGGT-Ω` (FP8)** | Pair window `[8, 9] × K=4` (Patch, `β=0.125`) | **`24 ms → 27 ms`** | `1,624 MB → 1,814 MB` | Only **+3 ms** with CUDA Graph; camera/register tokens anchored |
| **`PanoVGGT`** (`308×616`) | Spherical pairs `[4, 8] × K=3` (4-frame win) | **`332 ms → 440 ms`** | `1,912 MB → 1,962 MB` | 6-frame E2E: `1.12M` pts + 6-face TSDF bake in `9.1s` (**`90.5%`** HD texture) |

---

## Quick Start

### One-Click Prebuilt Releases (Recommended)

Download ready-to-use binaries from **[GitHub Releases v1.7.9](https://github.com/chengxixian/GeoRelief/releases/tag/v1.7.9)**:

| Platform | Direct Download | Size | Highlights |
| :--- | :--- | :---: | :--- |
| **Android Field App**<br />(Android 8.0+, API 26+) | [**`GeoRelief-v1.7.3-release.apk`**](https://github.com/chengxixian/GeoRelief/releases/download/v1.7.9/GeoRelief-v1.7.3-release.apk) | `13.26 MiB` | V2+V3 release-signed (`versionCode = 10`, cert SHA-256 `599491f8…8eab`); **100 Hz magnetometer-free 6-axis IMU (`imu.jsonl`)**, **Camera2 per-frame hardware timestamps (`video_frames.jsonl`)**, **30 Hz telemetry & locked 30 FPS recording** |
| **Windows Workstation**<br />(Windows 10/11 x64) | [**`GeoRelief-Desktop-Setup-x64.exe`**](https://github.com/chengxixian/GeoRelief/releases/download/v1.7.9/GeoRelief-Desktop-Setup-x64.exe) | `19.01 MiB` | **`v1.7.9`** open-source NSIS 3 per-user installer (**no admin UAC**); includes **LoopVGGT**, **PanoVGGT 360°**, **4K TSDF auto-baking**, and **CUDA/ROCm dual-runtime**; overwrite-safe upgrades |

**3-Step Field-to-3D Workflow:**
1. **Capture on Android**: Open GeoRelief Camera, toggle **SLAM Scan**, walk smoothly around your site, and export a **Survey ZIP v2** from the Records tab (standard handheld MP4/MOV clips are also supported).
2. **Guided PyTorch Setup**: Launch **GeoRelief Desktop**. The built-in M3E Setup Wizard detects NVIDIA GPUs and installs **CUDA 12.6 GPU** (~2.6 GB) or **CPU-only** (~300 MB) PyTorch in one click (with optional mirror acceleration). You can switch `Auto / GPU CUDA / CPU` or reinstall PyTorch anytime in **Settings**.
3. **Reconstruct & Export**: Drop in your Survey ZIP or video, pick a backbone and resolution (default `DA3-Base @ 308²`), inspect the live 60 FPS 3D cloud & 2D DEM, and export to any of 9 formats.

### Developer Source Build

<details>
<summary><strong>Android Field Client (Kotlin + Jetpack Compose M3E)</strong></summary>

Prerequisites: JDK 17, Android SDK (`compileSdk = 37`, `targetSdk = 35`, `minSdk = 26`).

```bash
# Run all unit tests (sensor fusion, KV-SLAM capture writer, ZIP v2 export)
./gradlew :app:testDebugUnitTest

# Build unsigned Release APK
./gradlew :app:assembleRelease
```

For signed release builds, supply keystore credentials via environment variables (or a git-ignored local `keystore.properties`)—never commit secrets:

```powershell
$env:GEORELIEF_KEYSTORE_FILE = "path/to/your-release.jks"
$env:GEORELIEF_KEYSTORE_PASSWORD = "<your-keystore-password>"
$env:GEORELIEF_KEY_ALIAS = "<your-key-alias>"
$env:GEORELIEF_KEY_PASSWORD = "<your-key-password>"
./gradlew :app:assembleRelease
```

</details>

<details>
<summary><strong>Python KV-SLAM Reconstruction Engine (FastAPI Sidecar &amp; Tests)</strong></summary>

Prerequisites: Python 3.11+, optional NVIDIA CUDA 12.6 GPU (RTX 40/50 automatically enables native FP8).

```bash
# Create an isolated virtual environment
python -m venv .venv

# Install PyTorch (CUDA 12.6 example; for CPU-only use https://download.pytorch.org/whl/cpu)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# Install KV-SLAM engine dependencies & default Depth Anything 3 (Apache-2.0) backbone
pip install -r desktop/engine/requirements.txt
pip install --no-deps https://github.com/ByteDance-Seed/Depth-Anything-3/archive/refs/heads/main.zip

# Run end-to-end geometry / PGO / KV-Cache / georeferencing verification suite
python desktop/engine/tests/test_kv_slam_e2e.py

# Launch the local FastAPI + WebSocket sidecar manually (default 127.0.0.1:18765)
cd desktop/engine
python -m uvicorn server.app:app --host 127.0.0.1 --port 18765
```

</details>

<details>
<summary><strong>Flutter Windows Workstation &amp; NSIS 3 Installer</strong></summary>

Prerequisites: Flutter SDK (Dart `^3.10.0`), Visual Studio 2022 (Desktop development with C++), NSIS 3.x.

```powershell
# 1. Analyze, test, and build the Flutter Windows x64 Release binary
cd desktop/app
flutter pub get
flutter analyze
flutter test
flutter build windows --release

# 2. From repository root, build the lightweight online installer (desktop/installer/dist/GeoRelief-Desktop-Setup-x64.exe)
cd ../..
powershell -ExecutionPolicy Bypass -File desktop/installer/build_installer.ps1

# Optional: pass -SkipFlutterBuild to reuse an existing build, or -OfflineBundle for a self-contained offline installer (GeoRelief-Desktop-Offline-Setup-x64.exe)
powershell -ExecutionPolicy Bypass -File desktop/installer/build_installer.ps1 -SkipFlutterBuild -OfflineBundle
```

</details>

<details>
<summary><strong>Platform Highlights &amp; Release History (v1.4.0 – v1.7.9)</strong></summary>

- **v1.7.9**: Added **LoopVGGT (`arXiv:2611.38227`, MIT) training-free looped inference** — zero extra model weights, one-click Workspace toggle replaying damped-Euler transformer block windows across `DA3-Small/Base`, `VGGT-1B FP8`, `VGGT-Ω FP8` (`patch` scope + `β=0.125` anchor), `π³X`, and `PanoVGGT`, fully compatible with KV-Cache and CUDA Graph replay.
- **v1.7.8**: Full **PanoVGGT (MIT) 360° equirectangular panorama 3D reconstruction** — `2:1` aspect & non-square SAR validation, 64-frame trial mode, VRAM-adaptive overlapping sliding-window `Sim(3)` stitching with exact window-scale `gamma_w` PGO edges, spherical de-ghosting, tiled 6-face cube-map `VoxelBlockGrid` TSDF meshing, and spherical Z-buffer 360° HD texture projection (preserving full `z ≤ 0` back hemisphere).
- **v1.7.7**: Fixed legacy 15 Hz Euler gimbal-lock compass 180° flips; unlocked **1.2M-point dense clouds + 1M-point `GRPC` binary D3D11 streaming**; upgraded sparse `VoxelBlockGrid` TSDF (`8³` blocks, 260k tris, 4K atlas) + optional pure-PyTorch `NeuralSDF`; integrated **AMD ROCm side-by-side runtime**, **VRAM-adaptive `CacheWindow`**, **dense local frame replay**, and **cross-checked RGB-D pose refinement**.
- **v1.7.5 / v1.7.6**: Launched **automatic UV-textured 3D mesh baking** (debris pruning + plane/cylinder fitting + Open3D UVAtlas + native HD multi-view texture projection + center-outward D3D11 radial morph) and raw per-keyframe `raw_ply` export.
- **v1.7.4**: Improved desktop point cloud fusion so live previews and exports share identical multi-view consistency checks.
- **v1.7.3**: **End-to-End Android + Desktop VIO Precision Upgrade** — Android adds `SlamImuRecorder` (**100 Hz magnetometer-free 6-axis `TYPE_GAME_ROTATION_VECTOR` quaternions + raw gyro/linear accel in `imu.jsonl`**), Camera2 `onCaptureStarted` **per-frame hardware exposure timestamps (`video_frames.jsonl`, `< 1 ms` shared-clock sync)**, **30 Hz telemetry matching locked 30 FPS video**, and GNSS freshness metadata; Desktop consumes `100 Hz` IMU + true container PTS (eliminating VFR drift and `15 Hz` frame-rate mismatch), adding **VIO complementary fusion + `±4.5°` bounded-rotation 3D pointmap ICP refinement + 5 ms online clock refinement + in-graph barometer altitude & fresh GNSS position priors**.
- **v1.7.2**: Upgraded to **Sensor-Authoritative KV-SLAM** — 3D camera orientation and gravity level are driven directly by recorded 15 Hz GeoRelief telemetry (`0.00°` median gravity error, `< 1°` heading error) with **Known-Rotation 3D Pointmap Translation Alignment (`SENSOR_LOCK`)** and **barometer/GNSS/velocity anti-lockout bridging (`SENSOR_BRIDGE`)**, permanently eliminating both AI direction drift explosions and freeze-on-LOST point cloud stalls; refactored responsive HUD layouts across the 3D viewport, workspace progress/rewind strips, DEM bar, and export cards to eliminate overlapping controls on split/compact windows.
- **v1.7.1**: Added **manual video orientation override with live preview thumbnail** (`Auto / +90° / 180° / 270°`), IMU-verified upright override for stale MP4 rotation metadata, startup button-tap swing skipping & IMU calibration self-healing; added **native Direct3D 11 iGPU hardware 3D point cloud renderer** (with automatic dGPU/Canvas fallback + Windows GPU preference retention); added **single-axis X/Y/Z rotation lock** (`Lock X/Y/Z` + single-axis gizmo handle drag) and strict anti-explosion gating.
- **v1.7.0**: **Anti-poisoning 3-axis IMU horizontal/vertical hard gate & active drift stabilization**, freeze-on-LOST global relocalization + automatic poisoned-keyframe rollback; **manual Pause & Time-Travel Keyframe Rewind** (slider rewind + skip glitch frames + live preview resume); **3D camera frustums & ZIP survey markers** + synchronized **Follow-Video** view; Blender-style XYZ quaternion orbit & interactive navigation gizmo; GPU-saturated inference pipeline + leak-free multi-model VRAM unloading; upgraded Android GNSS/barometer/compass fusion & landscape attitude logging.
- **v1.6.0**: Full KV-SLAM mobile acquisition integration (dual-mode Camera2, EIS-off 30fps video + 15 Hz telemetry + intrinsics, SQLite v4, ZIP v2) and GeoRelief Desktop (Flutter M3E workstation, GPU/CPU switcher, in-app PyTorch setup, RTX 40/50 hardware FP8 acceleration, 9-format export, overwrite-safe NSIS installer).
- **v1.5.0 / v1.5.1**: Monochrome isometric relief prism adaptive icon; decoupled high-frequency orientation vs. GNSS/baro telemetry streams; Keep-Alive tab shell with `GeoMotion` spring physics; async pre-baked 2D topo canvas & dedicated EGL14 `TextureView` 3D terrain engine.
- **v1.4.0**: One-click Survey ZIP export/sharing and static control-point MAD outlier rejection + inverse-variance adjustment (≥5 observations).

</details>

---

## Model Matrix

GeoRelief maintains strict **GNU GPL v3.0 license separation**: **zero non-commercial or restricted third-party model weights or upstream packages are bundled** in this repository or in any prebuilt installer. Commercial-friendly Apache-2.0 backbones are the default; opt-in third-party models require explicit in-app license consent before users pull weights directly from HuggingFace.

| Backbone / Component | Upstream Source | License | Commercial OK | Bundled | Download / Rec. VRAM | Role & Highlights |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`DA3-Small`** | `depth-anything/DA3-SMALL` | `Apache-2.0` | Yes | Opt-in DL | `~131 MB` / ≥ 4 GB | Ultra-fast preview, 100% GPL v3 compatible, ideal for 4–8 GB GPUs or rapid screening |
| **`DA3-Base`** (**Default**) | `depth-anything/DA3-BASE` | `Apache-2.0` | Yes | Opt-in DL | `~516 MB` / ≥ 6 GB | **Default balanced model**: GPL v3 compatible, `9.53 FPS` at `~0.67 GB` VRAM on 8 GB GPUs |
| **`PanoVGGT`** (**360° Panorama**) | `YijingGuo/PanoVGGT` | `MIT / Apache-2.0` | Yes | Opt-in DL | `~3.76 GB` / ≥ 6 GB | **360° equirectangular specialist**: GPL v3 compatible; stitched `2:1` panoramas + 6-face TSDF baking |
| **`LoopVGGT`** (**Looped Refine**) | `Visionary-Laboratory/LoopVGGT` | `MIT` | Yes | Built-in | **`0 MB` (training-free)** | Damped-Euler inference-time block looping across all 6 backbones with zero extra weights |
| **`VGGT-Ω`** (`vggt-omega`) | `wincentIsMe/VGGT-Omega` | `FAIR-Noncommercial-v1` | **No** | **No** | `~4.58 GB` DL / ≥ 6 GB | Next-gen `patch_size=16` + Register Attention + dynamic scenes; **auto FP8 on RTX 40/50 (`1.22 GB` weights)**; consent-gated pull |
| **`VGGT-1B`** | `facebook/VGGT-1B` | `Meta VGGT-License` | No (AUP) | **No** | `~4.8 GB` DL / ≥ 6 GB | 1.26B 72-layer ViT-L; **auto FP8 on RTX 40/50 (`SM ≥ 8.9`, `1.28 GB` weights)**; consent-gated on-demand pull |
| **`π³X`** (`pi3x`) | `yyfz233/Pi3X` | `CC-BY-NC-4.0` | **No** | **No** | `~5.19 GB` / ≥ 8 GB | Paper-original SOTA backbone; strictly non-commercial, consent-gated user download from HF |
| **VPR Loop Closure** | `DINOv2-GeM` / `serizba/salad` | Built-in / `GPL-3.0` | Yes (GPL v3) | Built-in / Opt | `0 MB` / Opt | Zero-overhead mean-centered `DINOv2-GeM` default; optional GPL-3.0 `SALAD` |

---

## Export Ecosystem

Reconstruct once and export to **10 standard GIS, 3D modeling, SLAM evaluation, and neural rendering formats** from the desktop **Models & Export** tab:

| # | Format | Output Pattern | Specification & Payload | Downstream Ecosystem |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **GLB (Auto-Baked)** | `*_baked.glb` | Single-file glTF 2.0 binary with embedded **1K/2K/4K HD UV photo atlas** (TSDF / 6-face pano TSDF / NeuralSDF) | Windows 3D Viewer · Blender · Web 3D |
| 2 | **OBJ + Texture Pack** | `*_baked.{obj,mtl,png}` | Regularized high-res triangle mesh + complete UV diffuse texture bundle | Blender · MeshLab · Engineering CAD |
| 3 | **PLY (Dense Fused)** | `*_cloud.ply` | Binary little-endian full de-ghosted RGB point cloud (up to 1.2M pts, unclipped) | CloudCompare · MeshLab · Blender |
| 4 | **Raw PLY** | `*_raw_cloud.ply` | Unfiltered per-keyframe valid depth points (preserves full `z ≤ 0` back hemisphere for panoramas) | Research eval · Raw depth analysis |
| 5 | **XYZ** | `*_cloud.xyz` | Plain-text metric ENU `X Y Z R G B` coordinate table | GIS pipelines · CAD · Python/R scripts |
| 6 | **ASC DEM** | `*_dem.asc` | ESRI ASCII Grid high-resolution DEM (`0.25 m` default cell) | QGIS · ArcGIS · Global Mapper |
| 7 | **GeoJSON** | `*_trajectory.geojson` | WGS84 3D `LineString` trajectory with georeferencing RMSE metadata | GeoRelief Android · QGIS · WebGIS |
| 8 | **TUM** | `*_trajectory.tum` | Standard TUM camera trajectory (`timestamp tx ty tz qx qy qz qw`) | `evo` evaluation · SLAM benchmarks |
| 9 | **COLMAP 3DGS** | `*_colmap/{cameras,images,points3D}.txt` | Standard COLMAP sparse reconstruction (equirectangular header notes for 360° scans) | **3D Gaussian Splatting** · Nerfstudio |
| 10 | **`.kvmap`** | `*.kvmap` | Compressed project archive (`manifest.json`, `keyframe_poses.json`, `cloud.npz`; Windows file association) | GeoRelief Desktop reload & archival |

---

## Repository Structure

<details>
<summary><strong>Expand Verified Repository Layout (Android Client + Flutter M3E Workstation + KV-SLAM Engine + NSIS Installer)</strong></summary>

```text
GeoRelief/
├── LICENSE                                 # GNU GPL v3.0
├── README.md / README_EN.md                # Bilingual flagship documentation
├── docs/assets/                            # Adaptive dark/light SVG visuals
├── app/                                    # Android client (Kotlin + Jetpack Compose M3E + Camera2 + GLES2)
│   ├── build.gradle.kts                    # v1.7.0 (versionCode 9), minSdk 26, targetSdk 35
│   └── src/main/java/com/georelief/survey/
│       ├── MainActivity.kt                 # Permissions, Keep-Alive spring tab shell & camera overlay
│       ├── data/                           # SurveyDatabase (SQLite v4), SlamCaptureWriter, SurveyExporter (ZIP v2), PhotoMetadataHelper
│       ├── domain/                         # fusion/ (Kalman / NMEA / StaticAvg), geo/ (WGS84 ENU), model/, terrain/ (DEM / SurfacePatch)
│       ├── sensor/                         # GnssSurveyManager, BarometerManager, AccelerometerDriftGuard, CameraOrientationTracker
│       ├── service/                        # SurveyForegroundService (screen-off continuous telemetry)
│       └── ui/                             # screens/ (Survey, Topo2D, Terrain3D, Records, SurveyCamera), components/, theme/ (4 M3E palettes)
├── desktop/
│   ├── app/                                # Flutter Windows x64 M3E Workstation (1.7.4+1)
│   │   ├── pubspec.yaml
│   │   └── lib/                            # main.dart, models/, screens/ (workspace, models_export, setup_wizard, settings), services/, state/, theme/, widgets/ (3D viewport, 2D DEM)
│   ├── engine/                             # Python KV-SLAM + GeoRelief Georeferencing Engine
│   │   ├── requirements.txt & setup_runtime.ps1
│   │   ├── kv_slam/                        # config, pipeline, geometry, selector, pose_graph, loop_closure, georef, postprocess, backbones/{base,registry,da3_kv,vggt_kv,pi3x_kv}.py
│   │   ├── server/app.py                   # FastAPI + WebSocket local sidecar (port 18765)
│   │   └── tests/test_kv_slam_e2e.py       # End-to-end geometry / PGO / KV-Cache / georef verification suite
│   └── installer/                          # georelief_desktop.nsi (NSIS 3) & build_installer.ps1
└── scripts/
    └── env_georelief.ps1                   # Local development toolchain helper
```

</details>

---

## License

- **Core Source Code**: All original and integrated source code in this repository (Android field client, Flutter Windows workstation, KV-SLAM reconstruction engine, and NSIS packaging scripts) is released under the **[GNU General Public License v3.0 (GPL-3.0)](LICENSE)**.
- **Third-Party Model Compliance**: `DA3-Small` / `DA3-Base` are licensed under ByteDance Seed's `Apache-2.0`; `PanoVGGT` and `LoopVGGT` are released under `MIT / Apache-2.0` (GPL-3.0 compatible); `VGGT-Ω` is subject to `FAIR-Noncommercial-v1`; `VGGT-1B` is subject to Meta's `VGGT-License`; `π³X` weights are licensed under `CC-BY-NC-4.0` (non-commercial). Third-party weights and restricted upstream model packages remain strictly separated and are never bundled with this GPL v3 repository or its installers.

### Citation

If GeoRelief or its KV-SLAM / LoopVGGT engineering stack assists your research or field deployments, please cite the relevant papers and GeoRelief:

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
