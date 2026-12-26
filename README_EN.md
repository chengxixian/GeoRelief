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
  <strong>Open-Source End-to-End Mobile Terrain Surveying × Real-Time KV-SLAM 3D Reconstruction Suite</strong><br />
  Unified multi-sensor field acquisition, <code>O(1)</code> long-sequence &amp; hardware-FP8 real-time reconstruction, metric georeferencing, and 9-format GIS / 3D / 3DGS export
</p>

<p align="center">
  <a href="https://github.com/chengxixian/GeoRelief/releases/tag/v1.7.4"><img src="https://img.shields.io/badge/Release-v1.7.4-0F766E?style=flat-square&logo=github" alt="Release v1.7.4" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL--3.0-0D9488?style=flat-square&logo=gnu&logoColor=white" alt="License GPL-3.0" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Android-8.0%2B-3DDC84?style=flat-square&logo=android&logoColor=white" alt="Android 8.0+" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Windows-x64-0284C7?style=flat-square" alt="Windows x64" /></a>
  <a href="#architecture"><img src="https://img.shields.io/badge/Flutter-M3E-02569B?style=flat-square&logo=flutter&logoColor=white" alt="Flutter M3E" /></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/PyTorch-CUDA%20%2F%20FP8-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch CUDA/FP8" /></a>
  <a href="https://arxiv.org/abs/2612.00050"><img src="https://img.shields.io/badge/arXiv-2612.00050-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv:2612.00050" /></a>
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

**GeoRelief (智绘地形)** is a **GNU GPL v3.0** open-source suite bridging **multi-sensor Android field surveying** (Kotlin + Jetpack Compose M3E + Camera2 + OpenGL ES 2.0) and **real-time desktop 3D reconstruction** (Flutter M3E + training-free KV-SLAM engine). Capture multi-constellation GNSS, orthometric elevation, barometer, IMU pose, and EIS-free 30fps SLAM scans on a smartphone, then reconstruct true-metric point clouds, Screened Poisson meshes, high-resolution DEMs, and 3D Gaussian Splatting COLMAP datasets on an 8 GB consumer GPU—or CPU-only hardware.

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
      <strong>2. Training-Free KV-SLAM Engine (<code>O(1)</code> + Hardware FP8)</strong><br /><br />
      <ul>
        <li><strong>Alternating Global-Attention KV Caching</strong>: Full engineering implementation of <a href="https://arxiv.org/abs/2612.00050">KV-SLAM (arXiv:2612.00050)</a> featuring zero-sync batched GPU pointmap matching, greedy submodular historical view selection, Map Reuse verification, and unbiased symmetric-scale Huber IRLS <code>Sim(3)</code> alignment.</li>
        <li><strong>Constant-VRAM Long-Sequence Stability</strong>: <code>O(1)</code> 36-keyframe sliding-window local PGO + loop-triggered global PGO with scale/jump rollback protection—achieving <code>8.94 → 9.74 FPS</code>, flat <code>514–681 MB</code> VRAM, and <code>0</code> jumps across 1,500 frames.</li>
        <li><strong>Native RTX 40/50 Hardware FP8</strong>: Auto-enables <code>float8_e4m3fn</code> (<code>torch._scaled_mm</code>) on <code>SM ≥ 8.9</code> GPUs, compressing 1.26B <code>VGGT-1B</code> weights to <strong>1.28 GB</strong> (<code>-48%</code>) so <code>224² / 308² / 512²</code> run cleanly inside 8 GB VRAM.</li>
      </ul>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>3. Flutter M3E Desktop Workstation (Windows x64)</strong><br /><br />
      <ul>
        <li><strong>Unified Material 3 Expressive Design</strong>: 5 NavigationRail views (Workspace, 3D Cloud, 2D DEM, Models &amp; Export, Settings) sharing all 4 topographic palettes with Android (Forest Teal, Alpine Blue, Canyon Amber, Twilight Violet) plus Light/Dark/System modes.</li>
        <li><strong>Zero-Friction Device &amp; PyTorch Control</strong>: Live-synced <code>Auto / GPU CUDA / CPU</code> compute switcher across Workspace and Settings; built-in first-launch Setup Wizard and Settings installer for <strong>CUDA 12.6 GPU</strong> or lightweight <strong>CPU-only</strong> PyTorch with custom venv picker and optional mirror acceleration.</li>
        <li><strong>60 FPS Live Interactive Visualization</strong>: Local FastAPI + WebSocket sidecar (<code>127.0.0.1:18765</code>) streaming live 3D point clouds (RGB / Elevation Heatmap / Contour Bands) alongside a 12-band contour 2D DEM viewer.</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <strong>4. Metric Georeferencing &amp; 9-Format Export Ecosystem</strong><br /><br />
      <ul>
        <li><strong>RANSAC-Umeyama Metric Alignment</strong>: Accuracy-weighted <code>Sim(3)</code> registration automatically maps visual reconstructions into true-metric GeoRelief ENU, WGS84 geodetic coordinates, and orthometric MSL elevation.</li>
        <li><strong>9 Industry-Standard Formats</strong>: One-click export to <code>PLY</code> / <code>XYZ</code> dense clouds, <code>OBJ</code> / <code>GLB</code> de-ghosted Poisson meshes, <code>0.25 m</code> ESRI <code>ASC</code> DEMs, <code>GeoJSON</code> / <code>TUM</code> trajectories, <strong>COLMAP sparse reconstructions for 3D Gaussian Splatting</strong>, and <code>.kvmap</code> project archives.</li>
        <li><strong>Overwrite-Safe Non-Admin Installer</strong>: 100% open-source NSIS 3 per-user setup (~18.45 MB) that cleanly stops running app/sidecar processes during upgrades while preserving preferences, model caches, and Python runtimes.</li>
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

---

## Quick Start

### One-Click Prebuilt Releases (Recommended)

Download ready-to-use binaries from **[GitHub Releases v1.7.4](https://github.com/chengxixian/GeoRelief/releases/tag/v1.7.4)**:

| Platform | Direct Download | Size | Highlights |
| :--- | :--- | :---: | :--- |
| **Android Field App**<br />(Android 8.0+, API 26+) | [**`GeoRelief-v1.7.3-release.apk`**](https://github.com/chengxixian/GeoRelief/releases/download/v1.7.4/GeoRelief-v1.7.3-release.apk) | `13.26 MiB` | V2+V3 release-signed (`versionCode = 10`, cert SHA-256 `599491f8…8eab`); adds **100 Hz magnetometer-free 6-axis IMU (`imu.jsonl`)**, **Camera2 per-frame hardware timestamps (`video_frames.jsonl`)**, **30 Hz telemetry & locked 30 FPS recording** |
| **Windows Workstation**<br />(Windows 10/11 x64) | [**`GeoRelief-Desktop-Setup-x64.exe`**](https://github.com/chengxixian/GeoRelief/releases/download/v1.7.4/GeoRelief-Desktop-Setup-x64.exe) | `18.83 MiB` | Open-source NSIS 3 per-user installer (**no admin UAC**); **overwrite-safe upgrades** into existing folders (auto-stops app & `:18765` sidecar; preserves settings, models, and venv) |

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
<summary><strong>Android Surveying Highlights &amp; Release History (v1.4.0 – v1.7.4)</strong></summary>

- **v1.7.4** improves desktop point cloud fusion. Live previews and exports now use the same multi-view checks. Reprocess the original survey ZIP or video to update an existing scan.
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
| **`VGGT-Ω`** (`vggt-omega`) | `wincentIsMe/VGGT-Omega` | `FAIR-Noncommercial-v1` | **No** | **No** | `~4.58 GB` DL / ≥ 6 GB | Next-gen `patch_size=16` + Register Attention + dynamic scenes; **auto FP8 on RTX 40/50 (`1.22 GB` weights)**; consent-gated pull |
| **`VGGT-1B`** | `facebook/VGGT-1B` | `Meta VGGT-License` | No (AUP) | **No** | `~4.8 GB` DL / ≥ 6 GB | 1.26B 72-layer ViT-L; **auto FP8 on RTX 40/50 (`SM ≥ 8.9`, `1.28 GB` weights)**; consent-gated on-demand pull |
| **`π³X`** (`pi3x`) | `yyfz233/Pi3X` | `CC-BY-NC-4.0` | **No** | **No** | `~5.19 GB` / ≥ 8 GB | Paper-original SOTA backbone; strictly non-commercial, consent-gated user download from HF |
| **VPR Loop Closure** | `DINOv2-GeM` / `serizba/salad` | Built-in / `GPL-3.0` | Yes (GPL v3) | Built-in / Opt | `0 MB` / Opt | Zero-overhead mean-centered `DINOv2-GeM` default; optional GPL-3.0 `SALAD` |

---

## Export Ecosystem

Reconstruct once and export to **9 standard GIS, 3D modeling, SLAM evaluation, and neural rendering formats** from the desktop **Models & Export** tab:

| # | Format | Output Pattern | Specification & Payload | Downstream Ecosystem |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **PLY** | `*_cloud.ply` | Binary little-endian RGB dense point cloud (Open3D voxel + statistical outlier filtering) | CloudCompare · MeshLab · Blender |
| 2 | **XYZ** | `*_cloud.xyz` | Plain-text metric ENU `X Y Z R G B` coordinate table | GIS pipelines · CAD · Python/R scripts |
| 3 | **OBJ** | `*_mesh.obj` | Open3D Screened Poisson (`depth=8`, 5% density trim) de-ghosted mesh with vertex colors | Blender · MeshLab · Engineering CAD |
| 4 | **GLB** | `*_mesh.glb` | Single-file glTF 2.0 binary 3D mesh via Trimesh | Web 3D · Mobile viewers · Presentations |
| 5 | **ASC DEM** | `*_dem.asc` | ESRI ASCII Grid high-resolution DEM (`0.25 m` default cell, up to `320×320`) | QGIS · ArcGIS · Global Mapper |
| 6 | **GeoJSON** | `*_trajectory.geojson` | WGS84 3D `LineString` trajectory with georeferencing RMSE metadata | GeoRelief Android · QGIS · WebGIS |
| 7 | **TUM** | `*_trajectory.tum` | Standard TUM camera trajectory (`timestamp tx ty tz qx qy qz qw`) | `evo` evaluation · SLAM benchmarks |
| 8 | **COLMAP 3DGS** | `*_colmap/{cameras,images,points3D}.txt` | Standard COLMAP sparse reconstruction (up to 200k points) | **3D Gaussian Splatting** · Nerfstudio |
| 9 | **`.kvmap`** | `*.kvmap` | Compressed project archive (`manifest.json`, `keyframe_poses.json`, `cloud.npz`; Windows file association) | GeoRelief Desktop reload & archival |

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
- **Third-Party Model Compliance**: `DA3-Small` / `DA3-Base` are licensed under ByteDance Seed's `Apache-2.0`; `VGGT-1B` is subject to Meta's `VGGT-License`; `π³X` weights are licensed under `CC-BY-NC-4.0` (non-commercial). Third-party weights and restricted upstream model packages remain strictly separated and are never bundled with this GPL v3 repository or its installers.

### Citation

If GeoRelief or its KV-SLAM engineering stack assists your research or field deployments, please cite the original KV-SLAM paper and GeoRelief:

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

@software{georelief_suite,
  title   = {GeoRelief: Open-Source Mobile Multi-Sensor Terrain Surveying and Real-Time KV-SLAM 3D Reconstruction Suite},
  author  = {GeoRelief Contributors},
  version = {1.7.4},
  year    = {2026},
  license = {GPL-3.0},
  url     = {https://github.com/chengxixian/GeoRelief}
}
```
