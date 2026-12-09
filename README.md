# 智绘地形 GeoRelief (Android)

高精度手机卫星定位地形测绘 Android 应用，基于 Kotlin + Jetpack Compose (Material 3 Expressive + Monet 动态取色) + OpenGL ES 2.0 + SQLite 构建。

## 核心特性

- **双状态卡尔曼高程融合**：融合手机气压计高频相对高差变化与质量加权的 GNSS 绝对海拔，显著抑制手机端垂直定位抖动，并通过马氏距离门控剔除多径野值。
- **大地水准面正高改正**：优先解析 NMEA `$G*GGA` 正高与大地水准面差距（支持 RTK 固定解/浮点解/DGPS 与 `$G*GST`），并在 Android 14+ 自动通过系统 `AltitudeConverter` 进行本地 EGM2008 改正。
- **采集与全屏实时地形预览**：
  - 待机界面采用 M3E 表达性设计，突出大号海拔高度显示与极简操作（开始移动测绘 / 设置）。
  - 开始测绘后进入全屏实时等高线预览，左上角提供「结束测绘」快捷按钮，其余打点、定点平差（8s）、已知高程标定、步长参数与星历诊断统一收纳于设置面板。
- **DEM 与 Marching Squares 等高线 + OpenGL 三维模型**：局部 ENU 投影、精度加权 IDW 栅格化、Horn 坡度分析、等高线提取、沿程高程纵断面对比与交互式 3D 地形网格渲染。
- **多格式标准 GIS / 3D 导出**：支持 CSV、GeoJSON (3D)、ESRI ASCII Grid (`.asc`)、Wavefront `.obj` 与 ENU 点云 `.xyz`。
