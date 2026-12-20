# GeoRelief 智绘地形 v1.5.0（build 6）

> 发布日期：2026-12-20 · 版本号：`1.5.0`（`versionCode = 6`）· 沿用 GeoRelief 正式发行签名（证书 SHA-256 `599491f8…8eab`），可直接覆盖升级保留全部测绘记录与照片。

## 核心性能优化（消除前端卡顿）
- **Keep-Alive 保活页签与状态流解耦**：
  - 主界面弃用每次切页销毁重建整棵树的 `AnimatedContent`，改用 **Keep-Alive 保活页签容器**，在纯 `graphicsLayer` 绘制层完成弹簧滑动缩放转场，并预热二维地图缓存；切至非当前页签自动暂停其传感器订阅与无限循环动画。
  - 将 18Hz 旋转矢量三维姿态拆分至独立 `orientation` 流，气压 UI 更新按视觉变化阈值智能节流（保留卡尔曼全速滤波精度），移除 `MainActivity` 根部高频订阅；领域模型与 `TerrainModel` 全面标注 `@Immutable`，切换主题/配色不再误触发 DEM 重建。
- **二维等高线地图后台预计算 & 批量零分配渲染**（`Terrain2DCanvas`）：
  - 高程热力图预烘焙、等高线/轨迹合成、凸包预览、照片视场角计算与高程纵断面排序全部移至 `Dispatchers.Default` 异步构建，主线程零阻塞。
  - 将原先每帧数千次的网格 `drawRect` 与数百次 `drawCircle` 重构为单张 GPU 热力位图 + 2 次原生 `Matrix` 等高线绘制 + 单次批量 `drawPoints`，实时 GNSS 声呐脉冲抽离至独立叠加层。
- **三维 `TextureView` OpenGL 引擎升级**（`Terrain3DGLView`）：
  - 改用 `TextureView` + 独立 EGL14 线程，告别 `SurfaceView` 切页重建窗口造成的 SurfaceFlinger 卡顿与黑闪，保留 EGL 上下文、着色器与顶点缓冲跨页签秒开；隐藏或静止时线程自动休眠（0% CPU/GPU）。
  - 高程夸张倍率改为 GPU 顶点着色器 Uniform（`uExag`）实时缩放与法线重算，拖动滑块零 CPU 缓冲区重建、锁定满帧。
- **相册缓存与主线程解耦**（`PhotoDetailDialog` / `RecordsScreen` / `Topo2DScreen`）：
  - 新增 `PhotoThumbnailCache`（`LruCache`）与旋转中间位图回收，滚动照片画廊与切换页签即刻显示零卡顿。
  - 单项格式文件写入迁移至 `Dispatchers.IO` 协程；二维页列表选点弹窗改用 `LazyColumn` 支持海量测点流畅滚动。

## 排版打磨与新增物理动画效果
- **全新 `GeoMotion` 物理动效体系与通用动效组件**（`GeoMotion.kt` / `GeoMotionComponents.kt`）：
  - 全局按钮与卡片加入纯绘制层（`graphicsLayer`）弹簧按压缩放（`pressScale`）、呼吸状态信标（`PulsingBeacon`）、滚动数字计数（`RollingCountText`）、最短弧旋转罗盘图标（`RotatingCompassIcon`）、卡片交错入场（`StaggeredEntrance`）与雷达空状态动效（`ExpressiveEmptyState`）。
- **导航与模式切换**：底部导航栏选中图标弹簧放大 + 实线描边区分层次，进入/退出全屏测绘时导航栏与模式界面平滑滑移缩放切换；测绘相机浮层加入进出缩放淡入动效。
- **采集页与设置弹窗重构**：待机主卡加入同心等高线水印、平滑插值等宽海拔数字、三栏精度指标条、可点击切换的校准状态胶囊及并排测区/实时旋转罗盘胶囊；校准/平差/面片进度条采用弹簧展开收起与平滑进度插值；设置弹窗快捷操作整理为清晰双列工具网格与可旋转齿轮图标。
- **二维/三维分析增强**：二维地图新增弹簧视角回正动画、缩放倍率浮标、实况声呐扩散脉冲与渐变面积纵断面展开动画；三维视图新增单指轻滑惯性滑行、平滑复位动画、自动环绕展示开关及高程夸张快捷倍率胶囊（`1.0×` / `1.6×` / `3.0×`）。
- **相机取景与记录页优化**：人工地平线水平误差 ≤1.5° 时自动亮绿锁定提示，快门按钮加入弹簧按压反馈；记录页卡片支持选中态色彩渐变与 `animateItem` 列表位移动效，照片详情弹窗采用整齐的双栏键值表格排版。
