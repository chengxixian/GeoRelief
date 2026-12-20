# 智绘地形 GeoRelief

基于 **Kotlin + Jetpack Compose (Material 3 Expressive) + OpenGL ES 2.0 + Camera2 + SQLite** 的高精度手机卫星定位地形测绘 Android 应用。通过融合手机多星座 GNSS 定位、NMEA/EGM2008 大地水准面高程改正、气压计锚定解耦滤波、静止抗漂移检测与应用内 Camera2 测绘相机，在移动走测或定点采样过程中实时重建区域 DEM 数字高程模型、等高线地形图、平面/坡面拟合模型与交互式三维地形模型。

> 安装包下载：[Releases v1.5.0](https://github.com/chengxixian/GeoRelief/releases/tag/v1.5.0)

---

## v1.5.0 丝滑性能优化、排版打磨与物理动效
- **全应用重组风暴与切页卡顿根治**：将高频旋转矢量姿态流（`orientation`）与 GNSS/气压遥测流解耦，移除 `MainActivity` 根部高频订阅；主界面改用 **Keep-Alive 保活页签容器**（纯 `graphicsLayer` 绘制层弹簧转场，非当前页签自动暂停传感器与呼吸动效，切页不销毁不重建、告别反复切页卡顿）。
- **二维地形图与纵断面后台预计算 + 批量绘制**：高程热力图预烘焙为单张 `Bitmap` GPU 纹理、等高线/轨迹/照片视场/纵断面全量移至 `Dispatchers.Default` 异步构建，数百至数千测点合并为单次 `drawPoints` 批量绘制，切入二维页零主线程阻塞。
- **三维地形 `TextureView` GPU 引擎与惯性交互**：改用 `TextureView` + 独立 EGL14 线程，保留着色器与缓冲跨页签秒开并完美融入 Compose 弹簧动画；高程夸张倍率移至顶点着色器 Uniform（`uExag`），滑块拖动零重建；新增轻滑惯性、平滑复位与自动环绕，隐藏或静止自动休眠省电。
- **照片缓存与异步导出**：为缩略图与详情预览接入 `LruCache` 内存缓存与平滑淡入，单独格式文件导出移至 IO 协程执行，大测区选点弹窗升级为 `LazyColumn`。
- **界面排版与 M3E 弹簧动效**：重构待机海拔主卡（同心等高线水印、三栏精度指标条、交互式校准状态、实时旋转指南针）、设置页双列快捷工具网格、二维三栏指标卡与记录页层次结构；全局引入 `GeoMotion` 弹簧按压反馈、呼吸信标、数字滚动、卡片交错入场、底部栏顺滑显隐、相机水平锁绿与快门弹压反馈。

## v1.4.0 测区打包

进入「记录」，选中测区后点击「保存 ZIP」或「分享 ZIP」。单项导出保留在「按格式单独导出」中。压缩包包含定位信息与原图，请先确认分享范围。

- `photos/` 保存原始 JPEG。通过 `survey.photos.csv` 中的文件名和测点 ID 关联 `survey.csv`。未定位照片可能没有对应测点。
- `survey.geojson` 包含测点与照片信息。有测点时提供 `survey.xyz`，有地形模型时提供 `survey.asc` 和 `survey.obj`。
- 若原图缺失，导出会提示失败。请删除未完成的目标文件。

静态控制点积累至少 5 次观测后，按水平与高程偏差的中位数筛除突跳，再按观测方差加权。该方法针对孤立异常，无法消除持续的定位偏差。

## 核心技术亮点

### 1. 无漂移多传感器高精度定位与高程融合
- **气压锚定解耦卡尔曼高程滤波（`ElevationKalmanFilter`）**：
  - 测前及测中支持 **卫星 + 气压 5 秒抗差联合校准**（MAD 离群剔除 + 逆方差加权），锁定真实绝对海拔与气压偏置 `b`。
  - 以短中期重复性极高的气压高度作为实时主锚点（`h = baroAltM - b`），垂向移动过程绝不向气压偏置泄漏误差，消除反复上下移动后的累积漂移；GNSS 仅在静止/低动态时通过慢环解耦跟踪真实天气气压变化。
  - 引入基于 `verticalAccuracyMeters`、HDOP、参与解算卫星数、平均载噪比 $C/N_0$、双频信号（L1+L5 / B1+B2a / E1+E5a）与解算状态（单点 / DGPS / RTK）的自适应观测方差，配合 3 帧中值防风噪预滤波（`BarometerManager`）。
- **纯 GNSS + 静止锁定水平卡尔曼滤波（`HorizontalKalmanFilter`）**：
  - 加速度传感器（`AccelerometerDriftGuard`）仅用于判断设备是否静止以锁定静止期位置/高程，**绝不积分加速度或步态计步**，彻底避免水平/垂向累积漂移；同时拦截单帧多径跳变野值。
- **椭球高 → 海拔正高（Orthometric Height）转换**：
  - 优先解析 NMEA `$G*GGA` 正高与大地水准面差距 $N$（兼容差分/RTK 与 `$G*GST`）；Android 14+ 设备自动调用本地 EGM2008 `AltitudeConverter`。

### 2. 应用内 Camera2 定向测绘相机（v1.3.0 新增）
- **持续前台不中断定位**：应用内直接集成原生 **Camera2** 取景器（`SurveyCameraScreen`），不跳转第三方相机，保持 GNSS、气压计与旋转矢量姿态实时在线。
- **三维姿态与等效焦距解算（`OrientationMath` / `CameraOrientationTracker`）**：
  - 基于后置镜头光轴与地磁偏角真北修正的无万向节锁姿态解算，实时记录 **水平方位角（0°~360° 真北 / 八方位）**、**上下俯仰角（-90°~+90°，+仰拍/-俯拍）** 与横滚角。
  - 自动读取当前镜头物理焦距与传感器物理尺寸，按 35mm 全画幅对角线换算实时 **等效焦距**（支持超广角/主摄/长焦倍率切换与捏合缩放）及水平视场角（FOV）。
- **软件高精度坐标覆盖写入 & 经纬度文件命名（`PhotoMetadataHelper`）**：
  - 拍照后直接使用 GeoRelief 软件融合出的高精度经纬度和海拔覆盖写入照片 EXIF，并按 `纬度_经度.jpg` 命名保存（同步镜像至系统 `Pictures/GeoRelief/`）。
  - 拍照时自动编号（`P001`…）并记录对应的 `SurveyPoint` 测点，在二维等高线图上绘制视场角扇形、在三维地形上绘制带俯仰倾角的视线标柱。

### 3. 测绘作业、几何建模与标准导出
- **待机大数字 + 全屏实时地形预览**：待机界面突出大号等宽数字（`tnum`）海拔与极简控制；开始测绘后切换全屏实时等高线，支持息屏连续采集（`SurveyForegroundService`）及弹簧物理页签动效（`GeoMotion`）与预测性返回。
- **平地 / 坡面几何建模（`SurfacePatchEngine`）**：支持现场采点或从二维图/列表选取 ≥3 点拟合生成平地或坡面（含坡度、坡向与拟合 RMSE），并直接约束 DEM 栅格与三维渲染。
- **6 种标准 GIS / 3D / 照片索引导出**：支持 **CSV 测点表**、**照片位置方位表（`.photos.csv`）**、**GeoJSON (含 3D 轨迹与定位照片)**、**ESRI ASCII DEM (`.asc`)**、**Wavefront 3D Mesh (`.obj`)** 与 **ENU 点云 (`.xyz`)**。

### 4. Material 3 Expressive 视觉与个性化
- 采用 `MaterialExpressiveTheme` + `MotionScheme.expressive()`，支持在「设置」中切换 **明暗模式**（跟随系统 / 浅色 / 深色）与 **5 套配色方案**（莫奈动态 / 森野青 / 松石蓝 / 落日赭 / 暮山紫）。

---

## 项目结构

```text
app/src/main/java/com/georelief/survey/
├── MainActivity.kt                     # 权限管理、弹簧页签转场、预测性返回与相机浮层
├── domain/
│   ├── model/SurveyModels.kt           # 遥测、测区、测点、面片、照片与设置模型
│   ├── geo/GeoProjection.kt            # WGS84 局部 ENU 米制投影与测地距离
│   ├── fusion/
│   │   ├── ElevationKalmanFilter.kt    # 气压锚定解耦无漂移高程滤波器
│   │   ├── HorizontalKalmanFilter.kt   # 纯 GNSS + 静止锁定水平卡尔曼滤波器
│   │   ├── AltitudeCalibrator.kt       # 卫星+气压联合海拔及水平坐标校准器
│   │   ├── OrientationMath.kt          # 无万向节锁相机光轴方位/俯仰与等效焦距计算
│   │   ├── StaticAverager.kt           # 定点逆方差加权平差器
│   │   └── NmeaParser.kt               # NMEA GGA / GST 校验与解析
│   └── terrain/
│       ├── TerrainEngine.kt            # IDW DEM 栅格、Horn 坡度、Marching Squares 等高线
│       └── SurfacePatchEngine.kt       # 最小二乘平地/坡面拟合与凸包计算
├── sensor/
│   ├── BarometerManager.kt             # 三帧中值抗风噪 + 平滑气压采集
│   ├── AccelerometerDriftGuard.kt      # 加速度静止检测防漂移守卫
│   ├── CameraOrientationTracker.kt     # 旋转矢量真北修正与实时俯仰/方位跟踪
│   └── GnssSurveyManager.kt            # GNSS 位置、星历、NMEA、EGM2008 与融合协调器
├── service/SurveyForegroundService.kt  # 后台持续测绘前台服务与唤醒锁
├── data/
│   ├── SurveyDatabase.kt               # SQLite v3 测区、测点、面片与定向照片持久化
│   ├── PhotoMetadataHelper.kt          # 经纬度命名、软件坐标/高程覆盖 EXIF 与相册同步
│   ├── SurveyExporter.kt               # CSV / PHOTOS_CSV / GeoJSON / ASC / OBJ / XYZ 导出
│   └── DemoSurveyGenerator.kt          # 模拟山地丘陵演练数据生成器
└── ui/
    ├── SurveyViewModel.kt              # 采集/校准/拍照/面片状态机与地形重建
    ├── theme/
    │   ├── Theme.kt                    # M3E 表达性主题与莫奈/多色板配色
    │   └── GeoMotion.kt                # 弹簧物理运动与预测性返回令牌
    ├── components/
    │   ├── Terrain2DCanvas.kt          # 二维等高线、面片、照片视场角与测点选区画布
    │   ├── Terrain3DGLView.kt          # OpenGL ES 2.0 三维地形网格与三维拍照视线渲染
    │   ├── PhotoDetailDialog.kt        # 定位定向照片预览、参数核查与分享弹窗
    │   └── ElevationProfileChart.kt    # 融合高程 vs 原始 GNSS 纵断面对比图
    └── screens/
        ├── SurveyScreen.kt             # 待机大号海拔页、全屏测绘态与设置弹窗
        ├── SurveyCameraScreen.kt       # 应用内原生 Camera2 高精定位拍照界面
        ├── Topo2DScreen.kt             # 二维等高线与照片视场角分析页
        ├── Terrain3DScreen.kt          # 三维地形模型交互页
        └── RecordsScreen.kt            # 测区管理、照片画廊与多格式导出页
```

---

## 构建与单元测试

```bash
# 运行全部 18 项核心算法单元测试
./gradlew testDebugUnitTest

# 构建 Release APK
./gradlew assembleRelease
```
