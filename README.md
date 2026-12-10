# 智绘地形 GeoRelief

基于 **Kotlin + Jetpack Compose (Material 3 Expressive) + OpenGL ES 2.0 + SQLite** 的高精度手机卫星定位地形测绘 Android 应用。通过融合手机多星座 GNSS 定位、NMEA/EGM2008 大地水准面高程改正、手机气压计高频相对高差与惯性/步态（ZUPT + 有界 PDR）传感器数据，在移动走测或定点采样过程中实时重建区域 DEM 数字高程模型、等高线地形图与交互式三维地形模型。

> 安装包下载：[Releases v1.1.0](https://github.com/chengxixian/GeoRelief/releases/tag/v1.1.0)

---

## 核心技术亮点

### 1. 三维惯性-气压-GNSS 高精度融合与水准面改正
- **垂向无漂移解耦卡尔曼高程滤波（`ElevationKalmanFilter`）**：
  - 结合 `TYPE_LINEAR_ACCELERATION` 与 `TYPE_ROTATION_VECTOR` 投影地球垂向加速度 $a_{\text{up}}$ 并经高通去直流滤波消除稳态零偏；快环 `[h, v_z]` 与慢环气压偏置 `b` 完全解耦，保证反复上下移动不产生累积高度漂移。
  - 引入基于 `verticalAccuracyMeters`、HDOP、参与解算卫星数、平均载噪比 $C/N_0$ 与解算状态（单点 / DGPS / RTK）的自适应观测方差，并通过 $3.5\sigma$ 马氏距离门控过滤多径跳变野值。
- **ZUPT 静止零速锁定 + 有界水平 PDR 步态推算（`HorizontalPositionFilter`）**：
  - 通过滑动窗线性加速度 RMS 自动识别静止状态（ZUPT），在静止打点时锁死垂向速度并阻尼水平抖动。
  - 结合 `TYPE_STEP_DETECTOR` 步态探测与无万向节锁双轴世界航向角 $\psi$ 进行 2D ENU 航位推算（仅在实时 GNSS 有效且确认步行节律时生效，相邻 GNSS 间最大推算偏移封顶 `2.5 m`），在线校准步长并用马氏距离门控过滤水平多径跳变。
- **椭球高 → 海拔正高（Orthometric Height）转换**：
  - 优先解析 NMEA `$G*GGA` 报文中的正高与大地水准面差距 $N$（兼容外置差分 / RTK 接收机，并解析 `$G*GST` 精度报文）。
  - 在 Android 14+ 设备上自动调用系统 `android.location.altitude.AltitudeConverter`（本地 EGM2008 模型，无需联网）。
- **多星座诊断与防误入**：实时统计北斗（BDS）、GPS、Galileo、GLONASS、QZSS 卫星数、平均 $C/N_0$、双频（L1+L5 / B1+B2a）与原始观测量支持，过滤未收敛 3D 定位前的无效 `0.0 m` 高程。

### 2. 测绘作业模式
- **全屏实时移动测绘**：待机界面突出大号海拔读数与极简控制（仅「开始移动测绘」与「设置」）；开始测绘后自动切换全屏实时地形等高线预览，左上角提供「结束测绘」快捷按钮，并启动前台定位服务（`SurveyForegroundService`）保障息屏连续采集。
- **自适应加密采样**：支持按水平步长（`1.0m / 1.5m / 3.0m / 5.0m`）或高差变化（$\Delta h \ge 0.15\text{–}1.0\text{m}$）自动加密打点，避免陡坡漏点。
- **定点高精度平差（8 秒）**：在关键控制点静止采样，按逆方差 $1/\sigma^2$ 加权平差并输出水平/垂直 $\sigma$ 评估。
- **已知高程水准点标定**：输入已知海拔即可立即校准基准高程并锁定气压偏置。

### 3. 地形重建、三维模型与标准导出
- **DEM 与等高线引擎（`TerrainEngine`）**：局部 WGS84 ENU 米制投影 $\rightarrow$ 精度加权 IDW 规则格网插值 $\rightarrow$ Horn $3\times3$ 坡度分析 $\rightarrow$ Marching Squares 主/次等高线提取与自动避让标注。
- **二维等高线与沿程纵断面**：支持缩放平移、可调等高距（`0.2m ~ 5.0m`）、分层设色、比例尺及「融合高精 vs 原始 GNSS」纵断面对比。
- **OpenGL ES 2.0 交互式三维地形**：支持山体阴影光照、单指旋转（向右滑动逆时针旋转）、双指缩放、高程夸张倍数调节（`0.8× ~ 5.0×`）、格网线框与三维航迹开关。
- **5 种标准 GIS / 3D 导出**：支持导出或分享 **CSV**、**GeoJSON (3D)**、**ESRI ASCII DEM (`.asc`)**、**Wavefront 3D Mesh (`.obj`)** 与 **ENU 点云 (`.xyz`)**。
- **室内模拟演练**：内置山地丘陵仿真数据集生成，便于室内无 GNSS 信号时直观体验等高线、三维模型与导出流程。

### 4. Material 3 Expressive 视觉与个性化
- 采用 `MaterialExpressiveTheme` + `MotionScheme.expressive()` 表达性动效与大圆角容器设计。
- 支持在「设置」面板自由切换 **明暗模式**（跟随系统 / 浅色 / 深色）与 **5 套配色方案**（莫奈动态壁纸取色 / 森野青 / 松石蓝 / 落日赭 / 暮山紫），设置实时生效并持久化保存。

---

## 项目结构

```text
app/src/main/java/com/georelief/survey/
├── MainActivity.kt                     # 权限管理、沉浸式主题与四页签导航
├── domain/
│   ├── model/SurveyModels.kt           # 遥测、测区、测点、主题配色与采样参数模型
│   ├── geo/GeoProjection.kt            # WGS84 局部 ENU 米制正反投影与测地距离
│   ├── fusion/
│   │   ├── ElevationKalmanFilter.kt    # 惯性+气压+GNSS 解耦无漂移高程滤波器
│   │   ├── HorizontalPositionFilter.kt # ZUPT 静止锁定 + 有界 PDR 水平卡尔曼滤波器
│   │   ├── StaticAverager.kt           # 定点逆方差加权平差器
│   │   └── NmeaParser.kt               # NMEA GGA / GST 校验与解析
│   └── terrain/TerrainEngine.kt        # IDW DEM 栅格、Horn 坡度、Marching Squares 等高线
├── sensor/
│   ├── BarometerManager.kt             # 气压传感器采集与风噪阻尼平滑
│   ├── InertialVerticalManager.kt      # 高通垂向线性加速度、双轴航向、ZUPT 与步态管理
│   └── GnssSurveyManager.kt            # GNSS 位置、星历、NMEA 与 EGM2008 协调器
├── service/SurveyForegroundService.kt  # 后台持续测绘前台服务与唤醒锁
├── data/
│   ├── SurveyDatabase.kt               # SQLite 测区与三维测点持久化
│   ├── SurveyExporter.kt               # CSV / GeoJSON / ASC / OBJ / XYZ 导出
│   └── DemoSurveyGenerator.kt          # 模拟山地丘陵演练数据生成器
└── ui/
    ├── SurveyViewModel.kt              # 采集状态机、地形异步重建与设置持久化
    ├── theme/Theme.kt                  # M3E 表达性主题与莫奈/多色板配色
    ├── components/
    │   ├── Terrain2DCanvas.kt          # 二维等高线与分层设色渲染画布
    │   ├── Terrain3DGLView.kt          # OpenGL ES 2.0 三维地形网格视图
    │   └── ElevationProfileChart.kt    # 融合高程 vs 原始 GNSS 纵断面对比图
    └── screens/
        ├── SurveyScreen.kt             # 待机大号海拔页、全屏测绘态与设置弹窗
        ├── Topo2DScreen.kt             # 二维等高线地形分析页
        ├── Terrain3DScreen.kt          # 三维地形模型交互页
        └── RecordsScreen.kt            # 测区管理、模拟演练与多格式导出页
```

---

## 构建与运行

### 环境要求
- JDK 17
- Android SDK（`compileSdk = 37.2`，`minSdk = 26`，`targetSdk = 35`）
- Gradle 9.6.0（项目已包含 Gradle Wrapper）

### 常用命令

```bash
# 调试版 APK 构建
./gradlew assembleDebug

# 运行核心算法单元测试（地理投影、卡尔曼滤波、NMEA 解析、DEM/导出）
./gradlew testDebugUnitTest
```

> [!NOTE]
> 外业实测时，建议在室外开阔地带等待数秒进入 3D 定位（建议参与解算卫星 $\ge 10$ 颗）后再开启「开始移动测绘」，并在关键地形拐点配合「设置 → 定点平差(8s)」或已知水准点标定，以获得最佳高程与等高线精度。
