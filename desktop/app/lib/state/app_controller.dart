// SPDX-License-Identifier: GPL-3.0-or-later
import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';
import 'package:flutter/material.dart';
import 'package:web_socket_channel/web_socket_channel.dart';

import '../models/slam_models.dart';
import '../services/d3d11_point_cloud_bridge.dart';
import '../services/engine_manager.dart';
import '../services/slam_api_client.dart';
import '../services/windows_native_bridge.dart';
import '../theme/georelief_theme.dart';

class AppController extends ChangeNotifier {
  final SlamApiClient api = SlamApiClient();
  late final EngineManager engine;

  GeoThemeMode themeMode = GeoThemeMode.system;
  GeoPalette palette = GeoPalette.forestTeal;

  /// Point cloud 3D renderer backend: 'igpu' (D3D11 prefer iGPU -> auto dGPU fallback),
  /// 'dgpu' (D3D11 discrete GPU), or 'cpu' (Dart Canvas fallback).
  String renderBackendMode = 'igpu';
  GpuAdapterReport gpuAdapters = const GpuAdapterReport();
  String windowsGpuPreference = 'auto'; // 'igpu' | 'auto' | 'dgpu' (Plan 1 retained!)

  SystemInfo? systemInfo;
  List<ModelInfo> models = const [];
  InspectInfo? inspectedInput;
  String? selectedSlamCapture;
  final SlamJobConfig jobConfig = SlamJobConfig();

  String? activeJobId;
  bool isRunning = false;
  bool isPaused = false;
  bool isRewinding = false;
  List<KeyframeCheckpoint> checkpoints = const [];
  SlamProgress progress = const SlamProgress();
  SlamSummary? lastSummary;
  PointCloudBuffer pointCloud = PointCloudBuffer.empty();
  BakedMeshBuffer? bakedMesh;
  int bakeRevision = 0;
  bool isBaking = false;
  double bakeProgress = 0.0;
  String bakeMessage = '';
  Uint8List? liveVideoFrame;
  DemGridData? demGrid;
  Map<String, String> lastExportedFiles = const {};
  String? bannerMessage;

  WebSocketChannel? _ws;
  Timer? _modelPollTimer;
  Timer? _bakePollTimer;
  bool _refreshingSystem = false;
  DateTime _lastUiNotify = DateTime.fromMillisecondsSinceEpoch(0);
  final _livePoints = LivePointBuffer();
  final List<List<double>> _streamTraj = [];
  final List<List<double>> _streamKfs = [];
  final List<List<double>> _streamKfMats = [];
  List<double>? _streamCurrentMat;


  AppController() {
    engine = EngineManager(api);
    engine.addListener(_onEngineChanged);
  }

  Future<void> init() async {
    await _loadPrefs();
    unawaited(_initGpuAdapters());
    await engine.initialize();
  }

  Future<void> _initGpuAdapters() async {
    final report = await D3D11PointCloudBridge.listAdapters();
    gpuAdapters = report;
    windowsGpuPreference = report.windowsGpuPreference;
    // Plan 1 retained automatically ONLY on hybrid machines that actually have an iGPU!
    // Desktops without an iGPU stay cleanly untouched ('auto') unless user explicitly changes it.
    final sp = await WindowsNativeBridge.loadSettings();
    final hasExplicitPref = sp.containsKey('win_gpu_pref');
    if (report.hasIgpu && !hasExplicitPref && windowsGpuPreference == 'auto') {
      windowsGpuPreference = await D3D11PointCloudBridge.setWindowsGpuPreference('igpu');
      await WindowsNativeBridge.saveSettings({'win_gpu_pref': windowsGpuPreference});
    }
    notifyListeners();
  }

  void _onEngineChanged() {
    if (engine.status == EngineLifecycle.settingUp) {
      systemInfo = null;
    } else if (engine.status == EngineLifecycle.ready && systemInfo == null && !_refreshingSystem) {
      refreshSystemAndModels();
    }
    notifyListeners();
  }

  Future<void> _loadPrefs() async {
    try {
      final sp = await WindowsNativeBridge.loadSettings();
      final tm = sp['theme_mode']?.toString();
      if (tm != null) {
        themeMode = GeoThemeMode.values.firstWhere((e) => e.name == tm, orElse: () => GeoThemeMode.system);
      }
      final pal = sp['palette']?.toString();
      if (pal != null) {
        palette = GeoPalette.values.firstWhere((e) => e.name == pal, orElse: () => GeoPalette.forestTeal);
      }
      final mir = sp['hf_mirror']?.toString();
      if (mir != null) {
        jobConfig.hfMirror = mir;
      }
      final cache = (sp['cache_frames'] as num?)?.toInt();
      if (cache != null && SlamJobConfig.cacheOptions.contains(cache)) {
        jobConfig.cacheFrames = cache;
      }
      final dev = sp['compute_device']?.toString();
      jobConfig.refinePoses = sp['refine_poses'] != false;
      if (dev == 'auto' || dev == 'cuda' || dev == 'rocm' || dev == 'cpu') {
        jobConfig.device = dev!;
      }
      final venv = sp['custom_venv_dir']?.toString();
      if (venv != null && venv.trim().isNotEmpty) {
        engine.customVenvDir = venv.trim();
      }
      final rb = sp['render_backend']?.toString();
      if (rb == 'igpu' || rb == 'dgpu' || rb == 'cpu') {
        renderBackendMode = rb!;
      }
      if (sp['enable_auto_bake'] is bool) {
        jobConfig.enableAutoBake = sp['enable_auto_bake'] as bool;
      }
      if (sp['enable_loop_vggt'] is bool) {
        jobConfig.enableLoopVggt = sp['enable_loop_vggt'] as bool;
      }
      final bts = (sp['bake_texture_size'] as num?)?.toInt();
      if (bts == 1024 || bts == 2048 || bts == 4096) {
        jobConfig.bakeTextureSize = bts!;
      }
      final bm = sp['bake_method']?.toString();
      if (bm == 'tsdf' || bm == 'neural_sdf') {
        jobConfig.bakeMethod = bm!;
      }
      notifyListeners();
    } catch (_) {}
  }

  Future<void> setThemeMode(GeoThemeMode mode) async {
    themeMode = mode;
    notifyListeners();
    await WindowsNativeBridge.saveSettings({'theme_mode': mode.name});
  }

  Future<void> setPalette(GeoPalette p) async {
    palette = p;
    notifyListeners();
    await WindowsNativeBridge.saveSettings({'palette': p.name});
  }

  Future<void> setHfMirror(String mirror) async {
    jobConfig.hfMirror = mirror;
    notifyListeners();
    await WindowsNativeBridge.saveSettings({'hf_mirror': mirror});
  }

  Future<void> setRenderBackendMode(String mode) async {
    if (mode != 'igpu' && mode != 'dgpu' && mode != 'cpu') return;
    renderBackendMode = mode;
    notifyListeners();
    await WindowsNativeBridge.saveSettings({'render_backend': mode});
  }

  Future<void> setAutoBakeEnabled(bool enabled) async {
    jobConfig.enableAutoBake = enabled;
    notifyListeners();
    await WindowsNativeBridge.saveSettings({'enable_auto_bake': enabled});
  }

  Future<void> setLoopVggtEnabled(bool enabled) async {
    jobConfig.enableLoopVggt = enabled;
    notifyListeners();
    await WindowsNativeBridge.saveSettings({'enable_loop_vggt': enabled});
  }

  Future<void> setBakeTextureSize(int size) async {
    if (size != 1024 && size != 2048 && size != 4096) return;
    jobConfig.bakeTextureSize = size;
    notifyListeners();
    await WindowsNativeBridge.saveSettings({'bake_texture_size': size});
  }

  Future<void> setBakeMethod(String method) async {
    if (method != 'neural_sdf' && method != 'tsdf') return;
    jobConfig.bakeMethod = method;
    notifyListeners();
    await WindowsNativeBridge.saveSettings({'bake_method': method});
  }

  Future<void> setWindowsGpuPreference(String mode) async {
    if (mode != 'igpu' && mode != 'auto' && mode != 'dgpu') return;
    windowsGpuPreference = await D3D11PointCloudBridge.setWindowsGpuPreference(mode);
    await WindowsNativeBridge.saveSettings({'win_gpu_pref': windowsGpuPreference});
    bannerMessage = '已更新 Windows 窗口合成 GPU 偏好（${mode == "igpu" ? "核显节能" : (mode == "dgpu" ? "独显高性能" : "系统默认")}），下次重启桌面端后生效';
    notifyListeners();
  }

  bool get engineReady => engine.status == EngineLifecycle.ready;

  bool get cudaAvailable => systemInfo?.cudaAvailable ?? engine.nvidiaDetected;

  bool get rocmAvailable => systemInfo?.rocmAvailable ?? false;
  bool get gpuAvailable => cudaAvailable || rocmAvailable;
  String get gpuDevice => (systemInfo?.gpuBackend == 'rocm' || rocmAvailable ||
      (systemInfo == null && jobConfig.device == 'rocm')) ? 'rocm' : 'cuda';

  Future<void> setPoseRefinement(bool enabled) async {
    if (isRunning) return;
    jobConfig.refinePoses = enabled;
    notifyListeners();
    await WindowsNativeBridge.saveSettings({'refine_poses': enabled});
  }

  bool get effectiveUsesCpu =>
      jobConfig.device == 'cpu' || (jobConfig.device == 'auto' && !gpuAvailable);

  String get effectiveDeviceSummary {
    if (jobConfig.device == 'cpu') {
      final cores = systemInfo?.cpuCores ?? 0;
      return cores > 0 ? 'CPU 模式（$cores 核）· 不占用显存' : 'CPU 模式 · 不占用显存';
    }
    if (gpuAvailable) {
      final name = systemInfo?.gpuName ?? engine.detectedGpuName;
      final vram = systemInfo != null && systemInfo!.vramTotalGb > 0
          ? ' (${systemInfo!.vramTotalGb} GB VRAM)'
          : '';
      final backend = rocmAvailable ? 'ROCm' : 'CUDA';
      return 'GPU $backend 加速 · $name$vram';
    }
    return 'GPU 未就绪，自动使用 CPU 计算';
  }

  Future<void> setCacheFrames(int frames) async {
    if (isRunning || !SlamJobConfig.cacheOptions.contains(frames)) return;
    jobConfig.cacheFrames = frames;
    notifyListeners();
    await WindowsNativeBridge.saveSettings({'cache_frames': frames});
  }

  Future<void> setComputeDevice(String device) async {
    if (device != 'auto' && device != 'cuda' && device != 'rocm' && device != 'cpu') return;
    if ((device == 'cuda' && !cudaAvailable) || (device == 'rocm' && !rocmAvailable)) {
      bannerMessage = '所选 GPU 运行时尚未通过自检，请在设置中检查诊断信息';
      notifyListeners();
      return;
    }
    jobConfig.device = device;
    notifyListeners();
    await WindowsNativeBridge.saveSettings({'compute_device': device});
  }

  Future<void> installOrSwitchPyTorch({
    required bool useCuda,
    bool useRocm = false,
    bool existingOnly = false,
    required bool useChinaMirror,
    required bool forceReinstallTorch,
    String? targetVenvDir,
  }) async {
    if (isRunning || isBaking) {
      bannerMessage = '请先停止当前三维重建任务，再安装或切换 PyTorch 运行时';
      notifyListeners();
      return;
    }
    final cleanVenv = targetVenvDir?.trim();
    await engine.runGuidedRuntimeSetup(
      useRocm: useRocm,
      existingOnly: existingOnly,
      useCuda: useCuda,
      useChinaMirror: useChinaMirror,
      forceReinstallTorch: forceReinstallTorch,
      targetVenvDir: cleanVenv,
    );
    if (engine.status == EngineLifecycle.ready) {
      await refreshSystemAndModels();
      bannerMessage = engine.statusMessage.startsWith('切换失败') ? engine.statusMessage : 'PyTorch 与 KV-SLAM 运行时已配置完成并就绪';
      notifyListeners();
    }
  }

  void notifyConfigChanged() => notifyListeners();

  void clearBanner() {
    bannerMessage = null;
    notifyListeners();
  }

  Future<void> refreshSystemAndModels() async {
    if (_refreshingSystem) return;
    _refreshingSystem = true;
    try {
      systemInfo = await api.getSystemInfo();
      if ((jobConfig.device == 'cuda' && !cudaAvailable) ||
          (jobConfig.device == 'rocm' && !rocmAvailable)) {
        jobConfig.device = 'auto';
      }
      models = await api.listModels();
      notifyListeners();
    } catch (e) {
      bannerMessage = '读取引擎信息失败: $e';
      notifyListeners();
    } finally {
      _refreshingSystem = false;
    }
  }

  Future<void> inspectPath(String path, {String? slamCaptureName}) async {
    if (!engineReady) {
      bannerMessage = '本地 KV-SLAM 引擎尚未就绪（${engine.statusMessage}）。请等待左下角变为【就绪】，或点击左侧【设置】安装/修复 PyTorch 运行时。';
      notifyListeners();
      return;
    }
    try {
      bannerMessage = null;
      inspectedInput = await api.inspectInput(path, slamCaptureName: slamCaptureName);
      jobConfig.videoRotationDeg = 0;
      jobConfig.panoTrial = false;
      if (slamCaptureName != null) {
        selectedSlamCapture = slamCaptureName;
      } else if (inspectedInput!.slamCaptures.isNotEmpty) {
        selectedSlamCapture = inspectedInput!.slamCaptures.first.dirName;
      } else {
        selectedSlamCapture = null;
      }
      notifyListeners();
    } catch (e) {
      bannerMessage = '解析输入失败: $e';
      notifyListeners();
    }
  }

  Future<void> startReconstruction() async {
    if (!engineReady) {
      bannerMessage = '本地 KV-SLAM 引擎尚未就绪（${engine.statusMessage}）。请先在【设置】中完成或修复 PyTorch 运行时安装。';
      notifyListeners();
      return;
    }
    final input = inspectedInput;
    if (input == null) {
      bannerMessage = '请先导入 GeoRelief 测区 ZIP、视频或图像文件夹';
      notifyListeners();
      return;
    }
    if (isRunning) return;

    try {
      bannerMessage = null;
      isRunning = true;
      isPaused = false;
      isRewinding = false;
      checkpoints = const [];
      lastSummary = null;
      bakedMesh = null;
      isBaking = false;
      bakeProgress = 0.0;
      bakeMessage = '';
      _bakePollTimer?.cancel();
      demGrid = null;
      liveVideoFrame = null;
      lastExportedFiles = const {};
      _livePoints.clear();
      _streamTraj.clear();
      _streamKfs.clear();
      _streamKfMats.clear();
      _streamCurrentMat = null;
      pointCloud = PointCloudBuffer.empty();
      progress = const SlamProgress(stage: 'loading', trackingStatus: 'INIT', message: '正在提交重建任务...');
      notifyListeners();

      final jobId = await api.startJob(
        input.sourcePath,
        jobConfig,
        slamCaptureName: selectedSlamCapture,
      );
      activeJobId = jobId;
      _subscribeJob(jobId);
    } catch (e) {
      isRunning = false;
      bannerMessage = '启动重建失败: $e';
      notifyListeners();
    }
  }

  Future<void> stopReconstruction() async {
    final id = activeJobId;
    if (id == null || !isRunning) return;
    try {
      isPaused = false;
      await api.stopJob(id);
      bannerMessage = '正在停止并保存当前已建图结果...';
      notifyListeners();
    } catch (e) {
      bannerMessage = '停止任务失败: $e';
      notifyListeners();
    }
  }

  Future<void> pauseReconstruction() async {
    final id = activeJobId;
    if (id == null || !isRunning || isPaused) return;
    try {
      await api.pauseJob(id);
      isPaused = true;
      notifyListeners();
    } catch (e) {
      bannerMessage = '暂停失败: $e';
      notifyListeners();
    }
  }

  Future<void> resumeReconstruction() async {
    final id = activeJobId;
    if (id == null || !isRunning || !isPaused) return;
    try {
      await api.resumeJob(id);
      isPaused = false;
      notifyListeners();
    } catch (e) {
      bannerMessage = '恢复重建失败: $e';
      notifyListeners();
    }
  }

  Future<void> rewindToKeyframe(
    int targetKfId, {
    int skipFrames = 0,
    int denseSeconds = 0,
    bool resumeAfter = false,
  }) async {
    final id = activeJobId;
    if (id == null || !isRunning) return;
    try {
      isRewinding = true;
      notifyListeners();
      await api.rewindJob(id, targetKfId, skipFrames: skipFrames, denseSeconds: denseSeconds);
      if (resumeAfter && isPaused) {
        await api.resumeJob(id);
        isPaused = false;
      }
      notifyListeners();
    } catch (e) {
      isRewinding = false;
      bannerMessage = '回溯关键帧失败: $e';
      notifyListeners();
    }
  }

  void _subscribeJob(String jobId) {
    _ws?.sink.close();
    final channel = api.connectJobStream(jobId);
    _ws = channel;

    channel.stream.listen(
      (event) {
        if (_ws != channel || jobId != activeJobId) return;
        try {
          final j = jsonDecode(event.toString()) as Map<String, dynamic>;
          final type = j['type']?.toString();
          if (type == 'progress') {
            final prevPaused = isPaused;
            progress = SlamProgress.fromJson(j);
            isPaused = progress.isPaused;
            if (isRewinding && (j['replace_cloud'] == true || progress.trackingStatus == 'REWIND' || progress.trackingStatus == 'PAUSED')) {
              isRewinding = false;
            }
            final rawCkpts = j['checkpoints'] as List?;
            if (rawCkpts != null) {
              checkpoints = rawCkpts
                  .whereType<Map>()
                  .map((m) => KeyframeCheckpoint.fromJson(Map<String, dynamic>.from(m)))
                  .toList();
            }
            final frameB64 = j['preview_frame_jpeg_b64']?.toString();
            if (frameB64 != null && frameB64.isNotEmpty) {
              try {
                liveVideoFrame = base64Decode(frameB64);
              } catch (_) {}
            }
            bool cloudUpdated = false;
            final replaceCloud = j['replace_cloud'] == true;

            final focal = j['preview_focal'] as List?;
            final lens = focal != null && focal.length == 2 && focal.every((n) => n is num && n.isFinite && n > 0)
                ? (x: (focal[0] as num).toDouble(), y: (focal[1] as num).toDouble())
                : pointCloud.previewFocal;
            final rawLatestMat = j['latest_pose_mat'] as List?;
            if (rawLatestMat != null && rawLatestMat.length >= 12) {
              _streamCurrentMat = rawLatestMat.take(12).map((v) => (v as num).toDouble()).toList();
              cloudUpdated = true;
            }

            if (replaceCloud) {
              _livePoints.clear();
              final allKfs = j['all_keyframes'] as List?;
              if (allKfs != null) {
                _streamKfs
                  ..clear()
                  ..addAll(allKfs
                      .whereType<List>()
                      .where((p) => p.length >= 3)
                      .map((p) => [(p[0] as num).toDouble(), (p[1] as num).toDouble(), (p[2] as num).toDouble()]));
              }
              final allKfMats = j['all_keyframe_mats'] as List?;
              if (allKfMats != null) {
                _streamKfMats
                  ..clear()
                  ..addAll(allKfMats
                      .whereType<List>()
                      .where((m) => m.length >= 12)
                      .map((m) => m.take(12).map((v) => (v as num).toDouble()).toList()));
              }
              final allTraj = j['all_trajectory'] as List?;
              if (allTraj != null) {
                _streamTraj
                  ..clear()
                  ..addAll(allTraj
                      .whereType<List>()
                      .where((p) => p.length >= 3)
                      .map((p) => [(p[0] as num).toDouble(), (p[1] as num).toDouble(), (p[2] as num).toDouble()]));
              }
              cloudUpdated = true;
            } else {
              final pose = j['latest_pose'] as List?;
              if (pose != null && pose.length >= 3) {
                _streamTraj.add([
                  (pose[0] as num).toDouble(),
                  (pose[1] as num).toDouble(),
                  (pose[2] as num).toDouble(),
                ]);
                if (_streamTraj.length > 4000) {
                  final thinned = <List<double>>[];
                  for (int i = 0; i < _streamTraj.length; i += 2) {
                    thinned.add(_streamTraj[i]);
                  }
                  _streamTraj
                    ..clear()
                    ..addAll(thinned);
                }
                cloudUpdated = true;
              }
              final kfPose = j['keyframe_pose'] as List?;
              if (kfPose != null && kfPose.length >= 3) {
                _streamKfs.add([
                  (kfPose[0] as num).toDouble(),
                  (kfPose[1] as num).toDouble(),
                  (kfPose[2] as num).toDouble(),
                ]);
                cloudUpdated = true;
              }
              final kfMat = j['keyframe_pose_mat'] as List?;
              if (kfMat != null && kfMat.length >= 12) {
                _streamKfMats.add(kfMat.take(12).map((v) => (v as num).toDouble()).toList());
                cloudUpdated = true;
              }
            }

            final px = j['point_batch_xyz'] as List?;
            final pr = j['point_batch_rgb'] as List?;
            final hasNewPoints = px != null && pr != null && px.isNotEmpty;
            if (hasNewPoints) {
              _livePoints.append(px, pr);
            }
            if (hasNewPoints || cloudUpdated) {
              final changed = hasNewPoints || replaceCloud;
              pointCloud = PointCloudBuffer(
                xyz: changed ? _livePoints.xyz : pointCloud.xyz,
                rgb: changed ? _livePoints.rgb : pointCloud.rgb,
                trajectory: List.of(_streamTraj),
                keyframes: List.of(_streamKfs),
                keyframeMats: List.of(_streamKfMats),
                currentPoseMat: _streamCurrentMat,
                previewFocal: lens,
                surveyPoints: pointCloud.surveyPoints,
                georefAligned: pointCloud.georefAligned,
                totalOriginalPoints: _livePoints.count,
              );
            }
            // Immediate repaint for new point batches, rewind/replace, or pause state flips;
            // throttle pure-tracking repaints to ~24 Hz so UI thread & GC stay smooth on long runs!
            final now = DateTime.now();
            if (hasNewPoints || replaceCloud || (isPaused != prevPaused) || now.difference(_lastUiNotify).inMilliseconds >= 40) {
              _lastUiNotify = now;
              notifyListeners();
            }
          } else if (type == 'completed') {
            isRunning = false;
            isPaused = false;
            isRewinding = false;
            if (j['summary'] is Map) {
              lastSummary = SlamSummary.fromJson(Map<String, dynamic>.from(j['summary'] as Map));
            }
            final autoBakePending = j['auto_bake_pending'] == true;
            if (autoBakePending) {
              isBaking = true;
              bakeProgress = 0.04;
              bakeMessage = '重建完成，正在自动烘焙三维贴图模型...';
            }
            notifyListeners();
            unawaited(_fetchFinalOutputs(jobId));
          } else if (type == 'bake_progress') {
            isBaking = true;
            bakeProgress = ((j['progress'] as num?)?.toDouble() ?? bakeProgress).clamp(0.0, 1.0);
            bakeMessage = (j['message'] ?? '正在自动烘焙三维模型...').toString();
            notifyListeners();
          } else if (type == 'bake_completed') {
            isBaking = false;
            bakeProgress = 1.0;
            bakeMessage = (j['message'] ?? '自动烘焙完成').toString();
            notifyListeners();
            unawaited(_fetchBakedMesh(jobId));
          } else if (type == 'bake_error') {
            isBaking = false;
            bakeProgress = 0.0;
            bakeMessage = '';
            bannerMessage = '自动烘焙失败（稠密点云已保留）: ${j['message']}';
            notifyListeners();
          } else if (type == 'error') {
            isRunning = false;
            isPaused = false;
            isRewinding = false;
            isBaking = false;
            bannerMessage = '重建出错: ${j['message']}';
            notifyListeners();
          }
        } catch (_) {}
      },
      onError: (err) {
        if (isRunning) {
          isRunning = false;
          bannerMessage = '与后端引擎连接中断: $err';
          notifyListeners();
        }
      },
    );
  }

  Future<void> _fetchFinalOutputs(String jobId) async {
    try {
      PointCloudBuffer cloud;
      var previewOnly = false;
      try {
        cloud = await api.getPointCloudBinary(jobId, maxPoints: 0);
        // Older engines clamp zero to one point. Never present that as the full map.
        if (cloud.count < cloud.totalOriginalPoints) {
          throw const FormatException('后端仅返回了部分点云');
        }
      } catch (_) {
        if (activeJobId != jobId || isRunning) return;
        previewOnly = true;
        try {
          cloud = await api.getPointCloudBinary(jobId, maxPoints: 1000000);
        } catch (_) {
          cloud = await api.getPointCloud(jobId, maxPoints: 180000);
        }
      }
      if (activeJobId != jobId || isRunning) return;
      pointCloud = cloud;
      _livePoints.clear();
      if (previewOnly && cloud.count < cloud.totalOriginalPoints) {
        bannerMessage = '完整点云加载失败，暂时预览 ${cloud.count} / ${cloud.totalOriginalPoints} 点。仍可导出完整点云。';
      }
      notifyListeners();
      final dem = await api.getDem(jobId);
      if (activeJobId != jobId || isRunning) return;
      demGrid = dem;
      await refreshSystemAndModels();
      notifyListeners();
    } catch (e) {
      if (activeJobId != jobId || isRunning) return;
      bannerMessage = '部分三维结果加载失败，仍可从导出中心保存完整点云。$e';
      notifyListeners();
    }
  }

  Future<void> _fetchBakedMesh(String jobId) async {
    try {
      final mesh = await api.getBakedMesh(jobId);
      if (mesh != null && mesh.isNotEmpty) {
        bakedMesh = mesh;
        bakeRevision++;
        bakeMessage =
            '已自动烘焙：${mesh.triangleCount} 面 · ${mesh.texWidth}×${mesh.texHeight} 贴图（${mesh.elapsedSec.toStringAsFixed(1)}s）';
        notifyListeners();
      }
    } catch (e) {
      bannerMessage = '加载烘焙三维模型失败: $e';
      notifyListeners();
    }
  }

  Future<void> triggerManualBake() async {
    final id = activeJobId;
    if (id == null || isRunning || isBaking) return;
    try {
      bannerMessage = null;
      isBaking = true;
      bakeProgress = 0.04;
      bakeMessage = '正在启动三维贴图烘焙...';
      notifyListeners();

      await api.triggerBake(
        id,
        textureSize: jobConfig.bakeTextureSize,
        method: jobConfig.bakeMethod,
      );
      _bakePollTimer?.cancel();
      _bakePollTimer = Timer.periodic(const Duration(milliseconds: 600), (timer) async {
        try {
          final st = await api.getBakeStatus(id);
          final status = (st['status'] ?? '').toString();
          bakeProgress = ((st['progress'] as num?)?.toDouble() ?? bakeProgress).clamp(0.0, 1.0);
          bakeMessage = (st['message'] ?? bakeMessage).toString();
          if (status == 'done') {
            timer.cancel();
            isBaking = false;
            bakeProgress = 1.0;
            notifyListeners();
            await _fetchBakedMesh(id);
          } else if (status == 'error') {
            timer.cancel();
            isBaking = false;
            bannerMessage = '烘焙失败: ${st['error'] ?? st['message']}';
            notifyListeners();
          } else {
            notifyListeners();
          }
        } catch (_) {}
      });
    } catch (e) {
      isBaking = false;
      bannerMessage = '启动烘焙失败: $e';
      notifyListeners();
    }
  }

  Future<void> triggerModelDownload(String modelId, {bool allowNoncommercial = false}) async {
    try {
      await api.downloadModel(
        modelId: modelId,
        hfEndpoint: jobConfig.hfMirror,
        allowNoncommercial: allowNoncommercial,
      );
      _startModelPolling();
    } catch (e) {
      bannerMessage = '模型下载失败: $e';
      notifyListeners();
    }
  }

  Future<void> triggerModelDelete(String modelId) async {
    try {
      await api.deleteModel(modelId);
      await refreshSystemAndModels();
    } catch (e) {
      bannerMessage = '删除模型失败: $e';
      notifyListeners();
    }
  }

  void _startModelPolling() {
    _modelPollTimer?.cancel();
    _modelPollTimer = Timer.periodic(const Duration(seconds: 1), (timer) async {
      await refreshSystemAndModels();
      final anyDownloading = models.any((m) => m.downloadStatus == 'downloading');
      if (!anyDownloading) {
        timer.cancel();
      }
    });
  }

  Future<Map<String, String>?> exportCurrentJob(String outputDir, List<String> formats) async {
    final id = activeJobId;
    if (id == null) {
      bannerMessage = '当前没有可导出的重建结果';
      notifyListeners();
      return null;
    }
    try {
      final files = await api.exportJob(id, outputDir, formats);
      lastExportedFiles = files;
      bannerMessage = '已成功导出 ${files.length} 项测绘/三维成果至 $outputDir';
      notifyListeners();
      return files;
    } catch (e) {
      bannerMessage = '导出失败: $e';
      notifyListeners();
      return null;
    }
  }

  @override
  void dispose() {
    _ws?.sink.close();
    _modelPollTimer?.cancel();
    _bakePollTimer?.cancel();
    engine.removeListener(_onEngineChanged);
    engine.dispose();
    super.dispose();
  }
}
