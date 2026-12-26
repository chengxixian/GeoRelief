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
  Uint8List? liveVideoFrame;
  DemGridData? demGrid;
  Map<String, String> lastExportedFiles = const {};
  String? bannerMessage;

  WebSocketChannel? _ws;
  Timer? _modelPollTimer;
  bool _refreshingSystem = false;
  DateTime _lastUiNotify = DateTime.fromMillisecondsSinceEpoch(0);
  final List<double> _streamXyz = [];
  final List<int> _streamRgb = [];
  final List<List<double>> _streamTraj = [];
  final List<List<double>> _streamKfs = [];
  final List<List<double>> _streamKfMats = [];
  List<double>? _streamCurrentMat;
  int _streamAccumulatedPoints = 0;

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
      final dev = sp['compute_device']?.toString();
      if (dev == 'auto' || dev == 'cuda' || dev == 'cpu') {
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

  Future<void> setWindowsGpuPreference(String mode) async {
    if (mode != 'igpu' && mode != 'auto' && mode != 'dgpu') return;
    windowsGpuPreference = await D3D11PointCloudBridge.setWindowsGpuPreference(mode);
    await WindowsNativeBridge.saveSettings({'win_gpu_pref': windowsGpuPreference});
    bannerMessage = '已更新 Windows 窗口合成 GPU 偏好（${mode == "igpu" ? "核显节能" : (mode == "dgpu" ? "独显高性能" : "系统默认")}），下次重启桌面端后生效';
    notifyListeners();
  }

  bool get engineReady => engine.status == EngineLifecycle.ready;

  bool get cudaAvailable => systemInfo?.cudaAvailable ?? engine.nvidiaDetected;

  bool get effectiveUsesCpu =>
      jobConfig.device == 'cpu' || (jobConfig.device == 'auto' && !cudaAvailable);

  String get effectiveDeviceSummary {
    if (jobConfig.device == 'cpu') {
      final cores = systemInfo?.cpuCores ?? 0;
      return cores > 0 ? 'CPU 模式（$cores 核）· 不占用显存' : 'CPU 模式 · 不占用显存';
    }
    if (cudaAvailable) {
      final name = systemInfo?.gpuName ?? engine.detectedGpuName;
      final vram = systemInfo != null && systemInfo!.vramTotalGb > 0
          ? ' (${systemInfo!.vramTotalGb} GB VRAM)'
          : '';
      return 'GPU CUDA 加速 · $name$vram';
    }
    return '未检测到可用 NVIDIA CUDA GPU，自动回退至 CPU 计算';
  }

  Future<void> setComputeDevice(String device) async {
    if (device != 'auto' && device != 'cuda' && device != 'cpu') return;
    if (device == 'cuda' && !cudaAvailable) {
      bannerMessage = '当前未检测到可用的 NVIDIA CUDA GPU，无法切换至 GPU 模式';
      notifyListeners();
      return;
    }
    jobConfig.device = device;
    notifyListeners();
    await WindowsNativeBridge.saveSettings({'compute_device': device});
  }

  Future<void> installOrSwitchPyTorch({
    required bool useCuda,
    required bool useChinaMirror,
    required bool forceReinstallTorch,
    String? targetVenvDir,
  }) async {
    if (isRunning) {
      bannerMessage = '请先停止当前三维重建任务，再安装或切换 PyTorch 运行时';
      notifyListeners();
      return;
    }
    final cleanVenv = targetVenvDir?.trim();
    if (cleanVenv != null && cleanVenv.isNotEmpty) {
      await WindowsNativeBridge.saveSettings({'custom_venv_dir': cleanVenv});
    }
    await engine.runGuidedRuntimeSetup(
      useCuda: useCuda,
      useChinaMirror: useChinaMirror,
      forceReinstallTorch: forceReinstallTorch,
      targetVenvDir: cleanVenv,
    );
    if (engine.status == EngineLifecycle.ready) {
      await refreshSystemAndModels();
      bannerMessage = 'PyTorch 与 KV-SLAM 运行时已配置完成并就绪';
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
      if (jobConfig.device == 'cuda' && !(systemInfo?.cudaAvailable ?? false)) {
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
      demGrid = null;
      liveVideoFrame = null;
      lastExportedFiles = const {};
      _streamXyz.clear();
      _streamRgb.clear();
      _streamTraj.clear();
      _streamKfs.clear();
      _streamKfMats.clear();
      _streamCurrentMat = null;
      _streamAccumulatedPoints = 0;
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

  Future<void> rewindToKeyframe(int targetKfId, {int skipFrames = 0, bool resumeAfter = false}) async {
    final id = activeJobId;
    if (id == null || !isRunning) return;
    try {
      isRewinding = true;
      notifyListeners();
      await api.rewindJob(id, targetKfId, skipFrames: skipFrames);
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

            final rawLatestMat = j['latest_pose_mat'] as List?;
            if (rawLatestMat != null && rawLatestMat.length >= 12) {
              _streamCurrentMat = rawLatestMat.take(12).map((v) => (v as num).toDouble()).toList();
              cloudUpdated = true;
            }

            if (replaceCloud) {
              _streamXyz.clear();
              _streamRgb.clear();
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
              const int maxStreamFloats = 300000; // 100,000 crisp live display points
              if (replaceCloud) {
                _streamAccumulatedPoints = px.length ~/ 3;
              } else {
                _streamAccumulatedPoints += px.length ~/ 3;
              }

              // Reservoir-style 2x thinning when approaching live display cap so new keyframes
              // ALWAYS keep rendering continuously instead of freezing mid-sequence!
              while (_streamXyz.length + px.length > maxStreamFloats && _streamXyz.length >= 6) {
                final thinnedXyz = <double>[];
                final thinnedRgb = <int>[];
                for (int i = 0; i + 2 < _streamXyz.length; i += 6) {
                  thinnedXyz.add(_streamXyz[i]);
                  thinnedXyz.add(_streamXyz[i + 1]);
                  thinnedXyz.add(_streamXyz[i + 2]);
                  thinnedRgb.add(_streamRgb[i]);
                  thinnedRgb.add(_streamRgb[i + 1]);
                  thinnedRgb.add(_streamRgb[i + 2]);
                }
                _streamXyz
                  ..clear()
                  ..addAll(thinnedXyz);
                _streamRgb
                  ..clear()
                  ..addAll(thinnedRgb);
              }

              for (final v in px) {
                _streamXyz.add((v as num).toDouble());
              }
              for (final v in pr) {
                _streamRgb.add((v as num).toInt());
              }
              pointCloud = PointCloudBuffer(
                xyz: Float32List.fromList(_streamXyz),
                rgb: Uint8List.fromList(_streamRgb),
                trajectory: List.of(_streamTraj),
                keyframes: List.of(_streamKfs),
                keyframeMats: List.of(_streamKfMats),
                currentPoseMat: _streamCurrentMat,
                totalOriginalPoints: _streamAccumulatedPoints,
              );
            } else if (cloudUpdated) {
              // O(1) trajectory & keyframe update on tracking frames without copying point buffers
              pointCloud = PointCloudBuffer(
                xyz: pointCloud.xyz,
                rgb: pointCloud.rgb,
                trajectory: List.of(_streamTraj),
                keyframes: List.of(_streamKfs),
                keyframeMats: List.of(_streamKfMats),
                currentPoseMat: _streamCurrentMat,
                surveyPoints: pointCloud.surveyPoints,
                georefAligned: pointCloud.georefAligned,
                totalOriginalPoints: _streamAccumulatedPoints > 0
                    ? _streamAccumulatedPoints
                    : pointCloud.totalOriginalPoints,
              );
            }
            // Immediate repaint for new point batches, rewind/replace, or pause state flips;
            // throttle pure-tracking repaints to <=12 Hz so UI thread & GC stay smooth on long runs!
            final now = DateTime.now();
            if (hasNewPoints || replaceCloud || (isPaused != prevPaused) || now.difference(_lastUiNotify).inMilliseconds >= 80) {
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
            notifyListeners();
            unawaited(_fetchFinalOutputs(jobId));
          } else if (type == 'error') {
            isRunning = false;
            isPaused = false;
            isRewinding = false;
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
      pointCloud = await api.getPointCloud(jobId, maxPoints: 120000);
      demGrid = await api.getDem(jobId);
      await refreshSystemAndModels();
      notifyListeners();
    } catch (e) {
      bannerMessage = '拉取三维结果失败: $e';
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
    engine.removeListener(_onEngineChanged);
    engine.dispose();
    super.dispose();
  }
}
