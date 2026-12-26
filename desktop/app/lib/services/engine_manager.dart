// SPDX-License-Identifier: GPL-3.0-or-later
import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'package:flutter/foundation.dart';
import 'package:path/path.dart' as p;
import 'slam_api_client.dart';

enum EngineLifecycle {
  probing,
  needsSetup,
  settingUp,
  starting,
  ready,
  error,
}

/// Manages the local KV-SLAM Python Sidecar process & lightweight online installer's
/// guided first-run GPU/CPU runtime bootstrap.
class EngineManager extends ChangeNotifier {
  final SlamApiClient api;
  EngineLifecycle status = EngineLifecycle.probing;
  String statusMessage = '正在检测本地 KV-SLAM 计算引擎...';
  String? resolvedPython;
  String? resolvedEngineDir;
  String? customVenvDir;
  bool nvidiaDetected = false;
  String detectedGpuName = '未检测到 NVIDIA GPU';
  final List<String> logs = [];

  Process? _serverProc;
  bool _disposed = false;

  EngineManager(this.api);

  void _appendLog(String line) {
    if (line.trim().isEmpty) return;
    logs.add(line);
    if (logs.length > 300) logs.removeAt(0);
    // Avoid rebuilding the entire Flutter tree on routine uvicorn access logs once ready.
    if (!_disposed && status != EngineLifecycle.ready) {
      notifyListeners();
    }
  }

  static bool _isAsciiPath(String path) => path.codeUnits.every((c) => c < 128);

  static bool _isDirWritable(String dirPath) {
    try {
      final dir = Directory(dirPath);
      if (!dir.existsSync()) dir.createSync(recursive: true);
      final probe = File(p.join(dirPath, '.georelief_write_test'));
      probe.writeAsStringSync('ok');
      probe.deleteSync();
      return true;
    } catch (_) {
      return false;
    }
  }

  String get userDataDir {
    final localApp = Platform.environment['LOCALAPPDATA'] ?? Directory.systemTemp.path;
    return p.join(localApp, 'GeoReliefDesktop');
  }

  /// Pure-ASCII data root for Python venv & HuggingFace cache when the Windows username
  /// contains non-ASCII characters (e.g. C:\Users\高), preventing pip/DLL path failures.
  String get safeAsciiDataDir {
    if (_isAsciiPath(userDataDir)) return userDataDir;
    final pub = Platform.environment['PUBLIC'];
    if (pub != null && pub.isNotEmpty && _isAsciiPath(pub)) {
      return p.join(pub, 'GeoReliefDesktop');
    }
    return userDataDir;
  }

  String get defaultTargetVenv {
    if (customVenvDir != null && customVenvDir!.trim().isNotEmpty) {
      return customVenvDir!.trim();
    }
    if (resolvedPython != null && resolvedPython!.isNotEmpty) {
      final parent = p.dirname(resolvedPython!);
      return p.basename(parent).toLowerCase() == 'scripts' ? p.dirname(parent) : parent;
    }
    if (Directory(r'D:\tool').existsSync()) {
      return r'D:\tool\kv-slam-venv';
    }
    final exeDir = p.dirname(Platform.resolvedExecutable);
    final installRuntime = p.join(exeDir, 'runtime');
    if (_isAsciiPath(exeDir) && _isDirWritable(installRuntime)) {
      return p.join(installRuntime, 'venv');
    }
    return p.join(safeAsciiDataDir, 'venv');
  }

  bool get hasLocalRuntime => resolvedEngineDir != null && resolvedPython != null;

  /// Only show the first-run setup wizard when no local Python/PyTorch runtime is installed,
  /// or while actively running guided setup — NEVER during normal app relaunch startup!
  bool get needsFirstTimeSetup =>
      status == EngineLifecycle.needsSetup ||
      status == EngineLifecycle.settingUp ||
      (status == EngineLifecycle.error && !hasLocalRuntime);

  bool get isConnecting => status == EngineLifecycle.probing || status == EngineLifecycle.starting;

  Future<void> initialize() async {
    // 1. Resolve local engine & Python synchronously (<1ms) so returning users go straight
    //    into the workspace without ever flashing the first-run setup wizard.
    resolvedEngineDir = _findEngineDir();
    resolvedPython = _findReadyPython();

    status = hasLocalRuntime ? EngineLifecycle.starting : EngineLifecycle.probing;
    statusMessage = hasLocalRuntime
        ? '正在启动本地 KV-SLAM 引擎...'
        : '正在检测硬件与本地 KV-SLAM 引擎...';
    notifyListeners();

    // Probe NVIDIA GPU in parallel so nvidia-smi never blocks startup
    final gpuFuture = _probeNvidiaGpu();

    // 2. Quick check if an existing sidecar is already healthy on port 18765
    if (await api.checkHealth(timeout: const Duration(milliseconds: 500))) {
      status = EngineLifecycle.ready;
      statusMessage = '已连接至本地 KV-SLAM 引擎';
      notifyListeners();
      unawaited(gpuFuture);
      return;
    }

    if (resolvedEngineDir == null) {
      await gpuFuture;
      status = EngineLifecycle.error;
      statusMessage = '未找到 KV-SLAM 引擎代码目录 (desktop/engine)';
      notifyListeners();
      return;
    }

    if (resolvedPython == null) {
      await gpuFuture;
      status = EngineLifecycle.needsSetup;
      statusMessage = '首次启动：尚未检测到 PyTorch + KV-SLAM 运行时，请点击一键配置环境';
      notifyListeners();
      return;
    }

    unawaited(gpuFuture);
    await startSidecar();
  }

  Future<void> _probeNvidiaGpu() async {
    try {
      final res = await Process.run('nvidia-smi', [
        '--query-gpu=name,memory.total',
        '--format=csv,noheader',
      ]).timeout(const Duration(seconds: 3));
      if (res.exitCode == 0 && res.stdout.toString().trim().isNotEmpty) {
        nvidiaDetected = true;
        detectedGpuName = res.stdout.toString().trim().split('\n').first.trim();
      }
    } catch (_) {
      nvidiaDetected = false;
    }
  }

  String? _findEngineDir() {
    final exeDir = p.dirname(Platform.resolvedExecutable);
    final candidates = [
      if (Platform.environment['GEORELIEF_ENGINE_DIR'] != null)
        Platform.environment['GEORELIEF_ENGINE_DIR']!,
      p.join(exeDir, 'engine'),
      p.normalize(p.join(exeDir, '..', '..', '..', '..', '..', 'engine')),
      p.normalize(p.join(Directory.current.path, '..', 'engine')),
      r'd:\anttigravity\GeoRelief\desktop\engine',
    ];
    for (final c in candidates) {
      if (File(p.join(c, 'server', 'app.py')).existsSync()) {
        return c;
      }
    }
    return null;
  }

  String? _findReadyPython() {
    final exeDir = p.dirname(Platform.resolvedExecutable);
    final candidates = [
      if (customVenvDir != null && customVenvDir!.trim().isNotEmpty) ...[
        p.join(customVenvDir!.trim(), 'Scripts', 'python.exe'),
        p.join(customVenvDir!.trim(), 'python.exe'),
      ],
      if (Platform.environment['GEORELIEF_PYTHON'] != null)
        Platform.environment['GEORELIEF_PYTHON']!,
      p.join(exeDir, 'runtime', 'venv', 'Scripts', 'python.exe'),
      p.join(exeDir, 'runtime', 'venv', 'python.exe'),
      p.join(safeAsciiDataDir, 'venv', 'Scripts', 'python.exe'),
      p.join(safeAsciiDataDir, 'venv', 'python.exe'),
      p.join(userDataDir, 'venv', 'Scripts', 'python.exe'),
      p.join(userDataDir, 'venv', 'python.exe'),
      r'D:\tool\kv-slam-venv\Scripts\python.exe',
    ];
    for (final py in candidates) {
      if (File(py).existsSync()) {
        // Verify core runtime packages exist before treating this venv as ready
        final parent = p.dirname(py);
        final root = p.basename(parent).toLowerCase() == 'scripts' ? p.dirname(parent) : parent;
        final sitePkgs = p.join(root, 'Lib', 'site-packages');
        if (Directory(p.join(sitePkgs, 'torch')).existsSync() &&
            Directory(p.join(sitePkgs, 'fastapi')).existsSync() &&
            Directory(p.join(sitePkgs, 'uvicorn')).existsSync() &&
            Directory(p.join(sitePkgs, 'cv2')).existsSync()) {
          return py;
        }
      }
    }
    return null;
  }

  Future<void> startSidecar() async {
    final py = resolvedPython;
    final eng = resolvedEngineDir;
    if (py == null || eng == null) {
      status = EngineLifecycle.needsSetup;
      notifyListeners();
      return;
    }

    status = EngineLifecycle.starting;
    statusMessage = '正在启动 KV-SLAM 本地推理引擎...';
    notifyListeners();

    final env = Map<String, String>.from(Platform.environment);
    env['PYTHONPATH'] = eng;
    env['PYTHONUTF8'] = '1';
    env['PYTHONIOENCODING'] = 'utf-8';
    env.putIfAbsent('HF_HOME', () {
      if (Directory(r'D:\tool\hf-cache').existsSync()) {
        return r'D:\tool\hf-cache';
      }
      return p.join(safeAsciiDataDir, 'models');
    });

    final appPy = p.join(eng, 'server', 'app.py');
    int? exitedCode;

    try {
      // Launch server/app.py directly instead of `-m server.app` so Windows Embeddable Python
      // (whose python311._pth ignores PYTHONPATH and cwd) always locates kv_slam & server cleanly.
      _serverProc = await Process.start(
        py,
        [
          appPy,
          '--host',
          '127.0.0.1',
          '--port',
          '18765',
          '--parent-pid',
          pid.toString(),
        ],
        workingDirectory: eng,
        environment: env,
      );
      _serverProc!.stdout
          .transform(const Utf8Decoder(allowMalformed: true))
          .transform(const LineSplitter())
          .listen(_appendLog);
      _serverProc!.stderr
          .transform(const Utf8Decoder(allowMalformed: true))
          .transform(const LineSplitter())
          .listen(_appendLog);
      unawaited(_serverProc!.exitCode.then((code) {
        exitedCode = code;
      }));

      // Fast 150ms polling with immediate early-exit detection so a crashed sidecar never hangs on "启动中"
      for (int i = 0; i < 160; i++) {
        if (exitedCode != null) {
          await Future.delayed(const Duration(milliseconds: 120));
          final tailErr = logs.isNotEmpty ? logs.last : '无错误输出';
          status = EngineLifecycle.error;
          statusMessage = '引擎启动异常退出 (code $exitedCode): $tailErr';
          notifyListeners();
          return;
        }
        await Future.delayed(const Duration(milliseconds: 150));
        if (await api.checkHealth(timeout: const Duration(milliseconds: 500))) {
          status = EngineLifecycle.ready;
          statusMessage = 'KV-SLAM 引擎已就绪';
          notifyListeners();
          return;
        }
      }
      status = EngineLifecycle.error;
      statusMessage = '引擎启动超时，请点击重试或在设置中检查运行时';
      notifyListeners();
    } catch (e) {
      status = EngineLifecycle.error;
      statusMessage = '启动引擎失败: $e';
      notifyListeners();
    }
  }

  /// Guided first-run & in-settings PyTorch / KV-SLAM runtime installer or switcher.
  Future<void> runGuidedRuntimeSetup({
    required bool useCuda,
    required bool useChinaMirror,
    bool forceReinstallTorch = false,
    String? targetVenvDir,
  }) async {
    final eng = resolvedEngineDir ?? _findEngineDir();
    if (eng == null) {
      status = EngineLifecycle.error;
      statusMessage = '未找到 engine 目录，无法初始化运行时';
      notifyListeners();
      return;
    }

    status = EngineLifecycle.settingUp;
    statusMessage = '正在${forceReinstallTorch ? "重装/切换" : "安装"} PyTorch (${useCuda ? "CUDA GPU 自动适配" : "纯 CPU"}) 与 KV-SLAM 运行时...';
    logs.clear();
    notifyListeners();

    try {
      // Release any running local sidecar so PyTorch DLLs are unlocked during reinstall/switch
      await shutdown();
      try {
        await Process.run('powershell.exe', [
          '-NoProfile',
          '-NonInteractive',
          '-WindowStyle',
          'Hidden',
          '-Command',
          r"Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and ($_.CommandLine -like '*server.app*18765*' -or $_.CommandLine -like '*server\app.py*18765*') } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }",
        ]).timeout(const Duration(seconds: 5));
      } catch (_) {}
      await Future.delayed(const Duration(milliseconds: 500));

      final setupScript = p.join(eng, 'setup_runtime.ps1');
      if (!File(setupScript).existsSync()) {
        throw Exception('缺少初始化脚本: $setupScript');
      }
      final targetVenv = (targetVenvDir != null && targetVenvDir.trim().isNotEmpty)
          ? targetVenvDir.trim()
          : defaultTargetVenv;
      customVenvDir = targetVenv;

      final args = [
        '-NoProfile',
        '-ExecutionPolicy',
        'Bypass',
        '-File',
        setupScript,
        '-TargetVenv',
        targetVenv,
        if (useCuda) '-UseCuda',
        if (useChinaMirror) '-UseChinaMirror',
        if (forceReinstallTorch) '-ForceReinstallTorch',
      ];
      _appendLog('> powershell ${args.join(' ')}');

      final procEnv = Map<String, String>.from(Platform.environment);
      procEnv['PYTHONUTF8'] = '1';
      procEnv['PYTHONIOENCODING'] = 'utf-8';
      final proc = await Process.start('powershell.exe', args, environment: procEnv);
      proc.stdout
          .transform(const Utf8Decoder(allowMalformed: true))
          .transform(const LineSplitter())
          .listen(_appendLog);
      proc.stderr
          .transform(const Utf8Decoder(allowMalformed: true))
          .transform(const LineSplitter())
          .listen(_appendLog);
      final code = await proc.exitCode;
      if (code != 0) {
        final tailErr = logs.isNotEmpty ? logs.last : '退出码 $code';
        throw Exception('环境配置失败 (退出码 $code): $tailErr');
      }

      resolvedEngineDir = eng;
      final venvPy = p.join(targetVenv, 'Scripts', 'python.exe');
      resolvedPython = File(venvPy).existsSync() ? venvPy : p.join(targetVenv, 'python.exe');
      await startSidecar();
    } catch (e) {
      status = EngineLifecycle.error;
      statusMessage = '一键配置失败: $e';
      notifyListeners();
    }
  }

  Future<void> shutdown() async {
    _serverProc?.kill();
    _serverProc = null;
  }

  @override
  void dispose() {
    _disposed = true;
    _serverProc?.kill();
    super.dispose();
  }
}
