// SPDX-License-Identifier: GPL-3.0-or-later
import 'dart:convert';
import 'dart:typed_data';

class SystemInfo {
  final String os;
  final String pythonVersion;
  final String cpuName;
  final int cpuCores;
  final bool torchInstalled;
  final String torchVersion;
  final bool cudaAvailable;
  final bool rocmAvailable;
  final String gpuBackend;
  final String gpuError;
  final String gpuArch;
  final String hipVersion;
  final String gpuName;
  final double vramTotalGb;
  final bool da3Installed;
  final bool open3dInstalled;
  final String modelsDir;

  const SystemInfo({
    required this.os,
    required this.pythonVersion,
    this.cpuName = 'CPU',
    this.cpuCores = 1,
    required this.torchInstalled,
    required this.torchVersion,
    required this.cudaAvailable,
    this.rocmAvailable = false,
    this.gpuBackend = 'cpu',
    this.gpuError = '',
    this.gpuArch = '',
    this.hipVersion = '',
    required this.gpuName,
    required this.vramTotalGb,
    required this.da3Installed,
    required this.open3dInstalled,
    required this.modelsDir,
  });

  factory SystemInfo.fromJson(Map<String, dynamic> j) => SystemInfo(
        os: (j['os'] ?? '').toString(),
        pythonVersion: (j['python'] ?? '').toString(),
        cpuName: (j['cpu_name'] ?? 'CPU').toString(),
        cpuCores: (j['cpu_cores'] as num?)?.toInt() ?? 1,
        torchInstalled: j['torch_installed'] == true,
        torchVersion: (j['torch_version'] ?? '').toString(),
        cudaAvailable: j['cuda_available'] == true,
        rocmAvailable: j['rocm_available'] == true,
        gpuBackend: (j['gpu_backend'] ?? (j['cuda_available'] == true ? 'cuda' : 'cpu')).toString(),
        gpuError: (j['gpu_error'] ?? '').toString(),
        gpuArch: (j['gpu_arch'] ?? '').toString(),
        hipVersion: (j['hip_version'] ?? '').toString(),
        gpuName: (j['gpu_name'] ?? 'CPU').toString(),
        vramTotalGb: (j['vram_total_gb'] as num?)?.toDouble() ?? 0.0,
        da3Installed: j['da3_installed'] == true,
        open3dInstalled: j['open3d_installed'] == true,
        modelsDir: (j['models_dir'] ?? '').toString(),
      );
}

class ModelInfo {
  final String id;
  final String displayName;
  final String repoId;
  final String license;
  final bool commercialOk;
  final int sizeMb;
  final double recommendedVramGb;
  final String speedTier;
  final String accuracyTier;
  final String description;
  final bool downloaded;
  final double actualSizeMb;
  final String downloadStatus;
  final double downloadProgress;
  final String downloadMessage;

  const ModelInfo({
    required this.id,
    required this.displayName,
    required this.repoId,
    required this.license,
    required this.commercialOk,
    required this.sizeMb,
    required this.recommendedVramGb,
    required this.speedTier,
    required this.accuracyTier,
    required this.description,
    required this.downloaded,
    required this.actualSizeMb,
    this.downloadStatus = '',
    this.downloadProgress = 0.0,
    this.downloadMessage = '',
  });

  factory ModelInfo.fromJson(Map<String, dynamic> j, Map<String, dynamic>? dl) =>
      ModelInfo(
        id: (j['id'] ?? '').toString(),
        displayName: (j['display_name'] ?? '').toString(),
        repoId: (j['repo_id'] ?? '').toString(),
        license: (j['license'] ?? '').toString(),
        commercialOk: j['commercial_ok'] == true,
        sizeMb: (j['size_mb'] as num?)?.toInt() ?? 0,
        recommendedVramGb: (j['recommended_vram_gb'] as num?)?.toDouble() ?? 4.0,
        speedTier: (j['speed_tier'] ?? '').toString(),
        accuracyTier: (j['accuracy_tier'] ?? '').toString(),
        description: (j['description'] ?? '').toString(),
        downloaded: j['downloaded'] == true,
        actualSizeMb: (j['actual_size_mb'] as num?)?.toDouble() ?? 0.0,
        downloadStatus: (dl?['status'] ?? '').toString(),
        downloadProgress: (dl?['progress'] as num?)?.toDouble() ?? 0.0,
        downloadMessage: (dl?['message'] ?? '').toString(),
      );
}

class SlamCaptureOption {
  final String dirName;
  final String captureCode;
  final int width;
  final int height;
  final double fps;
  final int frameCount;
  final int durationMs;
  final int telemetrySamples;
  final bool hasGnssAnchor;

  const SlamCaptureOption({
    required this.dirName,
    required this.captureCode,
    required this.width,
    required this.height,
    required this.fps,
    required this.frameCount,
    required this.durationMs,
    required this.telemetrySamples,
    required this.hasGnssAnchor,
  });

  factory SlamCaptureOption.fromJson(Map<String, dynamic> j) => SlamCaptureOption(
        dirName: (j['dir_name'] ?? '').toString(),
        captureCode: (j['capture_code'] ?? '').toString(),
        width: (j['width'] as num?)?.toInt() ?? 0,
        height: (j['height'] as num?)?.toInt() ?? 0,
        fps: (j['fps'] as num?)?.toDouble() ?? 30.0,
        frameCount: (j['frame_count'] as num?)?.toInt() ?? 0,
        durationMs: (j['duration_ms'] as num?)?.toInt() ?? 0,
        telemetrySamples: (j['telemetry_samples'] as num?)?.toInt() ?? 0,
        hasGnssAnchor: j['has_gnss_anchor'] == true,
      );
}

class InspectInfo {
  final String sourcePath;
  final String sourceType;
  final String sessionName;
  final String? videoPath;
  final List<SlamCaptureOption> slamCaptures;
  final int pointCount;
  final int photoCount;
  final int telemetryCount;
  final bool hasGnssAnchor;
  final double originLat;
  final double originLon;
  final int videoWidth;
  final int videoHeight;
  final double videoPixelAspect;
  final double videoFps;
  final int videoFrameCount;
  final int? imuRotationOverrideDeg;
  final Uint8List? previewJpeg;
  final bool hasIntrinsics;

  const InspectInfo({
    required this.sourcePath,
    required this.sourceType,
    required this.sessionName,
    required this.videoPath,
    required this.slamCaptures,
    required this.pointCount,
    required this.photoCount,
    required this.telemetryCount,
    required this.hasGnssAnchor,
    required this.originLat,
    required this.originLon,
    required this.videoWidth,
    required this.videoHeight,
    this.videoPixelAspect = 1.0,
    required this.videoFps,
    required this.videoFrameCount,
    this.imuRotationOverrideDeg,
    this.previewJpeg,
    required this.hasIntrinsics,
  });

  factory InspectInfo.fromJson(Map<String, dynamic> j) {
    Uint8List? thumb;
    final b64 = j['preview_jpeg_b64']?.toString();
    if (b64 != null && b64.isNotEmpty) {
      try {
        thumb = base64Decode(b64);
      } catch (_) {}
    }
    final sar = (j['video_pixel_aspect'] as num?)?.toDouble() ?? 1.0;
    return InspectInfo(
      sourcePath: (j['source_path'] ?? '').toString(),
      sourceType: (j['source_type'] ?? '').toString(),
      sessionName: (j['session_name'] ?? '').toString(),
      videoPath: j['video_path']?.toString(),
      slamCaptures: ((j['slam_captures'] as List?) ?? const [])
          .map((e) => SlamCaptureOption.fromJson(Map<String, dynamic>.from(e as Map)))
          .toList(),
      pointCount: (j['point_count'] as num?)?.toInt() ?? 0,
      photoCount: (j['photo_count'] as num?)?.toInt() ?? 0,
      telemetryCount: (j['telemetry_count'] as num?)?.toInt() ?? 0,
      hasGnssAnchor: j['has_gnss_anchor'] == true,
      originLat: (j['origin_lat'] as num?)?.toDouble() ?? 0.0,
      originLon: (j['origin_lon'] as num?)?.toDouble() ?? 0.0,
      videoWidth: (j['video_width'] as num?)?.toInt() ?? 0,
      videoHeight: (j['video_height'] as num?)?.toInt() ?? 0,
      videoPixelAspect: sar.isFinite && sar > 0 ? sar : 1.0,
      videoFps: (j['video_fps'] as num?)?.toDouble() ?? 30.0,
      videoFrameCount: (j['video_frame_count'] as num?)?.toInt() ?? 0,
      imuRotationOverrideDeg: (j['video_rotation_override_deg'] as num?)?.toInt(),
      previewJpeg: thumb,
      hasIntrinsics: j['has_intrinsics'] == true,
    );
  }
}

class SlamJobConfig {
  static const cacheOptions = [0, 6, 8, 10, 12, 16, 20, 24];
  int cacheFrames; // 0 selects a limit based on available device memory.
  String backbone;
  String device; // 'auto' | 'cuda' | 'rocm' | 'cpu'
  bool refinePoses = true;
  int pixelBudget;
  double targetFps;
  int maxFrames;
  bool panoTrial = false;
  int videoRotationDeg; // 0 (auto) | 90 | 180 | 270 CW
  bool enableMapReuse;
  bool enableLoopClosure;
  String vprBackend;
  bool enableGeoref;
  bool enableTsdfMesh;
  bool enableAutoBake;
  String bakeMethod; // 'tsdf' (High-Res Sparse TSDF, default) | 'neural_sdf' (AI Hole-Fill)
  int bakeTextureSize; // 1024 (fast) | 2048 (HD) | 4096 (4K Ultra)
  double demCellSizeM;
  String hfMirror; // '' (official) or 'https://hf-mirror.com'
  bool allowNoncommercial;
  bool enableLoopVggt; // LoopVGGT (arXiv:2611.38227) training-free damped-Euler block-window loop
  int loopVggtK; // 0 = paper-optimal default K per backbone

  SlamJobConfig({
    this.backbone = 'da3-base',
    this.device = 'auto',
    this.pixelBudget = 308,
    this.cacheFrames = 0,
    this.targetFps = 10.0,
    this.maxFrames = 0,
    this.videoRotationDeg = 0,
    this.enableMapReuse = true,
    this.enableLoopClosure = true,
    this.vprBackend = 'dinov2-gem',
    this.enableGeoref = true,
    this.enableTsdfMesh = true,
    this.enableAutoBake = true,
    this.bakeMethod = 'tsdf',
    this.bakeTextureSize = 2048,
    this.demCellSizeM = 0.25,
    this.hfMirror = 'https://hf-mirror.com',
    this.allowNoncommercial = false,
    this.enableLoopVggt = false,
    this.loopVggtK = 0,
  });

  Map<String, dynamic> toRequestJson(String sourcePath, String? slamCaptureName) => {
        'source_path': sourcePath,
        if (slamCaptureName != null) 'slam_capture_name': slamCaptureName,
        'backbone': backbone,
        'device': device,
        'pixel_budget': pixelBudget,
        'cache_frames': cacheFrames,
        'refine_poses': refinePoses,
        'target_fps': targetFps,
        'max_frames': backbone == 'panovggt' && panoTrial && (maxFrames == 0 || maxFrames > 64) ? 64 : maxFrames,
        'video_rotation_deg': videoRotationDeg,
        'enable_map_reuse': enableMapReuse,
        'enable_loop_closure': enableLoopClosure,
        'vpr_backend': vprBackend,
        'enable_georef': enableGeoref,
        'enable_tsdf_mesh': enableTsdfMesh,
        'enable_auto_bake': enableAutoBake,
        'bake_method': bakeMethod,
        'bake_texture_size': bakeTextureSize,
        'dem_cell_size_m': demCellSizeM,
        if (hfMirror.isNotEmpty) 'hf_endpoint': hfMirror,
        'allow_noncommercial_models': allowNoncommercial,
        'enable_loop_vggt': enableLoopVggt,
        'loop_vggt_k': loopVggtK,
      };
}

class KeyframeCheckpoint {
  final int kfId;
  final int index;
  final int frameIdx;
  final double timeSec;

  const KeyframeCheckpoint({
    required this.kfId,
    required this.index,
    required this.frameIdx,
    required this.timeSec,
  });

  factory KeyframeCheckpoint.fromJson(Map<String, dynamic> j) => KeyframeCheckpoint(
        kfId: (j['kf_id'] as num?)?.toInt() ?? 0,
        index: (j['index'] as num?)?.toInt() ?? 1,
        frameIdx: ((j['source_frame_idx'] ?? j['frame_idx']) as num?)?.toInt() ?? 0,
        timeSec: (j['time_s'] as num?)?.toDouble() ?? 0.0,
      );
}

class SlamProgress {
  final String stage;
  final int frameIdx;
  final int totalFrames;
  final double fps;
  final double vramMb;
  final int keyframeCount;
  final int activeCacheSize;
  final int cacheLimit;
  final int denseExtraFrames;
  final int mapReuseCount;
  final int loopClosureCount;
  final String trackingStatus;
  final String message;
  final String computeDevice;
  final bool isPaused;

  const SlamProgress({
    this.stage = 'idle',
    this.frameIdx = 0,
    this.totalFrames = 0,
    this.fps = 0.0,
    this.vramMb = 0.0,
    this.keyframeCount = 0,
    this.activeCacheSize = 0,
    this.cacheLimit = 0,
    this.denseExtraFrames = 0,
    this.mapReuseCount = 0,
    this.loopClosureCount = 0,
    this.trackingStatus = 'IDLE',
    this.message = '',
    this.computeDevice = '',
    this.isPaused = false,
  });

  double get fraction => totalFrames > 0 ? (frameIdx / totalFrames).clamp(0.0, 1.0) : 0.0;

  factory SlamProgress.fromJson(Map<String, dynamic> j) => SlamProgress(
        stage: (j['stage'] ?? 'tracking').toString(),
        frameIdx: (j['frame_idx'] as num?)?.toInt() ?? 0,
        totalFrames: (j['total_frames'] as num?)?.toInt() ?? 0,
        fps: (j['fps'] as num?)?.toDouble() ?? 0.0,
        vramMb: (j['vram_mb'] as num?)?.toDouble() ?? 0.0,
        keyframeCount: (j['keyframe_count'] as num?)?.toInt() ?? 0,
        activeCacheSize: (j['active_cache_size'] as num?)?.toInt() ?? 0,
        cacheLimit: (j['cache_limit'] as num?)?.toInt() ?? 0,
        denseExtraFrames: (j['dense_extra_frames'] as num?)?.toInt() ?? 0,
        mapReuseCount: (j['map_reuse_count'] as num?)?.toInt() ?? 0,
        loopClosureCount: (j['loop_closure_count'] as num?)?.toInt() ?? 0,
        trackingStatus: (j['tracking_status'] ?? 'TRACKING').toString(),
        message: (j['message'] ?? '').toString(),
        computeDevice: (j['compute_device'] ?? '').toString(),
        isPaused: j['is_paused'] == true || (j['stage']?.toString() == 'paused'),
      );
}

class GeorefSummary {
  final bool aligned;
  final double scaleMPerUnit;
  final double rmseM;
  final int inlierCount;
  final int totalPairs;
  final double originLat;
  final double originLon;
  final String message;

  const GeorefSummary({
    required this.aligned,
    required this.scaleMPerUnit,
    required this.rmseM,
    required this.inlierCount,
    required this.totalPairs,
    required this.originLat,
    required this.originLon,
    required this.message,
  });

  factory GeorefSummary.fromJson(Map<String, dynamic> j) => GeorefSummary(
        aligned: j['aligned'] == true,
        scaleMPerUnit: (j['scale_m_per_unit'] as num?)?.toDouble() ?? 1.0,
        rmseM: (j['rmse_m'] as num?)?.toDouble() ?? 0.0,
        inlierCount: (j['inlier_count'] as num?)?.toInt() ?? 0,
        totalPairs: (j['total_pairs'] as num?)?.toInt() ?? 0,
        originLat: (j['origin_lat'] as num?)?.toDouble() ?? 0.0,
        originLon: (j['origin_lon'] as num?)?.toDouble() ?? 0.0,
        message: (j['message'] ?? '').toString(),
      );
}

class BakeSummary {
  final int vertexCount;
  final int triangleCount;
  final int texSize;
  final double elapsedSec;
  final int usedKeyframes;
  final double hdCoveragePct;
  final bool zIsUp;

  const BakeSummary({
    required this.vertexCount,
    required this.triangleCount,
    required this.texSize,
    required this.elapsedSec,
    required this.usedKeyframes,
    required this.hdCoveragePct,
    required this.zIsUp,
  });

  factory BakeSummary.fromJson(Map<String, dynamic> j) => BakeSummary(
        vertexCount: (j['vertex_count'] as num?)?.toInt() ?? 0,
        triangleCount: (j['triangle_count'] as num?)?.toInt() ?? 0,
        texSize: (j['tex_size'] as num?)?.toInt() ?? 1024,
        elapsedSec: (j['elapsed_sec'] as num?)?.toDouble() ?? 0.0,
        usedKeyframes: (j['used_keyframes'] as num?)?.toInt() ?? 0,
        hdCoveragePct: (j['hd_coverage_pct'] as num?)?.toDouble() ?? 0.0,
        zIsUp: j['z_is_up'] == true,
      );
}

class BakedMeshBuffer {
  final Float32List vertices; // V * 3 in exact world space matching PointCloudBuffer
  final Float32List normals; // V * 3
  final Float32List uvs; // V * 2
  final Uint8List vertexColors; // V * 3 fallback RGB (for CPU Canvas mode)
  final Uint32List indices; // T * 3
  final Uint8List texturePng;
  final Uint8List? textureRgba; // decoded RGBA8888 for direct D3D11 Texture2D upload
  final int texWidth;
  final int texHeight;
  final double elapsedSec;
  final double hdCoveragePct;
  final int usedKeyframes;
  final bool zIsUp;

  const BakedMeshBuffer({
    required this.vertices,
    required this.normals,
    required this.uvs,
    required this.vertexColors,
    required this.indices,
    required this.texturePng,
    required this.textureRgba,
    required this.texWidth,
    required this.texHeight,
    required this.elapsedSec,
    required this.hdCoveragePct,
    required this.usedKeyframes,
    required this.zIsUp,
  });

  int get vertexCount => vertices.length ~/ 3;
  int get triangleCount => indices.length ~/ 3;
  bool get isNotEmpty => vertexCount >= 3 && triangleCount >= 1;
}

class SlamSummary {
  final String sessionName;
  final int totalFramesProcessed;
  final double elapsedSec;
  final double avgFps;
  final int keyframeCount;
  final int mapReuseCount;
  final int loopClosureCount;
  final int pointCount;
  final String refinementReport;
  final int? rawPointCount;
  final int? validPointCount;
  final int cacheLimit;
  final int denseExtraFrames;
  final GeorefSummary georef;
  final bool hasDem;
  final bool hasBakedMesh;
  final BakeSummary? bakeSummary;
  final String computeDevice;
  final String projection;

  const SlamSummary({
    required this.sessionName,
    required this.totalFramesProcessed,
    required this.elapsedSec,
    required this.avgFps,
    required this.keyframeCount,
    required this.mapReuseCount,
    required this.loopClosureCount,
    required this.pointCount,
    this.refinementReport = '',
    this.rawPointCount,
    this.validPointCount,
    this.cacheLimit = 0,
    this.denseExtraFrames = 0,
    required this.georef,
    required this.hasDem,
    this.hasBakedMesh = false,
    this.bakeSummary,
    this.computeDevice = '',
    this.projection = 'pinhole',
  });

  bool get isEquirectangular => projection == 'equirectangular';

  String get cloudReport {
    final raw = rawPointCount;
    final valid = validPointCount;
    if (isEquirectangular) {
      return [
        if (raw != null) '全景深度点 $raw',
        '融合点云 $pointCount',
        'TSDF 直接读取关键帧深度',
      ].join('  ·  ');
    }
    final counts = [
      if (raw != null) '原始有效点 $raw',
      if (valid != null) '深度筛选后 $valid',
      '去重影后 $pointCount',
    ];
    if (raw != null && raw > 0 && pointCount <= raw) {
      counts.add('保留率 ${(pointCount * 100 / raw).toStringAsFixed(1)}%');
    }
    return counts.join('  ·  ');
  }

  static String _refinement(dynamic value) {
    if (value is! Map || value['accepted'] != true) return '';
    final before = value['before'];
    final after = value['after'];
    if (before is! num || after is! num) return '';
    return '位姿校正 · 验证点中位误差 ${before.toStringAsFixed(2)} → ${after.toStringAsFixed(2)} px';
  }

  factory SlamSummary.fromJson(Map<String, dynamic> j) => SlamSummary(
        sessionName: (j['session_name'] ?? '').toString(),
        totalFramesProcessed: (j['total_frames_processed'] as num?)?.toInt() ?? 0,
        elapsedSec: (j['elapsed_sec'] as num?)?.toDouble() ?? 0.0,
        avgFps: (j['avg_fps'] as num?)?.toDouble() ?? 0.0,
        keyframeCount: (j['keyframe_count'] as num?)?.toInt() ?? 0,
        mapReuseCount: (j['map_reuse_count'] as num?)?.toInt() ?? 0,
        loopClosureCount: (j['loop_closure_count'] as num?)?.toInt() ?? 0,
        pointCount: (j['point_count'] as num?)?.toInt() ?? 0,
        refinementReport: _refinement(j['refinement']),
        rawPointCount: (j['raw_point_count'] as num?)?.toInt(),
        validPointCount: (j['valid_point_count'] as num?)?.toInt(),
        cacheLimit: (j['cache_limit'] as num?)?.toInt() ?? 0,
        denseExtraFrames: (j['dense_extra_frames'] as num?)?.toInt() ?? 0,
        georef: GeorefSummary.fromJson(Map<String, dynamic>.from((j['georef'] as Map?) ?? {})),
        hasDem: j['has_dem'] == true,
        hasBakedMesh: j['has_baked_mesh'] == true,
        bakeSummary: j['bake_summary'] is Map
            ? BakeSummary.fromJson(Map<String, dynamic>.from(j['bake_summary'] as Map))
            : null,
        computeDevice: (j['compute_device'] ?? '').toString(),
        projection: (j['projection'] ?? 'pinhole').toString(),
      );
}

/// Append incoming preview points without deleting earlier observations or
/// copying the entire cloud for each update. Reset detaches old snapshots.
class LivePointBuffer {
  Float32List _xyz = Float32List(0);
  Uint8List _rgb = Uint8List(0);
  int _length = 0;

  int get count => _length ~/ 3;
  Float32List get xyz => Float32List.sublistView(_xyz, 0, _length);
  Uint8List get rgb => Uint8List.sublistView(_rgb, 0, _length);

  void clear() {
    _xyz = Float32List(0);
    _rgb = Uint8List(0);
    _length = 0;
  }

  void append(List<dynamic> positions, List<dynamic> colors) {
    if (positions.length % 3 != 0 || positions.length != colors.length) {
      throw const FormatException('点云坐标和颜色数量不一致');
    }
    final needed = _length + positions.length;
    if (needed > _xyz.length) {
      final grown = _xyz.length + _xyz.length ~/ 2;
      final capacity = grown > needed ? grown : needed;
      _xyz = Float32List(capacity)..setRange(0, _length, _xyz);
      _rgb = Uint8List(capacity)..setRange(0, _length, _rgb);
    }
    for (var i = 0; i < positions.length; i++) {
      _xyz[_length + i] = (positions[i] as num).toDouble();
      _rgb[_length + i] = (colors[i] as num).toInt();
    }
    _length = needed;
  }
}

class PointCloudBuffer {
  Float32List xyz;
  Uint8List rgb;
  List<List<double>> trajectory;
  List<List<double>> keyframes;
  List<List<double>> keyframeMats;
  List<double>? currentPoseMat;
  final ({double x, double y})? previewFocal;
  List<List<double>> surveyPoints;
  bool georefAligned;
  int totalOriginalPoints;

  PointCloudBuffer({
    required this.xyz,
    required this.rgb,
    required this.trajectory,
    required this.keyframes,
    this.keyframeMats = const [],
    this.currentPoseMat,
    this.previewFocal,
    this.surveyPoints = const [],
    this.georefAligned = false,
    this.totalOriginalPoints = 0,
  });

  int get count => xyz.length ~/ 3;

  factory PointCloudBuffer.empty() => PointCloudBuffer(
        xyz: Float32List(0),
        rgb: Uint8List(0),
        trajectory: const [],
        keyframes: const [],
        keyframeMats: const [],
        surveyPoints: const [],
      );
}

class DemGridData {
  final int cols;
  final int rows;
  final double xllcorner;
  final double yllcorner;
  final double cellSize;
  final double minElev;
  final double maxElev;
  final List<List<double?>> grid;

  const DemGridData({
    required this.cols,
    required this.rows,
    required this.xllcorner,
    required this.yllcorner,
    required this.cellSize,
    required this.minElev,
    required this.maxElev,
    required this.grid,
  });

  factory DemGridData.fromJson(Map<String, dynamic> j) => DemGridData(
        cols: (j['cols'] as num).toInt(),
        rows: (j['rows'] as num).toInt(),
        xllcorner: (j['xllcorner'] as num).toDouble(),
        yllcorner: (j['yllcorner'] as num).toDouble(),
        cellSize: (j['cell_size'] as num).toDouble(),
        minElev: (j['min_elev'] as num).toDouble(),
        maxElev: (j['max_elev'] as num).toDouble(),
        grid: (j['grid'] as List)
            .map((row) => (row as List).map((v) => v == null ? null : (v as num).toDouble()).toList())
            .toList(),
      );
}
