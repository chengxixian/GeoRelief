// SPDX-License-Identifier: GPL-3.0-or-later
import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';
import 'dart:ui' as ui;
import 'package:http/http.dart' as http;
import 'package:web_socket_channel/web_socket_channel.dart';
import '../models/slam_models.dart';

class SlamApiClient {
  final String baseUrl;
  final http.Client _http = http.Client();

  SlamApiClient({this.baseUrl = 'http://127.0.0.1:18765'});

  String get wsBaseUrl => baseUrl.replaceFirst('http://', 'ws://').replaceFirst('https://', 'wss://');

  Future<bool> checkHealth({Duration timeout = const Duration(seconds: 2)}) async {
    try {
      final res = await _http.get(Uri.parse('$baseUrl/api/health')).timeout(timeout);
      return res.statusCode == 200;
    } catch (_) {
      return false;
    }
  }

  Future<SystemInfo> getSystemInfo() async {
    final res = await _http.get(Uri.parse('$baseUrl/api/system/info')).timeout(const Duration(seconds: 90));
    _ensureOk(res);
    return SystemInfo.fromJson(jsonDecode(res.body) as Map<String, dynamic>);
  }

  Future<List<ModelInfo>> listModels() async {
    final res = await _http.get(Uri.parse('$baseUrl/api/models')).timeout(const Duration(seconds: 5));
    _ensureOk(res);
    final data = jsonDecode(res.body) as Map<String, dynamic>;
    final downloads = Map<String, dynamic>.from((data['downloads'] as Map?) ?? {});
    final list = (data['models'] as List?) ?? const [];
    return list.map((e) {
      final m = Map<String, dynamic>.from(e as Map);
      final dl = downloads[m['id']] as Map<String, dynamic>?;
      return ModelInfo.fromJson(m, dl);
    }).toList();
  }

  Future<void> downloadModel({
    required String modelId,
    String? hfEndpoint,
    bool allowNoncommercial = false,
  }) async {
    final res = await _http.post(
      Uri.parse('$baseUrl/api/models/download'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        'model_id': modelId,
        if (hfEndpoint != null && hfEndpoint.isNotEmpty) 'hf_endpoint': hfEndpoint,
        'allow_noncommercial': allowNoncommercial,
      }),
    );
    _ensureOk(res);
  }

  Future<void> deleteModel(String modelId) async {
    final res = await _http.delete(Uri.parse('$baseUrl/api/models/$modelId'));
    _ensureOk(res);
  }

  Future<InspectInfo> inspectInput(String path, {String? slamCaptureName}) async {
    final res = await _http.post(
      Uri.parse('$baseUrl/api/inspect'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        'path': path,
        if (slamCaptureName != null) 'slam_capture_name': slamCaptureName,
      }),
    );
    _ensureOk(res);
    return InspectInfo.fromJson(jsonDecode(res.body) as Map<String, dynamic>);
  }

  Future<String> startJob(String sourcePath, SlamJobConfig cfg, {String? slamCaptureName}) async {
    final res = await _http.post(
      Uri.parse('$baseUrl/api/jobs/start'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode(cfg.toRequestJson(sourcePath, slamCaptureName)),
    );
    _ensureOk(res);
    final data = jsonDecode(res.body) as Map<String, dynamic>;
    return data['job_id'].toString();
  }

  Future<void> stopJob(String jobId) async {
    final res = await _http.post(Uri.parse('$baseUrl/api/jobs/$jobId/stop'));
    _ensureOk(res);
  }

  Future<void> pauseJob(String jobId) async {
    final res = await _http.post(Uri.parse('$baseUrl/api/jobs/$jobId/pause'));
    _ensureOk(res);
  }

  Future<void> resumeJob(String jobId) async {
    final res = await _http.post(Uri.parse('$baseUrl/api/jobs/$jobId/resume'));
    _ensureOk(res);
  }

  Future<void> rewindJob(String jobId, int targetKfId, {int skipFrames = 0, int denseSeconds = 0}) async {
    final res = await _http.post(
      Uri.parse('$baseUrl/api/jobs/$jobId/rewind'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({'target_kf_id': targetKfId, 'skip_frames': skipFrames, 'dense_seconds': denseSeconds}),
    );
    _ensureOk(res);
  }

  WebSocketChannel connectJobStream(String jobId) {
    return WebSocketChannel.connect(Uri.parse('$wsBaseUrl/ws/jobs/$jobId'));
  }

  /// A zero limit requests every retained point. Receive large payloads directly
  /// into a single buffer when the server supplies the byte count.
  Future<PointCloudBuffer> getPointCloudBinary(String jobId, {int maxPoints = 0}) async {
    final uri = Uri.parse('$baseUrl/api/jobs/$jobId/pointcloud_bin?max_points=$maxPoints');
    const timeout = Duration(minutes: 2);
    final res = await _http.send(http.Request('GET', uri)).timeout(timeout);
    if (res.statusCode != 200) {
      _ensureOk(await http.Response.fromStream(res).timeout(timeout));
    }
    final length = res.contentLength;
    if (length == null) {
      return decodeGrpcBinary(await res.stream.toBytes().timeout(timeout));
    }
    final bytes = Uint8List(length);
    var off = 0;
    await for (final data in res.stream.timeout(timeout)) {
      bytes.setRange(off, off + data.length, data);
      off += data.length;
    }
    if (off != length) throw const FormatException('点云传输不完整');
    return decodeGrpcBinary(bytes);
  }

  static PointCloudBuffer decodeGrpcBinary(Uint8List bytes) {
    if (bytes.length < 12 ||
        bytes[0] != 0x47 ||
        bytes[1] != 0x52 ||
        bytes[2] != 0x50 ||
        bytes[3] != 0x43) {
      throw Exception('无效的点云二进制格式 (missing GRPC header)');
    }
    final bd = ByteData.sublistView(bytes);
    final metaLen = bd.getUint32(4, Endian.little);
    final metaPad = (4 - (metaLen % 4)) % 4;
    final metaJson = utf8.decode(bytes.sublist(8, 8 + metaLen));
    final j = Map<String, dynamic>.from(jsonDecode(metaJson) as Map);
    final pCount = (j['point_count'] as num?)?.toInt() ?? 0;

    final off = 8 + metaLen + metaPad;
    final rgbOffset = off + pCount * 12;
    if (pCount < 0 || rgbOffset + pCount * 3 > bytes.length) {
      throw const FormatException('点云坐标或颜色不完整');
    }
    final offset = bytes.offsetInBytes + off;
    final xyz = offset % 4 == 0
        ? Float32List.view(bytes.buffer, offset, pCount * 3)
        : bytes.sublist(off, rgbOffset).buffer.asFloat32List();
    final rgb = Uint8List.sublistView(bytes, rgbOffset, rgbOffset + pCount * 3);

    final traj = ((j['trajectory'] as List?) ?? const [])
        .map((p) => (p as List).map((v) => (v as num).toDouble()).toList())
        .toList();
    final kfs = ((j['keyframes'] as List?) ?? const [])
        .map((p) => (p as List).map((v) => (v as num).toDouble()).toList())
        .toList();
    final kfMats = ((j['keyframe_mats'] as List?) ?? const [])
        .whereType<List>()
        .where((m) => m.length >= 12)
        .map((m) => m.take(12).map((v) => (v as num).toDouble()).toList())
        .toList();
    final rawLatestMat = j['latest_pose_mat'] as List?;
    final latestMat = (rawLatestMat != null && rawLatestMat.length >= 12)
        ? rawLatestMat.take(12).map((v) => (v as num).toDouble()).toList()
        : null;
    final surveyPts = ((j['survey_points'] as List?) ?? const [])
        .whereType<List>()
        .where((p) => p.length >= 3)
        .map((p) => [(p[0] as num).toDouble(), (p[1] as num).toDouble(), (p[2] as num).toDouble()])
        .toList();

    return PointCloudBuffer(
      xyz: xyz,
      rgb: rgb,
      trajectory: traj,
      keyframes: kfs,
      keyframeMats: kfMats,
      currentPoseMat: latestMat,
      surveyPoints: surveyPts,
      georefAligned: j['georef_aligned'] == true,
      totalOriginalPoints: (j['total_point_count'] as num?)?.toInt() ?? pCount,
    );
  }

  Future<PointCloudBuffer> getPointCloud(String jobId, {int maxPoints = 80000}) async {
    final res = await _http
        .get(Uri.parse('$baseUrl/api/jobs/$jobId/pointcloud?max_points=$maxPoints'))
        .timeout(const Duration(seconds: 15));
    _ensureOk(res);
    final j = jsonDecode(res.body) as Map<String, dynamic>;
    final rawXyz = (j['xyz'] as List).map((e) => (e as num).toDouble()).toList();
    final rawRgb = (j['rgb'] as List).map((e) => (e as num).toInt()).toList();
    final traj = ((j['trajectory'] as List?) ?? const [])
        .map((p) => (p as List).map((v) => (v as num).toDouble()).toList())
        .toList();
    final kfs = ((j['keyframes'] as List?) ?? const [])
        .map((p) => (p as List).map((v) => (v as num).toDouble()).toList())
        .toList();
    final kfMats = ((j['keyframe_mats'] as List?) ?? const [])
        .whereType<List>()
        .where((m) => m.length >= 12)
        .map((m) => m.take(12).map((v) => (v as num).toDouble()).toList())
        .toList();
    final rawLatestMat = j['latest_pose_mat'] as List?;
    final latestMat = (rawLatestMat != null && rawLatestMat.length >= 12)
        ? rawLatestMat.take(12).map((v) => (v as num).toDouble()).toList()
        : null;
    final surveyPts = ((j['survey_points'] as List?) ?? const [])
        .whereType<List>()
        .where((p) => p.length >= 3)
        .map((p) => [(p[0] as num).toDouble(), (p[1] as num).toDouble(), (p[2] as num).toDouble()])
        .toList();
    return PointCloudBuffer(
      xyz: Float32List.fromList(rawXyz),
      rgb: Uint8List.fromList(rawRgb),
      trajectory: traj,
      keyframes: kfs,
      keyframeMats: kfMats,
      currentPoseMat: latestMat,
      surveyPoints: surveyPts,
      georefAligned: j['georef_aligned'] == true,
      totalOriginalPoints: (j['total_point_count'] as num?)?.toInt() ?? (rawXyz.length ~/ 3),
    );
  }

  Future<DemGridData?> getDem(String jobId) async {
    final res = await _http.get(Uri.parse('$baseUrl/api/jobs/$jobId/dem')).timeout(const Duration(seconds: 10));
    if (res.statusCode == 404) return null;
    _ensureOk(res);
    return DemGridData.fromJson(jsonDecode(res.body) as Map<String, dynamic>);
  }

  Future<void> triggerBake(
    String jobId, {
    int textureSize = 2048,
    int targetTriangles = 260000,
    String method = 'tsdf',
  }) async {
    final res = await _http.post(
      Uri.parse('$baseUrl/api/jobs/$jobId/bake'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        'method': method,
        'texture_size': textureSize,
        'target_triangles': targetTriangles,
      }),
    );
    _ensureOk(res);
  }

  Future<Map<String, dynamic>> getBakeStatus(String jobId) async {
    final res = await _http.get(Uri.parse('$baseUrl/api/jobs/$jobId/bake/status')).timeout(const Duration(seconds: 5));
    _ensureOk(res);
    return Map<String, dynamic>.from(jsonDecode(res.body) as Map);
  }

  Future<BakedMeshBuffer?> getBakedMesh(String jobId) async {
    final res = await _http
        .get(Uri.parse('$baseUrl/api/jobs/$jobId/baked_mesh'))
        .timeout(const Duration(seconds: 30));
    if (res.statusCode == 404) return null;
    _ensureOk(res);
    return decodeGrbmBinary(res.bodyBytes);
  }

  /// Decode binary `GRBM` baked mesh payload + decode embedded PNG to RGBA8888 for D3D11 Texture2D.
  static Future<BakedMeshBuffer> decodeGrbmBinary(Uint8List bytes) async {
    if (bytes.length < 12 ||
        bytes[0] != 0x47 ||
        bytes[1] != 0x52 ||
        bytes[2] != 0x42 ||
        bytes[3] != 0x4D) {
      throw Exception('无效的烘焙模型二进制格式 (missing GRBM header)');
    }
    final bd = ByteData.sublistView(bytes);
    final metaLen = bd.getUint32(4, Endian.little);
    final metaPad = (4 - (metaLen % 4)) % 4;
    final metaJson = utf8.decode(bytes.sublist(8, 8 + metaLen));
    final meta = Map<String, dynamic>.from(jsonDecode(metaJson) as Map);

    final vCount = (meta['vertex_count'] as num).toInt();
    final tCount = (meta['triangle_count'] as num).toInt();
    final pngLen = (meta['png_len'] as num).toInt();
    int texW = (meta['tex_w'] as num?)?.toInt() ?? 0;
    int texH = (meta['tex_h'] as num?)?.toInt() ?? 0;

    int off = 8 + metaLen + metaPad;
    final vBytesLen = vCount * 3 * 4;
    final nBytesLen = vCount * 3 * 4;
    final uvBytesLen = vCount * 2 * 4;
    final vcBytesLen = vCount * 3;
    final vcPad = (4 - (vcBytesLen % 4)) % 4;
    final idxBytesLen = tCount * 3 * 4;

    final vertices = Float32List.fromList(
      Float32List.view(bytes.buffer, bytes.offsetInBytes + off, vCount * 3),
    );
    off += vBytesLen;

    final normals = Float32List.fromList(
      Float32List.view(bytes.buffer, bytes.offsetInBytes + off, vCount * 3),
    );
    off += nBytesLen;

    final uvs = Float32List.fromList(
      Float32List.view(bytes.buffer, bytes.offsetInBytes + off, vCount * 2),
    );
    off += uvBytesLen;

    final vertexColors = Uint8List.fromList(bytes.sublist(off, off + vcBytesLen));
    off += vcBytesLen + vcPad;

    final indices = Uint32List.fromList(
      Uint32List.view(bytes.buffer, bytes.offsetInBytes + off, tCount * 3),
    );
    off += idxBytesLen;

    final texturePng = pngLen > 0 && off + pngLen <= bytes.length
        ? Uint8List.fromList(bytes.sublist(off, off + pngLen))
        : Uint8List(0);

    Uint8List? rgba;
    if (texturePng.isNotEmpty) {
      try {
        final completer = Completer<ui.Image>();
        ui.decodeImageFromList(texturePng, completer.complete);
        final img = await completer.future;
        texW = img.width;
        texH = img.height;
        final rawData = await img.toByteData(format: ui.ImageByteFormat.rawRgba);
        img.dispose();
        if (rawData != null) {
          rgba = rawData.buffer.asUint8List(rawData.offsetInBytes, rawData.lengthInBytes);
        }
      } catch (_) {}
    }

    return BakedMeshBuffer(
      vertices: vertices,
      normals: normals,
      uvs: uvs,
      vertexColors: vertexColors,
      indices: indices,
      texturePng: texturePng,
      textureRgba: rgba,
      texWidth: texW,
      texHeight: texH,
      elapsedSec: (meta['elapsed_sec'] as num?)?.toDouble() ?? 0.0,
      hdCoveragePct: (meta['hd_coverage_pct'] as num?)?.toDouble() ?? 0.0,
      usedKeyframes: (meta['used_keyframes'] as num?)?.toInt() ?? 0,
      zIsUp: meta['z_is_up'] == true,
    );
  }

  Future<Map<String, String>> exportJob(String jobId, String outputDir, List<String> formats) async {
    final res = await _http
        .post(
          Uri.parse('$baseUrl/api/jobs/$jobId/export'),
          headers: {'Content-Type': 'application/json'},
          body: jsonEncode({'output_dir': outputDir, 'formats': formats}),
        )
        .timeout(Duration(minutes: formats.contains('raw_ply') ? 30 : 5));
    _ensureOk(res);
    final j = jsonDecode(res.body) as Map<String, dynamic>;
    final files = Map<String, dynamic>.from((j['files'] as Map?) ?? {});
    return files.map((k, v) => MapEntry(k, v.toString()));
  }

  void _ensureOk(http.Response res) {
    if (res.statusCode < 200 || res.statusCode >= 300) {
      try {
        final j = jsonDecode(res.body);
        throw Exception(j['detail'] ?? 'HTTP ${res.statusCode}');
      } catch (e) {
        if (e is Exception) rethrow;
        throw Exception('HTTP ${res.statusCode}: ${res.body}');
      }
    }
  }
}
