// SPDX-License-Identifier: GPL-3.0-or-later
import 'dart:convert';
import 'dart:typed_data';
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
    final res = await _http.get(Uri.parse('$baseUrl/api/system/info')).timeout(const Duration(seconds: 5));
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

  Future<void> rewindJob(String jobId, int targetKfId, {int skipFrames = 0}) async {
    final res = await _http.post(
      Uri.parse('$baseUrl/api/jobs/$jobId/rewind'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({'target_kf_id': targetKfId, 'skip_frames': skipFrames}),
    );
    _ensureOk(res);
  }

  WebSocketChannel connectJobStream(String jobId) {
    return WebSocketChannel.connect(Uri.parse('$wsBaseUrl/ws/jobs/$jobId'));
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

  Future<Map<String, String>> exportJob(String jobId, String outputDir, List<String> formats) async {
    final res = await _http
        .post(
          Uri.parse('$baseUrl/api/jobs/$jobId/export'),
          headers: {'Content-Type': 'application/json'},
          body: jsonEncode({'output_dir': outputDir, 'formats': formats}),
        )
        .timeout(const Duration(minutes: 5));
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
