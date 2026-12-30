// SPDX-License-Identifier: GPL-3.0-or-later
import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:georelief_desktop/models/slam_models.dart';
import 'package:georelief_desktop/services/d3d11_point_cloud_bridge.dart';
import 'package:georelief_desktop/services/slam_api_client.dart';

import 'package:georelief_desktop/screens/workspace_screen.dart';
import 'package:georelief_desktop/state/app_controller.dart';

class _PausedScan extends AppController {
  int? target;
  int? seconds;
  bool? resume;

  @override
  Future<void> rewindToKeyframe(
    int targetKfId, {
    int skipFrames = 0,
    int denseSeconds = 0,
    bool resumeAfter = false,
  }) async {
    target = targetKfId;
    seconds = denseSeconds;
    resume = resumeAfter;
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  testWidgets(
    'rewind uses the selected source frame and applies local replay duration',
    (tester) async {
      tester.view.physicalSize = const Size(1280, 800);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);
      final ctrl = _PausedScan()
        ..inspectedInput = InspectInfo.fromJson({
          'video_path': 'a.mp4',
          'source_type': 'video',
        })
        ..isRunning = true
        ..isPaused = true
        ..checkpoints = List.generate(
          5,
          (i) => KeyframeCheckpoint.fromJson({
            'index': i + 1,
            'kf_id': i + 10,
            'frame_idx': i * 5,
            'source_frame_idx': i * 15,
            'time_s': i * 0.5,
          }),
        );
      addTearDown(ctrl.dispose);
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: WorkspaceScreen(
              controller: ctrl,
              onOpen3DTab: () {},
              onOpenExportTab: () {},
            ),
          ),
        ),
      );
      expect(find.textContaining('源帧 60'), findsOneWidget);
      await tester.tap(find.text('退回 1 个 KF'));
      await tester.pump();
      expect(find.textContaining('源帧 45'), findsOneWidget);
      await tester.tap(find.byKey(const ValueKey('dense-seconds-5')));
      await tester.pump();
      await tester.tap(find.text('从此位置继续重建'));
      await tester.pump();
      expect(ctrl.target, 13);
      expect(ctrl.seconds, 5);
      expect(ctrl.resume, isTrue);
      expect(tester.takeException(), isNull);
    },
  );

  test('cache setting and final cloud counts survive the wire format', () {
    final cfg = SlamJobConfig();
    expect(cfg.toRequestJson('a.mp4', null)['cache_frames'], 0);
    cfg.cacheFrames = 12;
    expect(cfg.toRequestJson('a.mp4', null)['cache_frames'], 12);
    final summary = SlamSummary.fromJson({
      'cache_limit': 12,
      'dense_extra_frames': 40,
      'raw_point_count': 100,
      'valid_point_count': 75,
      'point_count': 43,
    });
    expect(summary.cacheLimit, 12);
    expect(summary.denseExtraFrames, 40);
    expect(summary.cloudReport, contains('43.0%'));
    expect(summary.cloudReport, contains('75'));
  });

  test('live preview can rewind without altering an earlier snapshot', () {
    final data = LivePointBuffer();
    data.append([1, 2, 3], [120, 20, 50]);
    final old = data.xyz;
    data.append([4, 5, 6], [255, 10, 45]);
    expect(data.count, 2);
    expect(data.xyz, orderedEquals([1, 2, 3, 4, 5, 6]));
    data.clear();
    data.append([9, 8, 7], [40, 50, 60]);
    expect(old, orderedEquals([1, 2, 3]));
    expect(data.xyz, orderedEquals([9, 8, 7]));
  });

  test(
    'full binary data supports sliced buffers and rejects missing colors',
    () {
      final meta = utf8.encode('{"point_count":1}');
      final start = 8 + (meta.length + 3) ~/ 4 * 4;
      for (final prefix in [0, 3, 4]) {
        final storage = Uint8List(prefix + start + 15);
        final bytes = Uint8List.sublistView(storage, prefix);
        bytes.setAll(0, ascii.encode('GRPC'));
        ByteData.sublistView(bytes)
          ..setUint32(4, meta.length, Endian.little)
          ..setFloat32(start, 1.125, Endian.little);
        bytes.setAll(8, meta);
        bytes.setAll(start + 12, [34, 56, 78]);
        final cloud = SlamApiClient.decodeGrpcBinary(bytes);
        expect(cloud.xyz.first, 1.125);
        expect(cloud.rgb, orderedEquals([34, 56, 78]));
        expect(
          () => SlamApiClient.decodeGrpcBinary(
            bytes.sublist(0, bytes.length - 1),
          ),
          throwsFormatException,
        );
      }
    },
  );

  test('D3D pages keep the last point and correct byte offsets', () async {
    const channel = MethodChannel('georelief/d3d11_point_cloud');
    const count = 1048577;
    final coords = Float32List.sublistView(Float32List(count * 3 + 1), 1);
    final colors = Uint8List.sublistView(Uint8List(count * 3 + 5), 5);
    coords.last = 42.5;
    colors.last = 210;
    final messenger =
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
    var seen = 0;
    var calls = 0;
    messenger.setMockMethodCallHandler(channel, (call) async {
      final args = call.arguments as Map;
      expect(call.method, 'setPointCloudPage');
      expect(args['offset'], seen);
      expect(args['total'], count);
      final xyz = args['xyz'] as Uint8List;
      final rgb = args['rgb'] as Uint8List;
      final n = args['count'] as int;
      expect(n, lessThanOrEqualTo(524288));
      expect(xyz.length, n * 12);
      expect(rgb.length, n * 3);
      seen += n;
      calls++;
      if (seen == count) {
        expect(
          ByteData.sublistView(xyz).getFloat32(xyz.length - 4, Endian.little),
          42.5,
        );
        expect(rgb.last, 210);
      }
      return true;
    });
    addTearDown(() => messenger.setMockMethodCallHandler(channel, null));
    expect(
      await D3D11PointCloudBridge.setPointCloud(1, coords, colors, count),
      isTrue,
    );
    expect(seen, count);
    expect(calls, 3);
  });
}
