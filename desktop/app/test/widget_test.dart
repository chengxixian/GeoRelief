// SPDX-License-Identifier: GPL-3.0-or-later
import 'dart:convert';
import 'dart:typed_data';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:georelief_desktop/theme/georelief_theme.dart';
import 'package:georelief_desktop/models/slam_models.dart';
import 'package:georelief_desktop/services/slam_api_client.dart';
import 'package:georelief_desktop/state/app_controller.dart';
import 'package:georelief_desktop/services/engine_manager.dart';
import 'package:georelief_desktop/screens/settings_screen.dart';
import 'package:georelief_desktop/screens/workspace_screen.dart';
import 'package:georelief_desktop/widgets/point_cloud_viewport.dart';

void main() {
  testWidgets('GeoRelief M3E theme and 3D viewport render cleanly', (WidgetTester tester) async {
    await tester.pumpWidget(
      MaterialApp(
        theme: GeoReliefTheme.build(GeoPalette.forestTeal, Brightness.dark),
        home: Scaffold(
          body: PointCloudViewport(cloud: PointCloudBuffer.empty()),
        ),
      ),
    );
    expect(find.text('三维点云实时视口'), findsOneWidget);
  });

  test('SlamJobConfig serializes compute device and auto-bake preferences', () {
    final cfg = SlamJobConfig(device: 'cpu', backbone: 'da3-small');
    final json = cfg.toRequestJson('demo.zip', null);
    expect(json['device'], 'cpu');
    expect(json['enable_auto_bake'], isTrue);
    expect(json['bake_method'], 'tsdf');
    expect(json['bake_texture_size'], 2048);
    cfg.device = 'cuda';
    cfg.enableAutoBake = false;
    cfg.bakeMethod = 'neural_sdf';
    cfg.bakeTextureSize = 4096;
    final json2 = cfg.toRequestJson('demo.zip', null);
    expect(json2['device'], 'cuda');
    expect(json2['enable_auto_bake'], isFalse);
    expect(json2['bake_method'], 'neural_sdf');
    expect(json2['bake_texture_size'], 4096);
    cfg.device = 'auto';
    expect(cfg.toRequestJson('demo.zip', null)['device'], 'auto');
  });

  test('SlamApiClient.decodeGrpcBinary parses aligned GRPC dense point cloud binary', () {
    final meta = utf8.encode(jsonEncode({
      'point_count': 2,
      'total_point_count': 500000,
      'georef_aligned': true,
      'trajectory': [
        [0.0, 0.0, 0.0],
        [1.0, 2.0, 3.0],
      ],
      'keyframes': [
        [0.0, 0.0, 0.0],
      ],
      'keyframe_mats': [],
      'latest_pose_mat': null,
      'survey_points': [],
    }));
    final metaPad = (4 - (meta.length % 4)) % 4;
    final xyz = Float32List.fromList([1.5, -2.0, 3.25, 4.0, 5.5, -6.0]);
    final rgb = Uint8List.fromList([255, 128, 64, 10, 20, 30]);
    final builder = BytesBuilder()
      ..add(utf8.encode('GRPC'))
      ..add((ByteData(4)..setUint32(0, meta.length, Endian.little)).buffer.asUint8List())
      ..add(meta)
      ..add(Uint8List(metaPad))
      ..add(xyz.buffer.asUint8List())
      ..add(rgb);
    final decoded = SlamApiClient.decodeGrpcBinary(builder.toBytes());
    expect(decoded.count, 2);
    expect(decoded.totalOriginalPoints, 500000);
    expect(decoded.georefAligned, isTrue);
    expect(decoded.xyz[0], closeTo(1.5, 1e-5));
    expect(decoded.xyz[5], closeTo(-6.0, 1e-5));
    expect(decoded.rgb, orderedEquals([255, 128, 64, 10, 20, 30]));
    expect(decoded.trajectory.length, 2);
  });

  test('SlamApiClient.decodeGrbmBinary parses aligned GRBM baked mesh binary', () async {
    final meta = utf8.encode(jsonEncode({
      'vertex_count': 3,
      'triangle_count': 1,
      'tex_w': 0,
      'tex_h': 0,
      'png_len': 0,
      'elapsed_sec': 1.25,
      'hd_coverage_pct': 75.5,
      'used_keyframes': 12,
      'z_is_up': true,
    }));
    final metaPad = (4 - (meta.length % 4)) % 4;
    final verts = Float32List.fromList([0, 0, 0, 1, 0, 0, 0, 1, 0]);
    final norms = Float32List.fromList([0, 0, 1, 0, 0, 1, 0, 0, 1]);
    final uvs = Float32List.fromList([0, 0, 1, 0, 0, 1]);
    final vcols = Uint8List.fromList([255, 0, 0, 0, 255, 0, 0, 0, 255]);
    final vcPad = (4 - (vcols.length % 4)) % 4;
    final indices = Uint32List.fromList([0, 1, 2]);

    final builder = BytesBuilder()
      ..add(utf8.encode('GRBM'))
      ..add((ByteData(4)..setUint32(0, meta.length, Endian.little)).buffer.asUint8List())
      ..add(meta)
      ..add(Uint8List(metaPad))
      ..add(verts.buffer.asUint8List())
      ..add(norms.buffer.asUint8List())
      ..add(uvs.buffer.asUint8List())
      ..add(vcols)
      ..add(Uint8List(vcPad))
      ..add(indices.buffer.asUint8List());

    final decoded = await SlamApiClient.decodeGrbmBinary(builder.toBytes());
    expect(decoded.vertexCount, 3);
    expect(decoded.triangleCount, 1);
    expect(decoded.zIsUp, isTrue);
    expect(decoded.elapsedSec, closeTo(1.25, 1e-4));
    expect(decoded.vertices[3], closeTo(1.0, 1e-5));
    expect(decoded.indices, orderedEquals([0, 1, 2]));
  });

  testWidgets('WorkspaceScreen renders CPU/GPU device selector', (WidgetTester tester) async {
    tester.view.physicalSize = const Size(1440, 960);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);

    final ctrl = AppController();
    addTearDown(ctrl.dispose);

    await tester.pumpWidget(
      MaterialApp(
        theme: GeoReliefTheme.build(GeoPalette.forestTeal, Brightness.light),
        home: Scaffold(
          body: WorkspaceScreen(
            controller: ctrl,
            onOpen3DTab: () {},
            onOpenExportTab: () {},
          ),
        ),
      ),
    );

    expect(find.text('自动'), findsOneWidget);
    expect(find.text('GPU'), findsOneWidget);
    expect(find.text('CPU'), findsOneWidget);

    await tester.scrollUntilVisible(
      find.text('解析完成自动烘焙贴图模型'),
      250,
      scrollable: find.byType(Scrollable).first,
    );
    expect(find.text('解析完成自动烘焙贴图模型'), findsOneWidget);
    expect(find.text('高精 TSDF'), findsOneWidget);
    expect(find.text('AI 补洞'), findsOneWidget);
    expect(find.text('1K'), findsOneWidget);
    expect(find.text('2K 高清'), findsOneWidget);
    expect(find.text('4K 超清'), findsOneWidget);
  });

  testWidgets('SettingsScreen renders PyTorch install/switch options', (WidgetTester tester) async {
    tester.view.physicalSize = const Size(1440, 1200);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);

    final ctrl = AppController();
    addTearDown(ctrl.dispose);

    await tester.pumpWidget(
      MaterialApp(
        theme: GeoReliefTheme.build(GeoPalette.forestTeal, Brightness.light),
        home: Scaffold(
          body: SettingsScreen(controller: ctrl),
        ),
      ),
    );

    await tester.scrollUntilVisible(
      find.text('一键安装 / 切换 PyTorch'),
      300,
      scrollable: find.byType(Scrollable).first,
    );
    expect(find.text('PyTorch 与 KV-SLAM 运行时安装'), findsOneWidget);
    expect(find.text('一键安装 / 切换 PyTorch'), findsOneWidget);
  });

  test('EngineManager does not show first-run setup wizard during normal cold-start', () {
    final ctrl = AppController();
    addTearDown(ctrl.dispose);

    ctrl.engine.resolvedEngineDir = 'engine';
    ctrl.engine.resolvedPython = 'python.exe';

    ctrl.engine.status = EngineLifecycle.probing;
    expect(ctrl.engine.needsFirstTimeSetup, isFalse);

    ctrl.engine.status = EngineLifecycle.starting;
    expect(ctrl.engine.needsFirstTimeSetup, isFalse);

    ctrl.engine.status = EngineLifecycle.ready;
    expect(ctrl.engine.needsFirstTimeSetup, isFalse);

    ctrl.engine.status = EngineLifecycle.needsSetup;
    expect(ctrl.engine.needsFirstTimeSetup, isTrue);

    ctrl.engine.status = EngineLifecycle.settingUp;
    expect(ctrl.engine.needsFirstTimeSetup, isTrue);
  });

  testWidgets('PointCloudViewport HUD controls never overlap on narrow split-screen panes',
      (WidgetTester tester) async {
    for (final sz in const [Size(460, 520), Size(640, 560), Size(1100, 720)]) {
      tester.view.physicalSize = sz;
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);

      await tester.pumpWidget(
        MaterialApp(
          theme: GeoReliefTheme.build(GeoPalette.forestTeal, Brightness.dark),
          home: Scaffold(
            body: PointCloudViewport(
              key: ValueKey(sz),
              cloud: PointCloudBuffer.empty(),
              isRunning: true,
              renderBackendMode: 'cpu',
            ),
          ),
        ),
      );
      await tester.pump();
      expect(tester.takeException(), isNull);

      // Tap Lock-X to also verify the active single-axis lock indicator never overlaps stats/gizmo!
      await tester.tap(find.text('锁X'));
      await tester.pump();
      expect(tester.takeException(), isNull);

      final statsRect = tester.getRect(find.textContaining('点 ·').first);
      final lockXRect = tester.getRect(find.text('锁X'));
      final axisPillRect = tester.getRect(find.textContaining('单轴锁定 X 轴旋转'));
      final colorBtnRect = tester.getRect(find.text('真实色彩'));
      final pointSizeRect = tester.getRect(find.text('点径'));

      expect(statsRect.overlaps(lockXRect), isFalse, reason: 'Stats pill overlapped Lock-X at $sz');
      expect(statsRect.overlaps(axisPillRect), isFalse, reason: 'Stats pill overlapped axis-lock pill at $sz');
      expect(axisPillRect.overlaps(lockXRect), isFalse, reason: 'Axis-lock pill overlapped Lock-X at $sz');
      expect(colorBtnRect.overlaps(pointSizeRect), isFalse, reason: 'Bottom color pill overlapped point-size control at $sz');
      // Also verify top HUD does not collide with bottom bar
      expect(axisPillRect.overlaps(colorBtnRect), isFalse, reason: 'Top HUD overlapped bottom bar at $sz');
      expect(lockXRect.overlaps(pointSizeRect), isFalse, reason: 'Right gizmo lock overlapped bottom bar at $sz');
    }
  });

  testWidgets('PointCloudViewport radial center-outward morph and baked mesh HUD never overlap',
      (WidgetTester tester) async {
    final cloud = PointCloudBuffer(
      xyz: Float32List.fromList([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]),
      rgb: Uint8List.fromList([200, 180, 160, 120, 220, 180, 150, 160, 220, 255, 255, 255]),
      trajectory: const [],
      keyframes: const [],
      georefAligned: true,
      totalOriginalPoints: 4,
    );
    final baked = BakedMeshBuffer(
      vertices: Float32List.fromList([0, 0, 0, 1, 0, 0, 0, 1, 0]),
      normals: Float32List.fromList([0, 0, 1, 0, 0, 1, 0, 0, 1]),
      uvs: Float32List.fromList([0, 0, 1, 0, 0, 1]),
      vertexColors: Uint8List.fromList([200, 180, 160, 120, 220, 180, 150, 160, 220]),
      indices: Uint32List.fromList([0, 1, 2]),
      texturePng: Uint8List(0),
      textureRgba: null,
      texWidth: 1024,
      texHeight: 1024,
      elapsedSec: 9.2,
      hdCoveragePct: 78.0,
      usedKeyframes: 24,
      zIsUp: true,
    );

    for (final sz in const [Size(460, 520), Size(640, 560), Size(1100, 720)]) {
      tester.view.physicalSize = sz;
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);

      // Start with point cloud -> then trigger radial transition when baked mesh arrives!
      await tester.pumpWidget(
        MaterialApp(
          theme: GeoReliefTheme.build(GeoPalette.forestTeal, Brightness.dark),
          home: Scaffold(
            body: PointCloudViewport(
              key: ValueKey('bake_$sz'),
              cloud: cloud,
              bakedMesh: null,
              bakeRevision: 0,
              isBaking: true,
              bakeProgress: 0.65,
              bakeMessage: '正在自动烘焙贴图...',
              renderBackendMode: 'cpu',
            ),
          ),
        ),
      );
      await tester.pump();
      expect(find.textContaining('自动烘焙 65%'), findsOneWidget);

      // Deliver newly baked mesh (bakeRevision: 0 -> 1) -> launches center-outward radial morph!
      await tester.pumpWidget(
        MaterialApp(
          theme: GeoReliefTheme.build(GeoPalette.forestTeal, Brightness.dark),
          home: Scaffold(
            body: PointCloudViewport(
              key: ValueKey('bake_$sz'),
              cloud: cloud,
              bakedMesh: baked,
              bakeRevision: 1,
              isBaking: false,
              renderBackendMode: 'cpu',
            ),
          ),
        ),
      );
      await tester.pump(const Duration(milliseconds: 600)); // mid-wave!
      expect(tester.takeException(), isNull);
      await tester.pump(const Duration(milliseconds: 1800)); // animation settles at bakedMesh!
      expect(tester.takeException(), isNull);

      expect(find.text('烘焙模型'), findsOneWidget);
      expect(find.text('白模'), findsOneWidget);

      final bakedChipRect = tester.getRect(find.text('烘焙模型'));
      final lockXRect = tester.getRect(find.text('锁X'));
      final clayRect = tester.getRect(find.text('白模'));
      expect(bakedChipRect.overlaps(lockXRect), isFalse, reason: 'Baked chip overlapped Lock-X at $sz');
      expect(bakedChipRect.overlaps(clayRect), isFalse, reason: 'Baked chip overlapped bottom clay pill at $sz');
    }
  });

  testWidgets('WorkspaceScreen selects PanoVGGT without NC dialog and validates 2:1 panorama aspect',
      (WidgetTester tester) async {
    tester.view.physicalSize = const Size(1440, 1080);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);

    final ctrl = AppController()
      ..inspectedInput = InspectInfo.fromJson({
        'source_path': 'pano_demo.mp4',
        'source_type': 'video',
        'session_name': 'pano_demo',
        'video_path': 'pano_demo.mp4',
        'video_width': 1920,
        'video_height': 960,
        'video_fps': 30,
        'video_frame_count': 60,
      });
    addTearDown(ctrl.dispose);

    await tester.pumpWidget(
      MaterialApp(
        theme: GeoReliefTheme.build(GeoPalette.forestTeal, Brightness.light),
        home: Scaffold(
          body: ListenableBuilder(
            listenable: ctrl,
            builder: (_, __) => WorkspaceScreen(
              controller: ctrl,
              onOpen3DTab: () {},
              onOpenExportTab: () {},
            ),
          ),
        ),
      ),
    );

    await tester.scrollUntilVisible(
      find.text('PanoVGGT (360° 全景)'),
      200,
      scrollable: find.byType(Scrollable).first,
    );
    await tester.tap(find.text('PanoVGGT (360° 全景)'));
    await tester.pumpAndSettle();

    // MIT license: no non-commercial dialog, backbone switched directly
    expect(ctrl.jobConfig.backbone, 'panovggt');
    expect(ctrl.jobConfig.allowNoncommercial, isFalse);
    expect(ctrl.jobConfig.toRequestJson('pano_demo.mp4', null)['backbone'], 'panovggt');
    expect(find.text('308×616 推荐'), findsOneWidget);
    expect(find.text('518×1036'), findsOneWidget);
    expect(find.textContaining('已匹配 2∶1 等距柱状全景（1920×960）'), findsOneWidget);

    // Switch to a 16:9 non-panorama input and verify aspect warning appears
    ctrl.inspectedInput = InspectInfo.fromJson({
      'source_path': 'flat_16_9.mp4',
      'source_type': 'video',
      'session_name': 'flat_16_9',
      'video_path': 'flat_16_9.mp4',
      'video_width': 1920,
      'video_height': 1080,
      'video_fps': 30,
      'video_frame_count': 60,
    });
    ctrl.notifyConfigChanged();
    await tester.pump();
    expect(find.textContaining('宽高比 1.78 ≠ 2∶1'), findsOneWidget);

    // The raster is 16:9 but each sample displays at 9:8, for an exact 2:1 panorama.
    ctrl.inspectedInput = InspectInfo.fromJson({
      'source_path': 'pano_sar.mp4',
      'source_type': 'video',
      'video_path': 'pano_sar.mp4',
      'video_width': 1920,
      'video_height': 1080,
      'video_pixel_aspect': 9 / 8,
      'video_frame_count': 16273,
    });
    ctrl.notifyConfigChanged();
    await tester.pumpAndSettle();
    expect(find.textContaining('显示比例 2.00∶1'), findsOneWidget);
    expect(find.textContaining('宽高比 1.78 ≠ 2∶1'), findsNothing);
    final trial = find.text('试跑前 64 个抽样帧');
    await tester.ensureVisible(trial);
    await tester.pumpAndSettle();
    final cfg = ctrl.jobConfig;
    expect(cfg.toRequestJson('pano_sar.mp4', null)['max_frames'], 0);
    await tester.tap(trial);
    await tester.pumpAndSettle();
    expect(cfg.toRequestJson('pano_sar.mp4', null)['max_frames'], 64);
    cfg.videoRotationDeg = 90;
    ctrl.notifyConfigChanged();
    await tester.pump();
    expect(find.textContaining('显示宽高比 0.50 ≠ 2∶1'), findsOneWidget);
    cfg.backbone = 'da3-base';
    expect(cfg.toRequestJson('flat.mp4', null)['max_frames'], 0);

    // Summary projection helper
    final pano = SlamSummary.fromJson({
      'projection': 'equirectangular',
      'raw_point_count': 183794414,
      'point_count': 1187323,
    });
    expect(pano.isEquirectangular, isTrue);
    expect(pano.cloudReport, contains('全景深度点 183794414'));
    expect(pano.cloudReport, contains('融合点云 1187323'));
    expect(pano.cloudReport, isNot(contains('保留率')));
    expect(SlamSummary.fromJson({}).isEquirectangular, isFalse);

    // LoopVGGT training-free toggle & per-backbone hint check
    expect(cfg.enableLoopVggt, isFalse);
    expect(cfg.toRequestJson('flat.mp4', null)['enable_loop_vggt'], isFalse);
    ctrl.notifyConfigChanged();
    await tester.pumpAndSettle();
    final loopSw = find.byKey(const ValueKey('loop-vggt-switch'));
    await tester.ensureVisible(loopSw);
    await tester.pumpAndSettle();
    expect(find.textContaining('重放单视角第 [2] 块 × K=3 次'), findsOneWidget);
    await tester.tap(loopSw);
    await tester.pump();
    expect(cfg.enableLoopVggt, isTrue);
    expect(cfg.toRequestJson('flat.mp4', null)['enable_loop_vggt'], isTrue);
  });
}
