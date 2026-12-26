// SPDX-License-Identifier: GPL-3.0-or-later
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:georelief_desktop/theme/georelief_theme.dart';
import 'package:georelief_desktop/models/slam_models.dart';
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

  test('SlamJobConfig serializes compute device preference (auto/cuda/cpu)', () {
    final cfg = SlamJobConfig(device: 'cpu', backbone: 'da3-small');
    final json = cfg.toRequestJson('demo.zip', null);
    expect(json['device'], 'cpu');
    cfg.device = 'cuda';
    expect(cfg.toRequestJson('demo.zip', null)['device'], 'cuda');
    cfg.device = 'auto';
    expect(cfg.toRequestJson('demo.zip', null)['device'], 'auto');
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
}
