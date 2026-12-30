// SPDX-License-Identifier: GPL-3.0-or-later
import 'dart:typed_data';
import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:georelief_desktop/models/slam_models.dart';
import 'package:georelief_desktop/widgets/point_cloud_viewport.dart';

void main() {
  testWidgets('video eye is exact on split mount, turn, zoom, drag and re-lock', (tester) async {
    tester.view.physicalSize = const Size(1200, 720);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
    Future<void> frame(List<double> pose, {bool enu = false, bool running = true}) async {
      final cloud = PointCloudBuffer(
        xyz: Float32List.fromList([-1, 0, 0, 1, 0, 0]),
        rgb: Uint8List.fromList([255, 0, 0, 0, 0, 255]),
        trajectory: const [], keyframes: const [], georefAligned: enu,
        currentPoseMat: pose, previewFocal: (x: .65, y: 1.3),
      );
      await tester.pumpWidget(MaterialApp(home: Scaffold(body: PointCloudViewport(
        cloud: cloud, isRunning: running, renderBackendMode: 'cpu',
      ))));
      await tester.pump();
    }

    dynamic painter() => tester.widgetList<CustomPaint>(find.byType(CustomPaint))
        .map((p) => p.painter)
        .firstWhere((p) => p.runtimeType.toString() == '_PointCloudPainter');
    void verifyEye(List<double> position, List<double> forward) {
      final dynamic p = painter();
      final Float64List r = p.rot.toMatrix3();
      final double distance = 2.8 / p.zoom;
      final pivot = <double>[p.targetX, p.targetY, p.targetZ];
      for (int i = 0; i < 3; i++) {
        expect(-r[6+i], closeTo(forward[i], .00001));
        expect(pivot[i] + distance*r[6+i], closeTo(position[i], .00001));
      }
    }

    await frame([1,0,0,.25, 0,1,0,.4, 0,0,1,.8]);
    verifyEye([.25,.8,-.4], [0,1,0]);
    final double initial = painter().videoFocal;
    expect(initial, closeTo(1200*.65, 3));
    const turn = <double>[0,0,1,1, 0,1,0,2, -1,0,0,3];
    await frame(turn);
    verifyEye([1,3,-2], [1,0,0]);
    await tester.sendEventToBinding(const PointerScrollEvent(
        position: Offset(550, 340), scrollDelta: Offset(0, -10)));
    await tester.pump(const Duration(milliseconds: 150));
    expect(painter().videoFocal, greaterThan(initial));
    await frame(turn, enu: true);
    verifyEye([1,2,3], [1,0,0]);
    await tester.dragFrom(const Offset(450, 340), const Offset(80, 25));
    await tester.pump();
    expect(painter().videoFocal, isNull);
    await tester.tap(find.text('跟随视角'));
    await tester.pump();
    verifyEye([1,2,3], [1,0,0]);
    await frame(turn, running: false);
    expect(painter().videoFocal, isNull);
    expect(painter().targetX, 0.0);
    await tester.pump(const Duration(milliseconds: 500));
    expect(tester.takeException(), isNull);
  });
}
