// SPDX-License-Identifier: GPL-3.0-or-later
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;
import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import '../models/slam_models.dart';
import '../theme/georelief_theme.dart';

enum PointColorMode {
  rgb('真实色彩'),
  elevation('高程热力'),
  contour('等高分层');

  final String label;
  const PointColorMode(this.label);
}

/// Smooth 60 FPS software-projected interactive 3D point cloud, trajectory & keyframe viewport.
class PointCloudViewport extends StatefulWidget {
  final PointCloudBuffer cloud;
  final bool compact;

  const PointCloudViewport({
    super.key,
    required this.cloud,
    this.compact = false,
  });

  @override
  State<PointCloudViewport> createState() => _PointCloudViewportState();
}

class _PointCloudViewportState extends State<PointCloudViewport> {
  double _yaw = 0.65;
  double _pitch = 0.55;
  double _zoom = 1.0;
  // 3D orbit pivot offset in radius-normalized display-up coordinates (X right, Y up, Z forward).
  // Middle-drag pans this 3D pivot directly so left-drag ALWAYS orbits around the new screen center!
  double _targetX = 0.0;
  double _targetY = 0.0;
  double _targetZ = 0.0;
  Size _viewportSize = const Size(800, 600);
  double _pointSize = 2.4;
  PointColorMode _colorMode = PointColorMode.rgb;
  bool _showTrajectory = true;
  bool _showGrid = true;
  bool _isPanning = false;

  void _resetCamera() {
    setState(() {
      _yaw = 0.65;
      _pitch = 0.55;
      _zoom = 1.0;
      _targetX = 0.0;
      _targetY = 0.0;
      _targetZ = 0.0;
    });
  }

  void _topView() {
    setState(() {
      _yaw = 0.0;
      _pitch = 1.54;
      _zoom = 1.05;
      _targetX = 0.0;
      _targetY = 0.0;
      _targetZ = 0.0;
    });
  }

  void _panOrbitTarget(Offset screenDelta) {
    final focal = math.max(120.0, math.min(_viewportSize.width, _viewportSize.height) * 0.92);
    final normPerPx = (2.8 / _zoom) / focal;
    final cosY = math.cos(_yaw), sinY = math.sin(_yaw);
    final cosP = math.cos(_pitch), sinP = math.sin(_pitch);

    // Camera orthonormal right & up vectors in display-up 3D space (exact inverse of _PointCloudPainter.project)
    final rxX = cosY, rxY = 0.0, rxZ = sinY;
    final upX = sinP * sinY, upY = cosP, upZ = -sinP * cosY;

    final dx = screenDelta.dx * normPerPx;
    final dy = screenDelta.dy * normPerPx;
    _targetX += -dx * rxX + dy * upX;
    _targetY += -dx * rxY + dy * upY;
    _targetZ += -dx * rxZ + dy * upZ;
  }

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    final bg = Color.lerp(cs.surfaceContainerLowest, const Color(0xFF0A100F), 0.72)!;

    return ClipRRect(
      borderRadius: BorderRadius.circular(24),
      child: Container(
        decoration: BoxDecoration(
          color: bg,
          borderRadius: BorderRadius.circular(24),
          border: Border.all(color: cs.outlineVariant.withValues(alpha: 0.25)),
        ),
        child: Stack(
          children: [
            MouseRegion(
              cursor: _isPanning ? SystemMouseCursors.grabbing : SystemMouseCursors.grab,
              child: Listener(
                onPointerDown: (event) {
                  if ((event.buttons & (kMiddleMouseButton | kSecondaryMouseButton)) != 0) {
                    setState(() => _isPanning = true);
                  }
                },
                onPointerMove: (event) {
                  if ((event.buttons & (kMiddleMouseButton | kSecondaryMouseButton)) != 0) {
                    setState(() {
                      _isPanning = true;
                      _panOrbitTarget(event.delta);
                    });
                  }
                },
                onPointerUp: (_) {
                  if (_isPanning) setState(() => _isPanning = false);
                },
                onPointerCancel: (_) {
                  if (_isPanning) setState(() => _isPanning = false);
                },
                onPointerSignal: (event) {
                  if (event is PointerScrollEvent) {
                    setState(() {
                      final factor = event.scrollDelta.dy > 0 ? 0.90 : 1.11;
                      _zoom = (_zoom * factor).clamp(0.2, 12.0);
                    });
                  }
                },
                child: GestureDetector(
                  onScaleUpdate: (details) {
                    if (_isPanning) return;
                    setState(() {
                      if (details.pointerCount >= 2) {
                        _zoom = (_zoom * details.scale).clamp(0.2, 12.0);
                      } else {
                        _yaw += details.focalPointDelta.dx * 0.008;
                        _pitch = (_pitch + details.focalPointDelta.dy * 0.008).clamp(-1.55, 1.55);
                      }
                    });
                  },
                  onSecondaryTapDown: (_) {},
                  onDoubleTap: _resetCamera,
                  child: LayoutBuilder(
                    builder: (context, constraints) {
                      _viewportSize = Size(constraints.maxWidth, constraints.maxHeight);
                      return RepaintBoundary(
                        child: CustomPaint(
                          size: Size.infinite,
                          painter: _PointCloudPainter(
                            cloud: widget.cloud,
                            yaw: _yaw,
                            pitch: _pitch,
                            zoom: _zoom,
                            targetX: _targetX,
                            targetY: _targetY,
                            targetZ: _targetZ,
                            pointSize: _pointSize,
                            colorMode: _colorMode,
                            showTrajectory: _showTrajectory,
                            showGrid: _showGrid,
                            accentColor: cs.primary,
                            tertiaryColor: cs.tertiary,
                          ),
                        ),
                      );
                    },
                  ),
                ),
              ),
            ),

            // Empty placeholder
            if (widget.cloud.count == 0)
              Center(
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Icon(Icons.view_in_ar_rounded, size: 46, color: cs.primary.withValues(alpha: 0.55)),
                    const SizedBox(height: 10),
                    Text(
                      '三维点云实时视口',
                      style: TextStyle(color: Colors.white.withValues(alpha: 0.85), fontWeight: FontWeight.w600, fontSize: 15),
                    ),
                    const SizedBox(height: 4),
                    Text(
                      '导入测区 ZIP 或视频并启动 KV-SLAM 后将实时渲染稠密点云与相机轨迹',
                      style: TextStyle(color: Colors.white.withValues(alpha: 0.52), fontSize: 12),
                    ),
                  ],
                ),
              ),

            // Top-left live cloud stats pill
            Positioned(
              left: 12,
              top: 12,
              child: Container(
                padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 7),
                decoration: BoxDecoration(
                  color: Colors.black.withValues(alpha: 0.58),
                  borderRadius: BorderRadius.circular(18),
                  border: Border.all(color: Colors.white.withValues(alpha: 0.14)),
                ),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Icon(
                      widget.cloud.georefAligned ? Icons.public_rounded : Icons.hub_rounded,
                      size: 14,
                      color: widget.cloud.georefAligned ? const Color(0xFF7AD7C0) : const Color(0xFF8CCBFF),
                    ),
                    const SizedBox(width: 6),
                    Text(
                      '${widget.cloud.count} 显示点 / ${widget.cloud.totalOriginalPoints} 总点 · '
                      '${widget.cloud.georefAligned ? "ENU 米制地理坐标" : "视觉局部坐标"}',
                      style: GeoReliefTheme.monoMetric.copyWith(color: Colors.white, fontSize: 11),
                    ),
                  ],
                ),
              ),
            ),

            // Top-right quick camera controls
            if (!widget.compact)
              Positioned(
                right: 12,
                top: 12,
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    _hudButton(Icons.vertical_align_top_rounded, '顶视', _topView),
                    const SizedBox(width: 6),
                    _hudButton(Icons.center_focus_strong_rounded, '复位', _resetCamera),
                    const SizedBox(width: 6),
                    _hudButton(
                      Icons.route_rounded,
                      '轨迹',
                      () => setState(() => _showTrajectory = !_showTrajectory),
                      active: _showTrajectory,
                    ),
                    const SizedBox(width: 6),
                    _hudButton(
                      Icons.grid_on_rounded,
                      '网格',
                      () => setState(() => _showGrid = !_showGrid),
                      active: _showGrid,
                    ),
                  ],
                ),
              ),

            // Bottom floating coloration & point size bar
            if (!widget.compact)
              Positioned(
                left: 12,
                bottom: 12,
                right: 12,
                child: Row(
                  children: [
                    Container(
                      padding: const EdgeInsets.all(4),
                      decoration: BoxDecoration(
                        color: Colors.black.withValues(alpha: 0.62),
                        borderRadius: BorderRadius.circular(20),
                        border: Border.all(color: Colors.white.withValues(alpha: 0.12)),
                      ),
                      child: Row(
                        mainAxisSize: MainAxisSize.min,
                        children: PointColorMode.values.map((m) {
                          final active = _colorMode == m;
                          return InkWell(
                            borderRadius: BorderRadius.circular(16),
                            onTap: () => setState(() => _colorMode = m),
                            child: AnimatedContainer(
                              duration: const Duration(milliseconds: 180),
                              padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 6),
                              decoration: BoxDecoration(
                                color: active ? cs.primary : Colors.transparent,
                                borderRadius: BorderRadius.circular(16),
                              ),
                              child: Text(
                                m.label,
                                style: TextStyle(
                                  color: active ? cs.onPrimary : Colors.white.withValues(alpha: 0.8),
                                  fontWeight: active ? FontWeight.w700 : FontWeight.w500,
                                  fontSize: 11,
                                ),
                              ),
                            ),
                          );
                        }).toList(),
                      ),
                    ),
                    const Spacer(),
                    Container(
                      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 4),
                      decoration: BoxDecoration(
                        color: Colors.black.withValues(alpha: 0.62),
                        borderRadius: BorderRadius.circular(20),
                        border: Border.all(color: Colors.white.withValues(alpha: 0.12)),
                      ),
                      child: Row(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          Text('点径', style: TextStyle(color: Colors.white.withValues(alpha: 0.75), fontSize: 11)),
                          SizedBox(
                            width: 110,
                            child: Slider(
                              value: _pointSize,
                              min: 1.0,
                              max: 5.5,
                              onChanged: (v) => setState(() => _pointSize = v),
                            ),
                          ),
                          Text('左键旋转 · 中键拖动平移 · 滚轮缩放 · 双击复位',
                              style: TextStyle(color: Colors.white.withValues(alpha: 0.55), fontSize: 10)),
                        ],
                      ),
                    ),
                  ],
                ),
              ),
          ],
        ),
      ),
    );
  }

  Widget _hudButton(IconData icon, String tooltip, VoidCallback onTap, {bool active = false}) {
    return Tooltip(
      message: tooltip,
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(14),
        child: Container(
          padding: const EdgeInsets.all(8),
          decoration: BoxDecoration(
            color: active
                ? Theme.of(context).colorScheme.primary.withValues(alpha: 0.88)
                : Colors.black.withValues(alpha: 0.58),
            borderRadius: BorderRadius.circular(14),
            border: Border.all(color: Colors.white.withValues(alpha: 0.14)),
          ),
          child: Icon(icon, size: 17, color: Colors.white),
        ),
      ),
    );
  }
}

class _PointCloudPainter extends CustomPainter {
  final PointCloudBuffer cloud;
  final double yaw;
  final double pitch;
  final double zoom;
  final double targetX;
  final double targetY;
  final double targetZ;
  final double pointSize;
  final PointColorMode colorMode;
  final bool showTrajectory;
  final bool showGrid;
  final Color accentColor;
  final Color tertiaryColor;

  _PointCloudPainter({
    required this.cloud,
    required this.yaw,
    required this.pitch,
    required this.zoom,
    required this.targetX,
    required this.targetY,
    required this.targetZ,
    required this.pointSize,
    required this.colorMode,
    required this.showTrajectory,
    required this.showGrid,
    required this.accentColor,
    required this.tertiaryColor,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final cx = size.width * 0.5;
    final cy = size.height * 0.5;
    final n = cloud.count;
    final xyz = cloud.xyz;
    final rgb = cloud.rgb;

    // Compute scene centroid & bounding radius
    double meanX = 0, meanY = 0, meanZ = 0;
    double minElev = double.infinity, maxElev = double.negativeInfinity;
    final zIsUp = cloud.georefAligned;

    if (n > 0) {
      final sampleStep = math.max(1, n ~/ 2000);
      int cnt = 0;
      for (int i = 0; i < n; i += sampleStep) {
        final x = xyz[i * 3];
        final y = xyz[i * 3 + 1];
        final z = xyz[i * 3 + 2];
        meanX += x;
        meanY += y;
        meanZ += z;
        final elev = zIsUp ? z : -y;
        if (elev < minElev) minElev = elev;
        if (elev > maxElev) maxElev = elev;
        cnt++;
      }
      meanX /= math.max(cnt, 1);
      meanY /= math.max(cnt, 1);
      meanZ /= math.max(cnt, 1);
    }

    double radius = 1.0;
    if (n > 0) {
      final sampleStep = math.max(1, n ~/ 1000);
      double sumSq = 0;
      int cnt = 0;
      for (int i = 0; i < n; i += sampleStep) {
        final dx = xyz[i * 3] - meanX;
        final dy = xyz[i * 3 + 1] - meanY;
        final dz = xyz[i * 3 + 2] - meanZ;
        sumSq += dx * dx + dy * dy + dz * dz;
        cnt++;
      }
      radius = math.sqrt(sumSq / math.max(cnt, 1)).clamp(0.2, 5000.0);
    }

    final cosY = math.cos(yaw), sinY = math.sin(yaw);
    final cosP = math.cos(pitch), sinP = math.sin(pitch);
    final camDist = radius * 2.8 / zoom;
    final focal = math.min(size.width, size.height) * 0.92;
    final offX = targetX * radius;
    final offY = targetY * radius;
    final offZ = targetZ * radius;

    Offset? project(double wx, double wy, double wz) {
      // Map world into display-up space (X right, Y up, Z forward), centered on the panned 3D orbit pivot!
      final lx = (wx - meanX) - offX;
      final ly = (zIsUp ? (wz - meanZ) : -(wy - meanY)) - offY;
      final lz = (zIsUp ? (wy - meanY) : (wz - meanZ)) - offZ;

      // Orbit yaw around Y, then pitch around X
      final rx = cosY * lx + sinY * lz;
      final rz1 = -sinY * lx + cosY * lz;
      final ry = cosP * ly - sinP * rz1;
      final rz = sinP * ly + cosP * rz1 + camDist;

      if (rz <= 0.05) return null;
      final invZ = focal / rz;
      return Offset(cx + rx * invZ, cy - ry * invZ);
    }

    // Draw reference ground grid
    if (showGrid) {
      final gridPaint = Paint()
        ..color = Colors.white.withValues(alpha: 0.07)
        ..strokeWidth = 1.0;
      final gridStep = radius * 0.35;
      final baseElev = zIsUp ? (minElev.isFinite ? minElev : meanZ) : (meanY + radius * 0.4);
      for (int g = -5; g <= 5; g++) {
        final d = g * gridStep;
        final p1 = zIsUp
            ? project(meanX - 5 * gridStep, meanY + d, baseElev)
            : project(meanX - 5 * gridStep, baseElev, meanZ + d);
        final p2 = zIsUp
            ? project(meanX + 5 * gridStep, meanY + d, baseElev)
            : project(meanX + 5 * gridStep, baseElev, meanZ + d);
        if (p1 != null && p2 != null) canvas.drawLine(p1, p2, gridPaint);

        final p3 = zIsUp
            ? project(meanX + d, meanY - 5 * gridStep, baseElev)
            : project(meanX + d, baseElev, meanZ - 5 * gridStep);
        final p4 = zIsUp
            ? project(meanX + d, meanY + 5 * gridStep, baseElev)
            : project(meanX + d, baseElev, meanZ + 5 * gridStep);
        if (p3 != null && p4 != null) canvas.drawLine(p3, p4, gridPaint);
      }
    }

    // O(N) 24-slice back-to-front depth-bucketed rendering (Painter's algorithm):
    // Eliminates background wall bleed-through on foreground surfaces and draws up to 120,000 crisp points!
    if (n > 0) {
      final elevSpan = math.max(maxElev - minElev, 1e-4);
      final drawStep = math.max(1, n ~/ 120000);
      const int numBins = 24;
      final zNear = math.max(0.05, camDist - radius * 2.2);
      final zRange = math.max(radius * 4.4, 0.25);
      final invZRange = (numBins - 1) / zRange;
      final List<Map<int, List<double>>> depthBins = List.generate(numBins, (_) => <int, List<double>>{});

      for (int i = 0; i < n; i += drawStep) {
        final wx = xyz[i * 3];
        final wy = xyz[i * 3 + 1];
        final wz = xyz[i * 3 + 2];

        final lx = (wx - meanX) - offX;
        final ly = (zIsUp ? (wz - meanZ) : -(wy - meanY)) - offY;
        final lz = (zIsUp ? (wy - meanY) : (wz - meanZ)) - offZ;

        final rx = cosY * lx + sinY * lz;
        final rz1 = -sinY * lx + cosY * lz;
        final ry = cosP * ly - sinP * rz1;
        final rz = sinP * ly + cosP * rz1 + camDist;
        if (rz <= 0.05) continue;

        final invZ = focal / rz;
        final sx = cx + rx * invZ;
        final sy = cy - ry * invZ;
        if (sx < -10 || sx > size.width + 10 || sy < -10 || sy > size.height + 10) {
          continue;
        }

        int colorKey;
        if (colorMode == PointColorMode.rgb && rgb.length >= i * 3 + 3) {
          // 5-bit quantized RGB bucket -> crisp rich true color with fast batched drawRawPoints
          final r = rgb[i * 3] & 0xF8;
          final g = rgb[i * 3 + 1] & 0xF8;
          final b = rgb[i * 3 + 2] & 0xF8;
          colorKey = (0xFF << 24) | (r << 16) | (g << 8) | b;
        } else {
          final elev = zIsUp ? wz : -wy;
          final t = ((elev - minElev) / elevSpan).clamp(0.0, 1.0);
          if (colorMode == PointColorMode.contour) {
            final band = ((t * 16).floor() % 2 == 0) ? 0.95 : 0.65;
            colorKey = _terrainColor(t, brightness: band);
          } else {
            colorKey = _terrainColor(t);
          }
        }
        final zBin = ((rz - zNear) * invZRange).floor().clamp(0, numBins - 1);
        final list = depthBins[zBin][colorKey] ??= <double>[];
        list.add(sx);
        list.add(sy);
      }

      final ptPaint = Paint()
        ..strokeWidth = pointSize
        ..strokeCap = StrokeCap.round;
      // Paint farthest slice first -> nearest slice last so front objects cleanly occlude back walls!
      for (int b = numBins - 1; b >= 0; b--) {
        final bin = depthBins[b];
        if (bin.isEmpty) continue;
        for (final entry in bin.entries) {
          ptPaint.color = Color(entry.key);
          canvas.drawRawPoints(ui.PointMode.points, Float32List.fromList(entry.value), ptPaint);
        }
      }
    }

    // Draw camera trajectory & keyframes
    if (showTrajectory && cloud.trajectory.length >= 2) {
      final path = Path();
      bool started = false;
      for (final p in cloud.trajectory) {
        final o = project(p[0], p[1], p[2]);
        if (o == null) {
          started = false;
          continue;
        }
        if (!started) {
          path.moveTo(o.dx, o.dy);
          started = true;
        } else {
          path.lineTo(o.dx, o.dy);
        }
      }
      canvas.drawPath(
        path,
        Paint()
          ..color = accentColor
          ..style = PaintingStyle.stroke
          ..strokeWidth = 2.4
          ..strokeCap = StrokeCap.round,
      );

      final kfPaint = Paint()..color = const Color(0xFFFFB598);
      for (final kf in cloud.keyframes) {
        final o = project(kf[0], kf[1], kf[2]);
        if (o != null) {
          canvas.drawCircle(o, 4.0, kfPaint);
        }
      }
    }
  }

  static int _terrainColor(double t, {double brightness = 1.0}) {
    // Hypsometric terrain ramp: deep teal -> emerald -> ochre -> warm peak
    double r, g, b;
    if (t < 0.33) {
      final u = t / 0.33;
      r = 0.08 + u * 0.14;
      g = 0.36 + u * 0.38;
      b = 0.68 - u * 0.18;
    } else if (t < 0.66) {
      final u = (t - 0.33) / 0.33;
      r = 0.22 + u * 0.68;
      g = 0.74 - u * 0.04;
      b = 0.50 - u * 0.32;
    } else {
      final u = (t - 0.66) / 0.34;
      r = 0.90 + u * 0.08;
      g = 0.70 - u * 0.35;
      b = 0.18 + u * 0.14;
    }
    final ri = (r * brightness * 255).round().clamp(0, 255);
    final gi = (g * brightness * 255).round().clamp(0, 255);
    final bi = (b * brightness * 255).round().clamp(0, 255);
    return (0xFF << 24) | (ri << 16) | (gi << 8) | bi;
  }

  @override
  bool shouldRepaint(covariant _PointCloudPainter old) =>
      old.cloud != cloud ||
      old.yaw != yaw ||
      old.pitch != pitch ||
      old.zoom != zoom ||
      old.targetX != targetX ||
      old.targetY != targetY ||
      old.targetZ != targetZ ||
      old.pointSize != pointSize ||
      old.colorMode != colorMode ||
      old.showTrajectory != showTrajectory ||
      old.showGrid != showGrid;
}
