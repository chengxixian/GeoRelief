// SPDX-License-Identifier: GPL-3.0-or-later
import 'dart:math' as math;
import 'package:flutter/material.dart';
import '../models/slam_models.dart';
import '../theme/georelief_theme.dart';

/// 2D High-Resolution DEM Elevation Heatmap + Contour Preview generated from KV-SLAM point cloud.
class Dem2DViewer extends StatelessWidget {
  final DemGridData? dem;
  final GeorefSummary? georef;

  const Dem2DViewer({super.key, required this.dem, this.georef});

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    final data = dem;
    if (data == null) {
      return Card(
        child: Center(
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(Icons.terrain_rounded, size: 52, color: cs.primary.withValues(alpha: 0.55)),
              const SizedBox(height: 12),
              Text('暂无高分辨率 DEM 栅格', style: Theme.of(context).textTheme.titleMedium),
              const SizedBox(height: 6),
              Text(
                '完成一次 KV-SLAM 重建后，将自动从稠密三维点云栅格化生成高精度 DEM 与等高线',
                style: TextStyle(color: cs.onSurfaceVariant, fontSize: 13),
              ),
            ],
          ),
        ),
      );
    }

    return Column(
      children: [
        // Top metric chips
        Row(
          children: [
            _metricChip(cs, '网格尺寸', '${data.cols} × ${data.rows}'),
            const SizedBox(width: 10),
            _metricChip(cs, '像元分辨率', '${data.cellSize.toStringAsFixed(2)} m'),
            const SizedBox(width: 10),
            _metricChip(cs, '最低高程', '${data.minElev.toStringAsFixed(2)} m'),
            const SizedBox(width: 10),
            _metricChip(cs, '最高高程', '${data.maxElev.toStringAsFixed(2)} m'),
            if (georef != null) ...[
              const SizedBox(width: 10),
              Expanded(
                child: _metricChip(
                  cs,
                  'GeoRelief 配准',
                  georef!.aligned
                      ? 'ENU 已对齐 · RMSE ${georef!.rmseM.toStringAsFixed(2)}m'
                      : '纯视觉局部坐标系',
                ),
              ),
            ],
          ],
        ),
        const SizedBox(height: 14),
        Expanded(
          child: ClipRRect(
            borderRadius: BorderRadius.circular(24),
            child: Container(
              width: double.infinity,
              decoration: BoxDecoration(
                color: cs.surfaceContainerLowest,
                borderRadius: BorderRadius.circular(24),
                border: Border.all(color: cs.outlineVariant.withValues(alpha: 0.26)),
              ),
              child: CustomPaint(
                painter: _DemPainter(dem: data, contourColor: Colors.black.withValues(alpha: 0.35)),
              ),
            ),
          ),
        ),
      ],
    );
  }

  Widget _metricChip(ColorScheme cs, String label, String value) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
      decoration: BoxDecoration(
        color: cs.surfaceContainerLow,
        borderRadius: BorderRadius.circular(18),
        border: Border.all(color: cs.outlineVariant.withValues(alpha: 0.25)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(label, style: TextStyle(color: cs.onSurfaceVariant, fontSize: 11)),
          const SizedBox(height: 2),
          Text(value, style: GeoReliefTheme.monoMetric.copyWith(color: cs.onSurface, fontSize: 13)),
        ],
      ),
    );
  }
}

class _DemPainter extends CustomPainter {
  final DemGridData dem;
  final Color contourColor;

  _DemPainter({required this.dem, required this.contourColor});

  @override
  void paint(Canvas canvas, Size size) {
    final pad = 28.0;
    final availW = math.max(size.width - pad * 2, 10.0);
    final availH = math.max(size.height - pad * 2, 10.0);
    final scale = math.min(availW / dem.cols, availH / dem.rows);
    final drawW = dem.cols * scale;
    final drawH = dem.rows * scale;
    final ox = (size.width - drawW) * 0.5;
    final oy = (size.height - drawH) * 0.5;

    final span = math.max(dem.maxElev - dem.minElev, 1e-4);
    final paint = Paint()..style = PaintingStyle.fill;
    final contourPaint = Paint()
      ..color = contourColor
      ..strokeWidth = 0.85;

    for (int r = 0; r < dem.rows; r++) {
      final row = dem.grid[r];
      // Row 0 is south (yllcorner), draw north at top
      final py = oy + (dem.rows - 1 - r) * scale;
      for (int c = 0; c < dem.cols; c++) {
        final v = row[c];
        if (v == null) continue;
        final t = ((v - dem.minElev) / span).clamp(0.0, 1.0);
        paint.color = _hypsoColor(t);
        final px = ox + c * scale;
        canvas.drawRect(Rect.fromLTWH(px, py, scale + 0.5, scale + 0.5), paint);

        // Lightweight discrete contour edge highlight across 12 elevation bands
        if (c + 1 < dem.cols) {
          final vr = row[c + 1];
          if (vr != null) {
            final b1 = (t * 12).floor();
            final b2 = (((vr - dem.minElev) / span).clamp(0.0, 1.0) * 12).floor();
            if (b1 != b2) {
              canvas.drawLine(Offset(px + scale, py), Offset(px + scale, py + scale), contourPaint);
            }
          }
        }
        if (r + 1 < dem.rows) {
          final vu = dem.grid[r + 1][c];
          if (vu != null) {
            final b1 = (t * 12).floor();
            final b2 = (((vu - dem.minElev) / span).clamp(0.0, 1.0) * 12).floor();
            if (b1 != b2) {
              canvas.drawLine(Offset(px, py), Offset(px + scale, py), contourPaint);
            }
          }
        }
      }
    }
  }

  Color _hypsoColor(double t) {
    if (t < 0.35) {
      final u = t / 0.35;
      return Color.fromARGB(255, (24 + u * 30).round(), (108 + u * 80).round(), (142 - u * 30).round());
    }
    if (t < 0.70) {
      final u = (t - 0.35) / 0.35;
      return Color.fromARGB(255, (54 + u * 165).round(), (188 - u * 25).round(), (112 - u * 65).round());
    }
    final u = (t - 0.70) / 0.30;
    return Color.fromARGB(255, (219 + u * 28).round(), (163 - u * 85).round(), (47 + u * 30).round());
  }

  @override
  bool shouldRepaint(covariant _DemPainter old) => old.dem != dem;
}
