// SPDX-License-Identifier: GPL-3.0-or-later
import 'dart:async';
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;
import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import '../models/slam_models.dart';
import '../services/d3d11_point_cloud_bridge.dart';
import '../theme/georelief_theme.dart';

enum PointColorMode {
  rgb('真实色彩'),
  elevation('高程热力'),
  contour('等高分层');

  final String label;
  const PointColorMode(this.label);
}

enum OrbitControlMode {
  turntable('转台 Z 轴'),
  trackball('自由 3 轴');

  final String label;
  const OrbitControlMode(this.label);
}

enum _AxisSnap {
  posX('+X', '右视 (+X)', Color(0xFFE84A5F), 1, 0, 0, true),
  negX('-X', '左视 (-X)', Color(0xFFE84A5F), -1, 0, 0, false),
  posY('+Y', '后视 (+Y)', Color(0xFF5FD35F), 0, 1, 0, true),
  negY('-Y', '前视 (-Y)', Color(0xFF5FD35F), 0, -1, 0, false),
  posZ('+Z', '顶视 (+Z)', Color(0xFF4A9EFF), 0, 0, 1, true),
  negZ('-Z', '底视 (-Z)', Color(0xFF4A9EFF), 0, 0, -1, false);

  final String shortLabel;
  final String tooltip;
  final Color color;
  final double ux;
  final double uy;
  final double uz;
  final bool isPositive;

  const _AxisSnap(
    this.shortLabel,
    this.tooltip,
    this.color,
    this.ux,
    this.uy,
    this.uz,
    this.isPositive,
  );

  _AxisSnap get opposite => switch (this) {
        _AxisSnap.posX => _AxisSnap.negX,
        _AxisSnap.negX => _AxisSnap.posX,
        _AxisSnap.posY => _AxisSnap.negY,
        _AxisSnap.negY => _AxisSnap.posY,
        _AxisSnap.posZ => _AxisSnap.negZ,
        _AxisSnap.negZ => _AxisSnap.posZ,
      };
}

/// Immutable right-handed unit quaternion mapping Blender Z-Up world vectors
/// `(X right/East, Y forward/North, Z up)` into camera view space `(camRight, camUp, camBack)`.
class _Quat {
  final double w, x, y, z;

  const _Quat(this.w, this.x, this.y, this.z);

  static const _Quat identity = _Quat(1, 0, 0, 0);

  factory _Quat.fromAxisAngle(double ax, double ay, double az, double rad) {
    final len = math.sqrt(ax * ax + ay * ay + az * az);
    if (len < 1e-12) return identity;
    final half = rad * 0.5;
    final s = math.sin(half) / len;
    return _Quat(math.cos(half), ax * s, ay * s, az * s).normalized();
  }

  /// Build rotation quaternion whose rows are orthonormal right-handed `(right, up, back)`.
  factory _Quat.fromBasis(
    double r00, double r01, double r02,
    double r10, double r11, double r12,
    double r20, double r21, double r22,
  ) {
    final tr = r00 + r11 + r22;
    double w, x, y, z;
    if (tr > 0.0) {
      final s = math.sqrt(tr + 1.0) * 2.0;
      w = 0.25 * s;
      x = (r21 - r12) / s;
      y = (r02 - r20) / s;
      z = (r10 - r01) / s;
    } else if (r00 > r11 && r00 > r22) {
      final s = math.sqrt(1.0 + r00 - r11 - r22) * 2.0;
      w = (r21 - r12) / s;
      x = 0.25 * s;
      y = (r01 + r10) / s;
      z = (r02 + r20) / s;
    } else if (r11 > r22) {
      final s = math.sqrt(1.0 + r11 - r00 - r22) * 2.0;
      w = (r02 - r20) / s;
      x = (r01 + r10) / s;
      y = 0.25 * s;
      z = (r12 + r21) / s;
    } else {
      final s = math.sqrt(1.0 + r22 - r00 - r11) * 2.0;
      w = (r10 - r01) / s;
      x = (r02 + r20) / s;
      y = (r12 + r21) / s;
      z = 0.25 * s;
    }
    return _Quat(w, x, y, z).normalized();
  }

  /// Canonical Blender Z-Up views.
  static final _Quat viewFront = _Quat.fromBasis(1, 0, 0, 0, 0, 1, 0, -1, 0); // Looking from -Y toward +Y
  static final _Quat viewBack = _Quat.fromBasis(-1, 0, 0, 0, 0, 1, 0, 1, 0);  // Looking from +Y toward -Y
  static final _Quat viewRight = _Quat.fromBasis(0, 1, 0, 0, 0, 1, 1, 0, 0);  // Looking from +X toward -X
  static final _Quat viewLeft = _Quat.fromBasis(0, -1, 0, 0, 0, 1, -1, 0, 0); // Looking from -X toward +X
  static final _Quat viewTop = _Quat.fromBasis(1, 0, 0, 0, 1, 0, 0, 0, 1);    // Looking from +Z down toward -Z
  static final _Quat viewBottom = _Quat.fromBasis(1, 0, 0, 0, -1, 0, 0, 0, -1); // Looking from -Z up toward +Z

  /// Default Blender 3/4 isometric perspective angle.
  static final _Quat viewDefault =
      _Quat.fromAxisAngle(1, 0, 0, 0.48) * viewFront * _Quat.fromAxisAngle(0, 0, 1, -0.68);

  static _Quat forAxis(_AxisSnap axis) => switch (axis) {
        _AxisSnap.posX => viewRight,
        _AxisSnap.negX => viewLeft,
        _AxisSnap.posY => viewBack,
        _AxisSnap.negY => viewFront,
        _AxisSnap.posZ => viewTop,
        _AxisSnap.negZ => viewBottom,
      };

  _Quat normalized() {
    final len = math.sqrt(w * w + x * x + y * y + z * z);
    if (len < 1e-12) return identity;
    final inv = 1.0 / len;
    return _Quat(w * inv, x * inv, y * inv, z * inv);
  }

  _Quat operator *(_Quat o) {
    return _Quat(
      w * o.w - x * o.x - y * o.y - z * o.z,
      w * o.x + x * o.w + y * o.z - z * o.y,
      w * o.y - x * o.z + y * o.w + z * o.x,
      w * o.z + x * o.y - y * o.x + z * o.w,
    ).normalized();
  }

  double dot(_Quat o) => w * o.w + x * o.x + y * o.y + z * o.z;

  static _Quat slerp(_Quat a, _Quat b, double t) {
    double cosTheta = a.dot(b);
    double bw = b.w, bx = b.x, by = b.y, bz = b.z;
    if (cosTheta < 0.0) {
      cosTheta = -cosTheta;
      bw = -bw;
      bx = -bx;
      by = -by;
      bz = -bz;
    }
    if (cosTheta > 0.9995) {
      return _Quat(
        a.w + t * (bw - a.w),
        a.x + t * (bx - a.x),
        a.y + t * (by - a.y),
        a.z + t * (bz - a.z),
      ).normalized();
    }
    final theta = math.acos(cosTheta.clamp(-1.0, 1.0));
    final sinTheta = math.sin(theta);
    final wa = math.sin((1.0 - t) * theta) / sinTheta;
    final wb = math.sin(t * theta) / sinTheta;
    return _Quat(
      wa * a.w + wb * bw,
      wa * a.x + wb * bx,
      wa * a.y + wb * by,
      wa * a.z + wb * bz,
    ).normalized();
  }

  /// Convert to row-major 3x3 rotation matrix `[r00,r01,r02, r10,r11,r12, r20,r21,r22]`.
  Float64List toMatrix3() {
    final xx = x * x, yy = y * y, zz = z * z;
    final xy = x * y, xz = x * z, yz = y * z;
    final wx = w * x, wy = w * y, wz = w * z;
    return Float64List.fromList([
      1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy),
      2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
      2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy),
    ]);
  }

  /// True when two orientations match within `degTolerance` degrees.
  bool isNear(_Quat other, {double degTolerance = 5.0}) {
    final c = dot(other).abs().clamp(0.0, 1.0);
    final angDeg = 2.0 * math.acos(c) * (180.0 / math.pi);
    return angDeg <= degTolerance;
  }

  @override
  bool operator ==(Object other) =>
      other is _Quat && w == other.w && x == other.x && y == other.y && z == other.z;

  @override
  int get hashCode => Object.hash(w, x, y, z);
}

/// Smooth 60 FPS Blender-style 3-axis quaternion interactive 3D point cloud, camera frustum & follow-video viewport.
class PointCloudViewport extends StatefulWidget {
  final PointCloudBuffer cloud;
  final bool compact;
  final bool isRunning;
  final String renderBackendMode; // 'igpu' | 'dgpu' | 'cpu'

  const PointCloudViewport({
    super.key,
    required this.cloud,
    this.compact = false,
    this.isRunning = false,
    this.renderBackendMode = 'igpu',
  });

  @override
  State<PointCloudViewport> createState() => _PointCloudViewportState();
}

({double meanX, double meanY, double meanZ, double radius, double minElev, double maxElev}) _computeSceneBounds(
    PointCloudBuffer cloud) {
  final n = cloud.count;
  final xyz = cloud.xyz;
  final zIsUp = cloud.georefAligned;
  double meanX = 0, meanY = 0, meanZ = 0;
  double minElev = double.infinity, maxElev = double.negativeInfinity;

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
  return (meanX: meanX, meanY: meanY, meanZ: meanZ, radius: radius, minElev: minElev, maxElev: maxElev);
}

/// Convert OpenCV 12-float c2w pose into exact Blender Z-Up viewport camera quaternion + basis.
({_Quat rot, double fwdX, double fwdY, double fwdZ, double upX, double upY, double upZ, double posX, double posY, double posZ})
    _poseMat12ToBlenderView(List<double> m12, bool zIsUp) {
  double zupX(double vx, double vy, double vz) => vx;
  double zupY(double vx, double vy, double vz) => zIsUp ? vy : vz;
  double zupZ(double vx, double vy, double vz) => zIsUp ? vz : -vy;

  // OpenCV c2w columns: +X=right, +Y=down (so -Y=up), +Z=forward (so -Z=back toward viewer)
  final rx = zupX(m12[0], m12[4], m12[8]);
  final ry = zupY(m12[0], m12[4], m12[8]);
  final rz = zupZ(m12[0], m12[4], m12[8]);

  final ux = zupX(-m12[1], -m12[5], -m12[9]);
  final uy = zupY(-m12[1], -m12[5], -m12[9]);
  final uz = zupZ(-m12[1], -m12[5], -m12[9]);

  final fx = zupX(m12[2], m12[6], m12[10]);
  final fy = zupY(m12[2], m12[6], m12[10]);
  final fz = zupZ(m12[2], m12[6], m12[10]);

  final rot = _Quat.fromBasis(rx, ry, rz, ux, uy, uz, -fx, -fy, -fz);
  return (
    rot: rot,
    fwdX: fx,
    fwdY: fy,
    fwdZ: fz,
    upX: ux,
    upY: uy,
    upZ: uz,
    posX: m12[3],
    posY: m12[7],
    posZ: m12[11],
  );
}

class _PointCloudViewportState extends State<PointCloudViewport> with SingleTickerProviderStateMixin {
  _Quat _rot = _Quat.viewDefault;
  double _zoom = 1.0;
  // 3D orbit pivot offset in radius-normalized Blender Z-Up coordinates (X right/E, Y forward/N, Z up).
  double _targetX = 0.0;
  double _targetY = 0.0;
  double _targetZ = 0.0;

  Size _viewportSize = const Size(800, 600);
  double _pointSize = 2.4;
  PointColorMode _colorMode = PointColorMode.rgb;
  OrbitControlMode _orbitMode = OrbitControlMode.turntable;
  String? _pinnedAxisLock; // User-toggled 'X' | 'Y' | 'Z' single-axis constraint for main viewport drag
  String? _activeGizmoAxis; // Temporarily locked 'X' | 'Y' | 'Z' while dragging an axis bubble on the gizmo
  double _lockedAxisDeltaDeg = 0.0;
  bool _isOrtho = false;
  bool _showTrajectory = true;
  bool _showCameras = true;
  bool _showGrid = true;
  bool _followCamera = false;

  bool _isPanning = false;
  bool _isOrbiting = false;
  bool _isRolling = false;
  int? _activePointer;
  Offset? _lastPointerPos;

  // Smooth quaternion SLERP camera transition (240ms easeOutCubic) for Blender XYZ gizmo & hotkeys
  late final AnimationController _animCtrl;
  _Quat _animStartRot = _Quat.viewDefault;
  _Quat _animEndRot = _Quat.viewDefault;
  double _animStartZoom = 1.0;
  double _animEndZoom = 1.0;
  double _animStartTX = 0, _animStartTY = 0, _animStartTZ = 0;
  double _animEndTX = 0, _animEndTY = 0, _animEndTZ = 0;
  bool _animResetTarget = false;

  final FocusNode _focusNode = FocusNode();

  // Native Direct3D 11 hardware renderer (iGPU preferred -> automatic dGPU fallback -> CPU Canvas fallback)
  D3D11RendererHandle? _d3dHandle;
  PointCloudBuffer? _d3dUploadedCloud;
  ({double meanX, double meanY, double meanZ, double radius, double minElev, double maxElev})? _cachedBounds;
  PointCloudBuffer? _cachedBoundsCloud;
  bool _d3dRenderInFlight = false;
  bool _d3dDirty = false;
  int _d3dInitEpoch = 0;
  int _lastD3DRenderKey = 0;

  bool get _useD3D => _d3dHandle != null && widget.renderBackendMode != 'cpu';

  ({double meanX, double meanY, double meanZ, double radius, double minElev, double maxElev}) _getBounds(
      PointCloudBuffer cloud) {
    if (_cachedBounds != null && identical(_cachedBoundsCloud, cloud)) {
      return _cachedBounds!;
    }
    _cachedBoundsCloud = cloud;
    _cachedBounds = _computeSceneBounds(cloud);
    return _cachedBounds!;
  }

  @override
  void initState() {
    super.initState();
    _followCamera = widget.isRunning;
    _animCtrl = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 240),
    )..addListener(() {
        final t = Curves.easeOutCubic.transform(_animCtrl.value);
        setState(() {
          _rot = _Quat.slerp(_animStartRot, _animEndRot, t);
          _zoom = _animStartZoom + (_animEndZoom - _animStartZoom) * t;
          if (_animResetTarget) {
            _targetX = _animStartTX + (_animEndTX - _animStartTX) * t;
            _targetY = _animStartTY + (_animEndTY - _animStartTY) * t;
            _targetZ = _animStartTZ + (_animEndTZ - _animStartTZ) * t;
          }
        });
        _scheduleD3DRender();
      });
    _initD3DRenderer();
  }

  Future<void> _initD3DRenderer() async {
    final epoch = ++_d3dInitEpoch;
    final prev = _d3dHandle;
    if (prev != null) {
      _d3dHandle = null;
      _d3dUploadedCloud = null;
      await D3D11PointCloudBridge.disposeRenderer(prev.textureId);
    }
    if (widget.renderBackendMode == 'cpu') {
      if (mounted) setState(() {});
      return;
    }
    final handle = await D3D11PointCloudBridge.createRenderer(preferMode: widget.renderBackendMode);
    if (!mounted || epoch != _d3dInitEpoch) {
      if (handle != null) {
        await D3D11PointCloudBridge.disposeRenderer(handle.textureId);
      }
      return;
    }
    setState(() {
      _d3dHandle = handle;
      _d3dUploadedCloud = null;
    });
    if (handle != null) {
      _scheduleD3DRender();
    }
  }

  void _scheduleD3DRender() {
    if (!_useD3D) return;
    _d3dDirty = true;
    if (_d3dRenderInFlight) return;
    unawaited(_flushD3DRender());
  }

  Future<void> _flushD3DRender() async {
    if (_d3dRenderInFlight) return;
    _d3dRenderInFlight = true;
    try {
      while (_d3dDirty && mounted && _useD3D) {
        _d3dDirty = false;
        final handle = _d3dHandle;
        if (handle == null) break;
        final cloud = widget.cloud;

        if (!identical(_d3dUploadedCloud, cloud)) {
          _d3dUploadedCloud = cloud;
          await D3D11PointCloudBridge.setPointCloud(handle.textureId, cloud.xyz, cloud.rgb, cloud.count);
        }
        if (!mounted || !_useD3D) break;

        final w = _viewportSize.width.round().clamp(64, 2560);
        final h = _viewportSize.height.round().clamp(64, 1440);
        if (cloud.count == 0) {
          _lastD3DRenderKey = 0;
          break;
        }
        final renderKey = Object.hash(
          handle.textureId,
          identityHashCode(cloud),
          cloud.count,
          w,
          h,
          _rot,
          _zoom,
          _isOrtho,
          _targetX,
          _targetY,
          _targetZ,
          _pointSize,
          _colorMode,
        );
        if (renderKey == _lastD3DRenderKey) break;
        _lastD3DRenderKey = renderKey;

        final bounds = _getBounds(cloud);
        final m = _rot.toMatrix3();
        await D3D11PointCloudBridge.renderFrame(
          textureId: handle.textureId,
          width: w,
          height: h,
          rotMat3: m,
          meanX: bounds.meanX,
          meanY: bounds.meanY,
          meanZ: bounds.meanZ,
          radius: bounds.radius,
          minElev: bounds.minElev,
          maxElev: bounds.maxElev,
          targetX: _targetX,
          targetY: _targetY,
          targetZ: _targetZ,
          zoom: _zoom,
          pointSize: _pointSize,
          isOrtho: _isOrtho,
          zIsUp: cloud.georefAligned,
          colorMode: _colorMode.index,
        );
      }
    } finally {
      _d3dRenderInFlight = false;
    }
  }

  @override
  void didUpdateWidget(covariant PointCloudViewport oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.renderBackendMode != widget.renderBackendMode) {
      unawaited(_initD3DRenderer());
    }
    if (!oldWidget.isRunning && widget.isRunning) {
      // Auto-lock 3D camera onto the live video perspective whenever reconstruction starts!
      _followCamera = true;
      _isOrtho = false;
      _syncFollowCamera(smooth: false);
    } else if (oldWidget.isRunning && !widget.isRunning) {
      // Smoothly release follow lock at completion so user can freely orbit the final cloud
      _followCamera = false;
    } else if (_followCamera && widget.cloud.currentPoseMat != oldWidget.cloud.currentPoseMat) {
      _syncFollowCamera(smooth: true);
    }
    if (!identical(oldWidget.cloud, widget.cloud) || oldWidget.isRunning != widget.isRunning) {
      _scheduleD3DRender();
    }
  }

  void _syncFollowCamera({required bool smooth}) {
    final mat = widget.cloud.currentPoseMat;
    if (mat == null || mat.length < 12) return;
    if (_animCtrl.isAnimating) _animCtrl.stop();

    final bounds = _computeSceneBounds(widget.cloud);
    final zIsUp = widget.cloud.georefAligned;
    final view = _poseMat12ToBlenderView(mat, zIsUp);

    // Camera center in radius-normalized Blender Z-Up coordinates
    final camX = (view.posX - bounds.meanX) / bounds.radius;
    final camY = (zIsUp ? (view.posY - bounds.meanY) : (view.posZ - bounds.meanZ)) / bounds.radius;
    final camZ = (zIsUp ? (view.posZ - bounds.meanZ) : -(view.posY - bounds.meanY)) / bounds.radius;

    // Place viewport eye right behind & slightly above the real shooting camera frustum
    // so 3D point growth matches the left-hand live video orientation left/right/up/down!
    const double followZoom = 1.55;
    const double camDistNorm = 2.8 / followZoom;
    const double trailDist = 0.36;
    const double liftUp = 0.12;
    final ahead = camDistNorm - trailDist;

    final goalTX = camX + ahead * view.fwdX + liftUp * view.upX;
    final goalTY = camY + ahead * view.fwdY + liftUp * view.upY;
    final goalTZ = camZ + ahead * view.fwdZ + liftUp * view.upZ;

    if (!smooth) {
      _rot = view.rot;
      _zoom = followZoom;
      _targetX = goalTX;
      _targetY = goalTY;
      _targetZ = goalTZ;
    } else {
      const double alpha = 0.38;
      _rot = _Quat.slerp(_rot, view.rot, alpha);
      _zoom = _zoom + (followZoom - _zoom) * 0.25;
      _targetX = _targetX + (goalTX - _targetX) * alpha;
      _targetY = _targetY + (goalTY - _targetY) * alpha;
      _targetZ = _targetZ + (goalTZ - _targetZ) * alpha;
    }
  }

  void _toggleFollowCamera() {
    setState(() {
      _followCamera = !_followCamera;
      if (_followCamera) {
        _isOrtho = false;
        _syncFollowCamera(smooth: false);
      }
    });
  }

  @override
  void dispose() {
    ++_d3dInitEpoch;
    final h = _d3dHandle;
    _d3dHandle = null;
    if (h != null) {
      unawaited(D3D11PointCloudBridge.disposeRenderer(h.textureId));
    }
    _animCtrl.dispose();
    _focusNode.dispose();
    super.dispose();
  }

  void _animateTo(_Quat targetRot, {double? targetZoom, bool resetTarget = false}) {
    _followCamera = false;
    _animStartRot = _rot;
    _animEndRot = targetRot.normalized();
    _animStartZoom = _zoom;
    _animEndZoom = targetZoom ?? _zoom;
    _animStartTX = _targetX;
    _animStartTY = _targetY;
    _animStartTZ = _targetZ;
    _animEndTX = 0.0;
    _animEndTY = 0.0;
    _animEndTZ = 0.0;
    _animResetTarget = resetTarget;
    _animCtrl.forward(from: 0.0);
  }

  void _resetCamera() {
    setState(() {
      _pinnedAxisLock = null;
      _activeGizmoAxis = null;
      _lockedAxisDeltaDeg = 0.0;
    });
    _animateTo(_Quat.viewDefault, targetZoom: 1.0, resetTarget: true);
  }

  /// Rotate strictly around ONE single world axis ('X', 'Y', or 'Z') — the locked world axis
  /// stays 100% stationary on screen while the other two axes revolve purely around it!
  void _applySingleAxisDrag(String axis, Offset delta) {
    if (delta == Offset.zero) return;
    if (_animCtrl.isAnimating) _animCtrl.stop();
    const double sens = 0.0075;
    final double ux = axis == 'X' ? 1.0 : 0.0;
    final double uy = axis == 'Y' ? 1.0 : 0.0;
    final double uz = axis == 'Z' ? 1.0 : 0.0;

    // Project world axis into camera space to find natural screen-perpendicular drag direction
    final m = _rot.toMatrix3();
    final vx = m[0] * ux + m[1] * uy + m[2] * uz;
    final vy = m[3] * ux + m[4] * uy + m[5] * uz;
    final vz = m[6] * ux + m[7] * uy + m[8] * uz;
    final projLen = math.sqrt(vx * vx + vy * vy);
    double signedPx;
    if (projLen > 0.25) {
      // Screen direction of +axis is (vx, -vy); perpendicular is (vy, vx)
      // e.g. for +Z pointing up (0, 1): perp = (1, 0) -> horizontal dx spins cleanly around Z!
      // e.g. for +X pointing right (1, 0): perp = (0, 1) -> vertical dy pitches cleanly around X!
      signedPx = (delta.dx * vy + delta.dy * vx) / projLen;
    } else {
      // Viewing almost straight down the axis: horizontal drag spins smoothly around it
      signedPx = delta.dx * (vz >= 0.0 ? 1.0 : -1.0);
    }

    final dRad = signedPx * sens;
    setState(() {
      _followCamera = false;
      _rot = _rot * _Quat.fromAxisAngle(ux, uy, uz, dRad);
      _lockedAxisDeltaDeg += dRad * (180.0 / math.pi);
    });
  }

  String? _effectiveAxisLock() {
    if (_activeGizmoAxis != null) return _activeGizmoAxis;
    if (_pinnedAxisLock != null) return _pinnedAxisLock;
    final pressed = HardwareKeyboard.instance.logicalKeysPressed;
    if (pressed.contains(LogicalKeyboardKey.keyX)) return 'X';
    if (pressed.contains(LogicalKeyboardKey.keyY)) return 'Y';
    if (pressed.contains(LogicalKeyboardKey.keyZ)) return 'Z';
    return null;
  }

  void _snapToAxis(_AxisSnap axis) {
    final target = _Quat.forAxis(axis);
    // Exact Blender behavior: clicking the already-active axis flips to its opposite side!
    final resolved = _rot.isNear(target, degTolerance: 6.0) ? _Quat.forAxis(axis.opposite) : target;
    _animateTo(resolved);
  }

  /// Apply natural cursor-following 3-axis orbit delta (zero pitch lock, zero gimbal lock).
  void _applyOrbitDelta(Offset delta, {OrbitControlMode? forceMode}) {
    if (delta == Offset.zero) return;
    if (_animCtrl.isAnimating) _animCtrl.stop();
    const double sens = 0.0075;
    final mode = forceMode ?? _orbitMode;
    setState(() {
      _followCamera = false;
      if (mode == OrbitControlMode.trackball) {
        // True 3-axis Blender Trackball: rotate around screen axis perpendicular to mouse motion
        final mag = math.sqrt(delta.dx * delta.dx + delta.dy * delta.dy);
        if (mag > 1e-6) {
          final ax = delta.dy / mag;
          final ay = delta.dx / mag;
          final qStep = _Quat.fromAxisAngle(ax, ay, 0.0, mag * sens);
          _rot = qStep * _rot;
        }
      } else {
        // Blender Turntable around World Z + unobstructed full 360° camera-X pitch!
        // Flip world-Z spin sign naturally when camera is upside down (R[1][2] < 0) so dragging right always feels natural.
        final m = _rot.toMatrix3();
        final upZSign = m[5] >= 0.0 ? 1.0 : -1.0;
        final qYaw = _Quat.fromAxisAngle(0.0, 0.0, 1.0, delta.dx * sens * upZSign);
        final qPitch = _Quat.fromAxisAngle(1.0, 0.0, 0.0, delta.dy * sens);
        _rot = qPitch * _rot * qYaw;
      }
    });
  }

  /// Roll camera around the viewing Z-axis (like steering a wheel around viewport center).
  void _applyRollFromPointer(Offset prevPos, Offset curPos) {
    if (_animCtrl.isAnimating) _animCtrl.stop();
    final center = Offset(_viewportSize.width * 0.5, _viewportSize.height * 0.5);
    final v0 = prevPos - center;
    final v1 = curPos - center;
    double dAngle;
    if (v0.distance > 18.0 && v1.distance > 18.0) {
      // Exact screen-space steering-wheel angle delta (inverted Y because screen Y points down)
      final a0 = math.atan2(-v0.dy, v0.dx);
      final a1 = math.atan2(-v1.dy, v1.dx);
      dAngle = a1 - a0;
      if (dAngle > math.pi) dAngle -= 2.0 * math.pi;
      if (dAngle < -math.pi) dAngle += 2.0 * math.pi;
    } else {
      dAngle = (curPos.dx - prevPos.dx) * 0.008;
    }
    setState(() {
      _followCamera = false;
      _rot = _Quat.fromAxisAngle(0.0, 0.0, 1.0, dAngle) * _rot;
    });
  }

  void _applyRollDegrees(double deg) {
    if (_animCtrl.isAnimating) _animCtrl.stop();
    setState(() {
      _followCamera = false;
      _rot = _Quat.fromAxisAngle(0.0, 0.0, 1.0, deg * math.pi / 180.0) * _rot;
    });
  }

  /// Exact 1:1 pixel-locked 3D pan shifting the Blender Z-Up orbit pivot along camera right/up vectors.
  void _panOrbitTarget(Offset screenDelta) {
    if (_animCtrl.isAnimating) _animCtrl.stop();
    final focal = math.max(120.0, math.min(_viewportSize.width, _viewportSize.height) * 0.92);
    final normPerPx = (2.8 / _zoom) / focal;
    final m = _rot.toMatrix3();
    // Row 0 = camera right in world Z-Up; Row 1 = camera up in world Z-Up
    final rxX = m[0], rxY = m[1], rxZ = m[2];
    final upX = m[3], upY = m[4], upZ = m[5];

    final dx = screenDelta.dx * normPerPx;
    final dy = screenDelta.dy * normPerPx;
    setState(() {
      _followCamera = false;
      _targetX += -dx * rxX + dy * upX;
      _targetY += -dx * rxY + dy * upY;
      _targetZ += -dx * rxZ + dy * upZ;
    });
  }

  KeyEventResult _handleKeyEvent(FocusNode node, KeyEvent event) {
    if (event is! KeyDownEvent) return KeyEventResult.ignored;
    final key = event.logicalKey;
    final ctrl = HardwareKeyboard.instance.isControlPressed;

    if (key == LogicalKeyboardKey.digit1 || key == LogicalKeyboardKey.numpad1) {
      _animateTo(ctrl ? _Quat.viewBack : _Quat.viewFront);
      return KeyEventResult.handled;
    }
    if (key == LogicalKeyboardKey.digit3 || key == LogicalKeyboardKey.numpad3) {
      _animateTo(ctrl ? _Quat.viewLeft : _Quat.viewRight);
      return KeyEventResult.handled;
    }
    if (key == LogicalKeyboardKey.digit7 || key == LogicalKeyboardKey.numpad7) {
      _animateTo(ctrl ? _Quat.viewBottom : _Quat.viewTop);
      return KeyEventResult.handled;
    }
    if (key == LogicalKeyboardKey.digit5 || key == LogicalKeyboardKey.numpad5) {
      setState(() => _isOrtho = !_isOrtho);
      return KeyEventResult.handled;
    }
    if (key == LogicalKeyboardKey.digit0 ||
        key == LogicalKeyboardKey.numpad0 ||
        key == LogicalKeyboardKey.home) {
      _resetCamera();
      return KeyEventResult.handled;
    }
    if (key == LogicalKeyboardKey.keyQ) {
      _applyRollDegrees(15.0);
      return KeyEventResult.handled;
    }
    if (key == LogicalKeyboardKey.keyE) {
      _applyRollDegrees(-15.0);
      return KeyEventResult.handled;
    }
    if (key == LogicalKeyboardKey.keyR) {
      setState(() {
        _orbitMode = _orbitMode == OrbitControlMode.trackball
            ? OrbitControlMode.turntable
            : OrbitControlMode.trackball;
      });
      return KeyEventResult.handled;
    }
    if (key == LogicalKeyboardKey.escape && _pinnedAxisLock != null) {
      setState(() {
        _pinnedAxisLock = null;
        _lockedAxisDeltaDeg = 0.0;
      });
      return KeyEventResult.handled;
    }
    return KeyEventResult.ignored;
  }

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    final bg = Color.lerp(cs.surfaceContainerLowest, const Color(0xFF0A100F), 0.72)!;
    final isInteracting = _isPanning || _isOrbiting || _isRolling;

    return Focus(
      focusNode: _focusNode,
      includeSemantics: false,
      onKeyEvent: _handleKeyEvent,
      child: ClipRRect(
        borderRadius: BorderRadius.circular(24),
        child: Container(
          decoration: BoxDecoration(
            color: bg,
            borderRadius: BorderRadius.circular(24),
            border: Border.all(color: cs.outlineVariant.withValues(alpha: 0.25)),
          ),
          child: LayoutBuilder(
            builder: (context, constraints) {
              final nextSize = Size(constraints.maxWidth, constraints.maxHeight);
              final sizeChanged = (nextSize.width - _viewportSize.width).abs() > 1.0 ||
                  (nextSize.height - _viewportSize.height).abs() > 1.0;
              _viewportSize = nextSize;
              if (_useD3D && widget.cloud.count > 0 && (sizeChanged || !_d3dRenderInFlight)) {
                WidgetsBinding.instance.addPostFrameCallback((_) => _scheduleD3DRender());
              }
              final isNarrow = nextSize.width < 700;
              final isVeryNarrow = nextSize.width < 520;
              final gizmoSize = widget.compact ? 82.0 : (isNarrow ? 88.0 : 104.0);

              return Stack(
                children: [
                  // Main 3D viewport interaction canvas
                  MouseRegion(
                    cursor: _isPanning
                        ? SystemMouseCursors.move
                        : (_isOrbiting || _isRolling)
                            ? SystemMouseCursors.grabbing
                            : SystemMouseCursors.grab,
                    child: Listener(
                      onPointerDown: (event) {
                        if (!_focusNode.hasFocus) _focusNode.requestFocus();
                        _activePointer = event.pointer;
                        _lastPointerPos = event.localPosition;
                        final isMidOrRight =
                            (event.buttons & (kMiddleMouseButton | kSecondaryMouseButton)) != 0;
                        final isShift = HardwareKeyboard.instance.isShiftPressed;
                        final isAlt = HardwareKeyboard.instance.isAltPressed;
                        setState(() {
                          if (isMidOrRight || isShift) {
                            _isPanning = true;
                            _isOrbiting = false;
                            _isRolling = false;
                          } else if ((event.buttons & kPrimaryMouseButton) != 0) {
                            if (isAlt) {
                              _isRolling = true;
                              _isOrbiting = false;
                              _isPanning = false;
                            } else {
                              _isOrbiting = true;
                              _isRolling = false;
                              _isPanning = false;
                            }
                          }
                        });
                      },
                      onPointerMove: (event) {
                        if (_activePointer != event.pointer) return;
                        final prevPos = _lastPointerPos ?? event.localPosition;
                        _lastPointerPos = event.localPosition;
                        final isMidOrRight =
                            (event.buttons & (kMiddleMouseButton | kSecondaryMouseButton)) != 0;
                        final isShift = HardwareKeyboard.instance.isShiftPressed;
                        final isAlt = HardwareKeyboard.instance.isAltPressed;

                        if (_isPanning || isMidOrRight || isShift) {
                          if (!_isPanning) setState(() => _isPanning = true);
                          _panOrbitTarget(event.delta);
                        } else if (_isRolling || isAlt) {
                          if (!_isRolling) setState(() => _isRolling = true);
                          _applyRollFromPointer(prevPos, event.localPosition);
                        } else if (_isOrbiting || (event.buttons & kPrimaryMouseButton) != 0) {
                          if (!_isOrbiting) setState(() => _isOrbiting = true);
                          final locked = _effectiveAxisLock();
                          if (locked != null) {
                            _applySingleAxisDrag(locked, event.delta);
                          } else {
                            _applyOrbitDelta(event.delta);
                          }
                        }
                      },
                      onPointerUp: (event) {
                        if (_activePointer == event.pointer) {
                          _activePointer = null;
                          _lastPointerPos = null;
                          if (_isPanning || _isOrbiting || _isRolling) {
                            setState(() {
                              _isPanning = false;
                              _isOrbiting = false;
                              _isRolling = false;
                              _lockedAxisDeltaDeg = 0.0;
                            });
                          }
                        }
                      },
                      onPointerCancel: (event) {
                        if (_activePointer == event.pointer) {
                          _activePointer = null;
                          _lastPointerPos = null;
                          setState(() {
                            _isPanning = false;
                            _isOrbiting = false;
                            _isRolling = false;
                          });
                        }
                      },
                      onPointerSignal: (event) {
                        if (event is PointerScrollEvent) {
                          if (_animCtrl.isAnimating) _animCtrl.stop();
                          setState(() {
                            _followCamera = false;
                            final factor = event.scrollDelta.dy > 0 ? 0.89 : 1.12;
                            _zoom = (_zoom * factor).clamp(0.15, 20.0);
                          });
                        }
                      },
                      child: GestureDetector(
                        behavior: HitTestBehavior.translucent,
                        onDoubleTap: _resetCamera,
                        onSecondaryTapDown: (_) {},
                        child: _useD3D
                            ? Stack(
                                fit: StackFit.expand,
                                children: [
                                  // Layer 1: Floor XYZ grid behind the hardware point cloud
                                  if (_showGrid)
                                    RepaintBoundary(
                                      child: CustomPaint(
                                        size: Size.infinite,
                                        painter: _PointCloudPainter(
                                          cloud: widget.cloud,
                                          rot: _rot,
                                          zoom: _zoom,
                                          isOrtho: _isOrtho,
                                          targetX: _targetX,
                                          targetY: _targetY,
                                          targetZ: _targetZ,
                                          pointSize: _pointSize,
                                          colorMode: _colorMode,
                                          showTrajectory: false,
                                          showCameras: false,
                                          showGrid: true,
                                          showPivotCrosshair: false,
                                          drawPoints: false,
                                          isStreaming: widget.isRunning,
                                          accentColor: cs.primary,
                                          tertiaryColor: cs.tertiary,
                                        ),
                                      ),
                                    ),
                                  // Layer 2: Native Direct3D 11 Hardware Point Cloud Texture (iGPU preferred!)
                                  if (widget.cloud.count > 0)
                                    Texture(
                                      textureId: _d3dHandle!.textureId,
                                      filterQuality: FilterQuality.low,
                                    ),
                                  // Layer 3: Trajectory, 3D camera frustums, survey diamonds & pivot crosshair on top
                                  RepaintBoundary(
                                    child: CustomPaint(
                                      size: Size.infinite,
                                      painter: _PointCloudPainter(
                                        cloud: widget.cloud,
                                        rot: _rot,
                                        zoom: _zoom,
                                        isOrtho: _isOrtho,
                                        targetX: _targetX,
                                        targetY: _targetY,
                                        targetZ: _targetZ,
                                        pointSize: _pointSize,
                                        colorMode: _colorMode,
                                        showTrajectory: _showTrajectory,
                                        showCameras: _showCameras,
                                        showGrid: false,
                                        showPivotCrosshair: isInteracting,
                                        drawPoints: false,
                                        isStreaming: widget.isRunning,
                                        accentColor: cs.primary,
                                        tertiaryColor: cs.tertiary,
                                      ),
                                    ),
                                  ),
                                ],
                              )
                            : RepaintBoundary(
                                child: CustomPaint(
                                  size: Size.infinite,
                                  painter: _PointCloudPainter(
                                    cloud: widget.cloud,
                                    rot: _rot,
                                    zoom: _zoom,
                                    isOrtho: _isOrtho,
                                    targetX: _targetX,
                                    targetY: _targetY,
                                    targetZ: _targetZ,
                                    pointSize: _pointSize,
                                    colorMode: _colorMode,
                                    showTrajectory: _showTrajectory,
                                    showCameras: _showCameras,
                                    showGrid: _showGrid,
                                    showPivotCrosshair: isInteracting,
                                    drawPoints: true,
                                    isStreaming: widget.isRunning,
                                    accentColor: cs.primary,
                                    tertiaryColor: cs.tertiary,
                                  ),
                                ),
                              ),
                      ),
                    ),
                  ),

                  // Empty placeholder (padded clear of top/bottom HUD zones)
                  if (widget.cloud.count == 0)
                    IgnorePointer(
                      child: Padding(
                        padding: const EdgeInsets.fromLTRB(24, 96, 24, 68),
                        child: Center(
                          child: Column(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              Icon(Icons.view_in_ar_rounded, size: 44, color: cs.primary.withValues(alpha: 0.55)),
                              const SizedBox(height: 10),
                              Text(
                                '三维点云实时视口',
                                style: TextStyle(color: Colors.white.withValues(alpha: 0.85), fontWeight: FontWeight.w600, fontSize: 15),
                              ),
                              const SizedBox(height: 4),
                              Text(
                                '导入测区 ZIP 或视频并启动 KV-SLAM 后将实时渲染稠密点云与相机轨迹',
                                textAlign: TextAlign.center,
                                style: TextStyle(color: Colors.white.withValues(alpha: 0.52), fontSize: 12),
                              ),
                            ],
                          ),
                        ),
                      ),
                    ),

                  // Unified non-overlapping Top HUD: Left = Stats + Wrapping Toolbar + Axis-Lock badge; Right = XYZ Gizmo
                  Positioned(
                    left: 12,
                    right: 12,
                    top: 10,
                    child: Row(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              // Stats pill (constrained so it never touches the right XYZ gizmo)
                              IgnorePointer(
                                child: Container(
                                  padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 6),
                                  decoration: BoxDecoration(
                                    color: Colors.black.withValues(alpha: 0.60),
                                    borderRadius: BorderRadius.circular(16),
                                    border: Border.all(color: Colors.white.withValues(alpha: 0.14)),
                                  ),
                                  child: Row(
                                    mainAxisSize: MainAxisSize.min,
                                    children: [
                                      Icon(
                                        widget.cloud.georefAligned ? Icons.public_rounded : Icons.hub_rounded,
                                        size: 13.5,
                                        color: widget.cloud.georefAligned
                                            ? const Color(0xFF7AD7C0)
                                            : const Color(0xFF8CCBFF),
                                      ),
                                      const SizedBox(width: 6),
                                      Flexible(
                                        child: Text(
                                          isVeryNarrow
                                              ? '${widget.cloud.count}/${widget.cloud.totalOriginalPoints} 点 · '
                                                '${widget.cloud.georefAligned ? "ENU" : "局部"} · '
                                                '${_useD3D ? _d3dHandle!.shortBadge : "Canvas"}'
                                              : '${widget.cloud.count} 显示点 / ${widget.cloud.totalOriginalPoints} 总点 · '
                                                '${widget.cloud.georefAligned ? "ENU 米制" : "视觉局部"} · '
                                                '${_isOrtho ? "正交" : "透视"} · '
                                                '${_useD3D ? _d3dHandle!.shortBadge : "Canvas 兼容"}',
                                          maxLines: 1,
                                          overflow: TextOverflow.ellipsis,
                                          style: GeoReliefTheme.monoMetric.copyWith(color: Colors.white, fontSize: 11),
                                        ),
                                      ),
                                    ],
                                  ),
                                ),
                              ),
                              // Wrapping quick-action toolbar (always cleanly below stats & left of XYZ gizmo)
                              if (!widget.compact) ...[
                                const SizedBox(height: 8),
                                Wrap(
                                  spacing: 6,
                                  runSpacing: 6,
                                  crossAxisAlignment: WrapCrossAlignment.center,
                                  children: [
                                    if (widget.cloud.currentPoseMat != null || widget.isRunning)
                                      _hudModeChip(
                                        icon: _followCamera ? Icons.videocam_rounded : Icons.videocam_outlined,
                                        label: _followCamera ? '跟随中' : '跟随视角',
                                        tooltip: '锁定 3D 视口与左侧视频拍摄视角完全一致（拖动鼠标随时切回自由视角）',
                                        active: _followCamera,
                                        onTap: _toggleFollowCamera,
                                      ),
                                    _hudModeChip(
                                      icon: _orbitMode == OrbitControlMode.trackball
                                          ? Icons.threed_rotation_rounded
                                          : Icons.sync_rounded,
                                      label: _orbitMode.label,
                                      tooltip: '切换旋转模式 (快捷键 R)：自由 3 轴轨迹球 / Blender 转台 Z 轴',
                                      active: _orbitMode == OrbitControlMode.trackball,
                                      onTap: () => setState(() {
                                        _orbitMode = _orbitMode == OrbitControlMode.trackball
                                            ? OrbitControlMode.turntable
                                            : OrbitControlMode.trackball;
                                      }),
                                    ),
                                    _hudButton(
                                      _isOrtho ? Icons.crop_square_rounded : Icons.view_in_ar_rounded,
                                      _isOrtho ? '正交投影 (按 5 切透视)' : '透视投影 (按 5 切正交)',
                                      () => setState(() => _isOrtho = !_isOrtho),
                                      active: _isOrtho,
                                    ),
                                    _hudButton(Icons.center_focus_strong_rounded, '复位视角 (Home / 双击)', _resetCamera),
                                    _hudButton(
                                      Icons.photo_camera_front_rounded,
                                      '显示/隐藏拍摄机位与相机视锥',
                                      () => setState(() => _showCameras = !_showCameras),
                                      active: _showCameras,
                                    ),
                                    _hudButton(
                                      Icons.route_rounded,
                                      '相机轨迹',
                                      () => setState(() => _showTrajectory = !_showTrajectory),
                                      active: _showTrajectory,
                                    ),
                                    _hudButton(
                                      Icons.grid_on_rounded,
                                      'XYZ 坐标网格',
                                      () => setState(() => _showGrid = !_showGrid),
                                      active: _showGrid,
                                    ),
                                  ],
                                ),
                              ],
                              // Active single-axis lock pill (positioned cleanly in flow, zero overlap!)
                              if (_activeGizmoAxis != null || _pinnedAxisLock != null) ...[
                                const SizedBox(height: 8),
                                IgnorePointer(
                                  child: Builder(builder: (_) {
                                    final ax = _activeGizmoAxis ?? _pinnedAxisLock!;
                                    final col = ax == 'X'
                                        ? const Color(0xFFE84A5F)
                                        : (ax == 'Y' ? const Color(0xFF5FD35F) : const Color(0xFF4A9EFF));
                                    final degTxt = _lockedAxisDeltaDeg.abs() >= 0.05
                                        ? ' (${_lockedAxisDeltaDeg >= 0 ? "+" : ""}${_lockedAxisDeltaDeg.toStringAsFixed(1)}°)'
                                        : '';
                                    return Container(
                                      padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 5),
                                      decoration: BoxDecoration(
                                        color: Colors.black.withValues(alpha: 0.74),
                                        borderRadius: BorderRadius.circular(16),
                                        border: Border.all(color: col.withValues(alpha: 0.9), width: 1.4),
                                      ),
                                      child: Row(
                                        mainAxisSize: MainAxisSize.min,
                                        children: [
                                          Container(
                                            width: 8,
                                            height: 8,
                                            decoration: BoxDecoration(color: col, shape: BoxShape.circle),
                                          ),
                                          const SizedBox(width: 6),
                                          Flexible(
                                            child: Text(
                                              '单轴锁定 $ax 轴旋转$degTxt · 其余两轴不动',
                                              maxLines: 1,
                                              overflow: TextOverflow.ellipsis,
                                              style: GeoReliefTheme.monoMetric.copyWith(color: Colors.white, fontSize: 11),
                                            ),
                                          ),
                                        ],
                                      ),
                                    );
                                  }),
                                ),
                              ],
                            ],
                          ),
                        ),
                        const SizedBox(width: 10),
                        // Right-pinned Blender XYZ 3-Axis Navigation Gizmo + single-axis lock bar
                        Column(
                          mainAxisSize: MainAxisSize.min,
                          crossAxisAlignment: CrossAxisAlignment.center,
                          children: [
                            _BlenderAxisGizmo(
                              size: gizmoSize,
                              rot: _rot,
                              lockedAxis: _activeGizmoAxis ?? _pinnedAxisLock,
                              onAxisSnap: _snapToAxis,
                              onSingleAxisDragStart: (ax) => setState(() {
                                _activeGizmoAxis = ax;
                                _lockedAxisDeltaDeg = 0.0;
                              }),
                              onSingleAxisDragEnd: () => setState(() {
                                _activeGizmoAxis = null;
                                _lockedAxisDeltaDeg = 0.0;
                              }),
                              onSingleAxisDrag: (ax, delta) => _applySingleAxisDrag(ax, delta * 1.25),
                              onOrbitDelta: (delta) => _applyOrbitDelta(delta, forceMode: _orbitMode),
                            ),
                            if (!widget.compact) ...[
                              const SizedBox(height: 4),
                              Container(
                                padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 3),
                                decoration: BoxDecoration(
                                  color: Colors.black.withValues(alpha: 0.64),
                                  borderRadius: BorderRadius.circular(14),
                                  border: Border.all(color: Colors.white.withValues(alpha: 0.14)),
                                ),
                                child: Row(
                                  mainAxisSize: MainAxisSize.min,
                                  children: [
                                    for (final item in const [
                                      ('X', Color(0xFFE84A5F)),
                                      ('Y', Color(0xFF5FD35F)),
                                      ('Z', Color(0xFF4A9EFF)),
                                    ])
                                      Tooltip(
                                        message: _pinnedAxisLock == item.$1
                                            ? '点击解除 ${item.$1} 轴锁定'
                                            : '锁定仅绕 ${item.$1} 轴单轴旋转（拖动视口其余两轴不动）',
                                        child: InkWell(
                                          borderRadius: BorderRadius.circular(10),
                                          onTap: () => setState(() {
                                            _pinnedAxisLock = _pinnedAxisLock == item.$1 ? null : item.$1;
                                            _lockedAxisDeltaDeg = 0.0;
                                          }),
                                          child: Container(
                                            margin: const EdgeInsets.symmetric(horizontal: 2),
                                            padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 3),
                                            decoration: BoxDecoration(
                                              color: _pinnedAxisLock == item.$1
                                                  ? item.$2.withValues(alpha: 0.90)
                                                  : Colors.transparent,
                                              borderRadius: BorderRadius.circular(10),
                                              border: Border.all(
                                                color: item.$2.withValues(alpha: _pinnedAxisLock == item.$1 ? 1.0 : 0.45),
                                              ),
                                            ),
                                            child: Text(
                                              '锁${item.$1}',
                                              style: TextStyle(
                                                color: Colors.white,
                                                fontSize: 10,
                                                fontWeight: _pinnedAxisLock == item.$1 ? FontWeight.w800 : FontWeight.w600,
                                              ),
                                            ),
                                          ),
                                        ),
                                      ),
                                  ],
                                ),
                              ),
                            ],
                          ],
                        ),
                      ],
                    ),
                  ),

                  // Bottom floating coloration & point size bar (responsive Wrap -> zero overlap on narrow panes!)
                  if (!widget.compact)
                    Positioned(
                      left: 12,
                      bottom: 12,
                      right: 12,
                      child: Wrap(
                        alignment: WrapAlignment.spaceBetween,
                        crossAxisAlignment: WrapCrossAlignment.center,
                        spacing: 8,
                        runSpacing: 6,
                        children: [
                          Container(
                            padding: const EdgeInsets.all(4),
                            decoration: BoxDecoration(
                              color: Colors.black.withValues(alpha: 0.64),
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
                                    padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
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
                          Container(
                            padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 2),
                            decoration: BoxDecoration(
                              color: Colors.black.withValues(alpha: 0.64),
                              borderRadius: BorderRadius.circular(20),
                              border: Border.all(color: Colors.white.withValues(alpha: 0.12)),
                            ),
                            child: Row(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                Text('点径', style: TextStyle(color: Colors.white.withValues(alpha: 0.78), fontSize: 11)),
                                SizedBox(
                                  width: isVeryNarrow ? 68 : 84,
                                  height: 30,
                                  child: Slider(
                                    value: _pointSize,
                                    min: 1.0,
                                    max: 5.5,
                                    onChanged: (v) => setState(() => _pointSize = v),
                                  ),
                                ),
                                if (!isNarrow)
                                  Text(
                                    '左键旋转 · Alt+左键/Q·E滚转 · 中/右键平移 · 滚轮缩放',
                                    style: TextStyle(color: Colors.white.withValues(alpha: 0.58), fontSize: 10),
                                  ),
                              ],
                            ),
                          ),
                        ],
                      ),
                    ),
                ],
              );
            },
          ),
        ),
      ),
    );
  }

  Widget _hudModeChip({
    required IconData icon,
    required String label,
    required String tooltip,
    required bool active,
    required VoidCallback onTap,
  }) {
    return Tooltip(
      message: tooltip,
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(14),
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 7),
          decoration: BoxDecoration(
            color: active
                ? Theme.of(context).colorScheme.primary.withValues(alpha: 0.88)
                : Colors.black.withValues(alpha: 0.58),
            borderRadius: BorderRadius.circular(14),
            border: Border.all(color: Colors.white.withValues(alpha: 0.16)),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(icon, size: 15, color: Colors.white),
              const SizedBox(width: 5),
              Text(
                label,
                style: const TextStyle(color: Colors.white, fontSize: 11, fontWeight: FontWeight.w600),
              ),
            ],
          ),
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

/// Interactive Blender-style XYZ 3-Axis Navigation Gizmo:
/// - Click any X/Y/Z axis bubble to smoothly SLERP-snap to that orthogonal view (re-click flips opposite!).
/// - Drag directly on an X, Y, or Z axis bubble to lock rotation STRICTLY to that single axis!
/// - Drag on the empty gizmo sphere to smoothly orbit with the current orbit mode.
class _BlenderAxisGizmo extends StatefulWidget {
  final double size;
  final _Quat rot;
  final String? lockedAxis;
  final ValueChanged<_AxisSnap> onAxisSnap;
  final ValueChanged<String> onSingleAxisDragStart;
  final VoidCallback onSingleAxisDragEnd;
  final void Function(String axis, Offset delta) onSingleAxisDrag;
  final ValueChanged<Offset> onOrbitDelta;

  const _BlenderAxisGizmo({
    required this.size,
    required this.rot,
    this.lockedAxis,
    required this.onAxisSnap,
    required this.onSingleAxisDragStart,
    required this.onSingleAxisDragEnd,
    required this.onSingleAxisDrag,
    required this.onOrbitDelta,
  });

  @override
  State<_BlenderAxisGizmo> createState() => _BlenderAxisGizmoState();
}

class _BlenderAxisGizmoState extends State<_BlenderAxisGizmo> {
  bool _hovered = false;
  bool _dragging = false;
  _AxisSnap? _hoveredAxis;
  String? _dragAxisLock; // 'X' | 'Y' | 'Z' when drag started on a specific axis handle!
  Offset? _downPos;
  double _dragDist = 0.0;

  static String _axisGroup(_AxisSnap ax) => switch (ax) {
        _AxisSnap.posX || _AxisSnap.negX => 'X',
        _AxisSnap.posY || _AxisSnap.negY => 'Y',
        _AxisSnap.posZ || _AxisSnap.negZ => 'Z',
      };

  List<({ _AxisSnap axis, Offset pos, double depth })> _projectedHandles() {
    final c = widget.size * 0.5;
    final arm = widget.size * 0.34;
    final m = widget.rot.toMatrix3();
    final items = <({ _AxisSnap axis, Offset pos, double depth })>[];
    for (final ax in _AxisSnap.values) {
      final vx = m[0] * ax.ux + m[1] * ax.uy + m[2] * ax.uz;
      final vy = m[3] * ax.ux + m[4] * ax.uy + m[5] * ax.uz;
      final vz = m[6] * ax.ux + m[7] * ax.uy + m[8] * ax.uz;
      items.add((axis: ax, pos: Offset(c + vx * arm, c - vy * arm), depth: vz));
    }
    items.sort((a, b) => a.depth.compareTo(b.depth));
    return items;
  }

  _AxisSnap? _hitTestAxis(Offset localPos) {
    final handles = _projectedHandles();
    final hitRadius = widget.size * 0.155;
    // Test front-most handle first!
    for (int i = handles.length - 1; i >= 0; i--) {
      if ((handles[i].pos - localPos).distance <= hitRadius) {
        return handles[i].axis;
      }
    }
    return null;
  }

  @override
  Widget build(BuildContext context) {
    final tooltipText = _hoveredAxis != null
        ? '单击：${_hoveredAxis!.tooltip}（再点反转）· 按住此轴拖动：仅绕 ${_axisGroup(_hoveredAxis!)} 轴单轴旋转'
        : 'XYZ 导航球：按住红X/绿Y/蓝Z拖动单轴精调，拖动空白处旋转，点击切正交视角';

    return Tooltip(
      message: tooltipText,
      waitDuration: const Duration(milliseconds: 500),
      child: MouseRegion(
        onEnter: (_) => setState(() => _hovered = true),
        onExit: (_) => setState(() {
          _hovered = false;
          _hoveredAxis = null;
        }),
        onHover: (event) {
          final hit = _hitTestAxis(event.localPosition);
          if (hit != _hoveredAxis) {
            setState(() => _hoveredAxis = hit);
          }
        },
        cursor: _dragging
            ? SystemMouseCursors.grabbing
            : (_hoveredAxis != null ? SystemMouseCursors.click : SystemMouseCursors.grab),
        child: Listener(
          behavior: HitTestBehavior.opaque,
          onPointerDown: (event) {
            if ((event.buttons & kPrimaryMouseButton) != 0) {
              _downPos = event.localPosition;
              _dragDist = 0.0;
              final hit = _hitTestAxis(event.localPosition);
              _dragAxisLock = hit != null ? _axisGroup(hit) : null;
              setState(() => _dragging = true);
            }
          },
          onPointerMove: (event) {
            if (!_dragging) return;
            final prevDist = _dragDist;
            _dragDist += event.delta.distance;
            if (_dragDist > 3.5) {
              if (_dragAxisLock != null) {
                if (prevDist <= 3.5) {
                  widget.onSingleAxisDragStart(_dragAxisLock!);
                }
                widget.onSingleAxisDrag(_dragAxisLock!, event.delta);
              } else {
                widget.onOrbitDelta(event.delta * 1.25);
              }
            }
          },
          onPointerUp: (event) {
            if (!_dragging) return;
            final wasClick = _dragDist <= 4.0 && _downPos != null;
            final hadAxisDrag = _dragDist > 3.5 && _dragAxisLock != null;
            final upPos = event.localPosition;
            setState(() {
              _dragging = false;
              _downPos = null;
              _dragDist = 0.0;
              _dragAxisLock = null;
            });
            if (hadAxisDrag) {
              widget.onSingleAxisDragEnd();
            } else if (wasClick) {
              final hit = _hitTestAxis(upPos);
              if (hit != null) {
                widget.onAxisSnap(hit);
              }
            }
          },
          onPointerCancel: (_) {
            final hadAxisDrag = _dragDist > 3.5 && _dragAxisLock != null;
            setState(() {
              _dragging = false;
              _downPos = null;
              _dragDist = 0.0;
              _dragAxisLock = null;
            });
            if (hadAxisDrag) {
              widget.onSingleAxisDragEnd();
            }
          },
          child: SizedBox(
            width: widget.size,
            height: widget.size,
            child: CustomPaint(
              painter: _BlenderAxisGizmoPainter(
                rot: widget.rot,
                handles: _projectedHandles(),
                hovered: _hovered || _dragging,
                hoveredAxis: _hoveredAxis,
                lockedAxis: _dragAxisLock ?? widget.lockedAxis,
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _BlenderAxisGizmoPainter extends CustomPainter {
  final _Quat rot;
  final List<({ _AxisSnap axis, Offset pos, double depth })> handles;
  final bool hovered;
  final _AxisSnap? hoveredAxis;
  final String? lockedAxis;

  _BlenderAxisGizmoPainter({
    required this.rot,
    required this.handles,
    required this.hovered,
    required this.hoveredAxis,
    this.lockedAxis,
  });

  static String _group(_AxisSnap ax) => switch (ax) {
        _AxisSnap.posX || _AxisSnap.negX => 'X',
        _AxisSnap.posY || _AxisSnap.negY => 'Y',
        _AxisSnap.posZ || _AxisSnap.negZ => 'Z',
      };

  @override
  void paint(Canvas canvas, Size size) {
    final center = Offset(size.width * 0.5, size.height * 0.5);
    final bgRadius = size.width * 0.46;
    final posBubbleR = size.width * 0.105;
    final negBubbleR = size.width * 0.082;

    // Translucent Blender sphere backdrop
    canvas.drawCircle(
      center,
      bgRadius,
      Paint()..color = Colors.black.withValues(alpha: hovered ? 0.54 : 0.34),
    );
    canvas.drawCircle(
      center,
      bgRadius,
      Paint()
        ..color = Colors.white.withValues(alpha: hovered ? 0.22 : 0.10)
        ..style = PaintingStyle.stroke
        ..strokeWidth = 1.2,
    );

    // Subtle origin dot
    canvas.drawCircle(center, 2.2, Paint()..color = Colors.white.withValues(alpha: 0.35));

    // Paint all 6 axes back-to-front by Z depth
    for (final h in handles) {
      final ax = h.axis;
      final isLocked = lockedAxis != null && _group(ax) == lockedAxis;
      final isDimmed = lockedAxis != null && !isLocked;
      final isHover = hoveredAxis == ax || isLocked;
      final baseFade = (0.55 + 0.45 * ((h.depth + 1.0) * 0.5)).clamp(0.45, 1.0);
      final depthFade = isDimmed ? baseFade * 0.30 : baseFade;
      final bubbleR = ax.isPositive ? posBubbleR : negBubbleR;

      // Positive axes draw solid colored rod from center to handle edge
      if (ax.isPositive) {
        final dir = h.pos - center;
        final len = dir.distance;
        if (len > bubbleR) {
          final rodEnd = center + dir * ((len - bubbleR * 0.85) / len);
          canvas.drawLine(
            center,
            rodEnd,
            Paint()
              ..color = ax.color.withValues(alpha: isHover ? 1.0 : depthFade * 0.92)
              ..strokeWidth = isLocked ? 3.2 : (isHover ? 2.8 : 2.2)
              ..strokeCap = StrokeCap.round,
          );
        }
      }

      if (ax.isPositive) {
        canvas.drawCircle(
          h.pos,
          bubbleR,
          Paint()..color = ax.color.withValues(alpha: isHover ? 1.0 : depthFade),
        );
      } else {
        // Negative axis: dark hollow translucent bubble with colored rim (classic Blender look)
        canvas.drawCircle(
          h.pos,
          bubbleR,
          Paint()..color = Color.lerp(Colors.black, ax.color, isHover ? 0.55 : 0.25)!.withValues(alpha: isDimmed ? 0.45 : 0.85),
        );
        canvas.drawCircle(
          h.pos,
          bubbleR,
          Paint()
            ..color = ax.color.withValues(alpha: isHover ? 1.0 : depthFade * 0.88)
            ..style = PaintingStyle.stroke
            ..strokeWidth = isHover ? 2.0 : 1.5,
        );
      }

      if (isHover) {
        canvas.drawCircle(
          h.pos,
          bubbleR + 2.2,
          Paint()
            ..color = Colors.white.withValues(alpha: isLocked ? 0.98 : 0.9)
            ..style = PaintingStyle.stroke
            ..strokeWidth = isLocked ? 2.0 : 1.6,
        );
      }

      // Draw crisp label: always on +X/+Y/+Z, and on -X/-Y/-Z when hovered or facing viewer
      final showLabel = ax.isPositive || isHover || h.depth > 0.25;
      if (showLabel) {
        final text = ax.isPositive ? ax.shortLabel.substring(1) : ax.shortLabel;
        final tp = TextPainter(
          text: TextSpan(
            text: text,
            style: TextStyle(
              color: Colors.white.withValues(alpha: isDimmed ? 0.35 : (isHover ? 1.0 : (ax.isPositive ? 0.96 : 0.86))),
              fontSize: ax.isPositive ? (size.width * 0.115) : (size.width * 0.088),
              fontWeight: FontWeight.w800,
              height: 1.0,
            ),
          ),
          textDirection: TextDirection.ltr,
        )..layout();
        tp.paint(canvas, h.pos - Offset(tp.width * 0.5, tp.height * 0.5));
      }
    }
  }

  @override
  bool shouldRepaint(covariant _BlenderAxisGizmoPainter old) =>
      old.rot != rot || old.hovered != hovered || old.hoveredAxis != hoveredAxis || old.lockedAxis != lockedAxis;
}

class _PointCloudPainter extends CustomPainter {
  final PointCloudBuffer cloud;
  final _Quat rot;
  final double zoom;
  final bool isOrtho;
  final double targetX;
  final double targetY;
  final double targetZ;
  final double pointSize;
  final PointColorMode colorMode;
  final bool showTrajectory;
  final bool showCameras;
  final bool showGrid;
  final bool showPivotCrosshair;
  final bool drawPoints;
  final bool isStreaming;
  final Color accentColor;
  final Color tertiaryColor;

  _PointCloudPainter({
    required this.cloud,
    required this.rot,
    required this.zoom,
    required this.isOrtho,
    required this.targetX,
    required this.targetY,
    required this.targetZ,
    required this.pointSize,
    required this.colorMode,
    required this.showTrajectory,
    required this.showCameras,
    required this.showGrid,
    required this.showPivotCrosshair,
    this.drawPoints = true,
    required this.isStreaming,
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

    final bounds = _computeSceneBounds(cloud);
    final meanX = bounds.meanX;
    final meanY = bounds.meanY;
    final meanZ = bounds.meanZ;
    final radius = bounds.radius;
    final minElev = bounds.minElev;
    final maxElev = bounds.maxElev;
    final zIsUp = cloud.georefAligned;

    final m = rot.toMatrix3();
    final r00 = m[0], r01 = m[1], r02 = m[2];
    final r10 = m[3], r11 = m[4], r12 = m[5];
    final r20 = m[6], r21 = m[7], r22 = m[8];

    final camDist = radius * 2.8 / zoom;
    final focal = math.min(size.width, size.height) * 0.92;
    final orthoScale = focal / math.max(camDist, 1e-4);
    final offX = targetX * radius;
    final offY = targetY * radius;
    final offZ = targetZ * radius;

    // Project a point already in centered Blender Z-Up space (lx=E/X, ly=N/Y, lz=Up/Z)
    Offset? projectLocalZUp(double lx, double ly, double lz) {
      final px = lx - offX;
      final py = ly - offY;
      final pz = lz - offZ;
      final vx = r00 * px + r01 * py + r02 * pz;
      final vy = r10 * px + r11 * py + r12 * pz;
      final vz = r20 * px + r21 * py + r22 * pz;
      if (isOrtho) {
        return Offset(cx + vx * orthoScale, cy - vy * orthoScale);
      }
      final depth = camDist - vz;
      if (depth <= 0.05) return null;
      final invZ = focal / depth;
      return Offset(cx + vx * invZ, cy - vy * invZ);
    }

    // Map raw world coordinates into centered Blender Z-Up space and project
    Offset? projectWorld(double wx, double wy, double wz) {
      final lx = wx - meanX;
      final ly = zIsUp ? (wy - meanY) : (wz - meanZ);
      final lz = zIsUp ? (wz - meanZ) : -(wy - meanY);
      return projectLocalZUp(lx, ly, lz);
    }

    // Draw Blender-style XY ground grid + Red X / Green Y / Blue Z world origin axis lines
    if (showGrid) {
      final gridPaint = Paint()
        ..color = Colors.white.withValues(alpha: 0.075)
        ..strokeWidth = 1.0;
      final gridStep = radius * 0.35;
      final baseZ = zIsUp
          ? ((minElev.isFinite ? minElev : meanZ) - meanZ)
          : (minElev.isFinite ? (minElev - (-meanY)) : -radius * 0.4);
      final span = 5.0 * gridStep;

      for (int g = -5; g <= 5; g++) {
        if (g == 0) continue; // Drawn below in Blender X-Red / Y-Green!
        final d = g * gridStep;
        final p1 = projectLocalZUp(-span, d, baseZ);
        final p2 = projectLocalZUp(span, d, baseZ);
        if (p1 != null && p2 != null) canvas.drawLine(p1, p2, gridPaint);

        final p3 = projectLocalZUp(d, -span, baseZ);
        final p4 = projectLocalZUp(d, span, baseZ);
        if (p3 != null && p4 != null) canvas.drawLine(p3, p4, gridPaint);
      }

      // Blender Red X-axis line across floor
      final xNeg = projectLocalZUp(-span, 0, baseZ);
      final xPos = projectLocalZUp(span, 0, baseZ);
      if (xNeg != null && xPos != null) {
        canvas.drawLine(
          xNeg,
          xPos,
          Paint()
            ..color = const Color(0xFFE84A5F).withValues(alpha: 0.48)
            ..strokeWidth = 1.4,
        );
      }
      // Blender Green Y-axis line across floor
      final yNeg = projectLocalZUp(0, -span, baseZ);
      final yPos = projectLocalZUp(0, span, baseZ);
      if (yNeg != null && yPos != null) {
        canvas.drawLine(
          yNeg,
          yPos,
          Paint()
            ..color = const Color(0xFF5FD35F).withValues(alpha: 0.48)
            ..strokeWidth = 1.4,
        );
      }
      // Blender Blue Z-axis vertical indicator rising from origin
      final zBase = projectLocalZUp(0, 0, baseZ);
      final zTop = projectLocalZUp(0, 0, baseZ + gridStep * 2.2);
      if (zBase != null && zTop != null) {
        canvas.drawLine(
          zBase,
          zTop,
          Paint()
            ..color = const Color(0xFF4A9EFF).withValues(alpha: 0.52)
            ..strokeWidth = 1.4,
        );
      }
    }

    // O(N) back-to-front depth-bucketed rendering (Painter's algorithm):
    // While streaming: lean 8-bin + 4-bit RGB (<=50k live points, ~20x fewer heap allocations -> low RAM, 60 FPS).
    // When paused/finished: full 24-bin + 5-bit RGB (up to 120k crisp points).
    if (drawPoints && n > 0) {
      final elevSpan = math.max(maxElev - minElev, 1e-4);
      final int maxDrawPts = isStreaming ? 50000 : 120000;
      final drawStep = math.max(1, n ~/ maxDrawPts);
      final int numBins = isStreaming ? 8 : 24;
      final int rgbMask = isStreaming ? 0xF0 : 0xF8;
      final zNear = math.max(0.05, camDist - radius * 2.2);
      final zRange = math.max(radius * 4.4, 0.25);
      final invZRange = (numBins - 1) / zRange;
      final List<Map<int, List<double>>> depthBins = List.generate(numBins, (_) => <int, List<double>>{});

      for (int i = 0; i < n; i += drawStep) {
        final wx = xyz[i * 3];
        final wy = xyz[i * 3 + 1];
        final wz = xyz[i * 3 + 2];

        // Blender Z-Up coordinates centered on the 3D orbit pivot
        final px = (wx - meanX) - offX;
        final py = (zIsUp ? (wy - meanY) : (wz - meanZ)) - offY;
        final pz = (zIsUp ? (wz - meanZ) : -(wy - meanY)) - offZ;

        final vx = r00 * px + r01 * py + r02 * pz;
        final vy = r10 * px + r11 * py + r12 * pz;
        final vz = r20 * px + r21 * py + r22 * pz;

        final depth = camDist - vz;
        if (!isOrtho && depth <= 0.05) continue;

        final invZ = isOrtho ? orthoScale : (focal / depth);
        final sx = cx + vx * invZ;
        final sy = cy - vy * invZ;
        if (sx < -10 || sx > size.width + 10 || sy < -10 || sy > size.height + 10) {
          continue;
        }

        int colorKey;
        if (colorMode == PointColorMode.rgb && rgb.length >= i * 3 + 3) {
          final r = rgb[i * 3] & rgbMask;
          final g = rgb[i * 3 + 1] & rgbMask;
          final b = rgb[i * 3 + 2] & rgbMask;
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
        final zBin = ((depth - zNear) * invZRange).floor().clamp(0, numBins - 1);
        final list = depthBins[zBin][colorKey] ??= <double>[];
        list.add(sx);
        list.add(sy);
      }

      final ptPaint = Paint()
        ..strokeWidth = pointSize
        ..strokeCap = StrokeCap.round;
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
        final o = projectWorld(p[0], p[1], p[2]);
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
        final o = projectWorld(kf[0], kf[1], kf[2]);
        if (o != null) {
          canvas.drawCircle(o, 3.2, kfPaint);
        }
      }
    }

    // Draw 3D Camera Frustums (shooting positions + exact optical axis orientation!) & ZIP Survey Points
    if (showCameras) {
      void drawFrustum(List<double> m12, double scale, Color strokeColor, double strokeW, {bool isCurrent = false}) {
        if (m12.length < 12) return;
        final tx = m12[3], ty = m12[7], tz = m12[11];
        // OpenCV c2w axes in raw world space: +X right, +Y down, +Z forward
        final rx = m12[0], ry = m12[4], rz = m12[8];
        final dx = m12[1], dy = m12[5], dz = m12[9];
        final fx = m12[2], fy = m12[6], fz = m12[10];

        final d = scale;
        final hw = scale * 0.72; // 16:9 horizontal half-width
        final hh = scale * 0.42; // 16:9 vertical half-height

        final apex = projectWorld(tx, ty, tz);
        final tl = projectWorld(tx + d * fx - hw * rx - hh * dx, ty + d * fy - hw * ry - hh * dy, tz + d * fz - hw * rz - hh * dz);
        final tr = projectWorld(tx + d * fx + hw * rx - hh * dx, ty + d * fy + hw * ry - hh * dy, tz + d * fz + hw * rz - hh * dz);
        final br = projectWorld(tx + d * fx + hw * rx + hh * dx, ty + d * fy + hw * ry + hh * dy, tz + d * fz + hw * rz + hh * dz);
        final bl = projectWorld(tx + d * fx - hw * rx + hh * dx, ty + d * fy - hw * ry + hh * dy, tz + d * fz - hw * rz + hh * dz);
        if (apex == null || tl == null || tr == null || br == null || bl == null) return;

        if (isCurrent) {
          final fillPath = Path()
            ..moveTo(tl.dx, tl.dy)
            ..lineTo(tr.dx, tr.dy)
            ..lineTo(br.dx, br.dy)
            ..lineTo(bl.dx, bl.dy)
            ..close();
          canvas.drawPath(fillPath, Paint()..color = strokeColor.withValues(alpha: 0.16));
        }

        final linePaint = Paint()
          ..color = strokeColor
          ..strokeWidth = strokeW
          ..strokeCap = StrokeCap.round;

        // 4 rays from camera center to image plane corners
        canvas.drawLine(apex, tl, linePaint);
        canvas.drawLine(apex, tr, linePaint);
        canvas.drawLine(apex, br, linePaint);
        canvas.drawLine(apex, bl, linePaint);
        // Image plane rectangle
        canvas.drawLine(tl, tr, linePaint);
        canvas.drawLine(tr, br, linePaint);
        canvas.drawLine(br, bl, linePaint);
        canvas.drawLine(bl, tl, linePaint);

        // Top-up orientation fin (-Y_cam) so upright/roll orientation is immediately obvious
        final upTip = projectWorld(
          tx + d * fx - (hh * 1.45) * dx,
          ty + d * fy - (hh * 1.45) * dy,
          tz + d * fz - (hh * 1.45) * dz,
        );
        if (upTip != null) {
          canvas.drawLine(tl, upTip, linePaint);
          canvas.drawLine(tr, upTip, linePaint);
        }

        if (isCurrent) {
          // Glowing optical-axis forward sightline ray showing exact shooting direction
          final rayEnd = projectWorld(tx + d * 3.2 * fx, ty + d * 3.2 * fy, tz + d * 3.2 * fz);
          if (rayEnd != null) {
            canvas.drawLine(
              apex,
              rayEnd,
              Paint()
                ..color = strokeColor.withValues(alpha: 0.72)
                ..strokeWidth = 1.6
                ..strokeCap = StrokeCap.round,
            );
          }
          canvas.drawCircle(apex, 5.2, Paint()..color = strokeColor);
          canvas.drawCircle(apex, 2.4, Paint()..color = Colors.white);
        }
      }

      // Draw keyframe shooting frustums (evenly thinned to <= 48 so long scans stay clean)
      final kfMats = cloud.keyframeMats;
      if (kfMats.isNotEmpty) {
        final step = math.max(1, kfMats.length ~/ 48);
        final kfScale = radius * 0.055;
        for (int i = 0; i < kfMats.length; i += step) {
          final isFirst = i == 0;
          drawFrustum(
            kfMats[i],
            isFirst ? kfScale * 1.35 : kfScale,
            isFirst ? const Color(0xFF4ADE80) : const Color(0xFFFFB598).withValues(alpha: 0.72),
            isFirst ? 1.8 : 1.15,
          );
        }
        // Highlight starting shooting position badge at KF 0
        final p0 = projectWorld(kfMats.first[3], kfMats.first[7], kfMats.first[11]);
        if (p0 != null) {
          canvas.drawCircle(p0, 5.5, Paint()..color = const Color(0xFF4ADE80));
          canvas.drawCircle(
            p0,
            8.5,
            Paint()
              ..color = const Color(0xFF4ADE80).withValues(alpha: 0.55)
              ..style = PaintingStyle.stroke
              ..strokeWidth = 1.5,
          );
          final tp = TextPainter(
            text: const TextSpan(
              text: '起点',
              style: TextStyle(color: Color(0xFF86EFAC), fontSize: 10, fontWeight: FontWeight.w700),
            ),
            textDirection: TextDirection.ltr,
          )..layout();
          tp.paint(canvas, p0 + const Offset(10, -6));
        }
      }

      // Draw GeoRelief ZIP survey/control photo markers when ENU georef-aligned
      if (cloud.surveyPoints.isNotEmpty) {
        final sStep = math.max(1, cloud.surveyPoints.length ~/ 60);
        final fillP = Paint()..color = const Color(0xFFFBBF24).withValues(alpha: 0.85);
        final rimP = Paint()
          ..color = Colors.black.withValues(alpha: 0.7)
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.1;
        for (int i = 0; i < cloud.surveyPoints.length; i += sStep) {
          final sp = cloud.surveyPoints[i];
          final o = projectWorld(sp[0], sp[1], sp[2]);
          if (o != null) {
            final diamond = Path()
              ..moveTo(o.dx, o.dy - 4.5)
              ..lineTo(o.dx + 4.5, o.dy)
              ..lineTo(o.dx, o.dy + 4.5)
              ..lineTo(o.dx - 4.5, o.dy)
              ..close();
            canvas.drawPath(diamond, fillP);
            canvas.drawPath(diamond, rimP);
          }
        }
      }

      // Draw current live shooting camera frustum prominently on top
      if (cloud.currentPoseMat != null && cloud.currentPoseMat!.length >= 12) {
        drawFrustum(
          cloud.currentPoseMat!,
          radius * 0.105,
          const Color(0xFF22D3EE),
          2.1,
          isCurrent: true,
        );
      }
    }

    // Subtle 3D orbit pivot crosshair while actively orbiting/panning/rolling
    if (showPivotCrosshair) {
      final pivPaint = Paint()
        ..color = Colors.white.withValues(alpha: 0.42)
        ..strokeWidth = 1.2;
      canvas.drawLine(Offset(cx - 8, cy), Offset(cx + 8, cy), pivPaint);
      canvas.drawLine(Offset(cx, cy - 8), Offset(cx, cy + 8), pivPaint);
      canvas.drawCircle(
        Offset(cx, cy),
        4.5,
        Paint()
          ..color = accentColor.withValues(alpha: 0.55)
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.1,
      );
    }
  }

  static int _terrainColor(double t, {double brightness = 1.0}) {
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
      old.rot != rot ||
      old.zoom != zoom ||
      old.isOrtho != isOrtho ||
      old.targetX != targetX ||
      old.targetY != targetY ||
      old.targetZ != targetZ ||
      old.pointSize != pointSize ||
      old.colorMode != colorMode ||
      old.showTrajectory != showTrajectory ||
      old.showCameras != showCameras ||
      old.showGrid != showGrid ||
      old.showPivotCrosshair != showPivotCrosshair ||
      old.drawPoints != drawPoints ||
      old.isStreaming != isStreaming;
}
