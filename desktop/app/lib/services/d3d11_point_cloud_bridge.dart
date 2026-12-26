// SPDX-License-Identifier: GPL-3.0-or-later
import 'dart:typed_data';
import 'package:flutter/services.dart';

/// Detected Windows DXGI hardware GPU adapter info.
class GpuAdapterInfo {
  final String name;
  final int vendorId;
  final int dedicatedMb;
  final int sharedMb;
  final bool isIgpu;

  const GpuAdapterInfo({
    required this.name,
    required this.vendorId,
    required this.dedicatedMb,
    required this.sharedMb,
    required this.isIgpu,
  });

  factory GpuAdapterInfo.fromMap(Map<dynamic, dynamic> m) => GpuAdapterInfo(
        name: (m['name'] ?? '').toString(),
        vendorId: (m['vendorId'] as num?)?.toInt() ?? 0,
        dedicatedMb: (m['dedicatedMb'] as num?)?.toInt() ?? 0,
        sharedMb: (m['sharedMb'] as num?)?.toInt() ?? 0,
        isIgpu: m['isIgpu'] == true,
      );
}

class GpuAdapterReport {
  final List<GpuAdapterInfo> adapters;
  final bool hasIgpu;
  final String windowsGpuPreference; // 'igpu' | 'auto' | 'dgpu'

  const GpuAdapterReport({
    this.adapters = const [],
    this.hasIgpu = false,
    this.windowsGpuPreference = 'auto',
  });
}

class D3D11RendererHandle {
  final int textureId;
  final String adapterName;
  final String adapterKind; // 'igpu' | 'dgpu' | 'dgpu_fallback'
  final int dedicatedMb;

  const D3D11RendererHandle({
    required this.textureId,
    required this.adapterName,
    required this.adapterKind,
    required this.dedicatedMb,
  });

  String get shortBadge {
    final shortName = adapterName
        .replaceAll('NVIDIA GeForce ', '')
        .replaceAll('AMD ', '')
        .replaceAll(' Graphics', '')
        .replaceAll(' Laptop GPU', '')
        .trim();
    return switch (adapterKind) {
      'igpu' => 'D3D11 核显 ($shortName)',
      'dgpu_fallback' => 'D3D11 显卡 ($shortName)',
      _ => 'D3D11 独显 ($shortName)',
    };
  }
}

/// Platform channel bridge to the native C++ Direct3D 11 hardware point cloud renderer
/// (preferring integrated GPU such as AMD Radeon 780M / Intel Iris Xe, with automatic
/// fallback to discrete GPU on desktops without iGPU, or Canvas software fallback).
class D3D11PointCloudBridge {
  static const MethodChannel _ch = MethodChannel('georelief/d3d11_point_cloud');

  static Future<GpuAdapterReport> listAdapters() async {
    try {
      final res = await _ch.invokeMethod<dynamic>('listAdapters');
      if (res is Map) {
        final rawList = res['adapters'] as List? ?? const [];
        return GpuAdapterReport(
          adapters: rawList.whereType<Map>().map(GpuAdapterInfo.fromMap).toList(),
          hasIgpu: res['hasIgpu'] == true,
          windowsGpuPreference: (res['windowsGpuPreference'] ?? 'auto').toString(),
        );
      }
    } catch (_) {}
    return const GpuAdapterReport();
  }

  /// Writes/clears Windows HKCU\Software\Microsoft\DirectX\UserGpuPreferences (Plan 1 retained!).
  /// mode: 'igpu' (GpuPreference=1), 'dgpu' (GpuPreference=2), or 'auto' (clear).
  static Future<String> setWindowsGpuPreference(String mode) async {
    try {
      final res = await _ch.invokeMethod<dynamic>('setWindowsGpuPreference', {'mode': mode});
      if (res is Map) {
        return (res['mode'] ?? mode).toString();
      }
    } catch (_) {}
    return mode;
  }

  /// Creates a native D3D11 hardware renderer bound to `preferMode` ('igpu' | 'dgpu').
  /// Returns null cleanly if hardware D3D11 is unavailable so caller falls back to Canvas.
  static Future<D3D11RendererHandle?> createRenderer({String preferMode = 'igpu'}) async {
    try {
      final res = await _ch.invokeMethod<dynamic>('createRenderer', {'preferMode': preferMode});
      if (res is Map && res['available'] == true) {
        final tid = (res['textureId'] as num?)?.toInt() ?? -1;
        if (tid >= 0) {
          return D3D11RendererHandle(
            textureId: tid,
            adapterName: (res['adapterName'] ?? 'Direct3D 11 GPU').toString(),
            adapterKind: (res['adapterKind'] ?? 'dgpu_fallback').toString(),
            dedicatedMb: (res['dedicatedMb'] as num?)?.toInt() ?? 0,
          );
        }
      }
    } catch (_) {}
    return null;
  }

  static Future<void> disposeRenderer(int textureId) async {
    try {
      await _ch.invokeMethod<dynamic>('disposeRenderer', {'textureId': textureId});
    } catch (_) {}
  }

  static Future<bool> setPointCloud(int textureId, Float32List xyz, Uint8List rgb, int count) async {
    try {
      final xyzBytes = count > 0
          ? Uint8List.view(xyz.buffer, xyz.offsetInBytes, count * 3 * 4)
          : Uint8List(0);
      final rgbBytes = count > 0
          ? Uint8List.view(rgb.buffer, rgb.offsetInBytes, count * 3)
          : Uint8List(0);
      final ok = await _ch.invokeMethod<bool>('setPointCloud', {
        'textureId': textureId,
        'xyz': xyzBytes,
        'rgb': rgbBytes,
        'count': count,
      });
      return ok == true;
    } catch (_) {
      return false;
    }
  }

  static Future<bool> renderFrame({
    required int textureId,
    required int width,
    required int height,
    required Float64List rotMat3,
    required double meanX,
    required double meanY,
    required double meanZ,
    required double radius,
    required double minElev,
    required double maxElev,
    required double targetX,
    required double targetY,
    required double targetZ,
    required double zoom,
    required double pointSize,
    required bool isOrtho,
    required bool zIsUp,
    required int colorMode,
  }) async {
    try {
      final ok = await _ch.invokeMethod<bool>('renderFrame', {
        'textureId': textureId,
        'width': width,
        'height': height,
        'r00': rotMat3[0],
        'r01': rotMat3[1],
        'r02': rotMat3[2],
        'r10': rotMat3[3],
        'r11': rotMat3[4],
        'r12': rotMat3[5],
        'r20': rotMat3[6],
        'r21': rotMat3[7],
        'r22': rotMat3[8],
        'meanX': meanX,
        'meanY': meanY,
        'meanZ': meanZ,
        'radius': radius,
        'minElev': minElev.isFinite ? minElev : 0.0,
        'maxElev': maxElev.isFinite ? maxElev : 1.0,
        'targetX': targetX,
        'targetY': targetY,
        'targetZ': targetZ,
        'zoom': zoom,
        'pointSize': pointSize,
        'isOrtho': isOrtho ? 1 : 0,
        'zIsUp': zIsUp ? 1 : 0,
        'colorMode': colorMode,
      });
      return ok == true;
    } catch (_) {
      return false;
    }
  }
}
