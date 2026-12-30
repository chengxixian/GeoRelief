// SPDX-License-Identifier: GPL-3.0-or-later
import 'dart:io';
import 'package:flutter_test/flutter_test.dart';
import 'package:georelief_desktop/models/slam_models.dart';
import 'package:georelief_desktop/services/engine_manager.dart';
import 'package:georelief_desktop/services/slam_api_client.dart';

void main() {
  test('identify HIP and preserve older NVIDIA responses', () {
    final amd = SystemInfo.fromJson({
      'gpu_backend': 'rocm', 'rocm_available': true,
      'gpu_arch': 'gfx1103', 'hip_version': '7.17',
    });
    expect(amd.rocmAvailable, isTrue);
    expect(amd.cudaAvailable, isFalse);
    expect(amd.gpuArch, 'gfx1103');
    expect(amd.hipVersion, '7.17');
    expect(SystemInfo.fromJson({'cuda_available': true}).gpuBackend, 'cuda');
    expect(SystemInfo.fromJson({}).gpuBackend, 'cpu');
  });

  test('new scan settings and accepted refinement report', () {
    final cfg = SlamJobConfig(device: 'rocm', cacheFrames: 24);
    final request = cfg.toRequestJson('scan.mp4', null);
    expect(request['refine_poses'], isTrue);
    expect(request['device'], 'rocm');
    expect(request['cache_frames'], 24);
    expect(SlamJobConfig.cacheOptions, contains(24));
    cfg.refinePoses = false;
    expect(cfg.toRequestJson('scan.mp4', null)['refine_poses'], isFalse);
    expect(SlamSummary.fromJson({'refinement': {'accepted': false}}).refinementReport, isEmpty);
    expect(SlamSummary.fromJson({'refinement': {
      'accepted': true, 'before': 6.2, 'after': 2.1,
    }}).refinementReport, contains('6.20 → 2.10 px'));
  });

  test('side-by-side paths and existing runtime detection', () {
    final temp = Directory.systemTemp.createTempSync('geo-test-');
    addTearDown(() => temp.deleteSync(recursive: true));
    final manager = EngineManager(SlamApiClient());
    addTearDown(manager.dispose);
    final base = '${temp.path}/venv';
    manager.customVenvDir = base;
    expect(manager.targetFor('rocm'), '$base-rocm');
    manager.customVenvDir = '$base-rocm';
    expect(manager.targetFor('cuda'), base);
    expect(manager.targetFor('rocm'), '$base-rocm');
    expect(manager.hasTorchRuntime('$base-rocm', 'rocm'), isFalse);
    final version = File('$base-rocm/Lib/site-packages/torch/version.py');
    version.createSync(recursive: true);
    version.writeAsStringSync("__version__ = '2.14.0+rocm10.2.0'");
    expect(manager.hasTorchRuntime('$base-rocm', 'rocm'), isTrue);
    expect(manager.hasTorchRuntime('$base-rocm', 'cuda'), isFalse);
  });
}
