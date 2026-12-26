// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef RUNNER_D3D11_POINT_CLOUD_RENDERER_H_
#define RUNNER_D3D11_POINT_CLOUD_RENDERER_H_

#include <flutter/flutter_engine.h>

// Registers the built-in "georelief/d3d11_point_cloud" MethodChannel and
// Flutter TextureRegistrar bridge for hardware-accelerated iGPU/dGPU
// Direct3D 11 3D point cloud rendering (plus Windows GPU preference control).
void RegisterGeoReliefPointCloudPlugin(flutter::FlutterEngine* engine);

#endif  // RUNNER_D3D11_POINT_CLOUD_RENDERER_H_
