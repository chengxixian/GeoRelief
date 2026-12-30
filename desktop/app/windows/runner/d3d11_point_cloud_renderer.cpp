// SPDX-License-Identifier: GPL-3.0-or-later
#include "d3d11_point_cloud_renderer.h"

#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <windows.h>
#include <wrl/client.h>

#include <flutter/encodable_value.h>
#include <flutter/method_channel.h>
#include <flutter/plugin_registrar_windows.h>
#include <flutter/standard_method_codec.h>
#include <flutter/texture_registrar.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace {

constexpr uint32_t kVendorAMD = 0x1002;
constexpr uint32_t kVendorIntel = 0x8086;
constexpr uint32_t kVendorNvidia = 0x10DE;
constexpr uint32_t kVendorQualcomm = 0x5143;

bool IsRealHardwareVendor(uint32_t vendor_id) {
  return vendor_id == kVendorAMD || vendor_id == kVendorIntel ||
         vendor_id == kVendorNvidia || vendor_id == kVendorQualcomm;
}

std::string WideToUtf8(const std::wstring& w) {
  if (w.empty()) return {};
  int len = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()),
                                nullptr, 0, nullptr, nullptr);
  if (len <= 0) return {};
  std::string out(static_cast<size_t>(len), '\0');
  WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()),
                      out.data(), len, nullptr, nullptr);
  return out;
}

bool SameLuid(const LUID& a, const LUID& b) {
  return a.LowPart == b.LowPart && a.HighPart == b.HighPart;
}

struct AdapterSummary {
  ComPtr<IDXGIAdapter1> adapter;
  std::string name;
  uint32_t vendor_id = 0;
  uint64_t dedicated_mb = 0;
  uint64_t shared_mb = 0;
  LUID luid{};
  bool is_igpu = false;
};

std::vector<AdapterSummary> EnumerateHardwareAdapters() {
  std::vector<AdapterSummary> result;
  ComPtr<IDXGIFactory6> factory6;
  ComPtr<IDXGIFactory1> factory1;
  bool has_factory6 = SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory6)));
  if (has_factory6) {
    factory1 = factory6;
  } else if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory1)))) {
    return result;
  }

  bool has_min_luid = false;
  bool has_high_luid = false;
  LUID min_luid{};
  LUID high_luid{};
  if (has_factory6) {
    ComPtr<IDXGIAdapter1> tmp;
    for (UINT i = 0; factory6->EnumAdapterByGpuPreference(
                         i, DXGI_GPU_PREFERENCE_MINIMUM_POWER,
                         IID_PPV_ARGS(&tmp)) != DXGI_ERROR_NOT_FOUND;
         ++i) {
      DXGI_ADAPTER_DESC1 desc{};
      if (SUCCEEDED(tmp->GetDesc1(&desc)) &&
          !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) &&
          IsRealHardwareVendor(desc.VendorId)) {
        min_luid = desc.AdapterLuid;
        has_min_luid = true;
        break;
      }
      tmp.Reset();
    }
    tmp.Reset();
    for (UINT i = 0; factory6->EnumAdapterByGpuPreference(
                         i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                         IID_PPV_ARGS(&tmp)) != DXGI_ERROR_NOT_FOUND;
         ++i) {
      DXGI_ADAPTER_DESC1 desc{};
      if (SUCCEEDED(tmp->GetDesc1(&desc)) &&
          !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) &&
          IsRealHardwareVendor(desc.VendorId)) {
        high_luid = desc.AdapterLuid;
        has_high_luid = true;
        break;
      }
      tmp.Reset();
    }
  }

  const bool is_hybrid_pair =
      has_min_luid && has_high_luid && !SameLuid(min_luid, high_luid);

  ComPtr<IDXGIAdapter1> adp;
  for (UINT idx = 0;
       factory1->EnumAdapters1(idx, &adp) != DXGI_ERROR_NOT_FOUND; ++idx) {
    DXGI_ADAPTER_DESC1 desc{};
    if (SUCCEEDED(adp->GetDesc1(&desc))) {
      if (!(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) &&
          IsRealHardwareVendor(desc.VendorId)) {
        AdapterSummary s;
        s.adapter = adp;
        s.name = WideToUtf8(desc.Description);
        s.vendor_id = desc.VendorId;
        s.dedicated_mb = desc.DedicatedVideoMemory / (1024ULL * 1024ULL);
        s.shared_mb = desc.SharedSystemMemory / (1024ULL * 1024ULL);
        s.luid = desc.AdapterLuid;
        if (is_hybrid_pair && SameLuid(desc.AdapterLuid, min_luid)) {
          s.is_igpu = true;
        } else if (desc.VendorId != kVendorNvidia && s.dedicated_mb <= 2048) {
          s.is_igpu = true;
        } else {
          s.is_igpu = false;
        }
        result.push_back(std::move(s));
      }
    }
    adp.Reset();
  }
  return result;
}

// 16-byte tightly packed GPU point record (600,000 points = only 9.6 MB VRAM/UMA)
struct alignas(16) GpuPoint {
  float x;
  float y;
  float z;
  uint32_t rgba;  // R | (G << 8) | (B << 16) | (0xFF << 24)
};

// Each MethodChannel page carries at most 7.5 MiB of XYZ + RGB.
constexpr size_t kMaxPagePoints = 1u << 19;
struct PointPage {
  ComPtr<ID3D11ShaderResourceView> srv;
  UINT count = 0;
};

// 36-byte hardware mesh vertex (Position + Smooth Normal + UV + Fallback Vertex Color)
struct GpuMeshVertex {
  float px, py, pz;
  float nx, ny, nz;
  float u, v;
  uint32_t rgba;
};

// 16-byte aligned HLSL constant buffer (144 bytes = 9 x float4, shared by Point Cloud & Baked Mesh shaders)
struct alignas(16) RenderConstants {
  float rotRow0[4];      // r00, r01, r02, point stride
  float rotRow1[4];      // r10, r11, r12, pad
  float rotRow2[4];      // r20, r21, r22, pad
  float meanRadius[4];   // meanX, meanY, meanZ, radius
  float pivotOff[4];     // offX, offY, offZ, camDist
  float projParams[4];   // focal, orthoScale, width, height
  float elevParams[4];   // minElev, invElevSpan, pointSize, isOrtho
  float modeFlags[4];    // zIsUp, colorMode (0=rgb,1=elev,2=contour,3=clay), hasTexture, timeSec
  float revealParams[4]; // revealProgress [0..1], maxSceneRadius, bandWidth, revealMode (0=cloud,1=morph,2=mesh)
};

static const char* kPointCloudHlsl = R"HLSL(
struct GpuPoint {
  float3 pos;
  uint rgba;
};

StructuredBuffer<GpuPoint> gPoints : register(t0);

cbuffer RenderCB : register(b0) {
  float4 rotRow0;
  float4 rotRow1;
  float4 rotRow2;
  float4 meanRadius;
  float4 pivotOff;
  float4 projParams;
  float4 elevParams;
  float4 modeFlags;
  float4 revealParams;
};

struct VSOut {
  float4 pos : SV_POSITION;
  float4 color : COLOR0;
  float2 quadUv : TEXCOORD0;
};

float3 TerrainColor(float t, float brightness) {
  float3 col;
  if (t < 0.33) {
    float u = t / 0.33;
    col = float3(0.08 + u * 0.14, 0.36 + u * 0.38, 0.68 - u * 0.18);
  } else if (t < 0.66) {
    float u = (t - 0.33) / 0.33;
    col = float3(0.22 + u * 0.68, 0.74 - u * 0.04, 0.50 - u * 0.32);
  } else {
    float u = (t - 0.66) / 0.34;
    col = float3(0.90 + u * 0.08, 0.70 - u * 0.35, 0.18 + u * 0.14);
  }
  return saturate(col * brightness);
}

VSOut VSMain(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
  VSOut o;
  static const float2 kCorners[6] = {
    float2(-1.0, -1.0), float2(-1.0,  1.0), float2( 1.0,  1.0),
    float2(-1.0, -1.0), float2( 1.0,  1.0), float2( 1.0, -1.0)
  };
  float2 corner = kCorners[vid];
  o.quadUv = corner;

  GpuPoint pt = gPoints[iid * (uint)rotRow0.w];
  float meanX = meanRadius.x;
  float meanY = meanRadius.y;
  float meanZ = meanRadius.z;
  float radius = meanRadius.w;
  bool zIsUp = modeFlags.x > 0.5;
  bool isOrtho = elevParams.w > 0.5;

  // Scene-centered Blender Z-Up coordinates (for true 3D center-outward spherical distance!)
  float3 rel = float3(
    pt.pos.x - meanX,
    zIsUp ? (pt.pos.y - meanY) : (pt.pos.z - meanZ),
    zIsUp ? (pt.pos.z - meanZ) : -(pt.pos.y - meanY)
  );

  // Center-outward radial morph wave culling & leading-edge energy spark
  int revMode = (int)(revealParams.w + 0.5);
  float spark = 0.0;
  if (revMode == 1) {
    float dist3D = length(rel);
    float waveR = revealParams.x * revealParams.y * 1.18;
    float bandW = max(revealParams.z, radius * 0.06);
    if (dist3D < waveR - bandW * 0.18) {
      o.pos = float4(2.0, 2.0, 2.0, 1.0);
      o.color = float4(0, 0, 0, 0);
      return o;
    }
    float ahead = dist3D - waveR;
    if (ahead < bandW * 1.35) {
      spark = exp(-pow(max(ahead, 0.0) / (bandW * 0.44), 2.0));
    }
  }

  float px = rel.x - pivotOff.x;
  float py = rel.y - pivotOff.y;
  float pz = rel.z - pivotOff.z;

  float vx = rotRow0.x * px + rotRow0.y * py + rotRow0.z * pz;
  float vy = rotRow1.x * px + rotRow1.y * py + rotRow1.z * pz;
  float vz = rotRow2.x * px + rotRow2.y * py + rotRow2.z * pz;

  float camDist = pivotOff.w;
  float depth = camDist - vz;
  if (!isOrtho && depth <= 0.05) {
    o.pos = float4(2.0, 2.0, 2.0, 1.0);
    o.color = float4(0, 0, 0, 0);
    return o;
  }

  float focal = projParams.x;
  float orthoScale = projParams.y;
  float vpW = max(projParams.z, 1.0);
  float vpH = max(projParams.w, 1.0);
  float invZ = isOrtho ? orthoScale : (focal / depth);

  float ndcX = (2.0 * vx * invZ) / vpW;
  float ndcY = (2.0 * vy * invZ) / vpH;

  float ndcZ;
  if (isOrtho) {
    float zMin = camDist - radius * 8.0;
    float zSpan = max(radius * 16.0, 0.5);
    ndcZ = saturate((depth - zMin) / zSpan);
  } else {
    float zNear = 0.05;
    float zFar = max(camDist + radius * 12.0, 120.0);
    ndcZ = saturate((zFar * (depth - zNear)) / (depth * (zFar - zNear)));
  }
  ndcZ = clamp(ndcZ, 0.0001, 0.9999);

  float ptSize = max(elevParams.z, 1.0) * (1.0 + 0.95 * spark);
  float halfNdcX = ptSize / vpW;
  float halfNdcY = ptSize / vpH;
  o.pos = float4(ndcX + corner.x * halfNdcX, ndcY + corner.y * halfNdcY, ndcZ, 1.0);

  int cMode = (int)(modeFlags.y + 0.5);
  float3 baseRgb;
  if (cMode == 0 || cMode == 3) {
    float r = float(pt.rgba & 0xFFu) / 255.0;
    float g = float((pt.rgba >> 8) & 0xFFu) / 255.0;
    float b = float((pt.rgba >> 16) & 0xFFu) / 255.0;
    baseRgb = float3(r, g, b);
  } else {
    float elev = zIsUp ? pt.pos.z : -pt.pos.y;
    float t = saturate((elev - elevParams.x) * elevParams.y);
    float bright = 1.0;
    if (cMode == 2) {
      int band = (int)floor(t * 16.0);
      bright = ((band & 1) == 0) ? 0.95 : 0.65;
    }
    baseRgb = TerrainColor(t, bright);
  }

  if (spark > 0.001) {
    float3 energyCol = float3(0.32, 0.98, 0.90);
    float3 hotWhite = float3(0.95, 1.0, 1.0);
    baseRgb = lerp(baseRgb, energyCol, saturate(spark * 0.85));
    baseRgb = saturate(baseRgb + hotWhite * (spark * spark * 0.55));
  }
  o.color = float4(baseRgb, 1.0);
  return o;
}

float4 PSMain(VSOut inp) : SV_TARGET {
  float r2 = dot(inp.quadUv, inp.quadUv);
  if (r2 > 1.0) discard;
  return float4(inp.color.rgb, 1.0);
}
)HLSL";

static const char* kBakedMeshHlsl = R"HLSL(
cbuffer RenderCB : register(b0) {
  float4 rotRow0;
  float4 rotRow1;
  float4 rotRow2;
  float4 meanRadius;
  float4 pivotOff;
  float4 projParams;
  float4 elevParams;
  float4 modeFlags;
  float4 revealParams;
};

Texture2D<float4> gMeshTex : register(t0);
SamplerState gMeshSamp : register(s0);

struct MeshVSIn {
  float3 pos : POSITION;
  float3 norm : NORMAL;
  float2 uv : TEXCOORD0;
  float4 color : COLOR0;
};

struct MeshVSOut {
  float4 pos : SV_POSITION;
  float3 relPos : TEXCOORD0;
  float3 viewNorm : TEXCOORD1;
  float2 uv : TEXCOORD2;
  float4 color : COLOR0;
  float rawElev : TEXCOORD3;
};

float3 TerrainColor(float t, float brightness) {
  float3 col;
  if (t < 0.33) {
    float u = t / 0.33;
    col = float3(0.08 + u * 0.14, 0.36 + u * 0.38, 0.68 - u * 0.18);
  } else if (t < 0.66) {
    float u = (t - 0.33) / 0.33;
    col = float3(0.22 + u * 0.68, 0.74 - u * 0.04, 0.50 - u * 0.32);
  } else {
    float u = (t - 0.66) / 0.34;
    col = float3(0.90 + u * 0.08, 0.70 - u * 0.35, 0.18 + u * 0.14);
  }
  return saturate(col * brightness);
}

MeshVSOut MeshVSMain(MeshVSIn inp) {
  MeshVSOut o;
  float meanX = meanRadius.x;
  float meanY = meanRadius.y;
  float meanZ = meanRadius.z;
  float radius = meanRadius.w;
  bool zIsUp = modeFlags.x > 0.5;
  bool isOrtho = elevParams.w > 0.5;

  float3 rel = float3(
    inp.pos.x - meanX,
    zIsUp ? (inp.pos.y - meanY) : (inp.pos.z - meanZ),
    zIsUp ? (inp.pos.z - meanZ) : -(inp.pos.y - meanY)
  );

  float3 nLocal = float3(
    inp.norm.x,
    zIsUp ? inp.norm.y : inp.norm.z,
    zIsUp ? inp.norm.z : -inp.norm.y
  );
  float nLen = length(nLocal);
  nLocal = (nLen > 1e-5) ? (nLocal / nLen) : float3(0.0, 0.0, 1.0);

  // Subtle physical crystallization ripple right along the expanding radial shell
  int revMode = (int)(revealParams.w + 0.5);
  float3 relDisplaced = rel;
  if (revMode == 1) {
    float dist3D = length(rel);
    float waveR = revealParams.x * revealParams.y * 1.18;
    float bandW = max(revealParams.z, radius * 0.06);
    float edge = waveR - dist3D;
    if (edge >= -bandW * 0.15 && edge <= bandW * 0.9) {
      float bump = exp(-pow(edge / (bandW * 0.30), 2.0));
      relDisplaced += nLocal * (radius * 0.008 * bump);
    }
  }

  o.relPos = rel;
  o.uv = inp.uv;
  o.color = inp.color;
  o.rawElev = zIsUp ? inp.pos.z : -inp.pos.y;

  float px = relDisplaced.x - pivotOff.x;
  float py = relDisplaced.y - pivotOff.y;
  float pz = relDisplaced.z - pivotOff.z;

  float vx = rotRow0.x * px + rotRow0.y * py + rotRow0.z * pz;
  float vy = rotRow1.x * px + rotRow1.y * py + rotRow1.z * pz;
  float vz = rotRow2.x * px + rotRow2.y * py + rotRow2.z * pz;

  o.viewNorm = float3(
    rotRow0.x * nLocal.x + rotRow0.y * nLocal.y + rotRow0.z * nLocal.z,
    rotRow1.x * nLocal.x + rotRow1.y * nLocal.y + rotRow1.z * nLocal.z,
    rotRow2.x * nLocal.x + rotRow2.y * nLocal.y + rotRow2.z * nLocal.z
  );

  float camDist = pivotOff.w;
  float depth = camDist - vz;
  float focal = projParams.x;
  float orthoScale = projParams.y;
  float vpW = max(projParams.z, 1.0);
  float vpH = max(projParams.w, 1.0);

  if (isOrtho) {
    float ndcX = (2.0 * vx * orthoScale) / vpW;
    float ndcY = (2.0 * vy * orthoScale) / vpH;
    float zMin = camDist - radius * 8.0;
    float zSpan = max(radius * 16.0, 0.5);
    float ndcZ = clamp((depth - zMin) / zSpan, 0.0001, 0.9999);
    o.pos = float4(ndcX, ndcY, ndcZ, 1.0);
  } else {
    // True perspective-correct linear clip-space coordinates (matches point cloud Z-buffer bit-for-bit!)
    float zNear = 0.05;
    float zFar = max(camDist + radius * 12.0, 120.0);
    float xClip = (2.0 * vx * focal) / vpW;
    float yClip = (2.0 * vy * focal) / vpH;
    float zClip = (zFar * (depth - zNear)) / (zFar - zNear);
    o.pos = float4(xClip, yClip, zClip, depth);
  }
  return o;
}

float4 MeshPSMain(MeshVSOut inp) : SV_TARGET {
  int revMode = (int)(revealParams.w + 0.5);
  float dist3D = length(inp.relPos);
  float waveR = revealParams.x * revealParams.y * 1.18;
  float bandW = max(revealParams.z, meanRadius.w * 0.06);

  if (revMode == 1 && dist3D > waveR) {
    discard;
  }

  float3 N = normalize(inp.viewNorm);
  if (N.z < 0.0) N = -N;

  int cMode = (int)(modeFlags.y + 0.5);
  float3 albedo;
  if (cMode == 3) {
    albedo = float3(0.80, 0.82, 0.85);
  } else if (cMode == 1 || cMode == 2) {
    float t = saturate((inp.rawElev - elevParams.x) * elevParams.y);
    float bright = 1.0;
    if (cMode == 2) {
      int band = (int)floor(t * 16.0);
      bright = ((band & 1) == 0) ? 0.95 : 0.65;
    }
    albedo = TerrainColor(t, bright);
  } else if (modeFlags.z > 0.5) {
    // OpenGL/glTF UV (v=1 top) -> D3D11 Texture2D (v=0 top)
    albedo = gMeshTex.Sample(gMeshSamp, float2(inp.uv.x, 1.0 - inp.uv.y)).rgb;
  } else {
    albedo = inp.color.rgb;
  }

  // Soft studio 3-point PBR-like lighting in view space (+Z points toward viewer)
  float3 Lkey  = normalize(float3(0.36, 0.54, 0.76));
  float3 Lfill = normalize(float3(-0.62, 0.20, 0.76));
  float3 Lrim  = normalize(float3(0.0, 0.75, -0.66));

  float diffKey  = max(0.0, dot(N, Lkey));
  float diffFill = max(0.0, dot(N, Lfill));
  float fresnel  = pow(saturate(1.0 - abs(N.z)), 2.2);
  float rim      = fresnel * max(0.0, dot(N, Lrim) * 0.5 + 0.5);

  float shade;
  if (cMode == 3) {
    shade = 0.22 + 0.66 * diffKey + 0.24 * diffFill + 0.18 * rim;
  } else {
    shade = 0.64 + 0.34 * diffKey + 0.12 * diffFill + 0.08 * rim;
  }
  float3 finalRgb = saturate(albedo * shade);

  // Volumetric center-outward cyan-emerald holographic solidification wavefront!
  if (revMode == 1) {
    float edge = waveR - dist3D;
    if (edge < bandW * 1.75) {
      float core = exp(-pow(edge / (bandW * 0.15), 2.0));
      float halo = exp(-pow(edge / (bandW * 0.56), 2.0));
      float normR = dist3D / max(meanRadius.w, 0.15);
      float pulse = 0.65 + 0.35 * sin(normR * 44.0 - modeFlags.w * 15.0);
      float3 tealAura = float3(0.08, 0.90, 0.78) * (halo * 0.88 * pulse);
      float3 hotEdge  = float3(0.88, 1.00, 0.98) * (core * 1.25);
      finalRgb = saturate(finalRgb + tealAura + hotEdge);
    }
  }

  return float4(finalRgb, 1.0);
}
)HLSL";

struct FrameHolder {
  std::shared_ptr<std::vector<uint8_t>> pixels;
  FlutterDesktopPixelBuffer descriptor{};
};

void ReleaseFrameHolder(void* ctx) {
  delete static_cast<FrameHolder*>(ctx);
}

class D3D11PointCloudInstance {
 public:
  D3D11PointCloudInstance(flutter::TextureRegistrar* registrar,
                          const std::string& prefer_mode)
      : registrar_(registrar) {
    InitDevice(prefer_mode);
    if (!ready_) return;
    if (!InitPipeline()) {
      ready_ = false;
      return;
    }
    texture_variant_ = std::make_unique<flutter::TextureVariant>(
        flutter::PixelBufferTexture(
            [this](size_t /*w*/, size_t /*h*/) -> const FlutterDesktopPixelBuffer* {
              std::lock_guard<std::mutex> lock(frame_mutex_);
              if (!front_pixels_ || front_w_ == 0 || front_h_ == 0) {
                return nullptr;
              }
              auto* holder = new FrameHolder();
              holder->pixels = front_pixels_;
              holder->descriptor.buffer = holder->pixels->data();
              holder->descriptor.width = front_w_;
              holder->descriptor.height = front_h_;
              holder->descriptor.release_callback = ReleaseFrameHolder;
              holder->descriptor.release_context = holder;
              return &holder->descriptor;
            }));
    texture_id_ = registrar_->RegisterTexture(texture_variant_.get());
    if (texture_id_ < 0) {
      ready_ = false;
    }
  }

  ~D3D11PointCloudInstance() {
    if (registrar_ && texture_id_ >= 0) {
      registrar_->UnregisterTexture(texture_id_, nullptr);
      texture_id_ = -1;
    }
  }

  bool ready() const { return ready_; }
  int64_t texture_id() const { return texture_id_; }
  const std::string& adapter_name() const { return adapter_name_; }
  const std::string& adapter_kind() const { return adapter_kind_; }
  uint64_t dedicated_mb() const { return dedicated_mb_; }

  bool UploadPointCloud(const uint8_t* xyz, const uint8_t* rgb, size_t count,
                        size_t offset, size_t total) {
    if (!ready_ || count > kMaxPagePoints || offset > total || count > total - offset) {
      return false;
    }
    if (offset == 0) {
      // The previous rendered image stays on screen until all pages arrive.
      point_pages_.clear();
      point_count_ = 0;
      expected_points_ = total;
    }
    if (count == 0) return total == 0;
    if (point_count_ != offset || expected_points_ != total || !xyz || !rgb) {
      return false;
    }

    std::vector<GpuPoint> packed(count);
    for (size_t i = 0; i < count; ++i) {
      std::memcpy(&packed[i].x, xyz + i * 3 * sizeof(float), 3 * sizeof(float));
      uint32_t r = rgb[i * 3];
      uint32_t g = rgb[i * 3 + 1];
      uint32_t b = rgb[i * 3 + 2];
      packed[i].rgba = r | (g << 8) | (b << 16) | (0xFFu << 24);
    }
    D3D11_BUFFER_DESC bd{};
    bd.ByteWidth = static_cast<UINT>(count * sizeof(GpuPoint));
    bd.Usage = D3D11_USAGE_IMMUTABLE;
    bd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
    bd.StructureByteStride = sizeof(GpuPoint);
    D3D11_SUBRESOURCE_DATA initial{};
    initial.pSysMem = packed.data();
    ComPtr<ID3D11Buffer> buffer;
    if (FAILED(device_->CreateBuffer(&bd, &initial, &buffer))) return false;

    PointPage page;
    page.count = static_cast<UINT>(count);
    D3D11_SHADER_RESOURCE_VIEW_DESC desc{};
    desc.Format = DXGI_FORMAT_UNKNOWN;
    desc.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
    desc.Buffer.NumElements = page.count;
    if (FAILED(device_->CreateShaderResourceView(buffer.Get(), &desc, &page.srv))) return false;
    point_pages_.push_back(std::move(page));
    point_count_ += count;
    return true;
  }

  bool UploadBakedMesh(const float* vertices,
                       const float* normals,
                       const float* uvs,
                       const uint8_t* vcolors,
                       size_t vert_count,
                       const uint32_t* indices,
                       size_t tri_count,
                       const uint8_t* tex_rgba,
                       uint32_t tex_w,
                       uint32_t tex_h) {
    if (!ready_) return false;
    mesh_vb_.Reset();
    mesh_ib_.Reset();
    mesh_tex_.Reset();
    mesh_tex_srv_.Reset();
    mesh_index_count_ = 0;
    mesh_has_texture_ = false;

    if (vert_count == 0 || tri_count == 0 || !vertices || !indices) {
      return true;
    }

    std::vector<GpuMeshVertex> packed(vert_count);
    for (size_t i = 0; i < vert_count; ++i) {
      packed[i].px = vertices[i * 3];
      packed[i].py = vertices[i * 3 + 1];
      packed[i].pz = vertices[i * 3 + 2];
      if (normals) {
        packed[i].nx = normals[i * 3];
        packed[i].ny = normals[i * 3 + 1];
        packed[i].nz = normals[i * 3 + 2];
      } else {
        packed[i].nx = 0.0f;
        packed[i].ny = 0.0f;
        packed[i].nz = 1.0f;
      }
      if (uvs) {
        packed[i].u = uvs[i * 2];
        packed[i].v = uvs[i * 2 + 1];
      } else {
        packed[i].u = 0.0f;
        packed[i].v = 0.0f;
      }
      if (vcolors) {
        uint32_t r = vcolors[i * 3];
        uint32_t g = vcolors[i * 3 + 1];
        uint32_t b = vcolors[i * 3 + 2];
        packed[i].rgba = r | (g << 8) | (b << 16) | (0xFFu << 24);
      } else {
        packed[i].rgba = 0xFFFFFFFFu;
      }
    }

    D3D11_BUFFER_DESC vbd{};
    vbd.ByteWidth = static_cast<UINT>(vert_count * sizeof(GpuMeshVertex));
    vbd.Usage = D3D11_USAGE_IMMUTABLE;
    vbd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    D3D11_SUBRESOURCE_DATA vinit{};
    vinit.pSysMem = packed.data();
    if (FAILED(device_->CreateBuffer(&vbd, &vinit, &mesh_vb_))) {
      return false;
    }

    D3D11_BUFFER_DESC ibd{};
    ibd.ByteWidth = static_cast<UINT>(tri_count * 3 * sizeof(uint32_t));
    ibd.Usage = D3D11_USAGE_IMMUTABLE;
    ibd.BindFlags = D3D11_BIND_INDEX_BUFFER;
    D3D11_SUBRESOURCE_DATA iinit{};
    iinit.pSysMem = indices;
    if (FAILED(device_->CreateBuffer(&ibd, &iinit, &mesh_ib_))) {
      mesh_vb_.Reset();
      return false;
    }
    mesh_index_count_ = static_cast<UINT>(tri_count * 3);

    if (tex_rgba && tex_w > 0 && tex_h > 0) {
      D3D11_TEXTURE2D_DESC td{};
      td.Width = tex_w;
      td.Height = tex_h;
      td.MipLevels = 1;
      td.ArraySize = 1;
      td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
      td.SampleDesc.Count = 1;
      td.Usage = D3D11_USAGE_IMMUTABLE;
      td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
      D3D11_SUBRESOURCE_DATA tinit{};
      tinit.pSysMem = tex_rgba;
      tinit.SysMemPitch = tex_w * 4;
      if (SUCCEEDED(device_->CreateTexture2D(&td, &tinit, &mesh_tex_)) &&
          SUCCEEDED(device_->CreateShaderResourceView(mesh_tex_.Get(), nullptr, &mesh_tex_srv_))) {
        mesh_has_texture_ = true;
      }
    }
    return true;
  }

  bool RenderFrame(uint32_t width, uint32_t height, RenderConstants cb) {
    if (!ready_ || width == 0 || height == 0) return false;
    width = std::clamp<uint32_t>(width, 64, 3840);
    height = std::clamp<uint32_t>(height, 64, 2160);

    if (!EnsureRenderTargets(width, height)) return false;

    const float clear_rgba[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ctx_->ClearRenderTargetView(rtv_.Get(), clear_rgba);
    ctx_->ClearDepthStencilView(dsv_.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);

    const bool has_mesh = (mesh_index_count_ > 0 && mesh_vb_ && mesh_ib_);
    int rev_mode = static_cast<int>(cb.revealParams[3] + 0.5f);
    if (!has_mesh) {
      rev_mode = 0;
      cb.revealParams[3] = 0.0f;
    }
    cb.modeFlags[2] = mesh_has_texture_ ? 1.0f : 0.0f;

    const bool draw_mesh = has_mesh && (rev_mode == 1 || rev_mode == 2);
    const bool draw_cloud = point_count_ > 0 && point_count_ == expected_points_ &&
                            (rev_mode == 0 || rev_mode == 1);

    if (draw_mesh || draw_cloud) {
      D3D11_MAPPED_SUBRESOURCE mapped{};
      if (FAILED(ctx_->Map(cb_buf_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) return false;
      std::memcpy(mapped.pData, &cb, sizeof(RenderConstants));
      ctx_->Unmap(cb_buf_.Get(), 0);

      D3D11_VIEWPORT vp{};
      vp.TopLeftX = 0.0f;
      vp.TopLeftY = 0.0f;
      vp.Width = static_cast<float>(width);
      vp.Height = static_cast<float>(height);
      vp.MinDepth = 0.0f;
      vp.MaxDepth = 1.0f;
      ctx_->RSSetViewports(1, &vp);

      ID3D11RenderTargetView* rtvs[1] = {rtv_.Get()};
      ctx_->OMSetRenderTargets(1, rtvs, dsv_.Get());
      ctx_->OMSetDepthStencilState(ds_state_.Get(), 0);
      ctx_->OMSetBlendState(blend_state_.Get(), nullptr, 0xFFFFFFFFu);
      ctx_->RSSetState(rs_state_.Get());

      ID3D11Buffer* cbs[1] = {cb_buf_.Get()};

      // Pass 1: Baked Textured 3D Mesh (solid surfaces inside expanding radial sphere)
      if (draw_mesh) {
        UINT stride = sizeof(GpuMeshVertex);
        UINT offset = 0;
        ID3D11Buffer* vbs[1] = {mesh_vb_.Get()};
        ctx_->IASetInputLayout(mesh_input_layout_.Get());
        ctx_->IASetVertexBuffers(0, 1, vbs, &stride, &offset);
        ctx_->IASetIndexBuffer(mesh_ib_.Get(), DXGI_FORMAT_R32_UINT, 0);
        ctx_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

        ctx_->VSSetShader(mesh_vs_.Get(), nullptr, 0);
        ctx_->VSSetConstantBuffers(0, 1, cbs);
        ctx_->PSSetShader(mesh_ps_.Get(), nullptr, 0);
        ctx_->PSSetConstantBuffers(0, 1, cbs);

        ID3D11ShaderResourceView* ps_srvs[1] = {mesh_tex_srv_.Get()};
        ID3D11SamplerState* samps[1] = {mesh_sampler_.Get()};
        ctx_->PSSetShaderResources(0, 1, ps_srvs);
        ctx_->PSSetSamplers(0, 1, samps);

        ctx_->DrawIndexed(mesh_index_count_, 0, 0);

        // Unbind PS SRV cleanly before next pass
        ID3D11ShaderResourceView* null_srv[1] = {nullptr};
        ctx_->PSSetShaderResources(0, 1, null_srv);
      }

      // Pass 2: Dense Point Cloud (remaining un-crystallized cloud + sparkling wavefront particles)
      if (draw_cloud) {
        ctx_->IASetInputLayout(nullptr);
        ctx_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

        ctx_->VSSetShader(vs_.Get(), nullptr, 0);
        ctx_->VSSetConstantBuffers(0, 1, cbs);
        ctx_->PSSetShader(ps_.Get(), nullptr, 0);

        // Share the depth buffer across every page. Interaction changes only
        // instance spacing. A stationary frame uses all uploaded coordinates.
        const UINT step = static_cast<UINT>(cb.rotRow0[3]);
        for (const auto& page : point_pages_) {
          ID3D11ShaderResourceView* views[1] = {page.srv.Get()};
          ctx_->VSSetShaderResources(0, 1, views);
          ctx_->DrawInstanced(6, (page.count + step - 1) / step, 0, 0);
        }

        ID3D11ShaderResourceView* null_srv[1] = {nullptr};
        ctx_->VSSetShaderResources(0, 1, null_srv);
      }
    }

    // Read back finished RGBA8888 frame from iGPU/dGPU into double-buffered PixelBuffer
    ctx_->CopyResource(staging_tex_.Get(), color_tex_.Get());
    D3D11_MAPPED_SUBRESOURCE read_map{};
    if (FAILED(ctx_->Map(staging_tex_.Get(), 0, D3D11_MAP_READ, 0, &read_map))) {
      return false;
    }

    const size_t row_bytes = static_cast<size_t>(width) * 4;
    auto next_buf = std::make_shared<std::vector<uint8_t>>(row_bytes * height);
    const auto* src = static_cast<const uint8_t*>(read_map.pData);
    uint8_t* dst = next_buf->data();
    if (read_map.RowPitch == row_bytes) {
      std::memcpy(dst, src, row_bytes * height);
    } else {
      for (uint32_t y = 0; y < height; ++y) {
        std::memcpy(dst + y * row_bytes, src + y * read_map.RowPitch, row_bytes);
      }
    }
    ctx_->Unmap(staging_tex_.Get(), 0);

    {
      std::lock_guard<std::mutex> lock(frame_mutex_);
      front_pixels_ = std::move(next_buf);
      front_w_ = width;
      front_h_ = height;
    }
    registrar_->MarkTextureFrameAvailable(texture_id_);
    return true;
  }

 private:
  void InitDevice(const std::string& prefer_mode) {
    auto adapters = EnumerateHardwareAdapters();
    const AdapterSummary* chosen = nullptr;

    if (!adapters.empty()) {
      if (prefer_mode == "dgpu") {
        for (const auto& a : adapters) {
          if (!a.is_igpu && (!chosen || a.dedicated_mb > chosen->dedicated_mb)) {
            chosen = &a;
          }
        }
        if (!chosen) chosen = &adapters.front();
      } else {
        for (const auto& a : adapters) {
          if (a.is_igpu) {
            chosen = &a;
            break;
          }
        }
        if (!chosen) {
          chosen = &adapters.front();
        }
      }
    }

    const D3D_FEATURE_LEVEL levels[] = {
        D3D_FEATURE_LEVEL_11_1,
        D3D_FEATURE_LEVEL_11_0,
    };
    D3D_FEATURE_LEVEL created_level = D3D_FEATURE_LEVEL_11_0;
    UINT flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;

    HRESULT hr = E_FAIL;
    if (chosen) {
      hr = D3D11CreateDevice(
          chosen->adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, flags,
          levels, static_cast<UINT>(std::size(levels)), D3D11_SDK_VERSION,
          &device_, &created_level, &ctx_);
      if (SUCCEEDED(hr)) {
        adapter_name_ = chosen->name;
        dedicated_mb_ = chosen->dedicated_mb;
        if (chosen->is_igpu) {
          adapter_kind_ = "igpu";
        } else {
          adapter_kind_ = (prefer_mode == "dgpu") ? "dgpu" : "dgpu_fallback";
        }
        ready_ = true;
        return;
      }
    }

    hr = D3D11CreateDevice(
        nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, flags,
        levels, static_cast<UINT>(std::size(levels)), D3D11_SDK_VERSION,
        &device_, &created_level, &ctx_);
    if (SUCCEEDED(hr)) {
      adapter_name_ = "Direct3D 11 Hardware GPU";
      adapter_kind_ = "dgpu_fallback";
      ready_ = true;
    }
  }

  bool InitPipeline() {
    ComPtr<ID3DBlob> vs_blob, ps_blob, err_blob;
    UINT compile_flags = D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3;

    // 1. Point cloud shaders
    if (FAILED(D3DCompile(kPointCloudHlsl, std::strlen(kPointCloudHlsl),
                          "pointcloud.hlsl", nullptr, nullptr, "VSMain",
                          "vs_5_0", compile_flags, 0, &vs_blob, &err_blob))) {
      return false;
    }
    if (FAILED(D3DCompile(kPointCloudHlsl, std::strlen(kPointCloudHlsl),
                          "pointcloud.hlsl", nullptr, nullptr, "PSMain",
                          "ps_5_0", compile_flags, 0, &ps_blob, &err_blob))) {
      return false;
    }
    if (FAILED(device_->CreateVertexShader(vs_blob->GetBufferPointer(),
                                           vs_blob->GetBufferSize(), nullptr, &vs_))) {
      return false;
    }
    if (FAILED(device_->CreatePixelShader(ps_blob->GetBufferPointer(),
                                          ps_blob->GetBufferSize(), nullptr, &ps_))) {
      return false;
    }

    // 2. Baked textured mesh + radial reveal shaders
    ComPtr<ID3DBlob> mvs_blob, mps_blob;
    if (FAILED(D3DCompile(kBakedMeshHlsl, std::strlen(kBakedMeshHlsl),
                          "bakedmesh.hlsl", nullptr, nullptr, "MeshVSMain",
                          "vs_5_0", compile_flags, 0, &mvs_blob, &err_blob))) {
      return false;
    }
    if (FAILED(D3DCompile(kBakedMeshHlsl, std::strlen(kBakedMeshHlsl),
                          "bakedmesh.hlsl", nullptr, nullptr, "MeshPSMain",
                          "ps_5_0", compile_flags, 0, &mps_blob, &err_blob))) {
      return false;
    }
    if (FAILED(device_->CreateVertexShader(mvs_blob->GetBufferPointer(),
                                           mvs_blob->GetBufferSize(), nullptr, &mesh_vs_))) {
      return false;
    }
    if (FAILED(device_->CreatePixelShader(mps_blob->GetBufferPointer(),
                                          mps_blob->GetBufferSize(), nullptr, &mesh_ps_))) {
      return false;
    }

    const D3D11_INPUT_ELEMENT_DESC layout_desc[] = {
        {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0,  D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 12, D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,    0, 24, D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"COLOR",    0, DXGI_FORMAT_R8G8B8A8_UNORM,  0, 32, D3D11_INPUT_PER_VERTEX_DATA, 0},
    };
    if (FAILED(device_->CreateInputLayout(layout_desc, static_cast<UINT>(std::size(layout_desc)),
                                          mvs_blob->GetBufferPointer(), mvs_blob->GetBufferSize(),
                                          &mesh_input_layout_))) {
      return false;
    }

    D3D11_SAMPLER_DESC sampd{};
    sampd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sampd.AddressU = D3D11_TEXTURE_ADDRESS_CLAMP;
    sampd.AddressV = D3D11_TEXTURE_ADDRESS_CLAMP;
    sampd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    sampd.ComparisonFunc = D3D11_COMPARISON_NEVER;
    sampd.MaxLOD = D3D11_FLOAT32_MAX;
    if (FAILED(device_->CreateSamplerState(&sampd, &mesh_sampler_))) return false;

    D3D11_BUFFER_DESC cbd{};
    cbd.ByteWidth = sizeof(RenderConstants);
    cbd.Usage = D3D11_USAGE_DYNAMIC;
    cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(device_->CreateBuffer(&cbd, nullptr, &cb_buf_))) return false;

    D3D11_DEPTH_STENCIL_DESC dsd{};
    dsd.DepthEnable = TRUE;
    dsd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
    dsd.DepthFunc = D3D11_COMPARISON_LESS_EQUAL;
    if (FAILED(device_->CreateDepthStencilState(&dsd, &ds_state_))) return false;

    D3D11_RASTERIZER_DESC rsd{};
    rsd.FillMode = D3D11_FILL_SOLID;
    rsd.CullMode = D3D11_CULL_NONE;
    rsd.DepthClipEnable = TRUE;
    if (FAILED(device_->CreateRasterizerState(&rsd, &rs_state_))) return false;

    D3D11_BLEND_DESC bld{};
    bld.RenderTarget[0].BlendEnable = FALSE;
    bld.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    if (FAILED(device_->CreateBlendState(&bld, &blend_state_))) return false;

    return true;
  }

  bool EnsureRenderTargets(uint32_t w, uint32_t h) {
    if (rt_w_ == w && rt_h_ == h && color_tex_ && rtv_ && dsv_ && staging_tex_) {
      return true;
    }
    rtv_.Reset();
    dsv_.Reset();
    color_tex_.Reset();
    depth_tex_.Reset();
    staging_tex_.Reset();

    D3D11_TEXTURE2D_DESC td{};
    td.Width = w;
    td.Height = h;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET;
    if (FAILED(device_->CreateTexture2D(&td, nullptr, &color_tex_))) return false;
    if (FAILED(device_->CreateRenderTargetView(color_tex_.Get(), nullptr, &rtv_))) return false;

    D3D11_TEXTURE2D_DESC dd = td;
    dd.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    dd.BindFlags = D3D11_BIND_DEPTH_STENCIL;
    if (FAILED(device_->CreateTexture2D(&dd, nullptr, &depth_tex_))) return false;
    if (FAILED(device_->CreateDepthStencilView(depth_tex_.Get(), nullptr, &dsv_))) return false;

    D3D11_TEXTURE2D_DESC sd = td;
    sd.Usage = D3D11_USAGE_STAGING;
    sd.BindFlags = 0;
    sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    if (FAILED(device_->CreateTexture2D(&sd, nullptr, &staging_tex_))) return false;

    rt_w_ = w;
    rt_h_ = h;
    return true;
  }

  flutter::TextureRegistrar* registrar_ = nullptr;
  std::unique_ptr<flutter::TextureVariant> texture_variant_;
  int64_t texture_id_ = -1;
  bool ready_ = false;
  std::string adapter_name_;
  std::string adapter_kind_;
  uint64_t dedicated_mb_ = 0;

  ComPtr<ID3D11Device> device_;
  ComPtr<ID3D11DeviceContext> ctx_;
  ComPtr<ID3D11VertexShader> vs_;
  ComPtr<ID3D11PixelShader> ps_;
  ComPtr<ID3D11VertexShader> mesh_vs_;
  ComPtr<ID3D11PixelShader> mesh_ps_;
  ComPtr<ID3D11InputLayout> mesh_input_layout_;
  ComPtr<ID3D11SamplerState> mesh_sampler_;
  ComPtr<ID3D11Buffer> cb_buf_;
  ComPtr<ID3D11DepthStencilState> ds_state_;
  ComPtr<ID3D11RasterizerState> rs_state_;
  ComPtr<ID3D11BlendState> blend_state_;

  std::vector<PointPage> point_pages_;
  size_t expected_points_ = 0;
  size_t point_count_ = 0;

  ComPtr<ID3D11Buffer> mesh_vb_;
  ComPtr<ID3D11Buffer> mesh_ib_;
  ComPtr<ID3D11Texture2D> mesh_tex_;
  ComPtr<ID3D11ShaderResourceView> mesh_tex_srv_;
  UINT mesh_index_count_ = 0;
  bool mesh_has_texture_ = false;

  ComPtr<ID3D11Texture2D> color_tex_;
  ComPtr<ID3D11RenderTargetView> rtv_;
  ComPtr<ID3D11Texture2D> depth_tex_;
  ComPtr<ID3D11DepthStencilView> dsv_;
  ComPtr<ID3D11Texture2D> staging_tex_;
  uint32_t rt_w_ = 0;
  uint32_t rt_h_ = 0;

  std::mutex frame_mutex_;
  std::shared_ptr<std::vector<uint8_t>> front_pixels_;
  size_t front_w_ = 0;
  size_t front_h_ = 0;
};

// Windows Per-App GPU Preference (Plan 1 retained for Flutter UI compositing!)
std::wstring GetCurrentExePath() {
  wchar_t buf[MAX_PATH * 4];
  DWORD len = GetModuleFileNameW(nullptr, buf, static_cast<DWORD>(std::size(buf)));
  return (len > 0) ? std::wstring(buf, len) : std::wstring();
}

std::string ReadWindowsGpuPreference() {
  std::wstring exe = GetCurrentExePath();
  if (exe.empty()) return "auto";
  HKEY key = nullptr;
  if (RegOpenKeyExW(HKEY_CURRENT_USER,
                    L"Software\\Microsoft\\DirectX\\UserGpuPreferences",
                    0, KEY_READ, &key) != ERROR_SUCCESS) {
    return "auto";
  }
  wchar_t val[256] = {};
  DWORD sz = sizeof(val);
  DWORD type = 0;
  std::string mode = "auto";
  if (RegQueryValueExW(key, exe.c_str(), nullptr, &type,
                       reinterpret_cast<LPBYTE>(val), &sz) == ERROR_SUCCESS &&
      type == REG_SZ) {
    std::wstring s(val);
    if (s.find(L"GpuPreference=1;") != std::wstring::npos) {
      mode = "igpu";
    } else if (s.find(L"GpuPreference=2;") != std::wstring::npos) {
      mode = "dgpu";
    }
  }
  RegCloseKey(key);
  return mode;
}

bool WriteWindowsGpuPreference(const std::string& mode) {
  std::wstring exe = GetCurrentExePath();
  if (exe.empty()) return false;
  HKEY key = nullptr;
  if (RegCreateKeyExW(HKEY_CURRENT_USER,
                      L"Software\\Microsoft\\DirectX\\UserGpuPreferences",
                      0, nullptr, 0, KEY_SET_VALUE, nullptr, &key, nullptr) !=
      ERROR_SUCCESS) {
    return false;
  }
  bool ok = false;
  if (mode == "igpu") {
    const wchar_t* v = L"GpuPreference=1;";
    ok = RegSetValueExW(key, exe.c_str(), 0, REG_SZ,
                        reinterpret_cast<const BYTE*>(v),
                        static_cast<DWORD>((wcslen(v) + 1) * sizeof(wchar_t))) ==
         ERROR_SUCCESS;
  } else if (mode == "dgpu") {
    const wchar_t* v = L"GpuPreference=2;";
    ok = RegSetValueExW(key, exe.c_str(), 0, REG_SZ,
                        reinterpret_cast<const BYTE*>(v),
                        static_cast<DWORD>((wcslen(v) + 1) * sizeof(wchar_t))) ==
         ERROR_SUCCESS;
  } else {
    LSTATUS st = RegDeleteValueW(key, exe.c_str());
    ok = (st == ERROR_SUCCESS || st == ERROR_FILE_NOT_FOUND);
  }
  RegCloseKey(key);
  return ok;
}

double GetDoubleArg(const flutter::EncodableMap& args, const char* key, double def = 0.0) {
  auto it = args.find(flutter::EncodableValue(key));
  if (it == args.end()) return def;
  if (const auto* d = std::get_if<double>(&it->second)) return *d;
  if (const auto* i = std::get_if<int32_t>(&it->second)) return static_cast<double>(*i);
  if (const auto* i64 = std::get_if<int64_t>(&it->second)) return static_cast<double>(*i64);
  return def;
}

int64_t GetIntArg(const flutter::EncodableMap& args, const char* key, int64_t def = 0) {
  auto it = args.find(flutter::EncodableValue(key));
  if (it == args.end()) return def;
  if (const auto* i64 = std::get_if<int64_t>(&it->second)) return *i64;
  if (const auto* i = std::get_if<int32_t>(&it->second)) return static_cast<int64_t>(*i);
  return def;
}

std::string GetStringArg(const flutter::EncodableMap& args, const char* key, const char* def = "") {
  auto it = args.find(flutter::EncodableValue(key));
  if (it == args.end()) return def;
  if (const auto* s = std::get_if<std::string>(&it->second)) return *s;
  return def;
}

const std::vector<uint8_t>* GetBytesArg(const flutter::EncodableMap& args, const char* key) {
  auto it = args.find(flutter::EncodableValue(key));
  if (it == args.end()) return nullptr;
  return std::get_if<std::vector<uint8_t>>(&it->second);
}

class GeoReliefPointCloudPlugin : public flutter::Plugin {
 public:
  explicit GeoReliefPointCloudPlugin(flutter::PluginRegistrarWindows* registrar)
      : registrar_(registrar) {
    channel_ = std::make_unique<flutter::MethodChannel<flutter::EncodableValue>>(
        registrar_->messenger(), "georelief/d3d11_point_cloud",
        &flutter::StandardMethodCodec::GetInstance());
    channel_->SetMethodCallHandler(
        [this](const flutter::MethodCall<flutter::EncodableValue>& call,
               std::unique_ptr<flutter::MethodResult<flutter::EncodableValue>> result) {
          HandleMethodCall(call, std::move(result));
        });
  }

  ~GeoReliefPointCloudPlugin() override {
    renderers_.clear();
  }

 private:
  void HandleMethodCall(
      const flutter::MethodCall<flutter::EncodableValue>& call,
      std::unique_ptr<flutter::MethodResult<flutter::EncodableValue>> result) {
    const auto& method = call.method_name();
    const auto* args_map = std::get_if<flutter::EncodableMap>(call.arguments());

    if (method == "listAdapters") {
      auto adapters = EnumerateHardwareAdapters();
      flutter::EncodableList list;
      bool has_igpu = false;
      for (const auto& a : adapters) {
        if (a.is_igpu) has_igpu = true;
        flutter::EncodableMap m;
        m[flutter::EncodableValue("name")] = flutter::EncodableValue(a.name);
        m[flutter::EncodableValue("vendorId")] = flutter::EncodableValue(static_cast<int32_t>(a.vendor_id));
        m[flutter::EncodableValue("dedicatedMb")] = flutter::EncodableValue(static_cast<int64_t>(a.dedicated_mb));
        m[flutter::EncodableValue("sharedMb")] = flutter::EncodableValue(static_cast<int64_t>(a.shared_mb));
        m[flutter::EncodableValue("isIgpu")] = flutter::EncodableValue(a.is_igpu);
        list.push_back(flutter::EncodableValue(std::move(m)));
      }
      flutter::EncodableMap out;
      out[flutter::EncodableValue("adapters")] = flutter::EncodableValue(std::move(list));
      out[flutter::EncodableValue("hasIgpu")] = flutter::EncodableValue(has_igpu);
      out[flutter::EncodableValue("windowsGpuPreference")] =
          flutter::EncodableValue(ReadWindowsGpuPreference());
      result->Success(flutter::EncodableValue(std::move(out)));
      return;
    }

    if (method == "setWindowsGpuPreference") {
      std::string mode = args_map ? GetStringArg(*args_map, "mode", "igpu") : "igpu";
      bool ok = WriteWindowsGpuPreference(mode);
      flutter::EncodableMap out;
      out[flutter::EncodableValue("ok")] = flutter::EncodableValue(ok);
      out[flutter::EncodableValue("mode")] = flutter::EncodableValue(ReadWindowsGpuPreference());
      result->Success(flutter::EncodableValue(std::move(out)));
      return;
    }

    if (method == "createRenderer") {
      std::string prefer = args_map ? GetStringArg(*args_map, "preferMode", "igpu") : "igpu";
      auto inst = std::make_unique<D3D11PointCloudInstance>(
          registrar_->texture_registrar(), prefer);
      flutter::EncodableMap out;
      if (!inst->ready()) {
        out[flutter::EncodableValue("available")] = flutter::EncodableValue(false);
        result->Success(flutter::EncodableValue(std::move(out)));
        return;
      }
      int64_t tid = inst->texture_id();
      out[flutter::EncodableValue("available")] = flutter::EncodableValue(true);
      out[flutter::EncodableValue("textureId")] = flutter::EncodableValue(tid);
      out[flutter::EncodableValue("adapterName")] = flutter::EncodableValue(inst->adapter_name());
      out[flutter::EncodableValue("adapterKind")] = flutter::EncodableValue(inst->adapter_kind());
      out[flutter::EncodableValue("dedicatedMb")] = flutter::EncodableValue(static_cast<int64_t>(inst->dedicated_mb()));
      renderers_[tid] = std::move(inst);
      result->Success(flutter::EncodableValue(std::move(out)));
      return;
    }

    if (method == "disposeRenderer") {
      if (args_map) {
        int64_t tid = GetIntArg(*args_map, "textureId", -1);
        renderers_.erase(tid);
      }
      result->Success(flutter::EncodableValue(true));
      return;
    }

    if (method == "setPointCloud" || method == "setPointCloudPage") {
      if (!args_map) {
        result->Success(flutter::EncodableValue(false));
        return;
      }
      int64_t tid = GetIntArg(*args_map, "textureId", -1);
      auto it = renderers_.find(tid);
      if (it == renderers_.end()) {
        result->Success(flutter::EncodableValue(false));
        return;
      }
      const int64_t length = GetIntArg(*args_map, "count", -1);
      const int64_t offset = GetIntArg(*args_map, "offset", 0);
      const int64_t total = GetIntArg(*args_map, "total", length);
      if (length < 0 || length > static_cast<int64_t>(kMaxPagePoints) ||
          offset < 0 || total < offset || length > total - offset) {
        result->Success(flutter::EncodableValue(false));
        return;
      }
      const size_t count = static_cast<size_t>(length);
      const auto* xyz_bytes = GetBytesArg(*args_map, "xyz");
      const auto* rgb_bytes = GetBytesArg(*args_map, "rgb");
      if (!xyz_bytes || !rgb_bytes ||
          xyz_bytes->size() != count * 3 * sizeof(float) ||
          rgb_bytes->size() != count * 3) {
        result->Success(flutter::EncodableValue(false));
        return;
      }
      bool ok = it->second->UploadPointCloud(
          xyz_bytes->data(), rgb_bytes->data(), count,
          static_cast<size_t>(offset), static_cast<size_t>(total));
      result->Success(flutter::EncodableValue(ok));
      return;
    }

    if (method == "setBakedMesh") {
      if (!args_map) {
        result->Success(flutter::EncodableValue(false));
        return;
      }
      int64_t tid = GetIntArg(*args_map, "textureId", -1);
      auto it = renderers_.find(tid);
      if (it == renderers_.end()) {
        result->Success(flutter::EncodableValue(false));
        return;
      }
      size_t vert_count = static_cast<size_t>(std::max<int64_t>(0, GetIntArg(*args_map, "vertCount", 0)));
      size_t tri_count = static_cast<size_t>(std::max<int64_t>(0, GetIntArg(*args_map, "triCount", 0)));
      if (vert_count == 0 || tri_count == 0) {
        bool ok = it->second->UploadBakedMesh(nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0, nullptr, 0, 0);
        result->Success(flutter::EncodableValue(ok));
        return;
      }
      const auto* v_bytes = GetBytesArg(*args_map, "vertices");
      const auto* n_bytes = GetBytesArg(*args_map, "normals");
      const auto* uv_bytes = GetBytesArg(*args_map, "uvs");
      const auto* vc_bytes = GetBytesArg(*args_map, "vcolors");
      const auto* idx_bytes = GetBytesArg(*args_map, "indices");
      const auto* tex_bytes = GetBytesArg(*args_map, "texRgba");
      uint32_t tex_w = static_cast<uint32_t>(std::max<int64_t>(0, GetIntArg(*args_map, "texW", 0)));
      uint32_t tex_h = static_cast<uint32_t>(std::max<int64_t>(0, GetIntArg(*args_map, "texH", 0)));

      if (!v_bytes || !idx_bytes ||
          v_bytes->size() < vert_count * 3 * sizeof(float) ||
          idx_bytes->size() < tri_count * 3 * sizeof(uint32_t)) {
        result->Success(flutter::EncodableValue(false));
        return;
      }

      const float* n_ptr = (n_bytes && n_bytes->size() >= vert_count * 3 * sizeof(float))
                               ? reinterpret_cast<const float*>(n_bytes->data())
                               : nullptr;
      const float* uv_ptr = (uv_bytes && uv_bytes->size() >= vert_count * 2 * sizeof(float))
                                ? reinterpret_cast<const float*>(uv_bytes->data())
                                : nullptr;
      const uint8_t* vc_ptr = (vc_bytes && vc_bytes->size() >= vert_count * 3)
                                  ? vc_bytes->data()
                                  : nullptr;
      const uint8_t* tex_ptr =
          (tex_bytes && tex_w > 0 && tex_h > 0 &&
           tex_bytes->size() >= static_cast<size_t>(tex_w) * tex_h * 4)
              ? tex_bytes->data()
              : nullptr;

      bool ok = it->second->UploadBakedMesh(
          reinterpret_cast<const float*>(v_bytes->data()),
          n_ptr, uv_ptr, vc_ptr, vert_count,
          reinterpret_cast<const uint32_t*>(idx_bytes->data()), tri_count,
          tex_ptr, tex_w, tex_h);
      result->Success(flutter::EncodableValue(ok));
      return;
    }

    if (method == "renderFrame") {
      if (!args_map) {
        result->Success(flutter::EncodableValue(false));
        return;
      }
      int64_t tid = GetIntArg(*args_map, "textureId", -1);
      auto it = renderers_.find(tid);
      if (it == renderers_.end()) {
        result->Success(flutter::EncodableValue(false));
        return;
      }
      uint32_t w = static_cast<uint32_t>(std::max<int64_t>(64, GetIntArg(*args_map, "width", 640)));
      uint32_t h = static_cast<uint32_t>(std::max<int64_t>(64, GetIntArg(*args_map, "height", 480)));
      double radius = std::max(0.01, GetDoubleArg(*args_map, "radius", 1.0));
      double zoom = std::max(0.05, GetDoubleArg(*args_map, "zoom", 1.0));
      double camDist = radius * 2.8 / zoom;
      double focal = GetDoubleArg(*args_map, "focal", std::min<double>(w, h) * 0.92);
      double orthoScale = focal / std::max(camDist, 1e-4);
      double minElev = GetDoubleArg(*args_map, "minElev", 0.0);
      double maxElev = GetDoubleArg(*args_map, "maxElev", 1.0);
      double elevSpan = std::max(maxElev - minElev, 1e-4);

      RenderConstants cb{};
      cb.rotRow0[0] = static_cast<float>(GetDoubleArg(*args_map, "r00", 1.0));
      cb.rotRow0[1] = static_cast<float>(GetDoubleArg(*args_map, "r01", 0.0));
      cb.rotRow0[2] = static_cast<float>(GetDoubleArg(*args_map, "r02", 0.0));
      cb.rotRow0[3] = static_cast<float>(std::clamp<int64_t>(
          GetIntArg(*args_map, "pointStride", 1), 1, static_cast<int64_t>(kMaxPagePoints)));
      cb.rotRow1[0] = static_cast<float>(GetDoubleArg(*args_map, "r10", 0.0));
      cb.rotRow1[1] = static_cast<float>(GetDoubleArg(*args_map, "r11", 1.0));
      cb.rotRow1[2] = static_cast<float>(GetDoubleArg(*args_map, "r12", 0.0));
      cb.rotRow2[0] = static_cast<float>(GetDoubleArg(*args_map, "r20", 0.0));
      cb.rotRow2[1] = static_cast<float>(GetDoubleArg(*args_map, "r21", 0.0));
      cb.rotRow2[2] = static_cast<float>(GetDoubleArg(*args_map, "r22", 1.0));

      cb.meanRadius[0] = static_cast<float>(GetDoubleArg(*args_map, "meanX", 0.0));
      cb.meanRadius[1] = static_cast<float>(GetDoubleArg(*args_map, "meanY", 0.0));
      cb.meanRadius[2] = static_cast<float>(GetDoubleArg(*args_map, "meanZ", 0.0));
      cb.meanRadius[3] = static_cast<float>(radius);

      cb.pivotOff[0] = static_cast<float>(GetDoubleArg(*args_map, "targetX", 0.0) * radius);
      cb.pivotOff[1] = static_cast<float>(GetDoubleArg(*args_map, "targetY", 0.0) * radius);
      cb.pivotOff[2] = static_cast<float>(GetDoubleArg(*args_map, "targetZ", 0.0) * radius);
      cb.pivotOff[3] = static_cast<float>(camDist);

      cb.projParams[0] = static_cast<float>(focal);
      cb.projParams[1] = static_cast<float>(orthoScale);
      cb.projParams[2] = static_cast<float>(w);
      cb.projParams[3] = static_cast<float>(h);

      cb.elevParams[0] = static_cast<float>(minElev);
      cb.elevParams[1] = static_cast<float>(1.0 / elevSpan);
      cb.elevParams[2] = static_cast<float>(GetDoubleArg(*args_map, "pointSize", 2.4));
      cb.elevParams[3] = GetIntArg(*args_map, "isOrtho", 0) ? 1.0f : 0.0f;

      cb.modeFlags[0] = GetIntArg(*args_map, "zIsUp", 0) ? 1.0f : 0.0f;
      cb.modeFlags[1] = static_cast<float>(GetIntArg(*args_map, "colorMode", 0));
      cb.modeFlags[2] = 0.0f;  // filled automatically from mesh_has_texture_
      cb.modeFlags[3] = static_cast<float>(GetDoubleArg(*args_map, "timeSec", 0.0));

      double maxSceneR = std::max(radius * 0.5, GetDoubleArg(*args_map, "maxSceneRadius", radius * 2.2));
      cb.revealParams[0] = static_cast<float>(std::clamp(GetDoubleArg(*args_map, "revealProgress", 0.0), 0.0, 1.0));
      cb.revealParams[1] = static_cast<float>(maxSceneR);
      cb.revealParams[2] = static_cast<float>(std::max(radius * 0.04, GetDoubleArg(*args_map, "revealBandWidth", maxSceneR * 0.14)));
      cb.revealParams[3] = static_cast<float>(GetIntArg(*args_map, "revealMode", 0));

      bool ok = it->second->RenderFrame(w, h, cb);
      result->Success(flutter::EncodableValue(ok));
      return;
    }

    result->NotImplemented();
  }

  flutter::PluginRegistrarWindows* registrar_ = nullptr;
  std::unique_ptr<flutter::MethodChannel<flutter::EncodableValue>> channel_;
  std::unordered_map<int64_t, std::unique_ptr<D3D11PointCloudInstance>> renderers_;
};

}  // namespace

void RegisterGeoReliefPointCloudPlugin(flutter::FlutterEngine* engine) {
  auto* registrar =
      flutter::PluginRegistrarManager::GetInstance()
          ->GetRegistrar<flutter::PluginRegistrarWindows>(
              engine->GetRegistrarForPlugin("GeoReliefPointCloudPlugin"));
  if (!registrar) return;
  auto plugin = std::make_unique<GeoReliefPointCloudPlugin>(registrar);
  registrar->AddPlugin(std::move(plugin));
}
