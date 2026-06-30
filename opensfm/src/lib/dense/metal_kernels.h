#pragma once

namespace dense {
namespace metal {

inline const char* kPatchMatchMetalKernelSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct Camera {
  float K[9];
  float R[9];
  float t[3];
  int width;
  int height;
};

struct RandomInitParams {
  int width;
  int height;
  float depth_min;
  float depth_max;
};

struct UpsampleParams {
  int dst_width;
  int dst_height;
  int src_width;
  int src_height;
  float depth_min;
  float depth_max;
};

static inline uint hash_u32(uint x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

static inline float rand_float(thread uint2& state, uint key) {
  uint x = hash_u32(state.x + key);
  uint y = hash_u32(state.y ^ (key * 0x9e3779b9u));
  state.x = x;
  state.y = y;
  return static_cast<float>(x ^ y) * (1.0f / 4294967296.0f);
}

static inline float depth_from_plane(float x, float y, float4 plane,
                                     constant Camera& camera) {
  float fx = camera.K[0];
  float fy = camera.K[4];
  float cx = camera.K[2];
  float cy = camera.K[5];
  float3 ray = float3((x - cx) / fx, (y - cy) / fy, 1.0f);
  float denom = dot(plane.xyz, ray);
  return fabs(denom) > 1e-6f ? -plane.w / denom : 0.0f;
}

static inline float4 plane_from_depth_normal(float x, float y, float depth,
                                             float3 normal,
                                             constant Camera& camera) {
  float fx = camera.K[0];
  float fy = camera.K[4];
  float cx = camera.K[2];
  float cy = camera.K[5];
  float3 point = float3(depth * (x - cx) / fx,
                        depth * (y - cy) / fy,
                        depth);
  return float4(normal, -dot(normal, point));
}

kernel void pm_random_init(device float4* planes [[buffer(0)]],
                           device float* costs [[buffer(1)]],
                           device uint2* rand_states [[buffer(2)]],
                           device uint* selected_views [[buffer(3)]],
                           constant Camera* cameras [[buffer(4)]],
                           constant RandomInitParams& params [[buffer(5)]],
                           uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= static_cast<uint>(params.width) ||
      gid.y >= static_cast<uint>(params.height)) {
    return;
  }

  const uint idx = gid.y * static_cast<uint>(params.width) + gid.x;
  uint2 state = uint2(idx * 1099087573u + 2654435769u,
                      idx * 2246822519u + 13u);
  const uint key = idx + 7919u;

  const float log_min = log(max(params.depth_min, 1e-6f));
  const float log_max = log(max(params.depth_max, 1e-5f));
  const float depth = exp(log_min + rand_float(state, key) * (log_max - log_min));

  float3 normal = float3(rand_float(state, key + 3u) * 2.0f - 1.0f,
                         rand_float(state, key + 5u) * 2.0f - 1.0f,
                         -1.0f);
  normal = normalize(normal);

  planes[idx] = plane_from_depth_normal(static_cast<float>(gid.x),
                                        static_cast<float>(gid.y),
                                        depth, normal, cameras[0]);
  costs[idx] = 2.0f;
  rand_states[idx] = state;
  selected_views[idx] = 0u;
}

kernel void pm_upsample(device float4* dst_planes [[buffer(0)]],
                        device float* dst_costs [[buffer(1)]],
                        constant float4* src_planes [[buffer(2)]],
                        constant float* src_costs [[buffer(3)]],
                        constant Camera* cameras [[buffer(4)]],
                        device uint2* rand_states [[buffer(5)]],
                        constant UpsampleParams& params [[buffer(6)]],
                        uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= static_cast<uint>(params.dst_width) ||
      gid.y >= static_cast<uint>(params.dst_height)) {
    return;
  }

  const uint dst_idx = gid.y * static_cast<uint>(params.dst_width) + gid.x;
  uint2 state = uint2(dst_idx * 1099087573u + 2654435769u,
                      dst_idx * 2246822519u + 13u);
  rand_states[dst_idx] = state;

  const float scale_x = static_cast<float>(params.src_width) /
                        static_cast<float>(params.dst_width);
  const float scale_y = static_cast<float>(params.src_height) /
                        static_cast<float>(params.dst_height);
  const int sx = clamp(static_cast<int>(static_cast<float>(gid.x) * scale_x),
                       0, params.src_width - 1);
  const int sy = clamp(static_cast<int>(static_cast<float>(gid.y) * scale_y),
                       0, params.src_height - 1);
  const uint src_idx = static_cast<uint>(sy * params.src_width + sx);

  const float4 plane = src_planes[src_idx];
  const float depth = depth_from_plane(static_cast<float>(gid.x),
                                       static_cast<float>(gid.y),
                                       plane, cameras[0]);
  if (depth > 0.0f) {
    dst_planes[dst_idx] = plane_from_depth_normal(
        static_cast<float>(gid.x), static_cast<float>(gid.y), depth,
        normalize(plane.xyz), cameras[0]);
  } else {
    const uint key = dst_idx + 7919u;
    const float log_min = log(max(params.depth_min, 1e-6f));
    const float log_max = log(max(params.depth_max, 1e-5f));
    const float rand_depth =
        exp(log_min + rand_float(state, key) * (log_max - log_min));
    float3 normal = float3(rand_float(state, key + 3u) * 2.0f - 1.0f,
                           rand_float(state, key + 5u) * 2.0f - 1.0f,
                           -1.0f);
    normal = normalize(normal);
    dst_planes[dst_idx] = plane_from_depth_normal(
        static_cast<float>(gid.x), static_cast<float>(gid.y), rand_depth,
        normal, cameras[0]);
    rand_states[dst_idx] = state;
  }

  dst_costs[dst_idx] = 2.0f;
}
)MSL";

}  // namespace metal
}  // namespace dense
