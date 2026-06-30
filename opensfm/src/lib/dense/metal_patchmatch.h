#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace dense {
namespace metal {

struct MetalCamera {
  float K[9];
  float R[9];
  float t[3];
  int width;
  int height;
};

struct MetalPatchMatchBuffers {
  std::vector<float> planes;  // float4 per pixel
  std::vector<float> costs;
  std::vector<uint32_t> rand_states;  // uint2 per pixel
  std::vector<uint32_t> selected_views;
};

#ifdef OPENSFM_HAVE_METAL

bool PatchMatchKernelsAvailable(std::string* error = nullptr);

class PatchMatchRuntime {
 public:
  explicit PatchMatchRuntime(int device_idx = 0);
  ~PatchMatchRuntime();

  PatchMatchRuntime(const PatchMatchRuntime&) = delete;
  PatchMatchRuntime& operator=(const PatchMatchRuntime&) = delete;

  MetalPatchMatchBuffers RunRandomInit(int width, int height,
                                       float depth_min, float depth_max,
                                       const MetalCamera& camera);

  MetalPatchMatchBuffers RunUpsample(int dst_width, int dst_height,
                                     int src_width, int src_height,
                                     float depth_min, float depth_max,
                                     const MetalCamera& camera,
                                     const std::vector<float>& src_planes,
                                     const std::vector<float>& src_costs);

 private:
  class Impl;
  Impl* impl_;
};

#else

inline bool PatchMatchKernelsAvailable(std::string* error = nullptr) {
  if (error) {
    *error = "Metal support is not compiled in";
  }
  return false;
}

#endif

}  // namespace metal
}  // namespace dense
