#include <dense/metal_patchmatch.h>

#ifdef OPENSFM_HAVE_METAL

#include <dense/metal_kernels.h>

#import <Metal/Metal.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace dense {
namespace metal {
namespace {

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

static_assert(sizeof(MetalCamera) == 92,
              "MetalCamera must match the MSL Camera layout");

std::string ErrorMessage(NSError* error) {
  if (!error) {
    return "unknown Metal error";
  }
  NSString* description = [error localizedDescription];
  return description ? std::string([description UTF8String])
                     : "unknown Metal error";
}

void Check(id object, const char* context) {
  if (!object) {
    throw std::runtime_error(std::string("Metal error in ") + context);
  }
}

id<MTLDevice> CopyDevice(int device_idx) {
  NSArray<id<MTLDevice>>* devices = MTLCopyAllDevices();
  if (device_idx < 0 || device_idx >= static_cast<int>([devices count])) {
    [devices release];
    throw std::out_of_range("Invalid Metal device index");
  }
  id<MTLDevice> device = [[devices objectAtIndex:device_idx] retain];
  [devices release];
  return device;
}

void CopyVectorToBuffer(id<MTLBuffer> buffer, const void* data, size_t bytes) {
  std::memcpy([buffer contents], data, bytes);
}

void CopyBufferToVector(id<MTLBuffer> buffer, void* data, size_t bytes) {
  std::memcpy(data, [buffer contents], bytes);
}

}  // namespace

class PatchMatchRuntime::Impl {
 public:
  explicit Impl(int device_idx) {
    device_ = CopyDevice(device_idx);
    queue_ = [device_ newCommandQueue];
    Check(queue_, "command queue");

    NSError* error = nil;
    NSString* source =
        [NSString stringWithUTF8String:kPatchMatchMetalKernelSource];
    library_ = [device_ newLibraryWithSource:source options:nil error:&error];
    if (!library_) {
      throw std::runtime_error("Metal library build failed: " +
                               ErrorMessage(error));
    }

    random_init_ = NewPipeline("pm_random_init");
    upsample_ = NewPipeline("pm_upsample");
  }

  ~Impl() {
    [upsample_ release];
    [random_init_ release];
    [library_ release];
    [queue_ release];
    [device_ release];
  }

  MetalPatchMatchBuffers RunRandomInit(int width, int height, float depth_min,
                                       float depth_max,
                                       const MetalCamera& camera) {
    const size_t npix = static_cast<size_t>(width) * height;
    MetalPatchMatchBuffers output;
    output.planes.resize(npix * 4);
    output.costs.resize(npix);
    output.rand_states.resize(npix * 2);
    output.selected_views.resize(npix);

    id<MTLBuffer> planes = NewBuffer(output.planes.size() * sizeof(float));
    id<MTLBuffer> costs = NewBuffer(output.costs.size() * sizeof(float));
    id<MTLBuffer> rand_states =
        NewBuffer(output.rand_states.size() * sizeof(uint32_t));
    id<MTLBuffer> selected =
        NewBuffer(output.selected_views.size() * sizeof(uint32_t));
    id<MTLBuffer> cameras = NewBuffer(sizeof(MetalCamera));
    id<MTLBuffer> params = NewBuffer(sizeof(RandomInitParams));

    RandomInitParams p{width, height, depth_min, depth_max};
    CopyVectorToBuffer(cameras, &camera, sizeof(MetalCamera));
    CopyVectorToBuffer(params, &p, sizeof(RandomInitParams));

    id<MTLCommandBuffer> command_buffer = [queue_ commandBuffer];
    Check(command_buffer, "command buffer");
    id<MTLComputeCommandEncoder> encoder =
        [command_buffer computeCommandEncoder];
    Check(encoder, "compute encoder");
    [encoder setComputePipelineState:random_init_];
    [encoder setBuffer:planes offset:0 atIndex:0];
    [encoder setBuffer:costs offset:0 atIndex:1];
    [encoder setBuffer:rand_states offset:0 atIndex:2];
    [encoder setBuffer:selected offset:0 atIndex:3];
    [encoder setBuffer:cameras offset:0 atIndex:4];
    [encoder setBuffer:params offset:0 atIndex:5];
    Dispatch(encoder, random_init_, width, height);
    [encoder endEncoding];
    [command_buffer commit];
    [command_buffer waitUntilCompleted];
    if ([command_buffer error]) {
      throw std::runtime_error("Metal random init failed: " +
                               ErrorMessage([command_buffer error]));
    }

    CopyBufferToVector(planes, output.planes.data(),
                       output.planes.size() * sizeof(float));
    CopyBufferToVector(costs, output.costs.data(),
                       output.costs.size() * sizeof(float));
    CopyBufferToVector(rand_states, output.rand_states.data(),
                       output.rand_states.size() * sizeof(uint32_t));
    CopyBufferToVector(selected, output.selected_views.data(),
                       output.selected_views.size() * sizeof(uint32_t));

    [params release];
    [cameras release];
    [selected release];
    [rand_states release];
    [costs release];
    [planes release];
    return output;
  }

  MetalPatchMatchBuffers RunUpsample(int dst_width, int dst_height,
                                     int src_width, int src_height,
                                     float depth_min, float depth_max,
                                     const MetalCamera& camera,
                                     const std::vector<float>& src_planes,
                                     const std::vector<float>& src_costs) {
    const size_t src_npix = static_cast<size_t>(src_width) * src_height;
    if (src_planes.size() != src_npix * 4 || src_costs.size() != src_npix) {
      throw std::runtime_error("Metal upsample received invalid source sizes");
    }

    const size_t dst_npix = static_cast<size_t>(dst_width) * dst_height;
    MetalPatchMatchBuffers output;
    output.planes.resize(dst_npix * 4);
    output.costs.resize(dst_npix);
    output.rand_states.resize(dst_npix * 2);
    output.selected_views.assign(dst_npix, 0u);

    id<MTLBuffer> dst_planes = NewBuffer(output.planes.size() * sizeof(float));
    id<MTLBuffer> dst_costs = NewBuffer(output.costs.size() * sizeof(float));
    id<MTLBuffer> src_planes_buffer =
        NewBuffer(src_planes.size() * sizeof(float));
    id<MTLBuffer> src_costs_buffer =
        NewBuffer(src_costs.size() * sizeof(float));
    id<MTLBuffer> cameras = NewBuffer(sizeof(MetalCamera));
    id<MTLBuffer> rand_states =
        NewBuffer(output.rand_states.size() * sizeof(uint32_t));
    id<MTLBuffer> params = NewBuffer(sizeof(UpsampleParams));

    UpsampleParams p{dst_width, dst_height, src_width,
                     src_height, depth_min, depth_max};
    CopyVectorToBuffer(src_planes_buffer, src_planes.data(),
                       src_planes.size() * sizeof(float));
    CopyVectorToBuffer(src_costs_buffer, src_costs.data(),
                       src_costs.size() * sizeof(float));
    CopyVectorToBuffer(cameras, &camera, sizeof(MetalCamera));
    CopyVectorToBuffer(params, &p, sizeof(UpsampleParams));

    id<MTLCommandBuffer> command_buffer = [queue_ commandBuffer];
    Check(command_buffer, "command buffer");
    id<MTLComputeCommandEncoder> encoder =
        [command_buffer computeCommandEncoder];
    Check(encoder, "compute encoder");
    [encoder setComputePipelineState:upsample_];
    [encoder setBuffer:dst_planes offset:0 atIndex:0];
    [encoder setBuffer:dst_costs offset:0 atIndex:1];
    [encoder setBuffer:src_planes_buffer offset:0 atIndex:2];
    [encoder setBuffer:src_costs_buffer offset:0 atIndex:3];
    [encoder setBuffer:cameras offset:0 atIndex:4];
    [encoder setBuffer:rand_states offset:0 atIndex:5];
    [encoder setBuffer:params offset:0 atIndex:6];
    Dispatch(encoder, upsample_, dst_width, dst_height);
    [encoder endEncoding];
    [command_buffer commit];
    [command_buffer waitUntilCompleted];
    if ([command_buffer error]) {
      throw std::runtime_error("Metal upsample failed: " +
                               ErrorMessage([command_buffer error]));
    }

    CopyBufferToVector(dst_planes, output.planes.data(),
                       output.planes.size() * sizeof(float));
    CopyBufferToVector(dst_costs, output.costs.data(),
                       output.costs.size() * sizeof(float));
    CopyBufferToVector(rand_states, output.rand_states.data(),
                       output.rand_states.size() * sizeof(uint32_t));

    [params release];
    [rand_states release];
    [cameras release];
    [src_costs_buffer release];
    [src_planes_buffer release];
    [dst_costs release];
    [dst_planes release];
    return output;
  }

 private:
  id<MTLComputePipelineState> NewPipeline(const char* name) {
    NSString* function_name = [NSString stringWithUTF8String:name];
    id<MTLFunction> function = [library_ newFunctionWithName:function_name];
    Check(function, name);
    NSError* error = nil;
    id<MTLComputePipelineState> pipeline =
        [device_ newComputePipelineStateWithFunction:function error:&error];
    [function release];
    if (!pipeline) {
      throw std::runtime_error(std::string("Metal pipeline build failed for ") +
                               name + ": " + ErrorMessage(error));
    }
    return pipeline;
  }

  id<MTLBuffer> NewBuffer(size_t bytes) {
    id<MTLBuffer> buffer =
        [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    Check(buffer, "shared buffer");
    return buffer;
  }

  void Dispatch(id<MTLComputeCommandEncoder> encoder,
                id<MTLComputePipelineState> pipeline, int width, int height) {
    const NSUInteger max_threads = [pipeline maxTotalThreadsPerThreadgroup];
    const NSUInteger tg_width = std::min<NSUInteger>(16, max_threads);
    const NSUInteger tg_height =
        std::max<NSUInteger>(1, std::min<NSUInteger>(16, max_threads / tg_width));
    MTLSize grid = MTLSizeMake(width, height, 1);
    MTLSize threadgroup = MTLSizeMake(tg_width, tg_height, 1);
    [encoder dispatchThreads:grid threadsPerThreadgroup:threadgroup];
  }

  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  id<MTLLibrary> library_ = nil;
  id<MTLComputePipelineState> random_init_ = nil;
  id<MTLComputePipelineState> upsample_ = nil;
};

PatchMatchRuntime::PatchMatchRuntime(int device_idx)
    : impl_(new Impl(device_idx)) {}

PatchMatchRuntime::~PatchMatchRuntime() { delete impl_; }

MetalPatchMatchBuffers PatchMatchRuntime::RunRandomInit(
    int width, int height, float depth_min, float depth_max,
    const MetalCamera& camera) {
  return impl_->RunRandomInit(width, height, depth_min, depth_max, camera);
}

MetalPatchMatchBuffers PatchMatchRuntime::RunUpsample(
    int dst_width, int dst_height, int src_width, int src_height,
    float depth_min, float depth_max, const MetalCamera& camera,
    const std::vector<float>& src_planes, const std::vector<float>& src_costs) {
  return impl_->RunUpsample(dst_width, dst_height, src_width, src_height,
                            depth_min, depth_max, camera, src_planes,
                            src_costs);
}

bool PatchMatchKernelsAvailable(std::string* error) {
  try {
    PatchMatchRuntime runtime;
    return true;
  } catch (const std::exception& ex) {
    if (error) {
      *error = ex.what();
    }
    return false;
  }
}

}  // namespace metal
}  // namespace dense

#endif  // OPENSFM_HAVE_METAL
