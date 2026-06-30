#include <dense/metal_utils.h>

#ifdef OPENSFM_HAVE_METAL

#import <Metal/Metal.h>

#include <stdexcept>

namespace dense {
namespace metal {
bool IsAvailable() { return NumDevices() > 0; }

int NumDevices() {
  @autoreleasepool {
    NSArray<id<MTLDevice>>* devices = MTLCopyAllDevices();
    const int count = static_cast<int>([devices count]);
    [devices release];
    return count;
  }
}

std::string DeviceName(int idx) {
  @autoreleasepool {
    NSArray<id<MTLDevice>>* devices = MTLCopyAllDevices();
    if (idx < 0 || idx >= static_cast<int>([devices count])) {
      [devices release];
      throw std::out_of_range("Invalid Metal device index");
    }
    NSString* name = [[devices objectAtIndex:idx] name];
    std::string result = name ? std::string([name UTF8String]) : std::string();
    [devices release];
    return result;
  }
}

size_t DeviceMemoryBytes(int idx) {
  @autoreleasepool {
    NSArray<id<MTLDevice>>* devices = MTLCopyAllDevices();
    if (idx < 0 || idx >= static_cast<int>([devices count])) {
      [devices release];
      throw std::out_of_range("Invalid Metal device index");
    }
    id<MTLDevice> device = [devices objectAtIndex:idx];
    size_t bytes = 0;
    if ([device respondsToSelector:@selector(recommendedMaxWorkingSetSize)]) {
      bytes = static_cast<size_t>([device recommendedMaxWorkingSetSize]);
    }
    [devices release];
    return bytes;
  }
}

}  // namespace metal
}  // namespace dense

#endif  // OPENSFM_HAVE_METAL
