#pragma once

#include <cstddef>
#include <string>

namespace dense {
namespace metal {

#ifdef OPENSFM_HAVE_METAL

bool IsAvailable();
int NumDevices();
std::string DeviceName(int idx);
size_t DeviceMemoryBytes(int idx);

#else

inline bool IsAvailable() { return false; }
inline int NumDevices() { return 0; }
inline std::string DeviceName(int) { return ""; }
inline size_t DeviceMemoryBytes(int) { return 0; }

#endif

}  // namespace metal
}  // namespace dense
