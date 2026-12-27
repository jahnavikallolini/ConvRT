#include "runtime/cpu_features.h"

#include <atomic>

#include "platform/env_probe.h"

namespace convrt::runtime {
namespace {
std::atomic<int> g_disable_depth{0};
std::atomic<int> g_fma_disable_depth{0};
}

bool avx2_supported() noexcept {
    if (g_disable_depth.load(std::memory_order_relaxed) > 0) return false;
    static const bool detected = platform::detect_simd_support().avx2_usable();  // thread-safe one-time initialisation
    return detected;
}

ScopedAvx2Disable::ScopedAvx2Disable() noexcept { g_disable_depth.fetch_add(1, std::memory_order_relaxed); }
ScopedAvx2Disable::~ScopedAvx2Disable() { g_disable_depth.fetch_sub(1, std::memory_order_relaxed); }


bool fma_supported() noexcept {
    if (g_fma_disable_depth.load(std::memory_order_relaxed) > 0 || !avx2_supported()) return false;
    static const bool detected = platform::detect_simd_support().fma_usable();
    return detected;
}

ScopedFmaDisable::ScopedFmaDisable() noexcept { g_fma_disable_depth.fetch_add(1, std::memory_order_relaxed); }
ScopedFmaDisable::~ScopedFmaDisable() { g_fma_disable_depth.fetch_sub(1, std::memory_order_relaxed); }

}  // namespace convrt::runtime
