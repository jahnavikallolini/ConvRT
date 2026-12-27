#pragma once
// Environment probe: reports CPU, SIMD support, caches and compiler info.
// All Windows/x86-specific code lives in env_probe.cpp.
#include <string>

namespace convrt::platform {

struct CacheInfo {
    bool available = false;      // false if the OS did not report this level
    unsigned long long size_bytes = 0;
};

struct EnvInfo {
    std::string cpu_name;        // from CPUID brand string; "unknown" if missing
    int physical_cores = 0;      // 0 = unknown
    int logical_processors = 0;  // 0 = unknown
    bool cpu_has_avx2 = false;   // CPUID leaf 7 EBX bit 5
    bool cpu_has_fma = false;    // CPUID leaf 1 ECX bit 12
    bool os_saves_ymm_state = false;  // OSXSAVE + XGETBV: XMM and YMM enabled
    CacheInfo l1d, l2, l3;       // per-core L1d / L2, L3 as reported (one instance)
    std::string compiler;        // e.g. "MSVC 19.52 (194...)"
    bool openmp_found_by_cmake = false;
    bool openmp_enabled_in_this_build = false;

    // AVX2/FMA are only usable if CPU and OS both support them.
    bool avx2_usable() const { return cpu_has_avx2 && os_saves_ymm_state; }
    bool fma_usable() const { return cpu_has_fma && os_saves_ymm_state; }
};

// Lightweight SIMD query (CPUID + XGETBV only; no topology or cache calls). Same logic as probe_environment().
struct SimdSupport {
    bool cpu_has_avx2 = false;
    bool cpu_has_fma = false;
    bool os_saves_ymm_state = false;
    bool avx2_usable() const { return cpu_has_avx2 && os_saves_ymm_state; }
    bool fma_usable() const { return cpu_has_fma && os_saves_ymm_state; }  // os_saves_ymm_state is only set when CPUID reports AVX and OSXSAVE
};
SimdSupport detect_simd_support();

EnvInfo probe_environment();
std::string format_environment(const EnvInfo& info);

}  // namespace convrt::platform
