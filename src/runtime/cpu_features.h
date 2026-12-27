#pragma once
// Runtime CPU capability gate for the optional AVX2 backend (Phase 8). Portable code only: nothing here executes an AVX2
// instruction. Detection (CPUID: AVX2; OSXSAVE then XGETBV: the OS saves XMM and YMM state) lives in platform/env_probe.cpp.
namespace convrt::runtime {

// True when the CPU reports AVX2 and the OS has enabled YMM state. Detected once; a test override can only turn support OFF.
bool avx2_supported() noexcept;

// Phase 12. True when the CPU reports AVX2 and FMA3 (CPUID leaf 1 ECX bit 12) and the OS has enabled YMM state: the condition for calling gemm_fma.cpp.
// Implies avx2_supported().
bool fma_supported() noexcept;

// Test hook: while an instance exists, avx2_supported() reports false, simulating a machine without AVX2. It cannot make an
// unsupported machine look supported. Not thread-safe with respect to concurrent inference; use it from single-threaded tests.
class ScopedAvx2Disable {
public:
    ScopedAvx2Disable() noexcept;
    ~ScopedAvx2Disable();
    ScopedAvx2Disable(const ScopedAvx2Disable&) = delete;
    ScopedAvx2Disable& operator=(const ScopedAvx2Disable&) = delete;
};

// Same for fma_supported() only: simulates a CPU with AVX2 but without FMA (avx2_supported() is unaffected).
class ScopedFmaDisable {
public:
    ScopedFmaDisable() noexcept;
    ~ScopedFmaDisable();
    ScopedFmaDisable(const ScopedFmaDisable&) = delete;
    ScopedFmaDisable& operator=(const ScopedFmaDisable&) = delete;
};

}  // namespace convrt::runtime
