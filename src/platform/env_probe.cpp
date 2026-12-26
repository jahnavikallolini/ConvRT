#include "platform/env_probe.h"

#include <windows.h>
#include <intrin.h>

#include <cstdint>
#include <cstring>
#include <sstream>
#include <vector>

namespace convrt::platform {
namespace {

std::string read_cpu_brand() {
    int regs[4] = {0};
    __cpuid(regs, 0x80000000);
    if (static_cast<unsigned>(regs[0]) < 0x80000004u) return "unknown";
    char brand[49] = {0};
    for (unsigned i = 0; i < 3; ++i) {
        __cpuid(regs, static_cast<int>(0x80000002u + i));
        std::memcpy(brand + i * 16, regs, 16);
    }
    std::string s(brand);
    size_t b = s.find_first_not_of(' ');
    return b == std::string::npos ? "unknown" : s.substr(b);
}

void detect_simd(EnvInfo& e) {
    int r[4] = {0};
    __cpuid(r, 0);
    const int max_leaf = r[0];
    if (max_leaf < 1) return;

    __cpuid(r, 1);
    const bool osxsave = (r[2] >> 27) & 1;  // OS enabled XGETBV
    e.cpu_has_fma = (r[2] >> 12) & 1;
    const bool cpu_avx = (r[2] >> 28) & 1;

    // Only call XGETBV if OSXSAVE is set, otherwise it faults.
    if (osxsave && cpu_avx) {
        const unsigned long long xcr0 = _xgetbv(0);
        e.os_saves_ymm_state = (xcr0 & 0x6) == 0x6;  // bit1 SSE, bit2 AVX
    }
    if (max_leaf >= 7) {
        __cpuidex(r, 7, 0);
        e.cpu_has_avx2 = (r[1] >> 5) & 1;
    }
}

void detect_topology_and_caches(EnvInfo& e) {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationAll, nullptr, &len);
    if (len == 0) return;  // API unavailable: leave fields as unknown
    std::vector<uint8_t> buf(len);
    auto* first = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data());
    if (!GetLogicalProcessorInformationEx(RelationAll, first, &len)) return;

    for (DWORD off = 0; off < len;) {
        auto* p = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
        if (p->Relationship == RelationProcessorCore) {
            ++e.physical_cores;
            for (WORD g = 0; g < p->Processor.GroupCount; ++g)
                e.logical_processors += static_cast<int>(
                    __popcnt64(p->Processor.GroupMask[g].Mask));
        } else if (p->Relationship == RelationCache) {
            const CACHE_RELATIONSHIP& c = p->Cache;
            CacheInfo* slot = nullptr;
            if (c.Level == 1 && (c.Type == CacheData || c.Type == CacheUnified)) slot = &e.l1d;
            else if (c.Level == 2) slot = &e.l2;
            else if (c.Level == 3) slot = &e.l3;
            // Hybrid CPUs (P/E cores) report several sizes; keep the largest.
            if (slot && (!slot->available || c.CacheSize > slot->size_bytes)) {
                slot->available = true;
                slot->size_bytes = c.CacheSize;
            }
        }
        off += p->Size;
    }
}

std::string describe_compiler() {
    std::ostringstream o;
#if defined(_MSC_VER)
    o << "MSVC " << (_MSC_VER / 100) << "." << (_MSC_VER % 100)
      << " (_MSC_FULL_VER " << _MSC_FULL_VER << ")";
#else
    o << "unknown compiler";
#endif
    return o.str();
}

std::string fmt_cache(const CacheInfo& c) {
    if (!c.available) return "unavailable";
    std::ostringstream o;
    if (c.size_bytes >= 1024 * 1024) o << (c.size_bytes / (1024.0 * 1024.0)) << " MiB";
    else o << (c.size_bytes / 1024) << " KiB";
    return o.str();
}

const char* yn(bool b) { return b ? "yes" : "no"; }

std::string fmt_count(int n) { return n > 0 ? std::to_string(n) : "unknown"; }

}  // namespace

SimdSupport detect_simd_support() {
    EnvInfo e;
    detect_simd(e);
    SimdSupport s;
    s.cpu_has_avx2 = e.cpu_has_avx2;
    s.cpu_has_fma = e.cpu_has_fma;
    s.os_saves_ymm_state = e.os_saves_ymm_state;
    return s;
}

EnvInfo probe_environment() {
    EnvInfo e;
    e.cpu_name = read_cpu_brand();
    detect_simd(e);
    detect_topology_and_caches(e);
    e.compiler = describe_compiler();
#ifdef CONVRT_OPENMP_FOUND
    e.openmp_found_by_cmake = true;
#endif
#ifdef _OPENMP
    e.openmp_enabled_in_this_build = true;
#endif
    return e;
}

std::string format_environment(const EnvInfo& e) {
    std::ostringstream o;
    o << "CPU:                  " << e.cpu_name << "\n"
      << "Physical cores:       " << fmt_count(e.physical_cores) << "\n"
      << "Logical processors:   " << fmt_count(e.logical_processors) << "\n"
      << "AVX2 (CPUID):         " << yn(e.cpu_has_avx2) << "\n"
      << "FMA (CPUID):          " << yn(e.cpu_has_fma) << "\n"
      << "OS YMM state support: " << yn(e.os_saves_ymm_state) << "\n"
      << "AVX2 usable:          " << yn(e.avx2_usable()) << "\n"
      << "FMA usable:           " << yn(e.fma_usable()) << "\n"
      << "L1 data cache:        " << fmt_cache(e.l1d) << "\n"
      << "L2 cache:             " << fmt_cache(e.l2) << "\n"
      << "L3 cache:             " << fmt_cache(e.l3) << "\n"
      << "Compiler:             " << e.compiler << "\n"
      << "OpenMP:               "
      << (e.openmp_enabled_in_this_build ? "enabled in this build"
          : e.openmp_found_by_cmake ? "available (not enabled yet)"
                                    : "unavailable")
      << "\n";
    return o.str();
}

}  // namespace convrt::platform
