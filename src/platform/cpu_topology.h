#pragma once
// CPU topology detection and thread affinity (Phase 14). Windows-specific code lives in cpu_topology.cpp. Knows nothing about the runtime.
//
// Everything is reported by the operating system at run time (GetLogicalProcessorInformationEx); nothing is inferred from processor numbers or from
// the CPU's name. What Windows does not report is left at "unknown" and listed in CpuTopology::notes.
#include <cstdint>
#include <string>
#include <vector>

namespace convrt::platform {

struct ProcessorId {
    std::uint16_t group = 0;   // Windows processor group
    std::uint8_t number = 0;   // index inside the group
    bool operator==(const ProcessorId& o) const noexcept { return group == o.group && number == o.number; }
};

struct LogicalProcessor {
    ProcessorId id;
    int core = -1;              // index of the physical core (order of the OS report)
    int smt_index = 0;          // 0 for the first logical processor of its core, 1 for its SMT sibling, ...
    int efficiency_class = 0;   // PROCESSOR_RELATIONSHIP::EfficiencyClass: a higher value is a faster, less power-efficient core
    int numa_node = -1;         // -1: not reported
    bool allowed = true;        // false: excluded by the process affinity mask
};

struct CpuTopology {
    bool available = false;                   // false: the OS query failed; `processors` is empty
    std::vector<LogicalProcessor> processors;
    int physical_cores = 0;
    int groups = 0;
    int numa_nodes = 0;                       // 0: not reported
    std::vector<int> efficiency_classes;      // distinct values, ascending
    std::vector<std::string> notes;           // what could not be determined
    bool hybrid() const noexcept { return efficiency_classes.size() > 1; }
};

CpuTopology detect_cpu_topology();
std::string format_cpu_topology(const CpuTopology& t);

// Default: threads are not pinned; the OS schedules them. The others pin worker i to the i-th selected logical processor.
//   Performance  the cores of the highest efficiency class          (needs a CPU with more than one class)
//   Efficiency   the cores of all lower classes                     (same)
//   Mixed        every core                                         (same)
//   Explicit     the processors of `mask` in processor group `group`
enum class CoreAffinity { Default, Performance, Efficiency, Mixed, Explicit };
const char* to_string(CoreAffinity a) noexcept;  // default, pcores, ecores, mixed, mask

struct AffinityRequest {
    CoreAffinity strategy = CoreAffinity::Default;
    std::uint16_t group = 0;   // Explicit only
    std::uint64_t mask = 0;    // Explicit only
};

enum class AffinityError { None, InvalidRequest, NotSupported };  // NotSupported: this machine cannot provide what was asked for

// Pure function of its arguments. On success `out` holds exactly `workers` distinct processors (empty for Default), one per physical core first (higher
// efficiency classes first), SMT siblings only after every selected core has a thread. Never oversubscribes: more workers than selected processors is an error.
AffinityError select_processors(const CpuTopology& t, const AffinityRequest& request, unsigned workers, std::vector<ProcessorId>& out, std::string& why);

// Pins the calling thread to one logical processor and reads the setting back. `error` receives the Windows error code. No allocation.
bool pin_current_thread(ProcessorId id, unsigned long& error) noexcept;

// Pins the calling thread for the lifetime of the object and restores its previous affinity afterwards.
class ScopedThreadAffinity {
public:
    ScopedThreadAffinity() noexcept = default;
    ~ScopedThreadAffinity() { restore(); }
    ScopedThreadAffinity(const ScopedThreadAffinity&) = delete;
    ScopedThreadAffinity& operator=(const ScopedThreadAffinity&) = delete;
    bool pin(ProcessorId id, unsigned long& error) noexcept;
    void restore() noexcept;

private:
    bool active_ = false;
    std::uint64_t old_mask_ = 0;
    std::uint16_t old_group_ = 0;
};

}  // namespace convrt::platform
