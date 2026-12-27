#include "platform/cpu_topology.h"

#include <windows.h>

#include <algorithm>
#include <cstdio>
#include <sstream>
#include <tuple>

namespace convrt::platform {

namespace {
LogicalProcessor* find(CpuTopology& t, WORD group, int number) {
    for (LogicalProcessor& p : t.processors)
        if (p.id.group == group && p.id.number == number) return &p;
    return nullptr;
}

void add_core(CpuTopology& t, const PROCESSOR_RELATIONSHIP& r) {
    const int core = t.physical_cores++;
    int smt = 0;
    for (WORD g = 0; g < r.GroupCount; ++g) {
        for (int n = 0; n < 64; ++n) {
            if (!((r.GroupMask[g].Mask >> n) & 1)) continue;
            LogicalProcessor p;
            p.id = ProcessorId{r.GroupMask[g].Group, static_cast<std::uint8_t>(n)};
            p.core = core;
            p.smt_index = smt++;
            p.efficiency_class = r.EfficiencyClass;
            t.processors.push_back(p);
        }
    }
}

void add_numa(CpuTopology& t, const NUMA_NODE_RELATIONSHIP& r) {
    // GroupCount is 0 in the reports of older systems, where only the single GroupMask is defined.
    const WORD count = r.GroupCount == 0 ? WORD{1} : r.GroupCount;
    for (WORD g = 0; g < count; ++g) {
        const GROUP_AFFINITY& a = r.GroupCount == 0 ? r.GroupMask : r.GroupMasks[g];
        for (int n = 0; n < 64; ++n) {
            if (!((a.Mask >> n) & 1)) continue;
            if (LogicalProcessor* p = find(t, a.Group, n)) p->numa_node = static_cast<int>(r.NodeNumber);
        }
    }
    ++t.numa_nodes;
}
}  // namespace

CpuTopology detect_cpu_topology() {
    CpuTopology t;
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationAll, nullptr, &len);
    std::vector<std::uint8_t> buf(len);
    auto* first = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data());
    if (len == 0 || !GetLogicalProcessorInformationEx(RelationAll, first, &len)) {
        t.notes.push_back("GetLogicalProcessorInformationEx failed: no topology information");
        return t;
    }
    const auto each = [&](LOGICAL_PROCESSOR_RELATIONSHIP a, LOGICAL_PROCESSOR_RELATIONSHIP b, auto&& f) {
        for (DWORD off = 0; off < len;) {
            const auto* r = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
            if (r->Relationship == a || r->Relationship == b) f(*r);
            off += r->Size;
        }
    };
    each(RelationProcessorCore, RelationProcessorCore, [&](const auto& r) { add_core(t, r.Processor); });
    each(RelationNumaNode, RelationNumaNodeEx, [&](const auto& r) { add_numa(t, r.NumaNode); });
    if (t.processors.empty()) {
        t.notes.push_back("the OS reported no processor cores");
        return t;
    }
    for (const LogicalProcessor& p : t.processors) {
        t.efficiency_classes.push_back(p.efficiency_class);
        t.groups = std::max(t.groups, p.id.group + 1);
    }
    std::sort(t.efficiency_classes.begin(), t.efficiency_classes.end());
    t.efficiency_classes.erase(std::unique(t.efficiency_classes.begin(), t.efficiency_classes.end()), t.efficiency_classes.end());
    if (!t.hybrid()) t.notes.push_back("one efficiency class only: either all cores are equal or this Windows version does not report the difference");
    if (t.numa_nodes == 0) t.notes.push_back("no NUMA information reported");

    DWORD_PTR process = 0, system = 0;
    USHORT group_count = 1, group = 0;
    if (t.groups == 1 && GetProcessAffinityMask(GetCurrentProcess(), &process, &system) && process != 0) {
        for (LogicalProcessor& p : t.processors) p.allowed = ((process >> p.id.number) & 1) != 0;
    } else if (GetProcessGroupAffinity(GetCurrentProcess(), &group_count, &group) && group_count == 1 && GetProcessAffinityMask(GetCurrentProcess(), &process, &system) && process != 0) {
        for (LogicalProcessor& p : t.processors) p.allowed = p.id.group == group && ((process >> p.id.number) & 1) != 0;
    } else {
        t.notes.push_back("the process affinity mask is not available (several processor groups): every processor is assumed to be allowed");
    }
    t.available = true;
    return t;
}

const char* to_string(CoreAffinity a) noexcept {
    switch (a) {
        case CoreAffinity::Default: return "default";
        case CoreAffinity::Performance: return "pcores";
        case CoreAffinity::Efficiency: return "ecores";
        case CoreAffinity::Mixed: return "mixed";
        case CoreAffinity::Explicit: return "mask";
    }
    return "unknown";
}

std::string format_cpu_topology(const CpuTopology& t) {
    std::ostringstream o;
    if (t.available) {
        o << "Logical processors: " << t.processors.size() << " on " << t.physical_cores << " physical cores, " << t.groups << " processor group(s), " << t.numa_nodes << " NUMA node(s)\n"
          << "Efficiency classes: " << t.efficiency_classes.size() << (t.hybrid() ? " (hybrid; the highest class is used as performance cores)" : "") << "\n";
        for (auto c = t.efficiency_classes.rbegin(); c != t.efficiency_classes.rend(); ++c) {
            int cores = 0, logical = 0;
            for (const LogicalProcessor& p : t.processors) {
                if (p.efficiency_class != *c) continue;
                ++logical;
                cores += p.smt_index == 0;
            }
            o << "  class " << *c << ": " << cores << " cores, " << logical << " logical processors\n";
        }
        o << "group  cpu  core  smt  class  numa  allowed\n";
        for (const LogicalProcessor& p : t.processors) {
            char line[96];
            std::snprintf(line, sizeof line, "%5d %4d %5d %4d %6d %5d  %s\n", p.id.group, p.id.number, p.core, p.smt_index, p.efficiency_class, p.numa_node, p.allowed ? "yes" : "no");
            o << line;
        }
    }
    for (const std::string& n : t.notes) o << "note: " << n << "\n";
    return o.str();
}

AffinityError select_processors(const CpuTopology& t, const AffinityRequest& rq, unsigned workers, std::vector<ProcessorId>& out, std::string& why) {
    const auto fail = [&](AffinityError e, std::string text) {
        why = std::move(text);
        return e;
    };
    out.clear();
    if (workers == 0) return fail(AffinityError::InvalidRequest, "at least one worker is needed");
    if (rq.strategy != CoreAffinity::Explicit && (rq.mask != 0 || rq.group != 0)) return fail(AffinityError::InvalidRequest, "a processor mask needs the explicit affinity strategy");
    if (rq.strategy == CoreAffinity::Default) return AffinityError::None;
    if (rq.strategy < CoreAffinity::Default || rq.strategy > CoreAffinity::Explicit) return fail(AffinityError::InvalidRequest, "unknown affinity strategy");
    if (!t.available || t.processors.empty()) return fail(AffinityError::NotSupported, "the CPU topology is unknown on this system");
    const bool by_class = rq.strategy != CoreAffinity::Explicit;
    if (by_class && !t.hybrid()) return fail(AffinityError::NotSupported, std::string("affinity '") + to_string(rq.strategy) + "' needs a CPU with several efficiency classes, and only one is reported");
    if (!by_class && rq.mask == 0) return fail(AffinityError::InvalidRequest, "the processor mask is empty");
    const int top = by_class ? t.efficiency_classes.back() : 0;
    std::uint64_t found = 0;
    std::vector<LogicalProcessor> chosen;
    for (const LogicalProcessor& p : t.processors) {
        bool take = true;
        if (rq.strategy == CoreAffinity::Performance) take = p.efficiency_class == top;
        else if (rq.strategy == CoreAffinity::Efficiency) take = p.efficiency_class != top;
        else if (!by_class) take = p.id.group == rq.group && ((rq.mask >> p.id.number) & 1) != 0;
        if (!take) continue;
        if (!by_class) {
            if (!p.allowed) return fail(AffinityError::NotSupported, "processor " + std::to_string(p.id.number) + " is excluded by the process affinity mask");
            found |= std::uint64_t{1} << p.id.number;
        }
        if (p.allowed) chosen.push_back(p);
    }
    if (!by_class && found != rq.mask) return fail(AffinityError::InvalidRequest, "the mask names processors that do not exist in group " + std::to_string(rq.group));
    // SMT rank among the CHOSEN processors: if only the second sibling of a core was selected, it is that core's first thread.
    for (std::size_t i = 0; i < chosen.size(); ++i) {
        chosen[i].smt_index = 0;
        for (std::size_t j = 0; j < i; ++j) chosen[i].smt_index += chosen[j].core == chosen[i].core;
    }
    std::stable_sort(chosen.begin(), chosen.end(), [](const LogicalProcessor& a, const LogicalProcessor& b) {
        return std::make_tuple(a.smt_index, -a.efficiency_class) < std::make_tuple(b.smt_index, -b.efficiency_class);
    });
    if (workers > chosen.size()) {
        return fail(chosen.empty() ? AffinityError::NotSupported : AffinityError::InvalidRequest,
                    std::to_string(workers) + " workers requested, but affinity '" + to_string(rq.strategy) + "' selects only " + std::to_string(chosen.size()) + " logical processors");
    }
    for (unsigned i = 0; i < workers; ++i) out.push_back(chosen[i].id);
    return AffinityError::None;
}

namespace {
bool pin(ProcessorId id, GROUP_AFFINITY* previous, unsigned long& error) noexcept {
    error = 0;
    if (id.number >= 64) {
        error = ERROR_INVALID_PARAMETER;
        return false;
    }
    GROUP_AFFINITY want{}, old{}, now{};
    want.Group = id.group;
    want.Mask = KAFFINITY{1} << id.number;
    if (!SetThreadGroupAffinity(GetCurrentThread(), &want, &old)) {
        error = GetLastError();
        return false;
    }
    if (!GetThreadGroupAffinity(GetCurrentThread(), &now) || now.Group != want.Group || now.Mask != want.Mask) {
        error = GetLastError();
        SetThreadGroupAffinity(GetCurrentThread(), &old, nullptr);
        return false;
    }
    if (previous != nullptr) *previous = old;
    return true;
}
}  // namespace

bool pin_current_thread(ProcessorId id, unsigned long& error) noexcept { return pin(id, nullptr, error); }

bool ScopedThreadAffinity::pin(ProcessorId id, unsigned long& error) noexcept {
    GROUP_AFFINITY old{};
    if (!platform::pin(id, &old, error)) return false;
    if (!active_) {  // a second pin() keeps the affinity from before the first one
        old_mask_ = old.Mask;
        old_group_ = old.Group;
        active_ = true;
    }
    return true;
}

void ScopedThreadAffinity::restore() noexcept {
    if (!active_) return;
    GROUP_AFFINITY old{};
    old.Mask = static_cast<KAFFINITY>(old_mask_);
    old.Group = old_group_;
    SetThreadGroupAffinity(GetCurrentThread(), &old, nullptr);
    active_ = false;
}

}  // namespace convrt::platform
