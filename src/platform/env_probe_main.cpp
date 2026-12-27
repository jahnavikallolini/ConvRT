#include <cstring>
#include <iostream>

#include "platform/cpu_topology.h"
#include "platform/env_probe.h"

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--topology") == 0) {  // Phase 14: per-processor report used to choose thread affinities
        const auto topology = convrt::platform::detect_cpu_topology();
        std::cout << convrt::platform::format_cpu_topology(topology);
        return topology.available ? 0 : 1;
    }
    if (argc != 1) {
        std::cerr << "usage: convrt_env_probe [--topology]\n";
        return 2;
    }
    const auto info = convrt::platform::probe_environment();
    std::cout << "ConvRT environment probe\n"
              << "------------------------\n"
              << convrt::platform::format_environment(info);
    return 0;
}
