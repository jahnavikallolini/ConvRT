#include <iostream>

#include "platform/env_probe.h"

int main() {
    const auto info = convrt::platform::probe_environment();
    std::cout << "ConvRT environment probe\n"
              << "------------------------\n"
              << convrt::platform::format_environment(info);
    return 0;
}
