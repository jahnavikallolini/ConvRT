#include "model/load_error.h"

#include <utility>

namespace convrt::model {

const char* to_string(ErrorCode code) noexcept {
    switch (code) {
        case ErrorCode::None: return "None";
        case ErrorCode::Io: return "Io";
        case ErrorCode::Corrupt: return "Corrupt";
        case ErrorCode::UnsupportedVersion: return "UnsupportedVersion";
        case ErrorCode::UnsupportedFeature: return "UnsupportedFeature";
        case ErrorCode::UnsupportedModel: return "UnsupportedModel";
        case ErrorCode::ChecksumMissing: return "ChecksumMissing";
        case ErrorCode::ChecksumMismatch: return "ChecksumMismatch";
        case ErrorCode::OutOfMemory: return "OutOfMemory";
    }
    return "Unknown";
}

std::string LoadError::describe() const {
    std::string s = "[";
    s += to_string(code);
    if (!check.empty()) { s += "/"; s += check; }
    s += "] ";
    if (!location.empty()) { s += location; s += ": "; }
    s += message;
    return s;
}

void fail(ErrorCode code, std::string check, std::string location, std::string message) {
    throw LoadError{code, std::move(check), std::move(location), std::move(message)};
}

}  // namespace convrt::model
