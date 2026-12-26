#pragma once
// CRC-32 (IEEE 802.3, reflected, polynomial 0xEDB88320; identical to zlib.crc32).
#include <cstddef>
#include <cstdint>

namespace convrt::model {

constexpr std::uint32_t kCrc32Init = 0xFFFFFFFFu;
// Streaming update on a raw state (start from kCrc32Init, finish with crc32_final).
std::uint32_t crc32_update(std::uint32_t state, const std::uint8_t* data, std::size_t size) noexcept;
inline std::uint32_t crc32_final(std::uint32_t state) noexcept { return state ^ 0xFFFFFFFFu; }
// One-shot.
std::uint32_t crc32(const std::uint8_t* data, std::size_t size) noexcept;

}  // namespace convrt::model
