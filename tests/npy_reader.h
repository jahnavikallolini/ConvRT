#pragma once
// Minimal .npy reader for the tracked float32 reference tensors (version 1/2 headers, '<f4', C order).
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

struct Npy {
    std::vector<float> data;
    std::vector<unsigned> dims;
};

inline bool read_npy(const std::string& path, Npy& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    char magic[8];
    in.read(magic, 8);
    if (!in || std::memcmp(magic, "\x93NUMPY", 6) != 0) return false;
    unsigned header_len = 0;
    unsigned char lb[4] = {};
    if (magic[6] == 1) {
        in.read(reinterpret_cast<char*>(lb), 2);
        header_len = lb[0] | (lb[1] << 8);
    } else {
        in.read(reinterpret_cast<char*>(lb), 4);
        header_len = lb[0] | (lb[1] << 8) | (lb[2] << 16) | (static_cast<unsigned>(lb[3]) << 24);
    }
    std::string header(header_len, '\0');
    in.read(&header[0], header_len);
    if (!in || header.find("'<f4'") == std::string::npos || header.find("False") == std::string::npos) return false;
    const size_t lp = header.find('(', header.find("shape")), rp = header.find(')', lp);
    if (lp == std::string::npos || rp == std::string::npos) return false;
    out.dims.clear();
    size_t count = 1;
    for (size_t i = lp + 1; i < rp;) {
        if (header[i] >= '0' && header[i] <= '9') {
            unsigned d = 0;
            while (i < rp && header[i] >= '0' && header[i] <= '9') d = d * 10 + static_cast<unsigned>(header[i++] - '0');
            out.dims.push_back(d);
            count *= d;
        } else {
            ++i;
        }
    }
    out.data.assign(count, 0.0f);
    in.read(reinterpret_cast<char*>(out.data.data()), static_cast<std::streamsize>(count * sizeof(float)));
    return static_cast<size_t>(in.gcount()) == count * sizeof(float);
}
