#include "benchmark_support.h"

#include <cstdlib>
#include <cerrno>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <map>

#include <windows.h>
#include <bcrypt.h>
#include <psapi.h>

namespace convrt::bench {

// ---------------------------------------------------------------- statistics
double percentile_sorted(const std::vector<double>& sorted, double q) {
    const std::size_t n = sorted.size();
    // nearest rank: ceil(q*n), 1-based, clamped. The small epsilon keeps q*n values that are integers in exact
    // arithmetic (0.9*10) from being pushed up by representation error.
    std::size_t rank = static_cast<std::size_t>(std::ceil(q * static_cast<double>(n) - 1e-9));
    rank = std::min(std::max<std::size_t>(rank, 1), n);
    return sorted[rank - 1];
}

bool compute_stats(const std::vector<double>& samples, Stats& out, std::string& error) {
    if (samples.empty()) {
        error = "cannot compute statistics of an empty sample";
        return false;
    }
    for (double v : samples) {
        if (!std::isfinite(v) || v < 0) {
            error = "samples must be finite and non-negative";
            return false;
        }
    }
    std::vector<double> s = samples;
    std::sort(s.begin(), s.end());
    Stats st;
    st.count = s.size();
    st.min = s.front();
    st.max = s.back();
    double sum = 0;
    for (double v : s) sum += v;
    st.mean = sum / static_cast<double>(s.size());
    const std::size_t n = s.size();
    st.median = (n % 2 == 1) ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
    if (n > 1) {
        double acc = 0;
        for (double v : s) acc += (v - st.mean) * (v - st.mean);
        st.stddev = std::sqrt(acc / static_cast<double>(n - 1));
    }
    st.p90_valid = n >= 10;
    st.p95_valid = n >= 20;
    st.p99_valid = n >= 100;
    st.p90 = st.p90_valid ? percentile_sorted(s, 0.90) : st.max;
    st.p95 = st.p95_valid ? percentile_sorted(s, 0.95) : st.max;
    st.p99 = st.p99_valid ? percentile_sorted(s, 0.99) : st.max;
    out = st;
    return true;
}

// ---------------------------------------------------------------- configuration
namespace {
bool parse_u64(const std::string& text, std::uint64_t max, std::uint64_t& out) {
    if (text.empty() || text.size() > 20) return false;
    std::uint64_t v = 0;
    for (char c : text) {
        if (c < '0' || c > '9') return false;
        const std::uint64_t d = static_cast<std::uint64_t>(c - '0');
        if (v > (UINT64_MAX - d) / 10) return false;
        v = v * 10 + d;
    }
    if (v > max) return false;
    out = v;
    return true;
}
constexpr std::uint64_t kMaxCount = 1000000;
}  // namespace

bool parse_args(int argc, const char* const* argv, Config& out, std::string& error) {
    Config c;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            c.help = true;
            continue;
        }
        if (a == "--print-memory-plan") {
            c.print_memory_plan = true;
            continue;
        }
        const bool known = a == "--model" || a == "--warmup" || a == "--iterations" || a == "--repetitions" || a == "--profile-iterations" ||
                           a == "--seed" || a == "--output" || a == "--conv" || a == "--gemm" || a == "--tile" || a == "--im2col" || a == "--maxpool" || a == "--panel" || a == "--memory" ||
                           a == "--threads" || a == "--affinity" || a == "--schedule";
        if (!known) {
            error = "unknown option '" + a + "'";
            return false;
        }
        if (i + 1 >= argc) {
            error = "option " + a + " needs a value";
            return false;
        }
        const std::string v = argv[++i];
        if (a == "--model" || a == "--output") {
            if (v.empty()) {
                error = "option " + a + " needs a non-empty path";
                return false;
            }
            (a == "--model" ? c.model_path : c.output_path) = v;
            continue;
        }
        if (a == "--conv") {
            if (v != "direct" && v != "im2col" && v != "fused") {
                error = "invalid value '" + v + "' for --conv (expected direct, im2col or fused)";
                return false;
            }
            c.conv_backend = v;
            continue;
        }
        if (a == "--gemm") {
            if (v != "rowaxpy" && v != "blocked" && v != "packed" && v != "avx2" && v != "avx2fma" && v != "avx2packed" && v != "avx2packedfma") {
                error = "invalid value '" + v + "' for --gemm (expected rowaxpy, blocked, packed, avx2, avx2fma, avx2packed or avx2packedfma)";
                return false;
            }
            c.gemm_backend = v;
            continue;
        }
        if (a == "--im2col") {
            if (v != "reference" && v != "optimised") {
                error = "invalid value '" + v + "' for --im2col (expected reference or optimised)";
                return false;
            }
            c.im2col_kernel = v;
            continue;
        }
        if (a == "--maxpool") {
            if (v != "reference" && v != "optimised" && v != "avx2") {
                error = "invalid value '" + v + "' for --maxpool (expected reference, optimised or avx2)";
                return false;
            }
            c.maxpool_kernel = v;
            continue;
        }
        if (a == "--memory") {
            if (v != "separate" && v != "planned") {
                error = "invalid value '" + v + "' for --memory (expected separate or planned)";
                return false;
            }
            c.memory = v;
            continue;
        }
        if (a == "--threads") {
            std::uint64_t t = 0;
            if (!parse_u64(v, 64, t) || t == 0) {
                error = "invalid value '" + v + "' for --threads (expected 1 to 64)";
                return false;
            }
            c.threads = static_cast<std::uint32_t>(t);
            continue;
        }
        if (a == "--affinity") {
            c.affinity_mask = 0;
            bool good = v == "default" || v == "pcores" || v == "ecores" || v == "mixed";
            if (v.rfind("mask:", 0) == 0 && v.size() > 5 && v[5] >= '0' && v[5] <= '9') {
                char* end = nullptr;
                errno = 0;
                c.affinity_mask = std::strtoull(v.c_str() + 5, &end, 0);
                good = *end == 0 && errno == 0 && c.affinity_mask != 0;
            }
            if (!good) {
                error = "invalid value '" + v + "' for --affinity (expected default, pcores, ecores, mixed or mask:N with a non-zero processor mask)";
                return false;
            }
            c.affinity = v;
            continue;
        }
        if (a == "--schedule") {
            if (v != "static" && v != "roundrobin" && v != "dynamic") {
                error = "invalid value '" + v + "' for --schedule (expected static, roundrobin or dynamic)";
                return false;
            }
            c.schedule = v;
            continue;
        }
        if (a == "--panel") {  // BN,BK of the fused convolution's panel
            std::uint64_t t[2] = {0, 0};
            std::size_t pos = 0;
            bool good = true;
            for (int f = 0; f < 2 && good; ++f) {
                const std::size_t end = v.find(',', pos);
                const std::string part = v.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
                good = parse_u64(part, UINT32_MAX, t[f]) && t[f] >= 1 && (f == 1 ? end == std::string::npos : end != std::string::npos);
                pos = end == std::string::npos ? v.size() : end + 1;
            }
            if (!good) {
                error = "invalid value '" + v + "' for --panel (expected BN,BK, both >= 1, e.g. 128,512)";
                return false;
            }
            c.panel_set = true;
            c.panel_bn = static_cast<std::uint32_t>(t[0]);
            c.panel_bk = static_cast<std::uint32_t>(t[1]);
            continue;
        }
        if (a == "--tile") {  // BM,BN,BK,NR
            std::uint64_t t[4] = {0, 0, 0, 0};
            std::size_t pos = 0;
            bool good = true;
            for (int f = 0; f < 4 && good; ++f) {
                const std::size_t end = v.find(',', pos);
                const std::string part = v.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
                good = parse_u64(part, UINT32_MAX, t[f]) && (f == 3 ? end == std::string::npos : end != std::string::npos);
                pos = end == std::string::npos ? v.size() : end + 1;
            }
            if (!good) {
                error = "invalid value '" + v + "' for --tile (expected BM,BN,BK,NR, e.g. 3,128,512,16)";
                return false;
            }
            c.tile_set = true;
            c.tile_bm = static_cast<std::uint32_t>(t[0]);
            c.tile_bn = static_cast<std::uint32_t>(t[1]);
            c.tile_bk = static_cast<std::uint32_t>(t[2]);
            c.tile_nr = static_cast<std::uint32_t>(t[3]);
            continue;
        }
        std::uint64_t n = 0;
        if (!parse_u64(v, a == "--seed" ? UINT64_MAX : kMaxCount, n)) {
            error = "invalid value '" + v + "' for " + a + " (expected a non-negative integer" + (a == "--seed" ? ")" : " up to 1000000)");
            return false;
        }
        if (a == "--seed") c.seed = n;
        else if (a == "--warmup") c.warmup = static_cast<std::uint32_t>(n);
        else if (a == "--profile-iterations") c.profile_iterations = static_cast<std::uint32_t>(n);
        else if (n == 0) {
            error = a + " must be at least 1";
            return false;
        } else if (a == "--iterations") c.iterations = static_cast<std::uint32_t>(n);
        else c.repetitions = static_cast<std::uint32_t>(n);
    }
    if (c.gemm_backend != "rowaxpy" && c.conv_backend == "direct") {
        error = "--gemm " + c.gemm_backend + " requires --conv im2col or --conv fused";
        return false;
    }
    if (c.conv_backend == "fused" && c.gemm_backend == "rowaxpy") {
        error = "--conv fused requires --gemm blocked, packed or avx2 (rowaxpy has no panel form)";
        return false;
    }
    if (c.threads > 1 && c.conv_backend == "direct") {
        error = "--threads " + std::to_string(c.threads) + " requires --conv im2col or --conv fused";
        return false;
    }
    if (c.panel_set && c.conv_backend != "fused") {
        error = "--panel requires --conv fused";
        return false;
    }
    if (c.im2col_kernel != "reference" && c.conv_backend != "im2col") {
        error = "--im2col " + c.im2col_kernel + " requires --conv im2col";
        return false;
    }
    if (c.tile_set && c.gemm_backend == "rowaxpy") {
        error = "--tile requires --gemm blocked, packed or avx2";
        return false;
    }
    if (c.print_memory_plan && c.memory != "planned") {
        error = "--print-memory-plan needs --memory planned";
        return false;
    }
    out = c;
    return true;
}

std::string usage() {
    return "usage: convrt_benchmark [options]\n"
           "  --model <path>            .cvrt model (default artifacts/model/resnet18.cvrt)\n"
           "  --warmup <n>              warm-up runs per repetition, excluded from statistics (default 2, 0 allowed)\n"
           "  --iterations <n>          measured runs per repetition, >= 1 (default 10)\n"
           "  --repetitions <n>         independent repetitions, each with a fresh Model and Executor, >= 1 (default 3)\n"
           "  --profile-iterations <n>  separate profiled runs per repetition, 0 skips profiling (default 3)\n"
           "  --seed <n>                input seed (default 0)\n"
           "  --conv <direct|im2col|fused>  convolution backend (default direct); fused = im2col built panel by panel inside the blocked GEMM (needs --gemm blocked, packed or avx2)\n"
           "  --panel <BN,BK>           panel size of --conv fused (default 128,256)\n"
           "  --gemm <rowaxpy|blocked|packed|avx2>  GEMM inside the im2col backend (default rowaxpy = Phase 6; the others need --conv im2col; avx2 needs AVX2 hardware and nr 8 or 16)\n"
           "         avx2fma|avx2packed|avx2packedfma  Phase 12 variants of avx2: fused multiply-add (last bits differ), packed weights, both\n"
           "  --tile <BM,BN,BK,NR>      tile sizes for --gemm blocked/packed (NR 0, 8 or 16; default 3,128,512,16)\n"
           "  --im2col <reference|optimised>  routine that builds the im2col matrix (default reference; needs --conv im2col)\n"
           "  --maxpool <reference|optimised|avx2>  MaxPool kernel (default reference = the original; avx2 needs AVX2 hardware; any --conv)\n"
           "  --memory <separate|planned>  intermediate tensors: one buffer each (default) or one arena with reuse (any --conv)\n"
           "  --threads <N>             threads per inference, 1 to 64 (default 1; more than one needs --conv im2col or fused)\n"
           "  --affinity <default|pcores|ecores|mixed|mask:N>  pin the threads to cores of the detected topology (default: not pinned)\n"
           "  --schedule <static|roundrobin|dynamic>  how GEMM tiles are distributed over the threads (default static)\n"
           "  --print-memory-plan       print offsets and lifetimes of the arena (needs --memory planned)\n"
           "  --output <path>           write the JSON report here\n"
           "  --help\n";
}

// ---------------------------------------------------------------- JSON
std::string json_escape(const std::string& s) {
    std::string r;
    r.reserve(s.size() + 2);
    for (unsigned char c : s) {
        switch (c) {
            case '"': r += "\\\""; break;
            case '\\': r += "\\\\"; break;
            case '\b': r += "\\b"; break;
            case '\f': r += "\\f"; break;
            case '\n': r += "\\n"; break;
            case '\r': r += "\\r"; break;
            case '\t': r += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    r += buf;
                } else {
                    r += static_cast<char>(c);  // UTF-8 bytes pass through unchanged
                }
        }
    }
    return r;
}

void JsonWriter::before_value() {
    if (after_key_) {
        after_key_ = false;
        return;
    }
    if (!stack_.empty()) {
        if (!first_.back()) out_ += ',';
        first_.back() = false;
    }
}
void JsonWriter::begin_object() { before_value(); out_ += '{'; stack_.push_back('{'); first_.push_back(true); }
void JsonWriter::end_object() { out_ += '}'; stack_.pop_back(); first_.pop_back(); }
void JsonWriter::begin_array() { before_value(); out_ += '['; stack_.push_back('['); first_.push_back(true); }
void JsonWriter::end_array() { out_ += ']'; stack_.pop_back(); first_.pop_back(); }
void JsonWriter::key(const std::string& k) {
    if (!first_.back()) out_ += ',';
    first_.back() = false;
    out_ += '"' + json_escape(k) + "\":";
    after_key_ = true;
}
void JsonWriter::value(const std::string& s) { before_value(); out_ += '"' + json_escape(s) + '"'; }
void JsonWriter::value(double d) {
    before_value();
    if (!std::isfinite(d)) {
        out_ += "null";
        return;
    }
    char buf[40];
    std::snprintf(buf, sizeof buf, "%.12g", d);
    out_ += buf;
}
void JsonWriter::value(std::uint64_t u) { before_value(); out_ += std::to_string(u); }
void JsonWriter::value(std::int64_t i) { before_value(); out_ += std::to_string(i); }
void JsonWriter::value(bool b) { before_value(); out_ += b ? "true" : "false"; }
void JsonWriter::null() { before_value(); out_ += "null"; }

// ---------------------------------------------------------------- profile aggregation
bool ProfileAccumulator::add(const std::vector<std::uint64_t>& node_ns) {
    if (node_ns.size() != sum_.size()) return false;
    for (std::size_t i = 0; i < node_ns.size(); ++i) {
        sum_[i] += node_ns[i];
        min_[i] = std::min(min_[i], node_ns[i]);
        max_[i] = std::max(max_[i], node_ns[i]);
    }
    ++runs_;
    return true;
}
double ProfileAccumulator::total_mean_ns() const {
    double t = 0;
    for (std::size_t i = 0; i < sum_.size(); ++i) t += mean_ns(i);
    return t;
}

std::vector<OpTotals> aggregate_by_op(const ProfileAccumulator& acc, const std::vector<std::string>& op_names) {
    std::map<std::string, OpTotals> by;
    const std::size_t n = std::min(acc.nodes(), op_names.size());
    for (std::size_t i = 0; i < n; ++i) {
        OpTotals& t = by[op_names[i]];
        t.op = op_names[i];
        ++t.nodes;
        t.total_ns += acc.mean_ns(i);
    }
    const double total = acc.total_mean_ns();
    std::vector<OpTotals> r;
    for (auto& kv : by) {
        OpTotals t = kv.second;
        t.mean_node_ns = t.nodes ? t.total_ns / static_cast<double>(t.nodes) : 0.0;
        t.percent = total > 0 ? 100.0 * t.total_ns / total : 0.0;
        r.push_back(t);
    }
    std::stable_sort(r.begin(), r.end(), [](const OpTotals& a, const OpTotals& b) { return a.total_ns > b.total_ns; });
    return r;
}

// ---------------------------------------------------------------- hashing
namespace {
struct Sha256 {
    BCRYPT_ALG_HANDLE alg = nullptr;
    BCRYPT_HASH_HANDLE h = nullptr;
    bool ok = false;
    Sha256() {
        ok = BCRYPT_SUCCESS(BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0)) &&
             BCRYPT_SUCCESS(BCryptCreateHash(alg, &h, nullptr, 0, nullptr, 0, 0));
    }
    ~Sha256() {
        if (h) BCryptDestroyHash(h);
        if (alg) BCryptCloseAlgorithmProvider(alg, 0);
    }
    bool update(const unsigned char* p, std::size_t n) {
        while (n > 0) {
            const ULONG chunk = static_cast<ULONG>(std::min<std::size_t>(n, 1u << 30));
            if (!BCRYPT_SUCCESS(BCryptHashData(h, const_cast<PUCHAR>(p), chunk, 0))) return false;
            p += chunk;
            n -= chunk;
        }
        return true;
    }
    std::string finish() {
        unsigned char d[32];
        if (!BCRYPT_SUCCESS(BCryptFinishHash(h, d, sizeof d, 0))) return {};
        char hex[65];
        for (int i = 0; i < 32; ++i) std::snprintf(hex + 2 * i, 3, "%02x", d[i]);
        return std::string(hex, 64);
    }
};
}  // namespace

std::string sha256_hex(const void* data, std::size_t size) {
    Sha256 s;
    if (!s.ok || !s.update(static_cast<const unsigned char*>(data), size)) return {};
    return s.finish();
}

std::string sha256_file_hex(const std::string& path, std::uint64_t& size) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    Sha256 s;
    if (!s.ok) return {};
    std::vector<char> buf(1 << 20);
    size = 0;
    while (f) {
        f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const std::streamsize got = f.gcount();
        if (got > 0) {
            if (!s.update(reinterpret_cast<const unsigned char*>(buf.data()), static_cast<std::size_t>(got))) return {};
            size += static_cast<std::uint64_t>(got);
        }
    }
    if (f.bad()) return {};
    return s.finish();
}

std::string fnv1a64_hex(const float* data, std::size_t count) {
    std::uint64_t h = 14695981039346656037ull;
    const unsigned char* p = reinterpret_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < count * sizeof(float); ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    char buf[17];
    std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(h));
    return buf;
}

std::vector<float> make_input(std::size_t count, std::uint64_t seed) {
    std::vector<float> v(count);
    std::uint64_t x = seed;
    for (std::size_t i = 0; i < count; ++i) {
        x += 0x9E3779B97F4A7C15ull;  // splitmix64
        std::uint64_t z = x;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        v[i] = static_cast<float>(static_cast<double>(z >> 40) / 8388608.0 - 1.0);  // 24 bits -> [-1, 1)
    }
    return v;
}

// ---------------------------------------------------------------- environment
ProcessMemory query_process_memory() {
    ProcessMemory m;
    PROCESS_MEMORY_COUNTERS_EX c{};
    c.cb = sizeof c;
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&c), sizeof c)) {
        m.ok = true;
        m.working_set = c.WorkingSetSize;
        m.peak_working_set = c.PeakWorkingSetSize;
        m.private_bytes = c.PrivateUsage;
    }
    return m;
}

std::string utc_timestamp() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
    gmtime_s(&tm, &t);
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

}  // namespace convrt::bench
