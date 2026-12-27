#pragma once
// Support code for the ConvRT benchmark: statistics, configuration, JSON output, profile aggregation, hashing, input
// generation and process-memory queries. It does not depend on the runtime, so tests/test_benchmark_support.cpp can
// exercise it without a model. See docs/BENCHMARKS.md.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace convrt::bench {

// ---------------------------------------------------------------- statistics
struct Stats {
    std::size_t count = 0;
    double min = 0, max = 0, mean = 0, median = 0, stddev = 0;  // sample standard deviation (n-1); 0 when count == 1
    double p90 = 0, p95 = 0, p99 = 0;
    // A percentile is reported only when the sample is large enough for it to be distinct from the maximum:
    // p90 needs >= 10 samples, p95 >= 20, p99 >= 100. Otherwise the flag is false and the value is the maximum.
    bool p90_valid = false, p95_valid = false, p99_valid = false;
};
// Nearest-rank percentile (the smallest sample with at least q*n samples at or below it) of a sorted, non-empty vector.
double percentile_sorted(const std::vector<double>& sorted, double q);
// Fails (returns false, fills `error`) on an empty sample or a non-finite/negative value. Input need not be sorted.
bool compute_stats(const std::vector<double>& samples, Stats& out, std::string& error);

// ---------------------------------------------------------------- configuration
struct Config {
    std::string model_path = "artifacts/model/resnet18.cvrt";
    std::uint32_t warmup = 2;              // untimed-for-statistics warm-up runs per repetition (0 allowed)
    std::uint32_t iterations = 10;         // measured runs per repetition (>= 1)
    std::uint32_t repetitions = 3;         // independent repetitions: fresh Model + Executor each (>= 1)
    std::uint32_t profile_iterations = 3;  // profiled runs per repetition, kept separate from the latency runs (0 = skip)
    std::uint64_t seed = 0;                // deterministic input seed
    std::string conv_backend = "direct";   // "direct", "im2col" or "fused" (Phase 11: fused im2col + blocked GEMM; needs --gemm blocked, packed or avx2)
    std::string gemm_backend = "rowaxpy";  // "rowaxpy" (Phase 6), "blocked" or "packed" (Phase 7; both need --conv im2col)
    std::string maxpool_kernel = "reference"; // "reference" (original), "optimised" (Phase 10, portable) or "avx2" (Phase 10, needs AVX2); any --conv
    std::string memory = "separate";         // "separate" (one buffer per tensor) or "planned" (Phase 13: one arena with reuse); any backend
    std::uint32_t threads = 1;             // Phase 14: threads per inference, the calling thread included; more than one needs --conv im2col or fused
    std::string affinity = "default";      // "default" (not pinned), "pcores", "ecores", "mixed" or "mask:N" (N = logical-processor mask of group 0, decimal or 0x...)
    std::uint64_t affinity_mask = 0;       // the N of "mask:N"
    std::string schedule = "static";       // "static", "roundrobin" or "dynamic"
    bool print_memory_plan = false;        // print the arena plan (needs --memory planned); measurement is unaffected
    std::string im2col_kernel = "reference";  // "reference" (Phase 6) or "optimised" (Phase 9); needs --conv im2col
    bool tile_set = false;                 // --tile given; otherwise the library's default tiles are used
    std::uint32_t tile_bm = 0, tile_bn = 0, tile_bk = 0, tile_nr = 0;
    bool panel_set = false;                // --panel given (fused only); otherwise the library defaults are used
    std::uint32_t panel_bn = 0, panel_bk = 0;
    std::string output_path;               // JSON report; empty = none
    bool help = false;
};
// Parses argv (without the program name handling); returns false and fills `error` on any invalid or unknown option.
bool parse_args(int argc, const char* const* argv, Config& out, std::string& error);
std::string usage();

// ---------------------------------------------------------------- JSON
// Minimal streaming serializer. Commas are managed automatically; strings are escaped (quotes, backslash, control
// characters as \u00XX); non-finite doubles are written as null so the output is always valid JSON.
class JsonWriter {
public:
    void begin_object();
    void end_object();
    void begin_array();
    void end_array();
    void key(const std::string& k);  // inside an object, before a value
    void value(const std::string& s);
    void value(const char* s) { value(std::string(s)); }
    void value(double d);
    void value(std::uint64_t u);
    void value(std::int64_t i);
    void value(std::uint32_t u) { value(static_cast<std::uint64_t>(u)); }
    void value(int i) { value(static_cast<std::int64_t>(i)); }
    void value(bool b);
    void null();
    // Convenience: key + value.
    template <class T> void field(const std::string& k, const T& v) { key(k); value(v); }
    const std::string& str() const { return out_; }
    bool balanced() const { return stack_.empty(); }

private:
    void before_value();
    std::string out_;
    std::vector<char> stack_;     // '{' or '['
    std::vector<bool> first_;     // no element written yet at this level
    bool after_key_ = false;
};
std::string json_escape(const std::string& s);  // the escaped string content, without the surrounding quotes

// ---------------------------------------------------------------- profile aggregation
// Accumulates per-node nanosecond vectors from several profiled runs (all vectors must have the same length).
class ProfileAccumulator {
public:
    explicit ProfileAccumulator(std::size_t nodes) : sum_(nodes, 0), min_(nodes, UINT64_MAX), max_(nodes, 0) {}
    bool add(const std::vector<std::uint64_t>& node_ns);  // false on a length mismatch
    std::size_t runs() const { return runs_; }
    std::size_t nodes() const { return sum_.size(); }
    double mean_ns(std::size_t node) const { return runs_ ? static_cast<double>(sum_[node]) / static_cast<double>(runs_) : 0.0; }
    std::uint64_t min_ns(std::size_t node) const { return runs_ ? min_[node] : 0; }
    std::uint64_t max_ns(std::size_t node) const { return max_[node]; }
    double total_mean_ns() const;  // sum over nodes of the per-node means
private:
    std::vector<std::uint64_t> sum_, min_, max_;
    std::size_t runs_ = 0;
};
struct OpTotals {
    std::string op;
    std::size_t nodes = 0;       // number of nodes of this operator type
    double total_ns = 0;         // sum of the nodes' mean times (one inference)
    double mean_node_ns = 0;     // total_ns / nodes
    double percent = 0;          // share of the total profiled operator time
};
// Groups per-node means by operator name; `op_names` has one entry per node. Result is sorted by total time, descending.
std::vector<OpTotals> aggregate_by_op(const ProfileAccumulator& acc, const std::vector<std::string>& op_names);

// ---------------------------------------------------------------- hashing, input, checksum
std::string sha256_hex(const void* data, std::size_t size);                  // empty string on failure
std::string sha256_file_hex(const std::string& path, std::uint64_t& size);   // empty string on failure
// FNV-1a 64 over the raw bytes (bit patterns) of the floats, as 16 hex digits: a change in any bit changes the checksum.
std::string fnv1a64_hex(const float* data, std::size_t count);
// Deterministic pseudo-random inputs (splitmix64), uniform in [-1, 1).
std::vector<float> make_input(std::size_t count, std::uint64_t seed);

// ---------------------------------------------------------------- environment
struct ProcessMemory {
    bool ok = false;
    std::uint64_t working_set = 0, peak_working_set = 0, private_bytes = 0;  // bytes, from GetProcessMemoryInfo
};
ProcessMemory query_process_memory();
std::string utc_timestamp();  // ISO 8601, e.g. 2026-12-26T10:15:30Z

}  // namespace convrt::bench
