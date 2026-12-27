// Tests for the benchmark support code and for the Executor profiling hook (Phase 5).
// Usage: test_benchmark_support [resnet18.cvrt]   (the model enables the executor profiling group)
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "benchmark_support.h"
#include "model/loader.h"
#include "runtime/executor.h"

using namespace convrt::bench;
namespace cr = convrt::runtime;

static int g_checks = 0, g_failures = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_failures;                                                        \
            std::printf("  FAIL line %d: %s\n", __LINE__, #cond);                \
        }                                                                        \
    } while (0)

static bool near(double a, double b, double eps = 1e-9) { return std::fabs(a - b) <= eps * (1 + std::fabs(b)); }

// ---------------------------------------------------------------- a small strict JSON validator (independent of JsonWriter)
struct JsonCheck {
    const std::string& s;
    std::size_t i = 0;
    explicit JsonCheck(const std::string& t) : s(t) {}
    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\t' || s[i] == '\r')) ++i; }
    bool lit(const char* w) { const std::size_t n = std::strlen(w); if (s.compare(i, n, w) != 0) return false; i += n; return true; }
    bool str() {
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        while (i < s.size() && s[i] != '"') {
            const unsigned char c = static_cast<unsigned char>(s[i]);
            if (c < 0x20) return false;
            if (c == '\\') {
                ++i;
                if (i >= s.size()) return false;
                if (s[i] == 'u') {
                    for (int k = 1; k <= 4; ++k) if (i + k >= s.size() || !std::isxdigit(static_cast<unsigned char>(s[i + k]))) return false;
                    i += 4;
                } else if (!std::strchr("\"\\/bfnrt", s[i])) return false;
            }
            ++i;
        }
        if (i >= s.size()) return false;
        ++i;
        return true;
    }
    bool num() {
        const std::size_t st = i;
        if (i < s.size() && s[i] == '-') ++i;
        if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
        if (s[i] == '0') ++i; else while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
        if (i < s.size() && s[i] == '.') { ++i; if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false; while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i; }
        if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) { ++i; if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i; if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false; while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i; }
        return i > st;
    }
    bool value() {
        ws();
        if (i >= s.size()) return false;
        bool ok = false;
        if (s[i] == '{') {
            ++i; ws();
            if (i < s.size() && s[i] == '}') { ++i; return true; }
            for (;;) {
                ws(); if (!str()) return false; ws();
                if (i >= s.size() || s[i++] != ':') return false;
                if (!value()) return false;
                ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == '}') { ++i; return true; }
                return false;
            }
        } else if (s[i] == '[') {
            ++i; ws();
            if (i < s.size() && s[i] == ']') { ++i; return true; }
            for (;;) {
                if (!value()) return false;
                ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == ']') { ++i; return true; }
                return false;
            }
        } else if (s[i] == '"') ok = str();
        else if (s[i] == 't') ok = lit("true");
        else if (s[i] == 'f') ok = lit("false");
        else if (s[i] == 'n') ok = lit("null");
        else ok = num();
        return ok;
    }
    bool valid() { if (!value()) return false; ws(); return i == s.size(); }
};
static bool json_valid(const std::string& s) { JsonCheck c(s); return c.valid(); }

static void test_stats() {
    Stats s;
    std::string e;
    CHECK(!compute_stats({}, s, e) && !e.empty());
    CHECK(!compute_stats({1.0, std::nan("")}, s, e));
    CHECK(!compute_stats({1.0, -1.0}, s, e));
    CHECK(!compute_stats({1.0, INFINITY}, s, e));

    CHECK(compute_stats({7.0}, s, e));
    CHECK(s.count == 1 && s.min == 7 && s.max == 7 && s.mean == 7 && s.median == 7 && s.stddev == 0 && !s.p90_valid && s.p99 == 7);

    CHECK(compute_stats({4, 1, 3, 2}, s, e));  // unsorted input
    CHECK(s.min == 1 && s.max == 4 && near(s.mean, 2.5) && near(s.median, 2.5) && near(s.stddev, std::sqrt(5.0 / 3.0)));

    std::vector<double> v;  // 1..100
    for (int i = 1; i <= 100; ++i) v.push_back(i);
    CHECK(compute_stats(v, s, e));
    CHECK(s.p90_valid && s.p95_valid && s.p99_valid);
    CHECK(s.p90 == 90 && s.p95 == 95 && s.p99 == 99 && s.median == 50.5 && near(s.mean, 50.5));
    v.pop_back();  // 99 samples: p99 not supported
    CHECK(compute_stats(v, s, e));
    CHECK(s.p95_valid && !s.p99_valid && s.p99 == s.max);
    std::vector<double> ten;
    for (int i = 1; i <= 10; ++i) ten.push_back(i);
    CHECK(compute_stats(ten, s, e));
    CHECK(s.p90_valid && s.p90 == 9 && !s.p95_valid);
    CHECK(percentile_sorted(ten, 0.5) == 5 && percentile_sorted(ten, 1.0) == 10 && percentile_sorted(ten, 0.0) == 1);
}

static void test_config() {
    auto parse = [](std::vector<const char*> a, Config& c, std::string& e) {
        a.insert(a.begin(), "prog");
        return parse_args(static_cast<int>(a.size()), a.data(), c, e);
    };
    Config c;
    std::string e;
    CHECK(parse({}, c, e) && c.iterations == 10 && c.repetitions == 3 && c.warmup == 2 && c.output_path.empty());
    CHECK(parse({"--warmup", "0", "--iterations", "5", "--repetitions", "2", "--seed", "18446744073709551615", "--output", "r.json", "--model", "m.cvrt", "--profile-iterations", "0"}, c, e));
    CHECK(c.warmup == 0 && c.iterations == 5 && c.repetitions == 2 && c.seed == UINT64_MAX && c.output_path == "r.json" && c.model_path == "m.cvrt" && c.profile_iterations == 0);
    CHECK(c.conv_backend == "direct");
    CHECK(parse({"--conv", "im2col"}, c, e) && c.conv_backend == "im2col");
    CHECK(!parse({"--conv", "winograd"}, c, e) && !parse({"--conv"}, c, e));
    CHECK(c.gemm_backend == "rowaxpy" && !c.tile_set);
    CHECK(parse({"--conv", "im2col", "--gemm", "blocked"}, c, e) && c.gemm_backend == "blocked" && !c.tile_set);
    CHECK(parse({"--conv", "im2col", "--gemm", "packed", "--tile", "3,128,512,16"}, c, e) && c.tile_set && c.tile_bm == 3 && c.tile_bn == 128 && c.tile_bk == 512 && c.tile_nr == 16);
    CHECK(!parse({"--gemm", "blocked"}, c, e) && e.find("--conv im2col") != std::string::npos);   // default conv is direct
    CHECK(parse({"--conv", "im2col", "--gemm", "avx2", "--tile", "6,128,512,16"}, c, e) && c.gemm_backend == "avx2" && c.tile_bm == 6);
    CHECK(!parse({"--gemm", "avx2"}, c, e));   // needs --conv im2col
    CHECK(c.im2col_kernel == "reference");
    CHECK(parse({"--conv", "im2col", "--im2col", "optimised"}, c, e) && c.im2col_kernel == "optimised");
    CHECK(!parse({"--im2col", "optimised"}, c, e) && !parse({"--conv", "im2col", "--im2col", "turbo"}, c, e));
    CHECK(c.maxpool_kernel == "reference");
    CHECK(parse({"--maxpool", "optimised"}, c, e) && c.maxpool_kernel == "optimised");  // independent of the convolution backend
    CHECK(parse({"--conv", "im2col", "--gemm", "avx2", "--maxpool", "avx2"}, c, e) && c.maxpool_kernel == "avx2");
    CHECK(!parse({"--maxpool", "turbo"}, c, e) && !parse({"--maxpool"}, c, e));
    // Phase 14: threads, affinity, schedule
    {
        Config t;
        CHECK(parse({}, t, e) && t.threads == 1 && t.affinity == "default" && t.affinity_mask == 0 && t.schedule == "static");
        CHECK(parse({"--conv", "fused", "--gemm", "avx2", "--threads", "8", "--affinity", "mixed", "--schedule", "roundrobin"}, t, e) && t.threads == 8 && t.affinity == "mixed" && t.schedule == "roundrobin");
        CHECK(parse({"--conv", "im2col", "--threads", "64", "--affinity", "pcores", "--schedule", "dynamic"}, t, e) && t.threads == 64);
        CHECK(parse({"--affinity", "mask:0x40"}, t, e) && t.affinity_mask == 0x40 && t.threads == 1);
        CHECK(parse({"--affinity", "mask:12"}, t, e) && t.affinity_mask == 12 && parse({"--affinity", "mask:12", "--affinity", "ecores"}, t, e) && t.affinity_mask == 0);
        CHECK(!parse({"--threads", "2"}, t, e) && e.find("--conv im2col") != std::string::npos);  // the direct convolution is single-threaded
        for (const char* bad : {"0", "65", "-1", "x", ""}) CHECK(!parse({"--conv", "im2col", "--threads", bad}, t, e));
        for (const char* bad : {"p", "", "mask:", "mask:0", "mask:zz", "mask:-1", "mask:3x", "mask:0x1ffffffffffffffff"}) CHECK(!parse({"--affinity", bad}, t, e));
        CHECK(!parse({"--schedule", "guided"}, t, e) && !parse({"--threads"}, t, e));
    }
    // Phase 13: memory strategy
    CHECK(c.memory == "separate" && !c.print_memory_plan);
    CHECK(parse({"--memory", "planned"}, c, e) && c.memory == "planned" && !c.print_memory_plan);
    CHECK(parse({"--print-memory-plan", "--conv", "fused", "--gemm", "avx2", "--memory", "planned"}, c, e) && c.print_memory_plan && c.conv_backend == "fused");
    CHECK(parse({"--memory", "separate"}, c, e) && c.memory == "separate");
    CHECK(!parse({"--memory", "arena"}, c, e) && !parse({"--memory"}, c, e) && !parse({"--print-memory-plan"}, c, e));
    CHECK(!parse({"--conv", "im2col", "--gemm", "fast"}, c, e));
    // Phase 12: AVX2 GEMM variants
    for (const char* g : {"avx2fma", "avx2packed", "avx2packedfma"}) {
        CHECK(parse({"--conv", "fused", "--gemm", g, "--tile", "6,128,512,16"}, c, e) && c.gemm_backend == g && c.tile_bm == 6);
        CHECK(parse({"--conv", "im2col", "--gemm", g}, c, e) && !parse({"--gemm", g}, c, e));
    }
    CHECK(!parse({"--conv", "fused", "--gemm", "fma"}, c, e));
    // Phase 11: fused convolution
    CHECK(parse({"--conv", "fused", "--gemm", "blocked"}, c, e) && c.conv_backend == "fused" && !c.panel_set);
    CHECK(parse({"--conv", "fused", "--gemm", "avx2", "--panel", "64,256"}, c, e) && c.panel_set && c.panel_bn == 64 && c.panel_bk == 256);
    CHECK(parse({"--conv", "fused", "--gemm", "packed", "--tile", "3,128,512,16", "--panel", "128,512"}, c, e));
    CHECK(!parse({"--conv", "fused", "--gemm", "rowaxpy"}, c, e));                            // no panel form
    CHECK(!parse({"--conv", "fused", "--gemm", "blocked", "--panel", "64"}, c, e));           // too few fields
    CHECK(!parse({"--conv", "fused", "--gemm", "blocked", "--panel", "0,256"}, c, e));        // zero
    CHECK(!parse({"--conv", "fused", "--gemm", "blocked", "--panel", "a,b"}, c, e));
    CHECK(!parse({"--conv", "im2col", "--gemm", "blocked", "--panel", "64,256"}, c, e));      // panel needs --conv fused
    CHECK(!parse({"--panel", "64,256"}, c, e));
    CHECK(!parse({"--conv", "fused", "--gemm", "blocked", "--im2col", "optimised"}, c, e));  // fused has its own panel generator
    CHECK(!parse({"--conv", "im2col", "--tile", "3,128,512,16"}, c, e));                            // tiles need a blocked GEMM
    CHECK(!parse({"--conv", "im2col", "--gemm", "blocked", "--tile", "3,128,512"}, c, e));          // too few fields
    CHECK(!parse({"--conv", "im2col", "--gemm", "blocked", "--tile", "3,128,512,16,1"}, c, e));     // too many
    CHECK(!parse({"--conv", "im2col", "--gemm", "blocked", "--tile", "3,x,512,16"}, c, e));
    CHECK(!parse({"--conv", "im2col", "--gemm", "blocked", "--tile", "3,128,-1,16"}, c, e));
    CHECK(parse({"--help"}, c, e) && c.help);
    CHECK(!parse({"--iterations", "0"}, c, e) && e.find("at least 1") != std::string::npos);
    CHECK(!parse({"--repetitions", "0"}, c, e));
    CHECK(!parse({"--iterations", "-3"}, c, e));
    CHECK(!parse({"--iterations", "abc"}, c, e));
    CHECK(!parse({"--iterations", "12x"}, c, e));
    CHECK(!parse({"--iterations", ""}, c, e));
    CHECK(!parse({"--iterations", "1000001"}, c, e));
    CHECK(!parse({"--iterations", "99999999999999999999999"}, c, e));
    CHECK(!parse({"--seed", "18446744073709551616"}, c, e));
    CHECK(!parse({"--warmup", "-1"}, c, e));
    CHECK(!parse({"--iterations"}, c, e) && e.find("needs a value") != std::string::npos);
    CHECK(!parse({"--bogus", "1"}, c, e) && e.find("unknown") != std::string::npos);
    CHECK(!parse({"--model", ""}, c, e));
}

static void test_json() {
    CHECK(json_escape("a\"b\\c\n\t\r\b\f") == "a\\\"b\\\\c\\n\\t\\r\\b\\f");
    CHECK(json_escape(std::string("x\x01y\x1f", 4)) == "x\\u0001y\\u001f");
    CHECK(json_escape("caf\xC3\xA9") == "caf\xC3\xA9");

    JsonWriter j;
    j.begin_object();
    j.field("s", std::string("q\"\\\n\x02"));
    j.field("n", 3.5);
    j.field("nan", std::nan(""));
    j.field("inf", INFINITY);
    j.field("u", std::uint64_t{18446744073709551615ull});
    j.field("i", -5);
    j.field("b", true);
    j.key("nul");
    j.null();
    j.key("arr");
    j.begin_array();
    j.value(1);
    j.value("two");
    j.begin_object();
    j.end_object();
    j.begin_array();
    j.end_array();
    j.end_array();
    j.key("k\"ey");
    j.begin_object();
    j.field("x", 0.1);
    j.end_object();
    j.end_object();
    CHECK(j.balanced());
    CHECK(json_valid(j.str()));
    CHECK(j.str().find("\"nan\":null") != std::string::npos && j.str().find("\"inf\":null") != std::string::npos);
    CHECK(j.str().find("18446744073709551615") != std::string::npos);
    // the validator itself rejects broken JSON
    CHECK(!json_valid("{\"a\":1,}") && !json_valid("{\"a\" 1}") && !json_valid("[1,2") && !json_valid("{\"a\":nan}") && !json_valid("\"a\nb\"") && !json_valid("{} x"));
    // deterministic
    JsonWriter j2;
    j2.begin_array(); j2.value(1.5); j2.value(2); j2.end_array();
    CHECK(j2.str() == "[1.5,2]");
}

static void test_profile() {
    ProfileAccumulator acc(4);
    CHECK(!acc.add({1, 2, 3}));  // length mismatch
    CHECK(acc.runs() == 0 && acc.total_mean_ns() == 0 && acc.min_ns(0) == 0);
    CHECK(acc.add({100, 10, 300, 20}));
    CHECK(acc.add({300, 30, 100, 40}));
    CHECK(acc.runs() == 2 && acc.mean_ns(0) == 200 && acc.mean_ns(1) == 20 && acc.min_ns(0) == 100 && acc.max_ns(0) == 300 && acc.mean_ns(3) == 30);
    CHECK(acc.total_mean_ns() == 200 + 20 + 200 + 30);
    const auto ops = aggregate_by_op(acc, {"Conv", "Relu", "Conv", "Relu"});
    CHECK(ops.size() == 2 && ops[0].op == "Conv" && ops[0].nodes == 2 && ops[0].total_ns == 400 && ops[0].mean_node_ns == 200);
    CHECK(ops[1].op == "Relu" && ops[1].total_ns == 50 && near(ops[0].percent + ops[1].percent, 100.0) && near(ops[1].percent, 100.0 * 50 / 450));
}

static void test_hash_input() {
    CHECK(sha256_hex("abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex("", 0) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    std::uint64_t size = 0;
    CHECK(sha256_file_hex("this/file/does/not/exist", size).empty());

    const std::vector<float> a = make_input(1000, 7), b = make_input(1000, 7), c = make_input(1000, 8);
    CHECK(a == b && a != c);
    bool range = true;
    for (float f : a) range = range && f >= -1.0f && f < 1.0f;
    CHECK(range);
    const std::string h = fnv1a64_hex(a.data(), a.size());
    CHECK(h.size() == 16 && h == fnv1a64_hex(b.data(), b.size()) && h != fnv1a64_hex(c.data(), c.size()));
    std::vector<float> d = a;
    d[500] = std::nextafterf(d[500], 2.0f);  // one-ulp change must change the checksum
    CHECK(fnv1a64_hex(d.data(), d.size()) != h);
    CHECK(fnv1a64_hex(nullptr, 0) == "cbf29ce484222325");  // FNV offset basis

    const ProcessMemory m = query_process_memory();
    CHECK(m.ok && m.working_set > 0 && m.peak_working_set >= m.working_set && m.private_bytes > 0);
    const std::string t = utc_timestamp();
    CHECK(t.size() == 20 && t[4] == '-' && t[10] == 'T' && t.back() == 'Z');
}

// Executor profiling: same results as unprofiled execution, disabled by default, per-node times recorded.
static void test_executor_profiling(const std::string& path) {
    convrt::model::LoadResult r = convrt::model::load_model(path);
    CHECK(r.ok());
    if (!r.ok()) return;
    cr::Executor ex;
    CHECK(cr::Executor::create(*r.model, ex).ok());
    CHECK(!ex.profiling() && ex.node_nanoseconds().empty());
    const std::vector<float> in = make_input(150528, 3);
    cr::Shape s;
    cr::make_shape({1, 3, 224, 224}, s);
    cr::TensorView iv, o1, o2, o3;
    CHECK(cr::make_view(in.data(), s, iv).ok());

    CHECK(ex.run(iv, o1).ok());
    const std::string plain = fnv1a64_hex(o1.data, o1.count);
    CHECK(ex.node_nanoseconds().empty());  // disabled: nothing recorded

    CHECK(ex.enable_profiling(true).ok() && ex.profiling() && ex.node_nanoseconds().size() == 49);
    CHECK(ex.run(iv, o2).ok());
    CHECK(fnv1a64_hex(o2.data, o2.count) == plain);  // profiling does not change a single bit
    bool all_positive = true;
    for (std::uint64_t ns : ex.node_nanoseconds()) all_positive = all_positive && ns > 0;
    CHECK(all_positive);

    // a failed run zeroes the profile instead of leaving the previous run's times
    cr::Shape bad;
    cr::make_shape({1, 3, 8, 8}, bad);
    const std::vector<float> small(192, 0.0f);
    cr::TensorView sv;
    CHECK(cr::make_view(small.data(), bad, sv).ok());
    CHECK(!ex.run(sv, o3).ok());  // rejected before any node runs
    bool all_zero = true;
    for (std::uint64_t ns : ex.node_nanoseconds()) all_zero = all_zero && ns == 0;
    CHECK(all_zero && ex.node_nanoseconds().size() == 49);

    CHECK(ex.enable_profiling(false).ok() && !ex.profiling() && ex.node_nanoseconds().empty());
    CHECK(ex.run(iv, o1).ok() && fnv1a64_hex(o1.data, o1.count) == plain);

    cr::Executor blank;
    CHECK(!blank.enable_profiling(true).ok());
    cr::Executor moved = std::move(ex);  // the profiling state travels with the executor
    CHECK(moved.enable_profiling(true).ok() && moved.run(iv, o1).ok() && moved.node_nanoseconds().size() == 49);
}

int main(int argc, char** argv) {
    struct { const char* name; void (*fn)(); } groups[] = {
        {"statistics", test_stats}, {"configuration", test_config}, {"json", test_json}, {"profile aggregation", test_profile}, {"hash/input/checksum", test_hash_input}};
    for (const auto& g : groups) {
        const int before = g_failures;
        g.fn();
        std::printf("%-22s %s\n", g.name, g_failures == before ? "ok" : "FAILED");
    }
    if (argc > 1) {
        const int before = g_failures;
        test_executor_profiling(argv[1]);
        std::printf("%-22s %s\n", "executor profiling", g_failures == before ? "ok" : "FAILED");
    } else {
        std::printf("executor profiling     skipped (no model path)\n");
    }
    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
