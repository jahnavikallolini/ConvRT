// Tests for the .cvrt loader (Phase 2.3).
//
// Usage: test_loader <path/to/resnet18.cvrt>
// The official model is only ever read; every malformed input is a mutated in-memory copy
// (or a temp file under the system temp directory for the file-API cases). Deterministic: no
// randomness, no clocks.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef _DEBUG
#include <crtdbg.h>
#endif

#include "model/aligned_buffer.h"
#include "model/crc32.h"
#include "model/file_io.h"
#include "model/loader.h"

using namespace convrt::model;
using Bytes = std::vector<std::uint8_t>;

// --------------------------------------------------------------------------- tiny framework
static int g_checks = 0, g_failures = 0, g_tests = 0;
static std::string g_current;

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        ++g_checks;                                                                           \
        if (!(cond)) {                                                                        \
            ++g_failures;                                                                     \
            std::printf("  FAIL [%s] %s:%d: %s\n", g_current.c_str(), __FILE__, __LINE__, #cond); \
        }                                                                                     \
    } while (0)

#define CHECK_EQ(a, b)                                                                         \
    do {                                                                                       \
        ++g_checks;                                                                            \
        if (!((a) == (b))) {                                                                   \
            ++g_failures;                                                                      \
            std::printf("  FAIL [%s] %s:%d: %s == %s\n", g_current.c_str(), __FILE__, __LINE__, #a, #b); \
        }                                                                                      \
    } while (0)

// --------------------------------------------------------------------------- helpers
static Bytes g_base;  // pristine official model (never modified)

static Bytes read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    Bytes b;
    if (!in) return b;
    in.seekg(0, std::ios::end);
    b.resize(static_cast<size_t>(in.tellg()));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(b.size()));
    return b;
}

static std::uint32_t get32(const Bytes& b, size_t o) {
    return std::uint32_t(b[o]) | std::uint32_t(b[o + 1]) << 8 | std::uint32_t(b[o + 2]) << 16 | std::uint32_t(b[o + 3]) << 24;
}
static std::uint64_t get64(const Bytes& b, size_t o) { return get32(b, o) | std::uint64_t(get32(b, o + 4)) << 32; }
static void put16(Bytes& b, size_t o, std::uint16_t v) { b[o] = v & 0xFF; b[o + 1] = v >> 8; }
static void put32(Bytes& b, size_t o, std::uint32_t v) { for (int i = 0; i < 4; ++i) b[o + i] = (v >> (8 * i)) & 0xFF; }
static void put64(Bytes& b, size_t o, std::uint64_t v) { put32(b, o, std::uint32_t(v)); put32(b, o + 4, std::uint32_t(v >> 32)); }

// Independent bytewise CRC-32 (does not share code with the loader).
static std::uint32_t ref_crc32(const Bytes& b) {
    static std::uint32_t table[256];
    static bool init = false;
    if (!init) {
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
        init = true;
    }
    std::uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < b.size(); ++i) {
        const std::uint8_t v = (i >= 108 && i < 112) ? 0 : b[i];
        c = table[(c ^ v) & 0xFF] ^ (c >> 8);
    }
    return ~c;
}
static void fix_crc(Bytes& b) { put32(b, 108, ref_crc32(b)); }

// Layout of the official file, read from its own directory (the entry order is 1,2,3,5,4).
struct Layout {
    size_t entry[6] = {};          // directory entry offset by section id
    std::uint64_t off[6] = {}, size[6] = {};
    size_t strings() const { return off[1]; }
    size_t tensors() const { return off[2]; }
    size_t nodes() const { return off[3]; }
    size_t digest() const { return off[5]; }
    size_t weights() const { return off[4]; }
    size_t tensor(int i) const { return tensors() + 64u * i; }
    size_t node(int i) const { return nodes() + 96u * i; }
};
static Layout g_lay;

static Layout read_layout(const Bytes& b) {
    Layout l;
    for (int i = 0; i < 5; ++i) {
        const size_t e = 128 + 32u * i;
        const std::uint32_t id = get32(b, e);
        l.entry[id] = e;
        l.off[id] = get64(b, e + 8);
        l.size[id] = get64(b, e + 16);
    }
    return l;
}

static LoadOptions fast() {  // CRC pass skipped so structural checks are what fails
    LoadOptions o;
    o.verify_checksum = false;
    return o;
}

static LoadResult load(const Bytes& b, const LoadOptions& o = fast()) {
    return load_model_from_memory(b.data(), b.size(), o);
}

// Mutates a copy of the official file and requires a clean rejection with the given code and check id.
// `checks` is "|T2|N6|" style when several ids are acceptable.
static void reject(const char* name, ErrorCode code, const char* checks, const std::function<void(Bytes&)>& mutate,
                   const LoadOptions& opts = fast()) {
    g_current = name;
    Bytes b = g_base;
    mutate(b);
    LoadResult r = load(b, opts);
    ++g_checks;
    if (r.ok()) {
        ++g_failures;
        std::printf("  FAIL [%s] mutated file was ACCEPTED\n", name);
        return;
    }
    const std::string pattern = checks;
    const bool check_ok = pattern[0] == '|' ? pattern.find("|" + r.error.check + "|") != std::string::npos
                                            : r.error.check == pattern;
    ++g_checks;
    if (r.error.code != code || !check_ok) {
        ++g_failures;
        std::printf("  FAIL [%s] expected %s/%s, got %s\n", name, to_string(code), checks, r.error.describe().c_str());
    }
    CHECK(!r.error.message.empty() && !r.error.location.empty());
}
static void reject_c(const char* name, const char* check, const std::function<void(Bytes&)>& m) {
    reject(name, ErrorCode::Corrupt, check, m);
}

static void accept(const char* name, const std::function<void(Bytes&)>& mutate, const LoadOptions& opts = fast()) {
    g_current = name;
    Bytes b = g_base;
    mutate(b);
    LoadResult r = load(b, opts);
    ++g_checks;
    if (!r.ok()) {
        ++g_failures;
        std::printf("  FAIL [%s] valid variant rejected: %s\n", name, r.error.describe().c_str());
    }
}

static LoadResult load_official(const LoadOptions& o = LoadOptions{}) { return load(g_base, o); }

// --------------------------------------------------------------------------- valid model
static void test_official_model() {
    LoadOptions strict;  // verify_checksum default on
    strict.require_canonical = true;
    LoadResult r = load_official(strict);
    CHECK(r.ok());
    if (!r.ok()) { std::printf("  %s\n", r.error.describe().c_str()); return; }
    const Model& m = *r.model;
    const FileHeader& h = m.header();

    CHECK_EQ(m.name(), std::string("resnet18"));
    CHECK_EQ(h.version_major, 1);
    CHECK_EQ(h.version_minor, 0);
    CHECK_EQ(h.header_size, 128u);
    CHECK_EQ(h.file_size, 46751872ull);
    CHECK_EQ(h.flags, 1u);
    CHECK_EQ(h.section_dir_offset, 128ull);
    CHECK_EQ(h.section_count, 5u);
    CHECK_EQ(h.section_entry_size, 32u);
    CHECK_EQ(h.tensor_count, 92u);
    CHECK_EQ(h.node_count, 49u);
    CHECK_EQ(h.input_tensor_id, 0u);
    CHECK_EQ(h.output_tensor_id, 91u);
    CHECK_EQ(h.weight_alignment, 64u);
    CHECK_EQ(h.preproc_kind, 1u);
    CHECK_EQ(h.preproc_resize_short, 256);
    CHECK_EQ(h.preproc_crop, 224);
    CHECK(h.preproc_mean[0] == 0.485f && h.preproc_mean[1] == 0.456f && h.preproc_mean[2] == 0.406f);
    CHECK(h.preproc_std[0] == 0.229f && h.preproc_std[1] == 0.224f && h.preproc_std[2] == 0.225f);
    CHECK_EQ(h.file_crc32, ref_crc32(g_base));
    CHECK_EQ(m.input_tensor_id(), 0u);
    CHECK_EQ(m.output_tensor_id(), 91u);

    // section directory: ids 1,2,3,5,4 in file order
    const auto& s = m.sections();
    CHECK_EQ(s.size(), size_t{5});
    const std::uint32_t ids[5] = {1, 2, 3, 5, 4};
    const std::uint64_t offs[5] = {320, 2304, 8192, 12928, 12992};
    const std::uint64_t sizes[5] = {1930, 5888, 4704, 48, 46738880};
    const std::uint32_t counts[5] = {0, 92, 49, 0, 0}, rsz[5] = {0, 64, 96, 0, 0}, flg[5] = {1, 1, 1, 0, 1};
    for (size_t i = 0; i < 5 && i < s.size(); ++i) {
        CHECK_EQ(s[i].id, ids[i]);
        CHECK_EQ(s[i].offset, offs[i]);
        CHECK_EQ(s[i].size, sizes[i]);
        CHECK_EQ(s[i].count, counts[i]);
        CHECK_EQ(s[i].record_size, rsz[i]);
        CHECK_EQ(s[i].flags, flg[i]);
    }

    // source digest
    CHECK(m.source_digest().has_value());
    if (m.source_digest()) {
        CHECK_EQ(m.source_digest()->source_size, 46826588ull);
        CHECK_EQ(m.source_digest()->sha256[0], 0xE4);  // e4648df5...
        CHECK_EQ(m.source_digest()->sha256[31], 0x39);  // ...dc5339
    }
    CHECK(m.warnings().empty());

    // tensors
    const auto& t = m.tensors();
    CHECK_EQ(t.size(), size_t{92});
    CHECK_EQ(m.nodes().size(), size_t{49});
    CHECK_EQ(t[0].name, std::string("input"));
    CHECK(t[0].kind == TensorKind::GraphInput && t[0].rank == 4);
    CHECK(t[0].dims[0] == 1 && t[0].dims[1] == 3 && t[0].dims[2] == 224 && t[0].dims[3] == 224);
    CHECK_EQ(t[0].data_offset, kNone64);
    CHECK_EQ(t[1].name, std::string("conv1.weight"));
    CHECK(t[1].kind == TensorKind::Constant && t[1].dtype == DType::Fp32 && t[1].rank == 4);
    CHECK(t[1].dims[0] == 64 && t[1].dims[1] == 3 && t[1].dims[2] == 7 && t[1].dims[3] == 7);
    CHECK_EQ(t[1].data_offset, 0ull);
    CHECK_EQ(t[1].data_size, 37632ull);
    CHECK_EQ(t[1].num_elements, 9408u);
    CHECK_EQ(t[2].name, std::string("conv1.weight_bias"));
    CHECK_EQ(t[2].data_offset, 37632ull);
    CHECK_EQ(t[3].name, std::string("layer1.0.conv1.weight"));
    CHECK_EQ(t[3].data_offset, 37888ull);
    CHECK_EQ(t[41].name, std::string("fc.weight"));
    CHECK(t[41].rank == 2 && t[41].dims[0] == 1000 && t[41].dims[1] == 512);
    CHECK_EQ(t[41].data_offset, 44686848ull);
    CHECK_EQ(t[41].data_size, 2048000ull);
    CHECK_EQ(t[42].name, std::string("fc.bias"));
    CHECK_EQ(t[42].data_offset, 46734848ull);
    CHECK_EQ(t[42].data_size, 4000ull);
    CHECK_EQ(t[43].name, std::string("getitem"));
    CHECK(t[43].kind == TensorKind::Intermediate && t[43].dims[1] == 64 && t[43].dims[2] == 112);
    CHECK_EQ(t[91].name, std::string("logits"));
    CHECK(t[91].kind == TensorKind::GraphOutput && t[91].rank == 2 && t[91].dims[0] == 1 && t[91].dims[1] == 1000);
    int consts = 0;
    for (const TensorInfo& x : t) consts += x.kind == TensorKind::Constant;
    CHECK_EQ(consts, 42);

    // nodes
    const auto& n = m.nodes();
    CHECK(n[0].op == OpType::Conv);
    CHECK_EQ(n[0].name, std::string("node_Conv_291"));
    CHECK(n[0].inputs[0] == 0 && n[0].inputs[1] == 1 && n[0].inputs[2] == 2 && n[0].output == 43 && n[0].num_inputs == 3);
    const auto* c0 = std::get_if<ConvAttrs>(&n[0].attrs);
    CHECK(c0 != nullptr);
    if (c0) {
        CHECK(c0->kh == 7 && c0->kw == 7 && c0->stride_h == 2 && c0->stride_w == 2);
        CHECK(c0->pad_top == 3 && c0->pad_left == 3 && c0->pad_bottom == 3 && c0->pad_right == 3);
        CHECK(c0->dil_h == 1 && c0->dil_w == 1 && c0->group == 1);
    }
    CHECK(n[1].op == OpType::Relu && n[1].inputs[0] == 43 && n[1].output == 44 && n[1].num_inputs == 1);
    CHECK(std::holds_alternative<std::monostate>(n[1].attrs));
    CHECK(n[2].op == OpType::MaxPool && n[2].inputs[0] == 44 && n[2].output == 45);
    CHECK(std::get<MaxPoolAttrs>(n[2].attrs).kh == 3 && std::get<MaxPoolAttrs>(n[2].attrs).ceil_mode == 0);
    CHECK(n[6].op == OpType::Add && n[6].inputs[0] == 48 && n[6].inputs[1] == 45 && n[6].output == 49);  // c2, skip
    CHECK(n[13].op == OpType::Conv && std::get<ConvAttrs>(n[13].attrs).stride_h == 2);
    CHECK(n[16].op == OpType::Conv && std::get<ConvAttrs>(n[16].attrs).kh == 1 && n[16].inputs[0] == 55);  // downsample conv
    CHECK(n[17].op == OpType::Add && n[17].inputs[0] == 58 && n[17].inputs[1] == 59);
    CHECK(n[46].op == OpType::ReduceMean && n[46].inputs[0] == 88 && n[46].output == 89);
    const auto& rm = std::get<ReduceMeanAttrs>(n[46].attrs);
    CHECK(rm.keepdims == 1 && rm.num_axes == 2 && rm.axes[0] == 2 && rm.axes[1] == 3);
    CHECK(n[47].op == OpType::Reshape && std::get<ReshapeAttrs>(n[47].attrs).rank == 2 && std::get<ReshapeAttrs>(n[47].attrs).dims[1] == 512);
    CHECK(n[48].op == OpType::Gemm && n[48].inputs[0] == 90 && n[48].inputs[1] == 41 && n[48].inputs[2] == 42 && n[48].output == 91);
    const auto& g = std::get<GemmAttrs>(n[48].attrs);
    CHECK(g.trans_a == 0 && g.trans_b == 1 && g.alpha == 1.0f && g.beta == 1.0f);
    int convs = 0, relus = 0, adds = 0;
    for (const NodeInfo& x : n) { convs += x.op == OpType::Conv; relus += x.op == OpType::Relu; adds += x.op == OpType::Add; }
    CHECK(convs == 20 && relus == 17 && adds == 8);

    // weights: 64-byte-aligned, bit-identical to the file bytes
    CHECK_EQ(reinterpret_cast<std::uintptr_t>(m.weights_base()) % 64, std::uintptr_t{0});
    CHECK_EQ(m.weights_size(), 46738880ull);
    CHECK(m.weight_data(0) == nullptr && m.weight_data(43) == nullptr && m.weight_data(92) == nullptr);
    bool all_aligned = true, all_equal = true;
    for (const TensorInfo& x : t) {
        if (x.kind != TensorKind::Constant) continue;
        const float* p = m.weight_data(x.id);
        all_aligned = all_aligned && p != nullptr && reinterpret_cast<std::uintptr_t>(p) % 64 == 0;
        all_equal = all_equal && p != nullptr && std::memcmp(p, g_base.data() + g_lay.weights() + x.data_offset, x.data_size) == 0;
    }
    CHECK(all_aligned);
    CHECK(all_equal);
    CHECK(std::memcmp(m.weights_base(), g_base.data() + g_lay.weights(), m.weights_size()) == 0);

    // move: the destination owns the same block, the source is empty; no double free on destruction
    const float* before = m.weight_data(1);
    Model moved = std::move(*r.model);
    CHECK(moved.weight_data(1) == before);
    CHECK(moved.tensors().size() == 92);
    CHECK(r.model->empty() && r.model->weight_data(1) == nullptr);
    Model assigned = std::move(moved);
    CHECK(assigned.weight_data(1) == before && moved.empty());
    static_assert(!std::is_copy_constructible_v<Model> && !std::is_copy_assignable_v<Model>, "Model must be move-only");
}

static void test_input_alignment_and_cursor() {
    // The input image may sit at any address; the model's own weight block is what is aligned.
    Bytes shifted(g_base.size() + 1);
    std::memcpy(shifted.data() + 1, g_base.data(), g_base.size());
    LoadResult r = load_model_from_memory(shifted.data() + 1, g_base.size(), LoadOptions{});
    CHECK(r.ok());
    if (r.ok()) CHECK_EQ(reinterpret_cast<std::uintptr_t>(r.model->weight_data(1)) % 64, std::uintptr_t{0});
}

static void test_generic_vs_canonical() {
    LoadOptions canon = fast();
    canon.require_canonical = true;
    accept("canonical official file passes canonical mode", [](Bytes&) {}, canon);
    accept("minor version 3 accepted", [](Bytes& b) { put16(b, 10, 3); });
    reject("minor version 3 is not canonical", ErrorCode::Corrupt, "C1", [](Bytes& b) { put16(b, 10, 3); }, canon);
    // swap the directory entries of STRINGS and TENSORS: legal in a generic file, not canonical
    auto swap_entries = [](Bytes& b) {
        for (int i = 0; i < 32; ++i) std::swap(b[128 + i], b[160 + i]);
    };
    accept("directory in non-canonical order accepted", swap_entries);
    reject("directory in non-canonical order is not canonical", ErrorCode::Corrupt, "C1", swap_entries, canon);
    // appended unknown optional section (the 6th directory entry fits in the gap before STRINGS)
    auto add_unknown = [](Bytes& b, std::uint32_t flags) {
        const std::uint64_t old = b.size();
        b.resize(old + 64, 0);
        for (int i = 0; i < 16; ++i) b[old + i] = std::uint8_t(0xA0 + i);  // nonzero payload is not padding
        put64(b, 16, old + 64);
        put32(b, 40, 6);
        put32(b, 288, 99); put32(b, 292, flags); put64(b, 296, old); put64(b, 304, 16);
    };
    g_current = "unknown optional section skipped";
    {
        Bytes b = g_base;
        add_unknown(b, 0);
        LoadResult r = load(b);
        CHECK(r.ok());
        if (r.ok()) {
            CHECK_EQ(r.model->warnings().size(), size_t{1});
            CHECK_EQ(r.model->sections().size(), size_t{6});
            CHECK(r.model->weight_data(1) != nullptr);
        } else {
            std::printf("  %s\n", r.error.describe().c_str());
        }
        Bytes c = g_base;
        add_unknown(c, 0);
        fix_crc(c);
        CHECK(load(c, LoadOptions{}).ok());  // also with checksum verification
        CHECK(!load(b, [] { LoadOptions o; o.require_canonical = true; o.verify_checksum = false; return o; }()).ok());
    }
    reject("unknown REQUIRED section", ErrorCode::UnsupportedFeature, "S5", [&](Bytes& b) { add_unknown(b, 1); });
    reject("unknown section with nonzero padding after it", ErrorCode::Corrupt, "P1", [&](Bytes& b) {
        add_unknown(b, 0);
        b[b.size() - 1] = 1;  // bytes [old+16, old+64) are padding
    });
}

// --------------------------------------------------------------------------- malformed: header
static void test_header_rejections() {
    const ErrorCode C = ErrorCode::Corrupt;
    reject("empty input", C, "H1", [](Bytes& b) { b.clear(); });
    reject("truncated header (100 bytes)", C, "H1", [](Bytes& b) { b.resize(100); });
    reject("truncated header (127 bytes)", C, "H1", [](Bytes& b) { b.resize(127); });
    reject("bad magic", C, "H2", [](Bytes& b) { b[0] = 0x88; });
    reject("magic last byte", C, "H2", [](Bytes& b) { b[7] = 0x1B; });
    reject("endian marker", C, "H3", [](Bytes& b) { put32(b, 24, 0x04030201); });
    reject("major version 2", ErrorCode::UnsupportedVersion, "H4", [](Bytes& b) { put16(b, 8, 2); });
    reject("major version 0", ErrorCode::UnsupportedVersion, "H4", [](Bytes& b) { put16(b, 8, 0); });
    reject("header_size 120", C, "H5", [](Bytes& b) { put32(b, 12, 120); });
    reject("header_size 132 (not multiple of 8)", C, "H5", [](Bytes& b) { put32(b, 12, 132); });
    reject("header_size beyond directory", C, "H5", [](Bytes& b) { put32(b, 12, 136); });
    reject("truncated directory (file cut at 200)", C, "S1", [](Bytes& b) { b.resize(200); put64(b, 16, 200); });
    reject("file_size field too large", C, "H6", [](Bytes& b) { put64(b, 16, b.size() + 1); });
    reject("file truncated by 1000 bytes", C, "H6", [](Bytes& b) { b.resize(b.size() - 1000); });
    reject("file extended by 64 bytes", C, "H6", [](Bytes& b) { b.resize(b.size() + 64); });
    reject("unknown flag bit", C, "H7", [](Bytes& b) { put32(b, 28, 3); });
    reject("reserved header byte", C, "H7", [](Bytes& b) { b[120] = 1; });
    reject("tensor_count 0", C, "H8", [](Bytes& b) { put32(b, 48, 0); });
    reject("tensor_count above cap", C, "H8", [](Bytes& b) { put32(b, 48, 70000); });
    reject("node_count 0", C, "H8", [](Bytes& b) { put32(b, 52, 0); });
    reject("node_count 0xFFFFFFFF", C, "H8", [](Bytes& b) { put32(b, 52, 0xFFFFFFFFu); });
    reject("section_count 65", C, "H8", [](Bytes& b) { put32(b, 40, 65); });
    reject("section_entry_size 31", C, "H8", [](Bytes& b) { put32(b, 44, 31); });
    reject("weight_alignment 32", C, "H10", [](Bytes& b) { put32(b, 104, 32); });
    reject("weight_alignment 128", C, "H10", [](Bytes& b) { put32(b, 104, 128); });
    reject("preproc_kind 2", C, "H13", [](Bytes& b) { put32(b, 72, 2); });
    reject("preproc crop 0", C, "H13", [](Bytes& b) { put16(b, 78, 0); });
    reject("preproc crop > resize", C, "H13", [](Bytes& b) { put16(b, 78, 300); });
    reject("preproc std 0", C, "H13", [](Bytes& b) { put32(b, 92, 0); });
    reject("preproc mean NaN", C, "H13", [](Bytes& b) { put32(b, 80, 0x7FC00000u); });
    reject("preproc kind 0 with nonzero fields", C, "H13", [](Bytes& b) { put32(b, 72, 0); });
    // structurally valid but not the ResNet-18 contract
    reject("preproc mean differs from ImageNet", ErrorCode::UnsupportedModel, "G5", [](Bytes& b) { put32(b, 80, 0x3F000000u); });
    reject("preproc kind 0 (all zero) is not ResNet-18", ErrorCode::UnsupportedModel, "G5", [](Bytes& b) {
        put32(b, 72, 0); put16(b, 76, 0); put16(b, 78, 0);
        for (size_t o = 80; o < 104; o += 4) put32(b, o, 0);
    });
    // identifiers in the header
    reject("input id is a constant", C, "H9", [](Bytes& b) { put32(b, 56, 1); });
    reject("input id out of range", C, "H9", [](Bytes& b) { put32(b, 56, 92); });
    reject("input id equals output id", C, "H9", [](Bytes& b) { put32(b, 60, 0); });
    reject("model name length 0", C, "H12", [](Bytes& b) { put32(b, 68, 0); });
    reject("model name length 256", C, "H12", [](Bytes& b) { put32(b, 68, 256); });
    reject("model name outside STRINGS", C, "H12", [](Bytes& b) { put32(b, 64, 0xFFFFFF00u); });
    reject("model name with NUL", C, "H12", [&](Bytes& b) { b[g_lay.strings() + 3] = 0; });
    reject("model name invalid UTF-8", C, "H12", [&](Bytes& b) { b[g_lay.strings()] = 0xFF; });
    reject("model name overlong UTF-8", C, "H12", [&](Bytes& b) { b[g_lay.strings()] = 0xC0; b[g_lay.strings() + 1] = 0x80; });
}

static void test_checksum() {
    LoadOptions on;  // default: verify
    CHECK(on.verify_checksum);
    reject("flipped weight bit, checksum on", ErrorCode::ChecksumMismatch, "H11", [&](Bytes& b) { b[g_lay.weights() + 5] ^= 1; }, on);
    reject("crc field altered, checksum on", ErrorCode::ChecksumMismatch, "H11", [](Bytes& b) { put32(b, 108, get32(b, 108) ^ 0x80000000u); }, on);
    reject("HAS_FILE_CRC32 clear, checksum on", ErrorCode::ChecksumMissing, "H11", [](Bytes& b) { put32(b, 28, 0); put32(b, 108, 0); }, on);
    accept("flipped weight bit accepted when verification is disabled", [&](Bytes& b) { b[g_lay.weights() + 5] ^= 1; });
    accept("crc field altered accepted when verification is disabled", [](Bytes& b) { put32(b, 108, 0x12345678u); });
    accept("no CRC flag accepted when verification is disabled", [](Bytes& b) { put32(b, 28, 0); put32(b, 108, 0); });
    reject_c("crc field nonzero without the flag", "H11", [](Bytes& b) { put32(b, 28, 0); });
    // a structural error is still found when the CRC is valid
    reject("valid CRC, bad section offset", ErrorCode::Corrupt, "S3", [&](Bytes& b) {
        put64(b, g_lay.entry[2] + 8, g_lay.off[2] + 8);
        fix_crc(b);
    }, on);
    accept("valid CRC after benign edit", [](Bytes& b) { put16(b, 10, 1); fix_crc(b); }, on);
    g_current = "crc32 known answer";
    const char* s = "123456789";
    CHECK_EQ(crc32(reinterpret_cast<const std::uint8_t*>(s), 9), 0xCBF43926u);
    CHECK_EQ(crc32(nullptr, 0), 0u);
    {
        std::uint32_t c = 0xFFFFFFFFu;  // bitwise reference over 4099 bytes (exercises the 8-byte and tail paths)
        for (size_t i = 0; i < 4099; ++i) {
            c ^= g_base[i];
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        }
        CHECK_EQ(crc32(g_base.data(), 4099), ~c);
    }
}

// --------------------------------------------------------------------------- malformed: sections
static void test_section_rejections() {
    const ErrorCode C = ErrorCode::Corrupt;
    auto E = [&](int id) { return g_lay.entry[id]; };
    reject("directory offset not a multiple of 8", C, "S1", [](Bytes& b) { put64(b, 32, 129); });
    reject("directory offset overflows", C, "S1", [](Bytes& b) { put64(b, 32, 0xFFFFFFFFFFFFFFF8ull); });
    reject("directory entry size huge", C, "S1", [](Bytes& b) { put32(b, 44, 0x40000000u); });
    reject("section offset misaligned", C, "S3", [&](Bytes& b) { put64(b, E(1) + 8, g_lay.off[1] + 8); });
    reject("WEIGHTS offset misaligned", C, "S3", [&](Bytes& b) { put64(b, E(4) + 8, g_lay.off[4] - 32); });
    reject("section starts at end of file", C, "S2", [&](Bytes& b) { put64(b, E(2) + 8, b.size()); });
    reject("section size overflows u64", C, "S2", [&](Bytes& b) { put64(b, E(3) + 16, 0xFFFFFFFFFFFFFFFFull); });
    reject("section offset + size overflows", C, "S2", [&](Bytes& b) { put64(b, E(3) + 8, 0xFFFFFFFFFFFFFFC0ull); });
    reject("section inside the directory", C, "S2", [&](Bytes& b) { put64(b, E(3) + 8, 128); });
    reject("WEIGHTS extends past EOF", C, "S2", [&](Bytes& b) { put64(b, E(4) + 8, g_lay.off[4] + 64); });
    reject("NODES overlaps TENSORS", C, "S4", [&](Bytes& b) { put64(b, E(3) + 8, g_lay.off[2]); });
    reject("WEIGHTS overlaps SOURCE_DIGEST", C, "S4", [&](Bytes& b) { put64(b, E(4) + 8, g_lay.off[4] - 64); });
    reject("duplicate section id", C, "S4", [&](Bytes& b) { put32(b, E(2), 1); });
    reject("duplicate SOURCE_DIGEST", C, "S4", [&](Bytes& b) { put32(b, E(1), 5); });
    reject("STRINGS not marked REQUIRED", C, "S5", [&](Bytes& b) { put32(b, E(1) + 4, 0); });
    reject("TENSORS replaced by unknown optional section", C, "S5", [&](Bytes& b) { put32(b, E(2), 9); put32(b, E(2) + 4, 0); });
    reject("TENSORS replaced by unknown REQUIRED section", ErrorCode::UnsupportedFeature, "S5", [&](Bytes& b) { put32(b, E(2), 9); });
    reject("SOURCE_DIGEST marked REQUIRED", C, "S5", [&](Bytes& b) { put32(b, E(5) + 4, 1); });
    reject("reserved section flag bit", C, "S5", [&](Bytes& b) { put32(b, E(3) + 4, 3); });
    reject("TENSORS count differs from header", C, "S6", [&](Bytes& b) { put32(b, E(2) + 24, 91); });
    reject("NODES count differs from header", C, "S6", [&](Bytes& b) { put32(b, E(3) + 24, 48); });
    reject("TENSORS size != count*record_size", C, "S6", [&](Bytes& b) { put64(b, E(2) + 16, g_lay.size[2] - 64); });
    reject("TENSORS record_size below 64", C, "S6", [&](Bytes& b) { put32(b, E(2) + 28, 63); });
    reject("NODES record_size below 96", C, "S6", [&](Bytes& b) { put32(b, E(3) + 28, 95); });
    reject("TENSORS record_size huge", C, "S6", [&](Bytes& b) { put32(b, E(2) + 28, 0xFFFFFFFFu); });
    reject("STRINGS count nonzero", C, "S6", [&](Bytes& b) { put32(b, E(1) + 24, 1); });
    reject("WEIGHTS record_size nonzero", C, "S6", [&](Bytes& b) { put32(b, E(4) + 28, 1); });
}

static void test_digest() {
    const ErrorCode C = ErrorCode::Corrupt;
    LoadOptions canon = fast();
    canon.require_canonical = true;
    auto E5 = [&] { return g_lay.entry[5]; };
    g_current = "unknown digest algorithm ignored";
    {
        Bytes b = g_base;
        put32(b, g_lay.digest(), 2);
        LoadResult r = load(b);
        CHECK(r.ok());
        if (r.ok()) {
            CHECK(!r.model->source_digest().has_value());
            CHECK_EQ(r.model->warnings().size(), size_t{1});
        }
    }
    g_current = "digest D6 (canonical)";
    {
        Bytes b = g_base;
        put32(b, g_lay.digest(), 2);
        LoadResult r = load(b, canon);
        CHECK(!r.ok() && r.error.check == "D6");
        Bytes c = g_base;                     // digest section removed (turned into an unknown optional section)
        put32(c, E5(), 88);
        LoadResult r1 = load(c);
        CHECK(r1.ok() && !r1.model->source_digest().has_value());
        LoadResult r2 = load(c, canon);
        CHECK(!r2.ok() && r2.error.check == "D6");
    }
    reject("digest size 40 for SHA-256", C, "D1", [&](Bytes& b) { put64(b, E5() + 16, 40); });
    reject("digest size 4", C, "D1", [&](Bytes& b) { put64(b, E5() + 16, 4); });
    reject("digest_length 16", C, "D2", [&](Bytes& b) { put32(b, g_lay.digest() + 4, 16); });
    reject("digest source_size 0", C, "D3", [&](Bytes& b) { put64(b, g_lay.digest() + 8, 0); });
    reject("digest directory count nonzero", C, "S7", [&](Bytes& b) { put32(b, E5() + 24, 1); });
    reject("digest section padding nonzero", C, "P1", [&](Bytes& b) { b[g_lay.digest() + 50] = 1; });
}

// --------------------------------------------------------------------------- malformed: strings and tensors
static void test_tensor_rejections() {
    const ErrorCode C = ErrorCode::Corrupt;
    auto T = [&](int i) { return g_lay.tensor(i); };
    reject("tensor name outside STRINGS", C, "T2", [&](Bytes& b) { put32(b, T(0) + 4, 0xFFFFFFFFu); put32(b, T(0) + 8, 10); });
    reject("tensor name runs past end of STRINGS", C, "T2", [&](Bytes& b) {
        put32(b, T(0) + 4, std::uint32_t(g_lay.size[1]) - 1); put32(b, T(0) + 8, 5);
    });
    reject("tensor name length 0", C, "T2", [&](Bytes& b) { put32(b, T(3) + 8, 0); });
    reject("tensor name length 256", C, "T2", [&](Bytes& b) { put32(b, T(3) + 8, 256); });
    reject("duplicate tensor names", C, "T2", [&](Bytes& b) {
        for (int i = 4; i < 12; ++i) b[T(2) + i] = b[T(1) + i];
    });
    reject("tensor name with NUL", C, "T2", [&](Bytes& b) { b[g_lay.strings() + 8] = 0; });
    reject("strings section truncated", C, "|T2|N6|", [&](Bytes& b) { put64(b, g_lay.entry[1] + 16, g_lay.size[1] - 60); });
    reject("tensor id field", C, "T1", [&](Bytes& b) { put32(b, T(5), 6); });
    reject("dtype INT32", ErrorCode::UnsupportedFeature, "T3", [&](Bytes& b) { put32(b, T(5) + 12, 2); });
    reject("dtype 0", ErrorCode::UnsupportedFeature, "T3", [&](Bytes& b) { put32(b, T(5) + 12, 0); });
    reject("rank 0", C, "T4", [&](Bytes& b) { put32(b, T(5) + 20, 0); });
    reject("rank 5", C, "T4", [&](Bytes& b) { put32(b, T(5) + 20, 5); });
    reject("dimension 0", C, "T4", [&](Bytes& b) { put32(b, T(1) + 24, 0); });
    reject("dimension above 2^24", C, "T4", [&](Bytes& b) { put32(b, T(1) + 24, (1u << 24) + 1); });
    reject("unused dimension nonzero", C, "T4", [&](Bytes& b) { put32(b, T(2) + 28, 1); });
    reject("element count overflows 32 bits", C, "T5", [&](Bytes& b) {
        for (int d = 0; d < 4; ++d) put32(b, T(43) + 24 + 4 * d, 1u << 24);
    });
    reject("num_elements wrong", C, "T5", [&](Bytes& b) { put32(b, T(1) + 56, 9409); });
    reject("kind 0", C, "T6", [&](Bytes& b) { put32(b, T(5) + 16, 0); });
    reject("kind 5", C, "T6", [&](Bytes& b) { put32(b, T(5) + 16, 5); });
    reject("two graph inputs, no output", C, "T6", [&](Bytes& b) { put32(b, T(91) + 16, 1); });
    reject("tensor reserved field", C, "P1", [&](Bytes& b) { put32(b, T(7) + 60, 1); });
    reject("constant data_size wrong", C, "T7", [&](Bytes& b) { put64(b, T(1) + 48, 37636); });
    reject("constant data_offset misaligned", C, "T7", [&](Bytes& b) { put64(b, T(2) + 40, 37636); });
    reject("constant data_offset at end of WEIGHTS", C, "T7", [&](Bytes& b) { put64(b, T(2) + 40, g_lay.size[4]); });
    reject("constant data_offset overflows", C, "T7", [&](Bytes& b) { put64(b, T(2) + 40, 0xFFFFFFFFFFFFFFC0ull); });
    reject("constant data_offset beyond WEIGHTS", C, "T7", [&](Bytes& b) { put64(b, T(2) + 40, g_lay.size[4] + 64); });
    reject("overlapping constants", C, "T9", [&](Bytes& b) { put64(b, T(2) + 40, 0); });
    reject("non-constant with data_offset", C, "T8", [&](Bytes& b) { put64(b, T(43) + 40, 0); });
    reject("non-constant with data_size", C, "T8", [&](Bytes& b) { put64(b, T(43) + 48, 4); });
}

// --------------------------------------------------------------------------- malformed: nodes and graph
static void test_node_rejections() {
    const ErrorCode C = ErrorCode::Corrupt;
    auto N = [&](int k) { return g_lay.node(k); };
    reject("node index field", C, "N1", [&](Bytes& b) { put32(b, N(4), 5); });
    reject("operator id 0", ErrorCode::UnsupportedFeature, "N1", [&](Bytes& b) { put32(b, N(4) + 4, 0); });
    reject("operator id 8", ErrorCode::UnsupportedFeature, "N1", [&](Bytes& b) { put32(b, N(4) + 4, 8); });
    reject("operator id 0xFFFFFFFF", ErrorCode::UnsupportedFeature, "N1", [&](Bytes& b) { put32(b, N(4) + 4, 0xFFFFFFFFu); });
    reject("Conv with 2 inputs", C, "N2", [&](Bytes& b) { put32(b, N(0) + 16, 2); });
    reject("Relu declared as 3-input", C, "N2", [&](Bytes& b) { put32(b, N(0) + 4, 2); });
    reject("two outputs", C, "N2", [&](Bytes& b) { put32(b, N(1) + 20, 2); });
    reject("node name outside STRINGS", C, "N6", [&](Bytes& b) { put32(b, N(0) + 8, 0xFFFFFFF0u); });
    reject("node name length 256", C, "N6", [&](Bytes& b) { put32(b, N(0) + 12, 256); });
    reject("empty node name with offset", C, "N6", [&](Bytes& b) { put32(b, N(0) + 12, 0); });
    reject("input tensor id out of range", C, "N3", [&](Bytes& b) { put32(b, N(1) + 24, 92); });
    reject("input tensor id 0xFFFFFFFF", C, "N3", [&](Bytes& b) { put32(b, N(1) + 24, 0xFFFFFFFFu); });
    reject("unused input slot not 0xFFFFFFFF", C, "N3", [&](Bytes& b) { put32(b, N(1) + 28, 0); });
    reject("output tensor id out of range", C, "N3", [&](Bytes& b) { put32(b, N(1) + 36, 92); });
    reject("unused output slot not 0xFFFFFFFF", C, "N3", [&](Bytes& b) { put32(b, N(1) + 40, 0); });
    reject("node reserved field", C, "P1", [&](Bytes& b) { put32(b, N(3) + 44, 1); });
    reject("node writes a constant", C, "N4", [&](Bytes& b) { put32(b, N(0) + 36, 1); });
    reject("node writes the graph input", C, "N4", [&](Bytes& b) { put32(b, N(0) + 36, 0); });
    reject("Conv weight is not constant", C, "N4", [&](Bytes& b) { put32(b, N(0) + 28, 0); });
    reject("two nodes produce one tensor", C, "G1", [&](Bytes& b) { put32(b, N(1) + 36, 43); });
    reject("node consumes a later tensor", C, "G2", [&](Bytes& b) { put32(b, N(1) + 24, 90); });
    reject("node consumes its own output", C, "G2", [&](Bytes& b) { put32(b, N(1) + 24, 44); });
    reject("Conv group 2", C, "N5", [&](Bytes& b) { put32(b, N(0) + 48 + 40, 2); });
    reject("Conv dilation 2", C, "N5", [&](Bytes& b) { put32(b, N(0) + 48 + 32, 2); });
    reject("Conv pad >= kernel", C, "N5", [&](Bytes& b) { put32(b, N(0) + 48 + 16, 7); });
    reject("Conv kernel 0", C, "N5", [&](Bytes& b) { put32(b, N(0) + 48, 0); });
    reject("Conv negative stride", C, "N5", [&](Bytes& b) { put32(b, N(0) + 48 + 8, 0xFFFFFFFFu); });
    reject("Conv unused attr word", C, "N5", [&](Bytes& b) { put32(b, N(0) + 48 + 44, 1); });
    reject("Relu with attribute", C, "N5", [&](Bytes& b) { put32(b, N(1) + 48, 1); });
    reject("MaxPool ceil_mode 1", C, "N5", [&](Bytes& b) { put32(b, N(2) + 48 + 40, 1); });
    reject("Gemm alpha 2.0", C, "N5", [&](Bytes& b) { put32(b, N(48) + 48 + 8, 0x40000000u); });
    reject("Gemm transA 1", C, "N5", [&](Bytes& b) { put32(b, N(48) + 48, 1); });
    reject("ReduceMean axes unordered", C, "N5", [&](Bytes& b) { put32(b, N(46) + 48 + 8, 3); put32(b, N(46) + 48 + 12, 2); });
    reject("ReduceMean axis 4", C, "N5", [&](Bytes& b) { put32(b, N(46) + 48 + 12, 4); });
    reject("ReduceMean num_axes 5", C, "N5", [&](Bytes& b) { put32(b, N(46) + 48 + 4, 5); });
    reject("Reshape dim 0", C, "N5", [&](Bytes& b) { put32(b, N(47) + 48 + 4, 0); });
    reject("Reshape rank 5", C, "N5", [&](Bytes& b) { put32(b, N(47) + 48, 5); });
    // Reshape target whose element count overflows u64 (4 x 0x7FFFFFFF > 2^64): must fail at G6 itself,
    // not later at G5. (Attribute dims are only constrained to >= 1 by N5.)
    {
        g_current = "Reshape attribute product overflows u64";
        Bytes b = g_base;
        put32(b, N(47) + 48, 4);
        for (int i = 0; i < 4; ++i) put32(b, N(47) + 52 + 4 * i, 0x7FFFFFFFu);
        LoadResult r = load(b);
        CHECK(!r.ok());
        CHECK(r.error.code == ErrorCode::Corrupt && r.error.check == "G6" && r.error.location == "node 47");
        CHECK(r.error.message.find("overflow") != std::string::npos);
        // a plain mismatch is still reported as G6, with the mismatch message
        Bytes c = g_base;
        put32(c, N(47) + 56, 513);
        LoadResult m = load(c);
        CHECK(!m.ok() && m.error.check == "G6" && m.error.message.find("mismatch") != std::string::npos);
    }
    // shape rules (G6)
    reject("Conv stride changed (shape mismatch)", C, "G6", [&](Bytes& b) { put32(b, N(0) + 48 + 8, 1); put32(b, N(0) + 48 + 12, 1); });
    reject("declared output dims inconsistent", C, "G6", [&](Bytes& b) {
        put32(b, g_lay.tensor(43) + 24 + 12, 113);
        put32(b, g_lay.tensor(43) + 56, 64u * 112u * 113u);
    });
    reject("Add shape mismatch", C, "G6", [&](Bytes& b) {  // tensor 49 (node 6 output) given a different shape
        put32(b, g_lay.tensor(49) + 24 + 4, 65);
        put32(b, g_lay.tensor(49) + 56, 65u * 56u * 56u);
    });
    // structurally valid graphs that are not ResNet-18 (G5)
    reject("Add inputs swapped", ErrorCode::UnsupportedModel, "G5", [&](Bytes& b) { put32(b, N(6) + 24, 45); put32(b, N(6) + 28, 48); });
    reject("two convs exchange weights", ErrorCode::UnsupportedModel, "G5", [&](Bytes& b) {
        const std::uint32_t w3 = get32(b, N(3) + 28), w5 = get32(b, N(5) + 28);
        put32(b, N(3) + 28, w5); put32(b, N(5) + 28, w3);
    });
    reject("constant shared by two convs (unused weight)", C, "G4", [&](Bytes& b) { put32(b, N(5) + 28, get32(b, N(3) + 28)); });
}

static void test_padding_rejections() {
    const ErrorCode C = ErrorCode::Corrupt;
    reject("directory padding nonzero", C, "P1", [&](Bytes& b) { b[300] = 1; });
    reject("STRINGS padding nonzero", C, "P1", [&](Bytes& b) { b[g_lay.strings() + g_lay.size[1] + 3] = 1; });
    reject("NODES padding nonzero", C, "P1", [&](Bytes& b) { b[g_lay.nodes() + g_lay.size[3] + 1] = 1; });
    reject("last weight padding nonzero", C, "P1", [&](Bytes& b) { b[g_lay.weights() + g_lay.size[4] - 1] = 1; });
    // Move the directory to offset 136: bytes [128,136) lie between header_size and the directory and must be zero.
    auto move_directory = [](Bytes& b) {
        std::memmove(b.data() + 136, b.data() + 128, 160);
        std::memset(b.data() + 128, 0, 8);
        put64(b, 32, 136);
    };
    accept("directory moved to offset 136", move_directory);
    reject("gap between header_size and directory nonzero", C, "P1", [&](Bytes& b) { move_directory(b); b[131] = 1; });
}

// --------------------------------------------------------------------------- file API, limits, buffer
static void test_file_api() {
    g_current = "file api";
    namespace fs = std::filesystem;
    LoadResult missing = load_model("definitely/does/not/exist.cvrt");
    CHECK(!missing.ok() && missing.error.code == ErrorCode::Io);
    LoadResult dir = load_model(fs::temp_directory_path());
    CHECK(!dir.ok() && dir.error.code == ErrorCode::Io);

    const fs::path tmp = fs::temp_directory_path() / "convrt_loader_test";
    fs::create_directories(tmp);
    const fs::path trunc = tmp / "truncated.cvrt", empty = tmp / "empty.cvrt", good = tmp / "copy.cvrt";
    {
        std::ofstream(trunc, std::ios::binary).write(reinterpret_cast<const char*>(g_base.data()), 100000);
        std::ofstream(empty, std::ios::binary);
        std::ofstream(good, std::ios::binary).write(reinterpret_cast<const char*>(g_base.data()), static_cast<std::streamsize>(g_base.size()));
    }
    LoadResult t = load_model(trunc);
    CHECK(!t.ok() && t.error.check == "H6" && t.error.code == ErrorCode::Corrupt);
    LoadResult e = load_model(empty);
    CHECK(!e.ok() && e.error.check == "H1");
    LoadResult g = load_model(good);
    CHECK(g.ok());
    if (g.ok()) CHECK(std::memcmp(g.model->weights_base(), g_base.data() + g_lay.weights(), g.model->weights_size()) == 0);
    LoadOptions small;
    small.max_file_size = 1000000;
    LoadResult big = load_model(good, small);
    CHECK(!big.ok() && big.error.code == ErrorCode::UnsupportedFeature && big.error.check == "F1");
    LoadResult bigm = load_model_from_memory(g_base.data(), g_base.size(), small);
    CHECK(!bigm.ok() && bigm.error.check == "F1");
    CHECK(!load_model_from_memory(nullptr, 5).ok());
    CHECK(!load_model_from_memory(nullptr, 0).ok());
    std::error_code ec;
    fs::remove_all(tmp, ec);
    g_current = "error text";
    LoadResult bad = load(([] { Bytes b = g_base; b[g_lay.tensor(5) + 12] = 2; return b; })());
    CHECK(!bad.ok());
    const std::string d = bad.error.describe();
    CHECK(d.find("UnsupportedFeature") != std::string::npos && d.find("T3") != std::string::npos && d.find("tensor 5") != std::string::npos);
}

static bool same_model(const Model& a, const Model& b) {
    if (a.name() != b.name() || a.tensors().size() != b.tensors().size() || a.nodes().size() != b.nodes().size()) return false;
    if (a.header().file_size != b.header().file_size || a.header().file_crc32 != b.header().file_crc32) return false;
    if (a.sections().size() != b.sections().size() || a.weights_size() != b.weights_size()) return false;
    for (size_t i = 0; i < a.tensors().size(); ++i) {
        const TensorInfo &x = a.tensors()[i], &y = b.tensors()[i];
        if (x.name != y.name || x.kind != y.kind || x.dims != y.dims || x.data_offset != y.data_offset || x.data_size != y.data_size) return false;
    }
    for (size_t i = 0; i < a.nodes().size(); ++i) {
        const NodeInfo &x = a.nodes()[i], &y = b.nodes()[i];
        if (x.op != y.op || x.name != y.name || x.inputs != y.inputs || x.output != y.output || x.attrs.index() != y.attrs.index()) return false;
    }
    return std::memcmp(a.weights_base(), b.weights_base(), a.weights_size()) == 0;
}

static void test_file_image_alignment() {
    g_current = "aligned file image";
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "convrt_loader_test_aligned";
    fs::create_directories(tmp);
    const fs::path file = tmp / "model.cvrt";
    std::ofstream(file, std::ios::binary).write(reinterpret_cast<const char*>(g_base.data()), static_cast<std::streamsize>(g_base.size()));

    // 1. the internal reader hands back a 64-byte-aligned image of exactly the file's bytes
    AlignedBuffer image = detail::read_file_aligned(file, std::uint64_t{1} << 30);
    CHECK_EQ(reinterpret_cast<std::uintptr_t>(image.data()) % 64, std::uintptr_t{0});
    CHECK_EQ(image.size(), g_base.size());
    CHECK(std::memcmp(image.data(), g_base.data(), g_base.size()) == 0);
    // its failure modes are clean LoadErrors
    try { (void)detail::read_file_aligned(tmp / "missing.cvrt", 1 << 30); CHECK(false); }
    catch (const LoadError& e) { CHECK(e.code == ErrorCode::Io); }
    try { (void)detail::read_file_aligned(file, 1000); CHECK(false); }
    catch (const LoadError& e) { CHECK(e.code == ErrorCode::UnsupportedFeature && e.check == "F1"); }

    // 2. file-based load works and its weights are aligned
    LoadResult from_file = load_model(file);
    CHECK(from_file.ok());
    // 3. in-memory load from an intentionally misaligned pointer still works, weights still aligned
    Bytes shifted(g_base.size() + 1);
    std::memcpy(shifted.data() + 1, g_base.data(), g_base.size());
    const void* odd = shifted.data() + 1;
    CHECK(odd != nullptr);
    LoadResult from_mem = load_model_from_memory(odd, g_base.size(), LoadOptions{});
    CHECK(from_mem.ok());
    if (from_file.ok() && from_mem.ok()) {
        for (const TensorInfo& t : from_file.model->tensors()) {
            if (t.kind != TensorKind::Constant) continue;
            CHECK_EQ(reinterpret_cast<std::uintptr_t>(from_file.model->weight_data(t.id)) % 64, std::uintptr_t{0});
            CHECK_EQ(reinterpret_cast<std::uintptr_t>(from_mem.model->weight_data(t.id)) % 64, std::uintptr_t{0});
        }
        // 4. both paths give equivalent metadata and weights
        CHECK(same_model(*from_file.model, *from_mem.model));
        CHECK(from_file.model->weights_base() != from_mem.model->weights_base());  // each model owns its own block
    }
    std::error_code ec;
    fs::remove_all(tmp, ec);
}

static void test_aligned_buffer() {
    g_current = "aligned buffer";
    for (size_t n : {size_t{0}, size_t{1}, size_t{63}, size_t{64}, size_t{65}, size_t{4000}, size_t{1} << 20}) {
        AlignedBuffer b = AlignedBuffer::allocate(n);
        CHECK(!b.empty());
        CHECK_EQ(reinterpret_cast<std::uintptr_t>(b.data()) % 64, std::uintptr_t{0});
        CHECK_EQ(b.size(), n);
        if (n % 64 != 0) CHECK(b.data()[n] == 0 && b.data()[(n / 64 + 1) * 64 - 1] == 0);  // zeroed tail
    }
    AlignedBuffer huge = AlignedBuffer::allocate(SIZE_MAX);          // overflow of the rounding
    CHECK(huge.empty());
    AlignedBuffer huge2 = AlignedBuffer::allocate(SIZE_MAX / 2);     // allocation failure, no throw
    CHECK(huge2.empty());
    AlignedBuffer a = AlignedBuffer::allocate(128);
    std::uint8_t* p = a.data();
    AlignedBuffer c = std::move(a);
    CHECK(a.empty() && c.data() == p);
    AlignedBuffer d;
    d = std::move(c);
    CHECK(c.empty() && d.data() == p && d.size() == 128);
    d = std::move(d);  // self-move must not free
    CHECK(d.data() == p);
}

static void test_weight_bit_patterns() {
    g_current = "weight bit patterns";
    Bytes b = g_base;
    const std::uint32_t pats[4] = {0x7FA00001u, 0x80000000u, 0x00000001u, 0xFFC12345u};  // sNaN, -0.0, denormal, NaN payload
    for (int i = 0; i < 4; ++i) put32(b, g_lay.weights() + 4 * i, pats[i]);
    LoadResult r = load(b);
    CHECK(r.ok());
    if (r.ok()) {
        std::uint32_t got[4];
        std::memcpy(got, r.model->weight_data(1), 16);
        for (int i = 0; i < 4; ++i) CHECK_EQ(got[i], pats[i]);
    }
}

static void test_no_leaks_and_repeat() {
    g_current = "repeat load";
    // Failing and succeeding loads release everything; the CRT debug heap checks it in Debug builds.
    { Bytes b = g_base; b[0] ^= 1; (void)load(b); }      // warm-up so lazily allocated statics do not count
    { LoadResult w = load(g_base); (void)w; }
#ifdef _DEBUG
    _CrtMemState s1, s2, diff;
    _CrtMemCheckpoint(&s1);
#endif
    for (int i = 0; i < 3; ++i) {
        LoadResult ok = load(g_base);
        CHECK(ok.ok());
        Bytes b = g_base;
        put32(b, g_lay.tensor(10) + 12, 7);
        LoadResult bad = load(b);
        CHECK(!bad.ok());
    }
#ifdef _DEBUG
    _CrtMemCheckpoint(&s2);
    CHECK(!_CrtMemDifference(&diff, &s1, &s2));
#endif
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: test_loader <resnet18.cvrt>\n");
        return 2;
    }
    g_base = read_file(argv[1]);
    if (g_base.size() < 12992) {
        std::printf("cannot read the official model '%s' (run python/convert_to_cvrt.py first)\n", argv[1]);
        return 2;
    }
    g_lay = read_layout(g_base);

    struct Case { const char* name; void (*fn)(); };
    const Case cases[] = {
        {"official model", test_official_model},
        {"unaligned input image", test_input_alignment_and_cursor},
        {"generic vs canonical", test_generic_vs_canonical},
        {"header rejections", test_header_rejections},
        {"checksum", test_checksum},
        {"section rejections", test_section_rejections},
        {"source digest", test_digest},
        {"tensor rejections", test_tensor_rejections},
        {"node/graph rejections", test_node_rejections},
        {"padding rejections", test_padding_rejections},
        {"file api and limits", test_file_api},
        {"aligned file image", test_file_image_alignment},
        {"aligned buffer", test_aligned_buffer},
        {"weight bit patterns", test_weight_bit_patterns},
        {"repeat load / leaks", test_no_leaks_and_repeat},
    };
    for (const Case& c : cases) {
        ++g_tests;
        const int before = g_failures;
        g_current = c.name;
        try {
            c.fn();
        } catch (const LoadError& e) {
            ++g_failures;
            std::printf("  FAIL [%s] escaped LoadError: %s\n", c.name, e.describe().c_str());
        } catch (const std::exception& e) {
            ++g_failures;
            std::printf("  FAIL [%s] exception: %s\n", c.name, e.what());
        }
        std::printf("%-28s %s\n", c.name, g_failures == before ? "ok" : "FAILED");
    }
    std::printf("\n%d groups, %d checks, %d failures\n", g_tests, g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
