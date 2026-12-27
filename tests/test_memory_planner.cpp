// Phase 13: the static memory planner on synthetic graphs (no model needed). Plans are checked three ways: exact expected offsets on small graphs,
// verify_plan(), and a byte-level simulation written independently of both.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#include "runtime/memory_planner.h"

using namespace convrt::runtime;

static int g_checks = 0, g_failures = 0;
#define CHECK(cond)                                               \
    do {                                                          \
        ++g_checks;                                               \
        if (!(cond)) {                                            \
            ++g_failures;                                         \
            std::printf("  FAIL line %d: %s\n", __LINE__, #cond); \
        }                                                         \
    } while (0)
#define CHECK_ERROR(st, want, text)                                                                           \
    do {                                                                                                      \
        const Status s_ = (st);                                                                               \
        ++g_checks;                                                                                           \
        if (s_.code != (want) || std::strstr(s_.what(), text) == nullptr) {                                   \
            ++g_failures;                                                                                     \
            std::printf("  FAIL line %d: got %s '%s'\n", __LINE__, to_string(s_.code), s_.what());            \
        }                                                                                                     \
    } while (0)

// Small graph builder. Tensor 0 is always the graph input.
struct G {
    PlanGraph g;
    G() { g.tensors.push_back({PlanKind::External, 64}); }
    u32 constant(u64 bytes) { g.tensors.push_back({PlanKind::Constant, bytes}); return static_cast<u32>(g.tensors.size() - 1); }
    u32 node(std::initializer_list<u32> in, u64 bytes, bool alias = false) {
        g.tensors.push_back({PlanKind::Intermediate, bytes});
        PlanNode n;
        for (u32 i : in) n.inputs[n.num_inputs++] = i;
        n.output = static_cast<u32>(g.tensors.size() - 1);
        n.alias = alias;
        g.nodes.push_back(n);
        return n.output;
    }
    u32 view(u32 in) { return node({in}, g.tensors[in].bytes, true); }
    void output(u32 id) { g.tensors[id].kind = PlanKind::Output; }
};

// Executes the plan on a map of 64-byte blocks: every node stamps its output's blocks with its tensor id; every read (and the final read of the
// output) must still find the stamp of the tensor whose storage it uses. Returns the number of violations.
static int simulate(const PlanGraph& g, const MemoryPlan& p) {
    std::vector<u32> arena(static_cast<std::size_t>(p.arena_bytes / 64), kNoTensor);
    std::vector<u32> stamp(g.tensors.size(), kNoTensor);  // whose stamp a tensor's bytes carry
    int bad = 0;
    auto check = [&](u32 id) {
        const TensorAllocation& t = p.tensors[id];
        if (!t.planned) return;
        for (u64 b = t.offset / 64; b < (t.offset + t.bytes + 63) / 64; ++b) bad += arena[static_cast<std::size_t>(b)] != stamp[id];
    };
    for (const PlanNode& nd : g.nodes) {
        const TensorAllocation& t = p.tensors[nd.output];
        if (nd.alias) stamp[nd.output] = stamp[nd.inputs[0]];
        else {
            stamp[nd.output] = nd.output;
            for (u64 b = t.offset / 64; b < (t.offset + t.bytes + 63) / 64; ++b) arena[static_cast<std::size_t>(b)] = nd.output;
        }
        for (u32 i = 0; i < nd.num_inputs; ++i) check(nd.inputs[i]);  // after the write: an output overlapping its own input is caught
    }
    for (u32 id = 0; id < g.tensors.size(); ++id) if (g.tensors[id].kind == PlanKind::Output) check(id);
    return bad;
}

static MemoryPlan planned(const PlanGraph& g) {
    MemoryPlan p;
    const Status st = plan_memory(g, p);
    CHECK(st.ok());
    if (!st.ok()) { std::printf("    %s\n", st.what()); return p; }
    const Status v = verify_plan(g, p);
    CHECK(v.ok());
    if (!v.ok()) std::printf("    %s\n", v.what());
    CHECK(simulate(g, p) == 0);
    CHECK(p.arena_bytes >= p.peak_live_bytes && p.arena_bytes % 64 == 0);
    for (const TensorAllocation& t : p.tensors) if (t.planned) CHECK(t.offset % 64 == 0 && t.offset + t.bytes <= p.arena_bytes);
    return p;
}

static void test_lifetimes() {
    G b;  // chain: a, c and e have the lifetimes [0,1], [1,2], [2,3]; the output outlives the last node
    const u32 w = b.constant(4096), a = b.node({0, w}, 1000), c = b.node({a, w}, 1000), e = b.node({c}, 1000), out = b.node({e}, 40);
    b.output(out);
    const MemoryPlan p = planned(b.g);
    CHECK(p.tensors[a].first_use == 0 && p.tensors[a].last_use == 1 && p.tensors[a].release == 1);
    CHECK(p.tensors[c].first_use == 1 && p.tensors[c].last_use == 2 && p.tensors[e].release == 3);
    CHECK(p.tensors[out].first_use == 3 && p.tensors[out].last_use == 4 && p.node_count == 4);
    CHECK(p.tensors[a].offset == p.tensors[e].offset);  // [0,1] and [2,3] do not touch: shared
    CHECK(p.tensors[a].offset != p.tensors[c].offset);  // a is still read by the node that writes c
    CHECK(p.tensors[a].shared && p.tensors[e].shared && p.tensors[c].reserved == 1024);
    CHECK(p.arena_bytes == 2048 && p.peak_live_bytes == 2048 && p.unshared_bytes == 3040);  // two of the 1024-byte slots; the output reuses c's
    CHECK(p.allocations == 4 && p.reused_allocations == 2 && p.aliases == 0);
    // the graph input and the constant are not in the arena
    CHECK(!p.tensors[0].planned && !p.tensors[w].planned && p.tensors[0].reserved == 0 && p.tensors[w].reserved == 0);

    G m;  // a residual block: the skip tensor is read by nodes 1 and 3 and must survive node 2
    const u32 s = m.node({0}, 640), x = m.node({s}, 640), y = m.node({x}, 640), z = m.node({y, s}, 640), q = m.node({z}, 640);
    m.output(q);
    const MemoryPlan r = planned(m.g);
    CHECK(r.tensors[s].last_use == 3 && r.arena_bytes == 3 * 640);
    CHECK(r.tensors[y].offset != r.tensors[s].offset && r.tensors[z].offset != r.tensors[s].offset);
    CHECK(r.tensors[z].offset == r.tensors[x].offset);

    G u;  // a result nobody reads still needs memory while it is written, and only then
    const u32 k = u.node({0}, 128), dead = u.node({k}, 256), l = u.node({k}, 256);
    u.output(l);
    const MemoryPlan d = planned(u.g);
    CHECK(d.tensors[dead].last_use == 1 && d.tensors[dead].offset == d.tensors[l].offset && d.arena_bytes == 384);

    G v;  // the output is also read by a later node, and later nodes must not reuse it
    const u32 o1 = v.node({0}, 256), after1 = v.node({o1}, 256), after2 = v.node({after1}, 256);
    v.output(o1);
    const MemoryPlan f = planned(v.g);
    CHECK(f.tensors[o1].last_use == 3 && f.tensors[after1].offset != f.tensors[o1].offset && f.tensors[after2].offset != f.tensors[o1].offset);

    CHECK(planned(PlanGraph{}).arena_bytes == 0);
}

static void test_best_fit() {
    // Two long-lived tensors separate a large and a small gap. The late 200-byte tensor fits both and must take the small one.
    G b;
    const u32 big = b.node({0}, 1024), sep1 = b.node({0}, 960), small = b.node({0}, 320), sep2 = b.node({0}, 256);
    const u32 last = b.node({big, small}, 64);       // big and small die here
    const u32 late = b.node({last}, 200);
    const u32 fin = b.node({sep1, sep2, late}, 64);  // both separators live to here
    b.output(fin);
    const MemoryPlan p = planned(b.g);
    CHECK(p.tensors[big].offset == 0 && p.tensors[sep1].offset == 1024 && p.tensors[small].offset == 1984 && p.tensors[sep2].offset == 2304);
    CHECK(p.tensors[late].offset == p.tensors[small].offset);  // not offset 0, although that gap comes first
    CHECK(p.tensors[fin].offset == p.tensors[late].offset + 256);  // and the 64 bytes left of that gap are the best fit for the last one
    CHECK(p.arena_bytes == 2560 + 64 && p.tensors[late].reserved == 256);

    G c;  // different sizes in the same memory: a large tensor covers two finished smaller ones
    const u32 s1 = c.node({0}, 512), s2 = c.node({0}, 512), j = c.node({s1, s2}, 64), large = c.node({j}, 1024);
    c.output(large);
    const MemoryPlan q = planned(c.g);
    CHECK(q.arena_bytes == 1088 && q.tensors[large].shared && q.tensors[s1].shared && q.tensors[s2].shared && !q.tensors[j].shared);
}

static void test_alignment_and_zero_size() {
    G b;
    std::vector<u32> t;
    for (u64 bytes : {1, 63, 64, 65, 127, 4}) t.push_back(b.node({0}, bytes));
    const u32 j1 = b.node({t[0], t[1], t[2]}, 4), j2 = b.node({t[3], t[4], t[5]}, 4), o = b.node({j1, j2}, 4);
    b.output(o);
    const MemoryPlan p = planned(b.g);
    CHECK(p.tensors[t[0]].reserved == 64 && p.tensors[t[2]].reserved == 64 && p.tensors[t[3]].reserved == 128 && p.tensors[t[4]].reserved == 128);

    G z;  // zero-sized tensors: valid entries that occupy nothing, wherever they appear
    const u32 e = z.node({0}, 0), a = z.node({e}, 100), e2 = z.node({a}, 0), av = z.view(e2), r = z.node({a, av}, 100);
    z.output(r);
    const MemoryPlan q = planned(z.g);
    CHECK(q.tensors[e].planned && q.tensors[e].reserved == 0 && q.tensors[e].offset == 0 && !q.tensors[e].shared && q.arena_bytes == 256 && q.allocations == 4);
}

static void test_overflow() {
    const u64 half = u64{1} << 63;
    MemoryPlan keep = planned(PlanGraph{});
    keep.arena_bytes = 12345;  // marker: failures leave the output alone
    G a;
    a.node({0}, UINT64_MAX - 10);
    CHECK_ERROR(plan_memory(a.g, keep), StatusCode::InvalidShape, "size of tensor 1 overflows when aligned");
    G b;  // both live at once: the second one's end would wrap
    const u32 x = b.node({0}, half), y = b.node({x}, half);
    CHECK_ERROR(plan_memory(b.g, keep), StatusCode::InvalidShape, "overflows at tensor 2");
    b.node({x, y}, 64);
    CHECK_ERROR(plan_memory(b.g, keep), StatusCode::InvalidShape, "total size");
    CHECK(keep.arena_bytes == 12345 && keep.tensors.empty());
    G c;  // the largest representable sum is accepted, with correct arithmetic at the very end of the range
    const u32 m = c.node({0}, half), n = c.node({m}, half - 64);
    MemoryPlan p;
    CHECK(plan_memory(c.g, p).ok() && verify_plan(c.g, p).ok());
    CHECK(p.tensors[m].offset == 0 && p.tensors[n].offset == half && p.arena_bytes == UINT64_MAX - 63);
}

static void test_aliases() {
    G b;  // a -> v1 -> v2 (chained views), and v3, a second view of a; the last reader of any of them releases a
    const u32 a = b.node({0}, 512), v1 = b.view(a), v2 = b.view(v1), v3 = b.view(a);
    const u32 other = b.node({v3}, 512), use = b.node({v2, other}, 512), fin = b.node({use}, 512);
    b.output(fin);
    const MemoryPlan p = planned(b.g);
    for (u32 v : {v1, v2, v3}) {
        CHECK(p.tensors[v].alias && p.tensors[v].planned && p.tensors[v].storage == a && p.tensors[v].offset == p.tensors[a].offset);
        CHECK(p.tensors[v].reserved == 0 && p.tensors[v].release == 5 && p.tensors[v].shared == p.tensors[a].shared);
    }
    CHECK(p.tensors[a].last_use == 3 && p.tensors[a].release == 5 && p.tensors[v3].last_use == 4 && p.aliases == 3 && p.allocations == 4);
    CHECK(p.tensors[other].offset != p.tensors[a].offset && p.tensors[use].offset != p.tensors[a].offset && p.tensors[fin].offset == p.tensors[a].offset);

    G o;  // the graph output is a view: its source must survive to the end
    const u32 s = o.node({0}, 256), view = o.view(s), t = o.node({view}, 256), t2 = o.node({t}, 256);
    o.output(view);
    const MemoryPlan q = planned(o.g);
    CHECK(q.tensors[s].release == 4 && q.tensors[t].offset != q.tensors[s].offset && q.tensors[t2].offset != q.tensors[s].offset);

    G e;  // views of the graph input and of a constant stay outside the arena
    const u32 w = e.constant(128), iv = e.view(0), wv = e.view(w), r = e.node({iv, wv}, 64);
    e.output(r);
    const MemoryPlan k = planned(e.g);
    CHECK(!k.tensors[iv].planned && !k.tensors[wv].planned && k.tensors[iv].storage == 0 && k.tensors[wv].storage == w && k.arena_bytes == 64 && k.aliases == 0);
}

static void test_invalid_graphs() {
    MemoryPlan p;
    auto base = [] { G b; const u32 a = b.node({0}, 64), c = b.node({a}, 64); b.output(b.node({a, c}, 64)); return b.g; };
    CHECK(plan_memory(base(), p).ok());
    const MemoryPlan before = p;
    const auto IP = StatusCode::InvalidParameter;
    PlanGraph g = base(); g.nodes[1].inputs[0] = 99;       CHECK_ERROR(plan_memory(g, p), IP, "node 1: input 0 refers to unknown tensor 99");
    g = base(); g.nodes[1].inputs[0] = 3;                  CHECK_ERROR(plan_memory(g, p), IP, "not produced by an earlier node");  // forward reference
    g = base(); g.nodes[1].inputs[0] = 2;                  CHECK_ERROR(plan_memory(g, p), IP, "not produced by an earlier node");  // its own output
    g = base(); g.nodes[1].num_inputs = 4;                 CHECK_ERROR(plan_memory(g, p), IP, "4 inputs");
    g = base(); g.nodes[1].output = 77;                    CHECK_ERROR(plan_memory(g, p), IP, "unknown output tensor 77");
    g = base(); g.nodes[1].output = 0;                     CHECK_ERROR(plan_memory(g, p), IP, "input or a constant");
    g = base(); g.nodes[2].output = 1;                     CHECK_ERROR(plan_memory(g, p), IP, "tensor 1 is produced twice");
    g = base(); g.tensors.push_back({});                   CHECK_ERROR(plan_memory(g, p), IP, "tensor 4 is never produced");
    g = base(); g.nodes[1].alias = true; g.nodes[1].num_inputs = 0; CHECK_ERROR(plan_memory(g, p), IP, "alias without an input");
    g = base(); g.nodes[1].alias = true; g.tensors[2].bytes = 32;   CHECK_ERROR(plan_memory(g, p), IP, "alias tensor 2 has 32 bytes but its source 1 has 64");
    g = base(); g.nodes[1].alias = true; g.nodes[1].inputs[0] = 2;  CHECK_ERROR(plan_memory(g, p), IP, "not produced");  // a view of itself
    CHECK(format_plan(p) == format_plan(before) && p.tensors.size() == 4);
}

static void test_verify_detects_bad_plans() {
    G b;
    const u32 a = b.node({0}, 640), v = b.view(a), c = b.node({a}, 640), d = b.node({c, v}, 640), e = b.node({d}, 640);
    b.output(e);
    const MemoryPlan good = planned(b.g);
    MemoryPlan p = good; p.tensors[c].offset = p.tensors[a].offset;                 CHECK_ERROR(verify_plan(b.g, p), StatusCode::Aliasing, "over tensor 1");
    p = good; p.tensors[a].offset += 64; p.tensors[v].offset += 64;                 CHECK_ERROR(verify_plan(b.g, p), StatusCode::Aliasing, "still needed");  // a partial overlap
    p = good; p.tensors[v].offset += 64;                                            CHECK_ERROR(verify_plan(b.g, p), StatusCode::Aliasing, "does not coincide");
    p = good; p.tensors[c].offset += 4;                                             CHECK_ERROR(verify_plan(b.g, p), StatusCode::InvalidParameter, "not aligned");
    p = good; p.arena_bytes -= 64;                                                  CHECK_ERROR(verify_plan(b.g, p), StatusCode::InvalidShape, "outside the arena");
    p = good; p.tensors[c].offset = ~u64{63};                                       CHECK_ERROR(verify_plan(b.g, p), StatusCode::InvalidShape, "outside the arena");
    p = good; p.tensors[0].planned = true;                                          CHECK_ERROR(verify_plan(b.g, p), StatusCode::InvalidParameter, "input or a constant");
    p = good; p.tensors[c].bytes = 64;                                              CHECK_ERROR(verify_plan(b.g, p), StatusCode::InvalidShape, "size differs");
    p = good; p.tensors[c].planned = false;                                         CHECK_ERROR(verify_plan(b.g, p), StatusCode::InvalidParameter, "no memory");
    p = good; p.tensors.pop_back();                                                 CHECK_ERROR(verify_plan(b.g, p), StatusCode::InvalidParameter, "differ in size");
}

static void test_random_graphs() {
    u64 state = 13;
    auto rnd = [&](u64 n) { state = state * 6364136223846793005ull + 1442695040888963407ull; return (state >> 33) % n; };
    double worst = 0;
    int optimal = 0;
    const int graphs = 2000;
    for (int i = 0; i < graphs; ++i) {
        G b;
        if (rnd(2)) b.constant(rnd(1000));
        const u32 first = static_cast<u32>(b.g.tensors.size());
        const int nodes = 1 + static_cast<int>(rnd(40));
        for (int k = 0; k < nodes; ++k) {
            const u32 have = static_cast<u32>(b.g.tensors.size());
            auto pick = [&] { return rnd(3) ? have - 1 - static_cast<u32>(rnd(std::min<u32>(have, 3))) : static_cast<u32>(rnd(have)); };  // mostly recent tensors
            const u64 r = rnd(10);
            if (r < 2) b.view(pick());
            else if (r < 6) b.node({pick()}, rnd(20) ? rnd(5000) : 0);
            else b.node({pick(), pick()}, rnd(5000));
        }
        b.output(first + static_cast<u32>(rnd(static_cast<u64>(nodes))));
        const int before = g_failures;
        const MemoryPlan p = planned(b.g);
        MemoryPlan again;
        CHECK(plan_memory(b.g, again).ok() && format_plan(p) == format_plan(again));  // determinism
        if (g_failures != before) { std::printf("  random graph %d\n%s", i, format_plan(p).c_str()); return; }
        optimal += p.arena_bytes == p.peak_live_bytes;
        if (p.peak_live_bytes) worst = std::max(worst, static_cast<double>(p.arena_bytes) / static_cast<double>(p.peak_live_bytes));
    }
    std::printf("  %d random graphs: arena equals the live-bytes lower bound in %d, worst ratio %.3f\n", graphs, optimal, worst);
}

int main() {
    test_lifetimes();
    test_best_fit();
    test_alignment_and_zero_size();
    test_overflow();
    test_aliases();
    test_invalid_graphs();
    test_verify_detects_bad_plans();
    test_random_graphs();
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
