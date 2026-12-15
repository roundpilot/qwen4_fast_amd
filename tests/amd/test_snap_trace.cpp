// CPU-only test for csrc/amd/snap_trace.hpp; with --emit <dir> it writes steps.jsonl, tree.jsonl and s.q4snap for tools.amd.
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>
#include <filesystem>
#include <fstream>
#include <sstream>
#if defined(__unix__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "amd/snap_trace.hpp"

using namespace q4amd;
namespace fs = std::filesystem;

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__); ++g_fail; } } while (0)

static void write_trace(const std::string& dir, std::string& err) {
    TraceWriter t;
    if (!t.open(dir, err)) return;
    const int64_t in0[1] = {760}, out0[1] = {2614};
    t.begin("nospec", 24, 1);
    t.ids("in_ids", in0, 1);
    t.ids("out_ids", out0, 1);
    int tid[64]; float tl[64];
    for (int i = 0; i < 64; ++i) { tid[i] = i; tl[i] = i == 0 ? 0.1f : (float)(64 - i); }
    t.top64(tid, tl, 1);
    t.hash("gdn_state", 0x0123456789abcdefull);
    t.hash("kv_rows", 1);
    t.end(1, 5.31);
    const int64_t in1[2] = {5, 6};
    t.begin("draft", 25, 2);
    t.ids("in_ids", in1, 2);
    const float conf[2] = {0.5f, 0.25f};
    t.floats("conf", conf, 2);
    t.end(0, 1.5);
    const int u[3] = {7, 8, 9};
    t.begin("verify", 25, 0);
    t.ids("in_ids", nullptr, 0);
    t.ints("u", u, 3);
    t.str("u_path", "non_fused");
    t.hash_text("idx_keys_rows", "skipped on tree verify");
    t.end(2, 2.0);
    const float nf[3] = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
    t.begin("nospec", 26, 0);
    t.ids("in_ids", nullptr, 0);
    t.floats("dbg", nf, 3);
    t.end(0, 1.0);
}

// tree, linear and lookup rounds of one prompt; out_ids follow tools.amd.tree_oracle's walk
static void write_tree(const std::string& dir, std::string& err) {
    TraceWriter t;
    if (!t.open(dir, err, "tree.jsonl")) return;
    int64_t ci[112]; float cl[112];
    for (int i = 0; i < 112; ++i) { ci[i] = 1000 + i; cl[i] = (float)(16 - i % 16); }
    const int8_t tr[8] = {-1, 0, 0, 2, 2, 0, 5, 5};
    const int64_t t0[8] = {100, 11, 12, 21, 22, 13, 31, 32}, v0[8] = {12, 7, 22, 7, 50, 7, 7, 7}, o0[3] = {12, 22, 50};
    tree_record(t, "tree", 40, 0, 8, t0, tr, v0, ci, cl, o0, 3);
    const int64_t t1[6] = {50, 60, 61, 62, 63, 64}, v1[6] = {60, 61, 62, 99, 1, 2}, o1[4] = {60, 61, 62, 99};
    tree_record(t, "linear", 43, 0, 6, t1, nullptr, v1, ci, cl, o1, 4);
    int64_t t2[16], v2[16];
    for (int i = 0; i < 16; ++i) { t2[i] = i ? 69 + i : 99; v2[i] = 70 + i; }
    v2[4] = 5;
    const int64_t o2[5] = {70, 71, 72, 73, 5};
    tree_record(t, "lookup", 47, 0, 16, t2, nullptr, v2, nullptr, nullptr, o2, 5);
}

#if defined(__unix__)
// Eight bytes that end where a PROT_NONE page starts, so reading a ninth faults.
static int8_t* guarded8() {
    const size_t pg = (size_t)sysconf(_SC_PAGESIZE);
    void* m = mmap(nullptr, 2 * pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED || mprotect((uint8_t*)m + pg, pg, PROT_NONE) != 0) return nullptr;
    return (int8_t*)m + pg - 8;
}
#endif

static std::string slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss; ss << f.rdbuf();
    return ss.str();
}

static std::vector<SnapSection> sample_sections(std::vector<std::vector<uint8_t>>& bufs) {
    const size_t sz[4] = {13, 0, 5u << 20, 64};
    const char* nm[4] = {"gdn_state", "ple_prev", "kv_k", "ids"};
    bufs.assign(4, {});
    std::vector<SnapSection> s;
    for (int i = 0; i < 4; ++i) {
        bufs[i].resize(sz[i]);
        for (size_t j = 0; j < sz[i]; ++j) bufs[i][j] = (uint8_t)(j * 31 + i * 7);
        s.push_back({nm[i], bufs[i].data(), (uint64_t)sz[i]});
    }
    return s;
}

int main(int argc, char** argv) {
    if (argc == 3 && !std::strcmp(argv[1], "--emit")) {
        std::error_code mk;
        fs::create_directories(argv[2], mk);
        std::string err;
        write_trace(argv[2], err);
        if (err.empty()) write_tree(argv[2], err);
        std::vector<std::vector<uint8_t>> b;
        if (err.empty() && !snapshot_write(std::string(argv[2]) + "/s.q4snap", 1, 25, 4096, sample_sections(b), err)) {}
        if (!err.empty()) { std::fprintf(stderr, "emit failed: %s\n", err.c_str()); return 1; }
        return 0;
    }

    CHECK(fnv1a64("", 0) == 0xcbf29ce484222325ull, "fnv empty is seed");
    CHECK(fnv1a64("a", 1) == 0xaf63dc4c8601ec8cull, "fnv of a");
    CHECK(fnv1a64("b", 1, fnv1a64("a", 1)) == fnv1a64("ab", 2), "fnv chaining");

    std::error_code ec;
    const fs::path d = fs::temp_directory_path(ec) / ("test_snap_trace_" + std::to_string((uint64_t)(uintptr_t)&g_fail));
    fs::remove_all(d, ec);
    fs::create_directory(d, ec);
    const std::string dir = d.string();

    {
        std::string err;
        write_trace(dir, err);
        CHECK(err.empty(), "trace write");
        std::string exp;
        exp += "{\"step\": 0, \"kind\": \"nospec\", \"pos\": 24, \"n\": 1, \"in_ids\": [760], \"out_ids\": [2614], \"top64_ids\": [[";
        for (int i = 0; i < 64; ++i) exp += (i ? ", " : "") + std::to_string(i);
        exp += "]], \"top64_logits\": [[0.100000001";
        for (int i = 1; i < 64; ++i) exp += ", " + std::to_string(64 - i);
        exp += "]], \"hash\": {\"gdn_state\": \"0123456789abcdef\", \"kv_rows\": \"0000000000000001\"}, \"accepted\": 1, \"ms\": 5.31}\n";
        exp += "{\"step\": 1, \"kind\": \"draft\", \"pos\": 25, \"n\": 2, \"in_ids\": [5, 6], \"conf\": [0.5, 0.25], \"hash\": {}, \"accepted\": 0, \"ms\": 1.5}\n";
        exp += "{\"step\": 2, \"kind\": \"verify\", \"pos\": 25, \"n\": 0, \"in_ids\": [], \"u\": [7, 8, 9], \"u_path\": \"non_fused\", \"hash\": {\"idx_keys_rows\": \"skipped on tree verify\"}, \"accepted\": 2, \"ms\": 2}\n";
        exp += "{\"step\": 3, \"kind\": \"nospec\", \"pos\": 26, \"n\": 0, \"in_ids\": [], \"dbg\": [NaN, Infinity, -Infinity], \"hash\": {}, \"accepted\": 0, \"ms\": 1}\n";
        CHECK(slurp(dir + "/steps.jsonl") == exp, "trace text exact");

        TraceWriter t;
        CHECK(t.open(dir, err, "tree.jsonl"), "open tree.jsonl");
        const int64_t tok[2] = {5, 6}, ver[2] = {6, 9};
        tree_record(t, "lookup", 7, 3, 2, tok, nullptr, ver, nullptr, nullptr, ver, 2);
        t.begin("tree", 9, 0);
        t.num("prompt", -4);
        t.end(0, 0);
        CHECK(slurp(dir + "/tree.jsonl") ==
                  "{\"step\": 0, \"kind\": \"lookup\", \"pos\": 7, \"n\": 2, \"prompt\": 3, \"tok\": [5, 6], \"parent\": [-1, 0], "
                  "\"verify\": [6, 9], \"out_ids\": [6, 9], \"hash\": {}, \"accepted\": 2, \"ms\": 0}\n"
                  "{\"step\": 1, \"kind\": \"tree\", \"pos\": 9, \"n\": 0, \"prompt\": -4, \"hash\": {}, \"accepted\": 0, \"ms\": 0}\n",
              "tree text exact");
        CHECK(slurp(dir + "/steps.jsonl") == exp, "named open leaves steps.jsonl alone");
    }
    {
        int out[128];
        bool ok = true;
        tree_parents(out, 8, nullptr);
        for (int i = 0; i < 8; ++i) ok = ok && out[i] == i - 1;
        CHECK(ok, "no tree, n 8: chain");
        tree_parents(out, 128, nullptr);
        CHECK(out[0] == -1 && out[1] == 0 && out[127] == 126, "no tree, n 128: chain");

        const int8_t tr[8] = {-1, 0, 0, 2, 2, 0, 5, 5};
        int8_t plain[8];
        int8_t* p8 = plain;
#if defined(__unix__)
        p8 = guarded8();
        CHECK(p8 != nullptr, "guard page");
        if (!p8) p8 = plain;
#endif
        std::memcpy(p8, tr, 8);
        tree_parents(out, 8, p8);
        ok = true;
        for (int i = 0; i < 8; ++i) ok = ok && out[i] == tr[i];
        CHECK(ok, "tree, n 8: unchanged");
        for (int& v : out) v = 77;
        tree_parents(out, 6, p8);
        ok = out[6] == 77;
        for (int i = 0; i < 6; ++i) ok = ok && out[i] == tr[i];
        CHECK(ok, "tree, n 6: its first six");
        tree_parents(out, 16, p8);  // on the guard page a read past element 7 faults
        ok = true;
        for (int i = 0; i < 16; ++i) ok = ok && out[i] == (i < 8 ? tr[i] : i - 1);
        CHECK(ok, "tree, n 16: tree below 8, chain from 8");
    }
    {
        // two tokens: actual union {0..11}, predicted union {0..3, 8, 9, 20..23, 30..35}
        const int act[16] = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 8, 9, 10, 11};
        const int pred[16] = {0, 1, 2, 3, 20, 21, 22, 23, 8, 9, 30, 31, 32, 33, 34, 35};
        int hit = -1, n = -1;
        router_recall(act, pred, 16, hit, n);
        CHECK(n == 12 && hit == 6, "router recall: unions over two tokens");
        router_recall(act, pred, 8, hit, n);
        CHECK(n == 8 && hit == 4, "router recall: first token only");
        router_recall(act, act, 16, hit, n);
        CHECK(n == 12 && hit == 12, "router recall: exact prediction");
    }
    {
        TraceWriter t; std::string err;
        const std::string bad = dir + "/nope/sub";
        CHECK(!t.open(bad, err), "open missing dir fails");
        CHECK(err.find("nope") != std::string::npos, "err names path");
    }
    {
        std::vector<std::vector<uint8_t>> bufs;
        const auto secs = sample_sections(bufs);
        const std::string p = dir + "/a.q4snap";
        std::string err;
        CHECK(snapshot_write(p, 2, 100, 4096, secs, err), "snapshot write");
        CHECK(!fs::exists(p + ".tmp"), "no tmp left");
        CHECK(snapshot_write(p, 2, 101, 4096, secs, err), "snapshot overwrite");
        SnapHeader h; std::vector<SnapEntry> e;
        CHECK(snapshot_read(p, h, e, err), "snapshot read");
        CHECK(h.kv_mode == 2 && h.cur_pos == 101 && h.max_seq == 4096 && e.size() == 4, "header fields");
        FILE* fp = std::fopen(p.c_str(), "rb");
        CHECK(fp != nullptr, "reopen");
        for (size_t i = 0; fp && i < e.size(); ++i) {
            CHECK(e[i].offset % 64 == 0, "aligned");
            CHECK(secs[i].name == e[i].name && e[i].nbytes == secs[i].nbytes, "entry matches");
            std::vector<uint8_t> dst(e[i].nbytes ? e[i].nbytes : 1);
            CHECK(snapshot_read_section(fp, e[i], dst.data(), err), "read section");
            CHECK(e[i].nbytes == 0 || !std::memcmp(dst.data(), secs[i].data, e[i].nbytes), "bytes match");
        }
        if (fp) std::fclose(fp);
        // flip one byte inside kv_k
        FILE* rw = std::fopen(p.c_str(), "r+b");
        if (rw) { std::fseek(rw, (long)e[2].offset + 1000, SEEK_SET); std::fputc(0xff ^ bufs[2][1000], rw); std::fclose(rw); }
        fp = std::fopen(p.c_str(), "rb");
        std::vector<uint8_t> dst(e[2].nbytes);
        err.clear();
        CHECK(fp && !snapshot_read_section(fp, e[2], dst.data(), err), "flipped byte detected");
        CHECK(err.find("kv_k") != std::string::npos, "err names section");
        if (fp) std::fclose(fp);
    }
    {
        std::vector<std::vector<uint8_t>> bufs;
        const auto secs = sample_sections(bufs);
        const std::string p = dir + "/nope/x.q4snap";
        std::string err;
        CHECK(!snapshot_write(p, 0, 0, 0, secs, err), "unwritable path fails");
        CHECK(!fs::exists(p + ".tmp"), "no tmp for unwritable");
    }
    {
        std::vector<std::vector<uint8_t>> bufs;
        const auto secs = sample_sections(bufs);
        const std::string good = dir + "/g.q4snap";
        std::string err;
        CHECK(snapshot_write(good, 1, 1, 1, secs, err), "good snapshot for error cases");
        const std::string raw = slurp(good);
        SnapHeader h; std::vector<SnapEntry> e;
        auto put = [&](const char* name, const std::string& bytes) {
            const std::string p = dir + "/" + name;
            std::ofstream(p, std::ios::binary) << bytes;
            err.clear();
            return snapshot_read(p, h, e, err);
        };
        err.clear();
        CHECK(!snapshot_read(dir + "/missing.q4snap", h, e, err) && err.find("cannot open") != std::string::npos, "missing file");
        std::string bad = raw; bad[0] = 'X';
        CHECK(!put("magic.q4snap", bad) && err.find("magic") != std::string::npos, "bad magic");
        CHECK(!put("short.q4snap", raw.substr(0, 10)) && err.find("magic") != std::string::npos, "file shorter than header");
        bad = raw; bad[8] = 2;
        CHECK(!put("ver.q4snap", bad) && err.find("version") != std::string::npos, "unsupported version");
        CHECK(!put("trunc.q4snap", raw.substr(0, 64 + 48 * 2)) && err.find("truncated") != std::string::npos, "truncated section table");
        bad = raw; for (int i = 32; i < 36; ++i) bad[i] = (char)0xFF;
        CHECK(!put("count.q4snap", bad) && err.find("truncated") != std::string::npos, "section count past table");
        CHECK(!put("eof.q4snap", raw.substr(0, raw.size() - 100)) && err.find("past end") != std::string::npos, "section past EOF");
        std::vector<SnapSection> longname = {{std::string(24, 'x'), secs[0].data, secs[0].nbytes}};
        const std::string lp = dir + "/long.q4snap";
        CHECK(!snapshot_write(lp, 0, 0, 0, longname, err) && err.find("too long") != std::string::npos, "section name over 23 bytes rejected");
        CHECK(!fs::exists(lp) && !fs::exists(lp + ".tmp"), "no file for rejected name");
        longname[0].name.resize(23);
        CHECK(snapshot_write(lp, 0, 0, 0, longname, err), "section name of 23 bytes accepted");
    }
    fs::remove_all(d, ec);
    if (g_fail) { std::fprintf(stderr, "%d failure(s)\n", g_fail); return 1; }
    std::puts("test_snap_trace: OK");
    return 0;
}
