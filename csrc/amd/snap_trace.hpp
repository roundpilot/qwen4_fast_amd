// Host-only step-trace and snapshot writers; formats are in the AMD plan's "Shared formats".
#pragma once
#include <bitset>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <filesystem>

#include "../gguf_trunk.hpp"

namespace q4amd {

inline uint64_t fnv1a64(const void* p, size_t n, uint64_t seed = 0xcbf29ce484222325ull) {
    const uint8_t* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; ++i) seed = (seed ^ b[i]) * 0x100000001b3ull;
    return seed;
}

// --snap-save: the first step at or past snap_at; with a drafter and snap_df its window must be complete and end at cur_pos.
inline bool snap_due(bool armed, bool done, int cur_pos, int snap_at, bool has_dflash, bool snap_df, bool df_window, int df_ctx_len) {
    return armed && !done && cur_pos >= snap_at && !(has_dflash && snap_df && (!df_window || df_ctx_len != cur_pos));
}

class TraceWriter {
public:
    TraceWriter() = default;
    TraceWriter(const TraceWriter&) = delete;
    TraceWriter& operator=(const TraceWriter&) = delete;
    ~TraceWriter() { if (fp_) std::fclose(fp_); }

    bool open(const std::string& dir, std::string& err, const char* name = "steps.jsonl") {
        const std::string path = dir + "/" + name;
        if (fp_) std::fclose(fp_);
        fp_ = std::fopen(path.c_str(), "wb");
        if (!fp_) { err = "cannot open " + path; return false; }
        step_ = 0;
        return true;
    }
    void begin(const char* kind, int pos, int n) {
        line_ = "{\"step\": " + std::to_string(step_++) + ", \"kind\": \"" + kind + "\", \"pos\": " +
                std::to_string(pos) + ", \"n\": " + std::to_string(n);
        hashes_.clear();
    }
    void ids(const char* key, const int64_t* v, int n) {
        key_(key); line_ += '[';
        for (int i = 0; i < n; ++i) { if (i) line_ += ", "; line_ += std::to_string((long long)v[i]); }
        line_ += ']';
    }
    void top64(const int* ids, const float* logits, int n_tok) {
        key_("top64_ids"); line_ += '[';
        for (int t = 0; t < n_tok; ++t) {
            if (t) line_ += ", ";
            line_ += '[';
            for (int i = 0; i < 64; ++i) { if (i) line_ += ", "; line_ += std::to_string(ids[t * 64 + i]); }
            line_ += ']';
        }
        line_ += ']';
        key_("top64_logits"); line_ += '[';
        for (int t = 0; t < n_tok; ++t) {
            if (t) line_ += ", ";
            line_ += '[';
            for (int i = 0; i < 64; ++i) { if (i) line_ += ", "; fl_(logits[t * 64 + i]); }
            line_ += ']';
        }
        line_ += ']';
    }
    void hash(const char* name, uint64_t h) {
        char b[24];
        std::snprintf(b, sizeof b, "%016llx", (unsigned long long)h);
        hash_text(name, b);
    }
    // A "hash" entry that is plain text needing no JSON escaping, such as a reason the hash was skipped.
    void hash_text(const char* name, const char* text) {
        if (!hashes_.empty()) hashes_ += ", ";
        hashes_ += std::string("\"") + name + "\": \"" + text + "\"";
    }
    void ints(const char* key, const int* v, int n) {
        key_(key); line_ += '[';
        for (int i = 0; i < n; ++i) { if (i) line_ += ", "; line_ += std::to_string(v[i]); }
        line_ += ']';
    }
    void num(const char* key, long long v) { key_(key); line_ += std::to_string(v); }
    // v must be plain text that needs no JSON escaping
    void str(const char* key, const char* v) { key_(key); line_ += '"'; line_ += v; line_ += '"'; }
    void floats(const char* key, const float* v, int n) {
        key_(key); line_ += '[';
        for (int i = 0; i < n; ++i) { if (i) line_ += ", "; fl_(v[i]); }
        line_ += ']';
    }
    void end(int accepted, double ms) {
        char b[48];
        std::snprintf(b, sizeof b, "%.9g", ms);
        line_ += ", \"hash\": {" + hashes_ + "}, \"accepted\": " + std::to_string(accepted) + ", \"ms\": " + b + "}\n";
        if (fp_) { std::fwrite(line_.data(), 1, line_.size(), fp_); std::fflush(fp_); }
    }

private:
    void key_(const char* k) { line_ += ", \""; line_ += k; line_ += "\": "; }
    // Non-finite values use the tokens Python's json.loads accepts.
    void fl_(float f) {
        if (f != f) { line_ += "NaN"; return; }
        if (f > 3.4028235e38f || f < -3.4028235e38f) { line_ += f > 0 ? "Infinity" : "-Infinity"; return; }
        char b[48]; std::snprintf(b, sizeof b, "%.9g", (double)f); line_ += b;
    }
    FILE* fp_ = nullptr;
    int step_ = 0;
    std::string line_, hashes_;
};

// Parent of each verify node: the drafter tree's below 8 when given, else the chain; never reads past tree_parent8[7].
inline void tree_parents(int* out, int n, const int8_t* tree_parent8) {
    for (int i = 0; i < n; ++i) out[i] = i == 0 ? -1 : (tree_parent8 && i < 8) ? (int)tree_parent8[i] : i - 1;
}

// One tree.jsonl record ("Tree log" in the plan); n is at most 128, cand_ids is null on a lookup round, ex is n x 40 x 8 or null.
inline void tree_record(TraceWriter& t, const char* kind, int pos, int prompt, int n, const int64_t* tok, const int8_t* tree_parent8,
                        const int64_t* verify, const int64_t* cand_ids, const float* cand_logits, const int64_t* out_ids, int accepted,
                        const int* ex = nullptr) {
    int par[128];
    tree_parents(par, n, tree_parent8);
    t.begin(kind, pos, n);
    t.num("prompt", prompt);
    t.ids("tok", tok, n);
    t.ints("parent", par, n);
    t.ids("verify", verify, n);
    if (cand_ids) {
        t.ids("cand_ids", cand_ids, 7 * 16);
        t.floats("cand_logits", cand_logits, 7 * 16);
    }
    t.ids("out_ids", out_ids, accepted);
    if (ex) t.ints("ex", ex, n * 320);
    t.end(accepted, 0);
}

// "Per-node experts": out[(i * 40 + L) * 8 + j] for n nodes from the engine's slots, layer L at L * slot and node i at i * 8.
inline void tree_experts(int* out, const int* slots, int n, size_t slot) {
    for (int i = 0; i < n; ++i)
        for (int L = 0; L < 40; ++L) std::memcpy(out + (i * 40 + L) * 8, slots + L * slot + i * 8, 8 * sizeof(int));
}

// One layer's rr_act (distinct ids in act[0..n)) and rr_hit (those also in pred[0..n)); ids are experts 0..255, others throw.
inline void router_recall(const int* act, const int* pred, int n, int& hit, int& act_n) {
    std::bitset<256> a, p;
    for (int i = 0; i < n; ++i) { a.set((size_t)act[i]); p.set((size_t)pred[i]); }
    act_n = (int)a.count();
    hit = (int)(a & p).count();
}

struct SnapSection { std::string name; const void* data; uint64_t nbytes; };
struct SnapHeader { uint32_t version = 0, kv_mode = 0; uint64_t cur_pos = 0, max_seq = 0; uint32_t n_sections = 0; };
struct SnapEntry { char name[24]; uint64_t offset, nbytes, fnv; };

namespace detail {
// Little-endian hosts only (x86/ARM64), like the engine.
inline uint64_t align64(uint64_t x) { return (x + 63) & ~(uint64_t)63; }
inline bool put(FILE* f, const void* p, size_t n) { return n == 0 || std::fwrite(p, 1, n, f) == n; }
inline bool pad(FILE* f, uint64_t n) {
    static const char z[64] = {0};
    return put(f, z, (size_t)n);
}
}  // namespace detail

// One --dump-idx pair ("Indexer dump"): <dir>/idx_q<layer>_p<at>.bin, then the .json with the step's pos and each section's place.
inline bool idx_dump_write(const std::string& dir, int layer, int at, int pos, int groups, int queries, const int8_t* keys,
                           const float* key_scales, const int8_t* q, const float* q_scales, const float* scores,
                           const int32_t* selected, std::string& err) {
    const std::string base = dir + "/idx_q" + std::to_string(layer) + "_p" + std::to_string(at);
    const uint64_t g = (uint64_t)groups, n = (uint64_t)queries;
    const char* names[6] = {"keys", "key_scales", "queries", "query_scales", "scores", "selected"};
    const void* data[6] = {keys, key_scales, q, q_scales, scores, selected};
    const uint64_t len[6] = {g * 128, g * 4, n * 4 * 128, n * 4 * 4, n * g * 4, n * 512 * 4};
    std::string js = "{\"groups\": " + std::to_string(groups) + ", \"queries\": " + std::to_string(queries) +
                     ", \"pos\": " + std::to_string(pos) + ", \"sections\": {";
    FILE* f = std::fopen((base + ".bin").c_str(), "wb");
    bool ok = f != nullptr;
    uint64_t off = 0;
    for (int i = 0; i < 6; ++i) {
        ok = ok && detail::put(f, data[i], (size_t)len[i]);
        js += std::string(i ? ", \"" : "\"") + names[i] + "\": {\"offset\": " + std::to_string(off) + ", \"length\": " +
              std::to_string(len[i]) + "}";
        off += len[i];
    }
    if (f && std::fclose(f) != 0) ok = false;
    if (!ok) { err = "cannot write " + base + ".bin"; return false; }
    js += "}}\n";
    f = std::fopen((base + ".json").c_str(), "wb");
    ok = f && detail::put(f, js.data(), js.size());
    if (f && std::fclose(f) != 0) ok = false;
    if (!ok) err = "cannot write " + base + ".json";
    return ok;
}

inline bool snapshot_write(const std::string& path, uint32_t kv_mode, uint64_t cur_pos, uint64_t max_seq,
                           const std::vector<SnapSection>& secs, std::string& err) {
    std::vector<SnapEntry> ents(secs.size());
    uint64_t off = detail::align64(64 + 48 * (uint64_t)secs.size());
    for (size_t i = 0; i < secs.size(); ++i) {
        if (secs[i].name.size() > 23) { err = "section name too long: " + secs[i].name; return false; }
        std::memset(&ents[i], 0, sizeof(SnapEntry));
        std::memcpy(ents[i].name, secs[i].name.data(), secs[i].name.size());
        ents[i].offset = off;
        ents[i].nbytes = secs[i].nbytes;
        ents[i].fnv = fnv1a64(secs[i].data, (size_t)secs[i].nbytes);
        off = detail::align64(off + secs[i].nbytes);
    }
    uint8_t hdr[64] = {0};
    std::memcpy(hdr, "Q4SNAP01", 8);
    const uint32_t ver = 1, n = (uint32_t)secs.size();
    std::memcpy(hdr + 8, &ver, 4);
    std::memcpy(hdr + 12, &kv_mode, 4);
    std::memcpy(hdr + 16, &cur_pos, 8);
    std::memcpy(hdr + 24, &max_seq, 8);
    std::memcpy(hdr + 32, &n, 4);

    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) { err = "cannot open " + tmp; return false; }
    bool ok = detail::put(f, hdr, 64);
    for (size_t i = 0; ok && i < ents.size(); ++i) {
        uint8_t e[48];
        std::memcpy(e, ents[i].name, 24);
        std::memcpy(e + 24, &ents[i].offset, 8);
        std::memcpy(e + 32, &ents[i].nbytes, 8);
        std::memcpy(e + 40, &ents[i].fnv, 8);
        ok = detail::put(f, e, 48);
    }
    uint64_t pos = 64 + 48 * (uint64_t)secs.size();
    for (size_t i = 0; ok && i < secs.size(); ++i) {
        ok = detail::pad(f, ents[i].offset - pos) && detail::put(f, secs[i].data, (size_t)secs[i].nbytes);
        pos = ents[i].offset + secs[i].nbytes;
    }
    if (ok) ok = detail::pad(f, off - pos);
    if (std::fclose(f) != 0) ok = false;
    std::error_code ec;
    if (ok) {
        std::filesystem::rename(tmp, path, ec);  // replaces an existing file on POSIX and Windows
        if (ec) ok = false;
    }
    if (!ok) { std::filesystem::remove(tmp, ec); err = "cannot write " + path; }
    return ok;
}

inline bool snapshot_read(const std::string& path, SnapHeader& hdr, std::vector<SnapEntry>& entries, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    struct Closer { FILE* f; ~Closer() { std::fclose(f); } } closer{f};
    std::error_code ec;
    const uint64_t size = (uint64_t)std::filesystem::file_size(path, ec);
    uint8_t h[64];
    if (ec || std::fread(h, 1, 64, f) != 64 || std::memcmp(h, "Q4SNAP01", 8) != 0) { err = path + ": bad snapshot magic"; return false; }
    std::memcpy(&hdr.version, h + 8, 4);
    std::memcpy(&hdr.kv_mode, h + 12, 4);
    std::memcpy(&hdr.cur_pos, h + 16, 8);
    std::memcpy(&hdr.max_seq, h + 24, 8);
    std::memcpy(&hdr.n_sections, h + 32, 4);
    if (hdr.version != 1) { err = path + ": unsupported snapshot version"; return false; }
    if (64 + 48 * (uint64_t)hdr.n_sections > size) { err = path + ": truncated section table"; return false; }
    entries.assign(hdr.n_sections, SnapEntry{});
    for (auto& e : entries) {
        uint8_t b[48];
        if (std::fread(b, 1, 48, f) != 48) { err = path + ": truncated section table"; return false; }
        std::memcpy(e.name, b, 24);
        e.name[23] = 0;
        std::memcpy(&e.offset, b + 24, 8);
        std::memcpy(&e.nbytes, b + 32, 8);
        std::memcpy(&e.fnv, b + 40, 8);
        if (e.offset > size || e.nbytes > size - e.offset) { err = std::string(e.name) + ": section extends past end of file"; return false; }
    }
    return true;
}

inline bool snapshot_read_section(FILE* f, const SnapEntry& e, void* dst, std::string& err) {
    if (gguf_trunk::seek64(f, (int64_t)e.offset) != 0) { err = std::string(e.name) + ": seek failed"; return false; }
    if (e.nbytes && std::fread(dst, 1, (size_t)e.nbytes, f) != (size_t)e.nbytes) { err = std::string(e.name) + ": short read"; return false; }
    if (fnv1a64(dst, (size_t)e.nbytes) != e.fnv) { err = std::string(e.name) + ": hash mismatch"; return false; }
    return true;
}

}  // namespace q4amd
