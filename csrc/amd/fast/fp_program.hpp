// Host builder of fast-path stage lists (decision 7): the forward program of a nospec step or a verify window, with its deps.
#pragma once
#include <algorithm>
#include <bitset>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

#include "amd/fast/fp_launch.hpp"

namespace q4amd::fp {

using FpBufs = std::bitset<FB_COUNT>;
struct FpUse { FpBufs rd, wr; };  // the scratch buffers a stage reads and writes

inline FpBufs fp_bufs(std::initializer_list<uint32_t> l) {
    FpBufs b;
    for (uint32_t x : l) b.set(x);
    return b;
}

// Logical position of the step's deepest node.
inline int fp_step_last_pos(const FpStep& s) {
    int d = s.T - 1;
    if (!s.chain) {
        d = 0;
        for (int i = 0; i < s.T; ++i) d = std::max<int>(d, s.depth[i]);
    }
    return s.pos0 + d;
}

// FpStep::sparse: some node has more than 512 complete groups, so sits at position 2,051 or later (decision 4).
inline bool fp_step_sparse(const FpStep& s) { return (fp_step_last_pos(s) + 1) >> 2 > q4iq::QSA_TOP_K / 4; }

// Scratch a stage of the forward program reads and writes (decision 7, the X-list); state sections are not modelled.
inline FpUse fp_stage_use(const FpStage& s, const FpStep& st) {
    const FpBufs none, save = st.writes_state ? none : fp_bufs({FB_gdn_save, FB_ba_save});  // verify rows: Task 52 may read either copy
    switch (s.kind) {
        case EMBED: return {none, fp_bufs({FB_hyp, FB_hyp_ss})};
        case HC_DOWN: return {fp_bufs({FB_hyp, FB_hyp_ss}), fp_bufs({FB_down, FB_hc_inv}) | (s.arg[2] == 2 ? none : fp_bufs({FB_inj}))};
        case HC_UP: return {fp_bufs({FB_down, FB_hc_inv, FB_hyp}), fp_bufs({FB_mixed, FB_mixed_q8}) | (s.arg[3] == 0xFFFFFFFFu ? none : fp_bufs({FB_taps}))};
        case HC_CVEC: return {fp_bufs({FB_hyp}), fp_bufs({FB_hyp, FB_hyp_ss})};
        case PLE_KV: return {none, fp_bufs({FB_ple_k, FB_ple_v})};
        case PLE_GATE: return {fp_bufs({FB_ple_k, FB_ple_v, FB_hyp, FB_hyp_ss}), fp_bufs({FB_ple_gv, FB_ple_gvn})};
        case PLE_CONV: return {fp_bufs({FB_ple_gv, FB_ple_gvn, FB_hyp}), fp_bufs({FB_hyp, FB_hyp_ss})};
        case GDN_IN: return {fp_bufs({FB_mixed_q8}), fp_bufs({FB_qkvz, FB_ba}) | (s.arg[2] ? fp_bufs({FB_gdn_save, FB_ba_save}) : none)};
        case GDN_CORE: return {fp_bufs({FB_qkvz, FB_ba, FB_win_kv, FB_win_ba}) | save, fp_bufs({FB_core, FB_core_ss, FB_win_kv, FB_win_ba})};
        case QSA_IN: return {fp_bufs({FB_mixed_q8}), fp_bufs({FB_q, FB_gate, FB_idx_q, FB_idx_qs, FB_spec_gk, FB_spec_gk_sc}) | (st.writes_state ? none : fp_bufs({FB_idx_save}))};
        case QSA_SCORE: return {fp_bufs({FB_idx_q, FB_idx_qs, FB_spec_gk, FB_spec_gk_sc}), fp_bufs({FB_scores})};
        case QSA_PICK: return {fp_bufs({FB_scores}), fp_bufs({FB_sel})};
        case QSA_ATT: return {fp_bufs({FB_q}) | (st.sparse ? fp_bufs({FB_sel}) : none), fp_bufs({FB_att_part})};
        case QSA_MERGE: return {fp_bufs({FB_att_part, FB_gate}), fp_bufs({FB_core, FB_core_q8})};
        case BLOCK_OUT:
            return {fp_bufs({FB_hyp, FB_inj}) | (s.arg[2] ? fp_bufs({FB_core_q8}) : fp_bufs({FB_core, FB_core_ss, FB_qkvz}) | save), fp_bufs({FB_hyp, FB_hyp_ss})};
        case MOE_GATE: return {fp_bufs({FB_mixed, FB_mixed_q8}), fp_bufs({FB_ex_id, FB_ex_w, FB_sh_gate, FB_sh_act})};
        case MOE_GU: return {fp_bufs({FB_ex_id, FB_mixed_q8}), fp_bufs({FB_act})};
        case MOE_OUT: return {fp_bufs({FB_act, FB_ex_id, FB_ex_w, FB_sh_gate, FB_sh_act, FB_hyp, FB_inj}), fp_bufs({FB_hyp, FB_hyp_ss})};
        case HEAD: return {fp_bufs({FB_mixed_q8}), fp_bufs({FB_head_v, FB_head_i})};
        case HEAD_MERGE: return {fp_bufs({FB_head_v, FB_head_i}), none};
        default: throw std::invalid_argument(std::string("fp_stage_use: ") + FP_KIND_NAMES[s.kind] + " is not a forward kind");
    }
}

// Sets dep[] of p[0..n): the last writer of each buffer a stage reads or writes, and each stage that read a buffer it
// overwrites since its last write, less those another of them already waits on; throws when more than four are left.
inline void fp_set_deps(FpStage* p, int n, const FpUse* use) {
    if (n > FP_NO_DEP) throw std::invalid_argument("fp_set_deps: " + std::to_string(n) + " stages do not fit uint16_t deps");
    const size_t w = ((size_t)n + 63) / 64;
    std::vector<uint64_t> anc((size_t)n * w);  // bit j of row i: stage i waits on stage j, directly or not
    const auto waits = [&](int i, int j) { return (anc[(size_t)i * w + (size_t)j / 64] >> (j % 64)) & 1; };
    std::vector<int> last(FB_COUNT, -1);
    std::vector<std::vector<int>> readers(FB_COUNT);
    for (int i = 0; i < n; ++i) {
        std::vector<int> c;
        for (uint32_t b = 0; b < FB_COUNT; ++b) {
            if ((use[i].rd[b] || use[i].wr[b]) && last[b] >= 0) c.push_back(last[b]);
            if (use[i].wr[b]) c.insert(c.end(), readers[b].begin(), readers[b].end());
        }
        std::sort(c.begin(), c.end());
        c.erase(std::unique(c.begin(), c.end()), c.end());
        int k = 0;
        for (int a : c) {
            if (std::any_of(c.begin(), c.end(), [&](int b) { return waits(b, a); })) continue;  // ordered through b
            if (k == 4) throw std::invalid_argument("fp_set_deps: stage " + std::to_string(i) + " (" + FP_KIND_NAMES[p[i].kind] + ") needs more than four deps");
            p[i].dep[k++] = (uint16_t)a;
            for (size_t x = 0; x < w; ++x) anc[(size_t)i * w + x] |= anc[(size_t)a * w + x];
            anc[(size_t)i * w + (size_t)a / 64] |= 1ull << (a % 64);
        }
        for (; k < 4; ++k) p[i].dep[k] = FP_NO_DEP;
        for (uint32_t b = 0; b < FB_COUNT; ++b) {
            if (use[i].wr[b]) {
                last[b] = i;
                readers[b].clear();
            } else if (use[i].rd[b]) {
                readers[b].push_back(i);
            }
        }
    }
}

// The forward program of a nospec step or a verify window (st's depth and sparse filled); score_slices is QSA_SCORE's grid
// from occ_grid. Writes out[0..n) and returns n; throws on a step the scratch of d cannot hold, or a program past cap.
inline int fp_build_forward(const FpStep& st, const FpDims& d, bool run_head, bool cvec, uint32_t score_slices, FpStage* out, int cap) {
    const auto fail = [](const std::string& why) { throw std::invalid_argument("fp_build_forward: " + why); };
    const int T = st.T, W = fp_width(T);
    if (T < 1 || (!st.chain && T > FP_MAX_T)) fail("T " + std::to_string(T) + " out of range");
    if ((size_t)T > fp_class_rows(FP_ROW, d) || (!st.writes_state && T > d.max_t)) fail("T " + std::to_string(T) + " past the scratch rows");
    const bool sparse = fp_step_sparse(st);
    if (st.sparse != sparse) fail("FpStep::sparse is not fp_step_sparse");
    if (sparse && score_slices == 0) fail("a sparse step needs QSA_SCORE slices");
    if (sparse && (fp_step_last_pos(st) + 1) >> 2 > d.max_groups) fail("more groups to score than max_groups");

    std::vector<FpUse> use;
    int n = 0;
    const auto add = [&](uint32_t kind, int layer, std::initializer_list<uint32_t> arg = {}, uint32_t n_tasks = 0) {
        if (n == cap) fail("more than cap " + std::to_string(cap) + " stages");
        FpStage s{(uint16_t)kind, (uint16_t)layer, 0};
        for (size_t k = 0; k < arg.size() && k < 4; ++k) s.arg[k] = arg.begin()[k];
        s.n_tasks = n_tasks ? n_tasks : fp_grid(kind, T, W, s.arg);
        if (s.n_tasks == 0) fail(std::string("no grid for ") + FP_KIND_NAMES[kind]);
        out[n++] = s;
        use.push_back(fp_stage_use(s, st));
    };

    add(EMBED, 0);
    for (int l = 0; l < q4iq::NUM_LAYERS; ++l) {
        if (l == 1) {
            add(PLE_KV, 1);
            add(PLE_GATE, 1);
            add(PLE_CONV, 1);
        }
        uint32_t tap = 0xFFFFFFFFu;
        for (int k = 0; k < q4iq::DF_NUM_TAPS; ++k)
            if (q4iq::DF_TAP_LAYERS[k] == l) tap = (uint32_t)k;
        const uint32_t qsa = l % 4 == 3;
        add(HC_DOWN, l, {0, 0, 0});
        add(HC_UP, l, {0, 0, 0, tap});
        if (!qsa) {
            add(GDN_IN, l, {0, 0, st.writes_state ? 0u : 1u});
            add(GDN_CORE, l);
        } else {
            add(QSA_IN, l);
            for (int q0 = 0; q0 < T; q0 += FP_SEL_Q) {
                const uint32_t a = (uint32_t)q0, nq = (uint32_t)std::min(FP_SEL_Q, T - q0);
                if (sparse) {
                    add(QSA_SCORE, l, {a, nq}, score_slices);
                    add(QSA_PICK, l, {a, nq});
                }
                add(QSA_ATT, l, {a, nq});
                add(QSA_MERGE, l, {a, nq});
            }
        }
        add(BLOCK_OUT, l, {0, 0, qsa});
        add(HC_DOWN, l, {0, 0, 1});
        add(HC_UP, l, {0, 0, 1, 0xFFFFFFFFu});
        add(MOE_GATE, l, {0, 0, (uint32_t)(T + 7) / 8});
        add(MOE_GU, l, {0, 0, T * 8 <= 256 ? 0u : 1u});
        add(MOE_OUT, l);
        if (cvec) add(HC_CVEC, l);
    }
    if (run_head) {
        const uint32_t rows = st.writes_state ? 1u : (uint32_t)T, first = (uint32_t)T - rows;  // as the reference's lm_B
        add(HC_DOWN, q4iq::NUM_LAYERS, {0, 0, 2});
        add(HC_UP, q4iq::NUM_LAYERS, {0, 0, 2, 0xFFFFFFFFu});
        add(HEAD, q4iq::NUM_LAYERS, {first, rows, FP_HEAD_ARGMAX});
        add(HEAD_MERGE, q4iq::NUM_LAYERS, {first, rows, FP_HEAD_ARGMAX});
    }
    fp_set_deps(out, n, use.data());
    return n;
}

}  // namespace q4amd::fp
