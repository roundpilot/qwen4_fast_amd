// Fast-path shared types (phase 2 plan, "Shared interfaces"): kinds, tensors, stages, steps, context, scratch layout, state views.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "amd/compat_int.hpp"
#include "model_format_iq.hpp"

namespace q4amd::fp {

constexpr int FP_LDS_WORDS = 7168;                     // 28 KiB per workgroup
constexpr int FP_MAX_T = 128;                          // nodes of a window, tree or burst; bounds only FpStep::parent and depth
constexpr int FP_SEL_Q = 64;                           // queries per QSA tile
constexpr int FP_SEG = 64;                             // tokens per w16 task segment
constexpr int FP_BLOCK = 256;                          // threads per workgroup in every stage
constexpr int FP_PEND_T = 8;                           // pending GDN rows per layer (rule K5)
constexpr int FP_GDN_LAYERS = q4iq::NUM_LAYERS - q4iq::NUM_QSA_LAYERS;
constexpr int FP_HEAD_PARTS = 512;                     // vocabulary slices HEAD writes and HEAD_MERGE reduces
constexpr uint16_t FP_NO_DEP = 0xFFFF;                 // an unused FpStage::dep

enum Kind : uint32_t { EMBED, HC_DOWN, HC_UP, HC_CVEC, PLE_KV, PLE_GATE, PLE_CONV, GDN_IN, GDN_CORE,
                       QSA_IN, QSA_SCORE, QSA_PICK, QSA_ATT, QSA_MERGE, BLOCK_OUT, MOE_GATE, MOE_GU, MOE_OUT,
                       HEAD, HEAD_MERGE, DF_EMBED, DF_COEF, DF_QKV, DF_ATT, DF_MERGE, DF_O, DF_GU, DF_DN,
                       DF_HEAD, DF_SELECT, DF_CTX, CM_GDN, CM_CONV, CM_KV, CM_IDX, PF_GDN_PREP, PF_GDN_OUT, KIND_COUNT };

// The <kind> of fp_ref_<kind>, fp_<kind>_wg, k_amd_fp_<kind>, FP_STUB and fpk's lines, in enum order.
constexpr const char* FP_KIND_NAMES[] = {"embed", "hc_down", "hc_up", "hc_cvec", "ple_kv", "ple_gate", "ple_conv", "gdn_in",
                                         "gdn_core", "qsa_in", "qsa_score", "qsa_pick", "qsa_att", "qsa_merge", "block_out",
                                         "moe_gate", "moe_gu", "moe_out", "head", "head_merge", "df_embed", "df_coef", "df_qkv",
                                         "df_att", "df_merge", "df_o", "df_gu", "df_dn", "df_head", "df_select", "df_ctx", "cm_gdn",
                                         "cm_conv", "cm_kv", "cm_idx", "pf_gdn_prep", "pf_gdn_out"};
static_assert(sizeof(FP_KIND_NAMES) / sizeof(FP_KIND_NAMES[0]) == KIND_COUNT, "one name per kind");

// Kind of a name, or KIND_COUNT; constexpr, so a stub knows its own kind at compile time.
Q4AMD_FN constexpr uint32_t fp_kind_index(const char* name) {
    for (uint32_t k = 0; k < KIND_COUNT; ++k) {
        const char* a = FP_KIND_NAMES[k];
        uint32_t i = 0;
        while (a[i] != 0 && a[i] == name[i]) ++i;
        if (a[i] == name[i]) return k;
    }
    return KIND_COUNT;
}

struct FpW { const uint8_t* p; uint32_t type, n, k, row_bytes; };  // one tensor, tile-major (decision 9), rows of n by k
// dep: indices of the stages waited on; an unnamed dep is FP_NO_DEP (write FpStage{kind, layer, n_tasks}, not {..., {}}).
struct FpStage { uint16_t kind, layer; uint32_t n_tasks; uint16_t dep[4] = {FP_NO_DEP, FP_NO_DEP, FP_NO_DEP, FP_NO_DEP}; uint32_t arg[4] = {}; };
// T nodes from pos0: a tree (chain 0, T <= FP_MAX_T, parent[i] < i or -1 for the committed state), or chain 1 (any T, depth i, no parent read).
struct FpStep { int T, pos0; uint8_t sparse, writes_state, head_mode, n_pending, chain, pend_buf;
                int8_t pend_path[8]; int8_t parent[FP_MAX_T]; uint8_t depth[FP_MAX_T]; };  // pend_*: decision 10's lazy commit
struct FpDims { int max_t, pf_chunk, max_groups; };  // scratch sizes, chosen at load (decision 8)
struct FpQ8 { float d; int32_t sum; int8_t q[32]; };  // a block of 32 quantised activations: scale and code sum
static_assert(sizeof(FpW) == 24 && sizeof(FpStage) == 32 && sizeof(FpStep) == 280 && sizeof(FpQ8) == 40, "plan layouts");

// Fills depth from parent; throws std::invalid_argument on T out of range, or on parent[i] >= i or below -1. A chain step is left as it is.
inline void fp_step_fill(FpStep& s) {
    if (s.T < 1 || (!s.chain && s.T > FP_MAX_T)) throw std::invalid_argument("FpStep: T " + std::to_string(s.T) + " out of range");
    if (s.chain) return;
    for (int i = 0; i < s.T; ++i) {
        const int p = s.parent[i];
        if (p >= i || p < -1) throw std::invalid_argument("FpStep: parent of slot " + std::to_string(i) + " is not an earlier slot");
        s.depth[i] = (uint8_t)(p < 0 ? 0 : s.depth[p] + 1);
    }
}

// Slot of node i's ancestor (or i itself) at depth d, or -1 when it has none there; an item at position pos0 + d is in KV slot pos0 + this.
Q4AMD_FN int fp_anc(const FpStep& s, int i, int d) {
    if (s.chain) return d >= 0 && d <= i ? d : -1;
    while (i >= 0 && s.depth[i] > d) i = s.parent[i];
    return i >= 0 && s.depth[i] == d ? i : -1;
}

// n_tasks by the per-kind contract (segments: one at W = 8, FP_SEG tokens at W = 16); 0 for no row yet, QSA_SCORE (occ_grid's) or bad args.
Q4AMD_FN uint32_t fp_grid(uint32_t kind, int T, int W, const uint32_t arg[4]) {
    if (T < 1 || (W != 8 && W != 16) || (W == 8 && T > 8)) return 0;
    const uint32_t t = (uint32_t)T, segs = W == 8 ? 1u : (t + FP_SEG - 1) / FP_SEG;
    const bool rows_in = arg[0] <= t && arg[1] <= t - arg[0];  // arg[0] first, arg[1] count: inside the step
    const bool tile_in = rows_in && arg[1] <= (uint32_t)FP_SEL_Q;
    switch (kind) {
        case EMBED: case HC_UP: case BLOCK_OUT: case MOE_OUT: return 64 * segs;
        case HC_DOWN: return 17 * segs;                                    // 16-row tiles of 260
        case HC_CVEC: case PLE_GATE: return 4 * t;
        case PLE_KV: return 320 * segs;                                    // 256 key tiles, 64 value tiles
        case PLE_CONV: return 32;
        case GDN_IN: return 386 * segs;
        case GDN_CORE: return 512;                                         // 32 heads x 16 stripes of 8 rows
        case QSA_IN: return 24 * segs + 1;                                 // the last task builds every token's group keys
        case QSA_PICK: return tile_in ? arg[1] : 0u;
        case QSA_ATT: return tile_in ? arg[1] * 2 * 16 : 0u;                // 2 KV heads x 16 splits
        case QSA_MERGE: return tile_in ? arg[1] * 16 : 0u;                  // 16 heads
        case MOE_GATE: return 32 * segs + (t + 7) / 8;                     // then the router tasks
        case MOE_GU: return arg[2] == 1 ? 256u * 4 : arg[2] == 0 && t * 8 <= 256 ? t * 8 * 4 : 0u;  // by expert, or by slot
        case HEAD: return rows_in ? (uint32_t)FP_HEAD_PARTS * ((arg[1] + 15) / 16) : 0u;
        case HEAD_MERGE: return rows_in ? arg[1] : 0u;
        default: return 0;
    }
}

enum : uint8_t { FP_HEAD_ARGMAX = 0, FP_HEAD_TOP64 = 1 };  // FpStep::head_mode
// Top-64 rows when a trace records them or sampling needs top-k; otherwise the fused argmax (rule K12).
Q4AMD_FN uint8_t fp_head_mode(bool enable_sampling, bool needs_topk, bool trace) {
    return trace || (enable_sampling && needs_topk) ? FP_HEAD_TOP64 : FP_HEAD_ARGMAX;
}

// ---------------------------------------------------------------- model: every tensor an FpW (vectors are n = 1), p null when absent

struct FpLayer {
    FpW ahc_norm, mhc_norm;                                       // F32 [8192]
    FpW ahc_down_inj, ahc_up, mhc_down_inj, mhc_up;               // [260, 8192], [8192, 256]
    FpW cvec_dir, cvec_scale;                                     // F32 [2048] and F32 [1]; p null when --cvec is off
    FpW gdn_qkvz, gdn_ba, gdn_out;                                // GDN layers (l % 4 != 3)
    FpW gdn_conv, gdn_neg_A, gdn_dt_bias, gdn_norm;               // F32
    FpW attn_q, attn_k, attn_v, attn_o, attn_idx_qk;              // QSA layers (l % 4 == 3)
    FpW attn_q_norm, attn_k_norm, attn_idx_qn, attn_idx_kn;       // F32
    FpW moe_router, moe_sh_g, moe_sh_u, moe_sh_d, moe_sh_gate;    // router F32 or BF16; moe_sh_gate F32 [2048]
    FpW exp_gate[q4iq::NUM_EXPERTS], exp_up[q4iq::NUM_EXPERTS], exp_down[q4iq::NUM_EXPERTS];  // routed experts
};

struct FpDfLayer {
    FpW in_norm, post_norm, q_norm, k_norm;                       // BF16
    FpW aconv_base, aconv_proj, mconv_base, mconv_proj;           // BF16
    FpW qkv, o, gu, dn;
};

// The engine's tensor names: LayerWeightsIQ, the PLE and head globals, and the drafter's.
struct FpModel {
    FpLayer layer[q4iq::NUM_LAYERS];
    FpW ple_key, ple_val, ple_nk, ple_nq, ple_nc, ple_conv;       // PLE (layer 1); ple_conv BF16 [8192, 4]
    FpW out_hc_down, out_hc_up, out_hc_norm, lm_head;             // head
    FpW df_fc, df_hnorm, df_norm, df_sel_hproj, df_lm, df_pred_cb, df_succ_cb;  // drafter; df_lm is its compact head
    FpDfLayer df[q4iq::DF_NUM_LAYERS];
};
static_assert(sizeof(FpModel) % sizeof(FpW) == 0, "FpModel holds only FpW");

// FpModel holds only FpW, so its tensors are walked as an FpW array, copied out and back (no aliasing).
template <class F> void fp_each_ptr(FpModel& m, F&& f) {
    uint8_t* b = reinterpret_cast<uint8_t*>(&m);
    for (size_t i = 0; i < sizeof(FpModel) / sizeof(FpW); ++i) {
        FpW w;
        std::memcpy(&w, b + i * sizeof(FpW), sizeof w);
        f(w.p);
        std::memcpy(b + i * sizeof(FpW), &w, sizeof w);
    }
}

// ---------------------------------------------------------------- persistent state and I/O, owned by the engine

// Device pointers of the AMD_SECS buffers; stages read and write them in place, indexed by GDN or QSA layer number.
struct FpState {
    float* gdn_state[FP_GDN_LAYERS];                // gdn_state: F32 [32, 128, 128]
    float* gdn_conv[FP_GDN_LAYERS];                 // gdn_conv: F32 [3, 8192]
    uint16_t* ple_conv;                             // ple_conv: BF16 [9, 8192]
    int64_t* ple_prev;                              // ple_prev: [2]
    uint16_t* idx_tail[q4iq::NUM_QSA_LAYERS];       // idx_tail: BF16 [3, 128]
    uint16_t* df_k[q4iq::DF_NUM_LAYERS];            // df_k: BF16, 2048 x 2 x 128 as d_df_k_cache
    uint16_t* df_v[q4iq::DF_NUM_LAYERS];            // df_v
    uint8_t* kv_k[q4iq::NUM_QSA_LAYERS];            // kv_k: 512 (INT8) or 256 (INT4) bytes per position
    uint8_t* kv_v[q4iq::NUM_QSA_LAYERS];            // kv_v
    uint16_t* k_scales[q4iq::NUM_QSA_LAYERS];       // kv_scale: FP16, 32 bytes per position
    uint16_t* v_scales[q4iq::NUM_QSA_LAYERS];
    int8_t* idx_k_grp[q4iq::NUM_QSA_LAYERS];        // idx_keys: [groups, 128], a group per 4 positions
    float* idx_k_sc[q4iq::NUM_QSA_LAYERS];          // idx_keys: [groups]
    int32_t kv_mode, max_seq;                       // KV mode 1 (INT8) or 2 (INT4); positions the KV buffers hold
};

template <class F> void fp_each_ptr(FpState& s, F&& f) {
    for (auto& p : s.gdn_state) f(p);
    for (auto& p : s.gdn_conv) f(p);
    f(s.ple_conv);
    f(s.ple_prev);
    for (auto& p : s.idx_tail) f(p);
    for (auto& p : s.df_k) f(p);
    for (auto& p : s.df_v) f(p);
    for (auto& p : s.kv_k) f(p);
    for (auto& p : s.kv_v) f(p);
    for (auto& p : s.k_scales) f(p);
    for (auto& p : s.v_scales) f(p);
    for (auto& p : s.idx_k_grp) f(p);
    for (auto& p : s.idx_k_sc) f(p);
}

// A step's inputs and outputs in the engine's buffers.
struct FpIo {
    const int64_t* tok_ids;                         // d_tok_ids [T]
    const uint16_t* emb;                            // staged embedding rows: BF16 [T, 2048]
    const uint8_t* ple_rows;                        // staged PLE rows: [T, 16, ple_row_bytes], as d_ple_stage
    int64_t* out_ids;                               // d_out_ids [T]
    float* sample_logits;                           // d_sample_logits [T, VOCAB_SIZE]; null when sampling is off
    float* topk_v;                                  // d_topk_v [T, 64]
    int32_t* topk_i;                                // d_topk_i [T, 64]
    const q4iq::TreeSpecIQ* tree_spec;              // d_tree_spec; null for a chain
    const int8_t* commit_path;                      // d_commit_path [8]
    int64_t* df_top16_i;                            // d_df_top16_i
    float* df_top16_v;                              // d_df_top16_v
    uint32_t ple_fmt, ple_row_bytes;                // q4iq::PLE_FMT_* and its row size
    uint32_t abort;                                 // 0, or 1 + the kind of a stage that could not run
};

template <class F> void fp_each_ptr(FpIo& io, F&& f) {
    f(io.tok_ids);
    f(io.emb);
    f(io.ple_rows);
    f(io.out_ids);
    f(io.sample_logits);
    f(io.topk_v);
    f(io.topk_i);
    f(io.tree_spec);
    f(io.commit_path);
    f(io.df_top16_i);
    f(io.df_top16_v);
}

// ---------------------------------------------------------------- scratch: one arena sized at load from FpDims (decision 8)

// Size classes: rows per-row max(max_t, pf_chunk), window max_t, fixed 1, query tile FP_SEL_Q; "[.]" below is the class's rows.
enum FpClass : uint32_t { FP_ROW, FP_WIN, FP_FIX, FP_QT };

Q4AMD_FN constexpr size_t fp_class_rows(uint32_t cls, const FpDims& d) {
    return cls == FP_ROW ? (size_t)(d.max_t > d.pf_chunk ? d.max_t : d.pf_chunk)
         : cls == FP_WIN ? (size_t)d.max_t
         : cls == FP_QT  ? (size_t)FP_SEL_Q : (size_t)1;
}

// Member, element type, class and elements per row (an expression that may read FpDims d); groups by writer, a stage task adds rows in its own.
#define FP_SCRATCH_LIST(X)                                                                                         \
    /* hyper-connections: EMBED, HC_DOWN, HC_UP, HC_CVEC, BLOCK_OUT, MOE_OUT */                                    \
    X(hyp, uint16_t, FP_ROW, 8192)                 /* BF16 [., 8192], hyper (a Windows macro): the 4 streams */    \
    X(hyp_ss, float, FP_ROW, 4 * 64)               /* [., 4, 64], hyp's sum of squares per stream and 32-row tile */ \
    X(hc_inv, float, FP_ROW, 4)                    /* [., 4], inverse RMS per stream */                            \
    X(down, uint16_t, FP_ROW, 256)                 /* BF16 [., 256], as k_hc_down_silu_q8_inj's down_bf */         \
    X(inj, float, FP_ROW, 4)                       /* [., 4], as its inj_out */                                    \
    X(mixed, uint16_t, FP_ROW, 2048)               /* BF16 [., 2048] */                                            \
    X(mixed_q8, FpQ8, FP_ROW, 64)                  /* [., 64 blocks], mixed quantised */                           \
    X(taps, uint16_t, FP_ROW, 5 * 2048)            /* BF16 [., 5, 2048], mixed at the drafter's taps */            \
                                                                                                                   \
    /* PLE: PLE_KV, PLE_GATE, PLE_CONV */                                                                          \
    X(ple_k, uint16_t, FP_ROW, 8192)               /* BF16 [., 8192], as d_ple_k */                                \
    X(ple_v, uint16_t, FP_ROW, 2048)               /* BF16 [., 2048], as d_ple_v */                                \
    X(ple_gv, uint16_t, FP_ROW, 8192)              /* BF16 [., 8192], as d_ple_gv */                               \
    X(ple_gvn, uint16_t, FP_ROW, 8192)             /* BF16 [., 8192], as d_ple_gvn */                              \
                                                                                                                   \
    /* GDN: GDN_IN, GDN_CORE; window and pending rows of decision 10 */                                            \
    X(qkvz, uint16_t, FP_ROW, 12288)               /* BF16 [., 12288], pre-conv q, k, v, then z */                 \
    X(ba, float, FP_ROW, 64)                       /* [., 64], beta 0..31 and alpha 32..63, raw */                 \
    X(gdn_save, uint16_t, FP_WIN, FP_GDN_LAYERS * 12288)  /* BF16 [30, max_t, 12288], pre-conv rows of a step that does not write state */ \
    X(ba_save, float, FP_WIN, FP_GDN_LAYERS * 64)  /* [30, max_t, 64], its beta and alpha */                       \
    X(win_kv, uint16_t, FP_FIX, 2 * FP_GDN_LAYERS * FP_PEND_T * 6144)  /* BF16 [2][30][8][6144], post-conv k then v */ \
    X(win_ba, float, FP_FIX, 2 * FP_GDN_LAYERS * FP_PEND_T * 64)       /* [2][30][8][64], raw beta and alpha */  \
                                                                                                                   \
    /* block core: GDN_CORE or QSA_MERGE, read by BLOCK_OUT */                                                     \
    X(core, uint16_t, FP_ROW, 4096)                /* BF16 [., 4096] */                                            \
    X(core_ss, float, FP_ROW, 32 * 16)             /* [., 32, 16], core's sum of squares per head and stripe */    \
    X(core_q8, FpQ8, FP_ROW, 128)                  /* [., 128 blocks], core quantised */                           \
                                                                                                                   \
    /* QSA: QSA_IN, QSA_SCORE, QSA_PICK, QSA_ATT, QSA_MERGE */                                                     \
    X(q, uint16_t, FP_ROW, 4096)                   /* BF16 [., 16, 256], roped queries */                          \
    X(gate, uint16_t, FP_ROW, 4096)                /* BF16 [., 16, 256], output gates */                           \
    X(idx_q, int8_t, FP_ROW, 512)                  /* [., 4, 128], indexer queries */                              \
    X(idx_qs, float, FP_ROW, 4)                    /* [., 4], their scales */                                      \
    X(spec_gk, int8_t, FP_ROW, 128)                /* [., 128], key of the group ending at that node, as idx_k_grp */ \
    X(spec_gk_sc, float, FP_ROW, 1)                /* [.], its scale, as idx_k_sc */                               \
    X(sel, int32_t, FP_ROW, 512)                   /* [., 512], selected groups */                                 \
    X(idx_save, uint16_t, FP_WIN, q4iq::NUM_QSA_LAYERS * 128)  /* BF16 [10, max_t, 128], raw indexer keys, as d_idx_raw_save */ \
    X(scores, float, FP_QT, d.max_groups)          /* [64, max_groups], a query tile's group scores */             \
    X(att_part, float, FP_QT, 16 * 16 * 258)       /* [64, 16, 16, 258], per head and split: 256 values, max, sum */ \
                                                                                                                   \
    /* MoE: MOE_GATE, MOE_GU, MOE_OUT */                                                                           \
    X(ex_id, int32_t, FP_ROW, 8)                   /* [., 8], each router slot's expert */                         \
    X(ex_w, float, FP_ROW, 8)                      /* [., 8], its weight */                                        \
    X(sh_gate, float, FP_ROW, 1)                   /* [.], raw shared-expert gate dot */                           \
    X(sh_act, FpQ8, FP_ROW, 16)                    /* [., 16 blocks], shared-expert activation */                  \
    X(act, FpQ8, FP_ROW, 8 * 16)                   /* [., 8, 16 blocks], routed activation per slot, as d_moe_inter_q8 */ \
                                                                                                                   \
    /* head: HEAD, HEAD_MERGE */                                                                                   \
    X(head_v, float, FP_WIN, FP_HEAD_PARTS)        /* [max_t, 512], best logit per vocabulary slice */             \
    X(head_i, int32_t, FP_WIN, FP_HEAD_PARTS)      /* [max_t, 512], its id */                                      \
                                                                                                                   \
    /* drafter: DF_* */                                                                                            \
                                                                                                                   \
    /* commit: CM_* */                                                                                             \
                                                                                                                   \
    /* prefill: PF_* */

enum FpBuf : uint32_t {
#define FP_X_(name, type, cls, count) FB_##name,
    FP_SCRATCH_LIST(FP_X_)
#undef FP_X_
    FB_COUNT
};

// Bytes of scratch buffer b at d; 0 past the list.
Q4AMD_FN constexpr size_t fp_buf_bytes(uint32_t b, const FpDims& d) {
    switch (b) {
#define FP_X_(name, type, cls, count) case FB_##name: return sizeof(type) * fp_class_rows(cls, d) * (size_t)(count);
        FP_SCRATCH_LIST(FP_X_)
#undef FP_X_
        default: return 0;
    }
}

// Byte offset of buffer b in the arena at d: list order, each 256-byte aligned; fp_buf_off(FB_COUNT, d) is the arena size.
Q4AMD_FN constexpr size_t fp_buf_off(uint32_t b, const FpDims& d) {
    size_t o = 0;
    for (uint32_t i = 0; i < b; ++i) o += (fp_buf_bytes(i, d) + 255) & ~(size_t)255;
    return o;
}

Q4AMD_FN constexpr size_t fp_scratch_bytes(const FpDims& d) { return fp_buf_off(FB_COUNT, d); }

// The buffers, and the dims they were sized for: a stage reads strides such as max_t and max_groups from dims.
struct FpScratch {
    FpDims dims;
#define FP_X_(name, type, cls, count) type* name;
    FP_SCRATCH_LIST(FP_X_)
#undef FP_X_
};

// Points every member at its place in an arena of fp_scratch_bytes(d) and records d.
inline void fp_scratch_bind(FpScratch& s, uint8_t* base, const FpDims& d) {
    s.dims = d;
#define FP_X_(name, type, cls, count) s.name = reinterpret_cast<type*>(base + fp_buf_off(FB_##name, d));
    FP_SCRATCH_LIST(FP_X_)
#undef FP_X_
}

template <class F> void fp_each_ptr(FpScratch& s, F&& f) {
#define FP_X_(name, type, cls, count) f(s.name);
    FP_SCRATCH_LIST(FP_X_)
#undef FP_X_
}

// ---------------------------------------------------------------- context and the per-kind functions

struct FpCtx { const FpModel* m; FpScratch* s; FpState* st; FpIo* io; FpStep step; };

#if defined(__HIPCC__)
// Kernel k_amd_fp_<kind><W> over fp_<kind>_wg<W>, one workgroup per task; W = 8 runs the c8 bodies, W = 16 the w16 ones.
#define FP_WRAPPER(kind)                                                                                   \
    template <int W> __global__ __launch_bounds__(FP_BLOCK) void k_amd_fp_##kind(const FpCtx* c, const FpStage* st) { \
        __shared__ uint32_t lds[FP_LDS_WORDS];                                                             \
        fp_##kind##_wg<W>(c, st, blockIdx.x, lds);                                                         \
    }
#endif

}  // namespace q4amd::fp
