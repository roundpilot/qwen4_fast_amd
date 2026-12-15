// Fast-path shared types (phase 2 plan, "Shared interfaces"): kinds, tensors, stages, steps, context, scratch layout, state views.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "amd/compat_int.hpp"
#include "amd/tape.hpp"
#include "model_format_iq.hpp"

namespace q4amd::fp {

constexpr int FP_LDS_WORDS = 7168;                     // 28 KiB per workgroup
constexpr int FP_MAX_T = 128;                          // tokens in one step: windows, bursts and prefill chunks
constexpr int FP_BLOCK = 256;                          // threads per workgroup in every stage
constexpr int FP_PEND_T = 8;                           // pending GDN rows per layer (rule K5)
constexpr int FP_GDN_LAYERS = q4iq::NUM_LAYERS - q4iq::NUM_QSA_LAYERS;
constexpr int FP_HEAD_PARTS = 512;                     // vocabulary slices HEAD writes and HEAD_MERGE reduces

enum Kind : uint32_t { EMBED, HC_DOWN, HC_UP, PLE, GDN_IN, GDN_CORE, QSA_IN, QSA_SEL, QSA_ATT, BLOCK_OUT,
                       MOE_GATE, MOE_EXP, MOE_SUM, HEAD, HEAD_MERGE, DF_BODY, DF_HEAD, DF_SELECT, DF_CTX,
                       CM_GDN, CM_CONV, CM_KV, CM_IDX, PF_MOE, PF_GDN, PF_QSA, KIND_COUNT };

// The <kind> of fp_ref_<kind>, fp_<kind>_wg, k_amd_fp_<kind>, FP_STUB and fpk's lines, in enum order.
constexpr const char* FP_KIND_NAMES[] = {"embed", "hc_down", "hc_up", "ple", "gdn_in", "gdn_core", "qsa_in", "qsa_sel", "qsa_att",
                                         "block_out", "moe_gate", "moe_exp", "moe_sum", "head", "head_merge", "df_body", "df_head",
                                         "df_select", "df_ctx", "cm_gdn", "cm_conv", "cm_kv", "cm_idx", "pf_moe", "pf_gdn", "pf_qsa"};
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

struct FpW { const uint8_t* p; uint32_t type, n, k, row_bytes; };  // one repacked tensor, rows of n by k
struct FpStage { uint32_t kind, layer, dep, n_tasks, arg[4]; };    // dep: index of the stage waited on, or TAPE_NO_DEP
// T tokens from position pos0; parent[i] is the slot token i follows in this step, -1 for the committed state (a chain is i - 1).
struct FpStep { int T, pos0; uint8_t sparse, writes_state, head_mode, n_pending; int8_t parent[FP_MAX_T]; };
static_assert(sizeof(FpW) == 24 && sizeof(FpStage) == 32 && sizeof(FpStep) == 12 + FP_MAX_T, "plan layouts");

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

// ---------------------------------------------------------------- scratch: one arena, a buffer per stage boundary of decision 7

// Member, element type and count, sized for FP_MAX_T unless the count says otherwise; groups by writer, a stage task adds rows in its own.
#define FP_SCRATCH_LIST(X)                                                                                 \
    /* hyper-connections: EMBED, HC_DOWN, HC_UP, BLOCK_OUT, MOE_SUM */                                     \
    X(hyp, uint16_t, FP_MAX_T * 8192)              /* BF16 [T, 8192], hyper (a Windows macro): the 4 streams */ \
    X(normed, uint16_t, FP_MAX_T * 8192)           /* BF16 [T, 8192], grouped RMSNorm of hyp */            \
    X(down, uint16_t, FP_MAX_T * 256)              /* BF16 [T, 256], as k_hc_down_silu_q8_inj's down_bf */ \
    X(inj, float, FP_MAX_T * 4)                    /* [T, 4], as its inj_out */                            \
    X(mixed, uint16_t, FP_MAX_T * 2048)            /* BF16 [T, 2048] */                                    \
    X(taps, uint16_t, FP_MAX_T * 5 * 2048)         /* BF16 [T, 5, 2048], mixed at the drafter's taps */    \
                                                                                                           \
    /* PLE */                                                                                              \
                                                                                                           \
    /* GDN: GDN_IN, GDN_CORE */                                                                            \
    X(qkvz, uint16_t, FP_MAX_T * 12288)            /* BF16 [T, 12288], post-conv q, k, v, then z */        \
    X(ba, float, FP_MAX_T * 64)                    /* [T, 64], beta 0..31 and alpha 32..63, raw */         \
                                                                                                           \
    /* block core: GDN_CORE or QSA_ATT, read by BLOCK_OUT */                                               \
    X(core, uint16_t, FP_MAX_T * 4096)             /* BF16 [T, 4096] */                                    \
                                                                                                           \
    /* QSA: QSA_IN, QSA_SEL, QSA_ATT */                                                                    \
    X(q, uint16_t, FP_MAX_T * 4096)                /* BF16 [T, 16, 256], roped queries */                  \
    X(gate, uint16_t, FP_MAX_T * 4096)             /* BF16 [T, 16, 256], output gates */                   \
    X(idx_q, int8_t, FP_MAX_T * 512)               /* [T, 4, 128], indexer queries */                      \
    X(idx_qs, float, FP_MAX_T * 4)                 /* [T, 4], their scales */                              \
    X(sel, int32_t, FP_MAX_T * 512)                /* [T, 512], selected groups */                         \
                                                                                                           \
    /* MoE: MOE_GATE, MOE_EXP, MOE_SUM */                                                                  \
    X(ex_id, int32_t, FP_MAX_T * 8)                /* [T, 8], each router slot's expert */                 \
    X(ex_w, float, FP_MAX_T * 8)                   /* [T, 8], its weight */                                \
    X(sh_gate, float, FP_MAX_T)                    /* [T], raw shared-expert gate dot */                   \
    X(sh_act, uint16_t, FP_MAX_T * 512)            /* BF16 [T, 512], shared-expert activation */           \
    X(slot, float, FP_MAX_T * 8 * 2048)            /* [T, 8, 2048], a cell per router slot (rule K10) */   \
    X(sh_out, uint16_t, FP_MAX_T * 2048)           /* BF16 [T, 2048], shared-expert output */              \
                                                                                                           \
    /* head: HEAD, HEAD_MERGE */                                                                           \
    X(head_v, float, FP_MAX_T * FP_HEAD_PARTS)     /* [T, 512], best logit per vocabulary slice */         \
    X(head_i, int32_t, FP_MAX_T * FP_HEAD_PARTS)   /* [T, 512], its id */                                  \
                                                                                                           \
    /* drafter: DF_* */                                                                                    \
                                                                                                           \
    /* commit: CM_*, the pending rows of rule K5 */                                                        \
    X(pend_kv, uint16_t, FP_GDN_LAYERS * FP_PEND_T * 6144)  /* BF16 [30, 8, 6144], k then v */             \
    X(pend_ba, float, FP_GDN_LAYERS * FP_PEND_T * 64)       /* [30, 8, 64], beta and decay */              \
                                                                                                           \
    /* prefill: PF_* */

enum FpBuf : uint32_t {
#define FP_X_(name, type, count) FB_##name,
    FP_SCRATCH_LIST(FP_X_)
#undef FP_X_
    FB_COUNT
};

// Bytes of scratch buffer b.
Q4AMD_FN constexpr size_t fp_buf_bytes(uint32_t b) {
    switch (b) {
#define FP_X_(name, type, count) case FB_##name: return sizeof(type) * (size_t)(count);
        FP_SCRATCH_LIST(FP_X_)
#undef FP_X_
        default: return 0;
    }
}

// Byte offset of buffer b in the arena: list order, each 256-byte aligned; fp_buf_off(FB_COUNT) is the arena size.
Q4AMD_FN constexpr size_t fp_buf_off(uint32_t b) {
    size_t o = 0;
    for (uint32_t i = 0; i < b; ++i) o += (fp_buf_bytes(i) + 255) & ~(size_t)255;
    return o;
}
constexpr size_t FP_SCRATCH_BYTES = fp_buf_off(FB_COUNT);

struct FpScratch {
#define FP_X_(name, type, count) type* name;
    FP_SCRATCH_LIST(FP_X_)
#undef FP_X_
};

// Points every member at its place in an arena of FP_SCRATCH_BYTES.
inline void fp_scratch_bind(FpScratch& s, uint8_t* base) {
#define FP_X_(name, type, count) s.name = reinterpret_cast<type*>(base + fp_buf_off(FB_##name));
    FP_SCRATCH_LIST(FP_X_)
#undef FP_X_
}

template <class F> void fp_each_ptr(FpScratch& s, F&& f) {
#define FP_X_(name, type, count) f(s.name);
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
