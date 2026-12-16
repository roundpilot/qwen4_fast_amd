// Standalone launcher (Wave A, D1(b)): one kernel per stage in program order; its host double runs the fp_ref_ functions.
#pragma once
#include "amd/fast/fp_stubs.hpp"

namespace q4amd::fp {

// Enum and name of every kind, for the dispatch switches below.
#define FP_KINDS_(X)                                                                                                   \
    X(EMBED, embed) X(HC_DOWN, hc_down) X(HC_UP, hc_up) X(HC_CVEC, hc_cvec) X(PLE_KV, ple_kv) X(PLE_GATE, ple_gate)       \
    X(PLE_CONV, ple_conv) X(GDN_IN, gdn_in) X(GDN_CORE, gdn_core) X(QSA_IN, qsa_in) X(QSA_SCORE, qsa_score)               \
    X(QSA_PICK, qsa_pick) X(QSA_ATT, qsa_att) X(QSA_MERGE, qsa_merge) X(BLOCK_OUT, block_out) X(MOE_GATE, moe_gate)       \
    X(MOE_GU, moe_gu) X(MOE_OUT, moe_out) X(HEAD, head) X(HEAD_MERGE, head_merge) X(DF_EMBED, df_embed)                   \
    X(DF_COEF, df_coef) X(DF_QKV, df_qkv) X(DF_ATT, df_att) X(DF_MERGE, df_merge) X(DF_O, df_o) X(DF_GU, df_gu)           \
    X(DF_DN, df_dn) X(DF_HEAD, df_head) X(DF_SELECT, df_select) X(DF_CTX, df_ctx) X(CM_GDN, cm_gdn) X(CM_CONV, cm_conv)   \
    X(CM_KV, cm_kv) X(CM_IDX, cm_idx) X(PF_GDN_PREP, pf_gdn_prep) X(PF_GDN_OUT, pf_gdn_out)

#define FP_X_(K, k) static_assert(fp_kind_index(#k) == K, "FP_KINDS_ out of step with FP_KIND_NAMES");
FP_KINDS_(FP_X_)
#undef FP_X_
#define FP_X_(K, k) +1
static_assert(0 FP_KINDS_(FP_X_) == KIND_COUNT, "FP_KINDS_ names every kind");
#undef FP_X_

// Workgroup body width of a step: c8 up to 8 tokens, w16 above.
Q4AMD_FN constexpr int fp_width(int T) { return T <= 8 ? 8 : 16; }

// Runs prog[0..n) in program order through launch(stage, index, width) and returns the first nonzero result, or 0.
template <class L> int fp_run_program(const FpCtx& c, const FpStage* prog, int n, L&& launch) {
    const int w = fp_width(c.step.T);
    for (int i = 0; i < n; ++i)
        if (const int e = launch(prog[i], i, w)) return e;
    return 0;
}

// Host reference of one stage by its kind; an unknown kind sets io->abort as a stub does.
inline void fp_ref_stage(const FpCtx* c, const FpStage* st) {
    switch (st->kind) {
#define FP_X_(K, k) case K: fp_ref_##k(c, st); return;
        FP_KINDS_(FP_X_)
#undef FP_X_
        default: c->io->abort = 1u + st->kind;
    }
}

#if defined(__HIPCC__)
// One stage's kernel at width W, grid of n_tasks workgroups.
template <int W> hipError_t fp_launch_kind(uint32_t kind, uint32_t grid, const FpCtx* c, const FpStage* st, hipStream_t s) {
    switch (kind) {
#define FP_X_(K, k) case K: k_amd_fp_##k<W><<<grid, FP_BLOCK, 0, s>>>(c, st); break;
        FP_KINDS_(FP_X_)
#undef FP_X_
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}

// c and prog are the host copies the launcher reads; d_c and d_prog are their device copies, which the kernels read.
inline hipError_t fp_run_standalone(const FpCtx& c, const FpStage* prog, int n, const FpCtx* d_c, const FpStage* d_prog, hipStream_t s) {
    return (hipError_t)fp_run_program(c, prog, n, [&](const FpStage& st, int i, int w) {
        return (int)(w == 8 ? fp_launch_kind<8>(st.kind, st.n_tasks, d_c, d_prog + i, s)
                            : fp_launch_kind<16>(st.kind, st.n_tasks, d_c, d_prog + i, s));
    });
}
#endif

}  // namespace q4amd::fp
