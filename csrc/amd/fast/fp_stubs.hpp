// Kinds not built yet, one FP_STUB line each; a stage task deletes its lines when it adds its header below.
#pragma once
#include "amd/fast/fp_types.hpp"

#if __has_include("amd/fast/fp_hc.hpp")
#include "amd/fast/fp_hc.hpp"
#endif
#if __has_include("amd/fast/fp_gdn.hpp")
#include "amd/fast/fp_gdn.hpp"
#endif
#if __has_include("amd/fast/fp_qsa.hpp")
#include "amd/fast/fp_qsa.hpp"
#endif
#if __has_include("amd/fast/fp_idx.hpp")
#include "amd/fast/fp_idx.hpp"
#endif
#if __has_include("amd/fast/fp_moe.hpp")
#include "amd/fast/fp_moe.hpp"
#endif
#if __has_include("amd/fast/fp_head.hpp")
#include "amd/fast/fp_head.hpp"
#endif
#if __has_include("amd/fast/fp_ple.hpp")
#include "amd/fast/fp_ple.hpp"
#endif
#if __has_include("amd/fast/fp_draft.hpp")
#include "amd/fast/fp_draft.hpp"
#endif
#if __has_include("amd/fast/fp_commit.hpp")
#include "amd/fast/fp_commit.hpp"
#endif
#if __has_include("amd/fast/fp_pf_gdn.hpp")
#include "amd/fast/fp_pf_gdn.hpp"
#endif

#if defined(__HIPCC__)
#define FP_STUB_DEV_(kind)                                                                                    \
    template <int W> __device__ void fp_##kind##_wg(const FpCtx* c, const FpStage*, uint32_t, uint32_t*) { \
        constexpr uint32_t k_ = fp_kind_index(#kind);                                                         \
        if (threadIdx.x == 0) c->io->abort = 1u + k_;                                                         \
    }                                                                                                         \
    FP_WRAPPER(kind)
#else
#define FP_STUB_DEV_(kind)
#endif

// A kind not built yet: fp_ref_<kind>, fp_<kind>_wg and k_amd_fp_<kind> set io->abort to 1 + its own kind and write nothing else.
#define FP_STUB(kind)                                                                       \
    static_assert(fp_kind_index(#kind) < KIND_COUNT, "FP_STUB names no kind");               \
    Q4AMD_FN void fp_ref_##kind(const FpCtx* c, const FpStage*) {                           \
        constexpr uint32_t k_ = fp_kind_index(#kind);                                       \
        c->io->abort = 1u + k_;                                                             \
    }                                                                                       \
    FP_STUB_DEV_(kind)

namespace q4amd::fp {

FP_STUB(embed)

FP_STUB(hc_down)

FP_STUB(hc_up)

FP_STUB(hc_cvec)

FP_STUB(ple_kv)

FP_STUB(ple_gate)

FP_STUB(ple_conv)

FP_STUB(gdn_in)

FP_STUB(gdn_core)

FP_STUB(qsa_in)

FP_STUB(qsa_score)

FP_STUB(qsa_pick)

FP_STUB(qsa_att)

FP_STUB(qsa_merge)

FP_STUB(block_out)

FP_STUB(moe_gate)

FP_STUB(moe_gu)

FP_STUB(moe_out)

FP_STUB(head)

FP_STUB(head_merge)

FP_STUB(df_embed)

FP_STUB(df_coef)

FP_STUB(df_qkv)

FP_STUB(df_att)

FP_STUB(df_merge)

FP_STUB(df_o)

FP_STUB(df_gu)

FP_STUB(df_dn)

FP_STUB(df_head)

FP_STUB(df_select)

FP_STUB(df_ctx)

FP_STUB(cm_gdn)

FP_STUB(cm_conv)

FP_STUB(cm_kv)

FP_STUB(cm_idx)

FP_STUB(pf_gdn_prep)

FP_STUB(pf_gdn_out)

}  // namespace q4amd::fp
