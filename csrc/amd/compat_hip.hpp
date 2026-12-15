// CUDA names for the HIP build (Q4_AMD_HIP): runtime, types, conversions and warp intrinsics, compile-time only.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#include <functional>

#include "amd/arith_host.hpp"

// Runtime: every cuda* name of engine_iq.cu and prefix_cache.cuh (graphs: the replay shim below).
#define cudaDeviceProp hipDeviceProp_t
#define cudaErrorCudartUnloading hipErrorDeinitialized
#define cudaError_t hipError_t
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEvent_t hipEvent_t
#define cudaFree hipFree
#define cudaFreeHost hipHostFree
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaGetErrorString hipGetErrorString
#define cudaGetLastError hipGetLastError
#define cudaHostAlloc hipHostMalloc
#define cudaHostAllocDefault hipHostMallocDefault
#define cudaHostAllocMapped hipHostMallocMapped
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaHostRegister hipHostRegister
#define cudaHostRegisterMapped hipHostRegisterMapped
#define cudaHostRegisterPortable hipHostRegisterPortable
#define cudaHostRegisterReadOnly hipHostRegisterReadOnly
#define cudaHostUnregister hipHostUnregister
#define cudaMalloc hipMalloc
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStream_t hipStream_t
#define cudaSuccess hipSuccess

// Graphs: hipGraph is not used; an exec is the stored closure, run again on launch (every site passes `stream`).
namespace q4amd {
using Replay = std::function<void()>;
inline hipError_t replay_launch(Replay* g, hipStream_t) {
    if (!g) return hipErrorInvalidValue;
    (*g)();
    return hipSuccess;
}
inline hipError_t replay_destroy(Replay* g) {
    delete g;
    return hipSuccess;
}
}  // namespace q4amd
#define cudaGraphExec_t q4amd::Replay*
#define cudaGraphLaunch q4amd::replay_launch
#define cudaGraphExecDestroy q4amd::replay_destroy

// Types and the one conversion HIP lacks; every other conversion the tree uses has its CUDA name in HIP.
typedef __hip_bfloat16 __nv_bfloat16;
typedef __hip_bfloat162 __nv_bfloat162;
static __host__ __device__ inline __hip_bfloat162 __floats2bfloat162_rn(float a, float b) {
    return __hip_bfloat162{__float2bfloat16(a), __float2bfloat16(b)};
}

// Integer intrinsics: exact q4amd:: forms (byte_perm uses the low 3 bits of each selector nibble, as CUDA).
static __device__ __forceinline__ int __dp4a(int a, int b, int c) { return q4amd::dp4a_ss(a, b, c); }
static __device__ __forceinline__ unsigned __dp4a(unsigned a, unsigned b, unsigned c) { return q4amd::dp4a_uu(a, b, c); }
#define __byte_perm(x, y, s) q4amd::byte_perm(x, y, s)
#define __vadd4(a, b) q4amd::vadd4(a, b)
#define __vsub4(a, b) q4amd::vsub4(a, b)
#define __vcmpeq4(a, b) q4amd::vcmpeq4(a, b)
#define __vcmpne4(a, b) q4amd::vcmpne4(a, b)
#define __popc(x) q4amd::popc32(x)

// Warp intrinsics for wave32: the mask is dropped (every site passes the full warp), ballots truncated to 32 bits.
#define __shfl_sync(m, ...) __shfl(__VA_ARGS__)
#define __shfl_up_sync(m, ...) __shfl_up(__VA_ARGS__)
#define __shfl_down_sync(m, ...) __shfl_down(__VA_ARGS__)
#define __shfl_xor_sync(m, ...) __shfl_xor(__VA_ARGS__)
#define __ballot_sync(m, p) q4amd::ballot32(__ballot(p))
#define __any_sync(m, p) (q4amd::ballot32(__ballot(p)) != 0u)
// Not nothing: all 8 sites hand LDS values between lanes, so keep the wave fence (HIP 7's own __syncwarp).
#define __syncwarp() (__builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront"), __builtin_amdgcn_wave_barrier(), \
                      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront"))

namespace q4amd {
// The kernels' mma helpers: each lane shuffles in the fragment registers it needs, then mma_lane_ (the _emul order).
template <int KW, bool BF, class T>
__device__ __forceinline__ void mma_dev_(T& d0, T& d1, T& d2, T& d3, const uint32_t* a, const uint32_t* b) {
    T d[4] = {d0, d1, d2, d3};
    mma_lane_<KW, BF>((int)__lane_id(), d, [&](int r, int s) { return __shfl(a[r], s); },
                      [&](int r, int s) { return __shfl(b[r], s); });
    d0 = d[0]; d1 = d[1]; d2 = d[2]; d3 = d[3];
}
}  // namespace q4amd
