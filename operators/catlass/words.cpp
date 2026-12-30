// Original BF16 vocabulary projection. Keep the accumulation and output in the
// same types as the target, with a fixed inner accumulation order.
#define K_MAX_SHAPE_DIM 0
#include <acl/acl.h>
#include <catlass/arch/arch.hpp>
#include <catlass/arch/resource.hpp>
#include <catlass/gemm/block/block_mmad.hpp>
#include <catlass/gemm/dispatch_policy.hpp>
#include <catlass/gemm/gemm_type.hpp>
#include "kernel_operator.h"
namespace {
using namespace Catlass;
using namespace AscendC;
using R = Catlass::layout::RowMajor;
using B = bfloat16_t;
using NZ = Catlass::layout::nZ;
using A2 = Arch::AtlasA2;
using Mat = Gemm::GemmType<B, R>;
using Weight = Gemm::GemmType<B, NZ>;
template <class T> CATLASS_DEVICE GlobalTensor<T> as(GM_ADDR p) {
    GlobalTensor<T> x;
    x.SetGlobalBuffer((__gm__ T *)p);
    return x;
}
template <int N, int K, int KK>
CATLASS_GLOBAL void score_words(GM_ADDR input, GM_ADDR weights, GM_ADDR output, uint32_t m,
                                uint32_t n, uint32_t k) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#ifdef __DAV_CUBE__
    using Dot = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<true>, GemmShape<128, N, K>,
                                       GemmShape<128, N, KK>, Mat, Weight, Mat>;
    Arch::Resource<A2> pool;
    Dot mm(pool);
    auto X = as<B>(input), W = as<B>(weights), Y = as<B>(output);
    W.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    NZ full = NZ::template MakeLayout<B>(k, n);
    uint32_t columns = (n + N - 1) / N, jobs = columns * ((m + 127) / 128);
    for (uint32_t i = GetBlockIdx(); i < jobs; i += GetBlockNum()) {
        uint32_t row = i / columns * 128, col = i % columns * N;
        uint32_t count = m - row < 128 ? m - row : 128, width = n - col < N ? n - col : N;
        mm(X[row * k], R(m, k), W[full.GetOffset(MakeCoord(0u, col))], full, Y[row * n + col],
           R(m, n), GemmCoord(count, width, k));
    }
    PipeBarrier<PIPE_ALL>();
#endif
}
} // namespace
extern "C" void head_matmul(int m, int n, int k, uint8_t *x, uint8_t *w, uint8_t *y,
                            aclrtStream stream) {
    score_words<256, 256, 64><<<20, 0, stream>>>(x, w, y, m, n, k);
}
