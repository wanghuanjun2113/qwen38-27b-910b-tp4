#define K_MAX_SHAPE_DIM 0
#include <acl/acl.h>
#include <catlass/arch/arch.hpp>
#include <catlass/gemm/block/block_mmad.hpp>
#include <catlass/gemm/block/block_swizzle.hpp>
#include <catlass/gemm/device/device_gemm.hpp>
#include <catlass/gemm/dispatch_policy.hpp>
#include <catlass/gemm/gemm_type.hpp>
#include <catlass/gemm/kernel/basic_matmul.hpp>
#include "kernel_operator.h"

namespace {
using namespace Catlass;
template <class T> using ND = Gemm::GemmType<T, layout::RowMajor>;
struct SmallArgs {
    uint32_t m, n, k;
    uint8_t *a, *b, *c;
    aclrtStream stream;
};

template <typename Storage, int N, int K, int KK, int M = 128> int product(SmallArgs p) {
    using Weight = Gemm::GemmType<int8_t, Storage>;
    using Pipe = Gemm::MmadAtlasA2Pingpong<false>;
    using Block = Gemm::Block::BlockMmad<Pipe, GemmShape<M, N, K>, GemmShape<M, N, KK>, ND<int8_t>,
                                         Weight, ND<int32_t>>;
    using Grid = Gemm::Block::GemmIdentityBlockSwizzle<1, 0>;
    using Main = Gemm::Kernel::BasicMatmul<Block, void, Grid>;
    using Kernel = Gemm::Device::DeviceGemm<Main>;
    if (!p.m || !p.n || !p.k || p.n % 32 || p.k % 256)
        return -1;
    typename Kernel::Arguments args{GemmCoord(p.m, p.n, p.k), p.a, p.b, p.c};
    Kernel f;
    if (f.Initialize(args, nullptr) != Status::kSuccess)
        return -2;
    return f(p.stream, 20) == Status::kSuccess ? 0 : -3;
}
} // namespace
namespace {
using namespace Catlass;
using namespace AscendC;
using R = Catlass::layout::RowMajor;
using A2 = Arch::AtlasA2;
template <class T, class L> using Mat = Gemm::GemmType<T, L>;
template <class T> CATLASS_DEVICE GlobalTensor<T> tensor(GM_ADDR p) {
    GlobalTensor<T> x;
    x.SetGlobalBuffer((__gm__ T *)p);
    return x;
}
template <int Width, int Inner, int Rows, bool Unit>
CATLASS_GLOBAL void split_columns(GM_ADDR x, GM_ADDR weights, GM_ADDR y, uint32_t m, uint32_t n,
                                  uint32_t k, uint32_t waves, int hint) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#ifdef __DAV_CUBE__
    constexpr uint32_t align = 16;
    constexpr int Step = 512;
    using Layout = Catlass::layout::nZ;
    using Dot = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<Unit>,
                                       GemmShape<Rows, Width, Step>, GemmShape<Rows, Width, Inner>,
                                       Mat<int8_t, R>, Mat<int8_t, Layout>, Mat<int32_t, R>>;
    Arch::Resource<A2> pool;
    Dot mm(pool);
    auto X = tensor<int8_t>(x), W = tensor<int8_t>(weights);
    if (hint)
        W.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    auto Y = tensor<int32_t>(y);
    auto wb = Layout::template MakeLayout<int8_t>(k, n);
    uint32_t units = n / align, parts = waves * 20;
    for (uint32_t t = GetBlockIdx(); t < parts; t += 20) {
        uint32_t first = (t * units / parts) * align;
        uint32_t size = ((t + 1) * units / parts) * align - first;
        auto B = W[wb.GetOffset(MakeCoord(0u, first))];
        for (uint32_t row = 0; row < m; row += Rows) {
            uint32_t rows = m - row < Rows ? m - row : Rows;
            mm(X[row * k], R(m, k), B, wb, Y[row * n + first], R(m, n), GemmCoord(rows, size, k));
        }
    }
    PipeBarrier<PIPE_ALL>();
#endif
}

} // namespace

extern "C" int small_mm(int row, uint32_t m, uint32_t n, uint32_t k, uint8_t *x, uint8_t *w,
                        uint8_t *y, aclrtStream stream) {
    SmallArgs p{m, n, k, x, w, y, stream};
    if (row)
        return product<Catlass::layout::zN, 256, 512, 128>(p);
    if (n == 8704) {
        // One-use FFN weights do not need to displace the following activations.
        if (m <= 64)
            split_columns<448, 64, 64, true><<<20, 0, stream>>>(x, w, y, m, n, k, 1, 1);
        else
            split_columns<224, 128, 128, false><<<20, 0, stream>>>(x, w, y, m, n, k, 2, 1);
    } else if (m <= 48 && (n == 4128 || n == 3584)) {
        split_columns<224, 128, 128, false><<<20, 0, stream>>>(x, w, y, m, n, k, 1, 0);
    } else
        return product<Catlass::layout::nZ, 256, 512, 128>(p);
    return 0;
}
