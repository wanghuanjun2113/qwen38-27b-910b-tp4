// Joint FP32 head update and causal BF16 output, one cube per head.
#define K_MAX_SHAPE_DIM 0
#include <acl/acl.h>
#include <catlass/arch/arch.hpp>
#include <catlass/arch/cross_core_sync.hpp>
#include <catlass/arch/resource.hpp>
#include <catlass/gemm/block/block_mmad.hpp>
#include <catlass/gemm/dispatch_policy.hpp>
#include <catlass/gemm/gemm_type.hpp>
#include "kernel_operator.h"
namespace {
using namespace Catlass;
using namespace AscendC;
using B = bfloat16_t;
using A2 = Arch::AtlasA2;
using R = Catlass::layout::RowMajor;
using Mat = Gemm::GemmType<B, R>;
using Out = Gemm::GemmType<float, R>;
constexpr int Rows = 64, D = 128, Heads = 12;
using DotTile = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<true>, GemmShape<D, D, D>,
                                       GemmShape<D, D, D>, Mat, Mat, Out>;
template <class T> CATLASS_DEVICE GlobalTensor<T> tensor(GM_ADDR p) {
    GlobalTensor<T> v;
    v.SetGlobalBuffer((__gm__ T *)p);
    return v;
}
template <HardEvent E> CATLASS_DEVICE void fence() {
    SetFlag<E>(0);
    WaitFlag<E>(0);
}
#include "multiply.hpp"
} // namespace
extern "C" CATLASS_GLOBAL void scan_output(uint64_t sync, GM_ADDR q, GM_ADDR k, GM_ADDR w,
                                           GM_ADDR u, GM_ADDR g, GM_ADDR in, GM_ADDR h,
                                           GM_ADDR updated, GM_ADDR end, GM_ADDR cache,
                                           GM_ADDR bias, GM_ADDR output, int n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    SetSyncBaseAddr(sync);
    int head = GetBlockIdx();
#ifdef __DAV_VEC__
    head /= GetSubBlockNum();
#endif
    Arch::CrossCoreFlag initial{1}, diff{2}, scaled{3}, advance{4}, score{5}, qh{6}, result{7};
    auto H = tensor<B>(h), Y = tensor<B>(updated);
    cache += head * 262144;
    auto WH = tensor<float>(cache);
    auto dV = tensor<B>(cache + 32768);
    auto add = tensor<float>(cache + 49152);
    auto QK = tensor<float>(cache + 114688);
    auto P = tensor<B>(cache + 131072);
    auto QH = tensor<float>(cache + 139264);
    auto PV = tensor<float>(cache + 172032);
#ifdef __DAV_CUBE__
    Arch::Resource<A2> res;
    Joint mm(res);
    auto W = tensor<B>(w), K = tensor<B>(k), Q = tensor<B>(q);
    int w0 = head * n * D, k0 = head / 3 * n * D;
    mm.score(Q[k0], K[k0], QK);
    Arch::CrossCoreSetFlag<2, PIPE_FIX>(score);
    mm.base(W[w0], K[k0]);
    for (int pos = 0; pos < n; pos += Rows) {
        int state = (pos / Rows * Heads + head) * D * D;
        Arch::CrossCoreWaitFlag(initial);
        mm.before(H[state], WH);
        Arch::CrossCoreSetFlag<2, PIPE_FIX>(diff);
        mm.history(QH);
        Arch::CrossCoreSetFlag<2, PIPE_FIX>(qh);
        Arch::CrossCoreWaitFlag(scaled);
        mm.advance(dV, add);
        Arch::CrossCoreSetFlag<2, PIPE_FIX>(advance);
        if (pos + Rows < n) {
            fence<HardEvent::M_MTE1>();
            mm.score(Q[k0 + (pos + Rows) * D], K[k0 + (pos + Rows) * D], QK);
            Arch::CrossCoreSetFlag<2, PIPE_FIX>(score);
        }
        fence<HardEvent::M_MTE1>();
        mm.attend(P, Y[w0 + pos * D], PV);
        Arch::CrossCoreSetFlag<2, PIPE_FIX>(result);
        if (pos + Rows < n)
            mm.base(W[w0 + (pos + Rows) * D], K[k0 + (pos + Rows) * D]);
    }
#elif defined(__DAV_VEC__)
    const int part = GetSubBlockIdx(), base = part * 8192, yoff = part * 4096, slice = part * 2048;
    using F = LocalTensor<float>;
    using V = LocalTensor<B>;
    F s(TPosition::VECCALC, 0, 8192);
    V h16(TPosition::VECCALC, 32768, 8192);
    F product(TPosition::VECCALC, 49152, 8192);
    V before(TPosition::VECCALC, 81920, 4096);
    F values(TPosition::VECCALC, 90112, 4096);
    V y(TPosition::VECCALC, 106496, 4096);
    V padded(TPosition::VECCALC, 114688, 4096);
    F gates(TPosition::VECCALC, 122880, 64), beta(TPosition::VECCALC, 123136, 64);
    F broad(TPosition::VECCALC, 123392, 256), past(TPosition::VECCALC, 124416, 4096);
    F dots(TPosition::VECCALC, 140800, 2048), exps(TPosition::VECCALC, 148992, 2048);
    F triangle(TPosition::VECCALC, 157184, 2048);
    V prob(TPosition::VECCALC, 165376, 2048), out(TPosition::VECCALC, 169472, 4096);
    auto U = tensor<B>(u), O = tensor<B>(output);
    auto G = tensor<float>(g), S = tensor<float>(in), Final = tensor<float>(end);
    DataCopy(s, S[head * D * D + base], 8192);
    DataCopy(triangle, tensor<float>(bias)[part * 32 * 128], DataCopyParams{32, 8, 8, 0});
    fence<HardEvent::MTE2_V>();
    Cast(h16, s, RoundMode::CAST_RINT, 8192);
    fence<HardEvent::V_MTE3>();
    DataCopy(H[head * D * D + base], h16, 8192);
    Arch::CrossCoreSetFlag<2, PIPE_MTE3>(initial);
    for (int pos = 0; pos < n; pos += Rows) {
        int state = (pos / Rows * Heads + head) * D * D, slot = (head * n + pos) * D + yoff;
        DataCopy(gates, G[head * n + pos], 64);
        DataCopy(before, U[slot], 4096);
        fence<HardEvent::MTE2_S>();
        float tail = gates.GetValue(63);
        fence<HardEvent::MTE2_V>();
        Duplicate(beta, tail, 64);
        Cast(values, before, RoundMode::CAST_NONE, 4096);
        Brcb(broad, gates[part * 32], 4, {1, 8});
        PipeBarrier<PIPE_V>();
        Sub(beta, beta, gates, 64);
        Sub(exps, broad, gates, 64, 32, {1, 0, 1, 8, 1, 0});
        PipeBarrier<PIPE_V>();
        Exp(gates, gates, 64);
        Exp(beta, beta, 64);
        Add(exps, exps, triangle, 2048);
        PipeBarrier<PIPE_V>();
        Exp(exps, exps, 2048);
        Brcb(broad, beta[part * 32], 4, {1, 8});
        Arch::CrossCoreWaitFlag(score);
        DataCopy(dots, QK[slice], 2048);
        fence<HardEvent::MTE2_V>();
        Mul(dots, dots, exps, 2048);
        PipeBarrier<PIPE_V>();
        Cast(prob, dots, RoundMode::CAST_RINT, 2048);
        fence<HardEvent::V_MTE3>();
        DataCopy(P[slice], prob, 2048);
        Arch::CrossCoreWaitFlag(diff);
        DataCopy(product, WH[yoff], 4096);
        fence<HardEvent::MTE2_V>();
        Sub(values, values, product, 4096);
        PipeBarrier<PIPE_V>();
        Cast(y, values, RoundMode::CAST_RINT, 4096);
        PipeBarrier<PIPE_V>();
        for (int j = 0; j < D; j += 64)
            Mul(values[j], values[j], broad, 64, 32, {1, 1, 0, 16, 16, 1});
        PipeBarrier<PIPE_V>();
        Cast(padded, values, RoundMode::CAST_RINT, 4096);
        fence<HardEvent::V_MTE3>();
        DataCopy(dV[yoff], padded, 4096);
        DataCopy(Y[slot], y, 4096);
        Arch::CrossCoreSetFlag<2, PIPE_MTE3>(scaled);
        Arch::CrossCoreWaitFlag(qh);
        DataCopy(past, QH[yoff], 4096);
        fence<HardEvent::V_S>();
        Muls(s, s, gates.GetValue(63), 8192);
        Brcb(broad, gates[part * 32], 4, {1, 8});
        fence<HardEvent::MTE2_V>();
        PipeBarrier<PIPE_V>();
        for (int j = 0; j < D; j += 64)
            Mul(past[j], past[j], broad, 64, 32, {1, 1, 0, 16, 16, 1});
        fence<HardEvent::V_MTE2>();
        Arch::CrossCoreWaitFlag(advance);
        DataCopy(product, add[base], 8192);
        fence<HardEvent::MTE2_V>();
        Add(s, s, product, 8192);
        if (pos + Rows < n) {
            PipeBarrier<PIPE_V>();
            Cast(h16, s, RoundMode::CAST_RINT, 8192);
            fence<HardEvent::V_MTE3>();
            DataCopy(H[state + Heads * D * D + base], h16, 8192);
            Arch::CrossCoreSetFlag<2, PIPE_MTE3>(initial);
        }
        Arch::CrossCoreWaitFlag(result);
        DataCopy(values, PV[yoff], 4096);
        fence<HardEvent::MTE2_V>();
        Add(past, past, values, 4096);
        PipeBarrier<PIPE_V>();
        Muls(past, past, .08838834764831845f, 4096);
        PipeBarrier<PIPE_V>();
        fence<HardEvent::MTE3_V>();
        Cast(out, past, RoundMode::CAST_RINT, 4096);
        fence<HardEvent::V_MTE3>();
        DataCopy(O[slot], out, 4096);
    }
    fence<HardEvent::V_MTE3>();
    DataCopy(Final[head * D * D + base], s, 8192);
#endif
    PipeBarrier<PIPE_ALL>();
}
extern "C" void run_scan(uint64_t sync, uint8_t *q, uint8_t *k, uint8_t *w, uint8_t *u, uint8_t *g,
                         uint8_t *in, uint8_t *h, uint8_t *y, uint8_t *end, uint8_t *cache,
                         uint8_t *bias, uint8_t *out, int n, aclrtStream stream) {
    scan_output<<<12, 0, stream>>>(sync, q, k, w, u, g, in, h, y, end, cache, bias, out, n);
}
