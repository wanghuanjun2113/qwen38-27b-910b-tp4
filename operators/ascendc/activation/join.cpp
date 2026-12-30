// Per verified row: normalize each recurrent head, apply the gate, quantize across heads.
#include <acl/acl.h>
#include "kernel_operator.h"
namespace {
using namespace AscendC;
using B = bfloat16_t;
using F = LocalTensor<float>;
using T = LocalTensor<B>;
constexpr int W = 1536, N = 12, D = 128;
template <class E> __aicore__ inline GlobalTensor<E> tensor(GM_ADDR p) {
    GlobalTensor<E> t;
    t.SetGlobalBuffer((__gm__ E *)p);
    return t;
}
template <HardEvent E> __aicore__ inline void fence() {
    SetFlag<E>(0);
    WaitFlag<E>(0);
}
struct Tile {
    T z{TPosition::VECCALC, 0, 2 * W};
    LocalTensor<int32_t> raw{TPosition::VECCALC, 6144, 2 * W};
    T x{TPosition::VECCALC, 18432, 2 * W};
    T weights{TPosition::VECCALC, 24576, W};
    T gains{TPosition::VECCALC, 27648, D};
    T reduced{TPosition::VECCALC, 27904, W};
    F input{TPosition::VECCALC, 30976, W}, gate{TPosition::VECCALC, 37120, W};
    F aux{TPosition::VECCALC, 43264, W}, work{TPosition::VECCALC, 49408, W};
    F gamma{TPosition::VECCALC, 55552, D}, scales{TPosition::VECCALC, 56064, W};
    F inv{TPosition::VECCALC, 62208, 128}, broad{TPosition::VECCALC, 62720, 128};
    F rscale{TPosition::VECCALC, 63232, 16}, step{TPosition::VECCALC, 63296, 16};
    LocalTensor<int8_t> q{TPosition::VECCALC, 63360, 2 * W};
    F ones{TPosition::VECCALC, 66432, W};
    GlobalTensor<B> prior, act;
    GlobalTensor<int32_t> proj;
    GlobalTensor<int8_t> ids;
    GlobalTensor<float> dst, src;
    __aicore__ inline void setup(GM_ADDR y, GM_ADDR p, GM_ADDR gain, GM_ADDR sw, GM_ADDR sa,
                                 GM_ADDR out, GM_ADDR a, int kind) {
        prior = tensor<B>(y);
        ids = tensor<int8_t>(out);
        dst = tensor<float>(a);
        if (kind == 2) {
            proj = tensor<int32_t>(p);
            src = tensor<float>(sa);
            DataCopy(weights, tensor<B>(sw)[2560], W);
            DataCopy(gains, tensor<B>(gain), D);
            fence<HardEvent::MTE2_V>();
            Cast(gamma, gains, RoundMode::CAST_NONE, D);
            Cast(scales, weights, RoundMode::CAST_NONE, W);
        } else
            act = tensor<B>(p);
        Duplicate(ones, 1.0f, W);
        SetDeqScale((half)1.f);
        for (int i = 0; i < 2; i++)
            SetFlag<HardEvent::MTE3_MTE2>(i);
    }
    __aicore__ inline void read(int token, int slot, int kind) {
        WaitFlag<HardEvent::MTE3_MTE2>(slot);
        DataCopy(x[slot * W], prior[token * W], W);
        if (kind == 2) {
            DataCopy(raw[slot * W], proj[token * 4128 + 2560], W);
            DataCopyPad(rscale[slot * 8], src[token], DataCopyExtParams{1, 4, 0, 0, 0},
                        DataCopyPadExtParams<float>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(slot);
        } else
            DataCopy(z[slot * W], act[token * W], W);
        SetFlag<HardEvent::MTE2_V>(slot);
    }
    __aicore__ inline void bf(F a) {
        Cast(reduced, a, RoundMode::CAST_RINT, W);
        PipeBarrier<PIPE_V>();
        Cast(a, reduced, RoundMode::CAST_NONE, W);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void activate(int slot, int kind) {
        WaitFlag<HardEvent::MTE2_V>(slot);
        Cast(input, x[slot * W], RoundMode::CAST_NONE, W);
        if (kind == 2) {
            Cast(gate, raw[slot * W], RoundMode::CAST_RINT, W);
            WaitFlag<HardEvent::MTE2_S>(slot);
            Muls(aux, scales, rscale.GetValue(slot * 8), W);
            PipeBarrier<PIPE_V>();
            Mul(gate, gate, aux, W);
            PipeBarrier<PIPE_V>();
            bf(gate);
            Mul(aux, input, input, W);
            PipeBarrier<PIPE_V>();
            Add(work, aux, aux[64], 64, N, {1, 1, 1, 8, 16, 16});
            PipeBarrier<PIPE_V>();
            WholeReduceSum(inv, work, 64, N, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Muls(inv, inv, 1.f / D, N);
            PipeBarrier<PIPE_V>();
            Adds(inv, inv, 1.e-6f, N);
            PipeBarrier<PIPE_V>();
            Sqrt(inv, inv, N);
            PipeBarrier<PIPE_V>();
            Div(inv, ones, inv, N);
            PipeBarrier<PIPE_V>();
            Brcb(broad, inv, 2, {1, 8});
            PipeBarrier<PIPE_V>();
            for (int i = 0; i < D; i += 64)
                Mul(input[i], input[i], broad, 64, N, {1, 1, 0, 16, 16, 1});
            PipeBarrier<PIPE_V>();
            for (int i = 0; i < D; i += 64)
                Mul(input[i], input[i], gamma[i], 64, N, {1, 1, 1, 16, 16, 0});
        } else
            Cast(gate, z[slot * W], RoundMode::CAST_NONE, W);
        PipeBarrier<PIPE_V>();
        Muls(aux, gate, -1.f, W);
        PipeBarrier<PIPE_V>();
        Exp(aux, aux, W);
        PipeBarrier<PIPE_V>();
        Adds(aux, aux, 1.f, W);
        PipeBarrier<PIPE_V>();
        if (kind == 2) {
            Div(work, gate, aux, W);
            PipeBarrier<PIPE_V>();
        } else {
            Div(work, ones, aux, W);
            PipeBarrier<PIPE_V>();
            bf(work);
        }
        Mul(input, input, work, W);
        PipeBarrier<PIPE_V>();
        bf(input);
    }
    __aicore__ inline void quantize(int slot, int token) {
        Abs(aux, input, W);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(inv, aux, 64, 24, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(inv[32], inv, 24, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        Duplicate(work, 127.f, 8);
        PipeBarrier<PIPE_V>();
        Muls(step[slot * 8], inv[32], 1.f / 127.f, 1);
        Maxs(inv[32], inv[32], 1.e-30f, 1);
        PipeBarrier<PIPE_V>();
        Div(inv, work, inv[32], 1);
        fence<HardEvent::V_S>();
        Muls(input, input, inv.GetValue(0), W);
        PipeBarrier<PIPE_V>();
        auto cast = aux.ReinterpretCast<int32_t>();
        auto halves = reduced.ReinterpretCast<half>();
        Cast(cast, input, RoundMode::CAST_RINT, W);
        PipeBarrier<PIPE_V>();
        Cast(halves, cast, RoundMode::CAST_NONE, W);
        PipeBarrier<PIPE_V>();
        Cast(q[slot * W], halves, RoundMode::CAST_TRUNC, W);
        fence<HardEvent::V_MTE3>();
        DataCopy(ids[token * W], q[slot * W], W);
        DataCopyPad(dst[token], step[slot * 8], DataCopyExtParams{1, 4, 0, 0, 0});
        SetFlag<HardEvent::MTE3_MTE2>(slot);
    }
};
} // namespace
extern "C" __global__ __aicore__ void with_silu(GM_ADDR x, GM_ADDR p, GM_ADDR g, GM_ADDR sw,
                                                GM_ADDR sa, GM_ADDR q, GM_ADDR s, int n, int kind) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_VEC__
    Tile job;
    job.setup(x, p, g, sw, sa, q, s, kind);
    int row = GetBlockIdx(), stride = GetBlockNum(), slot = 0;
    job.read(row, 0, kind);
    for (; row < n; row += stride) {
        if (row + stride < n)
            job.read(row + stride, slot ^ 1, kind);
        job.activate(slot, kind);
        job.quantize(slot, row);
        slot ^= 1;
    }
    for (int i = 0; i < 2; i++)
        WaitFlag<HardEvent::MTE3_MTE2>(i);
#endif
    PipeBarrier<PIPE_ALL>();
}
using Mem = uint8_t *;
extern "C" void joined(Mem x, Mem p, Mem w, Mem sw, Mem sa, Mem q, Mem s, int n, int kind,
                       aclrtStream stream) {
    int cores = n < 40 ? n : 40;
    with_silu<<<cores, 0, stream>>>(x, p, w, sw, sa, q, s, n, kind);
}
