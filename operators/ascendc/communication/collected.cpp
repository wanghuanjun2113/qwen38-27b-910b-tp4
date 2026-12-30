// TP4 local reduction, followed by residual addition, normalization and INT8 conversion.
// Four rank contributions arrive in contiguous row order.
#include <acl/acl.h>
#include "kernel_operator.h"
namespace {
using namespace AscendC;
using B = bfloat16_t;
using T = LocalTensor<B>;
using V = LocalTensor<float>;
constexpr int H = 5120;
template <class E> __aicore__ inline GlobalTensor<E> view(GM_ADDR p) {
    GlobalTensor<E> x;
    x.SetGlobalBuffer((__gm__ E *)p);
    return x;
}
template <HardEvent E> __aicore__ inline void fence() {
    SetFlag<E>(3);
    WaitFlag<E>(3);
}
__aicore__ inline void roundbf(V x, T temp) {
    Cast(temp, x, RoundMode::CAST_RINT, H);
    PipeBarrier<PIPE_V>();
    Cast(x, temp, RoundMode::CAST_NONE, H);
    PipeBarrier<PIPE_V>();
}
struct Phase {
    T raw{TPosition::VECCALC, 0, H * 10};
    V gamma{TPosition::VECCALC, 102400, H};
    V x{TPosition::VECCALC, 122880, H};
    V y{TPosition::VECCALC, 143360, H};
    V z{TPosition::VECCALC, 163840, H};
    V aux{TPosition::VECCALC, 184320, 512};
    V steps{TPosition::VECCALC, 186368, 16};
    GlobalTensor<B> src[5], next;
    GlobalTensor<int8_t> code;
    GlobalTensor<float> scale;
    __aicore__ inline void begin(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d, GM_ADDR r, GM_ADDR g,
                                 GM_ADDR out, GM_ADDR q, GM_ADDR s) {
        src[0] = view<B>(a);
        src[1] = view<B>(b);
        src[2] = view<B>(c);
        src[3] = view<B>(d);
        src[4] = view<B>(r);
        next = view<B>(out);
        code = view<int8_t>(q);
        scale = view<float>(s);
        // These rows are streamed once. Keep simultaneous projection operands hot.
        for (int j = 0; j < 5; ++j)
            src[j].SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        next.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        code.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopy(raw, view<B>(g), H);
        fence<HardEvent::MTE2_V>();
        Cast(gamma, raw, RoundMode::CAST_NONE, H);
        fence<HardEvent::V_MTE2>();
        for (int i = 0; i < 2; i++)
            SetFlag<HardEvent::MTE3_MTE2>(i);
    }
    __aicore__ inline void read(int i, int pos) {
        WaitFlag<HardEvent::MTE3_MTE2>(i);
        for (int k = 0; k < 5; k++)
            DataCopy(raw[(5 * i + k) * H], src[k][pos], H);
        SetFlag<HardEvent::MTE2_V>(i);
    }
    __aicore__ inline void group(int i, int variant) {
        WaitFlag<HardEvent::MTE2_V>(i);
        auto bank = raw[5 * i * H];
        Cast(x, bank, RoundMode::CAST_NONE, H);
        Cast(y, bank[2 * H], RoundMode::CAST_NONE, H);
        PipeBarrier<PIPE_V>();
        Add(x, x, y, H);
        PipeBarrier<PIPE_V>();
        Cast(z, bank[3 * H], RoundMode::CAST_NONE, H);
        Cast(y, bank[H], RoundMode::CAST_NONE, H);
        PipeBarrier<PIPE_V>();
        Cast(bank, x, RoundMode::CAST_RINT, H);
        Add(y, y, z, H);
        PipeBarrier<PIPE_V>();
        Cast(bank[H], y, RoundMode::CAST_RINT, H);
        Cast(x, bank, RoundMode::CAST_NONE, H);
        Cast(z, bank[4 * H], RoundMode::CAST_NONE, H);
        PipeBarrier<PIPE_V>();
        Cast(y, bank[H], RoundMode::CAST_NONE, H);
        PipeBarrier<PIPE_V>();
        Add(x, x, y, H);
        PipeBarrier<PIPE_V>();
        roundbf(x, bank);
        Add(x, x, z, H);
        PipeBarrier<PIPE_V>();
        Cast(bank, x, RoundMode::CAST_RINT, H);
        PipeBarrier<PIPE_V>();
        if (variant & 2) {
            Cast(x, bank, RoundMode::CAST_NONE, H);
            PipeBarrier<PIPE_V>();
        }
    }
    __aicore__ inline void normalize(int i, int variant) {
        Mul(y, x, x, H);
        PipeBarrier<PIPE_V>();
        if (variant & 1) {
            Muls(y, y, 1.f / H, H);
            PipeBarrier<PIPE_V>();
            Duplicate(aux, 0.f, 64);
            PipeBarrier<PIPE_V>();
            Add(aux, y, aux, 64, 80, {1, 1, 1, 0, 8, 0});
            PipeBarrier<PIPE_V>();
            WholeReduceSum(y, aux, 64, 1, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Adds(y, y, 1.e-6f, 1);
            Duplicate(aux, 1.f, 8);
            PipeBarrier<PIPE_V>();
            Sqrt(y, y, 1);
            PipeBarrier<PIPE_V>();
            Div(y, aux, y, 1);
            fence<HardEvent::V_S>();
            float inv = y.GetValue(0);
            Muls(x, x, inv, H);
            PipeBarrier<PIPE_V>();
            roundbf(x, raw[(5 * i + 2) * H]);
        } else {
            Add(y, y, y[4096], 1024);
            PipeBarrier<PIPE_V>();
            for (int j = 2048; j >= 64; j >>= 1) {
                Add(y, y, y[j], j);
                PipeBarrier<PIPE_V>();
            }
            WholeReduceSum(y, y, 64, 1, 1, 1, 8);
            fence<HardEvent::V_S>();
            float inv = 1.f / sqrt(y.GetValue(0) * (1.f / H) + 1.e-6f);
            Muls(x, x, inv, H);
            PipeBarrier<PIPE_V>();
        }
        Mul(x, x, gamma, H);
        PipeBarrier<PIPE_V>();
        if (variant & 1)
            roundbf(x, raw[(5 * i + 2) * H]);
    }
    __aicore__ inline void emit(int i, int pos, int variant) {
        auto bank = raw[5 * i * H];
        Abs(y, x, H);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(aux, y, 64, 80, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        Max(aux, aux, aux[64], 16);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(aux[128], aux, 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        fence<HardEvent::V_S>();
        float top = aux.GetValue(128);
        float mult = 0.f, rest = 0.f;
        if (variant & 1) {
            Duplicate(aux, 127.f, 8);
            PipeBarrier<PIPE_V>();
            Div(aux, aux, aux[128], 1);
            fence<HardEvent::V_S>();
            if (top > 0.f)
                mult = aux.GetValue(0);
            rest = top * (1.f / 127.f);
        } else if (top > 0.f) {
            mult = 127.f / top;
            rest = 1.f / mult;
        }
        steps.SetValue(i * 8, rest);
        Muls(x, x, mult, H);
        PipeBarrier<PIPE_V>();
        auto ints = y.ReinterpretCast<int32_t>();
        auto reduced = bank[H].ReinterpretCast<half>();
        auto bytes = bank[2 * H].ReinterpretCast<int8_t>();
        Cast(ints, x, RoundMode::CAST_RINT, H);
        PipeBarrier<PIPE_V>();
        SetDeqScale((half)1.0f);
        PipeBarrier<PIPE_V>();
        Cast(reduced, ints, RoundMode::CAST_NONE, H);
        PipeBarrier<PIPE_V>();
        Cast(bytes, reduced, RoundMode::CAST_TRUNC, H);
        fence<HardEvent::S_MTE3>();
        fence<HardEvent::V_MTE3>();
        DataCopy(next[pos], bank, H);
        DataCopy(code[pos], bytes, H);
        DataCopyPad(scale[pos / H], steps[i * 8], DataCopyExtParams{1, 4, 0, 0, 0});
        SetFlag<HardEvent::MTE3_MTE2>(i);
    }
};
} // namespace
extern "C" __global__ __aicore__ void sum_and_quant(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d,
                                                    GM_ADDR r, GM_ADDR gamma, GM_ADDR out,
                                                    GM_ADDR q, GM_ADDR s, int n, int variant) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_VEC__
    int row = GetBlockIdx(), stride = GetBlockNum(), i = 0;
    Phase op;
    op.begin(a, b, c, d, r, gamma, out, q, s);
    op.read(0, row * H);
    for (; row < n; row += stride) {
        if (row + stride < n)
            op.read(i ^ 1, (row + stride) * H);
        op.group(i, variant);
        op.normalize(i, variant);
        op.emit(i, row * H, variant);
        i ^= 1;
    }
    for (int j = 0; j < 2; j++)
        WaitFlag<HardEvent::MTE3_MTE2>(j);
#endif
    PipeBarrier<PIPE_ALL>();
}
using Mem = uint8_t *;
extern "C" void reduce_local(Mem a, Mem b, Mem c, Mem d, Mem r, Mem gamma, Mem out, Mem q, Mem s,
                             int n, int variant, aclrtStream stream) {
    int blocks = n < 28 ? n : 28;
    sum_and_quant<<<blocks, 0, stream>>>(a, b, c, d, r, gamma, out, q, s, n, variant);
}
