// One complete W8 gate/up pair per vector core. Interleaved TP-local tiles
// contain 128 consecutive gate features followed by their 128 matching values.
#include <acl/acl.h>
#include "kernel_operator.h"
using namespace AscendC;
namespace {
using B = bfloat16_t;
using F = LocalTensor<float>;
using I = LocalTensor<int32_t>;
constexpr int C = 4352, D = C * 2;
template <class T> __aicore__ inline GlobalTensor<T> tensor(GM_ADDR p) {
    GlobalTensor<T> v;
    v.SetGlobalBuffer((__gm__ T *)p);
    return v;
}
template <HardEvent E> __aicore__ inline void fence() {
    SetFlag<E>(0);
    WaitFlag<E>(0);
}
} // namespace
extern "C" __global__ __aicore__ void decode_gate(GM_ADDR x, GM_ADDR w, GM_ADDR s, GM_ADDR y,
                                                  GM_ADDR out, int m) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    auto acc = tensor<int32_t>(x);
    auto weight = tensor<B>(w);
    auto scales = tensor<float>(s);
    auto result = tensor<int8_t>(y);
    auto next = tensor<float>(out);
    I raw(TPosition::VECCALC, 0, D);
    LocalTensor<B> sw(TPosition::VECCALC, 34816, D);
    F gain(TPosition::VECCALC, 52224, D);
    F data(TPosition::VECCALC, 87040, D);
    LocalTensor<B> bf(TPosition::VECCALC, 121856, D);
    F tmp(TPosition::VECCALC, 139264, C), peak(TPosition::VECCALC, 156672, 128);
    F a(TPosition::VECCALC, 157184, 8), b(TPosition::VECCALC, 157216, 8);
    I ahead(TPosition::VECCALC, 157248, D);
    int start = GetBlockIdx(), inc = GetBlockNum();
    DataCopy(sw, weight, D);
    DataCopy(raw, acc[start * D], D);
    DataCopyPad(a, scales[start], DataCopyExtParams{1, 4, 0, 0, 0},
                DataCopyPadExtParams<float>{false, 0, 0, 0});
    int slot = 0;
    for (int row = start; row < m; row += inc) {
        auto old = slot ? ahead : raw, spare = slot ? raw : ahead;
        auto sx = slot ? b : a, later = slot ? a : b;
        fence<HardEvent::MTE2_V>();
        fence<HardEvent::MTE2_S>();
        if (row + inc < m) {
            DataCopy(spare, acc[(row + inc) * D], D);
            DataCopyPad(later, scales[row + inc], DataCopyExtParams{1, 4, 0, 0, 0},
                        DataCopyPadExtParams<float>{false, 0, 0, 0});
        }
        Cast(gain, sw, RoundMode::CAST_NONE, D);
        Cast(data, old, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_V>();
        Muls(gain, gain, sx.GetValue(0), D);
        PipeBarrier<PIPE_V>();
        Mul(data, data, gain, D);
        PipeBarrier<PIPE_V>();
        Cast(bf, data, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_V>();
        for (int j = 0; j < 128; j += 64) {
            Cast(data[j], bf[j], RoundMode::CAST_NONE, 64, 34, {1, 1, 16, 16});
            Cast(data[C + j], bf[128 + j], RoundMode::CAST_NONE, 64, 34, {1, 1, 16, 16});
        }
        PipeBarrier<PIPE_V>();
        Muls(tmp, data, -1.f, C);
        PipeBarrier<PIPE_V>();
        Exp(tmp, tmp, C);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, 1.f, C);
        PipeBarrier<PIPE_V>();
        Div(tmp, data, tmp, C);
        PipeBarrier<PIPE_V>();
        Mul(tmp, tmp, data[C], C);
        PipeBarrier<PIPE_V>();
        Cast(bf, tmp, RoundMode::CAST_RINT, C);
        PipeBarrier<PIPE_V>();
        Cast(tmp, bf, RoundMode::CAST_NONE, C);
        PipeBarrier<PIPE_V>();
        Abs(data, tmp, C);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(peak, data, 64, 68, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        Max(peak, peak, peak[64], 4);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(peak[96], peak, 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        fence<HardEvent::V_S>();
        float scale = peak.GetValue(96) / 127.f;
        sx.SetValue(0, scale);
        Duplicate(gain, scale == 0 ? 1.0f : scale, C);
        PipeBarrier<PIPE_V>();
        Div(tmp, tmp, gain, C);
        PipeBarrier<PIPE_V>();
        auto q = gain.ReinterpretCast<int32_t>();
        Cast(q, tmp, RoundMode::CAST_RINT, C);
        PipeBarrier<PIPE_V>();
        Cast(data, q, RoundMode::CAST_RINT, C);
        PipeBarrier<PIPE_V>();
        auto low = bf.ReinterpretCast<half>();
        Cast(low, data, RoundMode::CAST_RINT, C);
        PipeBarrier<PIPE_V>();
        auto packed = old.ReinterpretCast<int8_t>();
        Cast(packed, low, RoundMode::CAST_NONE, C);
        fence<HardEvent::V_MTE3>();
        fence<HardEvent::S_MTE3>();
        DataCopy(result[row * C], packed, C);
        DataCopyPad(next[row], sx, DataCopyExtParams{1, 4, 0, 0, 0});
        fence<HardEvent::MTE3_MTE2>();
        slot = 1 - slot;
    }
    PipeBarrier<PIPE_ALL>();
}
extern "C" void run_gate(uint8_t *x, uint8_t *w, uint8_t *s, uint8_t *y, uint8_t *out, int m,
                         aclrtStream stream) {
    int blocks = m < 40 ? m : 40;
    decode_gate<<<blocks, 0, stream>>>(x, w, s, y, out, m);
}
