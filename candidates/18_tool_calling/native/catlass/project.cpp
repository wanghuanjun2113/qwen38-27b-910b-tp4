// Evaluate every accepted-position hypothesis using exactly the multiplication
// order of a one-token step. AIV touches a private tile in UB, never writes
// the persistent state. Only the per-token rank-one factors are saved for
// replay.
#include "kernel_operator.h"
#include <acl/acl.h>
using namespace AscendC;
namespace {
using V = LocalTensor<float>;
using B = bfloat16_t;
constexpr int D = 128, H = 12, Steps = 32, Record = 16 + 16 * D;
constexpr int Cells = D * D, Slots = 32, Channels = 2560;
template <typename T> __aicore__ inline GlobalTensor<T> view(GM_ADDR data) {
    GlobalTensor<T> v;
    v.SetGlobalBuffer((__gm__ T *)data);
    return v;
}
template <HardEvent Kind> __aicore__ inline void fence() {
    SetFlag<Kind>(0);
    WaitFlag<Kind>(0);
}
__aicore__ inline void update(V state, V broad, V u, V k) {
    Brcb(broad, u, D / 8, {1, 8});
    PipeBarrier<PIPE_V>();
    for (int j = 0; j < D; j += 64)
        MulAddDst(state[j], k[j], broad, 64, D, {1, 1, 0, 16, 0, 1});
    PipeBarrier<PIPE_V>();
}
template <int R> __aicore__ inline void matvec(V y, V matrix, V col, V tmp) {
    for (int j = 0; j < 128; j += 64)
        Mul(tmp[j], matrix[j], col[j], 64, R, {1, 1, 1, 16, 16, 0});
    PipeBarrier<PIPE_V>();
    Add(tmp, tmp, tmp[64], 64, R, {1, 1, 1, 16, 16, 16});
    PipeBarrier<PIPE_V>();
    WholeReduceSum(y, tmp, 64, R, 1, 1, 16);
    PipeBarrier<PIPE_V>();
}
} // namespace
template <int R>
__global__ __aicore__ void verify_tile(GM_ADDR x, GM_ADDR g, GM_ADDR state, GM_ADDR meta,
                                       GM_ADDR log, GM_ADDR y, int batch) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_VEC__
    auto X = view<float>(x), G = view<float>(g), S = view<float>(state), Log = view<float>(log);
    auto Info = view<uint32_t>(meta);
    auto Out = view<B>(y);
    V tile(TPosition::VECCALC, 0, R * D);
    V tmp(TPosition::VECCALC, 65536, R * D);
    V k(TPosition::VECCALC, 131072, Steps * D);
    V q(TPosition::VECCALC, 147456, Steps * D);
    V corr(TPosition::VECCALC, 163840, Steps * R);
    V factors(TPosition::VECCALC, 180224, Steps * 32);
    V broad(TPosition::VECCALC, 184320, R * 8);
    V dot(TPosition::VECCALC, 188416, R);
    auto out = q.ReinterpretCast<B>();
    const int tiles = D / R, jobs = batch * H * tiles;
    for (int job = GetBlockIdx(); job < jobs; job += GetBlockNum()) {
        int row = job / (H * tiles), h = job / tiles % H, off = job % tiles * R;
        uint32_t info = Info.GetValue(row);
        int slot = info & 31, w = ((info >> 5) & 31) + 1, at = (info >> 10) & 1023;
        int start = (at * 20 + h / 3 * w * 2) * D;
        DataCopy(factors, G[at * 32], w * 32);
        DataCopy(k, X[start], w * D);
        DataCopy(q, X[start + w * D], w * D);
        DataCopy(corr, X[(at * 20 + (h + 8) * w) * D + off],
                 DataCopyParams{(uint16_t)w, R / 8, (D - R) / 8, 0});
        DataCopy(tile, S[((slot * H + h) * D + off) * D], R * D);
        fence<HardEvent::MTE2_S>();
        fence<HardEvent::MTE2_V>();
        for (int step = 0; step < w; step++) {
            float decay = factors.GetValue(16 * step + h),
                  beta = factors.GetValue(16 * (step + w) + h);
            auto u = corr[step * R], key = k[step * D];
            Muls(tile, tile, decay, R * D);
            PipeBarrier<PIPE_V>();
            matvec<R>(dot, tile, key, tmp);
            Sub(u, u, dot, R);
            PipeBarrier<PIPE_V>();
            Muls(u, u, beta, R);
            PipeBarrier<PIPE_V>();
            Brcb(broad, u, R / 8, {1, 8});
            PipeBarrier<PIPE_V>();
            for (int c = 0; c < D; c += 64)
                MulAddDst(tile[c], key[c], broad, 64, R, {1, 1, 0, 16, 0, 1});
            PipeBarrier<PIPE_V>();
            matvec<R>(dot, tile, q[step * D], tmp);
            // Row step is no longer needed. Each output uses at most half a Q row.
            Cast(out[step * R], dot, RoundMode::CAST_RINT, R);
            PipeBarrier<PIPE_V>();
        }
        fence<HardEvent::V_MTE3>();
        fence<HardEvent::MTE2_MTE3>();
        DataCopy(Out[(at * H + h) * D + off], out,
                 DataCopyParams{(uint16_t)w, R / 16, 0, (H * D - R) / 16});
        int base = at * Record;
        if (!off) {
            if (!h)
                DataCopy(Log[base], factors, w * 16);
            if (!(h % 3))
                DataCopy(Log[base + w * 16 + h / 3 * w * D], k, w * D);
        }
        DataCopy(Log[base + w * 16 + (4 + h) * w * D + off], corr,
                 DataCopyParams{(uint16_t)w, R / 8, 0, (D - R) / 8});
        PipeBarrier<PIPE_ALL>();
    }
#endif
    PipeBarrier<PIPE_ALL>();
}
using Mem = uint8_t *;
extern "C" void verify_rows(Mem x, Mem g, Mem s, Mem table, Mem changes, Mem out, int b,
                            aclrtStream stream) {
    constexpr int rows = 64;
    int blocks = H * b * (D / rows);
    if (blocks > 40)
        blocks = 40;
    verify_tile<rows><<<blocks, 0, stream>>>(x, g, s, table, changes, out, b);
}

extern "C" __global__ __aicore__ void replay_accepted(GM_ADDR s, GM_ADDR log, GM_ADDR rows,
                                                      GM_ADDR chosen, GM_ADDR history,
                                                      GM_ADDR staged, int batch, int total,
                                                      int layers) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_VEC__
    auto State = view<float>(s), Log = view<float>(log);
    auto Meta = view<uint32_t>(rows);
    auto Selected = view<int32_t>(chosen);
    auto Conv = view<bfloat16_t>(history), Input = view<bfloat16_t>(staged);
    V state(TPosition::VECCALC, 0, Cells);
    V broad(TPosition::VECCALC, 65536, D * 8);
    V k(TPosition::VECCALC, 69632, D * Steps);
    V u(TPosition::VECCALC, 86016, D * Steps);
    V gate(TPosition::VECCALC, 102400, 16 * Steps);
    LocalTensor<bfloat16_t> conv(TPosition::VECCALC, 104448, 3 * Channels);
    for (int job = GetBlockIdx(); job < layers * batch * H; job += GetBlockNum()) {
        int row = job / H % batch, layer = job / (batch * H), h = job % H;
        uint32_t info = Meta.GetValue(row);
        int slot = info & 31, w = ((info >> 5) & 31) + 1, at = (info >> 10) & 1023;
        int keep = Selected.GetValue(row) - at + 1;
        int cell = ((layer * Slots + slot) * H + h) * Cells;
        int base = (layer * total + at) * Record;
        DataCopy(state, State[cell], Cells);
        DataCopy(gate, Log[base], keep * 16);
        DataCopy(k, Log[base + w * 16 + h / 3 * w * D], keep * D);
        DataCopy(u, Log[base + w * 16 + (4 + h) * w * D], keep * D);
        if (!h) {
            int start = layer * (total + 2 * batch) + at + 2 * row + keep - 1;
            DataCopy(conv, Input[start * Channels], 3 * Channels);
            fence<HardEvent::MTE2_MTE3>();
            DataCopy(Conv[(layer * Slots + slot) * 3 * Channels], conv, 3 * Channels);
        }
        fence<HardEvent::MTE2_S>();
        fence<HardEvent::MTE2_V>();
        for (int i = 0; i < keep; i++) {
            Muls(state, state, gate.GetValue(i * 16 + h), Cells);
            PipeBarrier<PIPE_V>();
            update(state, broad, u[i * D], k[i * D]);
        }
        fence<HardEvent::V_MTE3>();
        DataCopy(State[cell], state, Cells);
        fence<HardEvent::MTE3_MTE2>();
    }
    PipeBarrier<PIPE_ALL>();
#endif
}
extern "C" void apply_verified(uint8_t *state, uint8_t *log, uint8_t *rows, uint8_t *chosen,
                               uint8_t *history, uint8_t *staged, int b, int n, int layers,
                               aclrtStream stream) {
    replay_accepted<<<40, 0, stream>>>(state, log, rows, chosen, history, staged, b, n, layers);
}
