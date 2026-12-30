// One query group consumes one physical page at a time on a 910B4 cube and
// its two vector cores. Store partial softmax numerators in FP32. A second
// kernel combines independent intervals of the same request, with no KV drops.
#define K_MAX_SHAPE_DIM 0
#include <acl/acl.h>
#include "ranges.hpp"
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
using F = LocalTensor<float>;
using R = Catlass::layout::RowMajor;
using NZ = Catlass::layout::nZ;
using ZN = Catlass::layout::zN;
using A2 = Arch::AtlasA2;
template <typename T, class Layout> using Mat = Gemm::GemmType<T, Layout>;
constexpr int Heads = 6, M = 96, MaxR = M / 2, N = 128, D = 256, Stages = 3, SS = M * N, OO = M * D;
constexpr int Unit = Stages * (SS * 6 + OO * 4);
constexpr int MaxCores = 20, Launch = 2 * 32 * PageStreams, GroupStep = Launch * M;
static_assert(Launch * (Unit + M * (D + 16) * 4) <= 768 * 1024 * 1024);
constexpr int BlockEntries = 1040;
using Pipe = Gemm::MmadAtlasA2Pingpong<true>;
using QKDot = Gemm::Block::BlockMmad<Pipe, GemmShape<M, N, D>, GemmShape<M, N, 128>, Mat<B, R>,
                                     Mat<B, NZ>, Mat<float, R>>;
using PVDot = Gemm::Block::BlockMmad<Pipe, GemmShape<M, D, N>, GemmShape<M, D, 64>, Mat<B, R>,
                                     Mat<B, ZN>, Mat<float, R>>;
template <class T> CATLASS_DEVICE GlobalTensor<T> tensor(GM_ADDR p) {
    GlobalTensor<T> v;
    v.SetGlobalBuffer((__gm__ T *)p);
    return v;
}
template <HardEvent E> CATLASS_DEVICE void fence() {
    SetFlag<E>(0);
    WaitFlag<E>(0);
}

#include "pipe.hpp"
#ifdef __DAV_VEC__
struct Combine {
    F acc;
    F data{TPosition::VECCALC, 98304, MaxR * D};
    LocalTensor<B> prod{TPosition::VECCALC, 147456, MaxR * N};
    F work{TPosition::VECCALC, 159744, MaxR * 64};
    F maximum, denom, history;
    F broad{TPosition::VECCALC, 174080, MaxR * 8};
    F chunk{TPosition::VECCALC, 175616, MaxR};
    F masks{TPosition::VECCALC, 98304 + MaxR * N * 4, MaxR * N};
    CATLASS_DEVICE explicit Combine(int side)
        : acc(TPosition::VECCALC, 49152 * side, MaxR * D),
          maximum(TPosition::VECCALC, 172032 + side * 960, MaxR),
          denom(TPosition::VECCALC, 172224 + side * 960, MaxR),
          history(TPosition::VECCALC, 172416 + side * 960, Stages * MaxR) {}
    CATLASS_DEVICE void update(GlobalTensor<float> scores, GlobalTensor<float> mask,
                               GlobalTensor<B> p, int slot, int prior, int r, bool first) {
        int sub = GetSubBlockIdx() * r, len = N * r;
        DataCopy(data, scores[sub * N], len);
        if (prior < N) {
            for (int i = 0; i < r; i++) {
                int count = prior + 1 + (sub + i) / Heads;
                if (count < 0)
                    count = 0;
                if (count > N)
                    count = N;
                DataCopy(masks[i * N], mask[count * N], N);
            }
        }
        fence<HardEvent::MTE2_V>();
        Muls(data, data, .0625f, len);
        PipeBarrier<PIPE_V>();
        if (prior < N) {
            Add(data, data, masks, len);
            PipeBarrier<PIPE_V>();
        }
        Max(work, data, data[64], 64, r, {1, 1, 1, 8, 16, 16});
        PipeBarrier<PIPE_V>();
        WholeReduceMax(chunk, work, 64, r, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        auto a = history[slot * MaxR];
        if (!first) {
            Max(chunk, chunk, maximum, r);
            PipeBarrier<PIPE_V>();
            Sub(a, maximum, chunk, r);
            PipeBarrier<PIPE_V>();
            Exp(a, a, r);
            PipeBarrier<PIPE_V>();
            Mul(denom, denom, a, r);
        }
        Adds(maximum, chunk, 0.f, r);
        Brcb(broad, chunk, r / 8, {1, 8});
        PipeBarrier<PIPE_V>();
        for (int j = 0; j < N; j += 64)
            Sub(data[j], data[j], broad, 64, r, {1, 1, 0, 16, 16, 1});
        PipeBarrier<PIPE_V>();
        Exp(data, data, len);
        PipeBarrier<PIPE_V>();
        fence<HardEvent::MTE3_V>();
        Cast(prod, data, RoundMode::CAST_RINT, len);
        fence<HardEvent::V_MTE3>();
        DataCopy(p[sub * N], prod, len);
        Add(work, data, data[64], 64, r, {1, 1, 1, 8, 16, 16});
        PipeBarrier<PIPE_V>();
        WholeReduceSum(chunk, work, 64, r, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        if (first)
            Adds(denom, chunk, 0.f, r);
        else
            Add(denom, denom, chunk, r);
        PipeBarrier<PIPE_V>();
        fence<HardEvent::V_MTE2>();
    }
    CATLASS_DEVICE void finish(GlobalTensor<float> tmp, int slot, int r, bool first) {
        int off = GetSubBlockIdx() * r;
        DataCopy(data, tmp[off * D], r * D);
        if (!first)
            Brcb(broad, history[slot * MaxR], r / 8, {1, 8});
        fence<HardEvent::MTE2_V>();
        PipeBarrier<PIPE_V>();
        if (first)
            Adds(acc, data, 0.f, r * D);
        else {
            for (int j = 0; j < D; j += 64)
                Mul(acc[j], acc[j], broad, 64, r, {1, 1, 0, 32, 32, 1});
            PipeBarrier<PIPE_V>();
            Add(acc, acc, data, r * D);
        }
        PipeBarrier<PIPE_V>();
        fence<HardEvent::V_MTE2>();
    }
    CATLASS_DEVICE void write(GlobalTensor<B> out, int m, int r) {
        int sub = GetSubBlockIdx() * r;
        int count = m - sub < r ? m - sub : r;
        if (count <= 0)
            return;
        fence<HardEvent::V_S>();
        for (int i = 0; i < count; i++)
            Muls(acc[i * D], acc[i * D], 1.f / denom.GetValue(i), D);
        PipeBarrier<PIPE_V>();
        auto packed = data.ReinterpretCast<B>();
        Cast(packed, acc, RoundMode::CAST_RINT, count * D);
        fence<HardEvent::V_MTE3>();
        DataCopy(out[sub * D], packed, count * D);
    }
    CATLASS_DEVICE void save(GlobalTensor<float> dest, int core, int r) {
        int start = core * M + GetSubBlockIdx() * r;
        Brcb(broad, maximum, r / 8, {1, 8});
        Brcb(work, denom, r / 8, {1, 8});
        fence<HardEvent::V_MTE3>();
        DataCopy(dest[start * D], acc, r * D);
        DataCopy(dest[GroupStep * D + start * 8], broad, r * 8);
        DataCopy(dest[GroupStep * (D + 8) + start * 8], work, r * 8);
    }
};
#endif
} // namespace
template <bool Share>
CATLASS_GLOBAL void stripes_compute(uint64_t sync, GM_ADDR query, GM_ADDR key, GM_ADDR value,
                                    GM_ADDR table, GM_ADDR start, GM_ADDR mask, GM_ADDR storage,
                                    GM_ADDR final, int parts, int small, int regular, int big,
                                    int offset) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    SetSyncBaseAddr(sync);
    int id = GetBlockIdx();
#ifdef __DAV_VEC__
    id /= GetSubBlockNum();
#endif
    constexpr int sets = Share ? 2 : 1;
    constexpr int delay = Share ? 2 : 1;
    int group = id / parts, part = id % parts;
    int segments = (big + 15) / 16;
    int row = Share || group < regular ? group : regular + (group - regular) / segments;
    int shift = Share || group < regular ? 0 : (group - regular) % segments * (big / segments);
    int w = row < regular ? small : big / segments;
    int at = row < regular ? row * small : regular * small + (row - regular) * big + shift;
    int pieces = Share && row >= regular ? 2 : 1;
    int leftIndex = Share && row >= regular ? (regular + 2 * (row - regular)) * parts + part : id;
    int m = Heads * w, r = (m + 15) / 16 * 8;
    auto lengths = tensor<int32_t>(start);
    int base = lengths.GetValue(row);
    int prior = base + offset + shift;
    int spans = base < SplitAt ? 1 : parts;
    if (part >= spans)
        return;
    int pages = (prior + w * pieces + N - 1) / N;
    // Global page p always goes to lane p % spans. Appending a page cannot
    // redistribute existing keys, even across different verification widths.
    int first = part, count = (pages + spans - 1 - part) / spans;
    auto tmp = storage + id * Unit * sets;
    auto Scores = tensor<float>(tmp);
    auto Probs = tensor<B>(tmp + SS * Stages * 4 * sets);
    auto Result = tensor<float>(tmp + SS * Stages * 6 * sets);
    Arch::CrossCoreFlag score0{1}, weight0{2}, result0{3}, score1{4}, weight1{5}, result1{6};
#ifdef __DAV_CUBE__
    Arch::Resource<A2> res;
    auto Q = tensor<B>(query), K = tensor<B>(key), V = tensor<B>(value);
    if constexpr (Share) {
        K.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        V.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    auto page = tensor<int32_t>(table);
    Cube engine(res, m, 2 * r);
    engine.queries(Q[at * Heads * D], 0);
    if (pieces == 2)
        engine.queries(Q[(at + w) * Heads * D], 1);
    int begin = page.GetValue(row * BlockEntries + first) * N * D;
    engine.prefetch(0, K[begin], V[begin]);
#elif defined(__DAV_VEC__)
    auto bias = tensor<float>(mask);
    Combine left(0), right(1);
#endif
    for (int i = 0; i < count + delay; i++) {
        int j = i % Stages, old = (i + Stages - delay) % Stages;
        int a = j * sets, b = old * sets;
        if (i < count) {
#ifdef __DAV_CUBE__
            if (!Share && i + 1 < count) {
                int next = page.GetValue(row * BlockEntries + first + (i + 1) * spans) * N * D;
                engine.prefetch((i + 1) % Stages, K[next], V[next]);
            }
            engine.key(j, Scores[a * SS], 0);
            Arch::CrossCoreSetFlag<2, PIPE_FIX>(score0);
            if (pieces == 2) {
                engine.key(j, Scores[(a + 1) * SS], 1);
                Arch::CrossCoreSetFlag<2, PIPE_FIX>(score1);
            }
#elif defined(__DAV_VEC__)
            int startInPage = prior - (first + i * spans) * N;
            Arch::CrossCoreWaitFlag(score0);
            left.update(Scores[a * SS], bias, Probs[a * SS], j, startInPage, r, i == 0);
            Arch::CrossCoreSetFlag<2, PIPE_MTE3>(weight0);
            if (pieces == 2) {
                Arch::CrossCoreWaitFlag(score1);
                right.update(Scores[(a + 1) * SS], bias, Probs[(a + 1) * SS], j, startInPage + w, r,
                             i == 0);
                Arch::CrossCoreSetFlag<2, PIPE_MTE3>(weight1);
            }
#endif
        }
        if (i >= delay) {
#ifdef __DAV_CUBE__
            Arch::CrossCoreWaitFlag(weight0);
            engine.value(old, Probs[b * SS], Result[b * OO], pieces == 1);
            Arch::CrossCoreSetFlag<2, PIPE_FIX>(result0);
            if (pieces == 2) {
                Arch::CrossCoreWaitFlag(weight1);
                engine.value(old, Probs[(b + 1) * SS], Result[(b + 1) * OO], true);
                Arch::CrossCoreSetFlag<2, PIPE_FIX>(result1);
            }
#elif defined(__DAV_VEC__)
            Arch::CrossCoreWaitFlag(result0);
            left.finish(Result[b * OO], old, r, i == delay);
            if (pieces == 2) {
                Arch::CrossCoreWaitFlag(result1);
                right.finish(Result[(b + 1) * OO], old, r, i == delay);
            }
#endif
        }
#ifdef __DAV_CUBE__
        if (Share && i + 1 < count) {
            int next = page.GetValue(row * BlockEntries + first + (i + 1) * spans) * N * D;
            engine.prefetch((i + 1) % Stages, K[next], V[next]);
        }
#endif
    }
#ifdef __DAV_VEC__
    auto dest = tensor<float>(storage + Unit * Launch);
    if (spans == 1)
        left.write(tensor<B>(final)[at * Heads * D], m, r);
    else
        left.save(dest, leftIndex, r);
    if (pieces == 2) {
        fence<HardEvent::MTE3_V>();
        if (spans == 1)
            right.write(tensor<B>(final)[(at + w) * Heads * D], m, r);
        else
            right.save(dest, leftIndex + parts, r);
    }
#elif defined(__DAV_CUBE__)
    engine.drain();
#endif
    PipeBarrier<PIPE_ALL>();
}

extern "C" CATLASS_GLOBAL void stripes_merge(GM_ADDR storage, GM_ADDR output, GM_ADDR start,
                                             int parts, int small, int regular, int big, int nq) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    auto part = tensor<float>(storage + Unit * Launch);
    auto out = tensor<B>(output);
    F acc(TPosition::VECCALC, 0, D);
    F tmp(TPosition::VECCALC, 1024, D * MaxCores);
    F peaks(TPosition::VECCALC, 21504, MaxCores * 8);
    F dens(TPosition::VECCALC, 22144, MaxCores * 8);
    LocalTensor<B> packed(TPosition::VECCALC, 22784, D);
    int stride = big / ((big + 15) / 16);
    for (int idx = GetBlockIdx(); idx < nq; idx += GetBlockNum()) {
        int first = small * regular * Heads;
        int row = idx < first ? idx / (small * Heads) : regular + (idx - first) / (stride * Heads);
        int local = idx < first ? idx % (small * Heads) : (idx - first) % (stride * Heads);
        int logical = row < regular ? row : regular + (row - regular) / ((big + 15) / 16);
        if (tensor<int32_t>(start).GetValue(logical) < SplitAt)
            continue;
        int at = row * parts * M + local;
        DataCopy(peaks, part[GroupStep * D + at * 8], DataCopyParams{(uint16_t)parts, 1, M - 1, 0});
        DataCopy(dens, part[GroupStep * (D + 8) + at * 8],
                 DataCopyParams{(uint16_t)parts, 1, M - 1, 0});
        DataCopy(tmp, part[at * D], DataCopyParams{(uint16_t)parts, D / 8, (M - 1) * D / 8, 0});
        fence<HardEvent::MTE2_S>();
        float peak = peaks.GetValue(0);
        for (int k = 1; k < parts; k++) {
            float v = peaks.GetValue(k * 8);
            if (v > peak)
                peak = v;
        }
        fence<HardEvent::MTE2_V>();
        Adds(peaks, peaks, -peak, 8 * parts);
        PipeBarrier<PIPE_V>();
        Exp(peaks, peaks, 8 * parts);
        fence<HardEvent::V_S>();
        float den = 0.f;
        for (int k = 0; k < parts; k++) {
            float gain = peaks.GetValue(k * 8);
            den += gain * dens.GetValue(k * 8);
            if (!k)
                Muls(acc, tmp, gain, D);
            else
                Axpy(acc, tmp[k * D], gain, D);
            PipeBarrier<PIPE_V>();
        }
        Muls(acc, acc, 1.0f / den, D);
        PipeBarrier<PIPE_V>();
        Cast(packed, acc, RoundMode::CAST_RINT, D);
        fence<HardEvent::V_MTE3>();
        DataCopy(out[idx * D], packed, D);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" void stripes(uint64_t sync, uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *table,
                        uint8_t *start, uint8_t *mask, uint8_t *scratch, uint8_t *y, int b,
                        int small, int regular, int big, int offset, int parts,
                        aclrtStream stream) {
    int n = (regular * small + (b - regular) * big) * 6;
    int groups = regular + (b - regular) * ((big + 15) / 16);
    // Two query tiles share the same page when there are enough independent
    // rows to occupy the cores. Below that point parallelize both tiles.
    if (parts > 1 && b * parts >= 20 && big > 16)
        stripes_compute<true><<<parts * b, 0, stream>>>(sync, q, k, v, table, start, mask, scratch,
                                                        y, parts, small, regular, big, offset);
    else
        stripes_compute<false><<<parts * groups, 0, stream>>>(
            sync, q, k, v, table, start, mask, scratch, y, parts, small, regular, big, offset);
    if (parts == 1)
        return;
    const int blocks = n > 40 ? 40 : n;
    stripes_merge<<<blocks, 0, stream>>>(scratch, y, start, parts, small, regular, big, n);
}
