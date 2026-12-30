// Use the scaled query path for paged BF16 causal attention. Each cube processes
// 32 positions of six heads, sharing four K/V pages across two groups of 96 rows.
#define K_MAX_SHAPE_DIM 0
constexpr int PACK = 4, DELAY = 2;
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
using F = LocalTensor<float>;
using R = Catlass::layout::RowMajor;
using NZ = Catlass::layout::nZ;
using ZN = Catlass::layout::zN;
using A2 = Arch::AtlasA2;
template <typename T, class Layout> using Mat = Gemm::GemmType<T, Layout>;
constexpr int Heads = 6, M = 96, MaxR = M, N = 128, D = 256, Stages = 3, SS = M * N, OO = M * D;
constexpr int Unit = 2 * Stages * (PACK * SS * 6 + OO * 4);
constexpr int MaxCores = 20;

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

#include "stacked.hpp"
#ifdef __DAV_VEC__
struct HeadSoftmax {
    static constexpr int Rows = 24, Slice = Rows * N;
    F acc{TPosition::VECCALC, 0, MaxR * D};
    F data{TPosition::VECCALC, 98304, 12288};
    LocalTensor<B> prod{TPosition::VECCALC, 147456, 12288};
    F maximum{TPosition::VECCALC, 172032, MaxR};
    F denom{TPosition::VECCALC, 172416, MaxR};
    F history{TPosition::VECCALC, 172800, Stages * MaxR};
    F broad{TPosition::VECCALC, 173952, 48 * 8};
    F chunk{TPosition::VECCALC, 175488, 32};
    F work{TPosition::VECCALC, 175616, Rows * 64};
    F masks{TPosition::VECCALC, 181760, Slice};
    static_assert(181760 + 4 * Slice <= 192 * 1024);
    template <bool Maximum> CATLASS_DEVICE void reduce(F data, F sums, int count) {
        for (int j = 0; j < count; j++) {
            auto v = data[j * Slice];
            if constexpr (Maximum) {
                if (j == 0)
                    Max(work, v, v[64], 64, Rows, {1, 1, 1, 8, 16, 16});
                else {
                    Max(work, work, v, 64, Rows, {1, 1, 1, 8, 8, 16});
                    PipeBarrier<PIPE_V>();
                    Max(work, work, v[64], 64, Rows, {1, 1, 1, 8, 8, 16});
                }
            } else {
                if (j == 0)
                    Add(work, v, v[64], 64, Rows, {1, 1, 1, 8, 16, 16});
                else {
                    Add(work, work, v, 64, Rows, {1, 1, 1, 8, 8, 16});
                    PipeBarrier<PIPE_V>();
                    Add(work, work, v[64], 64, Rows, {1, 1, 1, 8, 8, 16});
                }
            }
            PipeBarrier<PIPE_V>();
        }
        if constexpr (Maximum)
            WholeReduceMax(sums, work, 64, Rows, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        else
            WholeReduceSum(sums, work, 64, Rows, 1, 1, 8);
        PipeBarrier<PIPE_V>();
    }
    CATLASS_DEVICE void update(GlobalTensor<float> scores, GlobalTensor<float> mask, GlobalTensor<B> p,
                               int slot, int count, bool masked, bool first, int shift) {
        const int firstRow = 0;
        DataCopyParams tile{(uint16_t)count, Slice / 8, (SS - Slice) / 8, 0};
        for (int i = 0; i < MaxR; i += Rows) {
            int off = firstRow + i, len = Slice * count;
            DataCopy(data, scores[off * N], tile);
            if (masked) {
                for (int j = 0; j < Rows; j++)
                    DataCopy(masks[j * N], mask[(shift + (off + j) / Heads) * N], N);
            }
            fence<HardEvent::MTE2_V>();
            if (masked) {
                auto last = data[(count - 1) * Slice];
                Add(last, last, masks, Slice);
                PipeBarrier<PIPE_V>();
            }
            reduce<true>(data, chunk, count);
            auto a = history[slot * MaxR + i];
            if (!first) {
                Max(chunk, chunk, maximum[i], Rows);
                PipeBarrier<PIPE_V>();
                Sub(a, maximum[i], chunk, Rows);
                PipeBarrier<PIPE_V>();
                Exp(a, a, Rows);
                PipeBarrier<PIPE_V>();
                Mul(denom[i], denom[i], a, Rows);
            }
            Adds(maximum[i], chunk, 0.f, Rows);
            Brcb(broad, chunk, Rows / 8, {1, 8});
            PipeBarrier<PIPE_V>();
            for (int j = 0; j < count; j++) {
                for (int k = 0; k < N; k += 64) {
                    auto x = data[j * Slice + k];
                    Sub(x, x, broad, 64, Rows, {1, 1, 0, 16, 16, 1});
                }
            }
            PipeBarrier<PIPE_V>();
            Exp(data, data, len);
            PipeBarrier<PIPE_V>();
            fence<HardEvent::MTE3_V>();
            Cast(prod, data, RoundMode::CAST_RINT, len);
            fence<HardEvent::V_MTE3>();
            DataCopy(p[off * N], prod,
                     DataCopyParams{(uint16_t)count, Slice / 16, 0, (SS - Slice) / 16});
            reduce<false>(data, chunk, count);
            if (first)
                Adds(denom[i], chunk, 0.f, Rows);
            else
                Add(denom[i], denom[i], chunk, Rows);
            PipeBarrier<PIPE_V>();
            fence<HardEvent::V_MTE2>();
        }
    }
    CATLASS_DEVICE void finish(GlobalTensor<float> tmp, int slot, bool first) {
        constexpr int r = 48;
        for (int off = 0; off < M; off += r) {
            DataCopy(data, tmp[off * D], r * D);
            if (!first)
                Brcb(broad, history[slot * MaxR + off], r / 8, {1, 8});
            fence<HardEvent::MTE2_V>();
            PipeBarrier<PIPE_V>();
            if (first)
                Adds(acc[off * D], data, 0.f, r * D);
            else {
                for (int j = 0; j < D; j += 64)
                    Mul(acc[off * D + j], acc[off * D + j], broad, 64, r, {1, 1, 0, 32, 32, 1});
                PipeBarrier<PIPE_V>();
                Add(acc[off * D], acc[off * D], data, r * D);
            }
            PipeBarrier<PIPE_V>();
            fence<HardEvent::V_MTE2>();
        }
    }
    CATLASS_DEVICE void save(GlobalTensor<B> dest) {
        constexpr int r = 48;
        for (int off = 0; off < M; off += r) {
            Brcb(broad, denom[off], r / 8, {1, 8});
            PipeBarrier<PIPE_V>();
            for (int j = 0; j < D; j += 64)
                Div(acc[off * D + j], acc[off * D + j], broad, 64, r, {1, 1, 0, 32, 32, 1});
            PipeBarrier<PIPE_V>();
            fence<HardEvent::MTE3_V>();
            Cast(prod, acc[off * D], RoundMode::CAST_RINT, r * D);
            fence<HardEvent::V_MTE3>();
            DataCopy(dest[off * D], prod, r * D);
        }
        fence<HardEvent::MTE3_V>();
    }
};
#endif
} // namespace

extern "C" CATLASS_GLOBAL void scaled_rows(uint64_t sync, GM_ADDR query, GM_ADDR key, GM_ADDR value,
                                           GM_ADDR table, GM_ADDR mask, GM_ADDR storage,
                                           GM_ADDR output, int n, int prior) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    SetSyncBaseAddr(sync);
    const int stride = GetBlockNum();
    int core = GetBlockIdx();
#ifdef __DAV_VEC__
    core /= GetSubBlockNum();
#endif
    const int jobs = n / 32;
    auto tmp = storage + core * Unit;
    auto Scores = tensor<float>(tmp);
    auto Probs = tensor<B>(tmp + 2 * SS * Stages * PACK * 4);
    auto Result = tensor<float>(tmp + 2 * SS * Stages * PACK * 6);
    Arch::CrossCoreFlag score{1}, weight{2}, result{3};
#ifdef __DAV_CUBE__
    Arch::Resource<A2> res;
    auto Q = tensor<B>(query), K = tensor<B>(key), V = tensor<B>(value);
    auto page = tensor<int32_t>(table);
#elif defined(__DAV_VEC__)
    auto bias = tensor<float>(mask);
    int here = GetSubBlockIdx();
    auto Y = tensor<B>(output);
    HeadSoftmax job;
#endif
    for (int line = 0; line < jobs; line += stride) {
        int index = line + core;
        if ((line / stride) % 2 && line + stride <= jobs)
            index = line + stride - 1 - core;
        if (index >= jobs)
            break;
        int task = jobs - 1 - index;
        int qbase = task * 32 * Heads * D;
        int pages = prior / N + task / 4 + 1;
        int count = (pages + PACK - 1) / PACK;
#ifdef __DAV_CUBE__
        TwinCube engine(res);
        engine.queries(Q[qbase]);
#endif
        for (int i = 0; i < count + DELAY; i++) {
            if (i < count) {
                int j = i % Stages, take = i == count - 1 ? pages - i * PACK : PACK;
#ifdef __DAV_CUBE__
                engine.scores(K, page[i * PACK], take, Scores[2 * j * PACK * SS]);
                Arch::CrossCoreSetFlag<2, PIPE_FIX>(score);
#elif defined(__DAV_VEC__)
                Arch::CrossCoreWaitFlag(score);
                job.update(Scores[(2 * j + here) * PACK * SS], bias, Probs[(2 * j + here) * PACK * SS],
                           j, take, i == count - 1, i == 0, (task % 4) * 32 + here * 16);
                Arch::CrossCoreSetFlag<2, PIPE_MTE3>(weight);
#endif
            }
            if (i >= DELAY) {
                int t = i - DELAY, j = t % Stages, take = t == count - 1 ? pages - t * PACK : PACK;
#ifdef __DAV_CUBE__
                Arch::CrossCoreWaitFlag(weight);
                engine.weighted(V, page[t * PACK], Probs[2 * j * PACK * SS], take, Result[2 * j * OO]);
                Arch::CrossCoreSetFlag<2, PIPE_FIX>(result);
#elif defined(__DAV_VEC__)
                Arch::CrossCoreWaitFlag(result);
                job.finish(Result[(2 * j + here) * OO], j, t == 0);
#endif
            }
        }
#ifdef __DAV_VEC__
        job.save(Y[qbase + here * M * D]);
#elif defined(__DAV_CUBE__)
        engine.drain();
#endif
    }
    PipeBarrier<PIPE_ALL>();
}
extern "C" void prompt(uint64_t sync, uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *table,
                       uint8_t *mask, uint8_t *scratch, uint8_t *y, int n, int prior,
                       aclrtStream stream) {
    scaled_rows<<<20, 0, stream>>>(sync, q, k, v, table, mask, scratch, y, n, prior);
}
