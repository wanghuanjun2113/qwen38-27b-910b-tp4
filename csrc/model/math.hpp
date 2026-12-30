#pragma once
#include "../runtime/state.hpp"
#include <aclnn_quant_matmul_weight_nz.h>
#include <aclnn_matmul.h>
#include <aclnn_dynamic_quant.h>
#include <aclnn_fused_infer_attention_score_v5.h>
#include <aclnn_chunk_gated_delta_rule_fwd.h>

struct QRows {
    Mem values, scale;
};

inline Tensor nz(Mem data, int n, int k, bool trans, bool wide = false) {
    int block = wide ? 16 : 32;
    int rows = trans ? n : k, cols = trans ? k : n;
    return Tensor(data, wide ? ACL_BF16 : ACL_INT8, {rows, cols}, {},
                  {cols / block, rows / 16, 16, block});
}

extern "C" void head_matmul(int, int, int, Mem, Mem, Mem, aclrtStream);
struct Math {
    State &s;
    Arena &a;
    const Weights &w;
    explicit Math(State &state) : s(state), a(s.tmp), w(s.w) {}
    Mem rows(int m, int n = Hidden) { return a.get(size_t(m) * n * 2); }
    static int extent(int m) { return m < 1024 ? m : (m + 127) / 128 * 128; }
    QRows qrows(int m, int k = Hidden) {
        int cap = extent(m);
        QRows q{a.get(size_t(cap) * k), a.get(cap * 4)};
        if (int extra = cap - m) {
            TRY(aclrtMemsetAsync(q.values + m * k, extra * k, 0, extra * k, s.stream));
            TRY(aclrtMemsetAsync(q.scale + m * 4, extra * 4, 0, extra * 4, s.stream));
        }
        return q;
    }
    QRows quant(Mem x, int m, int k) {
        auto q = qrows(m, k);
        OP(s, DynamicQuant, bf(x, {m, k}), nullptr, i8(q.values, {m, k}), fp(q.scale, {m}));
        return q;
    }
    void norm(Mem x, Mem residual, Mem next, Mem gamma, int m, Mem dest, QRows q = {}) {
        const string name = string("norm") + (residual ? "1" : "0") + (dest ? "0" : "1");
        s.run(name, {m}, {x, dest, gamma, residual, next, q.values, q.scale});
    }
    QRows rmsq(Mem x, int m, const string &key, Mem r) {
        auto q = qrows(m);
        norm(x, r, r, w[key], m, nullptr, q);
        return q;
    }
    Mem mm(QRows q, int m, int k, int n, const string &name, bool row, bool accum = false,
           bool fusion = false, Mem dest = nullptr) {
        int cap = extent(m);
        Mem y = dest ? dest : a.get(size_t(cap) * (fusion ? n / 2 : n) * (accum ? 4 : 2));
        if (accum && (m <= 96 || k == 1536) &&
            (n == 4128 || n == 3584 || n == 8704 || (row && n == Hidden))) {
            TRY(s.small(row, m, n, k, q.values, w[name], y, s.stream));
            return y;
        }
        if (!accum && cap >= 128 && cap % 128 == 0 && k % 256 == 0 && name != "mtp.head") {
            TRY(s.catlass(fusion ? 2 : !row, cap, n, k, q.values, w[name], w[name + ".f"], q.scale,
                          y, s.workspace.data, s.workspace.size, (uint64_t)s.sync, s.stream));
        } else {
            if (fusion)
                throw std::logic_error("unavailable fusion");
            OP(s, QuantMatmulWeightNz, i8(q.values, {m, k}), nz(w[name], n, k, !row),
               fp(accum ? nullptr : q.scale, {m}), bf(w[name + ".s"], {n}), nullptr, nullptr,
               nullptr, nullptr, nullptr, false, !row, 0,
               Tensor(y, accum ? ACL_INT32 : ACL_BF16, {m, n}));
        }
        return y;
    }
    Mem row(QRows q, int m, int k, const string &key, bool small, Mem dest = nullptr,
            Mem upcoming = nullptr, size_t bytes = 0) {
        auto y = mm(q, m, k, Hidden, key, true, small, false, small ? nullptr : dest);
        if (small) {
            if (upcoming)
                s.l2.fetch(s.stream, upcoming, bytes);
            auto out = dest ? dest : rows(m);
            int block = m <= 4 ? 512 : m <= 12 ? 1280 : m <= 24 ? 2560 : 5120;
            s.run("scale" + to_string(block), {m, Hidden / block},
                  {y, w[key + ".s"], q.scale, out});
            y = out;
        }
        s.reduce(y, m * Hidden);
        return y;
    }
    Mem embedding(Mem ids, int n) {
        auto x = rows(n);
        if (n <= 256) {
            auto ranks = s.mesh;
            s.run("read_embed", {n, 4},
                  {ids, ranks[0].embedding, ranks[1].embedding, ranks[2].embedding,
                   ranks[3].embedding, x});
            return x;
        }
        s.run("embedding", {n, 4}, {ids, w["embed"], x, s.rank});
        s.reduce(x, n * Hidden);
        return x;
    }
    Mem take(Mem source, Mem indices, int count) {
        auto dst = rows(count);
        s.run("take", {count, 4}, {source, indices, dst, Hidden});
        return dst;
    }
    Mem project(Mem h, int m, bool verify) {
        Mem logits = s.want_logits ? s.logits.data : rows(m, Shard);
        if (verify) {
            head_matmul(m, Shard, Hidden, h, w["head"], logits, s.stream);
        } else {
            // Head image is [vocab,hidden] stored in NZ. Present a transposed view.
            Tensor head(w["head"], ACL_BF16, {Hidden, Shard}, {1, Hidden},
                        {Hidden / 16, Shard / 16, 16, 16});
            OP(s, MatmulWeightNz, bf(h, {m, Hidden}), head, bf(logits, {m, Shard}), 0);
        }
        return logits;
    }
    Mem greedy(Mem h, int m, bool draft = false, bool verify = false) {
        Mem logits = draft ? mm(quant(h, m, Hidden), m, Hidden, 16384, "short16384", true)
                           : project(h, m, verify);
        Mem pair = a.get(m * 32 * 4), all = a.get(m * 32 * 4 * TP), ids = a.get(m * 4);
        if (draft) {
            s.run("compact16384", {m, 16}, {logits, pair, w["short16384.ids"]});
        } else
            s.run("rank_max", {m, 16}, {logits, pair, s.rank});
        s.gather(pair, all, m * 32, HCCL_DATA_TYPE_FP32);
        s.run("select", {m}, {all, ids, m});
        return ids;
    }
};

struct Attention {
    Mem query, key, value, table, out;
    int n, b, width, offset;
    bool dense;
    aclrtTaskGrp group = nullptr;
    int keep = 0;
    void launch(State &s, const Input &in, int first = 0) const {
        // This CANN image lacks a paged TND tiling selected at 20 sequences x 6 queries.
        // Split only that operation. Each request still sees its entire KV history.
        const int limit = std::max(1, std::min(16, 96 / width));
        auto offset_at = [&](int row) {
            int regular = width == in.width ? std::min(row, in.count[0]) : 0;
            return regular * in.draft + (row - regular) * width;
        };
        if (!dense && b > limit) {
            for (int j = 0; j < b; j += limit) {
                Attention slice = *this;
                slice.b = std::min(limit, b - j);
                int base = offset_at(j);
                slice.n = offset_at(j + slice.b) - base;
                slice.query += base * 3072;
                slice.out += base * 3072;
                slice.table += j * Table * 4;
                slice.launch(s, in, j);
            }
            return;
        }
        bool causal = width > 1;
        Shape cu, kv;
        for (int i = 0; i < b; ++i) {
            int row = first + i;
            int m = offset_at(row + 1) - offset_at(row);
            cu.push_back(offset_at(row + 1) - offset_at(first));
            kv.push_back(dense ? cu.back() : in.start[row] + offset + m);
            if (keep)
                kv.back() -=
                    std::max(0, (in.prefill ? in.past[row] : in.start[row]) / Page - keep) * Page;
        }
        Shape dims = dense ? Shape{n, 1, 256} : Shape{s.pages, 1, 16, Page, 16};
        char layout[] = "TND";
        OP(s, FusedInferAttentionScoreV5, bf(query, {n, 6, 256}), List(bf(key, dims)),
           List(bf(value, dims)), nullptr,
           Tensor(causal ? s.mask.data : nullptr, ACL_BOOL, {2048, 2048}), Ints(cu), Ints(kv),
           nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
           i32(dense ? nullptr : table, {b, Table}), nullptr, nullptr, nullptr, nullptr, nullptr,
           nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
           nullptr, 6, 0.0625, 2147483647, 0, layout, 1, causal ? 3 : 0, 0, dense ? 0 : Page, 0,
           false, 0, 0, 0, 1, bf(out, {n, 6, 256}), nullptr);
    }
};

struct Graph {
    aclmdlRI handle = nullptr, head = nullptr;
    Mem scores = nullptr, result = nullptr;
    int positions = 0;
    size_t split = 0;
    // Only stochastic graphs have a cut, between the target head and accept.
    void cut(State &s, Mem logits, Mem target, int n) {
        scores = logits;
        result = target;
        positions = n;
        split = updates.size();
        TRY(aclmdlRICaptureEnd(s.stream, &head));
        TRY(aclmdlRICaptureBegin(s.stream, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL));
    }
    vector<Attention> updates;
    aclrtStream patch = nullptr;
    vector<aclrtEvent> events;

    ~Graph() {
        if (handle)
            aclmdlRIDestroy(handle);
        if (head)
            aclmdlRIDestroy(head);
        for (auto event : events)
            aclrtDestroyEvent(event);
        if (patch)
            aclrtDestroyStream(patch);
    }
    void init(int count) {
        TRY(aclrtCreateStream(&patch));
        events.assign(count, nullptr);
        for (auto &e : events)
            TRY(aclrtCreateEventWithFlag(&e, ACL_EVENT_EXTERNAL));
    }
    void reserve(State &s) {
        auto ready = events.at(updates.size());
        TRY(aclrtStreamWaitEvent(s.stream, ready));
        TRY(aclrtResetEvent(ready, s.stream));
        TRY(aclmdlRICaptureTaskGrpBegin(s.stream));
    }
    void play(State &s, const Input &in) {
        if (head) {
            launch(s, in, head, 0, split);
            s.sampling.draw(scores, result, positions);
        }
        launch(s, in, handle, split, updates.size());
    }
    void launch(State &s, const Input &in, aclmdlRI g, size_t start, size_t end) {
        // Each attention task must see its current lengths before it reads the KV table.
        TRY(aclmdlRIExecuteAsync(g, s.stream));
        std::swap(s.stream, patch);
        for (size_t j = start; j < end; j++) {
            auto &op = updates[j];
            TRY(aclmdlRICaptureTaskUpdateBegin(s.stream, op.group));
            op.launch(s, in);
            TRY(aclmdlRICaptureTaskUpdateEnd(s.stream));
            TRY(aclrtRecordEvent(events.at(j), s.stream));
        }
        std::swap(s.stream, patch);
    }
};

struct Batch {
    int b, width, offset;
    bool prefill, cold;
    Mem slots, loc, trig, table;
    int regular = 0, base = 0;
    int n() const { return regular * base + (b - regular) * width; }
    template <class F> void groups(F fn) const {
        if (regular)
            fn(0, 0, regular, base);
        fn(regular, regular * base, b - regular, width);
    }
    Batch(State &s, const Input &in, int count, int stride, int pos = 0)
        : b(count), width(stride), offset(pos), prefill(in.prefill),
          cold(in.prefill && in.start[0] == 0) {
        auto d = s.dev();
        regular = stride == in.width ? in.count[0] : 0;
        base = in.draft;
        slots = (Mem)d->slots;
        loc = s.tmp.get(n() * 4);
        trig = s.tmp.get(n() * 64 * 2);
        table = s.tmp.get(b * Table * 4);
        groups([&](int first, int at, int count, int span) {
            s.run("route", {count, span},
                  {slots + 4 * first, (Mem)(d->start + first), (Mem)(d->delta + first),
                   s.table.data, table + first * Table * 4, loc + at * 4, s.w["rope"],
                   trig + at * 128, span, Table, pos});
        });
    }
};
