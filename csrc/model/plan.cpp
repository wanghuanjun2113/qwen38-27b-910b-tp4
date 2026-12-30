#include "math.hpp"
#include <aclnn_topk.h>
extern "C" void verify_rows(Mem, Mem, Mem, Mem, Mem, Mem, int, aclrtStream);
extern "C" void apply_verified(Mem, Mem, Mem, Mem, Mem, Mem, int, int, int, aclrtStream);
#include <aclnn_gemma_rms_norm.h>
#include <aclnn_chunk_gated_delta_rule_fwd_prepare.h>
#include <aclnn_chunk_fwd_h.h>
#include <aclnn_chunk_fwd_o.h>
#include <aclnn_add_rms_norm.h>
#include <aclnn_add_rms_norm_dynamic_quant_v2.h>

extern "C" void prompt(uint64_t, Mem, Mem, Mem, Mem, Mem, Mem, Mem, int, int, aclrtStream);
extern "C" void run_scan(uint64_t, Mem, Mem, Mem, Mem, Mem, Mem, Mem, Mem, Mem, Mem, Mem, Mem, int,
                         aclrtStream);
extern "C" void run_gate(Mem, Mem, Mem, Mem, Mem, int, aclrtStream);
extern "C" void launch_phase(Mem, Mem, Mem, Mem, Mem, aclrtStream);
extern "C" void reduce_local(Mem, Mem, Mem, Mem, Mem, Mem, Mem, Mem, Mem, int, int, aclrtStream);
extern "C" void joined(Mem, Mem, Mem, Mem, Mem, Mem, Mem, int, int, aclrtStream);
extern "C" void stripes(uint64_t, Mem, Mem, Mem, Mem, Mem, Mem, Mem, Mem, int, int, int, int, int,
                        int, aclrtStream);
namespace {
struct Model : Math {
    const Input &in;
    Graph *graph;
    Mem shortlist = nullptr, changes = nullptr, inputs = nullptr;
    // Only the auxiliary projection is omitted for rows that will never be read.
    // The target state and all target pages always cover the full request.
    int tail_begin() const {
        int last_page = in.past[0] / Page;
        return last_page > 32 ? (last_page - 30) * Page : 0;
    }
    bool needs_hint(const Batch &b) const {
        int first = in.start[0] + b.offset;
        return !tail_begin() || first < 2 * Page || first + b.n() > tail_begin();
    }
    Model(State &s, const Input &input, Graph *g) : Math(s), in(input), graph(g) {}

    QRows packed{};
    Mem gdn(const Batch &b, int index, const string &p, Mem x, Mem scale,
            Mem seed = nullptr, Mem carry = nullptr) {
        auto post = rows(b.n(), 1536);
        int split = in.cut - b.offset;
        if (!b.prefill || !in.preserve || split <= 0 || split > b.n())
            return recurrent(b, index, p, x, scale, post, seed, carry);
        // The frame is a private snapshot. Within a single prefill, the next
        // tile can consume the FP32 result before the slot-layout transpose.
        Mem boundary = split < b.n() ? a.get(StateBytes) : carry;
        auto mark = a.used;
        Batch left = b;
        left.width = split;
        recurrent(left, index, p, x, nullptr, post, seed, boundary, true);
        s.transfer_layer(in.preserve, in.slots[0], index - index / 4, true);
        if (split < b.n()) {
            a.used = mark;
            Batch right = b;
            right.offset += split;
            right.cold = false;
            right.width -= split;
            recurrent(right, index, p, x + split * 4128 * 2, nullptr, post + split * 1536 * 2,
                      boundary, carry);
        }
        a.used = mark;
        return post;
    }
    Mem recurrent(const Batch &b, int index, const string &p, Mem x, Mem scale, Mem post,
                  Mem seed, Mem carry, bool checkpoint = false) {
        int n = b.n(), layer = index - index / 4;
        Mem y = rows(n, 1536);
        Mem conv = s.history(layer), state = s.rec(layer);
        Mem qkv = a.get(n * 2560 * (b.prefill ? 2 : 4));
        if (!b.prefill) {
            Mem gates = a.get(n * 32 * 4);
            auto d = s.dev();
            auto sw = w[p + "proj.s"];
            b.groups([&](int first, int at, int count, int span) {
                Mem g = gates + at * 32 * 4, t = qkv + at * 2560 * 4;
                s.run("conv_a" + to_string(span), {21, count},
                      {x + at * 4128 * 4, conv, w[p + "conv"], w[p + "log"], w[p + "bias"],
                       b.slots + 4 * first,
                       inputs + (layer * (n + 2 * b.b) + at + 2 * first) * RowBytes, t, g, sw,
                       scale + 4 * at});
            });
            verify_rows(qkv, gates, state, (Mem)(d->ids + MetaOffset),
                        changes + layer * n * DeltaBytes, y, b.b, s.stream);
            if (packed.values)
                joined(y, x, w[p + "g"], sw, scale, packed.values, packed.scale, n, 2, s.stream);
            else
                s.run("post_i", {n * 3}, {y, x, w[p + "g"], post, n * 12, sw, scale});
            return post;
        }
        if (n >= 64)
            s.run(b.cold ? "conv1" : "conv0", {(n + 63) / 64, 20},
                  {x, w[p + "conv"], conv, qkv, n, b.slots});
        else
            s.run("conv_prefill", {20, (n + 31) / 32},
                  {x, w[p + "conv"], conv, b.slots, qkv, n, in.start[0] + b.offset});
        Mem g = a.get(n * 12 * 4), beta = a.get(n * 12 * 4);
        if (n >= 1024)
            s.run("channel_bf", {(n + 63) / 64}, {x, w[p + "bias"], w[p + "log"], g, beta, n});
        else
            s.run("decay_bf", {(n + 63) / 64}, {x, w[p + "log"], w[p + "bias"], g, beta, n});
        Mem init = seed ? seed : s.zero.data, final = carry ? carry : a.get(StateBytes);
        if (!seed && !b.cold) {
            init = a.get(StateBytes);
            s.run("state0", {8, 8, 12}, {state, init, b.slots});
        }
        Shape qk{1, 4, n, 128}, v{1, 12, n, 128}, gb{1, n, 12}, h{1, 12, 128, 128};
        if (n >= 1024) {
            int nt = (n + 63) / 64;
            Shape gate{1, 12, n}, scatter{1, nt, 12, 128, 128};
            auto qh = a.get(n * 1024), kh = a.get(n * 1024), invq = a.get(n * 16),
                 invk = a.get(n * 16);
            auto prefix = a.get(n * 48), aux = a.get(n * 1536), wy = a.get(n * 3072),
                 u = a.get(n * 3072);
            auto states = a.get(nt * StateBytes / 2), update = a.get(n * 3072);
            OP(s, ChunkGatedDeltaRuleFwdPrepare, bf(qkv, qk), bf(qkv + n * 1024, qk),
               bf(qkv + n * 2048, v), fp(g, gate), bf(beta, gate), nullptr, nullptr, nullptr,
               nullptr, 64, false, false, true, fp(prefix, gate), bf(wy, v), bf(u, v),
               bf(aux, {1, 12, n, 64}), bf(qh, qk), bf(kh, qk), fp(invq, {1, 4, n}),
               fp(invk, {1, 4, n}), nullptr);
            if (n % 64 == 0) {
                run_scan((uint64_t)s.sync, qh, kh, wy, u, prefix, init, states, update, final,
                         s.workspace.data, s.mask.data + 4 * MiB + 512, y, n, s.stream);
            } else {
                OP(s, ChunkFwdH, bf(kh, qk), bf(wy, v), bf(u, v), fp(prefix, gate), nullptr,
                   fp(init, h), true, 64, true, nullptr, nullptr, false, false, bf(states, scatter),
                   bf(update, v), fp(final, h));
                OP(s, ChunkFwdO, bf(qh, qk), bf(kh, qk), bf(update, v), bf(states, scatter),
                   fp(prefix, gate), nullptr, nullptr, .08838834764831845, 64, false, false, "BNSD",
                   bf(y, v));
            }
            if (checkpoint || !carry)
                s.run("state1", {8, 8, 12}, {final, state, b.slots});
            s.run("heads4", {(n + 3) / 4}, {y, x, w[p + "g"], post, n});
            return post;
        }
        OP(s, ChunkGatedDeltaRuleFwd, bf(qkv, qk), bf(qkv + n * 1024, qk), bf(qkv + n * 2048, v),
           fp(g, gb), bf(beta, gb), nullptr, nullptr, fp(init, h), nullptr, nullptr, "BNSD",
           0.08838834764831845, 64, false, true, false, false, bf(y, {1, n, 12, 128}), fp(final, h),
           nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        if (checkpoint || !carry)
            s.run("state1", {8, 8, 12}, {final, state, b.slots});
        s.run("post12", {n}, {y, x, w[p + "g"], post, n * 12});
        return post;
    }

    Mem attention(const Batch &b, int layer, const string &p, Mem x, Mem scale, bool tail = false) {
        bool last = layer == 16 && b.prefill;
        bool dense = b.cold && !last;
        int n = b.n();
        Mem q = rows(n, 1536), gate = rows(n, 1536), k = s.k(layer), v = s.v(layer);
        Mem qw = w[p + "q"], kw = w[p + "k"];
        if (b.prefill && !last) {
            int prior = in.start[0] + b.offset;
            dense = false;
            int padded = (n + 127) / 128 * 128;
            if (padded != n)
                q = rows(padded, 1536);
            const bool tiled = (n >= 1024 || in.prompt_len >= 1024) && prior % 128 == 0;
            s.run(tiled ? "qkv_s" : "qkv", {n}, {x, qw, kw, b.trig, q, k, v, gate, b.loc});
            if (tail && (in.next[0] >= 0 || b.offset + n < in.width))
                return nullptr;
            if (tiled) {
                if (padded > n) {
                    int bytes = (padded - n) * 3072;
                    TRY(aclrtMemsetAsync(q + n * 3072, bytes, 0, bytes, s.stream));
                }
                int valid = tail ? 1024 : n;
                int first = (n - valid) / 128 * 128, skip = n - valid - first;
                Mem dst = rows(padded - first, 1536), result = rows(valid, 1536);
                prompt((uint64_t)s.sync, q + first * 3072, k, v, b.table,
                       s.mask.data + 4 * MiB + 512, s.workspace.data, dst, padded - first,
                       prior + first, s.stream);
                s.run("gate", {valid}, {dst + skip * 3072, gate + (n - valid) * 3072, result});
                return result;
            }
        } else if (scale) {
            s.run("qkv_i", {n}, {x, qw, kw, b.trig, q, k, v, gate, w[p + "proj.s"], scale, b.loc});
        } else {
            s.run("qkv", {n}, {x, qw, kw, b.trig, q, k, v, gate, b.loc});
        }
        int off = last ? n - 1 : 0;
        if (last) {
            q += off * 3072;
            gate += off * 3072;
            n = 1;
        }
        Mem y = rows(n, 1536), out = rows(n, 1536);
        // The page distribution belongs to the request, never to the batch size.
        if (layer != 16 && !b.prefill && (!b.regular || b.base <= 16) &&
            (b.width <= 16 || b.width % 2 == 0)) {
            int base = b.regular ? b.base : b.width;
            stripes((uint64_t)s.sync, q, k, v, b.table, (Mem)s.dev()->start, s.mask.data + 4 * MiB,
                    s.workspace.data, y, b.b, base, b.regular, b.width, b.offset,
                    split_history(in) ? PageStreams : 1, s.stream);
            if (packed.values)
                joined(y, gate, nullptr, nullptr, nullptr, packed.values, packed.scale, n, 1,
                       s.stream);
            else
                s.run("gate", {n}, {y, gate, out});
            return out;
        }
        Attention op{q, k, v, b.table, y, n, b.b, last ? 1 : b.width, b.offset + off, dense};
        if (layer == 16 && shortlist) {
            // The 16 target layers always launch with the entire BF16 block table.
            op.table = shortlist;
            op.keep = 32;
        }
        if (tail) {
            int first = n - 1024;
            op.n = op.width = 1024;
            op.offset += first;
            op.query += first * 3072;
            gate += first * 3072;
            n = 1024;
        }
        if (graph)
            graph->reserve(s);
        op.launch(s, in);
        if (graph) {
            TRY(aclmdlRICaptureTaskGrpEnd(s.stream, &op.group));
            graph->updates.push_back(op);
        }
        if (packed.values)
            joined(y, gate, nullptr, nullptr, nullptr, packed.values, packed.scale, n, 1, s.stream);
        else
            s.run("gate", {n}, {y, gate, out});
        return out;
    }

    // Scatter each row projection across ranks. Local residuals stay on their owners.
    // Exchange quantized rows while the other chunk occupies the compute stream.
    struct Lane {
        Batch b;
        int count, local;
        Mem contribution, residual;
        QRows send, all;
        aclrtEvent produced = nullptr, ready = nullptr;

        Lane(Model &m, const Batch &full, int first, int n)
            : b(full), count((n + 127) / 128 * 128), local(count / TP), residual(m.rows(local)),
              all(m.qrows(count)) {
            contribution = m.s.link.local + (first ? Direct::Pair : 0);
            Mem start = m.s.link.local + Direct::Codes + (first ? Direct::Budget / 2 : 0);
            send = {start, start + local * Hidden};
            b.loc += 4 * first;
            b.trig += 128 * first;
            b.offset = first;
            b.width = n;
            b.cold = full.cold && !first;
            produced = m.s.link.produced[first != 0];
            ready = m.s.link.ready[first != 0];
        }
    };

    static void depend(aclrtStream dst, aclrtStream src, aclrtEvent event) {
        TRY(aclrtRecordEvent(event, src));
        TRY(aclrtStreamWaitEvent(dst, event));
    }

    Mem pipeline(const Batch &full, Mem embedding) {
        int n = full.n(), half = (n + 127) / 256 * 128;
        Mem hidden = rows(n);
        auto before = a.used;
        Lane x(*this, full, 0, half), y(*this, full, half, n - half);
        std::swap(s.comm, s.host);
        Mem spareX = rows(x.local), spareY = rows(y.local);
        // x then y always run in order on s.stream. Keep one transient tile
        // across the per-lane scratch reset, never across requests or layers.
        Mem carry = a.get(StateBytes);
        auto fixed = a.used;
        auto transfer = s.link.transfer;
        auto exchange = [&](Lane &u, Mem gamma, bool split = false) {
            depend(transfer, s.stream, u.produced);
            std::swap(transfer, s.stream);
            Mem from[TP]{};
            auto &next = (&u == &x) ? spareX : spareY;
            s.link.collect(u.contribution - s.link.local, u.local * Hidden * 2, s.stream, from);
            reduce_local(from[0], from[1], from[2], from[3], u.residual, gamma, next, u.send.values,
                         u.send.scale, u.local, int(split), s.stream);
            std::swap(u.residual, next);
            s.link.gather(u.send.values - s.link.local, u.all.values, u.all.scale, u.local,
                          s.stream);
            std::swap(transfer, s.stream);
            TRY(aclrtRecordEvent(u.ready, transfer));
        };
        for (auto u : {&x, &y}) {
            int start = s.rank * u->local;
            int take = std::clamp(u->b.n() - start, 0, u->local), size = take * Hidden * 2;
            if (size)
                TRY(aclrtMemcpyAsync(u->residual, size,
                                     embedding + (u->b.offset + start) * Hidden * 2, size,
                                     ACL_MEMCPY_DEVICE_TO_DEVICE, s.stream));
            if (take < u->local) {
                int tail = (u->local - take) * Hidden * 2;
                TRY(aclrtMemsetAsync(u->residual + size, tail, 0, tail, s.stream));
            }
            auto tmp0 = canonical(u->residual, u->local, "l0.in");
            OP(s, DynamicQuant, bf(tmp0, {u->local, Hidden}), nullptr,
               i8(u->send.values, {u->local, Hidden}), fp(u->send.scale, {u->local}));
            s.gather(u->send.values, u->all.values, u->local * Hidden, HCCL_DATA_TYPE_INT8);
            s.gather(u->send.scale, u->all.scale, u->local, HCCL_DATA_TYPE_FP32);
            TRY(aclrtRecordEvent(u->ready, s.stream));
        }
        for (int i = 0; i < 63; i++) {
            auto p = "l" + to_string(i) + ".";
            bool linear = i % 4 != 3;
            for (auto u : {&x, &y}) {
                a.used = fixed;
                TRY(aclrtStreamWaitEvent(s.stream, u->ready));
                int count = u->count, real = u->b.n();
                Mem proj = mm(u->all, count, Hidden, linear ? 4128 : 3584, p + "proj", false);
                auto q = qrows(count, 1536);
                {
                    auto z = linear ? gdn(u->b, i, p, proj, nullptr, u == &y ? carry : nullptr,
                                          u == &x ? carry : nullptr)
                                    : attention(u->b, i / 4, p, proj, nullptr);
                    OP(s, DynamicQuant, bf(z, {real, 1536}), nullptr, i8(q.values, {real, 1536}),
                       fp(q.scale, {real}));
                }
                if (int extra = count - real) {
                    TRY(aclrtMemsetAsync(q.values + real * 1536, extra * 1536, 0, extra * 1536,
                                         s.stream));
                    TRY(aclrtMemsetAsync(q.scale + real * 4, extra * 4, 0, extra * 4, s.stream));
                }
                mm(q, count, 1536, Hidden, p + "out", true, false, false, u->contribution);
                exchange(*u, w[p + "mid"], false);
            }
            for (auto u : {&x, &y}) {
                a.used = fixed;
                TRY(aclrtStreamWaitEvent(s.stream, u->ready));
                Mem act = mm(u->all, u->count, Hidden, 8704, p + "ff", false, false, true);
                auto inner = quant(act, u->count, 4352);
                mm(inner, u->count, 4352, Hidden, p + "down", true, false, false, u->contribution);
                exchange(*u, w["l" + to_string(i + 1) + ".in"], (i + 1) % 4 != 3);
            }
        }
        // The final y exchange is last on the ordered transfer stream. Join
        // on-device. Worker::step synchronizes this stream before recycling it.
        TRY(aclrtStreamWaitEvent(s.stream, y.ready));
        std::swap(s.comm, s.host);
        // All positions write layer-63 K,V. Only the final prompt position feeds
        // the target head. Keep a 1024-row tile to preserve the large-matrix path.
        // Earlier positions outside the tile seed MTP with the normalized layer 62 output.
        for (auto u : {&x, &y}) {
            a.used = fixed;
            const int m = u->b.n();
            Mem proj = mm(u->all, u->count, Hidden, 3584, "l63.proj", false);
            auto z = attention(u->b, 15, "l63.", proj, nullptr, true);
            if (!z && (!in.draft || !needs_hint(u->b)))
                continue;
            s.gather(u->residual, u->contribution, u->local * Hidden, HCCL_DATA_TYPE_BFP16);
            auto start = hidden + u->b.offset * Hidden * 2;
            constexpr int tail = 1024;
            int earlier = m - (z ? tail : 0);
            if (in.draft && earlier)
                norm(u->contribution, nullptr, nullptr, w["norm"], earlier, start);
            if (z) {
                auto project = [&](QRows q, int dim, const string &key) {
                    Mem part = mm(q, tail, dim, Hidden, key, true);
                    Mem tmp = rows(TP * tail);
                    int size = Hidden * 2 * tail;
                    s.gather(part, tmp, Hidden * tail, HCCL_DATA_TYPE_BFP16);
                    s.run("local_sum", {tail, 4},
                          {tmp, tmp + size, tmp + 2 * size, tmp + 3 * size, part});
                    return part;
                };
                Mem residual = u->contribution + earlier * Hidden * 2, next = rows(tail);
                auto attn = project(quant(z, tail, 1536), 1536, "l63.out");
                auto input = add_norm(attn, residual, next, tail, "l63.mid", false);
                auto gate = mm(input, tail, Hidden, 8704, "l63.ff", false, false, true);
                Mem down = project(quant(gate, tail, 4352), 4352, "l63.down");
                norm(down, residual, next, w["norm"], tail, start + earlier * Hidden * 2);
            }
        }
        a.used = before;
        return hidden;
    }

    Mem canonical(Mem x, int m, const string &key) {
        auto dest = rows(m), rstd = a.get(m * 4);
        OP(s, GemmaRmsNorm, bf(x, {m, Hidden}), bf(w[key + ".raw"], {Hidden}), 1.e-6,
           bf(dest, {m, Hidden}), fp(rstd, {m, 1}));
        return dest;
    }
    QRows add_norm(Mem x, Mem &residual, Mem &other, int m, const string &key, bool split) {
        auto q = qrows(m);
        if (split) {
            auto temp = rows(m), rs = a.get(m * 4);
            OP(s, AddRmsNorm, bf(x, {m, Hidden}), bf(residual, {m, Hidden}), bf(w[key], {Hidden}),
               1e-6, bf(temp, {m, Hidden}), fp(rs, {m, 1}), bf(other, {m, Hidden}));
            OP(s, DynamicQuant, bf(temp, {m, Hidden}), nullptr, i8(q.values, {m, Hidden}),
               fp(q.scale, {m}));
        } else {
            auto extra = a.get(1024);
            bool enabled[2]{true, false};
            auto mask = aclCreateBoolArray(enabled, 2);
            OP(s, AddRmsNormDynamicQuantV2, bf(x, {m, Hidden}), bf(residual, {m, Hidden}),
               bf(w[key], {Hidden}), nullptr, nullptr, nullptr, 1e-6, mask,
               i8(q.values, {m, Hidden}), i8(extra, {1}), bf(other, {m, Hidden}), fp(q.scale, {m}),
               fp(extra + 512, {1}));
            aclDestroyBoolArray(mask);
        }
        std::swap(residual, other);
        return q;
    }
    // Data and the two independent arrival flags are shared only among this process's ranks.
    void publish(int stage) {
        auto &p = s.mesh;
        int at = 32 * s.rank;
        launch_phase(p[s.rank].arrival(stage), p[0].arrival(stage) + at, p[1].arrival(stage) + at,
                     p[2].arrival(stage) + at, p[3].arrival(stage) + at, s.stream);
    }

    QRows exchange(Mem partial, Mem scales, const string &proj, Mem residual, Mem gamma, int n,
                   bool split, bool last) {
        Exchange *e = s.mesh;
        auto &local = e[s.rank];
        int tile = n <= 4 ? 512 : n <= 12 ? 1280 : n <= 31 ? 2560 : 1280;
        s.run("dist" + to_string(tile), {n, Hidden / tile},
              {partial, w[proj + ".s"], scales, e[0].incoming(s.rank), e[1].incoming(s.rank),
               e[2].incoming(s.rank), e[3].incoming(s.rank)});
        publish(0);
        // Keep the residual sum in FP32 for RMS. The next residual is still
        // stored in BF16, and the normalized channels retain BF16 rounding.
        int mode = split || last ? 3 : 1;
        Grid grid{(n + 3) / 4};
        auto last_op = "final" + to_string(mode), middle_op = "owner" + to_string(mode);
        if (last) {
            s.run(last_op, grid,
                  {local.incoming(0), local.incoming(1), local.incoming(2), local.incoming(3),
                   residual, gamma, residual, e[0].data(), e[1].data(), e[2].data(), e[3].data(),
                   s.rank, n});
        } else {
            s.run(middle_op, grid,
                  {local.incoming(0), local.incoming(1), local.incoming(2), local.incoming(3),
                   residual, gamma, residual, e[0].data(), e[1].data(), e[2].data(), e[3].data(),
                   e[0].scales(), e[1].scales(), e[2].scales(), e[3].scales(), s.rank, n});
        }
        publish(1);
        return {local.data(), local.scales()};
    }

    Mem distributed(const Batch &b, Mem embed) {
        int n = b.n();
        auto mark = a.used;
        QRows input;
        input = quant(canonical(embed, n, "l0.in"), n, Hidden);
        for (int i = 0; i < 64; i++) {
            string p = "l" + to_string(i) + ".";
            bool linear = i % 4 != 3;
            Mem proj = mm(input, n, Hidden, linear ? 4128 : 3584, p + "proj", false, true);
            s.l2.fetch(s.stream, w[p + "out"], size_t(1536) * Hidden);
            if (linear || n <= 112)
                packed = qrows(n, 1536);
            Mem output = linear ? gdn(b, i, p, proj, input.scale)
                                : attention(b, i / 4, p, proj, input.scale);
            auto post = packed.values ? packed : quant(output, n, 1536);
            packed = {};
            Mem part = mm(post, n, 1536, Hidden, p + "out", true, true);
            s.l2.fetch(s.stream, w[p + "ff"], (n <= 32 ? 20 : 28) * MiB);
            auto ff = exchange(part, post.scale, p + "out", embed, w[p + "mid"], n, false, false);
            // The activation lives in rank-local exchange memory until the next scatter.
            a.used = mark;
            Mem gate = mm(ff, n, Hidden, 8704, p + "ff", false, true);
            s.l2.fetch(s.stream, w[p + "down"], (n <= 32 ? 12 : 16) * MiB);
            auto down = qrows(n, 4352);
            run_gate(gate, w[p + "ff.s"], ff.scale, down.values, down.scale, n, s.stream);
            Mem partial = mm(down, n, 4352, Hidden, p + "down", true, true);
            bool last = i == 63;
            auto next = last ? string("norm") : "l" + to_string(i + 1) + ".in";
            if (!last)
                s.l2.fetch(s.stream, w["l" + to_string(i + 1) + ".proj"], 16 * MiB);
            input = exchange(partial, down.scale, p + "down", embed, w[next], n, (i + 1) % 4 != 3,
                             last);
            a.used = mark;
        }
        return input.values;
    }

    Mem network(const Batch &b, Mem embed, bool mtp, Mem selected = nullptr) {
        if (!mtp && !b.prefill)
            return distributed(b, embed);
        if (!mtp && b.prefill && b.n() >= 2048)
            return pipeline(b, embed);
        const int real = b.n();
        const bool partial = !mtp && b.prefill && real < in.prompt_len;
        const bool paired = partial && in.prompt_len >= 2048;
        int n = real;
        Mem region = nullptr;
        if (partial) {
            // Keep the matrix tiling, BF16 reduction order and final RMS operation
            // of a whole prefill. Padding is never included in attention or state.
            n = (real + Page - 1) / Page * Page;
            if (in.prompt_len < 2 * Page)
                n = in.prompt_len;
            if (real < n) {
                auto padded = rows(n);
                s.copy(padded, embed, real * Hidden * 2);
                int bytes = (n - real) * Hidden * 2;
                TRY(aclrtMemsetAsync(padded + real * Hidden * 2, bytes, 0, bytes, s.stream));
                embed = padded;
            }
            if (!paired && in.prompt_len * Hidden * 2 > 8 * int(MiB)) {
                region = rows(in.prompt_len);
                int bytes = in.prompt_len * Hidden * 2;
                TRY(aclrtMemsetAsync(region, bytes, 0, bytes, s.stream));
            }
        }
        auto project = [&](QRows q, int k, const string &key, Mem dest, Mem upcoming,
                           size_t lookahead) {
            if (!partial || (!region && !paired))
                return row(q, n, k, key, !b.prefill, dest, upcoming, lookahead);
            auto v = mm(q, n, k, Hidden, key, true, false, false, dest);
            if (paired) {
                auto all = rows(n * TP);
                int stride = n * Hidden * 2;
                s.gather(v, all, n * Hidden, HCCL_DATA_TYPE_BFP16);
                s.run("local_sum", {n, 4},
                      {all, all + stride, all + stride * 2, all + stride * 3, v});
            } else {
                auto span = region + in.start[0] * Hidden * 2;
                s.copy(span, v, real * Hidden * 2);
                s.reduce(region, in.prompt_len * Hidden);
                s.copy(v, span, real * Hidden * 2);
            }
            return v;
        };
        Mem residual = embed, out = rows(extent(n));
        Mem spare = rows(n);
        auto mark = a.used;
        for (int i = mtp ? 64 : 0; i < (mtp ? 65 : 64); ++i) {
            string p = "l" + to_string(i) + ".";
            bool linear = i % 4 != 3 && !mtp;
            a.used = mark;
            auto inq = (i == 0 || mtp) ? quant(canonical(embed, n, p + "in"), n, Hidden)
                                       : add_norm(out, residual, spare, n, p + "in", linear);
            auto proj = mm(inq, n, Hidden, linear ? 4128 : 3584, p + "proj", false, !b.prefill);
            if (!b.prefill && !mtp) {
                s.l2.fetch(s.stream, w[p + "out"], size_t(1536) * Hidden);
            }
            Mem scale = b.prefill ? nullptr : inq.scale;
            auto attended =
                linear ? gdn(b, i, p, proj, scale) : attention(b, mtp ? 16 : i / 4, p, proj, scale);
            if (mtp && b.prefill) {
                residual += (n - 1) * Hidden * 2;
                n = 1;
            }
            if (selected) {
                // Updating the draft KV needs all verified positions. Only the last
                // committed query contributes to the next decoder step.
                n = b.b;
                auto skip = rows(n), features = rows(n, 1536);
                s.run("select_final", {n, 4}, {residual, attended, selected, skip, features});
                residual = skip;
                attended = features;
            }
            if (partial && n > real) {
                auto padded = rows(n, 1536);
                s.copy(padded, attended, real * 3072);
                int bytes = (n - real) * 3072;
                TRY(aclrtMemsetAsync(padded + real * 3072, bytes, 0, bytes, s.stream));
                attended = padded;
            }
            auto qa = quant(attended, n, 1536);
            auto projected = project(qa, 1536, p + "out", nullptr, mtp ? nullptr : w[p + "ff"],
                                     (n <= 32 ? 20 : 28) * MiB);
            auto q = add_norm(projected, residual, spare, n, p + "mid", false);
            bool fused = !mtp && (partial ? in.prompt_len >= 1024 : n >= 1024);
            Mem gate = mm(q, n, Hidden, 8704, p + "ff", false, !fused, fused);
            if (!b.prefill && !mtp)
                s.l2.fetch(s.stream, w[p + "down"], (n <= 32 ? 12 : 16) * MiB);
            QRows ff;
            if (fused)
                ff = quant(gate, n, 4352);
            else {
                ff = qrows(n, 4352);
                s.run(mtp ? "swiglu0" : "swiglu1", {n},
                      {gate, ff.values, ff.scale, w[p + "ff.s"], q.scale});
            }
            project(ff, 4352, p + "down", out,
                    i < 63 ? w["l" + to_string(i + 1) + ".proj"] : nullptr, 16 * MiB);
        }
        a.used = mark;
        if (paired) {
            norm(out, residual, spare, w["norm"], n, out);
            return out;
        }
        Mem rs = a.get(n * 4);
        OP(s, AddRmsNorm, bf(out, {n, Hidden}), bf(residual, {n, Hidden}),
           bf(w[mtp ? "mtp.norm" : "norm"], {Hidden}), 1e-6, bf(out, {n, Hidden}), fp(rs, {n, 1}),
           bf(spare, {n, Hidden}));
        return out;
    }

    Mem draft_input(const Batch &b, Mem ids, Mem hidden) {
        int n = b.n();
        Mem input = rows(n);
        auto mark = a.used;
        Mem e = canonical(embedding(ids, n), n, "mtp.embed");
        Mem h = canonical(hidden, n, "mtp.hidden");
        Mem pair = rows(n, Hidden * 2);
        s.run("interleave", {n, 4}, {e, h, pair});
        if (!b.prefill && n <= 256) {
            auto column =
                mm(quant(pair, n, Hidden * 2), n, Hidden * 2, Hidden / TP, "fc_column", false);
            auto buffer = n == 1 ? input : rows(n);
            s.gather(column, buffer, n * (Hidden / TP), HCCL_DATA_TYPE_BFP16);
            if (n > 1)
                s.run("join_feature", {n, TP}, {buffer, input, n});
            a.used = mark;
            return input;
        }
        Mem x = mm(quant(pair, n, Hidden * 2), n, Hidden * 2, Hidden, "mtp.fc", false);
        TRY(aclrtMemcpyAsync(input, n * Hidden * 2, x, n * Hidden * 2, ACL_MEMCPY_DEVICE_TO_DEVICE,
                             s.stream));
        a.used = mark;
        return input;
    }

    Mem mtp(const Batch &b, Mem ids, Mem hidden) {
        return network(b, draft_input(b, ids, hidden), true);
    }

    // Caller already provided the next token for each hidden row, including chunk edges.
    void update_draft_kv(const Batch &b, Mem shifted, Mem h) {
        int n = b.n();
        auto x = draft_input(b, shifted, h);
        auto proj =
            mm(quant(canonical(x, n, "l64.in"), n, Hidden), n, Hidden, 3584, "l64.proj", false);
        auto query = rows(n, 1536), gate = rows(n, 1536);
        s.run("qkv", {n},
              {proj, w["l64.q"], w["l64.k"], b.trig, query, s.k(16), s.v(16), gate, b.loc});
    }

    Batch draft_batch(Batch b, int lo, int hi) const {
        b.offset += lo;
        b.trig += lo * 128;
        b.loc += lo * 4;
        b.width = hi - lo;
        return b;
    }
    int write_draft_ranges(const Batch &b, Mem shifted, Mem h, bool last) {
        int m = b.n(), first = in.start[0], begin = tail_begin();
        int lo = std::clamp(begin - first, 0, m);
        auto mark = a.used;
        if (lo > 0 && first < 2 * Page) {
            int size = std::min(m, 2 * Page - first);
            update_draft_kv(draft_batch(b, 0, size), shifted, h);
            a.used = mark;
        }
        if (!last && lo < m) {
            update_draft_kv(draft_batch(b, lo, m), shifted + lo * 4, h + lo * Hidden * 2);
            a.used = mark;
        }
        return lo;
    }

    Mem expand(const Batch &b) {
        Mem copies = (Mem)(s.dev()->ids + Slots);
        if (in.draft == 2)
            return copies;
        int base = in.draft > 2 ? in.draft : b.width;
        int count = b.regular ? b.regular : b.b, span = b.regular ? base : b.width;
        Mem ids = a.get(b.n() * 4), step = a.get(count * 4);
        if (b.regular) {
            size_t offset = count * span * 4, bytes = b.n() * 4 - offset;
            TRY(aclrtMemcpyAsync(ids + offset, bytes, copies + offset, bytes,
                                 ACL_MEMCPY_DEVICE_TO_DEVICE, s.stream));
        }
        s.run("init_draft", {count}, {(Mem)s.dev()->ids, s.draft.data, b.slots, ids, step, span});
        if (base > 2) {
            Mem hidden = take(s.hidden.data, b.slots, count);
            auto mark = a.used;
            for (int j = 0; j < base - 2; j++) {
                Batch single(s, in, count, 1, j);
                Mem h = mtp(single, step, hidden);
                Mem token = greedy(h, count, true);
                s.run("token_at", {count}, {token, ids, step, j + 2, span});
                TRY(aclrtMemcpyAsync(hidden, count * Hidden * 2, h, count * Hidden * 2,
                                     ACL_MEMCPY_DEVICE_TO_DEVICE, s.stream));
                a.used = mark;
            }
        }
        if (in.draft > 2)
            s.run("merge_drafts", {count}, {ids, copies, span, base});
        return ids;
    }

    void forward() {
        // The two prefill lanes use a fixed peer-visible prefix of the existing
        // activation arena. Vision and decode use the entire arena when idle.
        a.used = in.prefill && in.width >= 2048 ? Direct::Region : 0;
        Batch b(s, in, in.b, in.width);
        if (!b.prefill && in.draft) {
            shortlist = a.get(b.b * Table * 4);
            s.run("draft_pages", {b.b}, {b.table, (Mem)s.dev()->start, shortlist, Table, 32});
        }
        Mem ids = (Mem)s.dev()->ids;
        if (!b.prefill && b.width > 1)
            ids = expand(b);
        if (!b.prefill) {
            changes = a.get(LinearLayers * b.n() * DeltaBytes);
            inputs = a.get(LinearLayers * (b.n() + 2 * b.b) * RowBytes);
        } else if (in.restore) {
            Mem prev = s.restore(in.restore, in.slots[0]);
            if (in.fork_page) {
                // Only the boundary MTP row looks one token beyond the cached prefix.
                // Copy its page privately so other requests still see the original branch.
                s.fork_tail(in.fork_page - 1, in.fork_loc / Page);
                auto mark = a.used;
                Batch one = b;
                one.width = 1;
                one.loc = (Mem)&s.dev()->fork_loc;
                one.trig = prev + Hidden * 2;
                update_draft_kv(one, ids, prev);
                a.used = mark;
            }
        }
        Mem embeds = embedding(ids, b.n());
        if (s.media) {
            TRY(aclrtSynchronizeStream(s.stream));
            Mem thw = a.get(b.n() * 12);
            TRY(aclrtMemcpy(thw, b.n() * 12, s.media->thw, b.n() * 12, ACL_MEMCPY_HOST_TO_DEVICE));
            s.run("mrope", {b.n()}, {thw, w["rope"], b.trig});
            for (int j = 0; j < s.media->count; j++) {
                auto &span = s.media->spans[j];
                size_t bytes = span.count * Hidden * 2;
                TRY(aclrtMemcpy(embeds + span.offset * Hidden * 2, bytes, span.values, bytes,
                                ACL_MEMCPY_HOST_TO_DEVICE));
            }
        }
        Mem h = network(b, embeds, false);
        if (!b.prefill)
            s.l2.finish(s.stream);
        if (b.prefill && in.preserve) {
            Mem prev = s.frame_tail(in.preserve);
            if (in.draft) {
                s.copy(prev, h + (in.cut - 1) * Hidden * 2, Hidden * 2);
                s.copy(prev + Hidden * 2, b.trig + (in.cut - 1) * 128, 128);
            }
        }
        if (b.prefill && in.next[0] >= 0) {
            if (in.draft) {
                if (!needs_hint(b))
                    return;
                int n = b.n();
                Mem shifted = a.get(n * 4);
                s.run("shift", {(n + 127) / 128}, {ids, (Mem)s.dev()->next, shifted, n});
                write_draft_ranges(b, shifted, h, false);
            }
            return;
        }
        Mem last = b.prefill ? h + (b.n() - 1) * Hidden * 2 : h;
        int n = b.prefill ? 1 : b.n();
        Mem target;
        if (s.sampling.mode) {
            Mem logits = project(last, n, !b.prefill);
            if (s.sampling.mode == 2) {
                constexpr int k = sampling::Shortlist;
                auto keys = a.get(n * Shard * 4);
                auto tickets = a.get(n * k * 4);
                auto index = a.get(n * k * 8);
                s.run("sample_keys", {n, 31}, {logits, keys, s.rank});
                OP(s, Topk, i32(keys, {n, Shard}), k, -1, true, true,
                   i32(tickets, {n, k}), Tensor(index, ACL_INT64, {n, k}));
                logits = tickets;
            }
            target = a.get(n * 4);
            if (graph)
                graph->cut(s, logits, target, n);
            else
                s.sampling.draw(logits, target, n);
        } else
            target = greedy(last, n, false, !b.prefill);
        Mem chosen = s.output.data + offsetof(Output, last);
        if (b.prefill) {
            TRY(aclrtMemcpyAsync(s.output.data, 4, target, 4, ACL_MEMCPY_DEVICE_TO_DEVICE,
                                 s.stream));
            if (!in.draft)
                return;
            auto shifted = a.get(b.n() * 4);
            s.run("shift", {(b.n() + 127) / 128}, {ids, target, shifted, b.n()});
            target = shifted;
            if (tail_begin()) {
                int lo = write_draft_ranges(b, shifted, h, true);
                if (lo >= b.n())
                    throw std::logic_error("empty final draft");
                b = draft_batch(b, lo, b.n());
                target += lo * 4;
                h += lo * Hidden * 2;
                shortlist = a.get(Table * 4);
                s.run("draft_pages", {1}, {b.table, (Mem)s.dev()->past, shortlist, Table, 32});
            }
        } else {
            b.groups([&](int first, int at, int count, int span) {
                s.run("accept" + to_string(span), {count},
                      {ids + 4 * at, target + 4 * at, s.output.data + 4 * at, chosen + 4 * first,
                       (Mem)(s.dev()->start + first), at, SplitAt});
            });
            apply_verified(s.ssm.data, changes, (Mem)(s.dev()->ids + MetaOffset), chosen,
                           s.conv.data, inputs, b.b, b.n(), LinearLayers, s.stream);
            if (!in.draft)
                return;
        }
        Mem next = network(b, draft_input(b, target, h), true, b.prefill ? nullptr : chosen);
        auto proposal = greedy(next, b.b, true);
        s.run("save_draft", {b.b, 4},
              {proposal, next, b.slots, s.draft.data, s.hidden.data,
               s.output.data + Slots * Width * 4});
    }
};
} // namespace
extern "C" int plan_abi() { return ABI; }
extern "C" void forward(State &s, const Input &in, Graph *graph) { Model(s, in, graph).forward(); }
