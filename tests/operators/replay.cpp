// Standalone comparison of GDN speculative state updates against a scalar CPU recurrence.
// Requests move in the batch, change verification width, reject tails and keep different prefixes.
#include "../../csrc/runtime/device.hpp"
#include "invoke.hpp"
#include <cmath>
#include <random>

namespace {
using Floats = vector<float>;
constexpr int D = 128, H = 12, Seqs = 3, Capacity = 7;
constexpr size_t Matrix = H * D * D;
float bfval(uint16_t v) {
    uint32_t bits = uint32_t(v) << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}
template <class T> void write_input(Mem ptr, const vector<T> &host) {
    size_t bytes = host.size() * sizeof(T);
    TRY(aclrtMemcpy(ptr, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
}

struct Case {
    Floats state;
    vector<uint16_t> history;
    Mem conv;
    std::mt19937 rng{4031};
    Ops dev;
    Arena mem;
    Mem s, log;
    float uniform() { return int(rng() % 2001) / 1000.f - 1; }
    void init() {
        TRY(aclrtCreateStream(&dev.stream));

        mem.alloc(32 * MiB);
        s = mem.get(Capacity * StateBytes);
        log = mem.get(Seqs * Width * DeltaBytes);
        conv = mem.get(Capacity * ConvBytes);
        history.resize(Capacity * ConvBytes / 2);
        write_input(conv, history);
        state.resize(Capacity * Matrix);
        for (float &v : state)
            v = .05f * uniform();
        write_input(s, state);
    }
    void step(int small, int count, int large, const vector<int> &ids, const vector<int> &keep) {
        auto mark = mem.used;
        int total = small * count + (Seqs - count) * large;
        auto offset = [&](int i) {
            return std::min(count, i) * small + std::max(0, i - count) * large;
        };
        Floats x(total * 20 * D), g(total * 32);
        for (int i = 0; i < Seqs; ++i) {
            int w = i < count ? small : large, at = offset(i);
            for (int h = 0; h < 20; h++)
                for (int t = 0; t < w; t++)
                    for (int j = 0; j < D; j++)
                        x[(20 * at + h * w + t) * D + j] = uniform() * (h < 4   ? .012f
                                                                        : h < 8 ? .126f
                                                                                : 1.f);
            for (int j = 0; j < 16 * w; ++j) {
                g[2 * at * 16 + j] = .9f + .08f * uniform();
                g[(2 * at + w) * 16 + j] = .5f + .44f * uniform();
            }
        }
        vector<int> chosen;
        vector<uint16_t> history_in((total + 2 * Seqs) * RowBytes / 2);
        for (auto &v : history_in)
            v = rng();
        for (int i = 0; i < Seqs; i++) {
            chosen.push_back(offset(i) + keep[i] - 1);
            memcpy(history.data() + ids[i] * ConvBytes / 2,
                   history_in.data() + (chosen.back() + 2 * i) * RowBytes / 2, ConvBytes);
        }
        Mem selected = mem.get(Seqs * 4), staged = mem.get(history_in.size() * 2);
        write_input(selected, chosen);
        write_input(staged, history_in);
        Floats before(state.size()), after(state.size());
        auto read = [&](Floats &dest) {
            TRY(aclrtMemcpy(dest.data(), dest.size() * 4, s, dest.size() * 4,
                            ACL_MEMCPY_DEVICE_TO_HOST));
        };
        read(before);
        Mem inputs = mem.get(x.size() * 4), gates = mem.get(g.size() * 4);
        Mem table = mem.get(4 * Seqs), output = mem.get(total * H * D * 2);
        Meta data(x, Seqs, count, small, large, ids.data());
        write_input(inputs, data.packed);
        write_input(gates, g);
        write_input(table, data.rows);
        verify_rows(inputs, gates, s, table, log, output, Seqs, dev.stream);
        TRY(aclrtSynchronizeStream(dev.stream));
        read(after);
        if (before != after)
            throw std::runtime_error("unverified matrix write");
        apply_verified(s, log, table, selected, conv, staged, Seqs, total, 1, dev.stream);
        TRY(aclrtSynchronizeStream(dev.stream));
        read(after);
        vector<uint16_t> saved(history.size());
        TRY(aclrtMemcpy(saved.data(), saved.size() * 2, conv, saved.size() * 2,
                        ACL_MEMCPY_DEVICE_TO_HOST));
        if (history != saved)
            throw std::runtime_error("unverified convolution history");
        vector<uint16_t> y(total * H * D);
        TRY(aclrtMemcpy(y.data(), y.size() * 2, output, y.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST));
        double peak = 0, norm = 0, err = 0;
        for (int i = 0; i < Seqs; i++) {
            int slot = ids[i], w = i < count ? small : large, at = offset(i);
            float *committed = state.data() + slot * Matrix;
            Floats working(committed, committed + Matrix);
            for (int t = 0; t < w; t++) {
                for (int h = 0; h < H; h++) {
                    auto q = &x[(20 * at + (h / 3) * w + t) * D];
                    auto k = q + 4 * w * D;
                    auto v = &x[(20 * at + (h + 8) * w + t) * D];
                    auto decay = g[(2 * at + t) * 16 + h], beta = g[((2 * at + w) + t) * 16 + h];
                    for (int a = 0; a < D; a++) {
                        auto row = working.data() + (h * D + a) * D;
                        float dot = 0;
                        for (int j = 0; j < D; j++) {
                            row[j] *= decay;
                            dot += row[j] * k[j];
                        }
                        auto correction = beta * (v[a] - dot);
                        float expected = 0;
                        for (int j = 0; j < D; j++) {
                            row[j] += correction * k[j];
                            expected += row[j] * q[j];
                        }
                        double e = bfval(y[((at + t) * H + h) * D + a]) - expected;
                        norm += expected * expected;
                        err += e * e;
                        peak = std::max(peak, std::abs(e));
                    }
                }
                if (t + 1 == keep[i])
                    std::copy(working.begin(), working.end(), committed);
            }
        }
        double max_state = 0;
        for (size_t j = 0; j < state.size(); ++j) {
            if (!std::isfinite(after[j]))
                throw std::runtime_error("non-finite recurrent state");
            max_state = std::max(max_state, std::abs(double(after[j] - state[j])));
        }
        fprintf(stderr, "verified state max_error=%.8g\n", max_state);
        if (max_state > 2e-6)
            throw std::runtime_error("accepted recurrence mismatch");
        double rel = std::sqrt(err / norm);
        fprintf(stderr,
                "width=%d slots=%d,%d,%d accepted=%d,%d,%d relative_l2=%.8g max_error=%.8g\n",
                total, ids[0], ids[1], ids[2], keep[0], keep[1], keep[2], rel, peak);
        if (!std::isfinite(rel) || rel > .005 || peak > .0003)
            throw std::runtime_error("replay mismatch");
        mem.used = mark;
    }
};
} // namespace
int main() try {
    TRY(aclInit(nullptr));
    TRY(aclnnInit(nullptr));
    TRY(aclrtSetDevice(0));
    {
        Case test;
        test.init();
        test.step(5, 1, 32, {2, 6, 1}, {1, 32, 4});
        test.step(7, 2, 32, {1, 2, 6}, {4, 2, 31});
        test.step(5, 1, 24, {2, 1, 6}, {5, 23, 1});
        test.step(7, 2, 16, {6, 2, 1}, {7, 7, 16});
        test.step(1, 0, 1, {2, 6, 1}, {1, 1, 1});
        TRY(aclrtDestroyStream(test.dev.stream));
    }
    TRY(aclrtResetDevice(0));
    TRY(aclnnFinalize());
    TRY(aclFinalize());
    fprintf(stderr, "replay-check OK\n");
} catch (const std::exception &e) {
    fprintf(stderr, "replay: %s\n", e.what());
    return 1;
}
