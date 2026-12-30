#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

// Random draws are keyed by output position, not launch shape, slot or draft count.
struct Draw {
    double temperature, top_p;
    uint64_t seed;
    int k, position;
    double uniform(int offset) const {
        uint64_t x = seed + (position + offset + 1) * UINT64_C(0x9e3779b97f4a7c15);
        x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
        return ((double)((x ^ (x >> 31)) >> 12) + 0.5) * 0x1p-52;
    }
};

namespace sampling {
constexpr int Tokens = 248077; // tokenizer length, excludes 243 padded LM head rows
inline float value(uint16_t code) {
    uint32_t bits = uint32_t(code) << 16;
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}
struct Bin {
    int key, count;
    double mass;
};

// Bins descend by score. Cut the last tie in token ID order, including at the
// nucleus boundary. Only the particular selected tie needs to be expanded.
inline int choose(Bin *bins, int n, double total, const Draw &d, int offset, int &index) {
    if (d.top_p < 1) {
        double limit = total * d.top_p, sum = 0;
        for (int i = 0; i < n; ++i) {
            auto &b = bins[i];
            double next = sum + b.mass * b.count;
            if (next >= limit) {
                int keep = std::clamp(int(std::ceil((limit - sum) / b.mass)), 1, b.count);
                b.count = keep;
                total = sum + b.mass * keep;
                n = i + 1;
                break;
            }
            sum = next;
        }
    }
    double goal = d.uniform(offset) * total;
    for (int i = 0; i < n; ++i) {
        const auto &b = bins[i];
        double weight = b.mass * b.count;
        if (goal < weight || i == n - 1) {
            index = std::min(b.count - 1, int(goal / b.mass));
            return b.key;
        }
        goal -= weight;
    }
    return -1;
}

// Monotone BF16 keys, including negative values. Collapse signed zero.
inline int ordered(uint16_t raw) {
    return raw == 0x8000 ? 0x8000 : raw ^ (raw & 0x8000 ? 0xffff : 0x8000);
}
inline double score(int key) { return value(key ^ (key & 0x8000 ? 0x8000 : 0xffff)); }

constexpr int Shortlist = 64;
// A token absent from a shard's best K cannot be globally top K. Merge sorted
// shards using rank to resolve cross-shard ties, then sample with the same CDF.
inline int merge(const int32_t *const *rows, int shard, const Draw &d, int offset) {
    int cursor[4]{}, ids[Shortlist];
    Bin bins[Shortlist];
    int n = 0, last = -1;
    double total = 0, best = 0;
    for (int i = 0; i < (d.temperature == 0 ? 1 : d.k); ++i) {
        int rank = 0;
        for (int r = 1; r < 4; ++r)
            if ((rows[r][cursor[r]] >> 16) > (rows[rank][cursor[rank]] >> 16))
                rank = r;
        uint32_t ticket = rows[rank][cursor[rank]++];
        int key = (ticket >> 16) ^ 0x8000;
        if (int32_t(ticket) == -2147483647)
            break;
        ids[i] = rank * shard + (65535 - (ticket & 65535));
        if (key == last) {
            ++bins[n - 1].count;
        } else {
            double x = score(key);
            if (i == 0)
                best = x;
            double mass = x == best ? 1.0 : std::exp((x - best) / d.temperature);
            if (mass == 0)
                break;
            bins[n++] = {i, 1, mass};
            last = key;
        }
    }
    for (int i = 0; i < n; ++i)
        total += bins[i].count * bins[i].mass;
    int index = 0;
    if (!n)
        return -1;
    int pos = choose(bins, n, total, d, offset, index);
    return ids[pos + index];
}

struct Histogram {
    int counts[65536]{}, first[65536]{};
    uint64_t occupied[1024]{};
    std::vector<Bin> bins;

    int sample(const uint16_t *const *logits, int shard, int vocab, const Draw &d, int offset) {
        for (int start = 0; start < vocab; start += shard) {
            auto row = logits[start / shard];
            int end = std::min(shard, vocab - start);
            for (int i = 0; i < end; ++i) {
                int key = ordered(row[i]);
                if (!counts[key]++) {
                    occupied[key >> 6] |= UINT64_C(1) << (key & 63);
                    first[key] = start + i;
                }
            }
        }
        bins.clear();
        double total = 0, best = 0;
        int left = d.temperature == 0 ? 1 : d.k;
        for (int i = 1023; i >= 0; --i) {
            uint64_t bits = occupied[i];
            occupied[i] = 0;
            while (bits) {
                int bit = 63 - __builtin_clzll(bits);
                bits ^= UINT64_C(1) << bit;
                int key = i * 64 + bit;
                int count = std::min(left, counts[key]);
                counts[key] = 0;
                if (!count)
                    continue;
                double x = score(key);
                if (!std::isfinite(x))
                    continue;
                if (bins.empty())
                    best = x;
                double mass = x == best ? 1.0 : std::exp((x - best) / d.temperature);
                if (mass == 0) {
                    left = 0;
                    continue;
                }
                bins.push_back({key, count, mass});
                total += count * mass;
                left -= count;
            }
        }
        if (bins.empty())
            return -1;
        int index = 0;
        int key = choose(bins.data(), int(bins.size()), total, d, offset, index);
        // The first ID of each score was already seen in increasing ID order.
        // Only rescan to resolve a later token tied at the chosen score.
        if (key >= 0 && !index)
            return first[key];
        for (int start = 0; start < vocab; start += shard) {
            auto row = logits[start / shard];
            for (int i = 0; i < std::min(shard, vocab - start); ++i)
                if (ordered(row[i]) == key && !index--)
                    return start + i;
        }
        return -1;
    }
};
} // namespace sampling
