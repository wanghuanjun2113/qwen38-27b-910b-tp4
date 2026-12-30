#pragma once
#include "sampling.hpp"

namespace sampling {
// Host-only, one entry per target row, including speculative positions.
// The controller owns both buffers until all four ranks finish the step.
struct Control {
    const uint32_t *counts;
    const uint8_t *allowed;
    double presence, frequency;
    int prior, failed;
    bool enabled() const { return counts || allowed; }
    bool permits(int token) const {
        return !allowed || (allowed[token >> 3] & (1u << (token & 7)));
    }
    int occurrences(int token) const {
        return counts ? int(counts[token]) + (token == prior) : 0;
    }
    double adjust(double x, int n) const {
        return n ? x - frequency * n - presence : x;
    }
};

static_assert(sizeof(Control) == 40, "control layout must match engine/controls.py");

// Unseen tokens still share the original BF16 bins. Only tokens changed by
// a penalty need their own full-precision scores. Never round a penalty back
// to BF16 or prune a shard before applying the constraint and penalties.
struct Controlled {
    struct Group {
        double score;
        int count, first;
    };
    int counts[65536]{}, first[65536]{};
    std::vector<int> used;
    std::vector<Group> groups;
    std::vector<Bin> bins;

    int sample(const uint16_t *const *rows, int shard, int vocab,
               const Draw &draw, int offset, const Control &c) {
        groups.clear();
        used.clear();
        int winner = -1;
        double best = -INFINITY;
        for (int start = 0; start < vocab; start += shard) {
            auto row = rows[start / shard];
            for (int j = 0; j < std::min(shard, vocab - start); ++j) {
                int id = start + j;
                if (!c.permits(id))
                    continue;
                double x = value(row[j]);
                if (!std::isfinite(x))
                    continue;
                int n = c.occurrences(id);
                if (!draw.temperature) {
                    x = c.adjust(x, n);
                    if (x > best) {
                        best = x;
                        winner = id;
                    }
                } else if (n)
                    groups.push_back({c.adjust(x, n), 1, id});
                else {
                    int key = ordered(row[j]);
                    if (!counts[key]++) {
                        first[key] = id;
                        used.push_back(key);
                    }
                }
            }
        }
        if (!draw.temperature)
            return winner;
        for (int key : used) {
            groups.push_back({score(key), counts[key], first[key]});
            counts[key] = 0;
        }
        if (groups.empty())
            return -1;
        std::sort(groups.begin(), groups.end(), [](const Group &a, const Group &b) {
            return a.score > b.score;
        });
        bins.clear();
        best = groups.front().score;
        double total = 0;
        int left = draw.k;
        for (size_t pos = 0; pos < groups.size() && left;) {
            auto &g = groups[pos];
            size_t start = pos++;
            while (pos < groups.size() && groups[pos].score == g.score) {
                g.count += groups[pos].count;
                g.first = std::min(g.first, groups[pos++].first);
            }
            int n = std::min(left, g.count);
            double mass = std::exp((g.score - best) / draw.temperature);
            if (mass == 0)
                break;
            bins.push_back({int(start), n, mass});
            total += mass * n;
            left -= n;
        }
        if (bins.empty())
            return -1;
        int index = 0;
        int pick = choose(bins.data(), int(bins.size()), total, draw, offset, index);
        if (pick < 0)
            return -1;
        auto &chosen = groups[pick];
        if (!index)
            return chosen.first;
        // Preserve token-ID order even when adjusted and original scores tie.
        for (int id = chosen.first; id < vocab; ++id)
            if (c.permits(id) &&
                c.adjust(value(rows[id / shard][id % shard]), c.occurrences(id)) == chosen.score &&
                !index--)
                return id;
        return -1;
    }
};
} // namespace sampling
