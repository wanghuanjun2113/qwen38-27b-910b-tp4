// Independent explicit-sort, double-precision oracle for host filtering and inverse CDF.
#include "../../csrc/sampling/sampling.hpp"
#include <cassert>
#include <iostream>
#include <numeric>
#include <random>

using namespace std;
using namespace sampling;

int reference(const vector<uint16_t> &x, Draw d, int pos) {
    vector<int> ids(x.size());
    iota(ids.begin(), ids.end(), 0);
    stable_sort(ids.begin(), ids.end(), [&](int i, int j) { return value(x[i]) > value(x[j]); });
    if (d.temperature == 0)
        return ids[0];
    vector<double> weights(d.k);
    for (int j = 0; j < d.k; ++j)
        weights[j] = exp((double(value(x[ids[j]])) - value(x[ids[0]])) / d.temperature);
    double total = accumulate(weights.begin(), weights.end(), 0.);
    double sum = 0;
    int n = 0;
    do {
        sum += weights[n++];
    } while (n < d.k && sum < d.top_p * total);
    double goal = d.uniform(pos) * sum;
    for (int j = 0; j < n; ++j) {
        goal -= weights[j];
        if (goal < 0)
            return ids[j];
    }
    return ids[n - 1];
}

int main() {
    mt19937 gen(853);
    Histogram h;
    int checks = 0;
    for (int test = 0; test < 24; test++) {
        int shard = 97, vocab = 4 * shard - 13;
        vector<uint16_t> x(vocab);
        for (int j = 0; j < vocab; j++) {
            if (test == 0)
                x[j] = 0;
            else if (test == 1)
                x[j] = (j % 2) ? 0x8000 : 0;
            else
                x[j] = (gen() % 2 ? 0x8000 : 0) | (0x3f00 + gen() % (test * 20));
        }
        const uint16_t *rows[4];
        vector<int32_t> tickets[4];
        const int32_t *ranks[4];
        for (int rank = 0; rank < 4; ++rank) {
            rows[rank] = x.data() + rank * shard;
            for (int j = 0; j < min(shard, vocab - rank * shard); j++)
                tickets[rank].push_back((ordered(rows[rank][j]) - 32768) * 65536 + (65535 - j));
            sort(tickets[rank].rbegin(), tickets[rank].rend());
            ranks[rank] = tickets[rank].data();
        }
        for (int k : {1, 2, 9, 40, 64, 65, 192, vocab})
            for (double t : {0., 1e-30, .3, 1., 1.8, 1e12})
                for (double p : {.001, .5, .79, .95, 1.}) {
                    Draw d{t, p, gen(), k, 9};
                    int want = reference(x, d, 13);
                    assert(h.sample(rows, shard, vocab, d, 13) == want);
                    if (k <= Shortlist)
                        assert(merge(ranks, shard, d, 13) == want);
                    assert(d.uniform(13) == (Draw{t, p, d.seed, k, 22}).uniform(0));
                    ++checks;
                }
    }
    cout << "explicit reference comparisons " << checks << " OK\n";
}
