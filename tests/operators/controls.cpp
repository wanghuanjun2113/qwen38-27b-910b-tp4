// Standalone oracle: explicit FP64 adjustment and stable full-vocabulary sort.
#include "../../csrc/sampling/controls.hpp"
#include <cassert>
#include <iostream>
#include <numeric>
#include <random>
using namespace std;
using namespace sampling;

int reference(const vector<uint16_t> &x, const Draw &d, int offset, const Control &c) {
    vector<int> ids;
    vector<double> logits(x.size());
    for (int i = 0; i < int(x.size()); ++i) {
        if (c.allowed && !(c.allowed[i / 8] & (1 << (i % 8))))
            continue;
        if (!isfinite(value(x[i])))
            continue;
        int count = c.counts ? c.counts[i] + (i == c.prior) : 0;
        logits[i] = value(x[i]) - c.frequency * count - c.presence * (count > 0);
        ids.push_back(i);
    }
    if (ids.empty()) return -1;
    stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    if (!d.temperature) return ids.front();
    if (int(ids.size()) > d.k) ids.resize(d.k);
    vector<double> weights;
    double total = 0;
    for (int id : ids) {
        double w = exp((logits[id] - logits[ids.front()]) / d.temperature);
        total += w;
        weights.push_back(w);
    }
    double mass = 0;
    int n = 0;
    do { mass += weights[n++]; } while (n < int(ids.size()) && mass < d.top_p * total);
    double goal = d.uniform(offset) * mass;
    for (int i = 0; i < n; ++i) {
        goal -= weights[i];
        if (goal < 0) return ids[i];
    }
    return ids[n - 1];
}

int main() {
    mt19937 rng(3807);
    Controlled sampler;
    int checks = 0;
    for (int scenario = 0; scenario < 64; ++scenario) {
        const int shard = 107, n = 4 * shard - 21;
        vector<uint16_t> logits(n);
        vector<uint32_t> counts(n);
        vector<uint8_t> mask((n + 7) / 8);
        for (int i = 0; i < n; ++i) {
            logits[i] = scenario % 4 ? (rng() % 2 ? 0x8000 : 0) | (0x3e00 + rng() % 900) : 0;
            counts[i] = rng() % 3 == 0 ? rng() % 7 + 1 : 0;
            if (scenario % 13 && rng() % 5 < 3)
                mask[i / 8] |= 1 << (i % 8);
        }
        logits[0] = 0x8000;
        logits[1] = 0xff80;
        logits[2] = 0x7fc0;
        const uint16_t *rows[] = {logits.data(), logits.data()+shard,
                                  logits.data()+2*shard, logits.data()+3*shard};
        const double penalties[] = {-2, -.9, -.125, 0, .001, .25, .8, 2};
        Control c{scenario%6 ? counts.data() : nullptr, scenario%5 ? mask.data() : nullptr,
                  penalties[scenario/8], penalties[scenario%8], -1, 0};
        for (int prior : {-1, int(rng()%n)})
            for (int k : {1, 3, 37, 64, 65, n})
                for (double temp : {0., 1e-30, .7, 2., 1e8})
                    for (double p : {.0001, .53, .971, 1.}) {
                        c.prior = prior;
                        Draw d{temp, p, rng(), temp ? k : 0, 37};
                        int offset = prior >= 0;
                        int got = sampler.sample(rows, shard, n, d, offset, c);
                        int want = reference(logits, d, offset, c);
                        if (got != want) {
                            cerr << "Mismatch: " << scenario << " k=" << k << " p=" << p
                                 << " t=" << temp << " got=" << got << " want=" << want << endl;
                            return 1;
                        }
                        ++checks;
                    }
    }
    cout << "controlled reference comparisons " << checks << " OK" << endl;
}
