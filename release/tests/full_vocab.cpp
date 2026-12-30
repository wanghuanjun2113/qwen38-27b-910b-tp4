// Standalone stress test. Reuse the package's explicit stable sort, not the histogram.
#include "native/sampling.hpp"
#include <iostream>
#include <numeric>
#include <random>

using namespace std;
using namespace sampling;

int reference(const vector<uint16_t>&, Draw, int);

int main() {
    constexpr int shard = 62080;
    vector<uint16_t> words(4*shard);
    const uint16_t *rows[4];
    for (int i=0; i<4; ++i)
        rows[i] = words.data()+shard*i;
    Histogram histogram;
    mt19937 rng(91247);
    int passed=0;
    for (int scenario=0; scenario<6; ++scenario) {
        for (int i=0; i<4*shard; ++i) {
            if (i>=Tokens) words[i]=0x7f7f;  // never sample from padding
            else if (!scenario) words[i]=i%2 ? 0x8000 : 0;
            else if (scenario==1) words[i]=(i%shard==1 || i==Tokens-1) ? 0x4100 : 0xc200;
            else if (scenario==2) words[i]=i==Tokens-1 ? 0x4200 : 0xc180;
            else if (scenario==3) words[i]=0x3f00+rng()%7;
            else words[i]=(rng()%2 ? 0x8000 : 0) | (0x3c00+rng()%1450);
        }
        vector<uint16_t> valid(words.begin(),words.begin()+Tokens);
        for (int k: {65, 4097, Tokens}) {
            for (double t: {0.0, 0.01, 0.8, 12.0}) {
                for (double p: {0.177, 0.95, 1.0}) {
                    Draw d{t,p,rng(),k,7};
                    int ref=reference(valid,d,5);
                    int got=histogram.sample(rows,shard,Tokens,d,5);
                    if (ref!=got || got<0 || got>=Tokens) {
                        cerr<<"Mismatch "<<scenario<<" "<<k<<" "<<t<<" "<<p<<" "<<ref<<" "<<got<<endl;
                        return 1;
                    }
                    ++passed;
                }
            }
        }
    }
    cout<<"full-vocabulary stable-sort comparisons: "<<passed<<" OK\n";
    return 0;
}
