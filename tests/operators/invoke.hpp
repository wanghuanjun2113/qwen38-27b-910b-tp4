#pragma once
#include "../../csrc/runtime/device.hpp"
extern "C" void verify_rows(Mem, Mem, Mem, Mem, Mem, Mem, int, aclrtStream);
extern "C" void apply_verified(Mem, Mem, Mem, Mem, Mem, Mem, int, int, int, aclrtStream);
struct Meta {
    vector<uint32_t> rows;
    vector<float> packed;
    Meta(const vector<float> &x, int b, int regular, int small, int large, const int *ids)
        : rows(b), packed(x) {
        int at = 0;
        for (int i = 0; i < b; i++) {
            int w = i < regular ? small : large;
            rows[i] = ids[i] | ((w - 1) << 5) | (at << 10);
            for (int j = 0; j < 8; j++) {
                int offset = at * 2560;
                int dst = (j % 4) * 2 + int(j < 4);
                memcpy(packed.data() + offset + dst * w * 128, x.data() + offset + j * w * 128, w * 512);
            }
            at += w;
        }
    }
};
