// Run on one logical device of the test TP group. Check real Topk including all ties.
#include "../../csrc/runtime/device.hpp"
#include "../../csrc/sampling/sampling.hpp"
#include <aclnn_topk.h>
#include <random>
#include <cassert>
int main(int argc, char **argv) {
    TRY(aclInit(nullptr));
    TRY(aclnnInit(nullptr));
    TRY(aclrtSetDevice(0));
    {
        Ops s;
        TRY(aclrtCreateStream(&s.stream));
        s.load(argc > 1 ? argv[1] : "/cache/obj");
        s.workspace.alloc(768 * MiB);
        constexpr int k = sampling::Shortlist;
        std::mt19937 gen(121);
        for (int n : {1, 4, 7, 32, 128, 224, 1024}) {
            Buffer raw, keys, tickets, index;
            raw.alloc(n * Shard * 2);
            keys.alloc(n * Shard * 4);
            tickets.alloc(n * k * 4);
            index.alloc(n * k * 8);
            vector<uint16_t> x(n * Shard);
            for (int row = 0; row < n; row++)
                for (int i = 0; i < Shard; ++i) {
                    uint16_t v = (gen() % 2 ? 0x8000 : 0) | (0x3e00 + gen() % 1024);
                    switch (row % 6) {
                    case 0:
                        v = 0x3f80;
                        break;
                    case 1:
                        v = 0xbf80;
                        break;
                    case 2:
                        v = i % 2 ? 0 : 0x8000;
                        break;
                    case 3:
                        v = 0xbf80 + gen() % 160;
                        break;
                    }
                    if (i >= Shard - 243)
                        v = 0x4300;
                    x[row * Shard + i] = v;
                }
            TRY(aclrtMemcpy(raw.data, raw.size, x.data(), raw.size, ACL_MEMCPY_HOST_TO_DEVICE));
            s.run("sample_keys", {n, 31}, {raw.data, keys.data, 3});
            OP(s, Topk, i32(keys.data, {n, Shard}), k, -1, true, true, i32(tickets.data, {n, k}),
               Tensor(index.data, ACL_INT64, {n, k}));
            TRY(aclrtSynchronizeStream(s.stream));
            vector<int32_t> result(n * k), expected;
            TRY(aclrtMemcpy(result.data(), tickets.size, tickets.data, tickets.size,
                            ACL_MEMCPY_DEVICE_TO_HOST));
            for (int row = 0; row < n; ++row) {
                expected.clear();
                for (int j = 0; j < Shard - 243; ++j)
                    expected.push_back((sampling::ordered(x[row * Shard + j]) - 32768) * 65536 +
                                       (65535 - j));
                std::partial_sort(expected.begin(), expected.begin() + k, expected.end(),
                                  std::greater<int32_t>());
                for (int j = 0; j < k; j++)
                    if (result[row * k + j] != expected[j]) {
                        fprintf(stderr, "mismatch n=%d row=%d j=%d got=%x expected=%x\n", n, row, j,
                                result[row * k + j], expected[j]);
                        return 1;
                    }
            }
            printf("topk exact n=%d\n", n);
        }
        TRY(aclrtDestroyStream(s.stream));
    }
    TRY(aclrtResetDevice(0));
    TRY(aclFinalize());
}
